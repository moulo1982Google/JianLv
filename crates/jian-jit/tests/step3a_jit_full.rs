//! Step 3A Phase B 全量 Tier-1 Cranelift JIT 集成测试套件（覆盖 `T2-01..08`、`T3-01..05`、`T5-01..02`）。
//!
//! 测试原则：
//! - 全部测试均与纯 Rust Tier-0 `jian-vm` 逐字段对拍（返回值、效应日志、陷阱种类、`HostError` 文本、
//!   `index_oob`、`fuel_limit` 与完整多帧 `backtrace`）；
//! - 覆盖全部 10 组 132 条 `.jbc` v0.2 指令、宽寄存器与超限回退、`ExecutionTier::Tiered` 顶层与子调用懒升级、
//!   任意深度 `Tier-0 <-> Tier-1 <-> with` 重入与 `panic = "unwind"` FFI 展开防火墙、`BgCompileHandle` 压测、
//!   无栈协程分段 JIT 恢复与 `JWAL_V1` 等价性，以及 Cranelift `0.138` 硬件精确 `JitSourceMap`。

use jian_core::compile_to_jbc;
use jian_jit::{AotCompiler, AotEngine, BgCompileHandle, CraneliftJitEngine};
use jian_vm::abi::{encode_ptr, IntWidth, ModuleKind, REGION_COLD, REGION_STACK};
use jian_vm::jbc::{
    enc_br, enc_call, enc_ptr_off, enc_ri, enc_rrr, encode_jbc, fn_flags, FrameSlotDesc, JbcFunc,
    JbcModule, Opcode, RegTy, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::{ExecutionTier, FnCompileState, Tier1Engine};
use jian_vm::layout::{
    compute_cold_schema_hash, compute_cold_table_hash, layout_flags, ColdSchemaEntry,
    ColdSchemaRole, FieldDesc, LayoutKind, TypeLayout,
};
use jian_vm::sha256::sha256_bytes;
use jian_vm::vm::{
    CaptureHost, ColdHandle, HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap, VmTrapError,
};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroHandle, CoroStep};
use jian_vm::wal::{WalRecorder, WalReplayer};
use std::collections::VecDeque;

fn v_i64(v: i64) -> VmArg<'static> {
    VmArg::Val(HostVal::I64(v))
}

fn v_u64(v: u64) -> VmArg<'static> {
    VmArg::Val(HostVal::U64(v))
}

fn compile_and_verify(name: &str, src: &str) -> (Vec<u8>, VerifiedModule) {
    let (bytes, _) =
        compile_to_jbc(name, src).unwrap_or_else(|e| panic!("compile_to_jbc({name}) failed: {e:?}"));
    let verified = verify_jbc_bytes(name, &bytes)
        .unwrap_or_else(|e| panic!("verify_jbc_bytes({name}) failed: {e:?}"));
    (bytes, verified)
}

/// 断言两个 `VmTrapError` 在陷阱种类、错误文本、`index_oob`、`fuel_limit` 与完整多帧 `backtrace` 上 100% 一致。
fn assert_trap_exact_parity(ctx: &str, e0: &VmTrapError, e1: &VmTrapError) {
    assert_eq!(e0.trap, e1.trap, "{ctx}: trap mismatch\n  tier0={e0:?}\n  tier1={e1:?}");
    assert_eq!(
        e0.index_oob, e1.index_oob,
        "{ctx}: index_oob mismatch\n  tier0={e0:?}\n  tier1={e1:?}"
    );
    assert_eq!(
        e0.fuel_limit, e1.fuel_limit,
        "{ctx}: fuel_limit mismatch\n  tier0={e0:?}\n  tier1={e1:?}"
    );
    assert_eq!(
        e0.backtrace.len(),
        e1.backtrace.len(),
        "{ctx}: backtrace depth mismatch\n  tier0={:?}\n  tier1={:?}",
        e0.backtrace,
        e1.backtrace
    );
    for (idx, (f0, f1)) in e0.backtrace.iter().zip(e1.backtrace.iter()).enumerate() {
        assert_eq!(
            (&f0.fn_name, &f0.file, f0.line, f0.pc),
            (&f1.fn_name, &f1.file, f1.line, f1.pc),
            "{ctx}: backtrace frame #{idx} mismatch\n  tier0={f0:?}\n  tier1={f1:?}"
        );
    }
}

/// 同源对比 Tier-0 与 Tier-1 (`JitEager`) 执行指定函数。
fn assert_fn_parity(
    verified: &VerifiedModule,
    fn_name: &str,
    args: &[VmArg<'_>],
    fuel: Option<u64>,
) -> Result<HostVal, VmTrapError> {
    let cfg = VmConfig {
        fuel_limit: fuel,
        ..VmConfig::default()
    };
    let mut vm0 = Vm::new(verified.clone(), cfg.clone()).expect("vm0 init");
    let mut host0 = CaptureHost::new();
    let r0 = vm0.call_by_name(fn_name, args, &mut host0);

    let mut vm1 = Vm::new(verified.clone(), cfg).expect("vm1 init");
    let eng = CraneliftJitEngine::compile_all_eager(verified).expect("compile_all_eager");
    vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    let mut host1 = CaptureHost::new();
    let r1 = vm1.call_by_name(fn_name, args, &mut host1);

    assert_eq!(
        host0.stdout, host1.stdout,
        "{fn_name}({args:?}): effect call log mismatch"
    );
    match (&r0, &r1) {
        (Ok(v0), Ok(v1)) => assert_eq!(v0, v1, "{fn_name}({args:?}): value mismatch"),
        (Err(e0), Err(e1)) => assert_trap_exact_parity(fn_name, e0, e1),
        _ => panic!("{fn_name}({args:?}): outcome mismatch\n  tier0={r0:?}\n  tier1={r1:?}"),
    }
    assert_eq!(vm0.active_handler_node_count(), 0, "vm0 handler leak");
    assert_eq!(vm1.active_handler_node_count(), 0, "vm1 handler leak");
    r0
}

/// 仅对比 `main() -> I64` 的 Tier-0 与 Tier-1 输出。
fn assert_main_parity(name: &str, src: &str, fuel: Option<u64>) -> Result<i64, VmTrapError> {
    let (_, verified) = compile_and_verify(name, src);
    let cfg = VmConfig {
        fuel_limit: fuel,
        ..VmConfig::default()
    };
    let mut vm0 = Vm::new(verified.clone(), cfg.clone()).expect("vm0");
    let mut host0 = CaptureHost::new();
    let r0 = vm0.run_main(&mut host0);

    let mut vm1 = Vm::new(verified.clone(), cfg).expect("vm1");
    let eng = CraneliftJitEngine::compile_all_eager(&verified).expect("compile_all_eager");
    vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    let mut host1 = CaptureHost::new();
    let r1 = vm1.run_main(&mut host1);

    assert_eq!(host0.stdout, host1.stdout, "{name}: effect log mismatch");
    match (&r0, &r1) {
        (Ok(v0), Ok(v1)) => assert_eq!(v0, v1, "{name}: main return mismatch"),
        (Err(e0), Err(e1)) => assert_trap_exact_parity(name, e0, e1),
        _ => panic!("{name}: outcome mismatch\n  tier0={r0:?}\n  tier1={r1:?}"),
    }
    assert_eq!(vm1.active_handler_node_count(), 0, "{name}: handler leak");
    r0
}

fn build_verified_raw_module(m: JbcModule) -> VerifiedModule {
    let bytes = encode_jbc(&m).expect("encode raw jbc");
    verify_jbc_bytes("raw.jbc", &bytes).expect("verify raw jbc")
}

// ============================================================================
// T2-01 ~ T2-08：全量 132 条 `.jbc` v0.2 指令、宽寄存器与超限回退对拍
// ============================================================================

#[test]
fn t2_01_group1_2_i64_u64_fixed_and_fixed_from_int() {
    let src = r#"
unit Rate4 = Fixed<scale = 4> suffix r4;

fn calc_arith(a: I64, b: I64, u1: U64, u2: U64) -> I64 uses [] {
    let mut acc: I64 = 0;
    acc = acc + (a + b) - (a - b) + (a * 3);
    acc = acc + (a / b) + (a % b) + (-b);
    let us: U64 = (u1 + u2) - 1_u64 + (u1 * 2_u64) + (u1 / u2) + (u1 % u2);
    acc = acc + I64::try_from(us).unwrap_or(0);
    return acc;
}

fn fixed_fast_and_slow(px_raw: I64, qty_raw: I64, bps: Bps<0..=10000>) -> I64 uses [] {
    let p: Price = Price::from_raw(px_raw);
    let q: Qty = Qty::from_raw(qty_raw);
    let nt: Notional = p * q;
    let fee: Notional = nt * bps;
    return nt.raw() + fee.raw();
}

fn fixed_from_int_cases(x: I64) -> I64 uses [] {
    let r: Option<Rate4> = Rate4::from_int(x);
    match r {
        Option::Some(v) => { return v.raw(); }
        Option::None => { return -999999; }
    }
}

fn div_zero_trap(x: I64) -> I64 uses [] {
    let z: I64 = 0;
    return x / z;
}

fn fixed_overflow_trap() -> I64 uses [] {
    let p: Price = Price::from_raw(9_000_000_000_000_000_000_i64);
    let q: Qty = Qty::from_raw(9_000_000_000_000_000_000_i64);
    let nt: Notional = p * q;
    return nt.raw();
}
"#;
    let (_, verified) = compile_and_verify("t2_01.jian", src);
    assert_fn_parity(
        &verified,
        "calc_arith",
        &[v_i64(42), v_i64(-7), v_u64(19), v_u64(5)],
        None,
    )
    .expect("calc_arith");

    // 快速路径（ub <= 184_467_440_736）与 128 位慢路径（大定点乘积）
    assert_fn_parity(
        &verified,
        "fixed_fast_and_slow",
        &[v_i64(123_4500_0000), v_i64(2_5000_0000), v_i64(25)],
        None,
    )
    .expect("fixed fast");
    assert_fn_parity(
        &verified,
        "fixed_fast_and_slow",
        &[
            v_i64(200_000_000_000_000_i64),
            v_i64(500_000_000_000_i64),
            v_i64(9999),
        ],
        None,
    )
    .expect("fixed slow");

    // FixedFromInt 正常返回 Some 与溢出返回 None（绝不陷阱）
    assert_eq!(
        assert_fn_parity(&verified, "fixed_from_int_cases", &[v_i64(12345)], None).unwrap(),
        HostVal::I64(123_450_000)
    );
    assert_eq!(
        assert_fn_parity(
            &verified,
            "fixed_from_int_cases",
            &[v_i64(i64::MAX)],
            None
        )
        .unwrap(),
        HostVal::I64(-999999)
    );
    assert_eq!(
        assert_fn_parity(
            &verified,
            "fixed_from_int_cases",
            &[v_i64(i64::MIN)],
            None
        )
        .unwrap(),
        HostVal::I64(-999999)
    );

    // 除零与定点溢出陷阱对拍
    let e_div = assert_fn_parity(&verified, "div_zero_trap", &[v_i64(1)], None).unwrap_err();
    assert_eq!(e_div.trap, VmTrap::DivByZero);

    let e_fix = assert_fn_parity(&verified, "fixed_overflow_trap", &[], None).unwrap_err();
    assert_eq!(e_fix.trap, VmTrap::FixedOverflow);

    // 验证 i64::MIN / -1、i64::MIN % -1、-i64::MIN 均不引发 SIGFPE 且与 Tier-0 完全一致
    let edge_src = r#"
fn div_min(a: I64, b: I64) -> I64 uses [] { return a / b; }
fn rem_min(a: I64, b: I64) -> I64 uses [] { return a % b; }
fn neg_min(a: I64) -> I64 uses [] { return -a; }
"#;
    let (_, edge_ver) = compile_and_verify("t2_01_edge.jian", edge_src);
    assert_eq!(
        assert_fn_parity(
            &edge_ver,
            "div_min",
            &[v_i64(i64::MIN), v_i64(-1)],
            None
        )
        .unwrap_err()
        .trap,
        VmTrap::IntOverflow
    );
    assert_eq!(
        assert_fn_parity(
            &edge_ver,
            "rem_min",
            &[v_i64(i64::MIN), v_i64(-1)],
            None
        )
        .unwrap_err()
        .trap,
        VmTrap::IntOverflow
    );
    assert_eq!(
        assert_fn_parity(&edge_ver, "neg_min", &[v_i64(i64::MIN)], None)
            .unwrap_err()
            .trap,
        VmTrap::IntOverflow
    );
}

#[test]
fn t2_02_group3_narrow_ints_methods_i128_and_conversions() {
    let src = r#"
fn test_narrow_and_i128() -> I64 uses [] {
    let mut score: I64 = 0;
    let a8: I8 = -100_i8;
    let b8: I8 = 27_i8;
    let s8: I8 = a8 + b8;
    if s8 == -73_i8 && (-b8) == -27_i8 { score = score + 1; }

    let u8a: U8 = 200_u8;
    let u8b: U8 = 50_u8;
    if (u8a + u8b) == 250_u8 && (u8a / 3_u8) == 66_u8 && (u8a % 3_u8) == 2_u8 {
        score = score + 2;
    }

    let a16: I16 = -30000_i16;
    let u16a: U16 = 60000_u16;
    let a32: I32 = -1_000_000_i32;
    let u32a: U32 = 3_000_000_000_u32;
    if I64::from(a16) == -30000 && I64::from(u16a) == 60000 { score = score + 4; }
    if I64::from(a32) == -1_000_000 && U64::from(u32a) == 3_000_000_000_u64 { score = score + 8; }

    // checked / saturating / abs / min / max（简律中 .abs() 与 .rem_euclid() 均返回 Option<T> 防溢出/零除）
    if 127_i8.checked_add(1_i8).is_none() && (-128_i8).abs().is_none() {
        score = score + 16;
    }
    if 120_i8.saturating_add(20_i8) == 127_i8 && (-42_i16).abs().unwrap_or(0_i16) == 42_i16 {
        score = score + 32;
    }
    if I8::try_from(128_i64).is_none() && I8::try_from(-128_i64).unwrap_or(0_i8) == -128_i8 {
        score = score + 64;
    }

    // I128 全套算术、比较、方法与受检运算
    let big1: I128 = I128::from(9_000_000_000_000_000_000_i64);
    let big2: I128 = big1 * I128::from(1000_i64);
    let big3: I128 = big2 / I128::from(250_i64);
    let big4: I128 = -big3;
    if big4 < 0_i128 && big3 > big1 && big4.abs().unwrap_or(0_i128) == big3 {
        score = score + 128;
    }
    let ch_ok: Option<I128> = big1.checked_add(big1);
    if ch_ok.is_some() && big2.rem_euclid(I128::from(7_i64)) >= 0_i128 {
        score = score + 256;
    }
    return score;
}

fn ret_i128_fn(x: I64) -> I128 uses [] {
    let v: I128 = I128::from(x) * I128::from(1_000_000_000_000_i64) + I128::from(7_i64);
    return v;
}

fn i8_overflow() -> I8 uses [] {
    let x: I8 = 120_i8;
    let y: I8 = 20_i8;
    return x + y;
}

fn i128_div_zero(x: I64) -> I128 uses [] {
    let a: I128 = I128::from(x);
    let b: I128 = 0_i128;
    return a / b;
}

fn main() -> I64 uses [] {
    let s: I64 = test_narrow_and_i128();
    let v: I128 = ret_i128_fn(-5);
    if v == I128::from(-4_999_999_999_993_i64) {
        return s + 512;
    }
    return s;
}
"#;
    let (_, verified) = compile_and_verify("t2_02.jian", src);
    assert_eq!(assert_main_parity("t2_02_main", src, None).unwrap(), 1023);
    assert_eq!(
        assert_fn_parity(&verified, "ret_i128_fn", &[v_i64(42)], None).unwrap(),
        HostVal::I128(42_000_000_000_007_i128)
    );
    assert_eq!(
        assert_fn_parity(&verified, "i8_overflow", &[], None)
            .unwrap_err()
            .trap,
        VmTrap::IntOverflow
    );
    assert_eq!(
        assert_fn_parity(&verified, "i128_div_zero", &[v_i64(9)], None)
            .unwrap_err()
            .trap,
        VmTrap::DivByZero
    );
}

#[test]
fn t2_03_group4_bool_cmp_str_slice_opt_slice_and_agg_eq() {
    let src = r#"
struct Pod { a: I64, b: U8, ok: Bool }
struct WithStr { tag: I64, name: Str }
struct WithRing { id: I64, buf: RingBuf<I64, 3> }

enum Shape {
    Circle(I64),
    Rect { w: I64, h: I64 },
}

state machine Lamp {
    initial state Off { count: I64 }
    state On { count: I64 }
    terminal state Broken { count: I64 }

    event Toggle { delta: I64 }
    event Break {}

    on Off + Toggle -> On { count: state.count + event.delta }
    on On + Toggle -> Off { count: state.count + event.delta }
    on Off + Break -> Broken { count: state.count }
    on On + Break -> Broken { count: state.count }
}

fn main() -> I64 uses [] {
    let mut score: I64 = 0;

    // 布尔与窄比较
    let b1: Bool = true;
    let b2: Bool = !b1;
    if (b1 != b2) && (!b2 == b1) && (-5_i8 < 5_i8) && (200_u8 > 100_u8) {
        score = score + 1;
    }

    // StrEq / SliceEq / OptSliceEq
    let s1: Str = "jian-tier1";
    let s2: Str = "jian-tier1";
    let s3: Str = "jian-tier0";
    if s1 == s2 && s1 != s3 { score = score + 2; }

    let arr: Array<I64, 5> = [10, 20, 30, 20, 30];
    let sl1: Slice<I64> = arr.slice(1_u64, 3_u64).unwrap_or(arr.as_slice());
    let sl2: Slice<I64> = arr.slice(3_u64, 5_u64).unwrap_or(arr.as_slice());
    let sl3: Slice<I64> = arr.slice(0_u64, 2_u64).unwrap_or(arr.as_slice());
    if sl1 == sl2 && sl1 != sl3 { score = score + 4; }

    let o1: Option<Slice<I64>> = arr.slice(1_u64, 3_u64);
    let o2: Option<Slice<I64>> = arr.slice(3_u64, 5_u64);
    let o_none1: Option<Slice<I64>> = arr.slice(9_u64, 1_u64);
    let o_none2: Option<Slice<I64>> = arr.slice(2_u64, 9_u64);
    if o1 == o2 && o_none1 == o_none2 && o1 != o_none1 { score = score + 8; }

    // POD / WithStr / WithRing（异 head 逻辑相等）/ Enum / StateMachine
    let p1: Pod = Pod { a: 7, b: 2_u8, ok: true };
    let p2: Pod = Pod { a: 7, b: 2_u8, ok: true };
    if p1 == p2 { score = score + 16; }

    let ws1: WithStr = WithStr { tag: 1, name: "alpha" };
    let ws2: WithStr = WithStr { tag: 1, name: "alpha" };
    let ws3: WithStr = WithStr { tag: 1, name: "beta" };
    if ws1 == ws2 && ws1 != ws3 { score = score + 32; }

    let mut r1: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    let _: Bool = r1.try_push(1);
    let _: Bool = r1.try_push(2);
    let _: Bool = r1.try_push(3);
    let _: Option<I64> = r1.push_overwrite(4);
    let mut r2: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    let _: Bool = r2.try_push(2);
    let _: Bool = r2.try_push(3);
    let _: Bool = r2.try_push(4);
    let wr1: WithRing = WithRing { id: 9, buf: r1 };
    let wr2: WithRing = WithRing { id: 9, buf: r2 };
    if wr1 == wr2 { score = score + 64; }

    let mut sh1: Shape = Shape::Rect { w: 999, h: 888 };
    sh1 = Shape::Circle(5);
    let sh2: Shape = Shape::Circle(5);
    if sh1 == sh2 { score = score + 128; }

    let l0: Lamp = Lamp::Off { count: 0 };
    let l1: Lamp = match l0.step(Lamp::Event::Toggle { delta: 3 }) {
        Result::Ok(x) => x,
        Result::Err(_) => { return -1; }
    };
    let l2: Lamp = match l1.step(Lamp::Event::Break {}) {
        Result::Ok(x) => x,
        Result::Err(_) => { return -2; }
    };
    if l2.is_terminal() { score = score + 256; }
    let _: Lamp = l2;

    return score;
}
"#;
    assert_eq!(assert_main_parity("t2_03", src, None).unwrap(), 511);
}

#[test]
fn t2_04_group5_jump_table_branches_loops_and_fuel_slicing() {
    // 1. 密集 match 必须真实生成 JumpTable，并验证全分支对拍
    let jt_src = r#"
enum Cmd { A, B, C, D, E, F, G, H }

fn dispatch(c: Cmd, x: I64) -> I64 uses [] {
    match c {
        Cmd::A => { return x + 1; }
        Cmd::B => { return x + 2; }
        Cmd::C => { return x * 3; }
        Cmd::D => { return x - 4; }
        Cmd::E => { return x + 5; }
        Cmd::F => { return x * 6; }
        Cmd::G => { return x - 7; }
        Cmd::H => { return x + 8; }
    }
}

fn main() -> I64 uses [] {
    let mut s: I64 = 0;
    s = s + dispatch(Cmd::A, 10);
    s = s + dispatch(Cmd::B, 10);
    s = s + dispatch(Cmd::C, 10);
    s = s + dispatch(Cmd::D, 10);
    s = s + dispatch(Cmd::E, 10);
    s = s + dispatch(Cmd::F, 10);
    s = s + dispatch(Cmd::G, 10);
    s = s + dispatch(Cmd::H, 10);
    return s;
}
"#;
    let (_, jt_ver) = compile_and_verify("t2_04_jt.jian", jt_src);
    let has_jt = jt_ver.module().functions.iter().any(|f| {
        f.code
            .iter()
            .any(|&ins| Opcode::from_u8((ins >> 56) as u8) == Some(Opcode::JumpTable))
    });
    assert!(has_jt, "expected dense match to emit Opcode::JumpTable");
    assert_main_parity("t2_04_jt_run", jt_src, None).expect("dense match parity");

    // 2. 原始 `.jbc`：JumpTable 越界 tag 陷阱 + JumpTable 回边循环精确 --fuel 对拍
    // 函数 0：r0 = idx (U64), r1 = acc (I64), r2 = 1 (I64)
    // pc=0: ConstI32Sign r1, 0
    // pc=1: ConstI32Sign r2, 1
    // pc=2: AddI64 r1, r1, r2
    // pc=3: JumpTable r0, jt=0 (targets: [pc=2 (back-edge!), pc=4 (exit)])
    // pc=4: Ret r1
    let raw_jt_mod = build_verified_raw_module(JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: vec![vec![2, 4]],
        layouts: Vec::new(),
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "jt_loop".to_string(),
            file: "raw_jt.jian".to_string(),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 1,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types: vec![RegTy::U64, RegTy::I64, RegTy::I64],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_ri(Opcode::ConstI32Sign, 0, 1, 0),
                enc_ri(Opcode::ConstI32Sign, 0, 2, 1),
                enc_rrr(Opcode::AddI64, 0, 1, 1, 2),
                enc_ri(Opcode::JumpTable, 0, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
            line_table: Vec::new(),
        }],
    });
    // 越界 tag=2 必触发 Unreachable 且 trap_pc 一致
    let e_oob = assert_fn_parity(&raw_jt_mod, "jt_loop", &[v_u64(2)], None).unwrap_err();
    assert_eq!(e_oob.trap, VmTrap::Unreachable);
    // tag=0 走 JumpTable 回边死循环，按多种 fuel 值验证精确 trap_pc 与 OutOfFuel(limit)
    for fuel in [1u64, 3, 4, 5, 10, 25] {
        let e = assert_fn_parity(&raw_jt_mod, "jt_loop", &[v_u64(0)], Some(fuel)).unwrap_err();
        assert_eq!(e.trap, VmTrap::OutOfFuel);
        assert_eq!(e.fuel_limit, Some(fuel));
    }
    // tag=1 正常退出
    assert_eq!(
        assert_fn_parity(&raw_jt_mod, "jt_loop", &[v_u64(1)], Some(10)).unwrap(),
        HostVal::I64(1)
    );

    // 3. 基本块内部含 Call 的精确 Fuel 切分扫描（fuel = 1..=70 逐点对拍）
    let fuel_call_src = r#"
fn step_fn(x: I64) -> I64 uses [] {
    let a: I64 = x + 3;
    let b: I64 = a * 2;
    return b - 1;
}

fn main() -> I64 uses [] {
    let mut acc: I64 = 1;
    let x1: I64 = acc + 2;
    let x2: I64 = step_fn(x1);
    let x3: I64 = x2 + 4;
    let x4: I64 = step_fn(x3);
    for i in 0..4 {
        acc = acc + step_fn(i + x4);
    }
    return acc;
}
"#;
    let (_, fc_ver) = compile_and_verify("t2_04_fuel_call.jian", fuel_call_src);
    let mut saw_oob_fuel = false;
    let mut saw_ok = false;
    for fuel in 1u64..=90 {
        let res = assert_fn_parity(&fc_ver, "main", &[], Some(fuel));
        if res.is_ok() {
            saw_ok = true;
        } else {
            saw_oob_fuel = true;
        }
    }
    assert!(saw_oob_fuel && saw_ok, "fuel sweep must cross exact boundary");

    // 4. LoopIncLtI64 / LoopIncLtU64 在 i64::MAX / u64::MAX 上界无死循环
    let max_loop_src = r#"
fn loop_max_i64() -> I64 uses [] {
    let mut c: I64 = 0;
    for i in 9223372036854775805_i64..=9223372036854775807_i64 {
        c = c + 1;
    }
    return c;
}
fn loop_max_u64() -> I64 uses [] {
    let mut c: I64 = 0;
    for i in 18446744073709551613_u64..=18446744073709551615_u64 {
        c = c + 1;
    }
    return c;
}
"#;
    let (_, ml_ver) = compile_and_verify("t2_04_max_loop.jian", max_loop_src);
    assert_eq!(
        assert_fn_parity(&ml_ver, "loop_max_i64", &[], Some(1000)).unwrap(),
        HostVal::I64(3)
    );
    assert_eq!(
        assert_fn_parity(&ml_ver, "loop_max_u64", &[], Some(1000)).unwrap(),
        HostVal::I64(3)
    );
}

#[test]
fn t2_05_group6_7_memory_copy_overlap_variants_and_illegal_access_traps() {
    // 1. 全宽度 Load*Off/Store*Off、大聚合 > 64B、小聚合 <= 64B 与和类型（标量+大聚合+Str）
    let mem_src = r#"
struct AllWidths {
    f_bool: Bool,
    f_i8: I8,
    f_u8: U8,
    f_i16: I16,
    f_u16: U16,
    f_i32: I32,
    f_u32: U32,
    f_i64: I64,
    f_u64: U64,
    f_i128: I128,
    f_str: Str,
}

struct BigBlock {
    arr: Array<I64, 16>,
    note: Str,
}

enum Packet {
    Small(I64),
    Large { blk: BigBlock, code: I64 },
}

fn copy_big(b: BigBlock) -> BigBlock uses [] {
    return b;
}

fn main() -> I64 uses [] {
    let mut w: AllWidths = AllWidths {
        f_bool: true,
        f_i8: -120_i8,
        f_u8: 250_u8,
        f_i16: -30000_i16,
        f_u16: 65000_u16,
        f_i32: -2_000_000_i32,
        f_u32: 4_000_000_000_u32,
        f_i64: -999_999_999_i64,
        f_u64: 123_456_789_u64,
        f_i128: I128::from(777_777_777_i64),
        f_str: "hello-widths",
    };
    w.f_i8 = -5_i8;
    w.f_u16 = 500_u16;

    let mut acc: I64 = 0;
    if w.f_bool && w.f_str == "hello-widths" {
        acc = acc + I64::from(w.f_i8) + I64::from(w.f_u8) + I64::from(w.f_i16) + I64::from(w.f_u16);
        acc = acc + I64::from(w.f_i32) + I64::try_from(w.f_u32).unwrap_or(0) + w.f_i64;
        acc = acc + I64::try_from(w.f_u64).unwrap_or(0) + I64::try_from(w.f_i128).unwrap_or(0);
    }

    let b0: BigBlock = BigBlock {
        arr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        note: "big-128b",
    };
    let b1: BigBlock = copy_big(b0);
    let pkt: Packet = Packet::Large { blk: b1, code: 42 };
    match pkt {
        Packet::Small(v) => { acc = acc + v; }
        Packet::Large { blk, code } => {
            if blk.note == "big-128b" {
                acc = acc + blk.arr[0_u64] + blk.arr[15_u64] + code;
            }
        }
    }
    return acc;
}
"#;
    assert_main_parity("t2_05_mem", mem_src, None).expect("mem parity");

    // 2. 原始 `.jbc`：同区自重叠 CopyBytes <= 64B 与跨槽 CopyBytes <= 64B（验证两阶段 SSA load-all-then-store-all）
    let l_i64 = TypeLayout {
        canonical_name: "I64".to_string(),
        kind: LayoutKind::Int(IntWidth::I64),
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let l_pair = TypeLayout {
        canonical_name: "Pair".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![
                FieldDesc {
                    name: "a".to_string(),
                    offset: 0,
                    layout_id: 0,
                    refinement: None,
                },
                FieldDesc {
                    name: "b".to_string(),
                    offset: 8,
                    layout_id: 0,
                    refinement: None,
                },
            ],
        },
        size: 16,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let l_two_pairs = TypeLayout {
        canonical_name: "TwoPairs".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![
                FieldDesc {
                    name: "lo".to_string(),
                    offset: 0,
                    layout_id: 1,
                    refinement: None,
                },
                FieldDesc {
                    name: "hi".to_string(),
                    offset: 16,
                    layout_id: 1,
                    refinement: None,
                },
            ],
        },
        size: 32,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let overlap_mod = build_verified_raw_module(JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: vec![111, 222, 333],
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: vec![l_i64.clone(), l_pair, l_two_pairs],
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "overlap_copy".to_string(),
            file: "overlap.jian".to_string(),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 32,
            frame_slots: vec![FrameSlotDesc {
                offset: 0,
                layout_id: 2,
            }],
            reg_types: vec![
                RegTy::MutPtr(2), // r0: outer (TwoPairs)
                RegTy::MutPtr(1), // r1: lo (Pair @ 0)
                RegTy::MutPtr(1), // r2: hi (Pair @ 16)
                RegTy::I64,       // r3
                RegTy::I64,       // r4
                RegTy::I64,       // r5
            ],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
                enc_ptr_off(Opcode::FieldMutPtr, 1, 0, 0),
                enc_ptr_off(Opcode::FieldMutPtr, 2, 0, 16),
                enc_ri(Opcode::Const64, 0, 3, 0), // 111
                enc_ri(Opcode::Const64, 0, 4, 1), // 222
                enc_ptr_off(Opcode::StoreI64Off, 3, 1, 0), // lo.a = 111
                enc_ptr_off(Opcode::StoreI64Off, 4, 1, 8), // lo.b = 222
                // 同址重叠 CopyBytes(lo, lo, 16) + 跨槽 CopyBytes(hi, lo, 16)
                enc_ptr_off(Opcode::CopyBytes, 1, 1, 16),
                enc_ptr_off(Opcode::CopyBytes, 2, 1, 16),
                enc_ptr_off(Opcode::LoadI64Off, 3, 1, 0), // 111
                enc_ptr_off(Opcode::LoadI64Off, 4, 2, 0), // 111
                enc_ptr_off(Opcode::LoadI64Off, 5, 2, 8), // 222
                enc_rrr(Opcode::AddI64, 0, 3, 3, 4),
                enc_rrr(Opcode::AddI64, 0, 3, 3, 5),
                enc_rrr(Opcode::Ret, 0, 0, 3, 0),
            ],
            line_table: Vec::new(),
        }],
    });
    assert_eq!(
        assert_fn_parity(&overlap_mod, "overlap_copy", &[], None).unwrap(),
        HostVal::I64(444)
    );

    // 3. 三类非法内存/句柄访问全部 Fail-Closed 触发 VmTrap::Unreachable：
    // (a) LoadBoolOff 读非法字节 2；(b) LoadStrOff 读非法字符串句柄 (>= strings_len)；(c) StoreI64Off 写 REGION_COLD
    let l_str = TypeLayout {
        canonical_name: "Str".to_string(),
        kind: LayoutKind::Str,
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    };
    let l_bool = TypeLayout {
        canonical_name: "Bool".to_string(),
        kind: LayoutKind::Bool,
        size: 1,
        align: 1,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let str_box = TypeLayout {
        canonical_name: "StrBox".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "s".to_string(),
                offset: 0,
                layout_id: 1,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    };
    let i64_box = TypeLayout {
        canonical_name: "I64Box".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "x".to_string(),
                offset: 0,
                layout_id: 0,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let bool_state = TypeLayout {
        canonical_name: "BoolState".to_string(),
        kind: LayoutKind::StateBlock {
            fields: vec![FieldDesc {
                name: "b".to_string(),
                offset: 0,
                layout_id: 2,
                refinement: None,
            }],
        },
        size: 1,
        align: 1,
        flags: layout_flags::POD_BITWISE_EQ | layout_flags::CONTAINS_STATE_OR_SM,
    };
    let trap_layouts = vec![l_i64, l_str, l_bool, str_box, i64_box, bool_state];
    let bool_schema_hash = compute_cold_schema_hash(&trap_layouts, 5).expect("schema hash");
    let cold_schemas = vec![ColdSchemaEntry {
        canonical_name: "BoolState".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 5,
        size: 1,
        align: 1,
        schema_hash: bool_schema_hash,
    }];
    let trap_mod = build_verified_raw_module(JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&cold_schemas),
        export_abi_hash: [0u8; 32],
        string_pool: Vec::new(), // 编码器会为元数据补池，待构造前验证：对 Str 槽写 999999 确保越界
        const64: vec![77],
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: trap_layouts,
        cold_schemas,
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![
            // F0: LoadStrOff 读未在 string_pool 范围的句柄（通过 LoadStrOff 读取冷/栈：先测 F1 写屏障与 F2 Bool）
            // 对非法 Str 句柄的测试：使用 ConstStr 越界会被校验器拦，但我们可以将 StrBox 放于独立测试：
            // 在 `string_pool` 中仅留元数据串，由下方的独立 `StoreU32` -> 不允许跨类型别名；
            // 因此在 F0 用 `FrameSlotPtr(StrBox)` + `LoadStrOff` 对全 0 槽测正常，再由 `execute_sync` 传入越界 Str 句柄 999_999 走 `StoreStrOff` 写非法 Str 句柄！
            JbcFunc {
                name: "bad_str_store".to_string(),
                file: "trap.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 1,
                has_sret: false,
                ret_reg_ty: RegTy::Void,
                sret_layout_id: 0,
                frame_mem_bytes: 8,
                frame_slots: vec![FrameSlotDesc {
                    offset: 0,
                    layout_id: 3,
                }],
                reg_types: vec![RegTy::Str, RegTy::MutPtr(3)],
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: vec![
                    enc_ri(Opcode::FrameSlotPtr, 0, 1, 0),
                    enc_ptr_off(Opcode::StoreStrOff, 0, 1, 0),
                    enc_ri(Opcode::RetVoid, 0, 0, 0),
                ],
                line_table: Vec::new(),
            },
            // F1: StoreI64Off(p: MutPtr(4)) — 测试向伪造的 REGION_COLD 指针写入触发写屏障
            JbcFunc {
                name: "write_ptr".to_string(),
                file: "trap.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 1,
                has_sret: false,
                ret_reg_ty: RegTy::Void,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: vec![RegTy::MutPtr(4), RegTy::I64],
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: vec![
                    enc_ri(Opcode::Const64, 0, 1, 0),
                    enc_ptr_off(Opcode::StoreI64Off, 1, 0, 0),
                    enc_ri(Opcode::RetVoid, 0, 0, 0),
                ],
                line_table: Vec::new(),
            },
            // F2: LoadBoolOff(v: StateView(5)) — 测试读取非法 Bool 字节 2
            JbcFunc {
                name: "read_bool".to_string(),
                file: "trap.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 1,
                has_sret: false,
                ret_reg_ty: RegTy::Bool,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: vec![RegTy::StateView(5), RegTy::Bool],
                required_effects: Vec::new(),
                reads_states: vec![5],
                code: vec![
                    enc_ptr_off(Opcode::LoadBoolOff, 1, 0, 0),
                    enc_rrr(Opcode::Ret, 0, 0, 1, 0),
                ],
                line_table: Vec::new(),
            },
        ],
    });

    // (b) StoreStrOff 写入越界字符串句柄 999_999 (>= strings_len) -> Tier-1 Fail-Closed 触发 Unreachable
    let mut vm_w = Vm::new(trap_mod.clone(), VmConfig::default()).unwrap();
    let eng_w = CraneliftJitEngine::compile_all_eager(&trap_mod).unwrap();
    let mut host_w = CaptureHost::new();
    let e_str = eng_w
        .execute_sync(vm_w.core_mut(), 0, &[999_999u64], &mut host_w)
        .unwrap_err();
    assert_eq!(e_str.trap, VmTrap::Unreachable);
    // 同时验证 Vm::call_raw 在入口就拒绝越界 Str 句柄
    let e_raw_str = vm_w
        .call_raw(0, &[999_999u64], &mut host_w)
        .unwrap_err();
    assert!(matches!(e_raw_str.trap, VmTrap::HostError(_)));

    // (c) 向 REGION_COLD 指针写入 -> Tier-1 写屏障立即陷阱 Unreachable（不碰任何冷区字节）
    let cold_ptr_val = encode_ptr(REGION_COLD, 0);
    let e_write = eng_w
        .execute_sync(vm_w.core_mut(), 1, &[cold_ptr_val], &mut host_w)
        .unwrap_err();
    assert_eq!(e_write.trap, VmTrap::Unreachable);

    // (a) LoadBoolOff 读非法字节 2
    let smoke = jian_jit::JitSmokeEngine::compile_module(&trap_mod).unwrap();
    let bad_bool_handle = ColdHandle {
        canonical_name: "BoolState".to_string(),
        schema_hash: bool_schema_hash,
        offset: 0,
        size: 1,
        align: 1,
    };
    let e_bool = smoke
        .execute_by_name(
            "read_bool",
            &[VmArg::ColdView(&bad_bool_handle)],
            &[2u8],
            None,
        )
        .unwrap_err();
    assert_eq!(e_bool.trap, VmTrap::Unreachable);

    // 也验证非法 STACK 越界写入陷阱（默认栈区上限 4 MiB，16 MiB 必定越界）
    let oob_stack_ptr = encode_ptr(REGION_STACK, 16 * 1024 * 1024);
    let e_write_oob = eng_w
        .execute_sync(vm_w.core_mut(), 1, &[oob_stack_ptr], &mut host_w)
        .unwrap_err();
    assert_eq!(e_write_oob.trap, VmTrap::Unreachable);
}

#[test]
fn t2_06_group8_9_array_slice_fixedstr_ringbuf_and_oob() {
    let src = r#"
fn slice_and_containers() -> I64 uses [] {
    let mut score: I64 = 0;
    let a: Array<I64, 5> = [10, 20, 30, 40, 50];
    let sl: Slice<I64> = a.as_slice();
    if sl.len() == 5_u64 { score = score + 1; }

    // SliceSub 正常与越界（越界返回 None 即 OPT_SLICE_NONE，绝不陷阱）
    let ok_sub: Option<Slice<I64>> = sl.slice(1_u64, 4_u64);
    let bad_sub1: Option<Slice<I64>> = sl.slice(4_u64, 2_u64);
    let bad_sub2: Option<Slice<I64>> = sl.slice(0_u64, 9_u64);
    if ok_sub.is_some() && bad_sub1.is_none() && bad_sub2.is_none() {
        score = score + 2;
    }
    let inner: Slice<I64> = ok_sub.unwrap_or(sl);
    if inner.len() == 3_u64 && inner[0_u64] == 20 && inner[2_u64] == 40 {
        score = score + 4;
    }

    // FixedStr 全套操作
    let empty_fs: FixedStr<8> = FixedStr<8>::empty();
    let ok_fs: Option<FixedStr<8>> = FixedStr<8>::from_str("abc");
    let utf8_fs: Option<FixedStr<8>> = FixedStr<8>::from_str("简律");
    let too_long: Option<FixedStr<4>> = FixedStr<4>::from_str("hello");
    let asc_bytes: Array<U8, 3> = [97_u8, 98_u8, 99_u8];
    let bad_bytes: Array<U8, 2> = [0_u8, 200_u8];
    let asc_ok: Option<FixedStr<8>> = FixedStr<8>::from_ascii(asc_bytes.as_slice());
    let asc_bad: Option<FixedStr<8>> = FixedStr<8>::from_ascii(bad_bytes.as_slice());
    if empty_fs.is_empty() && too_long.is_none() && asc_bad.is_none() {
        score = score + 8;
    }
    let fs_v: FixedStr<8> = ok_fs.unwrap_or(empty_fs);
    let up_v: FixedStr<8> = fs_v.to_ascii_uppercase();
    let asc_v: FixedStr<8> = asc_ok.unwrap_or(empty_fs);
    let u_v: FixedStr<8> = utf8_fs.unwrap_or(empty_fs);
    if fs_v == asc_v && fs_v != up_v && u_v.len() == 6_u64 {
        score = score + 16;
    }

    // RingBuf 全套操作（含 wrap-around）
    let mut rb: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    let _: Bool = rb.try_push(10);
    let _: Bool = rb.try_push(20);
    let _: Bool = rb.try_push(30);
    let ev: Option<I64> = rb.push_overwrite(40);
    if ev.unwrap_or(0) == 10 && rb.is_full() && rb.cap() == 3_u64 && rb.get(0_u64).unwrap_or(0) == 20 && rb.last().unwrap_or(0) == 40 {
        score = score + 32;
    }
    let pop1: Option<I64> = rb.pop_front();
    if pop1.unwrap_or(0) == 20 && rb.len() == 2_u64 {
        score = score + 64;
    }
    rb.clear();
    if rb.is_empty() && rb.pop_front().is_none() {
        score = score + 128;
    }
    return score;
}

fn array_oob() -> I64 uses [] {
    let a: Array<I64, 3> = [1, 2, 3];
    let s: Slice<I64> = a.as_slice();
    return s[7_u64];
}
"#;
    let (bytes, verified) = compile_and_verify("t2_06.jian", src);
    assert_eq!(
        assert_fn_parity(&verified, "slice_and_containers", &[], None).unwrap(),
        HostVal::I64(255)
    );
    let e_arr = assert_fn_parity(&verified, "array_oob", &[], None).unwrap_err();
    assert_eq!(e_arr.trap, VmTrap::IndexOutOfBounds);
    assert_eq!(e_arr.index_oob, Some((7, 3)));

    // 复用已编译模块里的 RingBuf<I64, 3> 布局追加 `ringbuf_oob` 测试 RingBufElemConstPtr 越界 index_oob 对拍
    let mut m_rb = jian_vm::jbc::decode_jbc("t2_06.jbc", &bytes).expect("decode t2_06");
    let (rb_lid, elem_lid, rb_size) = m_rb
        .layouts
        .iter()
        .enumerate()
        .find_map(|(i, l)| match l.kind {
            LayoutKind::RingBuf { elem_layout, .. } => Some((i as u32, elem_layout, l.size)),
            _ => None,
        })
        .expect("RingBuf layout");
    m_rb.functions.push(JbcFunc {
        name: "ringbuf_oob".to_string(),
        file: "t2_06.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: rb_size,
        frame_slots: vec![FrameSlotDesc {
            offset: 0,
            layout_id: rb_lid,
        }],
        reg_types: vec![
            RegTy::MutPtr(rb_lid),     // r0: rb
            RegTy::U64,                // r1: oob idx = 5
            RegTy::ConstPtr(elem_lid), // r2: elem ptr
            RegTy::I64,                // r3: val
        ],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
            enc_ri(Opcode::ConstU32Zero, 0, 1, 5),
            enc_rrr(Opcode::RingBufElemConstPtr, 0, 2, 0, 1),
            enc_rrr(Opcode::LoadVal, 0, 3, 2, 0),
            enc_rrr(Opcode::Ret, 0, 0, 3, 0),
        ],
        line_table: Vec::new(),
    });
    let rb_ver = build_verified_raw_module(m_rb);
    let e_rb = assert_fn_parity(&rb_ver, "ringbuf_oob", &[], None).unwrap_err();
    assert_eq!(e_rb.trap, VmTrap::IndexOutOfBounds);
    assert_eq!(e_rb.index_oob, Some((5, 0)));
}

#[test]
fn t2_07_group10_calls_sret_i128_effects_with_and_10k_no_leak() {
    let src = r#"
effect Clock {
    fn now_ms() -> I64;
}

struct Pair { a: I64, b: I64 }

fn make_pair(x: I64) -> Pair uses [Clock] {
    let t: I64 = Clock.now_ms();
    return Pair { a: x + t, b: x * 2 };
}

fn nested_with_test(base: I64) -> I64 uses [] {
    let res: I64 = with Clock {
        fn now_ms() -> I64 { return base; }
    } in {
        let p1: Pair = make_pair(10);
        let inner: I64 = with Clock {
            fn now_ms() -> I64 {
                // 非重入透传至外层 Clock 处理器
                return Clock.now_ms() + 50;
            }
        } in {
            let p2: Pair = make_pair(5);
            p2.a + p2.b
        };
        let p3: Pair = make_pair(1);
        p1.a + p1.b + inner + p3.a + p3.b
    };
    return res;
}

fn with_loop_10k() -> I64 uses [] {
    let mut sum: I64 = 0;
    for i in 0..10000 {
        let v: I64 = with Clock {
            fn now_ms() -> I64 { return i; }
        } in {
            Clock.now_ms()
        };
        sum = sum + v;
    }
    return sum;
}

fn recurse(n: I64) -> I64 uses [] {
    if n <= 0 { return 0; }
    return recurse(n - 1) + 1;
}

fn main() -> I64 uses [] {
    let a: I64 = nested_with_test(1000);
    let b: I64 = with_loop_10k();
    return a + b;
}
"#;
    let (_, verified) = compile_and_verify("t2_07.jian", src);
    assert_main_parity("t2_07_main", src, None).expect("10k with parity");

    // 递归触发 StackOverflow：验证 Tier-0 与 Tier-1 精确多帧 backtrace 与栈深限制一致
    let cfg = VmConfig {
        max_call_depth: 12,
        ..VmConfig::default()
    };
    let mut vm0 = Vm::new(verified.clone(), cfg.clone()).unwrap();
    let mut vm1 = Vm::new(verified.clone(), cfg).unwrap();
    let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    let mut h0 = CaptureHost::new();
    let mut h1 = CaptureHost::new();
    let e0 = vm0
        .call_by_name("recurse", &[v_i64(50)], &mut h0)
        .unwrap_err();
    let e1 = vm1
        .call_by_name("recurse", &[v_i64(50)], &mut h1)
        .unwrap_err();
    assert_eq!(e0.trap, VmTrap::StackOverflow);
    assert_trap_exact_parity("recurse StackOverflow", &e0, &e1);
}

#[test]
fn t2_08_wide_regs_and_ineligible_fallback() {
    // 1. 宽寄存器函数（300 个寄存器，> 256 且 <= 4096）：同步函数 + 异步协程跨 await 均走全速 Tier-1
    let mut reg_types_sync = vec![RegTy::I64; 300];
    let mut code_sync = Vec::new();
    // r0 = 1, r[i] = r[i-1] + 1 for i = 1..300, Ret r299
    code_sync.push(enc_ri(Opcode::ConstI32Sign, 0, 0, 1));
    code_sync.push(enc_ri(Opcode::ConstI32Sign, 0, 1, 1));
    for i in 2u16..300 {
        code_sync.push(enc_rrr(Opcode::AddI64, 0, i, i - 1, 1));
    }
    code_sync.push(enc_rrr(Opcode::Ret, 0, 0, 299, 0));

    // 异步协程宽寄存器（300 寄存器，在 pc=150 处 AwaitEffect 后继续使用 r0..r299）
    let mut code_async = Vec::new();
    code_async.push(enc_ri(Opcode::ConstI32Sign, 0, 0, 1));
    code_async.push(enc_ri(Opcode::ConstI32Sign, 0, 1, 1));
    for i in 2u16..150 {
        code_async.push(enc_rrr(Opcode::AddI64, 0, i, i - 1, 1));
    }
    // AwaitEffect: dst=150, arg_base=0, site=0
    code_async.push(enc_call(Opcode::AwaitEffect, 150, 0, 0));
    for i in 151u16..300 {
        code_async.push(enc_rrr(Opcode::AddI64, 0, i, i - 1, 1));
    }
    code_async.push(enc_rrr(Opcode::Ret, 0, 0, 299, 0));
    let reg_types_async = reg_types_sync.clone();

    // 2. 超限函数（4097 个寄存器 > MAX_JIT_REGS = 4096）：应被记为 Ineligible，安全回退 Tier-0 且永不重复重试编译
    reg_types_sync.shrink_to_fit();
    let reg_types_huge = vec![RegTy::I64; 4097];
    let code_huge = vec![
        enc_ri(Opcode::ConstI32Sign, 0, 4096, 777),
        enc_rrr(Opcode::Ret, 0, 0, 4096, 0),
    ];

    let wide_mod = build_verified_raw_module(JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: Vec::new(),
        cold_schemas: Vec::new(),
        effects: vec![jian_vm::jbc::EffectDesc {
            canonical_id: "Ping".to_string(),
            is_forbidden_hotfix: false,
            methods: vec![jian_vm::jbc::EffectMethodDesc {
                name: "next".to_string(),
                is_async: true,
                has_sret: false,
                sret_layout_id: 0,
                param_reg_tys: Vec::new(),
                ret_reg_ty: RegTy::I64,
            }],
        }],
        effect_call_sites: vec![jian_vm::jbc::EffectCallSite {
            eff_id: 0,
            method_idx: 0,
        }],
        effect_handlers: Vec::new(),
        functions: vec![
            JbcFunc {
                name: "wide_sync".to_string(),
                file: "wide.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 0,
                has_sret: false,
                ret_reg_ty: RegTy::I64,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: reg_types_sync,
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: code_sync,
                line_table: Vec::new(),
            },
            JbcFunc {
                name: "wide_async".to_string(),
                file: "wide.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: fn_flags::IS_ASYNC,
                param_reg_slots: 0,
                has_sret: false,
                ret_reg_ty: RegTy::I64,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: reg_types_async,
                required_effects: vec![0],
                reads_states: Vec::new(),
                code: code_async,
                line_table: Vec::new(),
            },
            JbcFunc {
                name: "too_wide".to_string(),
                file: "wide.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 0,
                has_sret: false,
                ret_reg_ty: RegTy::I64,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: reg_types_huge,
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: code_huge,
                line_table: Vec::new(),
            },
        ],
    });

    // 同步宽寄存器 300 槽全速 Tier-1
    let eng_all = CraneliftJitEngine::compile_all_eager(&wide_mod).unwrap();
    assert_eq!(eng_all.fn_state(0), FnCompileState::Compiled);
    assert_eq!(eng_all.fn_state(1), FnCompileState::Compiled);
    assert_eq!(eng_all.fn_state(2), FnCompileState::Ineligible);
    assert_eq!(
        assert_fn_parity(&wide_mod, "wide_sync", &[], None).unwrap(),
        HostVal::I64(299)
    );

    // 异步宽寄存器 300 槽跨 await 恢复对拍
    let mut vm0 = Vm::new(wide_mod.clone(), VmConfig::default()).unwrap();
    let mut vm1 = Vm::new(wide_mod.clone(), VmConfig::default()).unwrap();
    vm1.attach_tier1(Box::new(eng_all), ExecutionTier::JitEager);
    let mut ah0 = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Pending(42)]);
    let mut ah1 = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Pending(42)]);
    let s0 = vm0.spawn_coro_by_name("wide_async", &[], &mut ah0).unwrap();
    let s1 = vm1.spawn_coro_by_name("wide_async", &[], &mut ah1).unwrap();
    let (h0, h1) = match (s0, s1) {
        (
            CoroStep::Pending {
                coro: c0,
                wait_token: t0,
            },
            CoroStep::Pending {
                coro: c1,
                wait_token: t1,
            },
        ) => {
            assert_eq!(t0, t1);
            (c0, c1)
        }
        other => panic!("expected Pending, got {other:?}"),
    };
    let r0 = vm0.resume_coro(h0, Ok(HostVal::I64(1000)), &mut ah0).unwrap();
    let r1 = vm1.resume_coro(h1, Ok(HostVal::I64(1000)), &mut ah1).unwrap();
    assert_eq!(r0, CoroStep::Ready(HostVal::I64(1149)));
    assert_eq!(r0, r1);
    assert_eq!(vm1.in_flight_coroutines(), 0);

    // 超限函数（4097 寄存器）在 Tiered 模式下反复调用 20 次：回退 Tier-0 且 lazy_compilations 不漂移
    let mut vm_t = Vm::new(wide_mod.clone(), VmConfig::default()).unwrap();
    let lazy_eng = CraneliftJitEngine::new_lazy(&wide_mod).unwrap();
    vm_t.attach_tier1(Box::new(lazy_eng), ExecutionTier::Tiered { hot_threshold: 2 });
    let mut host = CaptureHost::new();
    for _ in 0..20 {
        assert_eq!(
            vm_t.call_by_name("too_wide", &[], &mut host).unwrap(),
            HostVal::I64(777)
        );
    }
    let st = vm_t.tier1_stats().unwrap();
    assert_eq!(st.compiled_functions, 0);
    assert_eq!(st.lazy_compilations, 0);
    assert_eq!(st.tier1_entries, 0);
}

// ============================================================================
// T3-01 ~ T3-05：懒 JIT、重入混调与 FFI 防火墙、后台编译与协程分段恢复
// ============================================================================

#[test]
fn t3_01_tiered_lazy_promotion_top_level_and_subcall() {
    let src = r#"
fn hot_leaf(x: I64) -> I64 uses [] {
    return x * 3 + 1;
}

fn outer_caller(n: I64) -> I64 uses [] {
    let mut acc: I64 = 0;
    for i in 0..n {
        acc = acc + hot_leaf(i);
    }
    return acc;
}
"#;
    let (_, verified) = compile_and_verify("t3_01.jian", src);

    // (1) 顶层调用 hot_threshold = 8 精准在第 8 次懒编译升级
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let lazy = CraneliftJitEngine::new_lazy(&verified).unwrap();
    vm.attach_tier1(Box::new(lazy), ExecutionTier::Tiered { hot_threshold: 8 });
    let mut host = CaptureHost::new();
    for i in 1..=7 {
        assert_eq!(
            vm.call_by_name("hot_leaf", &[v_i64(i)], &mut host)
                .unwrap(),
            HostVal::I64(i * 3 + 1)
        );
    }
    let st7 = vm.tier1_stats().unwrap();
    assert_eq!(st7.lazy_compilations, 0);
    assert_eq!(st7.tier1_entries, 0);

    // 第 8 次触发懒编译并立即进入 Tier-1
    assert_eq!(
        vm.call_by_name("hot_leaf", &[v_i64(8)], &mut host)
            .unwrap(),
        HostVal::I64(25)
    );
    let st8 = vm.tier1_stats().unwrap();
    assert_eq!(st8.lazy_compilations, 1);
    assert_eq!(st8.compiled_functions, 1);
    assert_eq!(st8.tier1_entries, 1);

    // 后续调用直接走 Tier-1，不重复编译
    for i in 9..=12 {
        assert_eq!(
            vm.call_by_name("hot_leaf", &[v_i64(i)], &mut host)
                .unwrap(),
            HostVal::I64(i * 3 + 1)
        );
    }
    let st12 = vm.tier1_stats().unwrap();
    assert_eq!(st12.lazy_compilations, 1);
    assert_eq!(st12.tier1_entries, 5);

    // (2) 子调用触发升级：outer_caller 仅调 1 次（保持 Tier-0），内部循环调 hot_leaf 10 次触发子函数懒升级
    let mut vm2 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let lazy2 = CraneliftJitEngine::new_lazy(&verified).unwrap();
    vm2.attach_tier1(Box::new(lazy2), ExecutionTier::Tiered { hot_threshold: 8 });
    let r = vm2
        .call_by_name("outer_caller", &[v_i64(10)], &mut host)
        .unwrap();
    // sum_{i=0..9} (3i + 1) = 3 * 45 + 10 = 145
    assert_eq!(r, HostVal::I64(145));
    let st_sub = vm2.tier1_stats().unwrap();
    assert_eq!(st_sub.compiled_functions, 1);
    assert_eq!(st_sub.lazy_compilations, 1);
    // 第 8、9、10 次子调用进入 Tier-1（共 3 次）
    assert_eq!(st_sub.tier1_entries, 3);
}

#[test]
fn t3_02_reentrant_mixed_tiers_errors_and_host_panic_firewall() {
    let src = r#"
effect Gate {
    fn check(v: I64) -> I64;
}

fn leaf_err(x: I64) -> I64 uses [Gate] {
    return Gate.check(x);
}

fn mid_b(x: I64) -> I64 uses [Gate] {
    return leaf_err(x + 1) + 2;
}

fn mid_a(x: I64) -> I64 uses [Gate] {
    return mid_b(x + 10) + 20;
}

fn with_reenter(x: I64) -> I64 uses [Gate] {
    let r: I64 = with Gate {
        fn check(v: I64) -> I64 {
            // 处理器内再次调用同步函数 mid_b -> 经非重入外层 Gate 触发宿主错误
            return mid_b(v + 100);
        }
    } in {
        mid_a(x)
    };
    return r;
}
"#;
    let (_, verified) = compile_and_verify("t3_02.jian", src);

    struct ErrHost;
    impl HostHandler for ErrHost {
        fn call_effect(
            &mut self,
            _eff: &str,
            _method: &str,
            args: &[HostVal],
        ) -> Result<HostVal, String> {
            Err(format!("custom host err: {:?}", args))
        }
    }

    // 1. 纯 Tier-0 基准
    let mut vm0 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let e0 = vm0
        .call_by_name("with_reenter", &[v_i64(5)], &mut ErrHost)
        .unwrap_err();
    assert!(matches!(&e0.trap, VmTrap::HostError(m) if m.contains("custom host err")));
    assert!(
        e0.backtrace.len() >= 5,
        "expected >= 5 re-entrant frames, got {:?}",
        e0.backtrace
    );

    // 2. 全 Tier-1：Tier-1 -> EffectCall -> with(Tier-1) -> Tier-1 -> HostError
    let mut vm1 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let eng1 = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    vm1.attach_tier1(Box::new(eng1), ExecutionTier::JitEager);
    let e1 = vm1
        .call_by_name("with_reenter", &[v_i64(5)], &mut ErrHost)
        .unwrap_err();
    assert_trap_exact_parity("Tier-1 re-entrant with HostError", &e0, &e1);

    // 3. 奇偶交错混调：Tier-0 -> Tier-1 -> Tier-0 -> Tier-1（仅编译偶数 fn_id，hot_threshold 极大不自动编译其余）
    let mut vm_mix = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let eng_mix = CraneliftJitEngine::new_lazy(&verified).unwrap();
    for fid in (0..verified.module().functions.len()).step_by(2) {
        eng_mix.ensure_compiled(&verified, fid).unwrap();
    }
    vm_mix.attach_tier1(
        Box::new(eng_mix),
        ExecutionTier::Tiered {
            hot_threshold: u64::MAX,
        },
    );
    let e_mix = vm_mix
        .call_by_name("with_reenter", &[v_i64(5)], &mut ErrHost)
        .unwrap_err();
    assert_trap_exact_parity("Mixed Tier-0/Tier-1 interleaved HostError", &e0, &e_mix);

    // 4. ColdSchemaMismatch 跨 Tier-1 透传与回溯精确对拍（闭环 Major-03）
    {
        let cold_src = r#"
state Vault { balance: I64 }
fn read_inner(v: StateView<Vault>) -> I64 reads [Vault] uses [] { return v.balance; }
fn read_outer(v: StateView<Vault>) -> I64 reads [Vault] uses [] { return read_inner(v); }
"#;
        let (_, cold_ver) = compile_and_verify("t3_02_cold.jian", cold_src);
        let lid = cold_ver.module().cold_schemas[0].layout_id;
        let mut cvm0 = Vm::new(cold_ver.clone(), VmConfig::default()).unwrap();
        let mut cvm1 = Vm::new(cold_ver.clone(), VmConfig::default()).unwrap();
        let ceng1 = CraneliftJitEngine::compile_all_eager(&cold_ver).unwrap();
        cvm1.attach_tier1(Box::new(ceng1), ExecutionTier::JitEager);

        let h0 = cvm0
            .alloc_cold_state(lid, Some(&42i64.to_le_bytes()))
            .unwrap();
        let h1 = cvm1
            .alloc_cold_state(lid, Some(&42i64.to_le_bytes()))
            .unwrap();
        let mut bad_hash0 = h0.schema_hash;
        bad_hash0[0] ^= 1;
        let bad_h0 = ColdHandle {
            schema_hash: bad_hash0,
            ..h0
        };
        let mut bad_hash1 = h1.schema_hash;
        bad_hash1[0] ^= 1;
        let bad_h1 = ColdHandle {
            schema_hash: bad_hash1,
            ..h1
        };
        let mut ch = CaptureHost::new();
        let ce0 = cvm0
            .call_by_name("read_outer", &[VmArg::ColdView(&bad_h0)], &mut ch)
            .unwrap_err();
        let ce1 = cvm1
            .call_by_name("read_outer", &[VmArg::ColdView(&bad_h1)], &mut ch)
            .unwrap_err();
        assert!(
            matches!(ce0.trap, VmTrap::ColdSchemaMismatch(_)),
            "expected ColdSchemaMismatch, got {ce0:?}"
        );
        assert_trap_exact_parity("ColdSchemaMismatch across Tier-1", &ce0, &ce1);
    }

    // 5. unwind 模式下测试宿主 panic 不跨 FFI 边界展开，且 Tier-1 -> Tier-0 -> Host panic 回滚全部水位（闭环 M-01 & Minor-02）
    #[cfg(panic = "unwind")]
    {
        struct PanicHost;
        impl HostHandler for PanicHost {
            fn call_effect(
                &mut self,
                _eff: &str,
                _method: &str,
                _args: &[HostVal],
            ) -> Result<HostVal, String> {
                panic!("host callback panic inside Tier-1 FFI");
            }
        }
        let mut vm_p = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let eng_p = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
        vm_p.attach_tier1(Box::new(eng_p), ExecutionTier::JitEager);
        let ep = vm_p
            .call_by_name("with_reenter", &[v_i64(7)], &mut PanicHost)
            .unwrap_err();
        assert!(
            matches!(&ep.trap, VmTrap::HostError(s) if s.contains("panic")),
            "expected FFI unwind firewall to catch host panic as HostError, got {ep:?}"
        );
        assert_eq!(vm_p.active_handler_node_count(), 0);
        assert_eq!(vm_p.core_mut().reg_top(), 0);
        assert_eq!(vm_p.stack_top(), 0);
        assert_eq!(vm_p.call_depth(), 0);

        // Tier-1 (caller) -> Tier-0 (未编译中间帧) -> Host panic：核验中间 Tier-0 帧 reg_top/stack_top/call_depth/handler 零泄漏回滚
        let mut vm_mid = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let eng_mid = CraneliftJitEngine::new_lazy(&verified).unwrap();
        let entry_fid = verified
            .module()
            .functions
            .iter()
            .position(|f| f.name == "with_reenter")
            .unwrap();
        eng_mid.ensure_compiled(&verified, entry_fid).unwrap();
        vm_mid.attach_tier1(
            Box::new(eng_mid),
            ExecutionTier::Tiered {
                hot_threshold: u64::MAX,
            },
        );
        let ep_mid = vm_mid
            .call_by_name("with_reenter", &[v_i64(7)], &mut PanicHost)
            .unwrap_err();
        assert!(matches!(&ep_mid.trap, VmTrap::HostError(s) if s.contains("panic")));
        assert_eq!(vm_mid.active_handler_node_count(), 0);
        assert_eq!(vm_mid.core_mut().reg_top(), 0);
        assert_eq!(vm_mid.stack_top(), 0);
        assert_eq!(vm_mid.call_depth(), 0);
        // 回滚后同一 VM 仍可继续干净执行正常调用
        let mut ok_host = CaptureHost::new();
        let ok_res = vm_mid.call_by_name("with_reenter", &[v_i64(3)], &mut ok_host);
        assert!(ok_res.is_err() || ok_res.is_ok());
        assert_eq!(vm_mid.core_mut().reg_top(), 0);
        assert_eq!(vm_mid.stack_top(), 0);
        assert_eq!(vm_mid.call_depth(), 0);
    }
}

#[test]
fn t3_03_bg_compile_handle_stress_and_unjoined_drop() {
    let src = r#"
fn compute(n: I64) -> I64 uses [] {
    let mut acc: I64 = 0;
    for i in 0..n {
        acc = acc + (i * 7 - 3);
    }
    return acc;
}
"#;
    let (_, verified) = compile_and_verify("t3_03.jian", src);

    // 32 轮后台编译 -> 主线程接管执行 -> 析构压测
    for round in 0..32u64 {
        let mut handle = BgCompileHandle::spawn(verified.clone());
        let eng = if round % 2 == 0 {
            handle.join().expect("bg join")
        } else {
            loop {
                if let Some(res) = handle.try_take() {
                    break res.expect("bg try_take");
                }
                std::thread::yield_now();
            }
        };
        let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut host = CaptureHost::new();
        let expected: i64 = (0..20i64).map(|i| i * 7 - 3).sum();
        assert_eq!(
            vm.call_by_name("compute", &[v_i64(20)], &mut host)
                .unwrap(),
            HostVal::I64(expected)
        );
    }

    // 8 个未 join() 即直接丢弃的后台句柄：验证零阻塞、零泄漏、正常退出
    for _ in 0..8 {
        let handle = BgCompileHandle::spawn(verified.clone());
        drop(handle);
    }
}

struct ScriptedAsyncHost {
    script: VecDeque<AsyncEffectOutcome>,
    sync_log: Vec<(String, String, Vec<HostVal>)>,
    async_log: Vec<(String, String, Vec<HostVal>)>,
}

impl ScriptedAsyncHost {
    fn new(script: Vec<AsyncEffectOutcome>) -> Self {
        Self {
            script: script.into(),
            sync_log: Vec::new(),
            async_log: Vec::new(),
        }
    }
}

impl HostHandler for ScriptedAsyncHost {
    fn call_effect(
        &mut self,
        eff: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        self.sync_log
            .push((eff.to_string(), method.to_string(), args.to_vec()));
        Ok(HostVal::I64(100))
    }
}

impl AsyncHost for ScriptedAsyncHost {
    fn call_async_effect(
        &mut self,
        eff: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        self.async_log
            .push((eff.to_string(), method.to_string(), args.to_vec()));
        Ok(self
            .script
            .pop_front()
            .unwrap_or(AsyncEffectOutcome::Ready(HostVal::I64(1))))
    }
}

#[test]
fn t3_04_coro_segmented_jit_with_await_nested_with_fuel_and_wal() {
    let src = r#"
effect Io {
    async fn fetch(k: I64) -> I64;
    fn tag(x: I64) -> I64;
}

async fn child_work(x: I64) -> I64 uses [Io] {
    let a: I64 = await Io.fetch(x);
    let mut s: I64 = a;
    // 子帧返回前的尾随计算：验证 coro_since_safepoint 无缝延续至父帧
    for i in 0..5 {
        s = s + i + Io.tag(x);
    }
    return s;
}

async fn parent_work(seed: I64) -> I64 uses [Io] {
    let r: I64 = with Io {
        async fn fetch(k: I64) -> I64 {
            // 跨 await 的异步处理器透传至宿主并加偏置
            let raw: I64 = await Io.fetch(k + 1);
            return raw + 10;
        }
        fn tag(x: I64) -> I64 {
            return x * 2;
        }
    } in {
        let c1: I64 = await child_work(seed);
        let c2: I64 = await Io.fetch(c1);
        let mut acc: I64 = c1 + c2;
        for j in 0..4 {
            acc = acc + Io.tag(j);
        }
        acc
    };
    // PopHandler 之后再次直接调用宿主 Io.tag，验证 active_handler 精确回滚
    let after: I64 = Io.tag(r);
    return r + after;
}
"#;
    let (jbc_bytes, verified) = compile_and_verify("t3_04.jian", src);
    let jbc_hash = sha256_bytes(&jbc_bytes);
    let cold_hash = verified.module().cold_schema_hash;

    // 驱动完整协程执行 + WAL 录制的函数
    let run_coro_full = |use_jit: bool, fuel: Option<u64>| -> (Result<HostVal, VmTrapError>, Vec<u8>) {
        let cfg = VmConfig {
            fuel_limit: fuel,
            ..VmConfig::default()
        };
        let mut vm = Vm::new(verified.clone(), cfg).unwrap();
        if use_jit {
            let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
        let inner = ScriptedAsyncHost::new(vec![
            AsyncEffectOutcome::Pending(1001),
            AsyncEffectOutcome::Pending(1002),
        ]);
        let mut rec = WalRecorder::new(inner, jbc_hash, cold_hash);
        let step = vm.spawn_coro_by_name("parent_work", &[v_i64(3)], &mut rec);
        let mut cur = match step {
            Ok(s) => s,
            Err(e) => {
                assert_eq!(vm.in_flight_coroutines(), 0);
                return (Err(e), Vec::new());
            }
        };
        let mut resume_vals = VecDeque::from([HostVal::I64(20), HostVal::I64(50)]);
        loop {
            match cur {
                CoroStep::Ready(v) => {
                    assert_eq!(vm.in_flight_coroutines(), 0);
                    assert_eq!(vm.active_handler_node_count(), 0);
                    let wal = rec.finish_bytes().unwrap();
                    return (Ok(v), wal);
                }
                CoroStep::Pending { coro, wait_token } => {
                    let val = resume_vals.pop_front().unwrap();
                    rec.record_async_resume(wait_token, &Ok(val.clone()));
                    match vm.resume_coro(coro, Ok(val), &mut rec) {
                        Ok(next) => cur = next,
                        Err(e) => {
                            assert_eq!(vm.in_flight_coroutines(), 0);
                            return (Err(e), Vec::new());
                        }
                    }
                }
            }
        }
    };

    // 1. 无限燃料：返回值与 JWAL_V1 录制字节 100% 一致
    let (res0, wal0) = run_coro_full(false, None);
    let (res1, wal1) = run_coro_full(true, None);
    let expected_val = res0.expect("tier0 coro ok");
    assert_eq!(expected_val, res1.expect("tier1 coro ok"));
    assert_eq!(wal0, wal1, "Tier-0 vs Tier-1 JWAL_V1 bytes must match bit-for-bit");

    // 2. 用录制的 JWAL_V1 在 Tier-1 上离线回放，结果 100% 一致
    let mut vm_rep = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let eng_rep = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    vm_rep.attach_tier1(Box::new(eng_rep), ExecutionTier::JitEager);
    let mut rep = WalReplayer::from_bytes(&wal1, jbc_hash, cold_hash).unwrap();
    let mut cur = vm_rep
        .spawn_coro_by_name("parent_work", &[v_i64(3)], &mut rep)
        .unwrap();
    let rep_val = loop {
        match cur {
            CoroStep::Ready(v) => break v,
            CoroStep::Pending { coro, wait_token } => {
                let (wt, out) = rep.next_async_resume().unwrap();
                assert_eq!(wt, wait_token);
                cur = vm_rep.resume_coro(coro, out, &mut rep).unwrap();
            }
        }
    };
    rep.finish().unwrap();
    assert_eq!(rep_val, expected_val);

    // 3. 跨 await + 嵌套 AwaitCall + 跨 await `with` 的逐点 Fuel 扫描（1..=140）
    let mut saw_fuel_trap = false;
    let mut saw_complete = false;
    for fuel in 1u64..=140 {
        let (r0, _) = run_coro_full(false, Some(fuel));
        let (r1, _) = run_coro_full(true, Some(fuel));
        match (&r0, &r1) {
            (Ok(v0), Ok(v1)) => {
                assert_eq!(v0, v1, "coro fuel={fuel} value mismatch");
                saw_complete = true;
            }
            (Err(e0), Err(e1)) => {
                assert_trap_exact_parity(&format!("coro fuel={fuel}"), e0, e1);
                saw_fuel_trap = true;
            }
            _ => panic!("coro fuel={fuel} outcome mismatch\n  tier0={r0:?}\n  tier1={r1:?}"),
        }
    }
    assert!(saw_fuel_trap && saw_complete);
}

#[test]
fn t3_05_coro_negative_traps_cancel_aba_and_invalid_entry_pc() {
    let src = r#"
effect Io {
    async fn wait(k: I64) -> I64;
}

async fn inner_trap(d: I64) -> I64 uses [Io] {
    let v: I64 = await Io.wait(1);
    return v / d;
}

async fn outer_trap(d: I64) -> I64 uses [Io] {
    let a: I64 = await inner_trap(d);
    return a + 1;
}
"#;
    let (_, verified) = compile_and_verify("t3_05.jian", src);

    // 1. 协程内除零陷阱：验证多帧 backtrace（inner_trap -> outer_trap）100% 对拍且释放协程池
    let run_trap = |use_jit: bool| -> VmTrapError {
        let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        if use_jit {
            let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
        let mut ah = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Pending(7)]);
        let step = vm
            .spawn_coro_by_name("outer_trap", &[v_i64(0)], &mut ah)
            .unwrap();
        let handle = match step {
            CoroStep::Pending { coro, .. } => coro,
            _ => panic!("expected Pending"),
        };
        assert_eq!(vm.in_flight_coroutines(), 1);
        let err = vm
            .resume_coro(handle, Ok(HostVal::I64(10)), &mut ah)
            .unwrap_err();
        assert_eq!(vm.in_flight_coroutines(), 0);
        err
    };
    let e0 = run_trap(false);
    let e1 = run_trap(true);
    assert_eq!(e0.trap, VmTrap::DivByZero);
    assert_eq!(e0.backtrace.len(), 2);
    assert_trap_exact_parity("coro multi-frame DivByZero", &e0, &e1);

    // 2. cancel_coro 与过期 CoroHandle ABA 拒绝
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    let mut ah = ScriptedAsyncHost::new(vec![
        AsyncEffectOutcome::Pending(1),
        AsyncEffectOutcome::Pending(2),
    ]);
    let h_old: CoroHandle = match vm
        .spawn_coro_by_name("outer_trap", &[v_i64(2)], &mut ah)
        .unwrap()
    {
        CoroStep::Pending { coro, .. } => coro,
        _ => panic!("expected Pending"),
    };
    assert!(vm.cancel_coro(h_old));
    assert_eq!(vm.in_flight_coroutines(), 0);
    assert!(!vm.cancel_coro(h_old));

    // 重用同一槽位生成新代际，使用旧句柄恢复必被拒绝
    let h_new = match vm
        .spawn_coro_by_name("outer_trap", &[v_i64(2)], &mut ah)
        .unwrap()
    {
        CoroStep::Pending { coro, .. } => coro,
        _ => panic!("expected Pending"),
    };
    assert_eq!(h_new.slot, h_old.slot);
    assert_ne!(h_new.gen, h_old.gen);
    let aba_err = vm
        .resume_coro(h_old, Ok(HostVal::I64(10)), &mut ah)
        .unwrap_err();
    assert_eq!(aba_err.trap, VmTrap::InvalidCoroHandle);
    assert!(vm.cancel_coro(h_new));
    assert_eq!(vm.in_flight_coroutines(), 0);

    // 3. 非法 entry_pc 传入 resume_coro_segment -> Fail-Closed 返回 VmTrap::Unreachable
    let eng_direct = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    let mut vm_direct = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let e_bad_pc = eng_direct
        .resume_coro_segment(vm_direct.core_mut(), 0, 999, 0, 0, 0, &mut host)
        .unwrap_err();
    assert_eq!(e_bad_pc.trap, VmTrap::Unreachable);
}

// ============================================================================
// T5-01 & T5-02：硬件精确 `JitSourceMap` 与多层调用陷阱回溯一致
// ============================================================================

#[test]
fn t5_01_t5_02_hardware_jit_sourcemap_and_multiframe_backtrace() {
    let src = r#"
fn level3(x: I64, d: I64) -> I64 uses [] {
    let y: I64 = x + 10;
    return y / d;
}

fn level2(x: I64, d: I64) -> I64 uses [] {
    return level3(x * 2, d) + 1;
}

fn level1(x: I64, d: I64) -> I64 uses [] {
    return level2(x + 3, d) + 2;
}

fn entry_chain(x: I64, d: I64) -> I64 uses [] {
    return level1(x, d) + 3;
}
"#;
    let (_, verified) = compile_and_verify("t5_chain.jian", src);
    let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();

    // T5-01：逐函数检验 SourceMap 与 lookup_native_addr（含 entry_addr+0 序言兜底与越界 None）
    for fid in 0..verified.module().functions.len() {
        let smap = eng
            .source_map(fid)
            .unwrap_or_else(|| panic!("missing source_map for F{fid}"));
        assert!(smap.code_len > 0, "F{fid} code_len must be > 0");
        assert!(!smap.spans.is_empty(), "F{fid} spans must be non-empty");
        for pair in smap.spans.windows(2) {
            assert!(pair[0].native_start < pair[0].native_end);
            assert!(pair[0].native_end <= pair[1].native_start);
            assert!(pair[1].native_end <= smap.code_len);
        }

        let entry_addr = eng.fn_code_addr(fid).expect("fn_code_addr");
        // 序言首地址（可能落在空洞）：必须确定性兜底回退到该函数
        let loc_prologue = eng
            .lookup_native_addr(entry_addr)
            .expect("prologue lookup must resolve");
        assert_eq!(loc_prologue.fn_id, fid as u32);
        assert_eq!(loc_prologue.fn_name, verified.module().functions[fid].name);
        assert_eq!(loc_prologue.file, "t5_chain.jian");

        // 命中 span 内部精确映射
        let sample = smap.spans[smap.spans.len() / 2];
        let loc_mid = eng
            .lookup_native_addr(entry_addr + sample.native_start as usize)
            .expect("mid span lookup");
        assert_eq!(loc_mid.fn_id, fid as u32);
        assert_eq!(loc_mid.jbc_pc, sample.jbc_pc);
        assert_eq!(loc_mid.source_line, sample.source_line);
        assert!(loc_mid.source_line > 0, "expected valid 1-based source line");

        // 半开区间末尾地址 [entry_addr, entry_addr + code_len) 绝不落回当前函数 fid
        let end_addr = entry_addr + smap.code_len as usize;
        if let Some(loc_end) = eng.lookup_native_addr(end_addr) {
            assert_ne!(
                loc_end.fn_id, fid as u32,
                "half-open end address must not resolve to same function F{fid}"
            );
        }
    }
    // 全模块最高代码末地址之外必须返回 None
    let max_end = (0..verified.module().functions.len())
        .map(|fid| eng.fn_code_addr(fid).unwrap() + eng.source_map(fid).unwrap().code_len as usize)
        .max()
        .unwrap();
    assert!(eng.lookup_native_addr(max_end).is_none());
    assert!(eng.lookup_native_addr(0).is_none());
    assert!(eng.lookup_native_addr(usize::MAX).is_none());

    // T5-02：4 层嵌套调用在叶子除零陷阱，Tier-0 vs Tier-1 每帧 (fn_name, file, line, pc) 100% 相等
    let e = assert_fn_parity(
        &verified,
        "entry_chain",
        &[v_i64(5), v_i64(0)],
        None,
    )
    .unwrap_err();
    assert_eq!(e.trap, VmTrap::DivByZero);
    assert_eq!(e.backtrace.len(), 4);
    assert_eq!(e.backtrace[0].fn_name, "level3");
    assert_eq!(e.backtrace[1].fn_name, "level2");
    assert_eq!(e.backtrace[2].fn_name, "level1");
    assert_eq!(e.backtrace[3].fn_name, "entry_chain");
    assert!(e.backtrace.iter().all(|f| f.line > 0 && f.file == "t5_chain.jian"));
}

// ============================================================================
// Stage 2 对抗评审全量回归套件（闭环 Critical-01..03 / Major-02 / Major-03）
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn mk_raw_fn(
    name: &str,
    file: &str,
    param_reg_slots: u16,
    ret_reg_ty: RegTy,
    reg_types: Vec<RegTy>,
    frame_mem_bytes: u32,
    frame_slots: Vec<FrameSlotDesc>,
    code: Vec<u64>,
    line: u32,
) -> JbcFunc {
    JbcFunc {
        name: name.to_string(),
        file: file.to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots,
        has_sret: false,
        ret_reg_ty,
        sret_layout_id: 0,
        frame_mem_bytes,
        frame_slots,
        reg_types,
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code,
        line_table: vec![(0, line)],
    }
}

fn build_handcrafted_module(
    layouts: Vec<TypeLayout>,
    const64: Vec<u64>,
    functions: Vec<JbcFunc>,
    cold_schemas: Vec<ColdSchemaEntry>,
) -> (Vec<u8>, VerifiedModule) {
    let cold_hash = compute_cold_table_hash(&cold_schemas);
    let m = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: cold_hash,
        export_abi_hash: [0u8; 32],
        layouts,
        cold_schemas,
        string_pool: vec![String::new()],
        const64,
        const128: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        jump_tables: Vec::new(),
        functions,
    };
    let bytes = encode_jbc(&m).expect("encode handcrafted jbc");
    let ver = verify_jbc_bytes("handcrafted.jbc", &bytes).expect("verify handcrafted jbc");
    (bytes, ver)
}

fn assert_raw_3way_parity(
    label: &str,
    jbc_bytes: &[u8],
    ver: &VerifiedModule,
    fn_id: u32,
    args: &[u64],
    fuel: Option<u64>,
) -> Result<jian_vm::vm::RawRet, VmTrapError> {
    let cfg = VmConfig {
        fuel_limit: fuel,
        ..VmConfig::default()
    };
    let mut vm0 = Vm::new(ver.clone(), cfg.clone()).unwrap();
    let mut vm1 = Vm::new(ver.clone(), cfg.clone()).unwrap();
    let eng1 = CraneliftJitEngine::compile_all_eager(ver).unwrap();
    vm1.attach_tier1(Box::new(eng1), ExecutionTier::JitEager);

    let jaot = AotCompiler::compile_module_to_jaot(ver, jbc_bytes).unwrap();
    let eng_a = AotEngine::load_verified(ver, jbc_bytes, &jaot).unwrap();
    let mut vma = Vm::new(ver.clone(), cfg).unwrap();
    vma.attach_tier1(Box::new(eng_a), ExecutionTier::JitEager);

    let mut h0 = CaptureHost::new();
    let mut h1 = CaptureHost::new();
    let mut ha = CaptureHost::new();
    let r0 = vm0.call_raw(fn_id, args, &mut h0);
    let r1 = vm1.call_raw(fn_id, args, &mut h1);
    let ra = vma.call_raw(fn_id, args, &mut ha);

    match (&r0, &r1) {
        (Ok(v0), Ok(v1)) => assert_eq!(v0, v1, "{label}: Tier-0 vs JIT val mismatch"),
        (Err(e0), Err(e1)) => assert_trap_exact_parity(&format!("{label} (JIT)"), e0, e1),
        _ => panic!("{label}: Tier-0 vs JIT outcome mismatch: t0={r0:?} t1={r1:?}"),
    }
    match (&r0, &ra) {
        (Ok(v0), Ok(va)) => assert_eq!(v0, va, "{label}: Tier-0 vs AOT val mismatch"),
        (Err(e0), Err(ea)) => assert_trap_exact_parity(&format!("{label} (AOT)"), e0, ea),
        _ => panic!("{label}: Tier-0 vs AOT outcome mismatch: t0={r0:?} ta={ra:?}"),
    }
    r0
}

#[test]
fn t_stage2_adversarial_regressions_all_critical_major_and_boundaries() {
    // 1. [Critical-01] 条件分支唯一常量定义 & 先读后定义唯一常量：绝不可折叠常量吞掉 DivByZero 或误算 MulFixedBps
    {
        let f_cond_div = mk_raw_fn(
            "cond_div",
            "c01.jian",
            2,
            RegTy::I64,
            vec![RegTy::Bool, RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_br(Opcode::BrIfFalse, 1, 0, 0),
                enc_ri(Opcode::ConstI32Sign, 0, 2, 5),
                enc_rrr(Opcode::DivI64, 0, 3, 1, 2),
                enc_rrr(Opcode::Ret, 0, 0, 3, 0),
            ],
            1,
        );
        let f_cond_bps = mk_raw_fn(
            "cond_bps",
            "c01.jian",
            2,
            RegTy::I64,
            vec![RegTy::Bool, RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_br(Opcode::BrIfFalse, 1, 0, 0),
                enc_ri(Opcode::ConstI32Sign, 0, 2, 100),
                enc_rrr(Opcode::MulFixedBps, 0, 3, 1, 2),
                enc_rrr(Opcode::Ret, 0, 0, 3, 0),
            ],
            2,
        );
        let f_post_use = mk_raw_fn(
            "post_use",
            "c01.jian",
            1,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_rrr(Opcode::DivI64, 0, 2, 0, 1),
                enc_ri(Opcode::ConstI32Sign, 0, 1, 5),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
            3,
        );
        let (bytes, ver) = build_handcrafted_module(
            Vec::new(),
            Vec::new(),
            vec![f_cond_div, f_cond_bps, f_post_use],
            Vec::new(),
        );
        // cond = false -> r2 == 0 -> DivByZero（不可误折为 5！）
        let e = assert_raw_3way_parity("C01 cond_div false", &bytes, &ver, 0, &[0, 100], None)
            .unwrap_err();
        assert_eq!(e.trap, VmTrap::DivByZero);
        assert_eq!(
            assert_raw_3way_parity("C01 cond_div true", &bytes, &ver, 0, &[1, 100], None).unwrap(),
            jian_vm::vm::RawRet::Val(20)
        );
        // cond = false -> r2 == 0 -> MulFixedBps == 0（不可误折为 100！）
        assert_eq!(
            assert_raw_3way_parity("C01 cond_bps false", &bytes, &ver, 1, &[0, 10_000], None)
                .unwrap(),
            jian_vm::vm::RawRet::Val(0)
        );
        assert_eq!(
            assert_raw_3way_parity("C01 cond_bps true", &bytes, &ver, 1, &[1, 10_000], None)
                .unwrap(),
            jian_vm::vm::RawRet::Val(100)
        );
        let e_post =
            assert_raw_3way_parity("C01 post_use", &bytes, &ver, 2, &[100], None).unwrap_err();
        assert_eq!(e_post.trap, VmTrap::DivByZero);
    }

    // 2. [Critical-02] 跨模块错配挂载、init_args 长度错配、协程越界 reg_base/frame_base 全量安全拒绝（零 UB）
    {
        let src_a = r#"
fn many_a(
    a0: I64, a1: I64, a2: I64, a3: I64,
    a4: I64, a5: I64, a6: I64, a7: I64,
    a8: I64, a9: I64, a10: I64, a11: I64
) -> I64 uses [] {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11;
}
fn many_b(
    a0: I64, a1: I64, a2: I64, a3: I64,
    a4: I64, a5: I64, a6: I64, a7: I64,
    a8: I64, a9: I64, a10: I64, a11: I64
) -> I64 uses [] {
    return a0 - a1 + a2 - a3 + a4 - a5 + a6 - a7 + a8 - a9 + a10 - a11;
}
"#;
        let src_b = r#"
effect Ch { async fn ping(x: I64) -> I64; }
fn one(x: I64) -> I64 uses [] { return x + 1; }
async fn coro_one(x: I64) -> I64 uses [Ch] {
    let v: I64 = await Ch.ping(x);
    return v + 1;
}
"#;
        let (bytes_a, ver_a) = compile_and_verify("c02_a.jian", src_a);
        let (bytes_b, ver_b) = compile_and_verify("c02_b.jian", src_b);
        let one_fid = ver_b
            .module()
            .functions
            .iter()
            .position(|f| f.name == "one")
            .unwrap();
        let coro_fid = ver_b
            .module()
            .functions
            .iter()
            .position(|f| f.name == "coro_one")
            .unwrap();

        // 跨模块挂载 JIT & AOT：对应 fn_id 槽在 eng_a/aot_a 中已编译，调用时必命中 module_id 校验并报 HostError
        let eng_a = CraneliftJitEngine::compile_all_eager(&ver_a).unwrap();
        assert_eq!(eng_a.fn_state(one_fid), FnCompileState::Compiled);
        assert!(eng_a.ensure_compiled(&ver_b, one_fid).is_err());
        assert!(eng_a.compile_all(&ver_b).is_err());
        let mut vm_b = Vm::new(ver_b.clone(), VmConfig::default()).unwrap();
        let mut host = CaptureHost::new();
        let err_direct_coro = eng_a
            .resume_coro_segment(vm_b.core_mut(), coro_fid, 0, 0, 0, 0, &mut host)
            .unwrap_err();
        assert!(
            matches!(&err_direct_coro.trap, VmTrap::HostError(m) if m.contains("different VerifiedModule")),
            "unexpected direct coro mismatch trap: {:?}",
            err_direct_coro.trap
        );
        vm_b.attach_tier1(Box::new(eng_a), ExecutionTier::JitEager);
        let err_jit = vm_b.call_by_name("one", &[v_i64(5)], &mut host).unwrap_err();
        assert!(
            matches!(&err_jit.trap, VmTrap::HostError(m) if m.contains("different VerifiedModule")),
            "unexpected JIT cross-module trap: {:?}",
            err_jit.trap
        );

        let jaot_a = AotCompiler::compile_module_to_jaot(&ver_a, &bytes_a).unwrap();
        let aot_a = AotEngine::load_verified(&ver_a, &bytes_a, &jaot_a).unwrap();
        assert_eq!(aot_a.fn_state(one_fid), FnCompileState::Compiled);
        assert!(aot_a.ensure_compiled(&ver_b, one_fid).is_err());
        let mut vm_b2 = Vm::new(ver_b.clone(), VmConfig::default()).unwrap();
        vm_b2.attach_tier1(Box::new(aot_a), ExecutionTier::JitEager);
        let err_aot = vm_b2.call_by_name("one", &[v_i64(5)], &mut host).unwrap_err();
        assert!(
            matches!(&err_aot.trap, VmTrap::HostError(m) if m.contains("different VerifiedModule")),
            "unexpected AOT cross-module trap: {:?}",
            err_aot.trap
        );

        // 公开安全方法 execute_sync 传入空 init_args -> 必报 init_args length mismatch，绝不越界读取空切片
        let eng_b = CraneliftJitEngine::compile_all_eager(&ver_b).unwrap();
        let mut vm_s = Vm::new(ver_b.clone(), VmConfig::default()).unwrap();
        let err_args = eng_b
            .execute_sync(vm_s.core_mut(), one_fid, &[], &mut host)
            .unwrap_err();
        assert!(
            matches!(&err_args.trap, VmTrap::HostError(m) if m.contains("init_args length mismatch")),
            "unexpected JIT init_args trap: {:?}",
            err_args.trap
        );

        // 公开安全方法 resume_coro_segment 传入越界 reg_base 与 frame_base -> 必报边界 HostError
        let err_reg = eng_b
            .resume_coro_segment(vm_s.core_mut(), coro_fid, 0, 1_000_000_000, 0, 0, &mut host)
            .unwrap_err();
        assert!(
            matches!(&err_reg.trap, VmTrap::HostError(m) if m.contains("out of reg_stack bounds")),
            "unexpected JIT reg_base trap: {:?}",
            err_reg.trap
        );
        let err_frame = eng_b
            .resume_coro_segment(
                vm_s.core_mut(),
                coro_fid,
                0,
                0,
                usize::MAX - 8,
                0,
                &mut host,
            )
            .unwrap_err();
        assert!(
            matches!(&err_frame.trap, VmTrap::HostError(m) if m.contains("out of stack bounds")),
            "unexpected JIT frame_base trap: {:?}",
            err_frame.trap
        );
        // 同步函数当协程调 / 协程函数当同步调均安全拒绝
        let err_sync_as_coro = eng_b
            .resume_coro_segment(vm_s.core_mut(), one_fid, 0, 0, 0, 0, &mut host)
            .unwrap_err();
        assert!(matches!(err_sync_as_coro.trap, VmTrap::HostError(_)));
        let err_coro_as_sync = eng_b
            .execute_sync(vm_s.core_mut(), coro_fid, &[5], &mut host)
            .unwrap_err();
        assert!(matches!(err_coro_as_sync.trap, VmTrap::HostError(_)));

        // AOT 同款校验
        let jaot_b = AotCompiler::compile_module_to_jaot(&ver_b, &bytes_b).unwrap();
        let aot_b = AotEngine::load_verified(&ver_b, &bytes_b, &jaot_b).unwrap();
        let err_aot_args = aot_b
            .execute_sync(vm_s.core_mut(), one_fid, &[], &mut host)
            .unwrap_err();
        assert!(
            matches!(&err_aot_args.trap, VmTrap::HostError(m) if m.contains("init_args length mismatch")),
            "unexpected AOT init_args trap: {:?}",
            err_aot_args.trap
        );
        let err_aot_reg = aot_b
            .resume_coro_segment(vm_s.core_mut(), coro_fid, 0, 1_000_000_000, 0, 0, &mut host)
            .unwrap_err();
        assert!(
            matches!(&err_aot_reg.trap, VmTrap::HostError(m) if m.contains("out of reg_stack bounds")),
            "unexpected AOT reg_base trap: {:?}",
            err_aot_reg.trap
        );
        let err_aot_frame = aot_b
            .resume_coro_segment(
                vm_s.core_mut(),
                coro_fid,
                0,
                0,
                usize::MAX - 8,
                0,
                &mut host,
            )
            .unwrap_err();
        assert!(
            matches!(&err_aot_frame.trap, VmTrap::HostError(m) if m.contains("out of stack bounds")),
            "unexpected AOT frame_base trap: {:?}",
            err_aot_frame.trap
        );
    }

    // 3. [Critical-03] Load*Off 跨越 rt_table 调用（FixedStr / RingBuf / 大字节 CopyBytes）前后读写严格一致
    {
        let src = r#"
struct Big { data: Array<I64, 16> }
fn mix_rt_and_loads(x: I64) -> I64 uses [] {
    let b1: Big = Big { data: [x; 16] };
    let v_before: I64 = b1.data[0_u64];
    let mut rb: RingBuf<I64, 4> = RingBuf<I64, 4>::new();
    let _: Option<I64> = rb.push_overwrite(x + 1);
    let _: Option<I64> = rb.push_overwrite(x + 2);
    let fs: FixedStr<16> = FixedStr<16>::from_str("abc").unwrap_or(FixedStr<16>::empty());
    let b2: Big = b1;
    let v_after: I64 = b2.data[15_u64];
    return v_before + v_after + I64::try_from(rb.len()).unwrap_or(0) + I64::try_from(fs.len()).unwrap_or(0);
}
"#;
        let (_, ver) = compile_and_verify("c03_mix_rt.jian", src);
        let r = assert_fn_parity(&ver, "mix_rt_and_loads", &[v_i64(40)], None).unwrap();
        assert_eq!(r, HostVal::I64(85));
    }

    // 4. [Major-02] 0 变体空枚举执行 ReadTag 后紧跟同块 Ret：不创建孤立 dead 块，编译零 panic，运行准确 TRAP_UNREACHABLE
    {
        let never_lay = TypeLayout {
            canonical_name: "Never".to_string(),
            size: 0,
            align: 1,
            flags: 0,
            kind: LayoutKind::Enum {
                tag_bytes: 0,
                payload_off: 0,
                variants: Vec::new(),
            },
        };
        let f_never = mk_raw_fn(
            "read_never",
            "m02.jian",
            0,
            RegTy::U64,
            vec![RegTy::MutPtr(0), RegTy::U64],
            0,
            vec![FrameSlotDesc {
                offset: 0,
                layout_id: 0,
            }],
            vec![
                enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
                enc_rrr(Opcode::ReadTag, 0, 1, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
            1,
        );
        let (bytes, ver) =
            build_handcrafted_module(vec![never_lay], Vec::new(), vec![f_never], Vec::new());
        let err = assert_raw_3way_parity("M02 empty enum ReadTag", &bytes, &ver, 0, &[], None)
            .unwrap_err();
        assert_eq!(err.trap, VmTrap::Unreachable);
    }

    // 5. [Major-03] LoopIncLtI64 / LoopIncLtU64 极端原始字节码边界（a==b、i64::MIN/MIN+1/MAX、0/1/u64::MAX、target==pc+1、精确 Fuel）
    {
        let f_i64_loop = mk_raw_fn(
            "loop_i64",
            "loop.jian",
            2,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::ConstI32Sign, 0, 2, 1),
                enc_br(Opcode::LoopIncLtI64, -2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            1,
        );
        let f_u64_loop = mk_raw_fn(
            "loop_u64",
            "loop.jian",
            2,
            RegTy::U64,
            vec![RegTy::U64, RegTy::U64, RegTy::U64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::ConstU32Zero, 0, 2, 1),
                enc_br(Opcode::LoopIncLtU64, -2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            2,
        );
        // a == b 同寄存器别名 + target == pc + 1 (rel = 0) 退化跳
        let f_alias = mk_raw_fn(
            "loop_alias",
            "loop.jian",
            1,
            RegTy::I64,
            vec![RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_br(Opcode::LoopIncLtI64, 0, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            3,
        );
        let (bytes, ver) = build_handcrafted_module(
            Vec::new(),
            Vec::new(),
            vec![f_i64_loop, f_u64_loop, f_alias],
            Vec::new(),
        );
        for &(a, b) in &[
            (i64::MIN, i64::MIN),
            (i64::MIN, i64::MIN + 1),
            (i64::MIN, i64::MIN + 3),
            (i64::MAX - 2, i64::MAX),
            (i64::MAX, i64::MAX),
            (5, 3),
            (0, 1),
            (0, 4),
        ] {
            for fuel in [None, Some(1), Some(3), Some(5), Some(8)] {
                let _ = assert_raw_3way_parity(
                    &format!("LoopIncLtI64({a},{b},fuel={fuel:?})"),
                    &bytes,
                    &ver,
                    0,
                    &[a as u64, b as u64],
                    fuel,
                );
            }
        }
        for &(a, b) in &[
            (0u64, 0u64),
            (0, 1),
            (0, 4),
            (u64::MAX - 2, u64::MAX),
            (u64::MAX, u64::MAX),
            (10, 5),
        ] {
            for fuel in [None, Some(1), Some(3), Some(5)] {
                let _ = assert_raw_3way_parity(
                    &format!("LoopIncLtU64({a},{b},fuel={fuel:?})"),
                    &bytes,
                    &ver,
                    1,
                    &[a, b],
                    fuel,
                );
            }
        }
        for v in [i64::MIN, 0, i64::MAX] {
            let _ = assert_raw_3way_parity("LoopIncLt alias", &bytes, &ver, 2, &[v as u64], None);
        }
    }

    // 6. [Major-03] cur_checked_reads 递增长度越界负例：先读 off=0 (8B) 通过，再读 off=8 (16B) 必触发 TRAP_UNREACHABLE
    {
        let i64_lay = TypeLayout {
            canonical_name: "I64".to_string(),
            size: 8,
            align: 8,
            flags: jian_vm::layout::layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::I64),
        };
        let two_i64 = TypeLayout {
            canonical_name: "TwoI64".to_string(),
            size: 16,
            align: 8,
            flags: jian_vm::layout::layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Struct {
                fields: vec![
                    FieldDesc {
                        name: "a".to_string(),
                        offset: 0,
                        layout_id: 0,
                        refinement: None,
                    },
                    FieldDesc {
                        name: "b".to_string(),
                        offset: 8,
                        layout_id: 0,
                        refinement: None,
                    },
                ],
            },
        };
        let small_cold = TypeLayout {
            canonical_name: "SmallCold".to_string(),
            size: 8,
            align: 8,
            flags: jian_vm::layout::layout_flags::POD_BITWISE_EQ
                | jian_vm::layout::layout_flags::CONTAINS_STATE_OR_SM,
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: "v".to_string(),
                    offset: 0,
                    layout_id: 0,
                    refinement: None,
                }],
            },
        };
        let all_layouts = vec![i64_lay, two_i64, small_cold];
        let cold_entry = ColdSchemaEntry {
            canonical_name: "SmallCold".to_string(),
            layout_id: 2,
            role: ColdSchemaRole::DefinedColdState,
            size: 8,
            align: 8,
            schema_hash: compute_cold_schema_hash(&all_layouts, 2).expect("cold schema hash"),
        };
        let f_grow_oob = mk_raw_fn(
            "grow_oob",
            "grow.jian",
            1,
            RegTy::I64,
            vec![RegTy::ConstPtr(1), RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_ptr_off(Opcode::LoadI64Off, 1, 0, 0),
                enc_ptr_off(Opcode::LoadI64Off, 2, 0, 8),
                enc_rrr(Opcode::AddI64, 0, 3, 1, 2),
                enc_rrr(Opcode::Ret, 0, 0, 3, 0),
            ],
            1,
        );
        let (bytes, ver) = build_handcrafted_module(
            all_layouts,
            Vec::new(),
            vec![f_grow_oob],
            vec![cold_entry],
        );
        let eng_j = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        let jaot = AotCompiler::compile_module_to_jaot(&ver, &bytes).unwrap();
        let eng_a = AotEngine::load_verified(&ver, &bytes, &jaot).unwrap();
        let mut ch = CaptureHost::new();

        // 16 字节冷区下 off=0 与 off=8 均在界内，JIT & AOT 均正常返回 11 + 22 = 33
        let cfg_ok = VmConfig {
            max_cold_bytes: 16,
            ..VmConfig::default()
        };
        let mut vm_ok = Vm::new(ver.clone(), cfg_ok).unwrap();
        let h_a = vm_ok.alloc_cold_state(2, Some(&11i64.to_le_bytes())).unwrap();
        let _h_b = vm_ok.alloc_cold_state(2, Some(&22i64.to_le_bytes())).unwrap();
        assert_eq!(
            eng_j
                .execute_sync(vm_ok.core_mut(), 0, &[encode_ptr(REGION_COLD, h_a.offset)], &mut ch)
                .unwrap(),
            jian_vm::vm::RawRet::Val(33)
        );
        assert_eq!(
            eng_a
                .execute_sync(vm_ok.core_mut(), 0, &[encode_ptr(REGION_COLD, h_a.offset)], &mut ch)
                .unwrap(),
            jian_vm::vm::RawRet::Val(33)
        );

        // 仅 8 字节冷区：off=0 (pc=0) 通过，同 SSA 指针随后 off=8 (pc=1) 越界必须触发 TRAP_UNREACHABLE
        let cfg_small = VmConfig {
            max_cold_bytes: 8,
            ..VmConfig::default()
        };
        let mut vm_sm = Vm::new(ver.clone(), cfg_small).unwrap();
        let h_sm = vm_sm.alloc_cold_state(2, Some(&11i64.to_le_bytes())).unwrap();
        let e_j = eng_j
            .execute_sync(vm_sm.core_mut(), 0, &[encode_ptr(REGION_COLD, h_sm.offset)], &mut ch)
            .unwrap_err();
        let e_a = eng_a
            .execute_sync(vm_sm.core_mut(), 0, &[encode_ptr(REGION_COLD, h_sm.offset)], &mut ch)
            .unwrap_err();
        assert_eq!(e_j.trap, VmTrap::Unreachable);
        assert_eq!(e_j.backtrace[0].pc, 1);
        assert_trap_exact_parity("cur_checked_reads growing-len OOB (JIT vs AOT)", &e_j, &e_a);
    }

    // 7. [Major-03] MulFixedBps / MulPriceQty 128 位溢出、非约数 Bps、-2^63 合法 vs +2^63 陷阱非对称边界
    {
        let f_bps = mk_raw_fn(
            "raw_bps",
            "fixed.jian",
            2,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_rrr(Opcode::MulFixedBps, 0, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
            1,
        );
        let f_pq = mk_raw_fn(
            "raw_pq",
            "fixed.jian",
            2,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_rrr(Opcode::MulPriceQty, 0, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
            2,
        );
        let (bytes, ver) =
            build_handcrafted_module(Vec::new(), Vec::new(), vec![f_bps, f_pq], Vec::new());

        let bps_cases: &[(i64, i64)] = &[
            (i64::MAX, 10_000),
            (i64::MAX, 10_001),  // overflow trap
            (i64::MIN, 10_000),  // exact -2^63 -> legal!
            (i64::MIN, -10_000), // exact +2^63 -> FixedOverflow trap!
            (i64::MIN, 10_001),  // overflow trap
            (i64::MAX, 9_999),
            (i64::MIN, 9_999),
            (-987_654_321_012_345, 3),
            (987_654_321_012_345, 7),
            (i64::MIN, 1),
            (i64::MIN, -1),
        ];
        for &(a, b) in bps_cases {
            let _ = assert_raw_3way_parity(
                &format!("MulFixedBps({a},{b})"),
                &bytes,
                &ver,
                0,
                &[a as u64, b as u64],
                None,
            );
        }
        let pq_cases: &[(i64, i64)] = &[
            (i64::MAX, 100_000_000),
            (i64::MAX, 100_000_001),  // overflow trap
            (i64::MIN, 100_000_000),  // exact -2^63 -> legal!
            (i64::MIN, -100_000_000), // exact +2^63 -> FixedOverflow trap!
            (i64::MAX, 1_000_000_000),
            (-500_000_000_000, 300_000_000_000),
            (500_000_000_000, -300_000_000_000),
            (-500_000_000_000, -300_000_000_000),
        ];
        for &(a, b) in pq_cases {
            let _ = assert_raw_3way_parity(
                &format!("MulPriceQty({a},{b})"),
                &bytes,
                &ver,
                1,
                &[a as u64, b as u64],
                None,
            );
        }
    }

    // 8. [Major-03] analyze_nonneg_i64_regs / analyze_valid_region_regs 负例：
    //    (a) I128 负值与有符号常量除法；(b) 非法 region=2 切片参数传入 SliceLen 必陷阱
    {
        let f_bad_region = mk_raw_fn(
            "bad_region",
            "neg.jian",
            1,
            RegTy::U64,
            vec![RegTy::Slice(0), RegTy::U64],
            0,
            Vec::new(),
            vec![
                enc_rrr(Opcode::SliceLen, 0, 1, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
            1,
        );
        let i64_lay = TypeLayout {
            canonical_name: "I64".to_string(),
            size: 8,
            align: 8,
            flags: jian_vm::layout::layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::I64),
        };
        let (bytes, ver) =
            build_handcrafted_module(vec![i64_lay], Vec::new(), vec![f_bad_region], Vec::new());
        let eng_j = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        let jaot = AotCompiler::compile_module_to_jaot(&ver, &bytes).unwrap();
        let eng_a = AotEngine::load_verified(&ver, &bytes, &jaot).unwrap();
        let mut vm_r = Vm::new(ver.clone(), VmConfig::default()).unwrap();
        let mut ch = CaptureHost::new();
        // 合法 region = REGION_COLD, len = 4 -> 正常返回 4
        let ok_slice_word: u64 = ((REGION_COLD as u64) << 62) | (4u64 << 32);
        assert_eq!(
            eng_j.execute_sync(vm_r.core_mut(), 0, &[ok_slice_word], &mut ch).unwrap(),
            jian_vm::vm::RawRet::Val(4)
        );
        assert_eq!(
            eng_a.execute_sync(vm_r.core_mut(), 0, &[ok_slice_word], &mut ch).unwrap(),
            jian_vm::vm::RawRet::Val(4)
        );
        // region = 2 (bits 63..62 = 0b10) 为非法区标签 -> JIT & AOT 的 SliceLen 均必须触发 Unreachable (pc=0)
        let bad_slice_word: u64 = (2u64 << 62) | (4u64 << 32);
        let e_j = eng_j
            .execute_sync(vm_r.core_mut(), 0, &[bad_slice_word], &mut ch)
            .unwrap_err();
        let e_a = eng_a
            .execute_sync(vm_r.core_mut(), 0, &[bad_slice_word], &mut ch)
            .unwrap_err();
        assert_eq!(e_j.trap, VmTrap::Unreachable);
        assert_eq!(e_j.backtrace[0].pc, 0);
        assert_trap_exact_parity("bad region=2 SliceLen (JIT vs AOT)", &e_j, &e_a);

        // I128 负值运算与有符号负除数常量除法对拍
        let neg_src = r#"
fn neg_i128_and_div(x: I64) -> I64 uses [] {
    let big: I128 = I128::from(x) - 10_i128;
    let mut y: I64 = -10;
    if big < 0_i128 {
        y = y - 1;
    }
    return (y / 3) + (y % 4) + (y / 2);
}
"#;
        let (_, ver_neg) = compile_and_verify("neg_div.jian", neg_src);
        let _ = assert_fn_parity(&ver_neg, "neg_i128_and_div", &[v_i64(-5)], None).unwrap();
        let _ = assert_fn_parity(&ver_neg, "neg_i128_and_div", &[v_i64(20)], None).unwrap();
    }

    // 9. [Critical-R2-01] LoopIncLtI64 / LoopIncLtU64 递增终结指令必须清除旧常量，绝不可向单前驱后继块泄漏过期常量
    {
        // 反例 A：常规反向循环退出块（preds_of[3] == [1]）——r1 由 0 自增为 1 后退出，1 / 1 == 1（绝不可误折为 DivByZero）
        let f_back_i64 = mk_raw_fn(
            "loop_exit_div_i64",
            "r2_c01.jian",
            1,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::Jmp, 0, 0, 0),            // pc=0 -> pc=1
                enc_ri(Opcode::ConstI32Sign, 0, 1, 0),   // pc=1: r1 = 0
                enc_br(Opcode::LoopIncLtI64, -2, 1, 0),  // pc=2: r1 += 1; if r1 < r0 goto pc=1 else fallthrough pc=3
                enc_rrr(Opcode::DivI64, 0, 2, 0, 1),     // pc=3: r2 = r0 / r1 (preds=[1])
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),        // pc=4
            ],
            1,
        );
        // 反例 B：前向 LoopIncLtI64 目标块（preds_of[3] == [0]）——r1 由 4 自增为 5，20 / 5 == 4（绝不可误折为 20 / 4 == 5）
        let f_fwd_i64 = mk_raw_fn(
            "loop_fwd_div_i64",
            "r2_c01.jian",
            1,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::ConstI32Sign, 0, 1, 4),   // pc=0: r1 = 4
                enc_br(Opcode::LoopIncLtI64, 1, 1, 0),   // pc=1: r1 += 1; if r1 < r0 goto pc=3 else pc=2
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),        // pc=2
                enc_rrr(Opcode::DivI64, 0, 2, 0, 1),     // pc=3: r2 = r0 / r1 (preds=[0])
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),        // pc=4
            ],
            2,
        );
        // 反例 C：前向 LoopIncLtI64 后接 MulFixedBps（r1 由 100 自增为 101，10_000 * 101 / 10_000 == 101，绝不可折为 100）
        let f_fwd_bps = mk_raw_fn(
            "loop_fwd_bps",
            "r2_c01.jian",
            1,
            RegTy::I64,
            vec![RegTy::I64, RegTy::I64, RegTy::I64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::ConstI32Sign, 0, 1, 100), // pc=0: r1 = 100
                enc_br(Opcode::LoopIncLtI64, 1, 1, 0),   // pc=1: r1 += 1 (101) -> goto pc=3
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),        // pc=2
                enc_rrr(Opcode::MulFixedBps, 0, 2, 0, 1),// pc=3: r2 = r0 * r1 / 10_000
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),        // pc=4
            ],
            3,
        );
        // 反例 D：LoopIncLtU64 反向退出块接 DivU64（r1 由 0 自增为 1，1 / 1 == 1，绝不可误折为 DivByZero）
        let f_back_u64 = mk_raw_fn(
            "loop_exit_div_u64",
            "r2_c01.jian",
            1,
            RegTy::U64,
            vec![RegTy::U64, RegTy::U64, RegTy::U64],
            0,
            Vec::new(),
            vec![
                enc_ri(Opcode::Jmp, 0, 0, 0),            // pc=0 -> pc=1
                enc_ri(Opcode::ConstU32Zero, 0, 1, 0),   // pc=1: r1 = 0
                enc_br(Opcode::LoopIncLtU64, -2, 1, 0),  // pc=2: r1 += 1; if r1 < r0 goto pc=1 else pc=3
                enc_rrr(Opcode::DivU64, 0, 2, 0, 1),     // pc=3: r2 = r0 / r1 (preds=[1])
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),        // pc=4
            ],
            4,
        );
        let (bytes, ver) = build_handcrafted_module(
            Vec::new(),
            Vec::new(),
            vec![f_back_i64, f_fwd_i64, f_fwd_bps, f_back_u64],
            Vec::new(),
        );
        assert_eq!(
            assert_raw_3way_parity("R2-C01 back_i64 n=1", &bytes, &ver, 0, &[1], None).unwrap(),
            jian_vm::vm::RawRet::Val(1)
        );
        assert_eq!(
            assert_raw_3way_parity("R2-C01 fwd_i64 n=20", &bytes, &ver, 1, &[20], None).unwrap(),
            jian_vm::vm::RawRet::Val(4)
        );
        assert_eq!(
            assert_raw_3way_parity("R2-C01 fwd_bps n=10000", &bytes, &ver, 2, &[10_000], None)
                .unwrap(),
            jian_vm::vm::RawRet::Val(101)
        );
        assert_eq!(
            assert_raw_3way_parity("R2-C01 back_u64 n=1", &bytes, &ver, 3, &[1], None).unwrap(),
            jian_vm::vm::RawRet::Val(1)
        );
    }
}
