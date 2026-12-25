//! Step 2B Phase E 冒烟 JIT 完整测试矩阵（T5-01 ~ T5-10）：
//! Tier-0 (`jian-vm`) vs Tier-1 (`jian-jit` / Cranelift 0.138) 全算术、精确陷阱码、`StateView` 双源只读、
//! 非对称分支 `--fuel` 同 `trap_pc`、100 组随机差分对拍、B1 2M 结算原速实测与生命周期压测。

use jian_core::compile_to_jbc;
use jian_jit::{is_smoke_jit_eligible, JitSmokeEngine};
use jian_vm::abi::{encode_ptr, ModuleKind, REGION_COLD, REGION_STACK};
use jian_vm::jbc::{
    enc_br, enc_ri, enc_rrr, encode_jbc, JbcFunc, JbcModule, Opcode, RegTy, TrapKind,
    JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::layout::compute_cold_table_hash;
use jian_vm::vm::{HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap, VmTrapError};
use std::path::PathBuf;
use std::time::Instant;

struct NoopHost;
impl HostHandler for NoopHost {
    fn call_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        _args: &[HostVal],
    ) -> Result<HostVal, String> {
        Ok(HostVal::I64(0))
    }
}

fn compile_and_verify(name: &str, src: &str) -> VerifiedModule {
    let (bytes, _) = compile_to_jbc(name, src).unwrap_or_else(|e| panic!("compile {name}: {e:?}"));
    verify_jbc_bytes(name, &bytes).unwrap_or_else(|e| panic!("verify {name}: {e:?}"))
}

/// 辅助：同时在 Tier-0 VM 与 Tier-1 JIT 上运行同名函数并断言结果或陷阱码（含精确 `trap_pc`）完全一致。
fn assert_tier0_tier1_parity(
    verified: &VerifiedModule,
    engine: &JitSmokeEngine,
    fn_name: &str,
    args: &[VmArg<'_>],
    fuel: Option<u64>,
) -> Result<HostVal, VmTrapError> {
    let mut vm = Vm::new(
        verified.clone(),
        VmConfig {
            fuel_limit: fuel,
            max_cold_bytes: 0,
            ..VmConfig::default()
        },
    )
    .expect("vm init");
    let mut host = NoopHost;
    let r0 = vm.call_by_name(fn_name, args, &mut host);
    let r1 = engine.execute_by_name(fn_name, args, &[], fuel);
    match (&r0, &r1) {
        (Ok(v0), Ok(v1)) => assert_eq!(v0, v1, "{fn_name}({args:?}) value mismatch"),
        (Err(e0), Err(e1)) => {
            assert_eq!(e0.trap, e1.trap, "{fn_name}({args:?}) trap mismatch");
            assert_eq!(
                e0.backtrace.first().map(|f| f.pc),
                e1.backtrace.first().map(|f| f.pc),
                "{fn_name}({args:?}) trap_pc mismatch: tier0={e0:?} tier1={e1:?}"
            );
            assert_eq!(
                e0.fuel_limit, e1.fuel_limit,
                "{fn_name}({args:?}) fuel_limit mismatch"
            );
        }
        _ => panic!(
            "{fn_name}({args:?}) outcome mismatch:\n  tier0={r0:?}\n  tier1={r1:?}"
        ),
    }
    r0
}

/// 构造单函数极简 `.jbc` 模块（用于精准测试 `aux=0/1` 溢出、`NegI64`、`LoopIncLt` 极值等底层指令）。
fn build_raw_fn_module(
    name: &str,
    params: &[RegTy],
    extra_regs: &[RegTy],
    ret_ty: RegTy,
    const64: Vec<u64>,
    code: Vec<u64>,
) -> VerifiedModule {
    let mut reg_types = params.to_vec();
    reg_types.extend_from_slice(extra_regs);
    let m = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64,
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: Vec::new(),
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: name.to_string(),
            file: format!("{name}.jian"),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: params.len() as u16,
            has_sret: false,
            ret_reg_ty: ret_ty,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types,
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code,
            line_table: Vec::new(),
        }],
    };
    let bytes = encode_jbc(&m).expect("encode raw fn module");
    verify_jbc_bytes("raw.jbc", &bytes).expect("verify raw fn module")
}

#[test]
fn t5_01_scalar_i64_u64_bool_and_extremes_parity() {
    let verified = compile_and_verify(
        "t5_01.jian",
        r#"pub fn arith_i64(a: I64, b: I64) -> I64 uses [] {
    let s: I64 = a + b;
    let d: I64 = s - a;
    let p: I64 = d * 3;
    let q: I64 = p / 2;
    let r: I64 = p % 2;
    let neg: I64 = -r;
    return q + neg;
}

pub fn arith_u64(a: U64, b: U64) -> U64 uses [] {
    let s: U64 = a + b;
    let d: U64 = s - b;
    let p: U64 = d * 5_u64;
    let q: U64 = p / 3_u64;
    let r: U64 = p % 3_u64;
    return q + r;
}

pub fn cmp_logic(a: I64, b: I64, u: U64, v: U64, flag: Bool) -> Bool uses [] {
    let c1: Bool = (a < b) && (a <= b) && (a != b);
    let c2: Bool = (u >= v) || (u == v);
    let c3: Bool = (!flag) == c1;
    return c3 != c2;
}
"#,
    );
    for fid in 0..verified.module().functions.len() {
        assert!(is_smoke_jit_eligible(verified.module(), fid));
    }
    let engine = JitSmokeEngine::compile_module(&verified).expect("compile t5_01");
    assert_eq!(engine.compiled_count(), 3);

    for (a, b) in [
        (0, 0),
        (17, -9),
        (-1000, 333),
        (1_000_000_000, 123_456_789),
        (i64::MAX / 8, -100),
        (i64::MIN / 8, 100),
    ] {
        let r = assert_tier0_tier1_parity(
            &verified,
            &engine,
            "arith_i64",
            &[VmArg::Val(HostVal::I64(a)), VmArg::Val(HostVal::I64(b))],
            None,
        );
        assert!(r.is_ok());
    }

    for (a, b) in [
        (0u64, 0u64),
        (42, 19),
        (1_000_000_000_000, 999_999),
        (u64::MAX / 10, 100),
    ] {
        let r = assert_tier0_tier1_parity(
            &verified,
            &engine,
            "arith_u64",
            &[VmArg::Val(HostVal::U64(a)), VmArg::Val(HostVal::U64(b))],
            None,
        );
        assert!(r.is_ok());
    }

    for flag in [false, true] {
        for (a, b, u, v) in [
            (-5, 10, 100u64, 50u64),
            (10, 10, 0u64, u64::MAX),
            (i64::MIN, i64::MAX, u64::MAX, u64::MAX),
        ] {
            let r = assert_tier0_tier1_parity(
                &verified,
                &engine,
                "cmp_logic",
                &[
                    VmArg::Val(HostVal::I64(a)),
                    VmArg::Val(HostVal::I64(b)),
                    VmArg::Val(HostVal::U64(u)),
                    VmArg::Val(HostVal::U64(v)),
                    VmArg::Val(HostVal::Bool(flag)),
                ],
                None,
            );
            assert!(r.is_ok());
        }
    }
}

#[test]
fn t5_02_exact_trap_parity_overflow_div_neg_assert_and_loop_max() {
    // 1. AddI64/SubI64/MulI64/DivI64/RemI64/NegI64 严格区分 aux=0 (IntOverflow) 与 aux=1 (FixedOverflow)
    for aux in [0u8, 1u8] {
        let expected_trap = if aux == 0 {
            VmTrap::IntOverflow
        } else {
            VmTrap::FixedOverflow
        };

        // AddI64 overflow
        let m_add = build_raw_fn_module(
            "add",
            &[RegTy::I64, RegTy::I64],
            &[RegTy::I64],
            RegTy::I64,
            vec![],
            vec![
                enc_rrr(Opcode::AddI64, aux, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
        );
        let e_add = JitSmokeEngine::compile_module(&m_add).expect("jit add");
        let err = assert_tier0_tier1_parity(
            &m_add,
            &e_add,
            "add",
            &[VmArg::Val(HostVal::I64(i64::MAX)), VmArg::Val(HostVal::I64(1))],
            None,
        )
        .unwrap_err();
        assert_eq!(err.trap, expected_trap);

        // MulI64 overflow (smulhi 精确检测)
        let m_mul = build_raw_fn_module(
            "mul",
            &[RegTy::I64, RegTy::I64],
            &[RegTy::I64],
            RegTy::I64,
            vec![],
            vec![
                enc_rrr(Opcode::MulI64, aux, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
        );
        let e_mul = JitSmokeEngine::compile_module(&m_mul).expect("jit mul");
        let err = assert_tier0_tier1_parity(
            &m_mul,
            &e_mul,
            "mul",
            &[
                VmArg::Val(HostVal::I64(i64::MAX / 2 + 10)),
                VmArg::Val(HostVal::I64(2)),
            ],
            None,
        )
        .unwrap_err();
        assert_eq!(err.trap, expected_trap);

        // NegI64(i64::MIN)
        let m_neg = build_raw_fn_module(
            "neg",
            &[RegTy::I64],
            &[RegTy::I64],
            RegTy::I64,
            vec![],
            vec![
                enc_rrr(Opcode::NegI64, aux, 1, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
        );
        let e_neg = JitSmokeEngine::compile_module(&m_neg).expect("jit neg");
        let err = assert_tier0_tier1_parity(
            &m_neg,
            &e_neg,
            "neg",
            &[VmArg::Val(HostVal::I64(i64::MIN))],
            None,
        )
        .unwrap_err();
        assert_eq!(err.trap, expected_trap);

        // DivI64(i64::MIN, -1) & DivI64(1, 0)（零 SIGFPE）
        let m_div = build_raw_fn_module(
            "div",
            &[RegTy::I64, RegTy::I64],
            &[RegTy::I64],
            RegTy::I64,
            vec![],
            vec![
                enc_rrr(Opcode::DivI64, aux, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
        );
        let e_div = JitSmokeEngine::compile_module(&m_div).expect("jit div");
        let err_ovf = assert_tier0_tier1_parity(
            &m_div,
            &e_div,
            "div",
            &[VmArg::Val(HostVal::I64(i64::MIN)), VmArg::Val(HostVal::I64(-1))],
            None,
        )
        .unwrap_err();
        assert_eq!(err_ovf.trap, expected_trap);
        let err_zero = assert_tier0_tier1_parity(
            &m_div,
            &e_div,
            "div",
            &[VmArg::Val(HostVal::I64(1)), VmArg::Val(HostVal::I64(0))],
            None,
        )
        .unwrap_err();
        assert_eq!(err_zero.trap, VmTrap::DivByZero);

        // RemI64(i64::MIN, -1) & RemI64(1, 0)
        let m_rem = build_raw_fn_module(
            "rem",
            &[RegTy::I64, RegTy::I64],
            &[RegTy::I64],
            RegTy::I64,
            vec![],
            vec![
                enc_rrr(Opcode::RemI64, aux, 2, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
        );
        let e_rem = JitSmokeEngine::compile_module(&m_rem).expect("jit rem");
        let err_ovf = assert_tier0_tier1_parity(
            &m_rem,
            &e_rem,
            "rem",
            &[VmArg::Val(HostVal::I64(i64::MIN)), VmArg::Val(HostVal::I64(-1))],
            None,
        )
        .unwrap_err();
        assert_eq!(err_ovf.trap, expected_trap);
        let err_zero = assert_tier0_tier1_parity(
            &m_rem,
            &e_rem,
            "rem",
            &[VmArg::Val(HostVal::I64(1)), VmArg::Val(HostVal::I64(0))],
            None,
        )
        .unwrap_err();
        assert_eq!(err_zero.trap, VmTrap::DivByZero);
    }

    // 2. U64 溢出与除零
    let m_u64 = build_raw_fn_module(
        "u64_mul",
        &[RegTy::U64, RegTy::U64],
        &[RegTy::U64],
        RegTy::U64,
        vec![],
        vec![
            enc_rrr(Opcode::MulU64, 0, 2, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 2, 0),
        ],
    );
    let e_u64 = JitSmokeEngine::compile_module(&m_u64).expect("jit u64");
    let err = assert_tier0_tier1_parity(
        &m_u64,
        &e_u64,
        "u64_mul",
        &[VmArg::Val(HostVal::U64(u64::MAX)), VmArg::Val(HostVal::U64(2))],
        None,
    )
    .unwrap_err();
    assert_eq!(err.trap, VmTrap::IntOverflow);

    // 3. AssertTrue 精化违约对齐
    let m_assert = build_raw_fn_module(
        "chk_ref",
        &[RegTy::Bool],
        &[RegTy::I64],
        RegTy::I64,
        vec![],
        vec![
            enc_ri(Opcode::AssertTrue, 0, 0, TrapKind::RefinementViolation as u32),
            enc_ri(Opcode::ConstI32Sign, 0, 1, 7),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
    );
    let e_assert = JitSmokeEngine::compile_module(&m_assert).expect("jit assert");
    let ok = assert_tier0_tier1_parity(
        &m_assert,
        &e_assert,
        "chk_ref",
        &[VmArg::Val(HostVal::Bool(true))],
        None,
    )
    .expect("assert true");
    assert_eq!(ok, HostVal::I64(7));
    let err = assert_tier0_tier1_parity(
        &m_assert,
        &e_assert,
        "chk_ref",
        &[VmArg::Val(HostVal::Bool(false))],
        None,
    )
    .unwrap_err();
    assert_eq!(err.trap, VmTrap::RefinementViolation);

    // 4. LoopIncLtI64(i64::MAX) 与 LoopIncLtU64(u64::MAX) 零死循环与精确迭代次数
    // fn count_i64(start: I64, end: I64) -> I64: if start >= end return 0; loop { cnt += 1; LoopIncLtI64(start, end) -> body }
    let m_li = build_raw_fn_module(
        "loop_i64",
        &[RegTy::I64, RegTy::I64],
        &[RegTy::I64, RegTy::I64],
        RegTy::I64,
        vec![],
        vec![
            enc_ri(Opcode::ConstI32Sign, 0, 2, 0), // r2 = cnt = 0
            enc_ri(Opcode::ConstI32Sign, 0, 3, 1), // r3 = 1
            enc_br(Opcode::JmpIfGeI64, 2, 0, 1),   // pc=2: if r0 >= r1 goto pc=5 (2+1+2)
            enc_rrr(Opcode::AddI64, 0, 2, 2, 3),   // pc=3: cnt += 1
            enc_br(Opcode::LoopIncLtI64, -2, 0, 1), // pc=4: if r0 < r1 { r0++; if r0 < r1 goto pc=3 (4+1-2) }
            enc_rrr(Opcode::Ret, 0, 0, 2, 0),      // pc=5: return cnt
        ],
    );
    let e_li = JitSmokeEngine::compile_module(&m_li).expect("jit loop_i64");
    for (s, e, exp) in [
        (i64::MAX, i64::MAX, 0),
        (i64::MAX - 1, i64::MAX, 1),
        (i64::MAX - 3, i64::MAX, 3),
        (i64::MIN, i64::MIN + 4, 4),
    ] {
        let r = assert_tier0_tier1_parity(
            &m_li,
            &e_li,
            "loop_i64",
            &[VmArg::Val(HostVal::I64(s)), VmArg::Val(HostVal::I64(e))],
            Some(1_000),
        )
        .expect("loop_i64 ok");
        assert_eq!(r, HostVal::I64(exp));
    }

    let m_lu = build_raw_fn_module(
        "loop_u64",
        &[RegTy::U64, RegTy::U64],
        &[RegTy::U64, RegTy::U64],
        RegTy::U64,
        vec![],
        vec![
            enc_ri(Opcode::ConstU32Zero, 0, 2, 0),
            enc_ri(Opcode::ConstU32Zero, 0, 3, 1),
            enc_br(Opcode::JmpIfGeU64, 2, 0, 1),
            enc_rrr(Opcode::AddU64, 0, 2, 2, 3),
            enc_br(Opcode::LoopIncLtU64, -2, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 2, 0),
        ],
    );
    let e_lu = JitSmokeEngine::compile_module(&m_lu).expect("jit loop_u64");
    for (s, e, exp) in [
        (u64::MAX, u64::MAX, 0u64),
        (u64::MAX - 1, u64::MAX, 1u64),
        (u64::MAX - 5, u64::MAX, 5u64),
    ] {
        let r = assert_tier0_tier1_parity(
            &m_lu,
            &e_lu,
            "loop_u64",
            &[VmArg::Val(HostVal::U64(s)), VmArg::Val(HostVal::U64(e))],
            Some(1_000),
        )
        .expect("loop_u64 ok");
        assert_eq!(r, HostVal::U64(exp));
    }
}

#[test]
fn t5_03_fixed_mul_extremes_and_b1_2m_checksum_parity() {
    // 1. MulPriceQty / MulFixedBps 极值与 FixedOverflow 陷阱对齐
    let m_fx = build_raw_fn_module(
        "mul_pq",
        &[RegTy::I64, RegTy::I64],
        &[RegTy::I64],
        RegTy::I64,
        vec![],
        vec![
            enc_rrr(Opcode::MulPriceQty, 0, 2, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 2, 0),
        ],
    );
    let e_fx = JitSmokeEngine::compile_module(&m_fx).expect("jit mul_pq");
    let err = assert_tier0_tier1_parity(
        &m_fx,
        &e_fx,
        "mul_pq",
        &[
            VmArg::Val(HostVal::I64(i64::MAX)),
            VmArg::Val(HostVal::I64(i64::MAX)),
        ],
        None,
    )
    .unwrap_err();
    assert_eq!(err.trap, VmTrap::FixedOverflow);

    let m_bps = build_raw_fn_module(
        "mul_bps",
        &[RegTy::I64, RegTy::I64],
        &[RegTy::I64],
        RegTy::I64,
        vec![],
        vec![
            enc_rrr(Opcode::MulFixedBps, 0, 2, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 2, 0),
        ],
    );
    let e_bps = JitSmokeEngine::compile_module(&m_bps).expect("jit mul_bps");
    let err_bps = assert_tier0_tier1_parity(
        &m_bps,
        &e_bps,
        "mul_bps",
        &[
            VmArg::Val(HostVal::I64(i64::MAX)),
            VmArg::Val(HostVal::I64(100_000)),
        ],
        None,
    )
    .unwrap_err();
    assert_eq!(err_bps.trap, VmTrap::FixedOverflow);

    // 2. B1 2,000,000 次定点结算（benchmarks/bench_fixed_settlement.jian）精准对拍 CHECKSUM=63418149
    let b1_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("bench_fixed_settlement.jian");
    let b1_src = std::fs::read_to_string(&b1_path).expect("read B1 benchmark");
    let verified = compile_and_verify("bench_fixed_settlement.jian", &b1_src);
    let settle_fid = verified
        .module()
        .functions
        .iter()
        .position(|f| f.name == "run_settlement")
        .expect("find run_settlement");
    assert!(
        is_smoke_jit_eligible(verified.module(), settle_fid),
        "run_settlement must be eligible for smoke JIT"
    );

    let engine = JitSmokeEngine::compile_module(&verified).expect("compile B1");
    let res = assert_tier0_tier1_parity(
        &verified,
        &engine,
        "run_settlement",
        &[VmArg::Val(HostVal::I64(2_000_000))],
        None,
    )
    .expect("B1 2M settlement");
    assert_eq!(res, HostVal::I64(63418149));
}

#[test]
fn t5_04_dual_source_state_view_cold_and_stack_and_invalid_bool_oob() {
    let verified = compile_and_verify(
        "t5_04.jian",
        r#"state Pad {
    dummy: I64,
}
state Book {
    id: I64,
    seq: U64,
    active: Bool,
    px: I64,
}
pub fn inspect_book(v: StateView<Book>) -> I64 reads [Book] uses [] {
    if v.active {
        return v.id + v.px + 100;
    }
    return v.id - v.px;
}
pub fn inspect_seq(v: StateView<Book>) -> U64 reads [Book] uses [] {
    return v.seq;
}
"#,
    );
    let engine = JitSmokeEngine::compile_module(&verified).expect("compile t5_04");
    let inspect_fid = engine
        .compiled_fn_id_by_name("inspect_book")
        .expect("inspect_book compiled");
    let seq_fid = engine
        .compiled_fn_id_by_name("inspect_seq")
        .expect("inspect_seq compiled");

    // 构造 Book 规范小端 repr(C) 字节（按实际 LayoutTable 字段偏移写入）
    let book_lid = verified
        .module()
        .cold_schemas
        .iter()
        .find(|cs| cs.canonical_name == "Book")
        .expect("Book cold schema")
        .layout_id;
    let book_lay = &verified.module().layouts[book_lid as usize];
    let mut book_bytes = vec![0u8; book_lay.size as usize];
    let mut bool_off = 0usize;
    if let jian_vm::layout::LayoutKind::StateBlock { fields, .. } = &book_lay.kind {
        for fd in fields {
            let off = fd.offset as usize;
            match fd.name.as_str() {
                "id" => book_bytes[off..off + 8].copy_from_slice(&500i64.to_le_bytes()),
                "seq" => book_bytes[off..off + 8].copy_from_slice(&99_001u64.to_le_bytes()),
                "active" => {
                    book_bytes[off] = 1u8;
                    bool_off = off;
                }
                "px" => book_bytes[off..off + 8].copy_from_slice(&250i64.to_le_bytes()),
                _ => {}
            }
        }
    } else {
        panic!("expected StateBlock layout for Book");
    }

    let pad_lid = verified
        .module()
        .cold_schemas
        .iter()
        .find(|cs| cs.canonical_name == "Pad")
        .expect("Pad cold schema")
        .layout_id;

    // 1. 来源 A：VmArg::ColdView（REGION_COLD = 1，先分配 Pad 确保非零偏移！）
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).expect("vm init");
    let _pad_h = vm.alloc_cold_state(pad_lid, None).expect("alloc Pad");
    let book_h = vm
        .alloc_cold_state(book_lid, Some(&book_bytes))
        .expect("alloc Book");
    assert!(book_h.offset > 0, "Book cold handle must have non-zero offset");

    let mut host = NoopHost;
    let v0_cold = vm
        .call_by_name("inspect_book", &[VmArg::ColdView(&book_h)], &mut host)
        .expect("tier0 cold");
    let v1_cold = engine
        .execute_by_name(
            "inspect_book",
            &[VmArg::ColdView(&book_h)],
            vm.cold_mem_slice(),
            None,
        )
        .expect("tier1 cold");
    assert_eq!(v0_cold, HostVal::I64(850));
    assert_eq!(v1_cold, v0_cold);

    let s0_cold = vm
        .call_by_name("inspect_seq", &[VmArg::ColdView(&book_h)], &mut host)
        .expect("tier0 seq cold");
    let s1_cold = engine
        .execute_by_name(
            "inspect_seq",
            &[VmArg::ColdView(&book_h)],
            vm.cold_mem_slice(),
            None,
        )
        .expect("tier1 seq cold");
    assert_eq!(s0_cold, HostVal::U64(99_001));
    assert_eq!(s1_cold, s0_cold);

    // 2. 来源 B：VmArg::Val(HostVal::Bytes)（REGION_STACK = 0）
    let mut inactive_bytes = book_bytes.clone();
    inactive_bytes[bool_off] = 0u8;
    let v0_stk = vm
        .call_by_name(
            "inspect_book",
            &[VmArg::Val(HostVal::Bytes(inactive_bytes.clone()))],
            &mut host,
        )
        .expect("tier0 stack bytes");
    let v1_stk = engine
        .execute_by_name(
            "inspect_book",
            &[VmArg::Val(HostVal::Bytes(inactive_bytes))],
            &[],
            None,
        )
        .expect("tier1 stack bytes");
    assert_eq!(v0_stk, HostVal::I64(250));
    assert_eq!(v1_stk, v0_stk);

    // 3. 闭环 Major-01：execute_by_name 必须与 Tier-0 Vm::call_by_name 一致校验精化区间、非法 Bool=2 与错误长度
    let mut bad_bool_bytes = book_bytes.clone();
    bad_bool_bytes[bool_off] = 2u8;
    let bad_bool_v0 = vm
        .call_by_name(
            "inspect_seq",
            &[VmArg::Val(HostVal::Bytes(bad_bool_bytes.clone()))],
            &mut host,
        )
        .unwrap_err();
    let bad_bool_v1 = engine
        .execute_by_name(
            "inspect_seq",
            &[VmArg::Val(HostVal::Bytes(bad_bool_bytes.clone()))],
            &[],
            None,
        )
        .unwrap_err();
    assert!(matches!(bad_bool_v0.trap, VmTrap::HostError(_)));
    assert!(matches!(bad_bool_v1.trap, VmTrap::HostError(_)));

    for bad_len_bytes in [vec![0u8; 4], vec![0u8; 64]] {
        let e0 = vm
            .call_by_name(
                "inspect_seq",
                &[VmArg::Val(HostVal::Bytes(bad_len_bytes.clone()))],
                &mut host,
            )
            .unwrap_err();
        let e1 = engine
            .execute_by_name(
                "inspect_seq",
                &[VmArg::Val(HostVal::Bytes(bad_len_bytes))],
                &[],
                None,
            )
            .unwrap_err();
        assert!(matches!(e0.trap, VmTrap::HostError(_)));
        assert!(matches!(e1.trap, VmTrap::HostError(_)));
    }

    // 含精化区间字段的 StateBlock：越界 Bytes 必须同时在 Tier-0 与 Tier-1 报 RefinementViolation，合法 Record 同返成功
    let ref_verified = compile_and_verify(
        "t5_04_ref.jian",
        r#"state RiskCfg {
    max_lot: I64<1..=100>,
}
pub fn get_lot(v: StateView<RiskCfg>) -> I64 reads [RiskCfg] uses [] {
    return v.max_lot;
}
"#,
    );
    let ref_engine = JitSmokeEngine::compile_module(&ref_verified).expect("compile RiskCfg");
    let bad_lot = 999_i64.to_le_bytes().to_vec();
    let e_ref = assert_tier0_tier1_parity(
        &ref_verified,
        &ref_engine,
        "get_lot",
        &[VmArg::Val(HostVal::Bytes(bad_lot))],
        None,
    )
    .unwrap_err();
    assert_eq!(e_ref.trap, VmTrap::RefinementViolation);
    let ok_rec = assert_tier0_tier1_parity(
        &ref_verified,
        &ref_engine,
        "get_lot",
        &[VmArg::Val(HostVal::Record(vec![HostVal::I64(50)]))],
        None,
    )
    .expect("valid RiskCfg Record");
    assert_eq!(ok_rec, HostVal::I64(50));

    // 4. 底层 execute_raw 验证越界指针（REGION_STACK / REGION_COLD）、非法区域标签（region=2）与非法 Bool=2 均统一返 VmTrap::Unreachable
    let e_bad_bool = engine
        .execute_raw(
            inspect_fid,
            &[encode_ptr(REGION_STACK, 0)],
            &[],
            &bad_bool_bytes,
            None,
        )
        .unwrap_err();
    assert_eq!(e_bad_bool.trap, VmTrap::Unreachable);

    let e_oob_stack = engine
        .execute_raw(seq_fid, &[encode_ptr(REGION_STACK, 0)], &[], &[0u8; 4], None)
        .unwrap_err();
    assert_eq!(e_oob_stack.trap, VmTrap::Unreachable);

    let e_oob_cold = engine
        .execute_raw(seq_fid, &[encode_ptr(REGION_COLD, 64)], &[0u8; 16], &[], None)
        .unwrap_err();
    assert_eq!(e_oob_cold.trap, VmTrap::Unreachable);

    let bad_region_ptr = 2u64 << 62;
    let e_bad_reg = engine
        .execute_raw(seq_fid, &[bad_region_ptr], &book_bytes, &book_bytes, None)
        .unwrap_err();
    assert_eq!(e_bad_reg.trap, VmTrap::Unreachable);
}

#[test]
fn t5_05_asymmetric_branch_loop_fuel_exact_trap_pc_parity() {
    let verified = compile_and_verify(
        "t5_05.jian",
        r#"pub fn asym_loop(n: I64) -> I64 uses [] {
    let mut acc: I64 = 1;
    for i in 0..n {
        if (i % 3) == 0 {
            let a: I64 = acc + i;
            let b: I64 = a * 3;
            let c: I64 = b - i;
            let d: I64 = c / 2;
            let e: I64 = d + 17;
            acc = e % 100_000;
        } else {
            acc = acc + 1;
        }
    }
    return acc;
}
"#,
    );
    let engine = JitSmokeEngine::compile_module(&verified).expect("compile t5_05");
    assert!(engine.compiled_fn_id_by_name("asym_loop").is_some());

    // 不同 Fuel 配额下必须都在完全相同的 trap_pc 触发 VmTrap::OutOfFuel
    for fuel in [15u64, 37, 73, 128, 255, 512, 1024] {
        let err = assert_tier0_tier1_parity(
            &verified,
            &engine,
            "asym_loop",
            &[VmArg::Val(HostVal::I64(5_000))],
            Some(fuel),
        )
        .unwrap_err();
        assert_eq!(err.trap, VmTrap::OutOfFuel);
        assert_eq!(err.fuel_limit, Some(fuel));
    }

    // 足够 Fuel 时正常完成且返回值一致
    let ok = assert_tier0_tier1_parity(
        &verified,
        &engine,
        "asym_loop",
        &[VmArg::Val(HostVal::I64(30))],
        Some(100_000),
    );
    assert!(ok.is_ok());
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

#[test]
fn t5_06_100_random_differential_programs_zero_divergence() {
    let mut rng = XorShift64(0x2B56_0100_CAFE_BABE);
    for case_id in 0..100 {
        let n = rng.range_i64(5, 45);
        let c1 = rng.range_i64(-50, 50);
        let c2 = rng.range_i64(1, 29);
        let c3 = rng.range_i64(2, 13);
        let mode = rng.next_u64() % 4;
        let src = format!(
            r#"pub fn rand_fn(x: I64, y: I64) -> I64 uses [] {{
    let mut acc: I64 = x + ({c1});
    let mut k: I64 = y;
    for i in 0..{n} {{
        if ((acc + i) % {c3}) == 0 {{
            acc = acc + k - {c2};
            k = k + 1;
        }} else {{
            let t: I64 = (acc * 3 + i) % 1000003;
            acc = t - ({mode_off});
        }}
        if acc > 500000 {{
            acc = acc / {c2};
        }}
    }}
    return acc + k;
}}
"#,
            mode_off = match mode {
                0 => "i",
                1 => "k",
                2 => "x",
                _ => "y",
            }
        );
        let verified = compile_and_verify(&format!("rand_{case_id}.jian"), &src);
        let engine = JitSmokeEngine::compile_module(&verified).expect("jit rand_fn");
        assert!(engine.compiled_fn_id_by_name("rand_fn").is_some());

        let x = rng.range_i64(-1000, 1000);
        let y = rng.range_i64(-1000, 1000);
        let fuel = if case_id % 5 == 0 {
            Some(rng.range_i64(20, 400) as u64)
        } else {
            None
        };
        let _ = assert_tier0_tier1_parity(
            &verified,
            &engine,
            "rand_fn",
            &[VmArg::Val(HostVal::I64(x)), VmArg::Val(HostVal::I64(y))],
            fuel,
        );
    }
}

#[test]
fn t5_07_ineligible_functions_fallback_to_tier0_cleanly() {
    let verified = compile_and_verify(
        "t5_07.jian",
        r#"struct Pair { a: I64, b: I64 }

pub fn eligible_add(x: I64, y: I64) -> I64 uses [] {
    return x + y;
}

pub fn str_fn(s: Str) -> Str uses [] {
    return s;
}

pub fn sret_fn(x: I64) -> Pair uses [] {
    return Pair { a: x, b: x + 1 };
}

pub fn fixed_from_int_fn(x: I64) -> I64 uses [] {
    match Price::from_int(x) {
        Option::Some(p) => { return p.raw(); }
        Option::None => { return -1; }
    }
}

pub async fn async_fn_skip(x: I64) -> I64 uses [] {
    return x + 1;
}
"#,
    );

    let m = verified.module();
    let find = |name: &str| m.functions.iter().position(|f| f.name == name).unwrap();
    assert!(is_smoke_jit_eligible(m, find("eligible_add")));
    assert!(!is_smoke_jit_eligible(m, find("str_fn")));
    assert!(!is_smoke_jit_eligible(m, find("sret_fn")));
    assert!(!is_smoke_jit_eligible(m, find("fixed_from_int_fn")));
    assert!(!is_smoke_jit_eligible(m, find("async_fn_skip")));

    let engine = JitSmokeEngine::compile_module(&verified).expect("compile mixed module");
    assert_eq!(engine.compiled_count(), 1);
    assert!(engine.has_compiled_fn(find("eligible_add")));
    assert!(!engine.has_compiled_fn(find("str_fn")));
    assert!(!engine.has_compiled_fn(find("sret_fn")));
    assert!(!engine.has_compiled_fn(find("fixed_from_int_fn")));
    assert!(!engine.has_compiled_fn(find("async_fn_skip")));

    // 不合资格函数无缝回退 Tier-0 VM 正常执行
    let mut vm = Vm::new(verified, VmConfig::default()).expect("vm init");
    let mut host = NoopHost;
    let s_res = vm
        .call_by_name("str_fn", &[VmArg::Val(HostVal::Str("hello".to_string()))], &mut host)
        .expect("tier0 str_fn");
    assert_eq!(s_res, HostVal::Str("hello".to_string()));
    let fx_res = vm
        .call_by_name("fixed_from_int_fn", &[VmArg::Val(HostVal::I64(5))], &mut host)
        .expect("tier0 fixed_from_int_fn");
    assert_eq!(fx_res, HostVal::I64(500_000_000));
}

#[test]
fn t5_08_b1_in_process_tier1_vs_tier0_speedup_smoke() {
    let b1_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("bench_fixed_settlement.jian");
    let b1_src = std::fs::read_to_string(&b1_path).expect("read B1 benchmark");
    let verified = compile_and_verify("bench_fixed_settlement.jian", &b1_src);
    let engine = JitSmokeEngine::compile_module(&verified).expect("compile B1");

    let mut vm = Vm::new(
        verified,
        VmConfig {
            max_cold_bytes: 0,
            ..VmConfig::default()
        },
    )
    .expect("vm init");
    let mut host = NoopHost;
    let iters = [VmArg::Val(HostVal::I64(2_000_000))];

    let t0_start = Instant::now();
    let r0 = vm
        .call_by_name("run_settlement", &iters, &mut host)
        .expect("tier0 B1");
    let t0_ms = t0_start.elapsed().as_secs_f64() * 1000.0;

    let t1_start = Instant::now();
    let r1 = engine
        .execute_by_name("run_settlement", &iters, &[], None)
        .expect("tier1 B1");
    let t1_ms = t1_start.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(r0, HostVal::I64(63418149));
    assert_eq!(r1, HostVal::I64(63418149));
    eprintln!(
        "[T5-08 B1 2M] Tier-0: {t0_ms:.2} ms | Tier-1 Cranelift JIT: {t1_ms:.2} ms | speedup: {:.2}x",
        t0_ms / t1_ms.max(0.001)
    );
    assert!(
        t1_ms < t0_ms,
        "Tier-1 JIT ({t1_ms:.2}ms) should beat Tier-0 ({t0_ms:.2}ms) on B1 2M settlement"
    );
}

#[test]
fn t5_09_jit_engine_repeated_compile_and_drop_lifecycle_stress() {
    let verified = compile_and_verify(
        "t5_09.jian",
        r#"pub fn sum_to(n: I64) -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..n {
        s = s + i;
    }
    return s;
}
"#,
    );

    // 连续 32 轮编译-执行-析构循环，验证 JIT 代码页安全回收无悬垂/崩溃
    for round in 0..32i64 {
        let engine = JitSmokeEngine::compile_module(&verified).expect("compile round");
        let n = 100 + round;
        let out = engine
            .execute_by_name("sum_to", &[VmArg::Val(HostVal::I64(n))], &[], None)
            .expect("exec round");
        assert_eq!(out, HostVal::I64(n * (n - 1) / 2));
        drop(engine);
    }
}

#[test]
fn t5_10_unverified_or_tampered_jbc_cannot_enter_jit_engine() {
    // 1. 垃圾字节无法通过 verify_jbc_bytes 构造 VerifiedModule
    assert!(verify_jbc_bytes("bad.jbc", b"NOT_A_VALID_JBC").is_err());

    // 2. 合法字节码被篡改后同样被 Verifier 拦截，无法进入 JitSmokeEngine::compile_module
    let (mut bytes, _) = compile_to_jbc(
        "t5_10.jian",
        "pub fn ok(x: I64) -> I64 uses [] { return x + 1; }\n",
    )
    .expect("compile ok");
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(verify_jbc_bytes("tampered.jbc", &bytes).is_err());
}
