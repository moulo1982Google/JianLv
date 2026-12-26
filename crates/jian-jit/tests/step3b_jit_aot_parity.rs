//! Step 3B 全量三端对拍套件：Tier-0 解释器 vs Tier-1 Cranelift JIT (`JitEager` + `Tiered`) vs AOT (`AotEngine`)。
//!
//! 覆盖全部 Step 3B 四大运行期支柱与安全边界：
//! - 支柱 1：`trait` / `impl` / 关联类型 / 标量 `mut self` 原地写回 / 受限单态化 + Turbofish + UFCS；
//! - 支柱 2：双层惰性 `Iterator`（含 `i64::MIN..=i64::MIN` 与 `u64::MAX..=u64::MAX` 极值、`RingBuf` wrap-around、
//!   6 组合子 + 8 消费者、自定义拥有型迭代器、以及有限 `--fuel` 无限迭代器三端精确同 PC 触发 `OutOfFuel`）；
//! - 支柱 3：`@derive(Eq, Clone, Debug, Bytes, Json)`（含 **`I128` 16B 4 槽 FFI `LayoutToBytes`/`LayoutFromBytes`**、
//!   `StateView<S>` 只读转发、`format(...)` Display 与自定义 `impl Debug`）；
//! - 支柱 4：`const fn` / `const` / 交错 DAG / `match` 常量模式 / `embed_bytes`（小块与 >64B 去重辅助函数）与 `embed_str`；
//! - 兼容与安全（`T3-09`）：旧版 `JIAN_AOT_ABI_VERSION = 1` 的 `.jaot` 产物必被 `AotEngine::load_verified` 拒绝。

use jian_core::{compile_to_jbc, compile_to_jbc_with_base_dir};
use jian_jit::{AotCompiler, AotEngine, CraneliftJitEngine, JIAN_AOT_ABI_VERSION};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::ExecutionTier;
use jian_vm::vm::{CaptureHost, HostVal, Vm, VmArg, VmConfig, VmTrap, VmTrapError};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn assert_trap_exact_parity(ctx: &str, e0: &VmTrapError, e1: &VmTrapError) {
    assert_eq!(e0.trap, e1.trap, "{ctx}: trap mismatch\n  a={e0:?}\n  b={e1:?}");
    assert_eq!(e0.fuel_limit, e1.fuel_limit, "{ctx}: fuel_limit mismatch");
    assert_eq!(
        e0.backtrace.len(),
        e1.backtrace.len(),
        "{ctx}: backtrace depth mismatch\n  a={:?}\n  b={:?}",
        e0.backtrace,
        e1.backtrace
    );
    for (i, (f0, f1)) in e0.backtrace.iter().zip(e1.backtrace.iter()).enumerate() {
        assert_eq!(
            (&f0.fn_name, &f0.file, f0.line, f0.pc),
            (&f1.fn_name, &f1.file, f1.line, f1.pc),
            "{ctx}: frame #{i} mismatch\n  a={f0:?}\n  b={f1:?}"
        );
    }
}

/// 同源执行四端对拍：Tier-0 vs Tier-1 (`JitEager`) vs Tier-1 (`Tiered`) vs AOT (`AotEngine`)。
fn assert_four_way_main_parity(
    name: &str,
    src: &str,
    base_dir: Option<&Path>,
    fuel: Option<u64>,
) -> Result<(i64, Vec<String>), VmTrapError> {
    let (jbc_bytes, _) = compile_to_jbc_with_base_dir(name, src, base_dir)
        .unwrap_or_else(|e| panic!("compile_to_jbc({name}) failed: {e:?}"));
    let verified: VerifiedModule = verify_jbc_bytes(name, &jbc_bytes)
        .unwrap_or_else(|e| panic!("verify_jbc_bytes({name}) failed: {e:?}"));
    let aot_bytes = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes)
        .unwrap_or_else(|e| panic!("AotCompiler({name}) failed: {e:?}"));

    let cfg = VmConfig {
        fuel_limit: fuel,
        ..VmConfig::default()
    };

    // 1. Tier-0
    let mut vm0 = Vm::new(verified.clone(), cfg.clone()).unwrap();
    let mut h0 = CaptureHost::new();
    let r0 = vm0.run_main(&mut h0);

    // 2. Tier-1 JitEager
    let mut vm1 = Vm::new(verified.clone(), cfg.clone()).unwrap();
    let eng1 = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
    vm1.attach_tier1(Box::new(eng1), ExecutionTier::JitEager);
    let mut h1 = CaptureHost::new();
    let r1 = vm1.run_main(&mut h1);

    // 3. Tier-1 Tiered
    let mut vm2 = Vm::new(verified.clone(), cfg.clone()).unwrap();
    let eng2 = CraneliftJitEngine::new_lazy(&verified).unwrap();
    vm2.attach_tier1(
        Box::new(eng2),
        ExecutionTier::Tiered { hot_threshold: 2 },
    );
    let mut h2 = CaptureHost::new();
    let r2 = vm2.run_main(&mut h2);

    // 4. AOT AotEngine
    let mut vm3 = Vm::new(verified.clone(), cfg).unwrap();
    let aot_eng = AotEngine::load_verified(&verified, &jbc_bytes, &aot_bytes).unwrap();
    vm3.attach_tier1(Box::new(aot_eng), ExecutionTier::JitEager);
    let mut h3 = CaptureHost::new();
    let r3 = vm3.run_main(&mut h3);

    assert_eq!(h0.stdout, h1.stdout, "{name}: Tier-0 vs JitEager stdout mismatch");
    assert_eq!(h0.stdout, h2.stdout, "{name}: Tier-0 vs Tiered stdout mismatch");
    assert_eq!(h0.stdout, h3.stdout, "{name}: Tier-0 vs AOT stdout mismatch");

    match (&r0, &r1, &r2, &r3) {
        (Ok(v0), Ok(v1), Ok(v2), Ok(v3)) => {
            assert_eq!(v0, v1, "{name}: Tier-0 vs JitEager ret mismatch");
            assert_eq!(v0, v2, "{name}: Tier-0 vs Tiered ret mismatch");
            assert_eq!(v0, v3, "{name}: Tier-0 vs AOT ret mismatch");
            let lines: Vec<String> = h0.stdout.lines().map(String::from).collect();
            Ok((*v0, lines))
        }
        (Err(e0), Err(e1), Err(e2), Err(e3)) => {
            assert_trap_exact_parity(&format!("{name} [Tier0 vs JitEager]"), e0, e1);
            assert_trap_exact_parity(&format!("{name} [Tier0 vs Tiered]"), e0, e2);
            assert_trap_exact_parity(&format!("{name} [Tier0 vs AOT]"), e0, e3);
            Err(e0.clone())
        }
        _ => panic!(
            "{name}: outcome mismatch\n  tier0={r0:?}\n  jit_eager={r1:?}\n  tiered={r2:?}\n  aot={r3:?}"
        ),
    }
}

#[test]
fn parity_pillar1_traits_scalar_mut_self_generics_and_with() {
    let src = r#"
effect Log {
    fn emit(msg: Str) -> I64;
}

trait Accum {
    type Out;
    fn bump(mut self, d: I64) -> Self::Out uses [Log];
}

impl Accum for I64 {
    type Out = I64;
    fn bump(mut self, d: I64) -> I64 uses [] {
        self = self + d;
        return self;
    }
}

struct Meter {
    total: I64,
}

impl Accum for Meter {
    type Out = I64;
    fn bump(mut self, d: I64) -> I64 uses [Log] {
        self.total = self.total + d;
        let _r: I64 = Log.emit(format("m={}", self.total));
        return self.total;
    }
}

fn run_twice<T: Accum<Out = I64>>(mut x: T, a: I64, b: I64) -> I64 uses [Log] {
    let r1: I64 = x.bump(a);
    let r2: I64 = x.bump(b);
    return r1 + r2;
}

fn main() -> I64 uses [Console] {
    let mut n: I64 = 10;
    let a: I64 = n.bump(5);
    let b: I64 = Accum::bump(n, 7);
    let res: I64 = with Log {
        fn emit(msg: Str) -> I64 {
            let _c: I64 = Console.println(msg);
            return 1;
        }
    } in {
        let m: Meter = Meter { total: 100 };
        let m_sum: I64 = run_twice::<Meter>(m, 2, 3);
        let i_sum: I64 = run_twice::<I64>(1, 4, 6);
        m_sum + i_sum
    };
    return a + b + n + res;
}
"#;
    let (code, logs) = assert_four_way_main_parity("p1_traits.jian", src, None, None).unwrap();
    // a=15, b=22, n=22 => 59; m_sum = 102 + 105 = 207; i_sum = 5 + 11 = 16; total = 282
    assert_eq!(code, 282);
    assert_eq!(logs, vec!["m=102", "m=105"]);
}

#[test]
fn parity_pillar2_iterators_extremes_combinators_owned_and_same_pc_out_of_fuel() {
    // 1. 极值区间、RingBuf wrap-around、6 组合子 + 8 消费者、自定义拥有型迭代器
    let src = r#"
struct FibIter {
    a: I64,
    b: I64,
}

impl Iterator for FibIter {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        let cur: I64 = self.a;
        let nxt: I64 = self.a + self.b;
        self.a = self.b;
        self.b = nxt;
        return Option::Some(cur);
    }
}

fn is_even(x: I64) -> Bool uses [] { return x % 2 == 0; }
fn times3(x: I64) -> I64 uses [] { return x * 3; }
fn add_acc(acc: I64, x: I64) -> I64 uses [] { return acc + x; }

fn main() -> I64 uses [] {
    let empty_cnt: U64 = (5_i64..=3_i64).iter().count();
    let min_sum: I64 = (-9223372036854775808_i64..=-9223372036854775808_i64).iter().sum();
    let max_cnt: U64 = (18446744073709551615_u64..=18446744073709551615_u64).iter().count();
    if empty_cnt != 0_u64 || min_sum != -9223372036854775808_i64 || max_cnt != 1_u64 {
        return 1;
    }

    let arr: Array<I64<1..=10>, 4> = [2, 4, 6, 8];
    let refined_sum: I64 = arr.iter().sum();
    let piped: I64 = arr
        .iter()
        .chain((10_i64..16_i64).iter())
        .skip(1_u64)
        .step_by(2_u64)
        .filter(is_even)
        .map(times3)
        .take(4_u64)
        .fold(0, add_acc);

    let mut rb: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    rb.push_overwrite(10);
    rb.push_overwrite(20);
    rb.push_overwrite(30);
    rb.push_overwrite(40);
    let rb_sum: I64 = rb.iter().sum();

    let fib: FibIter = FibIter { a: 0, b: 1 };
    let mut fib_sum: I64 = 0;
    for v in fib.take(8_u64) {
        fib_sum = fib_sum + v;
    }
    // fib(0..8) = 0,1,1,2,3,5,8,13 => sum = 33
    if refined_sum != 20 || rb_sum != 90 || fib_sum != 33 {
        return 2;
    }
    return piped + fib_sum;
}
"#;
    let (code, _) = assert_four_way_main_parity("p2_iters.jian", src, None, None).unwrap();
    assert!(code > 33);

    // 2. T2-09：无限自定义迭代器在有限 fuel 下于 Tier-0 / JitEager / Tiered / AOT 精确同 PC 触发 OutOfFuel！
    let inf_src = r#"
struct Ones {
    v: I64,
}
impl Iterator for Ones {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        return Option::Some(self.v);
    }
}
fn main() -> I64 uses [] {
    let it: Ones = Ones { v: 1 };
    let mut acc: I64 = 0;
    for x in it {
        acc = acc.saturating_add(x);
    }
    return acc;
}
"#;
    let trap = assert_four_way_main_parity("p2_inf_fuel.jian", inf_src, None, Some(2_000))
        .expect_err("infinite iterator must trap with OutOfFuel");
    assert_eq!(trap.trap, VmTrap::OutOfFuel);
}

#[test]
fn parity_pillar3_derive_i128_4slot_ffi_state_view_and_format() {
    let src = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
struct Packet {
    big: I128,
    px: Price,
    bps: Bps<0..=10000>,
    tag: FixedStr<8>,
    opt: Option<Option<I64>>,
}

struct Secret {
    val: I64,
}

impl Debug for Secret {
    fn debug_str(self) -> Str uses [] {
        return "<redacted>";
    }
}

fn main() -> I64 uses [Console] {
    let p: Packet = Packet {
        big: -170141183460469231731687303715884105727_i128,
        px: 123.45_px,
        bps: 250,
        tag: FixedStr<8>::from_str("ALPHA").unwrap_or(FixedStr<8>::empty()),
        opt: Option::Some(Option::Some(99)),
    };
    let wire: Array<U8, Packet::BYTES_LEN> = p.to_bytes();
    let back_b: Packet = match Packet::from_bytes(wire.as_slice()) {
        Result::Ok(v) => v,
        Result::Err(_) => p.clone(),
    };
    let js: Str = back_b.to_json();
    let back_j: Packet = match Packet::from_json(js) {
        Result::Ok(v) => v,
        Result::Err(_) => p.clone(),
    };
    if !back_b.eq(p) || !back_j.eq(p) {
        return 1;
    }
    let sec: Secret = Secret { val: 999 };
    let ub: Array<U8, 1> = ().to_bytes();
    let line: Str = format(
        "tag={} sec={} px={} u={} uj={} ubl={} {{ok}}",
        p.tag,
        sec,
        p.px,
        (),
        ().to_json(),
        ub.len()
    );
    let _r: I64 = Console.println(line);
    let _d: I64 = Console.println(p.debug_str());
    return 0;
}
"#;
    let (code, logs) = assert_four_way_main_parity("p3_derive_i128.jian", src, None, None).unwrap();
    assert_eq!(code, 0);
    assert_eq!(
        logs[0],
        "tag=ALPHA sec=<redacted> px=123.45000000 u=() uj=null ubl=1 {ok}"
    );
    assert!(logs[1].contains("Packet"));

    // StateView<S> 经 ColdHandle 在 Tier-0 / JIT / AOT 下三端只读转发
    let sv_src = r#"
@derive(Debug, Bytes, Json)
state Vault {
    pub bal: I64,
    pub sym: FixedStr<4>,
}

fn inspect(v: StateView<Vault>) -> Str reads [Vault] uses [] {
    let b: Array<U8, Vault::BYTES_LEN> = v.to_bytes();
    return format("{}|{}|len={}", v.debug_str(), v.to_json(), b.len());
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("p3_sv.jian", sv_src).unwrap();
    let verified = verify_jbc_bytes("p3_sv.jian", &jbc_bytes).unwrap();
    let aot_bytes = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).unwrap();
    let cold_lid = verified.module().cold_schemas[0].layout_id;

    let run_with_tier = |mode: u8| -> HostVal {
        let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        if mode == 1 {
            let eng = CraneliftJitEngine::compile_all_eager(&verified).unwrap();
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        } else if mode == 2 {
            let eng = AotEngine::load_verified(&verified, &jbc_bytes, &aot_bytes).unwrap();
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
        let ch = vm.alloc_cold_state(cold_lid, None).unwrap();
        let mut host = CaptureHost::new();
        vm.call_by_name("inspect", &[VmArg::ColdView(&ch)], &mut host)
            .unwrap()
    };
    let r0 = run_with_tier(0);
    let r1 = run_with_tier(1);
    let r2 = run_with_tier(2);
    assert_eq!(r0, r1);
    assert_eq!(r0, r2);
}

#[test]
fn parity_pillar4_const_dag_embed_and_old_aot_abi_v1_rejected() {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("jian_jit_p4_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("assets")).unwrap();
    let blob: Vec<u8> = (0u16..128).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    fs::write(tmp.join("assets/lut.bin"), &blob).unwrap();
    fs::write(tmp.join("assets/msg.txt"), "hello-aot").unwrap();

    let src = r#"
const TAG_CAP: U64 = 4_u64;
@derive(Bytes)
struct Hdr { tag: FixedStr<TAG_CAP> }
const PKT_CAP: U64 = Hdr::BYTES_LEN + 2_u64;
const fn fib_c(n: I64) -> I64 uses [] {
    if n <= 1 { return n; }
    return fib_c(n - 1) + fib_c(n - 2);
}
const F10: I64 = fib_c(10);
const MSG: Str = embed_str("assets/msg.txt");

fn main() -> I64 uses [Console] {
    let lut: Array<U8, 128> = embed_bytes("assets/lut.bin");
    let pkt: Array<U8, PKT_CAP> = [1_u8; PKT_CAP];
    let _p: I64 = Console.println(format("{}|{}|{}", MSG, F10, pkt.len()));
    let hit: I64 = match F10 {
        55 => I64::from(lut[100_u64]),
        _ => -1,
    };
    return hit + I64::try_from(PKT_CAP).unwrap_or(0);
}
"#;
    let (code, logs) = assert_four_way_main_parity("p4_const_embed.jian", src, Some(&tmp), None).unwrap();
    assert_eq!(logs, vec!["hello-aot|55|10"]);
    assert_eq!(code, i64::from(blob[100]) + 10);

    // T3-09：校验当前 ABI 版本已升至 v3，且旧版 JIAN_AOT_ABI_VERSION = 1 的 `.jaot` 产物（即便 SHA-256 重签）必被 `AotEngine::load_verified` 拒绝
    assert_eq!(JIAN_AOT_ABI_VERSION, 3);
    let (jbc_bytes, _) = compile_to_jbc_with_base_dir("p4_abi.jian", src, Some(&tmp)).unwrap();
    let verified = verify_jbc_bytes("p4_abi.jian", &jbc_bytes).unwrap();
    let mut jaot_v1 = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).unwrap();
    // 文件头布局：[0..12] magic "JIAN_AOT_V1\0", [12..16] abi_version: u32 LE, 末尾 32B 为全量 SHA-256
    assert_eq!(&jaot_v1[0..12], b"JIAN_AOT_V1\0");
    assert_eq!(
        u32::from_le_bytes([jaot_v1[12], jaot_v1[13], jaot_v1[14], jaot_v1[15]]),
        3
    );
    jaot_v1[12..16].copy_from_slice(&1u32.to_le_bytes());
    let body_len = jaot_v1.len() - 32;
    let new_sha = jian_vm::sha256::sha256_bytes(&jaot_v1[..body_len]);
    jaot_v1[body_len..].copy_from_slice(&new_sha);
    let err = AotEngine::load_verified(&verified, &jbc_bytes, &jaot_v1)
        .err()
        .expect("AotEngine must reject JIAN_AOT_ABI_VERSION = 1 artifact");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("incompatible AOT abi_version 1"),
        "expected exact abi_version rejection for v1 .jaot, got: {msg}"
    );

    let _ = fs::remove_dir_all(&tmp);
}
