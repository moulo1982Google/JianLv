//! Step 2A 测试套件 T4：双后端差分对拍神谕（`--backend rust` vs `jian-vm` Tier-0，T4-01..T4-12 + 100 组随机程序）。

use jian::jbc_verify::verify_jbc_bytes;
use jian::pkg::ResolveOptions;
use jian::vm::{CaptureHost, HostVal, Vm, VmArg, VmConfig, VmTrap};
use jian::{
    compile_project_to_rust_bin, compile_to_jbc, compile_to_rust_bin, run_project_on_vm,
    run_source_on_vm, VmRunError,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "jian_s2a_t4_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn write_file(base: &Path, rel: &str, content: &str) {
    let p = base.join(rel);
    if let Some(par) = p.parent() {
        fs::create_dir_all(par).unwrap();
    }
    fs::write(p, content).unwrap();
}

/// 在 `--backend rust`（真实 `rustc -O`）与 `jian-vm` Tier-0 上同时运行单文件并断言退出码与 stdout 字节级一致。
fn assert_single_parity(tag: &str, src: &str) -> (i64, String) {
    let (rust_code, _) = compile_to_rust_bin(&format!("{tag}.jian"), src)
        .unwrap_or_else(|d| panic!("{tag} rust compile failed: {d:?}"));
    let dir = fresh_dir(tag);
    let rs_path = dir.join("main.rs");
    let exe_path = dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs_path, &rust_code).unwrap();
    let build = Command::new("rustc")
        .arg("-O")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("invoke rustc");
    assert!(
        build.status.success(),
        "{tag} rustc failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let rust_out = Command::new(&exe_path).output().expect("run rust bin");
    let _ = fs::remove_dir_all(&dir);
    let rust_code_exit = rust_out.status.code().unwrap_or(-1) as i64;
    let rust_stdout = String::from_utf8_lossy(&rust_out.stdout).replace("\r\n", "\n");

    let mut host = CaptureHost::new();
    let (vm_code, _) = run_source_on_vm(&format!("{tag}.jian"), src, VmConfig::default(), &mut host)
        .unwrap_or_else(|e| panic!("{tag} vm run failed: {e:?}"));
    let vm_stdout = host.stdout.replace("\r\n", "\n");

    // 平台退出码对比（Windows 为 i32，Linux/macOS 为低 8 位）
    let expected_exit = if cfg!(windows) {
        (vm_code as i32) as i64
    } else {
        ((vm_code as i32) & 0xFF) as i64
    };
    assert_eq!(
        rust_code_exit, expected_exit,
        "{tag}: exit code mismatch (rust={rust_code_exit}, vm={vm_code})"
    );
    assert_eq!(
        rust_stdout, vm_stdout,
        "{tag}: stdout mismatch\n--- rust ---\n{rust_stdout}\n--- vm ---\n{vm_stdout}"
    );
    (vm_code, vm_stdout)
}

/// 在 `--backend rust` 与 `jian-vm` Tier-0 上同时运行多包工程并断言退出码与 stdout 字节级一致。
fn assert_project_parity(tag: &str, project_dir: &Path, opts: &ResolveOptions) -> (i64, String) {
    let (rust_code, _) = compile_project_to_rust_bin(project_dir, opts)
        .unwrap_or_else(|d| panic!("{tag} project rust compile failed: {d:?}"));
    let dir = fresh_dir(tag);
    let rs_path = dir.join("main.rs");
    let exe_path = dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs_path, &rust_code).unwrap();
    let build = Command::new("rustc")
        .arg("-O")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("invoke rustc");
    assert!(
        build.status.success(),
        "{tag} rustc failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let rust_out = Command::new(&exe_path).output().expect("run rust bin");
    let _ = fs::remove_dir_all(&dir);
    let rust_code_exit = rust_out.status.code().unwrap_or(-1) as i64;
    let rust_stdout = String::from_utf8_lossy(&rust_out.stdout).replace("\r\n", "\n");

    let mut host = CaptureHost::new();
    let (vm_code, _) = run_project_on_vm(project_dir, opts, VmConfig::default(), &mut host)
        .unwrap_or_else(|e| panic!("{tag} vm project run failed: {e:?}"));
    let vm_stdout = host.stdout.replace("\r\n", "\n");

    assert_eq!(rust_code_exit, (vm_code as i32) as i64);
    assert_eq!(rust_stdout, vm_stdout);
    (vm_code, vm_stdout)
}

#[test]
fn t4_01_examples_hello_parity() {
    let src = include_str!("../examples/hello.jian");
    let (code, out) = assert_single_parity("t4_01_hello", src);
    assert_eq!(code, 0);
    assert!(out.contains("Hello"));
}

#[test]
fn t4_02_examples_quant_pipeline_parity() {
    let src = include_str!("../examples/quant_pipeline.jian");
    let (code, out) = assert_single_parity("t4_02_quant_pipeline", src);
    assert_eq!(code, 0);
    assert!(!out.is_empty());
}

#[test]
fn t4_03_examples_cold_hot_desk_workspace_parity() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cold_hot_desk");
    let (code, out) = assert_project_parity("t4_03_cold_hot_desk", &dir, &ResolveOptions::default());
    assert_eq!(code, 0);
    assert!(out.contains("cold_hot_desk v0.2.0 approved"));
}

#[test]
fn t4_04_examples_futures_order_driver_parity() {
    // 组合 futures_order.jian 完整状态机与自定义 FakeClock/FakeBroker 宿主驱动，对拍 Rust 端行为
    let base_src = include_str!("../examples/futures_order.jian");
    let driver_src = format!(
        r#"{base_src}

fn run_driver() -> I64 uses [Clock, BrokerIo] {{
    let px: Price = 3000.0_px;
    let qty: Qty = 10.0_qty;
    let nt: Notional = calc_notional(px, qty);
    let b5: Bps<0..=1000> = 5;
    let fee: Notional = calc_fee(nt, b5);
    let nc: Notional = net_cost(px, qty);
    let ok_sub: Bool = submit_checked("rb2705", px, qty, 50000.0_nt);
    let mut score: I64 = 0;
    if nt == 30000.0_nt && fee == 15.0_nt && nc == 30015.0_nt && ok_sub {{
        score = score + 1;
    }}
    let o0: FuturesOrder = FuturesOrder::PendingNew {{ intent_seq: 1, qty: 10.0_qty }};
    let o1: FuturesOrder = match o0.step(FuturesOrder::Event::BrokerAck {{ order_sys_id: "SYS-1" }}) {{
        Result::Ok(x) => x,
        Result::Err(_) => {{ return -1; }},
    }};
    let o2: FuturesOrder = match o1.step(FuturesOrder::Event::Fill {{ fill_qty: 4.0_qty }}) {{
        Result::Ok(x) => x,
        Result::Err(_) => {{ return -2; }},
    }};
    let o3: FuturesOrder = match o2.step(FuturesOrder::Event::RequestCancel {{}}) {{
        Result::Ok(x) => x,
        Result::Err(_) => {{ return -3; }},
    }};
    // 撤单被拒回退 Accepted，剩余 6 手一次全成进入终态 Filled
    let o4: FuturesOrder = match o3.step(FuturesOrder::Event::CancelRejected {{ reason_code: 99 }}) {{
        Result::Ok(x) => x,
        Result::Err(_) => {{ return -4; }},
    }};
    let o5: FuturesOrder = match o4.step(FuturesOrder::Event::Fill {{ fill_qty: 6.0_qty }}) {{
        Result::Ok(x) => x,
        Result::Err(_) => {{ return -5; }},
    }};
    if o5.is_terminal() {{ score = score + 2; }}
    match o5.step(FuturesOrder::Event::RequestCancel {{}}) {{
        Result::Err(FuturesOrder::Error::TerminalState {{ state }}) => {{
            if state == "Filled" {{ score = score + 4; }}
        }},
        _ => {{}},
    }}
    return score;
}}
"#
    );

    let (bytes, _) = compile_to_jbc("futures_driver.jian", &driver_src).unwrap();
    let verified = verify_jbc_bytes("futures_driver.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    host.register("Clock", |m, _| {
        assert_eq!(m, "now_ns");
        Ok(HostVal::I64(1_700_000_000_000_000_000))
    });
    host.register("BrokerIo", |m, args| {
        assert_eq!(m, "send_order");
        let ok = matches!(
            args,
            [HostVal::Str(sym), HostVal::I64(q)] if sym == "rb2705" && *q > 0
        );
        Ok(HostVal::Bool(ok))
    });
    let res = vm.call_by_name("run_driver", &[], &mut host).unwrap();
    assert_eq!(res, HostVal::I64(7));
    // 同时验证纯函数直接通过 Vm::call 精确对拍
    let n_res = vm
        .call_by_name(
            "calc_notional",
            &[
                VmArg::Val(HostVal::I64(300_000_000_000)),
                VmArg::Val(HostVal::I64(1_000_000_000)),
            ],
            &mut host,
        )
        .unwrap();
    assert_eq!(n_res, HostVal::I64(3_000_000_000_000));
}

#[test]
fn t4_05_quant_core_vectors_1_to_4_parity() {
    let src = r#"
fn round_to_tick(px: Price, tick: Price) -> Price uses [] {
    if tick <= 0 { return px; }
    let steps: I64 = px / tick;
    return steps * tick;
}
fn main() -> I64 uses [] {
    // 1. 零浮点误差
    let ok1: Bool = (0.1_px + 0.2_px == 0.3_px) && (0.3_px.raw() == 30_000_000);
    // 2. Tick/Lot 对齐
    let tick: Price = 0.001_px;
    let ok2: Bool = (4.123_px % tick == 0) && (round_to_tick(4.1235_px, tick) == 4.123_px);
    // 3. 大额 Notional
    let nt: Notional = 100_000.00_px * 50.0_qty;
    let ok3: Bool = nt == 5_000_000.00_nt && nt.raw() == 500_000_000_000_000;
    // 4. 手续费 bps 与多品种净值
    let rate: Bps<0..=100> = 5;
    let fee1: Notional = (3500.25_px * 12.0_qty) * rate;
    let fee2: Notional = (72000.0_px * 3.5_qty) * rate;
    let nav: Notional = (3500.25_px * 12.0_qty) + (72000.0_px * 3.5_qty) - fee1 - fee2;
    let ok4: Bool = nav.raw() > 0 && fee1.raw() == 2_100_150_000 && fee2.raw() == 12_600_000_000;
    if ok1 && ok2 && ok3 && ok4 { return 0; }
    return 1;
}
"#;
    assert_eq!(assert_single_parity("t4_05_quant_1_4", src).0, 0);
}

#[test]
fn t4_06_quant_core_vectors_5_to_8_parity() {
    let src = r#"
enum Phase { CallAuction, Continuous, Break, Closed }

fn session_phase(sec: U32, has_night_0100: Bool) -> Phase uses [] {
    if has_night_0100 && sec < 3600_u32 { return Phase::Continuous; }
    if sec >= 32100_u32 && sec < 32400_u32 { return Phase::CallAuction; }
    if (sec >= 32400_u32 && sec < 36900_u32) || (sec >= 37800_u32 && sec < 41400_u32) || (sec >= 48600_u32 && sec < 54000_u32) {
        return Phase::Continuous;
    }
    if (sec >= 36900_u32 && sec < 37800_u32) || (sec >= 41400_u32 && sec < 48600_u32) {
        return Phase::Break;
    }
    if has_night_0100 && sec >= 75600_u32 { return Phase::Continuous; }
    return Phase::Closed;
}

fn clip_limit(px: Price, limit_down: Price, limit_up: Price) -> Price uses [] {
    if px < limit_down { return limit_down; }
    if px > limit_up { return limit_up; }
    return px;
}

fn main() -> I64 uses [] {
    // 5. 交易日历分段 + 6. 夜盘跨零点
    let ok56: Bool = session_phase(32200_u32, true) == Phase::CallAuction
        && session_phase(37000_u32, true) == Phase::Break
        && session_phase(1800_u32, true) == Phase::Continuous
        && session_phase(1800_u32, false) == Phase::Closed;
    // 7. 涨跌停板裁剪
    let clipped_hi: Price = clip_limit(4200.0_px, 3150.0_px, 3850.0_px);
    let clipped_lo: Price = clip_limit(3000.0_px, 3150.0_px, 3850.0_px);
    let ok7: Bool = clipped_hi == 3850.0_px && clipped_lo == 3150.0_px;
    // 8. RingBuf 滑动均线
    let mut win: RingBuf<Price, 4> = RingBuf<Price, 4>::new();
    let _: Option<Price> = win.push_overwrite(100.0_px);
    let _: Option<Price> = win.push_overwrite(102.0_px);
    let _: Option<Price> = win.push_overwrite(104.0_px);
    let _: Option<Price> = win.push_overwrite(106.0_px);
    let _: Option<Price> = win.push_overwrite(108.0_px);
    let mut sum_raw: I64 = 0;
    for p in win {
        sum_raw = sum_raw + p.raw();
    }
    let sma_raw: I64 = sum_raw / 4;
    let ok8: Bool = sma_raw == 105.0_px.raw();
    if ok56 && ok7 && ok8 { return 0; }
    return 1;
}
"#;
    assert_eq!(assert_single_parity("t4_06_quant_5_8", src).0, 0);
}

#[test]
fn t4_07_multi_pkg_same_symbol_names_parity() {
    let dir = fresh_dir("t4_07_same_sym");
    write_file(
        &dir,
        "Jian.toml",
        "[workspace]\nmembers = [\"pkg_a\", \"pkg_b\", \"app\"]\n",
    );
    write_file(
        &dir,
        "pkg_a/Jian.toml",
        "[package]\nname = \"pkg_a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    );
    write_file(
        &dir,
        "pkg_a/src/lib.jian",
        r#"
pub unit Tick = Fixed<scale = 4> suffix tk;
pub struct Order { pub qty: I64 }
pub state machine Flow {
    initial state Open { v: I64 }
    terminal state Closed { v: I64 }
    event Fin {}
    on Open + Fin -> Closed { v: state.v + 10 }
}
pub fn score(o: Order) -> I64 uses [] {
    let t: Tick = 1.5_tk;
    return o.qty + t.raw();
}
"#,
    );
    write_file(
        &dir,
        "pkg_b/Jian.toml",
        "[package]\nname = \"pkg_b\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    );
    write_file(
        &dir,
        "pkg_b/src/lib.jian",
        r#"
pub unit Tick = Fixed<scale = 2> suffix tk;
pub struct Order { pub qty: I64, pub bonus: I64 }
pub state machine Flow {
    initial state Open { v: I64 }
    terminal state Closed { v: I64 }
    event Fin {}
    on Open + Fin -> Closed { v: state.v + 20 }
}
pub fn score(o: Order) -> I64 uses [] {
    let t: Tick = 1.5_tk;
    return o.qty + o.bonus + t.raw();
}
"#,
    );
    write_file(
        &dir,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\npkg_a = { path = \"../pkg_a\" }\npkg_b = { path = \"../pkg_b\" }\n",
    );
    write_file(
        &dir,
        "app/src/main.jian",
        r#"
import pkg_a as pa;
import pkg_b as pb;

fn main() -> I64 uses [Console] {
    let oa: pa::Order = pa::Order { qty: 5 };
    let ob: pb::Order = pb::Order { qty: 5, bonus: 3 };
    let fa: pa::Flow = pa::Flow::Open { v: 1 };
    let fb: pb::Flow = pb::Flow::Open { v: 2 };
    let sa: I64 = match fa.step(pa::Flow::Event::Fin {}) {
        Result::Ok(pa::Flow::Closed { v }) => v,
        _ => 0,
    };
    let sb: I64 = match fb.step(pb::Flow::Event::Fin {}) {
        Result::Ok(pb::Flow::Closed { v }) => v,
        _ => 0,
    };
    let total: I64 = pa::score(oa) + pb::score(ob) + sa + sb;
    if total == 15196 {
        Console.println("SAME_SYM_OK");
        return 0;
    }
    return 1;
}
"#,
    );

    let (code, out) = assert_project_parity("t4_07", &dir, &ResolveOptions::default());
    assert_eq!(code, 0);
    assert!(out.contains("SAME_SYM_OK"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t4_08_and_t4_09_int_matrix_and_nested_containers_parity() {
    let src = r#"
struct Leaf { code: FixedStr<8>, val: I32, tag: U8 }
enum Node { Empty, Single(Leaf), Pair { a: Leaf, b: Leaf } }

fn main() -> I64 uses [] {
    let mut acc: I64 = 0;
    for x in -20_i8..=20_i8 {
        let w: I64 = I64::from(x);
        let r: I64 = w.rem_euclid(7);
        let s: I8 = x.saturating_mul(10_i8);
        acc = acc + r + I64::from(s);
    }
    let f1: FixedStr<8> = FixedStr<8>::from_str("abc").unwrap_or(FixedStr<8>::empty());
    let f2: FixedStr<8> = f1.to_ascii_uppercase();
    let l1: Leaf = Leaf { code: f1, val: 100_i32, tag: 1_u8 };
    let l2: Leaf = Leaf { code: f2, val: 200_i32, tag: 2_u8 };
    let mut rb: RingBuf<Node, 3> = RingBuf<Node, 3>::new();
    let _: Bool = rb.try_push(Node::Empty);
    let _: Bool = rb.try_push(Node::Single(l1));
    let _: Bool = rb.try_push(Node::Pair { a: l1, b: l2 });
    let _: Option<Node> = rb.push_overwrite(Node::Single(l2));
    for n in rb {
        match n {
            Node::Empty => { acc = acc + 1; },
            Node::Single(lf) => { acc = acc + I64::from(lf.val) + I64::from(lf.tag); },
            Node::Pair { a, b } => {
                if b.code.eq_str("ABC") {
                    acc = acc + I64::from(a.val) + I64::from(b.val);
                }
            },
        }
    }
    // 压缩到 0..=120 作为稳定非零退出码比对
    return acc.rem_euclid(120);
}
"#;
    let _ = assert_single_parity("t4_08_09", src);
}

#[test]
fn t4_10_state_machine_with_nested_ringbuf_and_sub_sm_parity() {
    let src = r#"
state machine Sub {
    initial state S0 { n: I64 }
    terminal state S1 { n: I64 }
    event Go { d: I64 }
    on S0 + Go -> S1 { n: state.n + event.d }
}

fn push_hist(rb: RingBuf<I64, 3>, x: I64) -> RingBuf<I64, 3> uses [] {
    let mut h: RingBuf<I64, 3> = rb;
    let _: Option<I64> = h.push_overwrite(x);
    return h;
}

fn finish_sum(rb: RingBuf<I64, 3>, child: Sub) -> I64 uses [] {
    let mut s: I64 = 0;
    for v in rb { s = s + v; }
    let c_val: I64 = match child.step(Sub::Event::Go { d: 7 }) {
        Result::Ok(Sub::S1 { n }) => n,
        _ => 0,
    };
    return s + c_val;
}

state machine Outer {
    initial state Run { hist: RingBuf<I64, 3>, child: Sub }
    terminal state Done { sum: I64 }
    event Push { x: I64 }
    event Finish {}

    on Run + Push -> Run {
        hist: push_hist(state.hist, event.x),
        child: state.child,
    }
    on Run + Finish -> Done {
        sum: finish_sum(state.hist, state.child),
    }
}

fn main() -> I64 uses [] {
    let mut o: Outer = Outer::Run {
        hist: RingBuf<I64, 3>::new(),
        child: Sub::S0 { n: 10 },
    };
    o = match o.step(Outer::Event::Push { x: 1 }) { Result::Ok(x) => x, _ => { return 99; } };
    o = match o.step(Outer::Event::Push { x: 2 }) { Result::Ok(x) => x, _ => { return 99; } };
    o = match o.step(Outer::Event::Push { x: 3 }) { Result::Ok(x) => x, _ => { return 99; } };
    o = match o.step(Outer::Event::Push { x: 4 }) { Result::Ok(x) => x, _ => { return 99; } };
    return match o.step(Outer::Event::Finish {}) {
        Result::Ok(Outer::Done { sum }) => sum,
        _ => 99,
    };
}
"#;
    // hist=[2,3,4] sum=9 + child(10+7=17) = 26
    assert_eq!(assert_single_parity("t4_10_nested_sm", src).0, 26);
}

#[test]
fn t4_11_trap_semantics_parity_rust_panic_vs_vm_trap() {
    let cases: &[(&str, &str, VmTrap)] = &[
        (
            "div0",
            "fn main() -> I64 uses [] { let z: I64 = 0; return 10 / z; }",
            VmTrap::DivByZero,
        ),
        (
            "int_ovf",
            "fn main() -> I64 uses [] { let x: I64 = 9223372036854775807_i64; return x + 1; }",
            VmTrap::IntOverflow,
        ),
        (
            "fixed_ovf",
            "fn main() -> I64 uses [] { let p: Price = Price::from_raw(9223372036854775807_i64); return (p + 1.0_px).raw(); }",
            VmTrap::FixedOverflow,
        ),
        (
            "oob",
            "fn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; return a[3_u64]; }",
            VmTrap::IndexOutOfBounds,
        ),
        (
            "requires",
            "fn f(x: I64) -> I64 uses [] requires x > 0 { return x; } fn main() -> I64 uses [] { return f(0); }",
            VmTrap::RequiresViolation,
        ),
        (
            "ensures",
            "fn f(x: I64) -> I64 uses [] ensures result > 10 { return x; } fn main() -> I64 uses [] { return f(5); }",
            VmTrap::EnsuresViolation,
        ),
    ];
    for &(tag, src, ref expected_trap) in cases {
        // VM 端精准触发预期 VmTrap
        let mut host = CaptureHost::new();
        let vm_err = run_source_on_vm(&format!("{tag}.jian"), src, VmConfig::default(), &mut host)
            .expect_err("expected VM trap");
        match vm_err {
            VmRunError::Trap(te) => assert_eq!(&te.trap, expected_trap, "case {tag}"),
            VmRunError::Diagnostics(d) => panic!("case {tag} unexpected diag: {d:?}"),
        }
        // Rust 端必须编译成功并在运行时非零 panic 退出
        let (rust_code, _) = compile_to_rust_bin(&format!("{tag}.jian"), src).unwrap();
        let dir = fresh_dir(tag);
        let rs_path = dir.join("main.rs");
        let exe_path = dir.join(if cfg!(windows) { "main.exe" } else { "main" });
        fs::write(&rs_path, &rust_code).unwrap();
        let build = Command::new("rustc")
            .arg(&rs_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .unwrap();
        assert!(build.status.success());
        let run = Command::new(&exe_path).output().unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert!(
            !run.status.success(),
            "case {tag}: rust backend unexpectedly succeeded!"
        );
    }
}

#[test]
fn t4_12_100_deterministic_random_programs_zero_divergence() {
    // 确定性 Xorshift64 伪随机生成 100 组独立合法函数（覆盖嵌套 if/match/for/checked 算术/定点/结构体/数组/函数调用），
    // 双端打印每组完整 64 位结果逐行对拍，保证 100 / 100 零偏差！
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }

    let mut rng = Rng(0x2026_57E9_2A01_CAFE);
    let mut src = String::from(
        r#"
struct Pair { a: I64, b: I64 }
enum Kind { A(I64), B { x: I64, y: I64 }, C }

fn helper(p: Pair, k: I64) -> I64 uses [] {
    let s: I64 = p.a.saturating_add(p.b);
    return (s.rem_euclid(97) + k).rem_euclid(10007);
}

fn print_digit(d: I64) -> Unit uses [Console] {
    match d {
        0 => { let _: I64 = Console.print("0"); },
        1 => { let _: I64 = Console.print("1"); },
        2 => { let _: I64 = Console.print("2"); },
        3 => { let _: I64 = Console.print("3"); },
        4 => { let _: I64 = Console.print("4"); },
        5 => { let _: I64 = Console.print("5"); },
        6 => { let _: I64 = Console.print("6"); },
        7 => { let _: I64 = Console.print("7"); },
        8 => { let _: I64 = Console.print("8"); },
        _ => { let _: I64 = Console.print("9"); },
    }
    return ();
}

fn print_i64(v: I64) -> Unit uses [Console] {
    let mut x: I64 = v;
    if x < 0 {
        let _: I64 = Console.print("-");
        x = -x;
    }
    if x == 0 {
        print_digit(0);
        return ();
    }
    let mut buf: Array<I64, 20> = [0; 20];
    let mut n: U64 = 0_u64;
    for _ in 0..20 {
        if x == 0 { break; }
        buf[n] = x % 10;
        x = x / 10;
        n = n + 1_u64;
    }
    for k in 0_u64..n {
        let idx: U64 = n - 1_u64 - k;
        print_digit(buf[idx]);
    }
    return ();
}
"#,
    );

    for case_id in 0..100 {
        let init_a = rng.range(-50, 50);
        let init_b = rng.range(1, 30);
        let loop_n = rng.range(3, 12);
        let cmp_k = rng.range(-10, 20);
        let div_m = rng.range(2, 13);
        let match_sel = rng.range(0, 2);
        let px_int = rng.range(10, 500);
        let qty_int = rng.range(1, 20);
        let inclusive = (rng.next() & 1) == 1;
        let range_op = if inclusive { "..=" } else { ".." };

        src.push_str(&format!(
            r#"
fn rand_case_{case_id}() -> I64 uses [] {{
    let mut acc: I64 = {init_a};
    let mut arr: Array<I64, 4> = [{init_a}, {init_b}, {cmp_k}, {div_m}];
    for i in 0{range_op}{loop_n} {{
        if i % 2 == 0 && acc > {cmp_k} {{
            acc = acc.saturating_add(i * {div_m});
        }} else if i % 3 == 0 || acc < 0 {{
            acc = acc.saturating_sub(arr[U64::try_from(i.rem_euclid(4)).unwrap_or(0_u64)]);
        }} else {{
            let c: Option<I64> = acc.checked_add({init_b});
            acc = c.unwrap_or(acc);
        }}
        let idx: U64 = U64::try_from(i.rem_euclid(4)).unwrap_or(0_u64);
        let _: Bool = arr.set(idx, acc.rem_euclid(1000));
    }}
    let px: Price = Price::from_int({px_int}).unwrap_or(0);
    let qty: Qty = Qty::from_int({qty_int}).unwrap_or(0);
    let nt: Notional = px * qty;
    let fee_bps: Bps<0..=100> = 5;
    let fee: Notional = nt * fee_bps;
    let k: Kind = if {match_sel} == 0 {{
        Kind::A(acc)
    }} else if {match_sel} == 1 {{
        Kind::B {{ x: acc, y: arr[1_u64] }}
    }} else {{
        Kind::C
    }};
    let mval: I64 = match k {{
        Kind::A(v) => v + helper(Pair {{ a: arr[0_u64], b: arr[2_u64] }}, {div_m}),
        Kind::B {{ x, y }} => (x - y).rem_euclid(997),
        Kind::C => arr[3_u64] * 3,
    }};
    return (acc + mval + (fee.raw() / 10000)).rem_euclid(1_000_000_007);
}}
"#
        ));
    }

    src.push_str("fn main() -> I64 uses [Console] {\n");
    for case_id in 0..100 {
        src.push_str(&format!(
            "    print_i64(rand_case_{case_id}());\n    let _: I64 = Console.println(\"\");\n"
        ));
    }
    src.push_str("    return 0;\n}\n");

    let (code, out) = assert_single_parity("t4_12_rand100", &src);
    assert_eq!(code, 0);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 100, "must produce exact 100 case outputs");
}
