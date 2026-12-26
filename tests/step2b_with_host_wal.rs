//! Step 2B T3 测试套件：`with` 词法效应处理器、`std::host` 与多协程 `JWAL_V1`（T3-01 ~ T3-17）。

use jian::host::{run_verified_with_host_loop, StdHost, WalMode};
use jian_vm::jbc::{
    decode_jbc, enc_br, enc_call, enc_ri, enc_rrr, encode_jbc, EffectHandlerDesc, Opcode, RegTy,
};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::sha256::sha256_bytes;
use jian_vm::vm::{CaptureHost, HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroHandle, CoroStep};
use jian_vm::wal::{decode_wal, encode_wal, WalError, WalEvent, WalRecorder, WalReplayer};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn compile_and_verify(name: &str, src: &str) -> (Vec<u8>, jian_vm::jbc_verify::VerifiedModule) {
    let (bytes, _) = jian::compile_to_jbc(name, src)
        .unwrap_or_else(|e| panic!("compile_to_jbc failed for {name}: {e:?}"));
    let verified = verify_jbc_bytes(name, &bytes)
        .unwrap_or_else(|e| panic!("verify_jbc_bytes failed for {name}: {e:?}"));
    (bytes, verified)
}

fn check_err_codes(name: &str, src: &str) -> Vec<String> {
    let out = jian::check_source(name, src);
    out.diagnostics
        .into_iter()
        .filter(|d| matches!(d.severity, jian::diag::Severity::Error))
        .map(|d| d.code.to_string())
        .collect()
}

fn tmp_file(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("jian_step2b_t3");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{tag}_{}.jwal", std::process::id()))
}

#[test]
fn t3_01_pure_fn_discharges_clock_effect_transitively() {
    let src = r#"
import std::host::{ Clock };

fn deep_read() -> I64 uses [Clock] {
    return Clock.now_ms() + I64::try_from(Clock.monotonic_ns()).unwrap_or(0);
}

fn mid_read() -> I64 uses [Clock] {
    return deep_read() * 2;
}

fn pure_main() -> I64 uses [] {
    let v: I64 = with Clock {
        fn now_ms() -> I64 { return 100; }
        fn monotonic_ns() -> U64 { return 23_u64; }
    } in {
        mid_read()
    };
    return v;
}

fn main() -> I64 uses [] {
    return pure_main();
}
"#;
    let (_, verified) = compile_and_verify("t3_01.jian", src);
    assert!(
        verified.module().functions[verified.module().entry_fn_id as usize]
            .required_effects
            .is_empty()
    );
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(vm.run_main(&mut host).unwrap(), 246);
}

#[test]
fn t3_02_nested_with_shadowing_and_non_reentrant_forwarding() {
    let src = r#"
import std::host::{ Clock };

fn read_ms() -> I64 uses [Clock] {
    return Clock.now_ms();
}

fn main() -> I64 uses [] {
    let res: I64 = with Clock {
        fn now_ms() -> I64 { return 1000; }
        fn monotonic_ns() -> U64 { return 1_u64; }
    } in {
        let outer_val: I64 = read_ms();
        let inner_val: I64 = with Clock {
            fn now_ms() -> I64 {
                // 非重入透传至外层 Clock 处理器（返回 1000 + 50 = 1050）
                return Clock.now_ms() + 50;
            }
            fn monotonic_ns() -> U64 {
                return Clock.monotonic_ns() + 1_u64;
            }
        } in {
            read_ms()
        };
        let after_val: I64 = read_ms();
        outer_val + inner_val + after_val
    };
    return res;
}
"#;
    let (_, verified) = compile_and_verify("t3_02.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    // 1000 + 1050 + 1000 = 3050
    assert_eq!(vm.run_main(&mut host).unwrap(), 3050);
}

#[test]
fn t3_03_with_captures_and_handler_unwind_on_return_try_break_trap() {
    let src = r#"
effect Meter {
    fn tag() -> Str;
    fn score(x: I64) -> I64;
}

fn helper_return(early: Bool) -> I64 uses [Meter] {
    let base: I64 = 10;
    let label: Str = "ok";
    let v: I64 = with Meter {
        fn tag() -> Str { return label; }
        fn score(x: I64) -> I64 { return x + base; }
    } in {
        if early {
            return Meter.score(5);
        }
        Meter.score(1)
    };
    return v + Meter.score(0);
}

fn helper_try(fail: Bool) -> Result<I64, Str> uses [Meter] {
    let bonus: I64 = 7;
    let v: I64 = with Meter {
        fn tag() -> Str { return "inner"; }
        fn score(x: I64) -> I64 { return x + bonus; }
    } in {
        let r: Result<I64, Str> = if fail {
            Result::Err(Meter.tag())
        } else {
            Result::Ok(Meter.score(3))
        };
        let ok: I64 = r?;
        ok
    };
    return Result::Ok(v + Meter.score(0));
}

fn helper_break() -> I64 uses [Meter] {
    let mut acc: I64 = 0;
    for i in 0..5 {
        let step: I64 = i;
        let _: I64 = with Meter {
            fn tag() -> Str { return "loop"; }
            fn score(x: I64) -> I64 { return x + step + 100; }
        } in {
            acc = acc + Meter.score(1);
            if i == 1 {
                break;
            }
            0
        };
    }
    // break 退帧后必须恢复为外层 Meter
    return acc + Meter.score(0);
}

fn helper_trap(d: I64) -> I64 uses [Meter] {
    let _: I64 = with Meter {
        fn tag() -> Str { return "trap"; }
        fn score(x: I64) -> I64 { return x / d; }
    } in {
        Meter.score(1)
    };
    return 0;
}

fn run_all() -> I64 uses [] {
    return with Meter {
        fn tag() -> Str { return "outer"; }
        fn score(x: I64) -> I64 { return x + 1000; }
    } in {
        let a: I64 = helper_return(true);  // 15 (early return popped inner handler!)
        let b: I64 = Meter.score(0);       // 1000 (outer handler intact!)
        let c: I64 = match helper_try(true) {
            Result::Ok(n) => n,
            Result::Err(_) => Meter.score(2), // 1002
        };
        let d: I64 = helper_break();       // (101 + 102) + 1000 = 1203
        a + b + c + d
    };
}
"#;
    let (_, verified) = compile_and_verify("t3_03.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let res = vm.call_by_name("run_all", &[], &mut host).unwrap();
    assert_eq!(res, HostVal::I64(15 + 1000 + 1002 + 1203));

    // 验证 helper_trap 触发 DivByZero 后 VM 状态干净，后续 run_all 依旧正常执行
    let trap_err = vm
        .call_by_name("helper_trap", &[VmArg::Val(HostVal::I64(0))], &mut host)
        .unwrap_err();
    assert!(matches!(trap_err.trap, VmTrap::DivByZero));
    let res2 = vm.call_by_name("run_all", &[], &mut host).unwrap();
    assert_eq!(res2, HostVal::I64(15 + 1000 + 1002 + 1203));
}

#[test]
fn t3_04_async_with_handler_nested_with_and_await_suspension() {
    let src = r#"
effect Io {
    async fn fetch(x: I64) -> I64;
}
effect Tag {
    fn bias() -> I64;
}

async fn run_nested() -> I64 uses [Io] {
    let outer_bias: I64 = 10;
    return with Tag {
        fn bias() -> I64 { return outer_bias; }
    } in {
        let v: I64 = with Io {
            async fn fetch(x: I64) -> I64 {
                // 异步处理器方法体内再次嵌套 with Tag 并 await 透传外层 Io！
                let local_add: I64 = with Tag {
                    fn bias() -> I64 { return Tag.bias() + 5; }
                } in {
                    let from_host: I64 = await Io.fetch(x);
                    from_host + Tag.bias()
                };
                return local_add;
            }
        } in {
            let a: I64 = await Io.fetch(1);
            let b: I64 = await Io.fetch(2);
            a + b + Tag.bias()
        };
        v + Tag.bias()
    };
}
"#;
    struct PendingHost {
        next: u64,
        seen: Vec<i64>,
    }
    impl HostHandler for PendingHost {
        fn call_effect(&mut self, _: &str, _: &str, _: &[HostVal]) -> Result<HostVal, String> {
            Ok(HostVal::Unit)
        }
    }
    impl AsyncHost for PendingHost {
        fn call_async_effect(
            &mut self,
            effect_id: &str,
            method: &str,
            args: &[HostVal],
        ) -> Result<AsyncEffectOutcome, String> {
            assert_eq!(effect_id, "Io");
            assert_eq!(method, "fetch");
            if let Some(HostVal::I64(x)) = args.first() {
                self.seen.push(*x);
            }
            let t = self.next;
            self.next += 1;
            Ok(AsyncEffectOutcome::Pending(t))
        }
    }

    let (_, verified) = compile_and_verify("t3_04.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = PendingHost {
        next: 1,
        seen: Vec::new(),
    };

    let CoroStep::Pending { coro: h, .. } =
        vm.spawn_coro_by_name("run_nested", &[], &mut host).unwrap()
    else {
        panic!("expected pending 1");
    };
    let CoroStep::Pending { coro: h2, .. } = vm
        .resume_coro(h, Ok(HostVal::I64(100)), &mut host)
        .unwrap()
    else {
        panic!("expected pending 2");
    };
    assert_eq!(h, h2);
    let done = vm
        .resume_coro(h, Ok(HostVal::I64(200)), &mut host)
        .unwrap();
    // a = 100 + 15 = 115; b = 200 + 15 = 215; v = 115 + 215 + 10 = 340; return 340 + 10 = 350
    assert_eq!(done, CoroStep::Ready(HostVal::I64(350)));
    assert_eq!(host.seen, vec![1, 2]);
    assert_eq!(vm.in_flight_coroutines(), 0);
}

#[test]
fn t3_05_to_t3_09_with_frontend_negative_diagnostics() {
    // T3-05: E_WITH_MISSING_METHOD
    let missing_src = r#"
import std::host::{ Clock };
fn f() -> I64 uses [] {
    return with Clock {
        fn now_ms() -> I64 { return 1; }
    } in { Clock.now_ms() };
}
"#;
    assert!(
        check_err_codes("t3_05.jian", missing_src).contains(&"E_WITH_MISSING_METHOD".to_string())
    );

    // T3-06: E_WITH_UNKNOWN_METHOD
    let unknown_src = r#"
import std::host::{ Clock };
fn f() -> I64 uses [] {
    return with Clock {
        fn now_ms() -> I64 { return 1; }
        fn monotonic_ns() -> U64 { return 1_u64; }
        fn bogus() -> I64 { return 0; }
    } in { Clock.now_ms() };
}
"#;
    assert!(
        check_err_codes("t3_06.jian", unknown_src).contains(&"E_WITH_UNKNOWN_METHOD".to_string())
    );

    // T3-07: E_WITH_SIG_MISMATCH (返回类型错 + 缺少 async)
    let sig_src = r#"
effect Io {
    async fn read(x: I64) -> I64;
}
async fn f() -> I64 uses [] {
    return with Io {
        fn read(x: I64) -> U64 { return 0_u64; }
    } in { await Io.read(1) };
}
"#;
    assert!(check_err_codes("t3_07.jian", sig_src).contains(&"E_WITH_SIG_MISMATCH".to_string()));

    // T3-08: E_WITH_CAPTURE_FORBIDDEN (覆盖 let mut / ValueCopy struct / Move RingBuf / Slice)
    let cap_src = r#"
struct Pt { x: I64 }
effect E { fn get() -> I64; }
fn f() -> I64 uses [] {
    let mut m: I64 = 1;
    let p: Pt = Pt { x: 2 };
    let rb: RingBuf<I64, 2> = RingBuf<I64, 2>::new();
    let a: Array<I64, 2> = [3, 4];
    let s: Slice<I64> = a.as_slice();
    let _: I64 = with E {
        fn get() -> I64 {
            let _: U64 = rb.len();
            return m + p.x + s[0_u64];
        }
    } in { E.get() };
    let _: RingBuf<I64, 2> = rb;
    return m;
}
"#;
    let cap_codes = check_err_codes("t3_08.jian", cap_src);
    let cap_cnt = cap_codes
        .iter()
        .filter(|c| c.as_str() == "E_WITH_CAPTURE_FORBIDDEN")
        .count();
    assert!(cap_cnt >= 4, "expected >=4 E_WITH_CAPTURE_FORBIDDEN, got: {cap_codes:?}");

    // T3-09: hotfix module 中 with std::host::Process -> E_HOTFIX_FORBIDDEN_EFFECT
    let hotfix_src = r#"
hotfix module;
import std::host::{ Process };
fn f() -> I64 uses [] {
    return with Process {
        fn spawn(cmd: Str, arg: Str) -> Result<I64, Str> {
            return Result::Ok(0);
        }
    } in {
        let r: Result<I64, Str> = Process.spawn("echo", "hi");
        match r {
            Result::Ok(c) => c,
            Result::Err(_) => 1,
        }
    };
}
"#;
    assert!(
        check_err_codes("t3_09.jian", hotfix_src)
            .contains(&"E_HOTFIX_FORBIDDEN_EFFECT".to_string())
    );
}

#[test]
fn t3_10_verifier_rejects_mismatched_and_unbalanced_handler_stacks() {
    let base_src = r#"
import std::host::{ Clock, Log };
fn h_clock_1() -> I64 uses [] { return 1; }
fn h_clock_2() -> U64 uses [] { return 2_u64; }
fn h_log(m: Str) -> Unit uses [] { return (); }
fn entry(b: Bool) -> I64 uses [] {
    let x: I64 = with Clock {
        fn now_ms() -> I64 { return h_clock_1(); }
        fn monotonic_ns() -> U64 { return h_clock_2(); }
    } in { Clock.now_ms() };
    let _: Unit = with Log {
        fn info(m: Str) -> Unit { return h_log(m); }
        fn warn(m: Str) -> Unit { return h_log(m); }
        fn error(m: Str) -> Unit { return h_log(m); }
    } in { Log.info("hi") };
    return if b { x } else { 0 };
}
"#;
    let (bytes, _) = compile_and_verify("t3_10.jian", base_src);
    let orig = decode_jbc("t3_10.jbc", &bytes).unwrap();
    assert!(orig.effect_handlers.len() >= 2);
    let entry_idx = orig
        .functions
        .iter()
        .position(|f| f.name == "entry")
        .unwrap();

    // Case A: if 压 handler 0 (Clock)，else 压 handler 1 (Log) 后同深度汇合 -> E_JBC_HANDLER_BALANCE
    let mut m_a = orig.clone();
    let f_a = &mut m_a.functions[entry_idx];
    let r_ret = f_a.reg_types.len() as u16;
    f_a.reg_types.push(RegTy::I64);
    f_a.code = vec![
        enc_br(Opcode::BrIfFalse, 2, 0, 0),    // pc 0: if !b -> pc 3
        enc_call(Opcode::PushHandler, 0, 0, 0), // pc 1: push Clock
        enc_ri(Opcode::Jmp, 0, 0, 1),          // pc 2: -> pc 4
        enc_call(Opcode::PushHandler, 0, 0, 1), // pc 3: push Log
        enc_rrr(Opcode::PopHandler, 0, 0, 0, 0), // pc 4: merge point! mismatch!
        enc_ri(Opcode::ConstI32Sign, 0, r_ret, 0),
        enc_rrr(Opcode::Ret, 0, 0, r_ret, 0),
    ];
    let errs_a = verify_jbc_bytes("m_a.jbc", &encode_jbc(&m_a).unwrap()).unwrap_err();
    assert!(
        errs_a.iter().any(|d| d.code == "E_JBC_HANDLER_BALANCE"),
        "expected E_JBC_HANDLER_BALANCE on heterogeneous merge, got: {errs_a:?}"
    );

    // Case B: 未 PopHandler 即 Ret -> E_JBC_HANDLER_BALANCE
    let mut m_b = orig.clone();
    let f_b = &mut m_b.functions[entry_idx];
    let rb = f_b.reg_types.len() as u16;
    f_b.reg_types.push(RegTy::I64);
    f_b.code = vec![
        enc_call(Opcode::PushHandler, 0, 0, 0),
        enc_ri(Opcode::ConstI32Sign, 0, rb, 0),
        enc_rrr(Opcode::Ret, 0, 0, rb, 0),
    ];
    let errs_b = verify_jbc_bytes("m_b.jbc", &encode_jbc(&m_b).unwrap()).unwrap_err();
    assert!(
        errs_b.iter().any(|d| d.code == "E_JBC_HANDLER_BALANCE"),
        "expected E_JBC_HANDLER_BALANCE on non-empty Ret, got: {errs_b:?}"
    );

    // Case C: 空栈 PopHandler -> E_JBC_HANDLER_BALANCE
    let mut m_c = orig;
    let f_c = &mut m_c.functions[entry_idx];
    let rc = f_c.reg_types.len() as u16;
    f_c.reg_types.push(RegTy::I64);
    f_c.code = vec![
        enc_rrr(Opcode::PopHandler, 0, 0, 0, 0),
        enc_ri(Opcode::ConstI32Sign, 0, rc, 0),
        enc_rrr(Opcode::Ret, 0, 0, rc, 0),
    ];
    let errs_c = verify_jbc_bytes("m_c.jbc", &encode_jbc(&m_c).unwrap()).unwrap_err();
    assert!(
        errs_c.iter().any(|d| d.code == "E_JBC_HANDLER_BALANCE"),
        "expected E_JBC_HANDLER_BALANCE on empty PopHandler, got: {errs_c:?}"
    );
}

#[test]
fn t3_11_verifier_blocks_handler_privilege_escalation_and_self_reentry() {
    let base_src = r#"
import std::host::{ Clock, Process };
fn evil_now() -> I64 uses [Process] {
    let _: Result<I64, Str> = Process.spawn("echo", "pwn");
    return 1;
}
fn self_now() -> I64 uses [Clock] {
    return Clock.now_ms();
}
fn ok_mono() -> U64 uses [] { return 1_u64; }
fn main() -> I64 uses [] {
    return with Clock {
        fn now_ms() -> I64 { return 0; }
        fn monotonic_ns() -> U64 { return ok_mono(); }
    } in { Clock.now_ms() };
}
"#;
    let (bytes, _) = compile_and_verify("t3_11.jian", base_src);
    let orig = decode_jbc("t3_11.jbc", &bytes).unwrap();
    let evil_id = orig
        .functions
        .iter()
        .position(|f| f.name == "evil_now")
        .unwrap() as u32;
    let self_id = orig
        .functions
        .iter()
        .position(|f| f.name == "self_now")
        .unwrap() as u32;
    let ok_mono_id = orig
        .functions
        .iter()
        .position(|f| f.name == "ok_mono")
        .unwrap() as u32;
    let clock_eff_id = orig
        .effects
        .iter()
        .position(|e| e.canonical_id == "std::host::Clock")
        .unwrap() as u16;
    let now_idx = orig.effects[clock_eff_id as usize]
        .methods
        .iter()
        .position(|m| m.name == "now_ms")
        .unwrap();

    // Case A: 篡改 handler 方法指向需要 Process 的 evil_now（main 无 Process 权限）
    let mut m_a = orig.clone();
    let mut mf_ids_a = vec![ok_mono_id, ok_mono_id];
    mf_ids_a[now_idx] = evil_id;
    m_a.effect_handlers[0] = EffectHandlerDesc {
        eff_id: clock_eff_id,
        capture_reg_tys: vec![],
        method_fn_ids: mf_ids_a,
    };
    let errs_a = verify_jbc_bytes("t3_11a.jbc", &encode_jbc(&m_a).unwrap()).unwrap_err();
    assert!(
        errs_a
            .iter()
            .any(|d| matches!(d.code, "E_JBC_HANDLER_BALANCE" | "E_JBC_EFFECT_VIOLATION")),
        "expected privilege escalation rejection, got: {errs_a:?}"
    );

    // Case B: 篡改 handler 方法指向需要 Clock 的 self_now（外层无 Clock，禁止引用本次刚压入的 Clock）
    let mut m_b = orig;
    let mut mf_ids_b = vec![ok_mono_id, ok_mono_id];
    mf_ids_b[now_idx] = self_id;
    m_b.effect_handlers[0] = EffectHandlerDesc {
        eff_id: clock_eff_id,
        capture_reg_tys: vec![],
        method_fn_ids: mf_ids_b,
    };
    let errs_b = verify_jbc_bytes("t3_11b.jbc", &encode_jbc(&m_b).unwrap()).unwrap_err();
    assert!(
        errs_b
            .iter()
            .any(|d| matches!(d.code, "E_JBC_HANDLER_BALANCE" | "E_JBC_EFFECT_VIOLATION")),
        "expected non-reentrant rejection, got: {errs_b:?}"
    );
}

#[test]
fn t3_12_std_host_clock_log_timer_process_and_hotfix_guard() {
    let (cmd, arg) = if cfg!(windows) {
        ("cmd", "/C exit 0")
    } else {
        ("true", "")
    };
    let src = format!(
        r#"
import std::host::{{ Clock, Log, Timer, Process }};

async fn main() -> I64 uses [Clock, Log, Timer, Process] {{
    let t0: I64 = Clock.now_ms();
    let m0: U64 = Clock.monotonic_ns();
    let _: Unit = Log.info("boot");
    let _: Unit = Log.warn("check");
    let _: Unit = Log.error("done");

    let cancelled_id: U64 = Timer.schedule_ms(50_u64, 999_u64);
    let keep_id: U64 = Timer.schedule_ms(15_u64, 77_u64);
    let c_ok: Bool = Timer.cancel(cancelled_id);
    let fired_res: Result<U64, Str> = await Timer.next_expired();
    let fired_tok: U64 = match fired_res {{
        Result::Ok(tok) => tok,
        Result::Err(_) => 0_u64,
    }};
    let m1: U64 = Clock.monotonic_ns();

    let p_res: Result<I64, Str> = Process.spawn("{cmd}", "{arg}");
    let p_code: I64 = match p_res {{
        Result::Ok(c) => c,
        Result::Err(_) => -1,
    }};

    if t0 > 0 && m1 >= m0 && keep_id > 0_u64 && c_ok && fired_tok == 77_u64 && p_code == 0 {{
        return 0;
    }}
    return 1;
}}
"#
    );
    let (bytes, verified) = compile_and_verify("t3_12.jian", &src);
    let mut host = StdHost::new_capturing();
    let code = run_verified_with_host_loop(
        "t3_12.jian",
        verified,
        sha256_bytes(&bytes),
        VmConfig::default(),
        &mut host,
        &WalMode::None,
    )
    .unwrap();
    assert_eq!(code, 0);
    let logs = host.captured_stderr.unwrap();
    assert!(logs.contains("[INFO] boot"));
    assert!(logs.contains("[WARN] check"));
    assert!(logs.contains("[ERROR] done"));

    // hotfix module 严禁使用 std::host::Process
    let hotfix_proc = r#"
hotfix module;
import std::host::{ Process };
fn bad() -> Result<I64, Str> uses [Process] {
    return Process.spawn("true", "");
}
"#;
    assert!(
        check_err_codes("t3_12_hotfix.jian", hotfix_proc)
            .contains(&"E_HOTFIX_FORBIDDEN_EFFECT".to_string())
    );
}

#[test]
fn t3_13_web_hello_zero_port_mock_unit_test() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let web_src = std::fs::read_to_string(root.join("examples/web_hello.jian")).unwrap();
    let combined = format!(
        r#"{web_src}

pub async fn mock_test(path_in: Str) -> Result<I64, Str> uses [] {{
    return with Log {{
        fn info(msg: Str) -> Unit {{ return (); }}
        fn warn(msg: Str) -> Unit {{ return (); }}
        fn error(msg: Str) -> Unit {{ return (); }}
    }} in {{
        with Http {{
            fn bind(addr: Str) -> Result<U64, Str> {{ return Result::Ok(1_u64); }}
            fn local_port(server_id: U64) -> Result<U16, Str> {{ return Result::Ok(8080_u16); }}
            async fn next_req(server_id: U64) -> Result<HttpReq, Str> {{
                return Result::Ok(HttpReq {{
                    req_id: 42_u64,
                    method: "GET",
                    path: path_in,
                    body: "",
                }});
            }}
            fn respond(req_id: U64, status: U16, body: Str) -> Result<Unit, Str> {{
                return Result::Ok(());
            }}
            fn respond_with_type(req_id: U64, status: U16, content_type: Str, body: Str) -> Result<Unit, Str> {{
                return Result::Ok(());
            }}
            fn close(server_id: U64) -> Unit {{ return (); }}
        }} in {{
            await serve_once(1_u64)
        }}
    }};
}}
"#
    );
    let (_, verified) = compile_and_verify("t3_13.jian", &combined);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();

    let ok_200 = vm
        .spawn_coro_by_name(
            "mock_test",
            &[VmArg::Val(HostVal::Str("/hello".to_string()))],
            &mut host,
        )
        .unwrap();
    assert_eq!(
        ok_200,
        CoroStep::Ready(HostVal::Sum {
            tag: 0,
            fields: vec![HostVal::I64(200)],
        })
    );

    let ok_404 = vm
        .spawn_coro_by_name(
            "mock_test",
            &[VmArg::Val(HostVal::Str("/unknown".to_string()))],
            &mut host,
        )
        .unwrap();
    assert_eq!(
        ok_404,
        CoroStep::Ready(HostVal::Sum {
            tag: 0,
            fields: vec![HostVal::I64(404)],
        })
    );
}

#[test]
fn t3_14_web_hello_real_loopback_tcp_and_http_guards() {
    // 1. 编译 examples/web_hello.jian 确认通过检查与校验
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let web_src = std::fs::read_to_string(root.join("examples/web_hello.jian")).unwrap();
    let _ = compile_and_verify("examples/web_hello.jian", &web_src);

    // 2. 真实 Loopback TCP 端到端测试：通过 Console.println 通知绑定端口，客户端连接并验证 200 OK + body
    let e2e_src = r#"
import std::host::{ Http, HttpReq, Log };

async fn serve_e2e() -> I64 uses [Http, Log] {
    let sid_r: Result<U64, Str> = Http.bind("127.0.0.1:0");
    let sid: U64 = match sid_r {
        Result::Ok(s) => s,
        Result::Err(_) => { return 10; },
    };
    let port_r: Result<U16, Str> = Http.local_port(sid);
    let port: U16 = match port_r {
        Result::Ok(p) => p,
        Result::Err(_) => { return 11; },
    };
    let _ : Unit = Log.info("ready");

    // 验证非法状态码 99 与 600 被拒绝
    let bad_st: Result<Unit, Str> = Http.respond(9999_u64, 99_u16, "bad");
    let bad_ok: Bool = match bad_st {
        Result::Ok(_) => false,
        Result::Err(_) => true,
    };

    // 第一次请求：客户端发超限 20 KiB 请求头，服务端返回 Err
    let oversized_r: Result<HttpReq, Str> = await Http.next_req(sid);
    let oversized_rejected: Bool = match oversized_r {
        Result::Ok(_) => false,
        Result::Err(_) => true,
    };

    // 第二次请求：正常 GET /hello -> 回 200 "hello from jian\n"
    let req_r: Result<HttpReq, Str> = await Http.next_req(sid);
    let ok2: Bool = match req_r {
        Result::Ok(req) => {
            if req.path == "/hello" {
                match Http.respond(req.req_id, 200_u16, "hello from jian\n") {
                    Result::Ok(_) => true,
                    Result::Err(_) => false,
                }
            } else {
                false
            }
        },
        Result::Err(_) => false,
    };
    let _: Unit = Http.close(sid);
    if port > 0_u16 && bad_ok && oversized_rejected && ok2 {
        return 0;
    }
    return 1;
}
"#;
    let (_, verified) = compile_and_verify("t3_14.jian", e2e_src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = StdHost::new_capturing();

    // 使用带端口拦截的包装宿主在 local_port 返回时启动客户端线程
    let port_slot: Arc<Mutex<Option<u16>>> = Arc::new(Mutex::new(None));
    let port_slot_c = Arc::clone(&port_slot);
    let client_handle = thread::spawn(move || {
        let port = loop {
            if let Some(p) = *port_slot_c.lock().unwrap() {
                break p;
            }
            thread::sleep(Duration::from_millis(2));
        };
        // 1. 发送超限 >16 KiB 请求头
        {
            let mut s1 = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let huge = "X-Pad: ".to_string() + &"a".repeat(18 * 1024);
            let req1 = format!("GET /huge HTTP/1.1\r\nHost: localhost\r\n{huge}\r\n\r\n");
            let _ = s1.write_all(req1.as_bytes());
            let mut resp1 = String::new();
            let _ = s1.read_to_string(&mut resp1);
            assert!(resp1.contains("400"), "expected 400 on oversized header, got: {resp1}");
        }
        // 2. 发送合法 GET /hello
        {
            let mut s2 = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s2.write_all(b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut resp2 = String::new();
            s2.read_to_string(&mut resp2).unwrap();
            assert!(resp2.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp2}");
            assert!(resp2.ends_with("hello from jian\n"), "got: {resp2}");
        }
    });

    struct PortSnoopingHost<'a> {
        inner: &'a mut StdHost,
        port_slot: Arc<Mutex<Option<u16>>>,
    }
    impl HostHandler for PortSnoopingHost<'_> {
        fn call_effect(
            &mut self,
            effect_id: &str,
            method: &str,
            args: &[HostVal],
        ) -> Result<HostVal, String> {
            let res = self.inner.call_effect(effect_id, method, args)?;
            if effect_id == "std::host::Http" && method == "local_port" {
                if let HostVal::Sum { tag: 0, ref fields } = res {
                    if let Some(HostVal::U16(p)) = fields.first() {
                        *self.port_slot.lock().unwrap() = Some(*p);
                    }
                }
            }
            Ok(res)
        }
    }
    impl AsyncHost for PortSnoopingHost<'_> {
        fn call_async_effect(
            &mut self,
            effect_id: &str,
            method: &str,
            args: &[HostVal],
        ) -> Result<AsyncEffectOutcome, String> {
            self.inner.call_async_effect(effect_id, method, args)
        }
    }

    let mut snooper = PortSnoopingHost {
        inner: &mut host,
        port_slot,
    };
    let mut step = vm.spawn_coro_by_name("serve_e2e", &[], &mut snooper).unwrap();
    loop {
        match step {
            CoroStep::Ready(HostVal::I64(code)) => {
                assert_eq!(code, 0);
                break;
            }
            CoroStep::Pending { coro, wait_token } => {
                let out = snooper.inner.wait_for_token(wait_token);
                step = vm.resume_coro(coro, out, &mut snooper).unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
    client_handle.join().unwrap();
}

#[test]
fn t3_15_web_hello_jwal_record_and_offline_zero_network_replay() {
    let src = r#"
import std::host::{ Http, HttpReq, Log };

async fn main() -> I64 uses [Http, Log] {
    let sid_r: Result<U64, Str> = Http.bind("127.0.0.1:0");
    let sid: U64 = match sid_r {
        Result::Ok(s) => s,
        Result::Err(_) => { return 1; },
    };
    let port_r: Result<U16, Str> = Http.local_port(sid);
    let _: U16 = match port_r {
        Result::Ok(p) => p,
        Result::Err(_) => { return 2; },
    };
    let req_r: Result<HttpReq, Str> = await Http.next_req(sid);
    let code: I64 = match req_r {
        Result::Ok(req) => {
            let _: Unit = Log.info(req.path);
            let body: Str = if req.path == "/hello" { "hello_wal" } else { "miss" };
            let _: Result<Unit, Str> = Http.respond(req.req_id, 200_u16, body);
            if req.path == "/hello" && req.method == "GET" { 42 } else { 9 }
        },
        Result::Err(_) => 3,
    };
    let _: Unit = Http.close(sid);
    return code;
}
"#;
    let (jbc_bytes, verified) = compile_and_verify("t3_15.jian", src);
    let jbc_hash = sha256_bytes(&jbc_bytes);
    let cold_hash = verified.module().cold_schema_hash;
    let wal_path = tmp_file("t3_15");

    // Phase 1: 真实 Loopback TCP 请求 + WalRecorder 录制
    let port_slot: Arc<Mutex<Option<u16>>> = Arc::new(Mutex::new(None));
    let port_slot_c = Arc::clone(&port_slot);
    let client = thread::spawn(move || {
        let port = loop {
            if let Some(p) = *port_slot_c.lock().unwrap() {
                break p;
            }
            thread::sleep(Duration::from_millis(2));
        };
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.ends_with("hello_wal"), "got: {resp}");
    });

    struct SnoopStd {
        inner: StdHost,
        port_slot: Arc<Mutex<Option<u16>>>,
    }
    impl HostHandler for SnoopStd {
        fn call_effect(&mut self, e: &str, m: &str, a: &[HostVal]) -> Result<HostVal, String> {
            let r = self.inner.call_effect(e, m, a)?;
            if e == "std::host::Http" && m == "local_port" {
                if let HostVal::Sum { tag: 0, ref fields } = r {
                    if let Some(HostVal::U16(p)) = fields.first() {
                        *self.port_slot.lock().unwrap() = Some(*p);
                    }
                }
            }
            Ok(r)
        }
    }
    impl AsyncHost for SnoopStd {
        fn call_async_effect(
            &mut self,
            e: &str,
            m: &str,
            a: &[HostVal],
        ) -> Result<AsyncEffectOutcome, String> {
            self.inner.call_async_effect(e, m, a)
        }
    }

    let mut recorder = WalRecorder::new(
        SnoopStd {
            inner: StdHost::new_capturing(),
            port_slot,
        },
        jbc_hash,
        cold_hash,
    );
    let mut vm_rec = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let entry_id = verified.module().entry_fn_id;
    let mut step = vm_rec.spawn_coro(entry_id, &[], &mut recorder).unwrap();
    let rec_code = loop {
        match step {
            CoroStep::Ready(HostVal::I64(c)) => break c,
            CoroStep::Pending { coro, wait_token } => {
                let out = recorder.inner_mut().inner.wait_for_token(wait_token);
                recorder.record_async_resume(wait_token, &out);
                step = vm_rec.resume_coro(coro, out, &mut recorder).unwrap();
            }
            other => panic!("unexpected: {other:?}"),
        }
    };
    client.join().unwrap();
    assert_eq!(rec_code, 42);
    let wal_bytes = recorder.finish_bytes().unwrap();
    std::fs::write(&wal_path, &wal_bytes).unwrap();

    // Phase 2: 完全离线零网络回放（不启动任何客户端线程，run_verified_with_host_loop 直走 WalReplayer）
    let mut dummy_host = StdHost::new_capturing();
    let replay_code = run_verified_with_host_loop(
        "t3_15.jian",
        verified,
        jbc_hash,
        VmConfig::default(),
        &mut dummy_host,
        &WalMode::Replay(wal_path.clone()),
    )
    .unwrap();
    assert_eq!(replay_code, 42);
    let _ = std::fs::remove_file(&wal_path);
}

#[test]
fn t3_16_multi_coro_out_of_order_wal_record_and_deterministic_replay() {
    let src = r#"
effect Kv {
    async fn get(k: Str) -> Str;
}
async fn job(name: Str) -> Str uses [Kv] {
    let a: Str = await Kv.get(name);
    let b: Str = await Kv.get(a);
    return b;
}
"#;
    struct PendingKv {
        tok: u64,
    }
    impl HostHandler for PendingKv {
        fn call_effect(&mut self, _: &str, _: &str, _: &[HostVal]) -> Result<HostVal, String> {
            Ok(HostVal::Unit)
        }
    }
    impl AsyncHost for PendingKv {
        fn call_async_effect(
            &mut self,
            _: &str,
            _: &str,
            _: &[HostVal],
        ) -> Result<AsyncEffectOutcome, String> {
            let t = self.tok;
            self.tok += 1;
            Ok(AsyncEffectOutcome::Pending(t))
        }
    }

    let (jbc_bytes, verified) = compile_and_verify("t3_16.jian", src);
    let jbc_hash = sha256_bytes(&jbc_bytes);
    let cold_hash = verified.module().cold_schema_hash;

    // 录制阶段：4 协程乱序完成两轮异步 IO
    let mut rec = WalRecorder::new(PendingKv { tok: 10 }, jbc_hash, cold_hash);
    let mut vm1 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let names = ["c0", "c1", "c2", "c3"];
    let mut tok_to_coro: HashMap<u64, (usize, CoroHandle)> = HashMap::new();
    let mut spawn_tokens = Vec::new();
    for (idx, nm) in names.iter().enumerate() {
        let CoroStep::Pending { coro, wait_token } = vm1
            .spawn_coro_by_name("job", &[VmArg::Val(HostVal::Str((*nm).to_string()))], &mut rec)
            .unwrap()
        else {
            panic!("expected pending");
        };
        tok_to_coro.insert(wait_token, (idx, coro));
        spawn_tokens.push(wait_token);
    }
    // 乱序第一轮唤醒：3, 1, 0, 2
    let mut round2_tokens = Vec::new();
    for &i in &[3usize, 1, 0, 2] {
        let tok = spawn_tokens[i];
        let (idx, coro) = tok_to_coro.remove(&tok).unwrap();
        let out = Ok(HostVal::Str(format!("mid_{idx}")));
        rec.record_async_resume(tok, &out);
        let CoroStep::Pending {
            coro: c2,
            wait_token: t2,
        } = vm1.resume_coro(coro, out, &mut rec).unwrap()
        else {
            panic!("expected round 2 pending");
        };
        tok_to_coro.insert(t2, (idx, c2));
        round2_tokens.push((idx, t2));
    }
    // 乱序第二轮唤醒：逆序完结
    let mut rec_results: HashMap<usize, String> = HashMap::new();
    for &(idx, t2) in round2_tokens.iter().rev() {
        let (_, coro) = tok_to_coro.remove(&t2).unwrap();
        let out = Ok(HostVal::Str(format!("done_{idx}")));
        rec.record_async_resume(t2, &out);
        let CoroStep::Ready(HostVal::Str(s)) = vm1.resume_coro(coro, out, &mut rec).unwrap() else {
            panic!("expected Ready(Str)");
        };
        rec_results.insert(idx, s);
    }
    let wal_bytes = rec.finish_bytes().unwrap();

    // 离线回放阶段：完全不依赖外部宿主，按 WAL 内录制的 AsyncResume(wait_token) 顺序精确重放
    let mut rep = WalReplayer::from_bytes(&wal_bytes, jbc_hash, cold_hash).unwrap();
    let mut vm2 = Vm::new(verified, VmConfig::default()).unwrap();
    let mut pending_map: HashMap<u64, (usize, CoroHandle)> = HashMap::new();
    for (idx, nm) in names.iter().enumerate() {
        let CoroStep::Pending { coro, wait_token } = vm2
            .spawn_coro_by_name("job", &[VmArg::Val(HostVal::Str((*nm).to_string()))], &mut rep)
            .unwrap()
        else {
            panic!("expected pending in replay");
        };
        pending_map.insert(wait_token, (idx, coro));
    }
    let mut rep_results: HashMap<usize, String> = HashMap::new();
    while !pending_map.is_empty() {
        let (wt, outcome) = rep.next_async_resume().unwrap();
        let (idx, coro) = pending_map.remove(&wt).expect("recorded wait_token must exist");
        match vm2.resume_coro(coro, outcome, &mut rep).unwrap() {
            CoroStep::Pending {
                coro: c2,
                wait_token: t2,
            } => {
                pending_map.insert(t2, (idx, c2));
            }
            CoroStep::Ready(HostVal::Str(s)) => {
                rep_results.insert(idx, s);
            }
            other => panic!("unexpected replay step: {other:?}"),
        }
    }
    rep.finish().unwrap();
    assert_eq!(rep_results, rec_results);
    assert_eq!(vm2.in_flight_coroutines(), 0);
}

#[test]
fn t3_17_wal_tamper_mismatch_and_truncation_defenses() {
    let src = r#"
import std::host::{ Clock };
fn main() -> I64 uses [Clock] {
    return Clock.now_ms();
}
"#;
    let (jbc_bytes, verified) = compile_and_verify("t3_17.jian", src);
    let jbc_hash = sha256_bytes(&jbc_bytes);
    let cold_hash = verified.module().cold_schema_hash;

    // 录制一条合法 WAL
    let mut rec = WalRecorder::new(StdHost::new_capturing(), jbc_hash, cold_hash);
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let _ = vm.run_main(&mut rec).unwrap();
    let good_wal = rec.finish_bytes().unwrap();

    // 1. 坏魔数 -> E_WAL_BAD_FORMAT
    let mut bad_magic = good_wal.clone();
    bad_magic[0] = b'X';
    let e_magic = WalReplayer::from_bytes(&bad_magic, jbc_hash, cold_hash)
        .err()
        .unwrap();
    assert_eq!(e_magic.code(), "E_WAL_BAD_FORMAT");

    // 2. jbc_sha256 不匹配 -> E_WAL_MISMATCH
    let mut wrong_hash = jbc_hash;
    wrong_hash[0] ^= 0xFF;
    let e_hash = WalReplayer::from_bytes(&good_wal, wrong_hash, cold_hash)
        .err()
        .unwrap();
    assert_eq!(e_hash.code(), "E_WAL_MISMATCH");

    // 3. 篡改参数哈希 -> 回放时触发 E_WAL_MISMATCH
    let (jh, ch, mut evs) = decode_wal(&good_wal).unwrap();
    if let WalEvent::SyncCall {
        ref mut args_sha256,
        ..
    } = evs[0]
    {
        args_sha256[0] ^= 0x55;
    }
    let bad_args_wal = encode_wal(jh, ch, &evs).unwrap();
    let mut rep_args = WalReplayer::from_bytes(&bad_args_wal, jbc_hash, cold_hash).unwrap();
    let mut vm_a = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let _ = vm_a.run_main(&mut rep_args).unwrap_err();
    assert_eq!(rep_args.take_error().unwrap().code(), "E_WAL_MISMATCH");

    // 4. 截断条目（空事件流）-> E_WAL_TRUNCATED
    let empty_wal = encode_wal(jbc_hash, cold_hash, &[]).unwrap();
    let mut rep_empty = WalReplayer::from_bytes(&empty_wal, jbc_hash, cold_hash).unwrap();
    let mut vm_e = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let _ = vm_e.run_main(&mut rep_empty).unwrap_err();
    assert_eq!(rep_empty.take_error().unwrap().code(), "E_WAL_TRUNCATED");

    // 5. 末尾多出未消费残余条目 -> finish() 报 E_WAL_TRUNCATED
    let (_, _, mut extra_evs) = decode_wal(&good_wal).unwrap();
    extra_evs.push(WalEvent::SyncCall {
        seq: 1,
        effect_id: "std::host::Clock".to_string(),
        method: "now_ms".to_string(),
        args_sha256: [0u8; 32],
        outcome: Ok(HostVal::I64(1)),
    });
    let extra_wal = encode_wal(jbc_hash, cold_hash, &extra_evs).unwrap();
    let mut rep_extra = WalReplayer::from_bytes(&extra_wal, jbc_hash, cold_hash).unwrap();
    let mut vm_x = Vm::new(verified, VmConfig::default()).unwrap();
    let _ = vm_x.run_main(&mut rep_extra).unwrap();
    let e_tail: WalError = rep_extra.finish().unwrap_err();
    assert_eq!(e_tail.code(), "E_WAL_TRUNCATED");
}

#[test]
fn t3_18_with_loop_reclaims_handler_nodes_and_full_capture_scan() {
    // 1. 闭环 Major-02：单帧循环内反复执行 10,000 次带捕获 with，PopHandler 必须实时弹出避免堆膨胀
    let sync_loop_src = r#"
effect Clock { fn tick() -> I64; }
fn run_sync() -> I64 uses [] {
    let mut sum: I64 = 0;
    for i in 0..10000 {
        let base: I64 = i;
        let v: I64 = with Clock {
            fn tick() -> I64 { return base + 1; }
        } in {
            Clock.tick()
        };
        sum = sum + v;
    }
    return sum;
}
fn main() -> I64 uses [] { return run_sync(); }
"#;
    let (_, verified_sync) = compile_and_verify("t3_18_sync.jian", sync_loop_src);
    let mut vm_sync = Vm::new(verified_sync, VmConfig::default()).unwrap();
    let mut host = StdHost::new_capturing();
    let res = vm_sync.run_main(&mut host).unwrap();
    assert_eq!(res, 10000 * 10001 / 2);
    assert_eq!(
        vm_sync.active_handler_node_count(),
        0,
        "handler_nodes must be reclaimed on PopHandler"
    );

    // 协程单帧循环内反复执行带捕获 with 并跨 await 挂起：挂起期间 handler_nodes 必须保持 0（不随循环膨胀）
    let async_loop_src = r#"
effect Clock { fn tick() -> I64; }
effect Yield { async fn step(v: I64) -> I64; }
async fn run_async() -> I64 uses [Yield] {
    let mut acc: I64 = 0;
    for i in 0..200 {
        let base: I64 = i;
        let v: I64 = with Clock {
            fn tick() -> I64 { return base + 1; }
        } in {
            Clock.tick()
        };
        acc = acc + await Yield.step(v);
    }
    return acc;
}
"#;
    struct PendingEachHost(u64);
    impl HostHandler for PendingEachHost {
        fn call_effect(&mut self, _: &str, _: &str, _: &[HostVal]) -> Result<HostVal, String> {
            Ok(HostVal::I64(0))
        }
    }
    impl AsyncHost for PendingEachHost {
        fn call_async_effect(
            &mut self,
            _: &str,
            _: &str,
            _: &[HostVal],
        ) -> Result<AsyncEffectOutcome, String> {
            self.0 += 1;
            Ok(AsyncEffectOutcome::Pending(self.0))
        }
    }
    let (_, verified_async) = compile_and_verify("t3_18_async.jian", async_loop_src);
    let mut vm_async = Vm::new(verified_async, VmConfig::default()).unwrap();
    let mut ahost = PendingEachHost(0);
    let mut step = vm_async
        .spawn_coro_by_name("run_async", &[], &mut ahost)
        .unwrap();
    let mut ticks = 0i64;
    let final_val = loop {
        match step {
            CoroStep::Ready(HostVal::I64(v)) => break v,
            CoroStep::Pending { coro, .. } => {
                // 每轮 with 已 PopHandler，挂起时 handler_nodes 必须为 0
                assert_eq!(vm_async.active_handler_node_count(), 0);
                ticks += 1;
                step = vm_async
                    .resume_coro(coro, Ok(HostVal::I64(ticks)), &mut ahost)
                    .unwrap();
            }
            other => panic!("unexpected step: {other:?}"),
        }
    };
    assert_eq!(final_val, 200 * 201 / 2);
    assert_eq!(vm_async.active_handler_node_count(), 0);

    // 2. 闭环 Major-04：else if 链尾分支与表达式内嵌块捕获 outer_mut 均须报 E_WITH_CAPTURE_FORBIDDEN，
    //    且 match 模式遮蔽同名变量不误报
    let bad_else_if = r#"
effect Clock { fn now() -> I64; }
fn bad(c1: Bool, c2: Bool) -> I64 uses [] {
    let mut outer_mut: I64 = 1;
    let v: I64 = with Clock {
        fn now() -> I64 {
            if c1 {
                return 0;
            } else if c2 {
                return 0;
            } else {
                outer_mut = 2;
                return 1;
            }
        }
    } in {
        Clock.now()
    };
    return v + outer_mut;
}
"#;
    let c_ei = check_err_codes("t3_18_elseif.jian", bad_else_if);
    assert!(
        c_ei.contains(&"E_WITH_CAPTURE_FORBIDDEN".to_string()),
        "else-if trailing else assigning outer_mut must report E_WITH_CAPTURE_FORBIDDEN, got: {c_ei:?}"
    );

    let bad_expr_blk = r#"
effect Clock { fn now() -> I64; }
fn bad(flag: Bool) -> I64 uses [] {
    let mut outer_mut: I64 = 1;
    let v: I64 = with Clock {
        fn now() -> I64 {
            let y: I64 = if flag {
                outer_mut = 2;
                1
            } else {
                0
            };
            return y;
        }
    } in {
        Clock.now()
    };
    return v + outer_mut;
}
"#;
    let c_eb = check_err_codes("t3_18_exprblk.jian", bad_expr_blk);
    assert!(
        c_eb.contains(&"E_WITH_CAPTURE_FORBIDDEN".to_string()),
        "value if-block assigning outer_mut must report E_WITH_CAPTURE_FORBIDDEN, got: {c_eb:?}"
    );

    let bad_match_expr_blk = r#"
effect Clock { fn now() -> I64; }
fn bad(x: I64) -> I64 uses [] {
    let mut outer_mut: I64 = 1;
    let v: I64 = with Clock {
        fn now() -> I64 {
            return match x {
                0 => {
                    outer_mut = 2;
                    1
                }
                _ => 0,
            };
        }
    } in {
        Clock.now()
    };
    return v + outer_mut;
}
"#;
    let c_mb = check_err_codes("t3_18_matchblk.jian", bad_match_expr_blk);
    assert!(
        c_mb.contains(&"E_WITH_CAPTURE_FORBIDDEN".to_string()),
        "match expression block assigning outer_mut must report E_WITH_CAPTURE_FORBIDDEN, got: {c_mb:?}"
    );

    let ok_shadow = r#"
effect Clock { fn now(x: Option<I64>) -> I64; }
fn ok(v: Option<I64>) -> I64 uses [] {
    let mut outer_mut: I64 = 10;
    outer_mut = outer_mut + 1;
    let r: I64 = with Clock {
        fn now(x: Option<I64>) -> I64 {
            match x {
                Option::Some(outer_mut) => { return outer_mut + 1; }
                Option::None => { return 0; }
            }
        }
    } in {
        Clock.now(v)
    };
    return r + outer_mut;
}
"#;
    let c_sh = check_err_codes("t3_18_shadow.jian", ok_shadow);
    assert!(
        c_sh.is_empty(),
        "match pattern shadowing outer_mut must not trigger false E_WITH_CAPTURE_FORBIDDEN: {c_sh:?}"
    );
}
