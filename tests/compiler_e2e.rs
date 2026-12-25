use jian::diag::diagnostics_to_json;
use std::fs;
use std::process::Command;

#[test]
fn bad_case_effect_leak_is_rejected_with_json_diagnostic() {
    let src = include_str!("../examples/bad_cases/effect_leak.jian");
    let out = jian::check_source("effect_leak.jian", src);
    assert!(out.has_errors());
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_EFFECT_VIOLATION"),
        "expected E_EFFECT_VIOLATION, got: {:?}",
        out.diagnostics
    );
    let json = diagnostics_to_json(&out.diagnostics);
    assert!(json.contains("\"ok\":false"));
    assert!(json.contains("E_EFFECT_VIOLATION"));
    assert!(json.contains("fix_hint"));
}

#[test]
fn bad_case_typestate_catches_illegal_field_and_missing_event() {
    let src = include_str!("../examples/bad_cases/typestate_bug.jian");
    let out = jian::check_source("typestate_bug.jian", src);
    assert!(out.has_errors());
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_SM_UNKNOWN_FIELD"),
        "expected E_SM_UNKNOWN_FIELD, got: {:?}",
        out.diagnostics
    );
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_SM_NON_EXHAUSTIVE"),
        "expected E_SM_NON_EXHAUSTIVE, got: {:?}",
        out.diagnostics
    );
}

#[test]
fn bad_case_unit_mismatch_and_bps_range_violation() {
    let src = include_str!("../examples/bad_cases/unit_and_range.jian");
    let out = jian::check_source("unit_and_range.jian", src);
    assert!(out.has_errors());
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
        "expected E_TYPE_MISMATCH, got: {:?}",
        out.diagnostics
    );
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_RANGE_VIOLATION"),
        "expected E_RANGE_VIOLATION, got: {:?}",
        out.diagnostics
    );
}

#[test]
fn transitive_effect_violation_is_caught() {
    let src = r#"
effect BrokerIo {
    fn ping() -> Bool;
}
fn helper() -> Bool uses [BrokerIo] {
    return BrokerIo.ping();
}
fn caller() -> Bool uses [] {
    return helper();
}
"#;
    let out = jian::check_source("transitive.jian", src);
    assert!(out.has_errors());
    assert!(out.diagnostics.iter().any(|d| d.code == "E_EFFECT_VIOLATION"));
}

#[test]
fn compile_futures_order_to_rust_and_execute_with_real_rustc() {
    let src = include_str!("../examples/futures_order.jian");
    let (rust_code, warnings) =
        jian::compile_to_rust("futures_order.jian", src).expect("futures_order.jian must compile");
    assert!(warnings.is_empty(), "expected zero warnings, got: {warnings:?}");

    let driver = r#"
struct FakeClock(i64);
impl Clock for FakeClock {
    fn now_ns(&self) -> i64 { self.0 }
}

struct FakeBroker;
impl BrokerIo for FakeBroker {
    fn send_order(&self, symbol: String, qty: Qty) -> bool {
        symbol == "rb2705" && qty.raw() > 0
    }
}

fn main() {
    // 1. Pure unit & refinement math (10^8 fixed-point: Price * Qty -> Notional)
    let px = Price::from_int(3000).unwrap();
    let qty = Qty::from_int(10).unwrap();
    assert_eq!(calc_notional(px, qty), Notional::from_int(30000).unwrap());
    assert_eq!(
        calc_fee(Notional::from_int(30000).unwrap(), Bps::new_checked(5, 0, 1000).unwrap()),
        Notional::from_int(15).unwrap()
    );
    assert_eq!(net_cost(px, qty), Notional::from_int(30015).unwrap());

    // 2. Effectful capability-injected submission
    let clk = FakeClock(1_798_000_000);
    let brk = FakeBroker;
    assert!(submit_checked(&clk, &brk, "rb2705".to_string(), px, qty, Notional::from_int(50000).unwrap()));
    assert!(!submit_checked(&clk, &brk, "rb2705".to_string(), px, qty, Notional::from_int(10000).unwrap()));

    // 3. Typestate FuturesOrder full lifecycle (including CancelRejected rollback!)
    let s0 = FuturesOrderState::PendingNew { intent_seq: 1, qty: Qty::new(5) };
    assert!(!s0.is_terminal());

    // Denied event on PendingNew (线性状态机不实现 Clone，构造独立实例验证)
    let s0_denied = FuturesOrderState::PendingNew { intent_seq: 1, qty: Qty::new(5) };
    let denied = s0_denied.step(FuturesOrderEvent::RequestCancel {});
    assert_eq!(denied, Err(FuturesOrderError::Denied { state: "PendingNew".to_string(), event: "RequestCancel".to_string() }));

    // BrokerAck -> Accepted
    let s1 = s0.step(FuturesOrderEvent::BrokerAck { order_sys_id: "  225880".to_string() }).unwrap();
    assert_eq!(s1, FuturesOrderState::Accepted { order_sys_id: "  225880".to_string(), leaves_qty: Qty::new(5) });

    // RequestCancel -> PendingCancel -> CancelRejected -> back to Accepted!
    let s2 = s1.step(FuturesOrderEvent::RequestCancel {}).unwrap();
    let s3 = s2.step(FuturesOrderEvent::CancelRejected { reason_code: 26 }).unwrap();
    assert_eq!(s3, FuturesOrderState::Accepted { order_sys_id: "  225880".to_string(), leaves_qty: Qty::new(5) });

    // Partial Fill (2 lots) -> stays Accepted with 3 leaves
    let s4 = s3.step(FuturesOrderEvent::Fill { fill_qty: Qty::new(2) }).unwrap();
    assert_eq!(s4, FuturesOrderState::Accepted { order_sys_id: "  225880".to_string(), leaves_qty: Qty::new(3) });

    // Remaining Fill (3 lots) -> Filled (terminal)
    let s5 = s4.step(FuturesOrderEvent::Fill { fill_qty: Qty::new(3) }).unwrap();
    assert_eq!(s5, FuturesOrderState::Filled { order_sys_id: "  225880".to_string(), filled_qty: Qty::new(3) });
    assert!(s5.is_terminal());

    // Terminal rejects all subsequent events
    let after_done = s5.step(FuturesOrderEvent::CancelAck { reason: "late".to_string() });
    assert_eq!(after_done, Err(FuturesOrderError::TerminalState { state: "Filled".to_string() }));
}
"#;

    let tmp_dir = std::env::temp_dir().join(format!("jian_e2e_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let rs_path = tmp_dir.join("futures_order_gen.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) {
        "futures_order_gen.exe"
    } else {
        "futures_order_gen"
    });

    fs::write(&rs_path, format!("{rust_code}\n{driver}")).unwrap();

    let compile = Command::new("rustc")
        .arg("-D")
        .arg("warnings")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to invoke rustc");
    assert!(
        compile.status.success(),
        "generated Rust failed to compile!\nstderr:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe_path)
        .output()
        .expect("failed to execute compiled jian binary");
    assert!(
        run.status.success(),
        "compiled jian binary panicked!\nstderr:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn hello_world_runs_and_prints_output() {
    let src = include_str!("../examples/hello.jian");
    let (rust_code, warnings) =
        jian::compile_to_rust_bin("hello.jian", src).expect("hello.jian must compile");
    assert!(warnings.is_empty());

    let tmp_dir = std::env::temp_dir().join(format!("jian_hello_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let rs_path = tmp_dir.join("hello.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) { "hello.exe" } else { "hello" });
    fs::write(&rs_path, rust_code).unwrap();

    let compile = Command::new("rustc")
        .arg("-D")
        .arg("warnings")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("rustc");
    assert!(
        compile.status.success(),
        "hello.rs failed to compile:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe_path).output().expect("run hello");
    assert!(run.status.success());
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("Hello, World from Jian"),
        "unexpected stdout: {stdout}"
    );
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn i18n_catalog_switches_zh_en_and_external_file_without_recompiling() {
    use jian::i18n::{Locale, MessageCatalog};

    let src = include_str!("../examples/bad_cases/effect_leak.jian");
    let out = jian::check_source("effect_leak.jian", src);
    assert_eq!(out.diagnostics.len(), 1);
    let diag = &out.diagnostics[0];

    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    let zh_text = diag.format_text(&zh);
    let en_text = diag.format_text(&en);
    assert!(zh_text.contains("副作用越权"), "expected zh text, got: {zh_text}");
    assert!(en_text.contains("effect violation"), "expected en text, got: {en_text}");
    assert!(!zh_text.contains("<missing-i18n-key"));
    assert!(!en_text.contains("<missing-i18n-key"));

    let tmp_path = std::env::temp_dir().join(format!("jian_custom_locale_{}.messages", std::process::id()));
    fs::write(
        &tmp_path,
        "E_EFFECT_VIOLATION.direct.msg = [自定义语言] {context} 偷用了 {effect}.{method}\n",
    )
    .unwrap();
    let custom = MessageCatalog::from_file(&tmp_path, Locale::Zh).unwrap();
    let custom_text = diag.format_text(&custom);
    assert!(
        custom_text.contains("[自定义语言] hot_path_signal 偷用了 Clock.now_ns"),
        "expected custom override, got: {custom_text}"
    );
    let _ = fs::remove_file(&tmp_path);
}

#[test]
fn jian_lsp_subprocess_serves_diagnostics_and_definition_over_stdio() {
    use std::io::Write;
    use std::process::Stdio;

    let exe = env!("CARGO_BIN_EXE_jian");
    let mut child = Command::new(exe)
        .args(["lsp", "--lang", "zh"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jian lsp");

    let sample = "fn helper(x: Int) -> Int uses [] {\n    return x;\n}\nfn main() -> Int uses [] {\n    return helper(1);\n}\n";
    let frame = |s: &str| format!("Content-Length: {}\r\n\r\n{}", s.len(), s);

    // 将 sample 转义为 JSON 字符串用于 didOpen 报文
    let sample_json = sample.replace('\n', "\\n");
    let mut payload = String::new();
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
    ));
    payload.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///d:/demo.jian","languageId":"jian","version":1,"text":"{sample_json}"}}}}}}"#
    )));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///d:/demo.jian"},"position":{"line":4,"character":13}}}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":3,"method":"shutdown","params":null}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","method":"exit","params":null}"#,
    ));

    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.as_bytes())
        .expect("write lsp frames");
    drop(child.stdin.take());

    let output = child.wait_with_output().expect("wait jian lsp");
    assert!(
        output.status.success(),
        "jian lsp exited with failure: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"jian-lsp\""), "missing initialize response: {stdout}");
    assert!(stdout.contains("\"diagnostics\":[]"), "expected clean diagnostics: {stdout}");
    assert!(
        stdout.contains("\"line\":0"),
        "expected definition jump to line 0 (helper): {stdout}"
    );
}

#[test]
fn duplicate_uses_effect_is_rejected() {
    let src = r#"
fn main() -> Int uses [Console, Console] {
    Console.println("dup");
    return 0;
}
"#;
    let out = jian::check_source("dup_uses.jian", src);
    assert!(out.has_errors());
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_DUP_USES_EFFECT"),
        "expected E_DUP_USES_EFFECT, got: {:?}",
        out.diagnostics
    );
}

#[test]
fn mixing_unguarded_and_guarded_transitions_is_rejected() {
    let src = r#"
state machine Gate {
    initial state Open { v: Int }
    terminal state Closed {}
    event Close { force: Bool }

    on Open + Close -> Closed {}
    on Open + Close when event.force -> Closed {}
}
"#;
    let out = jian::check_source("mixed_guards.jian", src);
    assert!(out.has_errors());
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.code == "E_SM_DUPLICATE_TRANSITION"),
        "expected E_SM_DUPLICATE_TRANSITION, got: {:?}",
        out.diagnostics
    );
}

#[test]
fn negative_bps_literal_compiles_and_executes_with_real_rustc() {
    let src = r#"
fn adjust(px: Price, slip: Bps<-100..=100>) -> Price uses [] {
    return px + px * slip;
}

fn main() -> Int uses [Console] {
    let slip: Bps<-100..=100> = -50;
    let adjusted: Price = adjust(10000_px, slip);
    let expected: Price = 9950_px;
    if adjusted == expected {
        Console.println("negative bps ok");
        return 0;
    }
    return 1;
}
"#;
    let (rust_code, warnings) =
        jian::compile_to_rust_bin("neg_bps.jian", src).expect("neg_bps.jian must compile");
    assert!(warnings.is_empty(), "expected zero warnings: {warnings:?}");

    let tmp_dir = std::env::temp_dir().join(format!("jian_neg_bps_{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let rs_path = tmp_dir.join("neg_bps.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) {
        "neg_bps.exe"
    } else {
        "neg_bps"
    });
    fs::write(&rs_path, rust_code).unwrap();

    let compile = Command::new("rustc")
        .arg("-D")
        .arg("warnings")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("rustc");
    assert!(
        compile.status.success(),
        "neg_bps.rs failed to compile:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe_path).output().expect("run neg_bps");
    assert!(run.status.success());
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(stdout.contains("negative bps ok"), "unexpected stdout: {stdout}");
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn cli_help_and_version_exit_zero() {
    let exe = env!("CARGO_BIN_EXE_jian");

    let ver = Command::new(exe).arg("--version").output().expect("version");
    assert!(ver.status.success());
    let expected_ver = format!("jian {}", env!("CARGO_PKG_VERSION"));
    assert!(
        String::from_utf8_lossy(&ver.stdout).contains(&expected_ver),
        "unexpected version output: {}",
        String::from_utf8_lossy(&ver.stdout)
    );

    let help = Command::new(exe).arg("-h").output().expect("help");
    assert!(help.status.success());
    assert!(
        String::from_utf8_lossy(&help.stderr).contains("jian lsp"),
        "expected lsp in usage: {}",
        String::from_utf8_lossy(&help.stderr)
    );
}

#[test]
fn v020_examples_compile_run_and_bad_cases_hold() {
    let exe = env!("CARGO_BIN_EXE_jian");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. 单文件 v0.2.0 全景示例实跑通过
    let qp = Command::new(exe)
        .args(["run", "examples/quant_pipeline.jian"])
        .current_dir(root)
        .output()
        .expect("run quant_pipeline");
    assert!(
        qp.status.success(),
        "quant_pipeline failed:\n{}",
        String::from_utf8_lossy(&qp.stderr)
    );
    assert!(
        String::from_utf8_lossy(&qp.stdout).contains("quant_pipeline v0.2.0 ok"),
        "stdout: {}",
        String::from_utf8_lossy(&qp.stdout)
    );

    // 2. 多文件冷热隔离工程 `examples/cold_hot_desk` 实跑 + tree + audit 全部通过
    let desk_run = Command::new(exe)
        .args(["run", "examples/cold_hot_desk"])
        .current_dir(root)
        .output()
        .expect("run cold_hot_desk");
    assert!(
        desk_run.status.success(),
        "cold_hot_desk run failed:\n{}",
        String::from_utf8_lossy(&desk_run.stderr)
    );
    assert!(
        String::from_utf8_lossy(&desk_run.stdout).contains("cold_hot_desk v0.2.0 approved"),
        "stdout: {}",
        String::from_utf8_lossy(&desk_run.stdout)
    );
    let desk_audit = Command::new(exe)
        .args(["audit", "examples/cold_hot_desk"])
        .current_dir(root)
        .output()
        .expect("audit cold_hot_desk");
    assert!(desk_audit.status.success());
    let audit_out = String::from_utf8_lossy(&desk_audit.stdout);
    assert!(audit_out.contains("core_state@1.0.0 [layer=state]"), "{audit_out}");
    assert!(audit_out.contains("risk_hotfix@1.0.0 [layer=hotfix]"), "{audit_out}");

    // 3. 新增反例精准命中预期诊断码
    let hotfix_bad = Command::new(exe)
        .args(["check", "--format", "json", "examples/bad_cases/hotfix_violation.jian"])
        .current_dir(root)
        .output()
        .expect("check hotfix_violation");
    assert!(!hotfix_bad.status.success());
    let hb_out = String::from_utf8_lossy(&hotfix_bad.stdout);
    assert!(hb_out.contains("E_HOTFIX_STATEFUL"), "{hb_out}");
    assert!(hb_out.contains("E_HOTFIX_FORBIDDEN_EFFECT"), "{hb_out}");

    let mv_bad = Command::new(exe)
        .args(["check", "--format", "json", "examples/bad_cases/move_and_view_bug.jian"])
        .current_dir(root)
        .output()
        .expect("check move_and_view_bug");
    assert!(!mv_bad.status.success());
    let mv_out = String::from_utf8_lossy(&mv_bad.stdout);
    assert!(mv_out.contains("E_USE_AFTER_MOVE"), "{mv_out}");
    assert!(mv_out.contains("E_STATE_VIEW_IMMUTABLE"), "{mv_out}");
}
