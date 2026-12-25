//! Step 1B T5 核心测试套件（7 组）：多文件 CLI、虚拟工作区、跨文件 LSP、双语键一致、零 unsafe 与多包同名符号 Codegen 无碰撞。

use jian::i18n::{Locale, MessageCatalog};
use jian::lsp::LspServer;
use jian::pkg::normalize_display_path;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_t5_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(p, content).expect("write file");
}

fn jian_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jian")
}

fn frame(json: &str) -> String {
    format!("Content-Length: {}\r\n\r\n{}", json.len(), json)
}

fn file_uri(p: &Path) -> String {
    let norm = normalize_display_path(p);
    if norm.starts_with('/') {
        format!("file://{norm}")
    } else {
        format!("file:///{norm}")
    }
}

#[test]
fn t5_01_cli_check_compile_run_on_project_dir_and_manifest_with_json_en() {
    let root = fresh_dir("cli_proj");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    write_file(
        &root,
        "src/math.jian",
        "pub fn answer() -> I64 uses [] { return 42; }\n",
    );
    write_file(
        &root,
        "src/main.jian",
        "import pkg::math::answer;\nfn main() -> Int uses [Console] {\n    if answer() == 42 {\n        Console.println(\"CLI_OK\");\n        return 0;\n    }\n    return 1;\n}\n",
    );

    // 1. jian check <dir> --format json --lang en
    let chk = Command::new(jian_bin())
        .args(["check", "--format", "json", "--lang", "en"])
        .arg(&root)
        .output()
        .expect("jian check");
    assert!(chk.status.success(), "stderr: {}", String::from_utf8_lossy(&chk.stderr));
    let stdout = String::from_utf8_lossy(&chk.stdout);
    assert!(
        stdout.contains("\"ok\":true") && stdout.contains("\"diagnostics\":[]"),
        "expected empty json diagnostics: {stdout}"
    );

    // 2. jian compile <Jian.toml> -o <out.rs>
    let out_rs = root.join("gen.rs");
    let cmp = Command::new(jian_bin())
        .args(["compile"])
        .arg(root.join("Jian.toml"))
        .arg("-o")
        .arg(&out_rs)
        .output()
        .expect("jian compile");
    assert!(cmp.status.success(), "stderr: {}", String::from_utf8_lossy(&cmp.stderr));
    assert!(out_rs.is_file());

    // 3. jian run <dir>
    let run = Command::new(jian_bin())
        .args(["run"])
        .arg(&root)
        .output()
        .expect("jian run");
    assert!(run.status.success(), "stderr: {}", String::from_utf8_lossy(&run.stderr));
    assert!(String::from_utf8_lossy(&run.stdout).contains("CLI_OK"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_02_workspace_state_hotfix_app_three_tier_e2e() {
    let root = fresh_dir("ws_three_tier");
    write_file(
        &root,
        "Jian.toml",
        "[workspace]\nmembers = [\"core_state\", \"strategy_hotfix\", \"runner\"]\n",
    );
    write_file(
        &root,
        "core_state/Jian.toml",
        "[package]\nname = \"core_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    );
    write_file(
        &root,
        "core_state/src/lib.jian",
        r#"state module;
pub state machine Trade {
    initial state Ready { px: Price }
    terminal state Executed { px: Price }
    event Fire { exec_px: Price }
    on Ready + Fire -> Executed { px: event.exec_px }
}
pub state Desk {
    pub limit: Price,
    pub trade: Trade,
}
"#,
    );
    write_file(
        &root,
        "strategy_hotfix/Jian.toml",
        "[package]\nname = \"strategy_hotfix\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "strategy_hotfix/src/lib.jian",
        r#"hotfix module;
import core_state::{ Desk, Trade };

pub fn next_event(d: StateView<Desk>) -> Trade::Event reads [Desk] uses [] {
    return Trade::Event::Fire { exec_px: d.limit };
}
"#,
    );
    write_file(
        &root,
        "runner/Jian.toml",
        "[package]\nname = \"runner\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\nstrategy_hotfix = { path = \"../strategy_hotfix\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "runner/src/main.jian",
        r#"import core_state::{ Desk, Trade };
import strategy_hotfix::next_event;

fn main() -> Int reads [Desk] uses [Console] {
    let desk: Desk = Desk {
        limit: 3500.50_px,
        trade: Trade::Ready { px: 3500.00_px },
    };
    let ev: Trade::Event = next_event(desk.as_view());
    let done: Bool = match desk {
        Desk { trade, .. } => match trade.step(ev) {
            Result::Ok(t2) => t2.is_terminal(),
            Result::Err(_) => false,
        },
    };
    if done {
        Console.println("WS_3TIER_OK");
        return 0;
    }
    return 1;
}
"#,
    );

    let run = Command::new(jian_bin())
        .args(["run"])
        .arg(&root)
        .output()
        .expect("jian run ws");
    assert!(
        run.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("WS_3TIER_OK"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_03_lsp_cross_module_diagnostics_in_project() {
    let root = fresh_dir("lsp_diag");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    write_file(
        &root,
        "src/secret.jian",
        "fn hidden() -> I64 uses [] { return 1; }\npub fn open_fn() -> I64 uses [] { return 2; }\n",
    );
    let main_path = root.join("src/main.jian");
    let main_src = "import pkg::secret::hidden;\nfn main() -> Int uses [] { return hidden(); }\n";
    fs::write(&main_path, main_src).unwrap();
    let main_uri = file_uri(&main_path);

    let cat = MessageCatalog::builtin(Locale::Zh);
    let mut server = LspServer::new(&cat, Locale::Zh);
    let mut input = String::new();
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#));
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{main_uri}","languageId":"jian","version":1,"text":"import pkg::secret::hidden;\nfn main() -> Int uses [] {{ return hidden(); }}\n"}}}}}}"#
    )));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":2,"method":"shutdown","params":null}"#));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#));

    let mut cursor = io::Cursor::new(input.into_bytes());
    let mut out_bytes = Vec::new();
    assert_eq!(server.serve(&mut cursor, &mut out_bytes).unwrap(), 0);
    let out = String::from_utf8(out_bytes).unwrap();
    assert!(
        out.contains("E_VISIBILITY_ITEM"),
        "expected cross-module E_VISIBILITY_ITEM in LSP diagnostics: {out}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_04_lsp_cross_file_definition_and_visibility_filtered_completion() {
    let root = fresh_dir("lsp_def_comp");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    let math_path = root.join("src/math.jian");
    write_file(
        &root,
        "src/math.jian",
        "fn priv_helper() -> I64 uses [] { return 1; }\npub fn pub_add(a: I64, b: I64) -> I64 uses [] { return a + b; }\n",
    );
    let main_path = root.join("src/main.jian");
    let main_src = "import pkg::math as m;\nfn main() -> Int uses [] {\n    let x: I64 = m::pub_add(1, 2);\n    let y: I64 = m::\n    return x;\n}\n";
    fs::write(&main_path, main_src).unwrap();
    let main_uri = file_uri(&main_path);
    let math_uri = file_uri(&math_path);

    let cat = MessageCatalog::builtin(Locale::En);
    let mut server = LspServer::new(&cat, Locale::En);
    let mut input = String::new();
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#));
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{main_uri}","languageId":"jian","version":1,"text":"import pkg::math as m;\nfn main() -> Int uses [] {{\n    let x: I64 = m::pub_add(1, 2);\n    let y: I64 = m::\n    return x;\n}}\n"}}}}}}"#
    )));
    // 1. 光标落在第 2 行 `m::pub_add` -> 跨文件跳转到 src/math.jian 第 1 行 (0-indexed)
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{main_uri}"}},"position":{{"line":2,"character":21}}}}}}"#
    )));
    // 2. 光标落在第 3 行 `m::` -> 仅补全 `pub_add`，严禁泄露 `priv_helper`
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{main_uri}"}},"position":{{"line":3,"character":20}}}}}}"#
    )));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":4,"method":"shutdown","params":null}"#));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#));

    let mut cursor = io::Cursor::new(input.into_bytes());
    let mut out_bytes = Vec::new();
    assert_eq!(server.serve(&mut cursor, &mut out_bytes).unwrap(), 0);
    let out = String::from_utf8(out_bytes).unwrap();
    assert!(
        out.contains(&math_uri),
        "expected cross-file definition URI {math_uri} in output: {out}"
    );
    assert!(
        out.contains("\"label\":\"pub_add\""),
        "expected pub_add completion: {out}"
    );
    assert!(
        !out.contains("priv_helper"),
        "private symbol leaked into completion: {out}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_05_i18n_parity_and_zero_unsafe_across_all_compiler_sources() {
    let zh_raw =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("locales/zh.messages"))
            .expect("read zh.messages");
    let en_raw =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("locales/en.messages"))
            .expect("read en.messages");
    let zh = MessageCatalog::parse_str(&zh_raw);
    let en = MessageCatalog::parse_str(&en_raw);
    assert_eq!(zh.len(), en.len());
    for k in zh.keys() {
        assert!(en.contains_key(k), "missing en key {k}");
    }

    // 静态扫描纯安全 Crate（根 src/、crates/jian-vm/src、crates/jian-core/src）严禁出现 `unsafe ` 代码块
    let root_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel_dir in ["src", "crates/jian-vm/src", "crates/jian-core/src"] {
        let src_dir = root_dir.join(rel_dir);
        for entry in fs::read_dir(&src_dir).expect("read src") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let text = fs::read_to_string(&path).unwrap();
            for (idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") || trimmed.starts_with("#![forbid(unsafe_code)]") {
                    continue;
                }
                assert!(
                    !trimmed.starts_with("unsafe ") && !trimmed.contains(" unsafe {"),
                    "forbidden unsafe block at {}:{}: {trimmed}",
                    path.display(),
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn t5_06_step1b_zero_external_cargo_deps_and_forbid_unsafe_preserved() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let vm_toml = fs::read_to_string(root.join("crates/jian-vm/Cargo.toml")).unwrap();
    let vm_deps = vm_toml.split("[dependencies]").nth(1).unwrap_or("").trim();
    assert!(vm_deps.is_empty(), "jian-vm must have zero deps: {vm_deps}");

    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let deps_pos = cargo_toml.find("[dependencies]").expect("[dependencies]");
    let after = &cargo_toml[deps_pos + "[dependencies]".len()..];
    for line in after.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            break;
        }
        assert!(
            t.is_empty() || t.starts_with('#') || t.contains("path = \"crates/"),
            "unexpected external dependency in root Cargo.toml: {t}"
        );
    }
    for rel in [
        "src/lib.rs",
        "src/main.rs",
        "crates/jian-vm/src/lib.rs",
        "crates/jian-core/src/lib.rs",
    ] {
        let lib_rs = fs::read_to_string(root.join(rel)).unwrap();
        assert!(lib_rs.contains("#![forbid(unsafe_code)]"), "missing forbid(unsafe_code) in {rel}");
    }
}

#[test]
fn t5_07_virtual_workspace_target_selection_and_multi_pkg_same_symbol_codegen_e2e() {
    let root = fresh_dir("virt_ws_collision");
    write_file(
        &root,
        "Jian.toml",
        "[workspace]\nmembers = [\"pkg_a\", \"pkg_b\", \"app1\", \"app2\"]\n",
    );

    // 两个依赖包均声明完全同名的 Order / Flow / FlowState / Tick / Audit 与非入口 main()
    for (pname, factor) in [("pkg_a", 10), ("pkg_b", 32)] {
        write_file(
            &root,
            &format!("{pname}/Jian.toml"),
            &format!("[package]\nname = \"{pname}\"\nversion = \"1.0.0\"\nkind = \"lib\"\n"),
        );
        write_file(
            &root,
            &format!("{pname}/src/lib.jian"),
            &format!(
                r#"pub unit Tick = Fixed<scale = 2> suffix tk;
pub struct Order {{ pub qty: I64 }}
pub struct FlowState {{ pub code: I64 }}
pub state machine Flow {{
    initial state Init {{ v: I64 }}
    terminal state Done {{ v: I64 }}
    event Go {{}}
    on Init + Go -> Done {{ v: state.v }}
}}
pub effect Audit {{ fn mark(x: I64) -> I64; }}
pub fn main() -> I64 uses [] {{ return {factor}; }}
pub fn run_flow() -> I64 uses [] {{
    let f: Flow = Flow::Init {{ v: {factor} }};
    let fs: FlowState = FlowState {{ code: 1 }};
    let o: Order = Order {{ qty: 1 }};
    let t: Tick = 1.00_tk;
    return match f.step(Flow::Event::Go {{}}) {{
        Result::Ok(Flow::Done {{ v }}) => v + fs.code - o.qty + t.raw() - 100,
        _ => 0,
    }};
}}
"#
            ),
        );
    }

    write_file(
        &root,
        "app1/Jian.toml",
        "[package]\nname = \"app1\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\npkg_a = { path = \"../pkg_a\", version = \"^1.0.0\" }\npkg_b = { path = \"../pkg_b\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app1/src/main.jian",
        r#"import pkg_a as a;
import pkg_b as b;

fn main() -> Int uses [Console] {
    let total: I64 = a::run_flow() + b::run_flow();
    if total == 42 && a::main() + b::main() == 42 {
        Console.println("APP1_OK");
        return 0;
    }
    return 1;
}
"#,
    );

    write_file(
        &root,
        "app2/Jian.toml",
        "[package]\nname = \"app2\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    write_file(
        &root,
        "app2/src/main.jian",
        "fn main() -> Int uses [Console] { Console.println(\"APP2_OK\"); return 0; }\n",
    );

    // 1. 纯虚拟工作区执行 check / lock / tree / audit 全部成功
    for sub in ["check", "lock", "tree", "audit"] {
        let st = Command::new(jian_bin())
            .arg(sub)
            .arg(&root)
            .output()
            .expect(sub);
        assert!(
            st.status.success(),
            "jian {sub} failed:\n{}",
            String::from_utf8_lossy(&st.stderr)
        );
    }

    // 2. 多 app 不带 -p 时 `run` 与 `compile` 均报 E_WORKSPACE_AMBIGUOUS_TARGET
    for sub in ["run", "compile"] {
        let ambig = Command::new(jian_bin())
            .args([sub, "--format", "json"])
            .arg(&root)
            .output()
            .expect("jian ambig");
        assert!(!ambig.status.success(), "expected failure for jian {sub}");
        let ambig_out = format!(
            "{}{}",
            String::from_utf8_lossy(&ambig.stdout),
            String::from_utf8_lossy(&ambig.stderr)
        );
        assert!(
            ambig_out.contains("E_WORKSPACE_AMBIGUOUS_TARGET"),
            "expected E_WORKSPACE_AMBIGUOUS_TARGET for jian {sub}: {ambig_out}"
        );
    }

    // 2b. 仅含 lib 的纯虚拟工作区不带 -p 执行 `compile` 报 E_NO_MAIN
    let lib_ws = fresh_dir("virt_ws_no_app");
    write_file(&lib_ws, "Jian.toml", "[workspace]\nmembers = [\"lib1\"]\n");
    write_file(&lib_ws, "lib1/Jian.toml", "[package]\nname = \"lib1\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&lib_ws, "lib1/src/lib.jian", "pub fn ok() -> I64 uses [] { return 1; }\n");
    let no_main = Command::new(jian_bin())
        .args(["compile", "--format", "json"])
        .arg(&lib_ws)
        .output()
        .expect("jian compile no app");
    assert!(!no_main.status.success());
    let no_main_out = format!(
        "{}{}",
        String::from_utf8_lossy(&no_main.stdout),
        String::from_utf8_lossy(&no_main.stderr)
    );
    assert!(
        no_main_out.contains("E_NO_MAIN"),
        "expected E_NO_MAIN: {no_main_out}"
    );
    let _ = fs::remove_dir_all(&lib_ws);

    // 3. 传 -p app1 精准编译并实跑通过（验证多包同名符号零碰撞 Codegen！）
    let run1 = Command::new(jian_bin())
        .args(["run", "-p", "app1"])
        .arg(&root)
        .output()
        .expect("jian run -p app1");
    assert!(
        run1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    assert!(String::from_utf8_lossy(&run1.stdout).contains("APP1_OK"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_08_cli_localized_lock_vendor_and_lsp_sm_imported_cross_file_refresh() {
    let root = fresh_dir("cli_lsp_minor_reg");
    write_file(&root, "dep/Jian.toml", "[package]\nname = \"dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "dep/src/lib.jian", "pub fn val() -> I64 uses [] { return 7; }\n");
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ndep = { path = \"../dep\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/helper.jian",
        "pub fn help_fn() -> I64 uses [] { return 1; }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import dep::val;\nimport pkg::helper as h;\nstate machine Ord {\n    initial state Open {}\n    terminal state Closed {}\n    event Close {}\n    on Open + Close -> Closed {}\n}\nfn main() -> Int uses [] {\n    let _a: I64 = val() + h::help_fn();\n    return 0;\n}\n",
    );

    // 1. m-01: lock 与 vendor 命令走 i18n 配置表
    let lock_zh = Command::new(jian_bin())
        .args(["lock", "--lang", "zh"])
        .arg(root.join("app"))
        .output()
        .expect("lock zh");
    assert!(lock_zh.status.success());
    assert!(
        String::from_utf8_lossy(&lock_zh.stdout).contains("已生成确定性锁文件"),
        "{}",
        String::from_utf8_lossy(&lock_zh.stdout)
    );
    let vendor_zh = Command::new(jian_bin())
        .args(["vendor", "--lang", "zh"])
        .arg(root.join("app"))
        .output()
        .expect("vendor zh");
    assert!(vendor_zh.status.success());
    assert!(
        String::from_utf8_lossy(&vendor_zh.stdout).contains("已离线打包外部依赖至"),
        "{}",
        String::from_utf8_lossy(&vendor_zh.stdout)
    );

    // 2. m-02: LSP 支持 state machine `Ord::` 补全、顶层已导入项补全、及修改被导入模块后联动刷新已打开调用方诊断
    let main_uri = file_uri(&root.join("app/src/main.jian"));
    let helper_uri = file_uri(&root.join("app/src/helper.jian"));
    let cat = MessageCatalog::builtin(Locale::En);
    let mut server = LspServer::new(&cat, Locale::En);
    let main_text = "import dep::val;\nimport pkg::helper as h;\nstate machine Ord {\n    initial state Open {}\n    terminal state Closed {}\n    event Close {}\n    on Open + Close -> Closed {}\n}\nfn main() -> Int uses [] {\n    let _a: I64 = val() + h::help_fn();\n    let _b: Ord = Ord::\n    return 0;\n}\n";
    let mut input = String::new();
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#));
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{main_uri}","languageId":"jian","version":1,"text":{}}}}}}}"#,
        serde_json_escape(main_text)
    )));
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{helper_uri}","languageId":"jian","version":1,"text":"pub fn help_fn() -> I64 uses [] {{ return 1; }}\n"}}}}}}"#
    )));
    // Ord:: 成员补全（第 10 行，0-indexed）
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{main_uri}"}},"position":{{"line":10,"character":23}}}}}}"#
    )));
    // 顶层补全（第 11 行行首）应包含导入的 `h` 与 `val`
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{main_uri}"}},"position":{{"line":11,"character":4}}}}}}"#
    )));
    // 将 main.jian 恢复为语法完整后，修改 helper.jian 将 pub fn help_fn 改为私有 -> 联动触发 main.jian 推送 E_VISIBILITY_ITEM 诊断
    let main_valid = "import dep::val;\nimport pkg::helper as h;\nstate machine Ord {\n    initial state Open {}\n    terminal state Closed {}\n    event Close {}\n    on Open + Close -> Closed {}\n}\nfn main() -> Int uses [] {\n    let _a: I64 = val() + h::help_fn();\n    return 0;\n}\n";
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{main_uri}","version":2}},"contentChanges":[{{"text":{}}}]}}}}"#,
        serde_json_escape(main_valid)
    )));
    input.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"{helper_uri}","version":2}},"contentChanges":[{{"text":"fn help_fn() -> I64 uses [] {{ return 1; }}\n"}}]}}}}"#
    )));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","id":4,"method":"shutdown","params":null}"#));
    input.push_str(&frame(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#));

    let mut cursor = io::Cursor::new(input.into_bytes());
    let mut out_bytes = Vec::new();
    assert_eq!(server.serve(&mut cursor, &mut out_bytes).unwrap(), 0);
    let out = String::from_utf8(out_bytes).unwrap();
    assert!(out.contains("\"label\":\"Open\""), "missing SM initial state completion: {out}");
    assert!(out.contains("\"label\":\"Event\""), "missing SM Event completion: {out}");
    assert!(out.contains("\"label\":\"Error\""), "missing SM Error completion: {out}");
    assert!(out.contains("\"label\":\"h\""), "missing imported mod alias completion: {out}");
    assert!(out.contains("\"label\":\"val\""), "missing imported sym completion: {out}");
    assert!(
        out.contains("E_VISIBILITY_ITEM"),
        "modifying imported helper did not refresh open main.jian diagnostics: {out}"
    );

    // 3. m-04: 枚举元组变体写 pub 报 E_PARSE_INVALID_VISIBILITY
    let enum_out = jian::check_source("bad_tuple_pub.jian", "enum E { A(pub I32) }\n");
    assert!(
        enum_out.diagnostics.iter().any(|d| d.code == "E_PARSE_INVALID_VISIBILITY"),
        "expected E_PARSE_INVALID_VISIBILITY, got {:?}",
        enum_out.diagnostics
    );

    let _ = fs::remove_dir_all(&root);
}

fn serde_json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
