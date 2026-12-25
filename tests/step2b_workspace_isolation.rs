//! Step 2B T1 测试套件：四 Crate Workspace 边界、依赖隔离、`#![forbid(unsafe_code)]` 与多语言审计。

use jian_vm::i18n::{Locale, MessageCatalog};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::vm::{CaptureHost, Vm, VmConfig};
use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for ent in fs::read_dir(dir).unwrap() {
        let p = ent.unwrap().path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// 剥离行注释与普通字符串字面量，再按 Rust 标识符边界检测独立 `unsafe` 关键字。
fn line_contains_unsafe_keyword(line: &str) -> bool {
    let mut code = String::with_capacity(line.len());
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    let mut in_str = false;
    while i < chars.len() {
        let c = chars[i];
        if in_str {
            if c == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            break;
        }
        if c == '"' {
            in_str = true;
            code.push(' ');
            i += 1;
            continue;
        }
        code.push(c);
        i += 1;
    }
    code.split(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
        .any(|tok| tok == "unsafe")
}

fn parse_deps_lines(cargo_toml: &str) -> Vec<String> {
    let Some(pos) = cargo_toml.find("[dependencies]") else {
        return Vec::new();
    };
    let after = &cargo_toml[pos + "[dependencies]".len()..];
    let mut out = Vec::new();
    for line in after.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            break;
        }
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        out.push(t.to_string());
    }
    out
}

#[test]
fn t1_01_workspace_dependency_isolation() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. crates/jian-vm 必须绝对零依赖
    let vm_deps = parse_deps_lines(&fs::read_to_string(root.join("crates/jian-vm/Cargo.toml")).unwrap());
    assert!(vm_deps.is_empty(), "jian-vm must have 0 deps, got: {vm_deps:?}");

    // 2. crates/jian-core 仅允许依赖 ../jian-vm
    let core_deps =
        parse_deps_lines(&fs::read_to_string(root.join("crates/jian-core/Cargo.toml")).unwrap());
    assert_eq!(core_deps.len(), 1, "jian-core deps: {core_deps:?}");
    assert!(
        core_deps[0].starts_with("jian-vm") && core_deps[0].contains("path = \"../jian-vm\""),
        "jian-core must only depend on ../jian-vm: {:?}",
        core_deps
    );

    // 3. 根包 Cargo.toml 仅允许依赖本仓 crates/* path Crate
    let root_deps = parse_deps_lines(&fs::read_to_string(root.join("Cargo.toml")).unwrap());
    assert!(!root_deps.is_empty());
    for d in &root_deps {
        assert!(
            d.contains("path = \"crates/"),
            "root package must only depend on local workspace crates: {d}"
        );
    }
}

#[test]
fn t1_02_safe_crates_forbid_unsafe_code() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for entry in [
        "src/lib.rs",
        "src/main.rs",
        "crates/jian-vm/src/lib.rs",
        "crates/jian-core/src/lib.rs",
    ] {
        let txt = fs::read_to_string(root.join(entry)).unwrap();
        assert!(
            txt.contains("#![forbid(unsafe_code)]"),
            "{entry} must declare #![forbid(unsafe_code)]"
        );
    }

    for dir in ["src", "crates/jian-vm/src", "crates/jian-core/src"] {
        let mut files = Vec::new();
        collect_rs_files(&root.join(dir), &mut files);
        assert!(!files.is_empty());
        for p in files {
            let txt = fs::read_to_string(&p).unwrap();
            for (idx, line) in txt.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("//") || t.starts_with("#![forbid(unsafe_code)]") {
                    continue;
                }
                assert!(
                    !line_contains_unsafe_keyword(t),
                    "forbidden unsafe keyword at {}:{}: {t}",
                    p.display(),
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn t1_03_jian_jit_unsafe_audit_guardrails() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let jit_lib = fs::read_to_string(root.join("crates/jian-jit/src/lib.rs")).unwrap();
    assert!(
        jit_lib.contains("#![deny(unsafe_op_in_unsafe_fn)]"),
        "jian-jit must enforce #![deny(unsafe_op_in_unsafe_fn)]"
    );

    // 递归扫描 crates/jian-jit/src 内所有 unsafe { 块必须有紧邻前序 // SAFETY: 审计注释
    let mut files = Vec::new();
    collect_rs_files(&root.join("crates/jian-jit/src"), &mut files);
    assert!(!files.is_empty());
    for p in files {
        let lines: Vec<String> = fs::read_to_string(&p)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        for (i, line) in lines.iter().enumerate() {
            let t = line.trim();
            if t.starts_with("//") {
                continue;
            }
            if t.contains("unsafe {") {
                let start = i.saturating_sub(4);
                let has_safety = lines[start..i].iter().any(|l| l.contains("// SAFETY:"));
                assert!(
                    has_safety,
                    "unsafe block at {}:{} missing // SAFETY: comment",
                    p.display(),
                    i + 1
                );
            }
        }
    }
}

#[test]
fn t1_04_bilingual_catalog_parity_and_jian_vm_embed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let zh = MessageCatalog::parse_str(&fs::read_to_string(root.join("locales/zh.messages")).unwrap());
    let en = MessageCatalog::parse_str(&fs::read_to_string(root.join("locales/en.messages")).unwrap());
    assert_eq!(zh.len(), en.len());
    for k in zh.keys() {
        assert!(en.contains_key(k), "missing key in en.messages: {k}");
    }

    // 校验 Step 2B 全部 20 个新增诊断码与 3 个 UI 模板键均在双语目录中成对登记，且英文零中文泄露
    let en_builtin = MessageCatalog::builtin(Locale::En);
    let step2b_keys = [
        "E_ASYNC_IN_STATE_MODULE.msg",
        "E_AWAIT_IN_SYNC_FN.msg",
        "E_ASYNC_CALL_MUST_AWAIT.msg",
        "E_AWAIT_NON_ASYNC.msg",
        "E_ASYNC_FORBIDDEN_SLEEP.msg",
        "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
        "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
        "E_WITH_MISSING_METHOD.msg",
        "E_WITH_UNKNOWN_METHOD.msg",
        "E_WITH_SIG_MISMATCH.msg",
        "E_WITH_CAPTURE_FORBIDDEN.msg",
        "E_RUST_BACKEND_UNSUPPORTED.msg",
        "E_JBC_ASYNC_VIOLATION.msg",
        "E_JBC_HANDLER_BALANCE.msg",
        "E_VM_CORO_POOL_EXHAUSTED.msg",
        "E_VM_INVALID_CORO_HANDLE.msg",
        "E_WAL_BAD_FORMAT.msg",
        "E_WAL_MISMATCH.msg",
        "E_WAL_TRUNCATED.msg",
        "E_EXE_PACK_INVALID.msg",
        "ui.err_wal_conflict",
        "ui.err_build_missing_exe_flag",
        "ui.err_jit_feature_disabled",
    ];
    for key in step2b_keys {
        assert!(zh.contains_key(key), "missing key in zh.messages: {key}");
        assert!(en.contains_key(key), "missing key in en.messages: {key}");
        let rendered = en_builtin.render(key, &[]);
        assert!(
            !rendered.contains("<missing-i18n-key"),
            "missing embedded en key: {key}"
        );
        assert!(
            !rendered.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
            "en message leaked CJK for {key}: {rendered}"
        );
    }

    // 全量扫描 en.messages 中所有诊断与错误模板，确保零中文泄露
    for key in en.keys() {
        if key.starts_with("E_") || key.starts_with("W_") || key.starts_with("ui.err_") {
            let rendered = en_builtin.render(key, &[]);
            assert!(
                !rendered.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
                "en catalog leaked CJK for {key}: {rendered}"
            );
        }
    }

    // 默认构建（未启用 jit 特性）传 `--backend jit` 时必须输出本地化 `ui.err_jit_feature_disabled` 并退出码 2
    #[cfg(not(feature = "jit"))]
    {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
            .arg("run")
            .arg("--backend")
            .arg("jit")
            .arg("--lang")
            .arg("en")
            .arg(root.join("examples/hello.jian"))
            .output()
            .expect("run jian --backend jit");
        assert_eq!(out.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("--features jit"),
            "expected ui.err_jit_feature_disabled, got: {stderr}"
        );
    }
}

#[test]
fn t1_05_jian_vm_standalone_and_export_abi_hash_sensitivity() {
    // 1. 仅由前端编出字节流后，验证 jian_vm 独立校验并执行（不耦合前端 AST）
    let (bytes, _) = jian::compile_to_jbc(
        "standalone.jian",
        "fn main() -> I64 uses [Console] { let _: I64 = Console.println(\"vm_only_ok\"); return 42; }\n",
    )
    .unwrap();
    let verified = verify_jbc_bytes("standalone.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let code = vm.run_main(&mut host).unwrap();
    assert_eq!(code, 42);
    assert_eq!(host.stdout.trim(), "vm_only_ok");

    // 2. export_abi_hash 对 pub fn <-> pub async fn 切换敏感
    let (sync_jbc, _) = jian::compile_to_jbc(
        "abi_sync.jian",
        "pub fn work(x: I64) -> I64 uses [] { return x + 1; }\n",
    )
    .unwrap();
    let (async_jbc, _) = jian::compile_to_jbc(
        "abi_async.jian",
        "pub async fn work(x: I64) -> I64 uses [] { return x + 1; }\n",
    )
    .unwrap();
    let m_sync = verify_jbc_bytes("abi_sync.jbc", &sync_jbc).unwrap();
    let m_async = verify_jbc_bytes("abi_async.jbc", &async_jbc).unwrap();
    assert_ne!(
        m_sync.module().export_abi_hash,
        m_async.module().export_abi_hash,
        "export_abi_hash must change when pub fn toggles async"
    );

    // 3. export_abi_hash 对 pub effect 方法同步/异步与签名变更敏感
    let (eff_sync, _) = jian::compile_to_jbc(
        "eff_sync.jian",
        "pub effect Io { fn read(id: U64) -> Str; }\n",
    )
    .unwrap();
    let (eff_async, _) = jian::compile_to_jbc(
        "eff_async.jian",
        "pub effect Io { async fn read(id: U64) -> Str; }\n",
    )
    .unwrap();
    let me_sync = verify_jbc_bytes("eff_sync.jbc", &eff_sync).unwrap();
    let me_async = verify_jbc_bytes("eff_async.jbc", &eff_async).unwrap();
    assert_ne!(
        me_sync.module().export_abi_hash,
        me_async.module().export_abi_hash,
        "export_abi_hash must change when pub effect method toggles async"
    );
}

#[test]
fn t1_06_existing_examples_zero_conflict_and_rust_backend_guard() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // 1. 既有 examples/futures_order.jian（自定义 effect Clock）零冲突编译与校验
    let futures_src = fs::read_to_string(root.join("examples/futures_order.jian")).unwrap();
    let (jbc, _) = jian::compile_to_jbc("examples/futures_order.jian", &futures_src).unwrap();
    let _ = verify_jbc_bytes("futures_order.jbc", &jbc).unwrap();

    // 2. --emit rust 对 async fn / await / with 返回 E_RUST_BACKEND_UNSUPPORTED
    let async_src = r#"
effect Io {
    async fn fetch(id: I64) -> I64;
}
async fn run(x: I64) -> I64 uses [Io] {
    let v: I64 = await Io.fetch(x);
    return v;
}
"#;
    let err_async = jian::compile_to_rust("a.jian", async_src).unwrap_err();
    assert!(
        err_async.iter().any(|d| d.code == "E_RUST_BACKEND_UNSUPPORTED"),
        "expected E_RUST_BACKEND_UNSUPPORTED for async, got: {err_async:?}"
    );

    let with_src = r#"
effect Clock {
    fn now() -> I64;
}
fn run() -> I64 uses [Clock] {
    let x: I64 = with Clock {
        fn now() -> I64 { return 7; }
    } in {
        Clock.now()
    };
    return x;
}
"#;
    let err_with = jian::compile_to_rust("w.jian", with_src).unwrap_err();
    assert!(
        err_with.iter().any(|d| d.code == "E_RUST_BACKEND_UNSUPPORTED"),
        "expected E_RUST_BACKEND_UNSUPPORTED for with, got: {err_with:?}"
    );
}
