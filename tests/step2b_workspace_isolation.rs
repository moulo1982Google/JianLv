//! Step 2B T1 测试套件：四 Crate Workspace 边界、依赖隔离、`#![forbid(unsafe_code)]` 与多语言审计。

use jian_vm::i18n::{Locale, MessageCatalog};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::vm::{CaptureHost, Vm, VmConfig};
use std::fs;
use std::path::Path;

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
        for ent in fs::read_dir(root.join(dir)).unwrap() {
            let p = ent.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let txt = fs::read_to_string(&p).unwrap();
            for (idx, line) in txt.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("//") || t.starts_with("#![forbid(unsafe_code)]") {
                    continue;
                }
                assert!(
                    !t.starts_with("unsafe ") && !t.contains(" unsafe {"),
                    "forbidden unsafe block at {}:{}: {t}",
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

    // 扫描 crates/jian-jit/src 内所有 unsafe { 块必须有紧邻前序 // SAFETY: 审计注释
    for ent in fs::read_dir(root.join("crates/jian-jit/src")).unwrap() {
        let p = ent.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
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
    // 校验 jian-vm 内嵌双语目录正常工作且英文不含中文
    let en_builtin = MessageCatalog::builtin(Locale::En);
    let rendered = en_builtin.render("E_JBC_BAD_MAGIC.msg", &[]);
    assert!(!rendered.contains("<missing-i18n-key"));
    assert!(
        !rendered.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
        "en message leaked CJK: {rendered}"
    );
}

#[test]
fn t1_05_jian_vm_standalone_execution_without_frontend() {
    // 仅由前端编出字节流后，验证 jian_vm 独立校验并执行（不耦合前端 AST）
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
}
