//! 简律 (Jian) L1 `tests/ui/` 跨平台双语黄金快照回归框架。
//!
//! 规范：
//! - `tests/ui/pass/*.jian`（>= 10 例）：零错误检查通过且可编译为安全 Rust；
//! - `tests/ui/fail/*.jian`（>= 40 例）：与 `.zh.stderr` / `.en.stderr` 双语快照逐字节比对；
//! - `tests/ui/projects/<case>/`（>= 15 例）：工程级多模块/多包检查，与 `expected.zh.stderr` / `expected.en.stderr` 逐字节比对；
//! - 跨平台路径归一化：剥离 Windows `\\?\` UNC 前缀、统一 `/` 分隔符、大小写不敏感替换根目录为 `<UI_ROOT>`、统一 `\n` 换行；
//! - 设置环境变量 `BLESS_UI=1` 可刷新黄金快照。

use jian::diag::Diagnostic;
use jian::i18n::{Locale, MessageCatalog};
use jian::pkg::{normalize_display_path, select_target_app, ResolveOptions};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn ui_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("ui")
}

/// 跨平台路径与换行归一化（Windows UNC + 盘符大小写无关 + `/` 统一 + LF）。
fn normalize_snapshot_text(raw: &str, root: &Path) -> String {
    let root_norm = normalize_display_path(root);
    let root_lower = root_norm.to_ascii_lowercase();
    let unified = raw
        .replace("\r\n", "\n")
        .replace(r"\\?\", "")
        .replace("//?/", "")
        .replace('\\', "/");

    // 大小写不敏感替换所有 `<root>` 出现为 `<UI_ROOT>`
    let lower = unified.to_ascii_lowercase();
    let mut out = String::with_capacity(unified.len());
    let mut cursor = 0usize;
    while let Some(pos) = lower[cursor..].find(&root_lower) {
        let abs_pos = cursor + pos;
        out.push_str(&unified[cursor..abs_pos]);
        out.push_str("<UI_ROOT>");
        cursor = abs_pos + root_norm.len();
    }
    out.push_str(&unified[cursor..]);
    out
}

fn render_diags(diags: &[Diagnostic], locale: Locale, root: &Path) -> String {
    let cat = MessageCatalog::builtin(locale);
    let mut lines = Vec::with_capacity(diags.len());
    for d in diags {
        lines.push(d.format_text(&cat));
    }
    let joined = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    normalize_snapshot_text(&joined, root)
}

fn check_or_bless(expected_path: &Path, actual: &str, bless: bool, label: &str) {
    if bless {
        fs::write(expected_path, actual)
            .unwrap_or_else(|e| panic!("failed to bless {}: {e}", expected_path.display()));
        eprintln!("[ui_harness] updated snapshot: {}", expected_path.display());
        return;
    }
    let expected = fs::read_to_string(expected_path)
        .unwrap_or_else(|e| {
            panic!(
                "missing golden snapshot {} for {label} (run with UPDATE_UI_SNAPSHOTS=1 to generate): {e}",
                expected_path.display()
            )
        })
        .replace("\r\n", "\n");
    assert_eq!(
        actual,
        expected,
        "\nUI snapshot mismatch for {label} ({})\n--- ACTUAL ---\n{actual}--- EXPECTED ---\n{expected}",
        expected_path.display()
    );
}

#[test]
fn ui_pass_suite() {
    let root = ui_root();
    let pass_dir = root.join("pass");
    let mut files: Vec<PathBuf> = fs::read_dir(&pass_dir)
        .expect("read tests/ui/pass")
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().and_then(|s| s.to_str()) == Some("jian")).then_some(p)
        })
        .collect();
    files.sort();
    assert!(
        files.len() >= 10,
        "expected >= 10 tests/ui/pass cases, found {}",
        files.len()
    );

    let bless = should_update_snapshots();
    for path in &files {
        let src = fs::read_to_string(path).expect("read ui pass file");
        let rel = normalize_snapshot_text(&normalize_display_path(path), &root);
        let compiled_jbc = jian::compile_to_jbc_with_base_dir(&rel, &src, path.parent());
        assert!(
            compiled_jbc.is_ok(),
            "UI pass case failed .jbc compile ({}): {:?}",
            rel,
            compiled_jbc.err()
        );
        let (jbc_bytes, diags) = compiled_jbc.unwrap();
        jian::jbc_verify::verify_jbc_bytes(&rel, &jbc_bytes)
            .unwrap_or_else(|e| panic!("UI pass case failed .jbc verify ({rel}): {e:?}"));

        // 对未命中 `E_RUST_BACKEND_UNSUPPORTED` 的存量用例同步复核旧 Rust 转译后端不退化
        if let Err(rust_errs) = jian::compile_to_rust(&rel, &src) {
            assert!(
                rust_errs
                    .iter()
                    .all(|d| d.code == "E_RUST_BACKEND_UNSUPPORTED"),
                "UI pass case unexpectedly failed Rust backend ({rel}): {rust_errs:?}"
            );
        }

        let zh_path = path.with_extension("zh.stderr");
        let en_path = path.with_extension("en.stderr");
        if zh_path.exists() || en_path.exists() {
            let zh_actual = render_diags(&diags, Locale::Zh, &root);
            let en_actual = render_diags(&diags, Locale::En, &root);
            let name = path.file_name().unwrap().to_string_lossy();
            check_or_bless(&zh_path, &zh_actual, bless, &format!("{name} [zh]"));
            check_or_bless(&en_path, &en_actual, bless, &format!("{name} [en]"));
        }
    }
}

fn should_update_snapshots() -> bool {
    env::var("UPDATE_UI_SNAPSHOTS").ok().as_deref() == Some("1")
        || env::var("BLESS_UI").ok().as_deref() == Some("1")
}

#[test]
fn ui_fail_dual_locale_snapshots() {
    let root = ui_root();
    let fail_dir = root.join("fail");
    let bless = should_update_snapshots();

    let mut files: Vec<PathBuf> = fs::read_dir(&fail_dir)
        .expect("read tests/ui/fail")
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().and_then(|s| s.to_str()) == Some("jian")).then_some(p)
        })
        .collect();
    files.sort();
    assert!(
        files.len() >= 40,
        "expected >= 40 tests/ui/fail cases, found {}",
        files.len()
    );

    for path in &files {
        let src = fs::read_to_string(path).expect("read ui fail file");
        let disp = normalize_display_path(path);
        let out = jian::check_source(&disp, &src);
        assert!(
            !out.diagnostics.is_empty(),
            "UI fail case produced zero diagnostics: {}",
            path.display()
        );

        let zh_actual = render_diags(&out.diagnostics, Locale::Zh, &root);
        let en_actual = render_diags(&out.diagnostics, Locale::En, &root);

        let zh_path = path.with_extension("zh.stderr");
        let en_path = path.with_extension("en.stderr");
        let name = path.file_name().unwrap().to_string_lossy();
        check_or_bless(&zh_path, &zh_actual, bless, &format!("{name} [zh]"));
        check_or_bless(&en_path, &en_actual, bless, &format!("{name} [en]"));
    }
}

#[test]
fn ui_projects_dual_locale_snapshots() {
    let root = ui_root();
    let proj_dir = root.join("projects");
    let bless = should_update_snapshots();

    let mut dirs: Vec<PathBuf> = fs::read_dir(&proj_dir)
        .expect("read tests/ui/projects")
        .filter_map(|e| {
            let p = e.ok()?.path();
            p.is_dir().then_some(p)
        })
        .collect();
    dirs.sort();
    assert!(
        dirs.len() >= 15,
        "expected >= 15 tests/ui/projects cases, found {}",
        dirs.len()
    );

    for case_dir in &dirs {
        let flags_text = fs::read_to_string(case_dir.join("UI_ARGS.txt")).unwrap_or_default();
        let flags: Vec<&str> = flags_text.split_whitespace().collect();
        let opts = ResolveOptions {
            offline: flags.contains(&"--offline"),
            frozen: flags.contains(&"--frozen"),
            cache_dir: Some(case_dir.join(".empty_cache")),
            target_package: None,
        };
        let want_select_app = flags.contains(&"--select-app");

        let diags = match jian::check_project(case_dir, &opts) {
            Ok(out) => {
                if !out.diagnostics.is_empty() {
                    out.diagnostics
                } else if want_select_app {
                    select_target_app(&out.graph, None).err().unwrap_or_default()
                } else {
                    out.diagnostics
                }
            }
            Err(d) => d,
        };
        assert!(
            !diags.is_empty(),
            "UI project case produced zero diagnostics: {}",
            case_dir.display()
        );

        let zh_actual = render_diags(&diags, Locale::Zh, &root);
        let en_actual = render_diags(&diags, Locale::En, &root);

        let name = case_dir.file_name().unwrap().to_string_lossy();
        check_or_bless(
            &case_dir.join("expected.zh.stderr"),
            &zh_actual,
            bless,
            &format!("projects/{name} [zh]"),
        );
        check_or_bless(
            &case_dir.join("expected.en.stderr"),
            &en_actual,
            bless,
            &format!("projects/{name} [en]"),
        );
    }
}
