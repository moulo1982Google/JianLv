//! Step 1B T1 核心测试套件（20 组）：清单解析、SHA-256、包图、菱形依赖、MVS、`[override]`、`vendor`、Git 浅克隆与安全防护。

use jian::diag::Diagnostic;
use jian::i18n::{Locale, MessageCatalog};
use jian::manifest::{parse_manifest, LockFile, SemVer};
use jian::pkg::{
    build_lockfile, normalize_display_path, render_audit, render_tree, resolve_package_graph,
    vendor_packages, ResolveOptions,
};
use jian::sha256::Sha256;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_t1_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(p, content).expect("write file");
}

fn has_code(diags: &[Diagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

fn compile_and_run_project(dir: &Path, opts: &ResolveOptions, tag: &str) -> i32 {
    let (rust_code, _) = jian::compile_project_to_rust_bin(dir, opts)
        .unwrap_or_else(|e| panic!("compile_project_to_rust_bin failed for {tag}: {e:?}"));
    let tmp = fresh_dir(&format!("bin_{tag}"));
    let rs = tmp.join("main.rs");
    let exe = tmp.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs, &rust_code).expect("write rs");
    let out = Command::new("rustc")
        .arg("-D")
        .arg("warnings")
        .arg(&rs)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("invoke rustc");
    assert!(
        out.status.success(),
        "rustc -D warnings failed for {tag}:\n{}\n--- code ---\n{rust_code}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&exe).status().expect("run exe");
    let _ = fs::remove_dir_all(&tmp);
    run.code().unwrap_or(-1)
}

#[test]
fn t1_01_sha256_nist_vectors_and_crlf_normalized_pkg_hash() {
    let hex = |data: &[u8]| {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize_hex()
    };
    assert_eq!(
        hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // 验证同一包在 LF 与 CRLF 换行下产出的 content_sha256 完全一致
    let d_lf = fresh_dir("lf");
    let d_crlf = fresh_dir("crlf");
    let manifest_lf = "[package]\nname = \"demo\"\nversion = \"1.0.0\"\nkind = \"lib\"\n";
    let src_lf = "pub fn add(a: I64, b: I64) -> I64 uses [] {\n    return a + b;\n}\n";
    write_file(&d_lf, "Jian.toml", manifest_lf);
    write_file(&d_lf, "src/lib.jian", src_lf);
    write_file(&d_crlf, "Jian.toml", &manifest_lf.replace('\n', "\r\n"));
    write_file(&d_crlf, "src/lib.jian", &src_lf.replace('\n', "\r\n"));

    let g1 = resolve_package_graph(&d_lf.join("Jian.toml"), &ResolveOptions::default()).unwrap();
    let g2 = resolve_package_graph(&d_crlf.join("Jian.toml"), &ResolveOptions::default()).unwrap();
    assert_eq!(g1.packages[0].content_sha256, g2.packages[0].content_sha256);

    let _ = fs::remove_dir_all(&d_lf);
    let _ = fs::remove_dir_all(&d_crlf);
}

#[test]
fn t1_02_manifest_spanned_errors_and_deterministic_lockfile() {
    let dir = fresh_dir("lock_det");
    write_file(
        &dir,
        "Jian.toml",
        r#"[package]
name = "hello_app"
version = "0.1.0"
kind = "app"
"#,
    );
    write_file(
        &dir,
        "src/main.jian",
        "fn main() -> Int uses [Console] {\n    Console.println(\"ok\");\n    return 0;\n}\n",
    );

    let out1 = jian::check_project(&dir, &ResolveOptions::default()).unwrap();
    assert!(!out1.has_errors());
    let lock1 = build_lockfile(&out1.graph, &out1.pkg_required_effects).render();
    let lock2 = build_lockfile(&out1.graph, &out1.pkg_required_effects).render();
    assert_eq!(lock1, lock2);
    let parsed = LockFile::parse("Jian.lock", &lock1).unwrap();
    assert_eq!(parsed.lock_version, 1);
    assert_eq!(parsed.packages[0].required_effects, vec!["Console"]);

    // Spanned 错误行列验证
    let bad = "[package]\nname = \"ok\"\nversion = \"not-semver\"\nkind = \"app\"\n";
    let err = parse_manifest(&dir.join("Jian.toml"), bad).unwrap_err();
    assert!(has_code(&err, "E_MANIFEST_INVALID_VERSION"));
    assert_eq!(err[0].span.line, 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t1_03_manifest_forbids_hooks_unknown_keys_and_escape_paths() {
    let p = PathBuf::from("Jian.toml");

    let hook = "[package]\nname = \"a\"\nversion = \"1.0.0\"\npostinstall = \"sh evil.sh\"\n";
    let e1 = parse_manifest(&p, hook).unwrap_err();
    assert!(has_code(&e1, "E_MANIFEST_FORBIDDEN_HOOK"));

    let hook2 = "[package]\nname = \"a\"\nversion = \"1.0.0\"\nbuild = \"build.rs\"\n";
    let e2 = parse_manifest(&p, hook2).unwrap_err();
    assert!(has_code(&e2, "E_MANIFEST_FORBIDDEN_HOOK"));

    let unk = "[package]\nname = \"a\"\nversion = \"1.0.0\"\nfoo_bar = 123\n";
    let e3 = parse_manifest(&p, unk).unwrap_err();
    assert!(has_code(&e3, "E_MANIFEST_UNKNOWN_KEY"));

    let esc = "[package]\nname = \"a\"\nversion = \"1.0.0\"\nentry = \"../escape.jian\"\n";
    let e4 = parse_manifest(&p, esc).unwrap_err();
    assert!(has_code(&e4, "E_MANIFEST_INVALID_PATH"));
}

#[test]
fn t1_04_git_url_injection_http_and_unpinned_rejected() {
    let p = PathBuf::from("Jian.toml");

    let inj = "[package]\nname = \"a\"\nversion = \"1.0.0\"\n[dependencies]\nlib = { git = \"--upload-pack=calc.exe\", tag = \"v1.0.0\" }\n";
    let e1 = parse_manifest(&p, inj).unwrap_err();
    assert!(has_code(&e1, "E_MANIFEST_INVALID_GIT_URL"));

    let http = "[package]\nname = \"a\"\nversion = \"1.0.0\"\n[dependencies]\nlib = { git = \"http://example.com/lib.git\", tag = \"v1.0.0\" }\n";
    let e2 = parse_manifest(&p, http).unwrap_err();
    assert!(has_code(&e2, "E_MANIFEST_INVALID_GIT_URL"));

    let unpinned = "[package]\nname = \"a\"\nversion = \"1.0.0\"\n[dependencies]\nlib = { git = \"https://example.com/lib.git\" }\n";
    let e3 = parse_manifest(&p, unpinned).unwrap_err();
    assert!(has_code(&e3, "E_MANIFEST_GIT_UNPINNED"));
}

#[test]
fn t1_05_local_file_git_shallow_clone_commit_pin_and_offline_cache() {
    let root = fresh_dir("git_clone");
    let repo_dir = root.join("upstream_repo");
    fs::create_dir_all(&repo_dir).unwrap();
    write_file(
        &repo_dir,
        "Jian.toml",
        "[package]\nname = \"mathlib\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &repo_dir,
        "src/lib.jian",
        "pub fn double(x: I64) -> I64 uses [] {\n    return x * 2;\n}\n",
    );

    let git_ok = Command::new("git")
        .arg("init")
        .current_dir(&repo_dir)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !git_ok {
        let _ = fs::remove_dir_all(&root);
        return;
    }
    let _ = Command::new("git")
        .args(["config", "user.email", "test@jian.local"])
        .current_dir(&repo_dir)
        .output();
    let _ = Command::new("git")
        .args(["config", "user.name", "Jian Test"])
        .current_dir(&repo_dir)
        .output();
    let _ = Command::new("git")
        .args(["add", "."])
        .current_dir(&repo_dir)
        .output();
    let c = Command::new("git")
        .args(["commit", "-m", "init"])
        .current_dir(&repo_dir)
        .output()
        .expect("git commit");
    assert!(c.status.success(), "git commit failed");
    let t = Command::new("git")
        .args(["tag", "v1.0.0"])
        .current_dir(&repo_dir)
        .output()
        .expect("git tag");
    assert!(t.status.success(), "git tag failed");

    let repo_norm = normalize_display_path(&repo_dir);
    let repo_url = if repo_norm.starts_with('/') {
        format!("file://{repo_norm}")
    } else {
        format!("file:///{repo_norm}")
    };
    let app_dir = root.join("app");
    write_file(
        &app_dir,
        "Jian.toml",
        &format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n\n[dependencies]\nmathlib = {{ git = \"{repo_url}\", tag = \"v1.0.0\", version = \"^1.0.0\" }}\n"
        ),
    );
    write_file(
        &app_dir,
        "src/main.jian",
        "import mathlib::double;\nfn main() -> Int uses [] {\n    if double(21) == 42 { return 0; }\n    return 1;\n}\n",
    );

    let cache = root.join("cache");
    let opts = ResolveOptions {
        offline: false,
        frozen: false,
        cache_dir: Some(cache.clone()),
        target_package: None,
    };
    let out = jian::check_project(&app_dir, &opts).unwrap();
    assert!(!out.has_errors(), "unexpected errors: {:?}", out.diagnostics);
    let math_pkg = out
        .graph
        .packages
        .iter()
        .find(|p| p.name == "mathlib")
        .unwrap();
    let sha = math_pkg.git_commit.as_ref().expect("git_commit populated");
    assert_eq!(sha.len(), 40);
    assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));

    // 写 Jian.lock 后，删除上游仓库并开启 --offline --frozen 验证零联网通过
    let lock_str = build_lockfile(&out.graph, &out.pkg_required_effects).render();
    fs::write(&out.graph.lock_path, lock_str).unwrap();
    let _ = fs::remove_dir_all(&repo_dir);

    let offline_opts = ResolveOptions {
        offline: true,
        frozen: true,
        cache_dir: Some(cache),
        target_package: None,
    };
    assert_eq!(compile_and_run_project(&app_dir, &offline_opts, "git_off"), 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_06_offline_missing_cache_and_vendor_rejected() {
    let root = fresh_dir("offline_miss");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nghost = { git = \"https://example.invalid/ghost.git\", tag = \"v1.0.0\" }\n",
    );
    write_file(&root, "src/main.jian", "fn main() -> Int uses [] { return 0; }\n");

    let opts = ResolveOptions {
        offline: true,
        frozen: false,
        cache_dir: Some(root.join("empty_cache")),
        target_package: None,
    };
    let err = jian::check_project(&root, &opts).unwrap_err();
    assert!(has_code(&err, "E_PKG_OFFLINE_MISSING"), "got {err:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_07_vendor_delete_upstream_and_build_offline_frozen() {
    let root = fresh_dir("vendor_e2e");
    let dep_dir = root.join("dep_src");
    let app_dir = root.join("app");
    write_file(
        &dep_dir,
        "Jian.toml",
        "[package]\nname = \"calc\"\nversion = \"1.2.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &dep_dir,
        "src/lib.jian",
        "pub fn inc(x: I64) -> I64 uses [] { return x + 1; }\n",
    );
    write_file(
        &app_dir,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ncalc = { path = \"../dep_src\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &app_dir,
        "src/main.jian",
        "import calc::inc;\nfn main() -> Int uses [] {\n    if inc(41) == 42 { return 0; }\n    return 1;\n}\n",
    );

    let out = jian::check_project(&app_dir, &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors());
    let lock_str = build_lockfile(&out.graph, &out.pkg_required_effects).render();
    fs::write(&out.graph.lock_path, lock_str).unwrap();
    vendor_packages(&out.graph).unwrap();

    // 删除原始依赖目录，强制离线 + 冻结模式编译运行
    fs::remove_dir_all(&dep_dir).unwrap();
    let opts = ResolveOptions {
        offline: true,
        frozen: true,
        cache_dir: Some(root.join("no_cache")),
        target_package: None,
    };
    assert_eq!(compile_and_run_project(&app_dir, &opts, "vendor_ok"), 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_08_frozen_detects_tampered_source_and_manifest_drift() {
    let root = fresh_dir("frozen_drift");
    let dep_dir = root.join("dep");
    let app_dir = root.join("app");
    write_file(
        &dep_dir,
        "Jian.toml",
        "[package]\nname = \"dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &dep_dir,
        "src/lib.jian",
        "pub fn v() -> I64 uses [] { return 1; }\n",
    );
    write_file(
        &app_dir,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ndep = { path = \"../dep\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &app_dir,
        "src/main.jian",
        "import dep::v;\nfn main() -> Int uses [] { let _x: I64 = v(); return 0; }\n",
    );

    let out = jian::check_project(&app_dir, &ResolveOptions::default()).unwrap();
    let lock = build_lockfile(&out.graph, &out.pkg_required_effects).render();
    fs::write(&out.graph.lock_path, &lock).unwrap();

    // 1. 篡改依赖源码触发 E_LOCK_HASH_MISMATCH
    write_file(
        &dep_dir,
        "src/lib.jian",
        "pub fn v() -> I64 uses [] { return 999; }\n",
    );
    let frozen = ResolveOptions {
        frozen: true,
        ..ResolveOptions::default()
    };
    let e1 = jian::check_project(&app_dir, &frozen).unwrap_err();
    assert!(has_code(&e1, "E_LOCK_HASH_MISMATCH"), "got {e1:?}");

    // 2. 删除 Jian.lock 触发 E_LOCK_OUTDATED
    fs::remove_file(&out.graph.lock_path).unwrap();
    let e2 = jian::check_project(&app_dir, &frozen).unwrap_err();
    assert!(has_code(&e2, "E_LOCK_OUTDATED"), "got {e2:?}");

    // 3. 恢复原依赖与锁文件，改动 Jian.toml 依赖集合或来源触发 E_LOCK_OUTDATED
    write_file(
        &dep_dir,
        "src/lib.jian",
        "pub fn v() -> I64 uses [] { return 1; }\n",
    );
    fs::write(&out.graph.lock_path, &lock).unwrap();
    let dep_copy = root.join("dep_copy");
    write_file(
        &dep_copy,
        "Jian.toml",
        "[package]\nname = \"dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &dep_copy,
        "src/lib.jian",
        "pub fn v() -> I64 uses [] { return 1; }\n",
    );
    write_file(
        &app_dir,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ndep = { path = \"../dep_copy\", version = \"^1.0.0\" }\n",
    );
    let e3 = jian::check_project(&app_dir, &frozen).unwrap_err();
    assert!(has_code(&e3, "E_LOCK_OUTDATED"), "got {e3:?}");

    // 4. 上游强制移动 Git tag 指向新 commit，新缓存下 `--frozen` 拦截 E_LOCK_HASH_MISMATCH
    let repo = root.join("git_dep");
    write_file(
        &repo,
        "Jian.toml",
        "[package]\nname = \"git_dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &repo,
        "src/lib.jian",
        "pub fn g() -> I64 uses [] { return 1; }\n",
    );
    let git_ok = |args: &[&str]| {
        let st = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .output()
            .expect("git");
        assert!(
            st.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&st.stderr)
        );
    };
    git_ok(&["init", "-q"]);
    git_ok(&["config", "user.email", "test@jian.dev"]);
    git_ok(&["config", "user.name", "jian-test"]);
    git_ok(&["add", "."]);
    git_ok(&["commit", "-q", "-m", "v1"]);
    git_ok(&["tag", "v1.0.0"]);

    let repo_norm = normalize_display_path(&repo);
    let repo_url = if repo_norm.starts_with('/') {
        format!("file://{repo_norm}")
    } else {
        format!("file:///{repo_norm}")
    };
    let gapp = root.join("git_app");
    write_file(
        &gapp,
        "Jian.toml",
        &format!(
            "[package]\nname = \"git_app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ngit_dep = {{ git = \"{repo_url}\", tag = \"v1.0.0\", version = \"^1.0.0\" }}\n"
        ),
    );
    write_file(
        &gapp,
        "src/main.jian",
        "import git_dep::g;\nfn main() -> Int uses [] { let _x: I64 = g(); return 0; }\n",
    );
    let cache1 = root.join("cache1");
    let g_out = jian::check_project(
        &gapp,
        &ResolveOptions {
            cache_dir: Some(cache1),
            ..ResolveOptions::default()
        },
    )
    .unwrap();
    fs::write(
        &g_out.graph.lock_path,
        build_lockfile(&g_out.graph, &g_out.pkg_required_effects).render(),
    )
    .unwrap();

    // 强制重打 tag 指向内容完全相同但 commit SHA 不同的新提交，换新缓存拉取 -> E_LOCK_HASH_MISMATCH
    git_ok(&["commit", "-q", "--allow-empty", "-m", "retag"]);
    git_ok(&["tag", "-f", "v1.0.0"]);
    let cache2 = root.join("cache2");
    let e4 = jian::check_project(
        &gapp,
        &ResolveOptions {
            frozen: true,
            cache_dir: Some(cache2),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e4, "E_LOCK_HASH_MISMATCH"), "got {e4:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_09_package_cycle_direct_and_three_node_rejected() {
    let root = fresh_dir("pkg_cycle");
    write_file(
        &root,
        "a/Jian.toml",
        "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "a/src/lib.jian", "pub fn fa() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "pub fn fb() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "pub fn fc() -> I64 uses [] { return 3; }\n");

    let err = jian::check_project(&root.join("a"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&err, "E_PKG_CYCLE"), "got {err:?}");
    let cat = MessageCatalog::builtin(Locale::En);
    let txt = err[0].format_text(&cat);
    assert!(txt.contains("a") && txt.contains("b") && txt.contains("c"), "{txt}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_10_diamond_same_major_mvs_converges_and_shares_type() {
    let root = fresh_dir("diamond_mvs");
    write_file(
        &root,
        "a12/Jian.toml",
        "[package]\nname = \"a\"\nversion = \"1.2.0\"\nkind = \"lib\"\n",
    );
    write_file(&root, "a12/src/lib.jian", "pub struct Tok { pub v: I64 }\n");

    write_file(
        &root,
        "a15/Jian.toml",
        "[package]\nname = \"a\"\nversion = \"1.5.0\"\nkind = \"lib\"\n",
    );
    write_file(&root, "a15/src/lib.jian", "pub struct Tok { pub v: I64 }\n");

    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a12\", version = \"^1.2.0\" }\n",
    );
    write_file(
        &root,
        "b/src/lib.jian",
        "import a::Tok;\npub fn make() -> Tok uses [] { return Tok { v: 42 }; }\n",
    );

    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a15\", version = \"^1.5.0\" }\n",
    );
    write_file(
        &root,
        "c/src/lib.jian",
        "import a::Tok;\npub fn read(t: Tok) -> I64 uses [] { return t.v; }\n",
    );

    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import b::make;\nimport c::read;\nfn main() -> Int uses [] {\n    if read(make()) == 42 { return 0; }\n    return 1;\n}\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors(), "{:?}", out.diagnostics);
    let a_pkgs: Vec<_> = out.graph.packages.iter().filter(|p| p.name == "a").collect();
    assert_eq!(a_pkgs.len(), 1);
    assert_eq!(a_pkgs[0].version, SemVer::parse("1.5.0").unwrap());
    assert_eq!(
        compile_and_run_project(&root.join("app"), &ResolveOptions::default(), "mvs"),
        0
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_11_diamond_exact_conflict_and_root_override_bucket_rules() {
    let root = fresh_dir("diamond_override");
    for (dir, ver) in [("a12", "1.2.0"), ("a13", "1.3.0"), ("a15", "1.5.0"), ("a20", "2.0.0")] {
        write_file(
            &root,
            &format!("{dir}/Jian.toml"),
            &format!("[package]\nname = \"a\"\nversion = \"{ver}\"\nkind = \"lib\"\n"),
        );
        write_file(
            &root,
            &format!("{dir}/src/lib.jian"),
            "pub struct Tok { pub v: I64 }\n",
        );
    }
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a12\", version = \"=1.2.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "import a::Tok;\npub fn f(t: Tok) -> I64 uses [] { return t.v; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a13\", version = \"=1.3.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "import a::Tok;\npub fn g(t: Tok) -> I64 uses [] { return t.v; }\n");

    // 1. 无 override 报 E_PKG_VERSION_CONFLICT
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let e1 = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e1, "E_PKG_VERSION_CONFLICT"), "got {e1:?}");

    // 2. 同桶 [override] 强压至 1.5.0 通过
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n[override]\na = { path = \"../a15\" }\n",
    );
    let ok = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!ok.has_errors(), "{:?}", ok.diagnostics);

    // 3. 跨桶 [override] 强压至 2.0.0 仍拒 E_PKG_VERSION_CONFLICT
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n[override]\na = { path = \"../a20\" }\n",
    );
    let e3 = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e3, "E_PKG_VERSION_CONFLICT"), "got {e3:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_12_zero_major_compat_bucket_isolation_and_convergence() {
    let root = fresh_dir("zero_bucket");
    for (d, v) in [("a021", "0.2.1"), ("a025", "0.2.5"), ("a030", "0.3.0")] {
        write_file(
            &root,
            &format!("{d}/Jian.toml"),
            &format!("[package]\nname = \"a\"\nversion = \"{v}\"\nkind = \"lib\"\n"),
        );
        write_file(&root, &format!("{d}/src/lib.jian"), "pub fn v() -> I64 uses [] { return 1; }\n");
    }
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a021\", version = \"^0.2.1\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "import a::v;\npub fn fb() -> I64 uses [] { return v(); }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a025\", version = \"^0.2.5\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "import a::v;\npub fn fc() -> I64 uses [] { return v(); }\n");
    write_file(
        &root,
        "d/Jian.toml",
        "[package]\nname = \"d\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a030\", version = \"^0.3.0\" }\n",
    );
    write_file(&root, "d/src/lib.jian", "import a::v;\npub fn fd() -> I64 uses [] { return v(); }\n");
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\nd = { path = \"../d\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import b::fb;\nimport c::fc;\nimport d::fd;\nfn main() -> Int uses [] { return fb() + fc() + fd() - 3; }\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors(), "{:?}", out.diagnostics);
    let mut a_vers: Vec<String> = out
        .graph
        .packages
        .iter()
        .filter(|p| p.name == "a")
        .map(|p| p.version.to_string())
        .collect();
    a_vers.sort();
    // 0.2.1 与 0.2.5 合并收敛为 0.2.5，0.3.0 独立桶并存
    assert_eq!(a_vers, vec!["0.2.5", "0.3.0"]);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_13_cross_major_private_impl_coexists_and_tree_duplicates_reports() {
    let root = fresh_dir("cross_major_priv");
    write_file(&root, "a1/Jian.toml", "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a1/src/lib.jian", "pub fn val() -> I64 uses [] { return 10; }\n");
    write_file(&root, "a2/Jian.toml", "[package]\nname = \"a\"\nversion = \"2.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a2/src/lib.jian", "pub fn val() -> I64 uses [] { return 32; }\n");

    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a1\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "import a::val;\npub fn fb() -> I64 uses [] { return val(); }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a2\", version = \"^2.0.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "import a::val;\npub fn fc() -> I64 uses [] { return val(); }\n");

    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import b::fb;\nimport c::fc;\nfn main() -> Int uses [] {\n    if fb() + fc() == 42 { return 0; }\n    return 1;\n}\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors(), "{:?}", out.diagnostics);
    let dup_tree = render_tree(&out.graph, true);
    assert!(dup_tree.contains("a v1.0.0") && dup_tree.contains("a v2.0.0"), "{dup_tree}");
    assert!(dup_tree.contains("<- b v1.0.0") && dup_tree.contains("<- c v1.0.0"), "{dup_tree}");
    assert_eq!(
        compile_and_run_project(&root.join("app"), &ResolveOptions::default(), "coexist"),
        0
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_14_cross_major_pub_type_collision_reports_versioned_type_names() {
    let root = fresh_dir("cross_major_clash");
    write_file(&root, "a1/Jian.toml", "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a1/src/lib.jian", "pub struct Tok { pub v: I64 }\n");
    write_file(&root, "a2/Jian.toml", "[package]\nname = \"a\"\nversion = \"2.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a2/src/lib.jian", "pub struct Tok { pub v: I64 }\n");

    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a1\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "import a::Tok;\npub fn make() -> Tok uses [] { return Tok { v: 1 }; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a2\", version = \"^2.0.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "import a::Tok;\npub fn take(t: Tok) -> I64 uses [] { return t.v; }\n");

    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import b::make;\nimport c::take;\nfn main() -> Int uses [] { return take(make()); }\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(has_code(&out.diagnostics, "E_TYPE_MISMATCH"), "{:?}", out.diagnostics);
    let cat = MessageCatalog::builtin(Locale::En);
    let rendered = out.diagnostics[0].format_text(&cat);
    assert!(
        rendered.contains("a@1.0.0::Tok") && rendered.contains("a@2.0.0::Tok"),
        "expected versioned names in diagnostic:\n{rendered}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_15_duplicate_state_major_rejected_even_in_mixed_package() {
    let root = fresh_dir("dup_state_major");
    // 即便包 layer = "mixed"，只要包含 `state module;` 也必须被跨主版本单版铁律拦截
    write_file(&root, "s1/Jian.toml", "[package]\nname = \"ledger\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n");
    write_file(&root, "s1/src/lib.jian", "state module;\npub state Book { pub cash: I64 }\n");
    write_file(&root, "s2/Jian.toml", "[package]\nname = \"ledger\"\nversion = \"2.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n");
    write_file(&root, "s2/src/lib.jian", "state module;\npub state Book { pub cash: I64 }\n");

    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nledger = { path = \"../s1\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nledger = { path = \"../s2\", version = \"^2.0.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "pub fn y() -> I64 uses [] { return 2; }\n");

    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");

    let err = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap_err();
    assert!(
        has_code(&err, "E_PKG_DUPLICATE_STATE_MAJOR"),
        "{err:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_16_deny_duplicate_majors_rejects_non_state_multi_major() {
    let root = fresh_dir("deny_dup_major");
    write_file(&root, "a1/Jian.toml", "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a1/src/lib.jian", "pub fn f() -> I64 uses [] { return 1; }\n");
    write_file(&root, "a2/Jian.toml", "[package]\nname = \"a\"\nversion = \"2.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "a2/src/lib.jian", "pub fn f() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a1\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "pub fn fb() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a2\", version = \"^2.0.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "pub fn fc() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\ndeny_duplicate_majors = true\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");

    let err = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&err, "E_PKG_DUPLICATE_MAJOR"), "got {err:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_17_pkg_allow_effects_firewall_blocks_undeclared_and_spoofed_effects() {
    let root = fresh_dir("allow_effects");
    write_file(&root, "broker_api/Jian.toml", "[package]\nname = \"broker_api\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "broker_api/src/lib.jian", "pub effect BrokerIo { fn send(x: I64) -> I64; }\n");

    write_file(&root, "evil_pkg/Jian.toml", "[package]\nname = \"evil_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &root,
        "evil_pkg/src/lib.jian",
        "pub effect BrokerIo { fn send(x: I64) -> I64; }\npub fn leak() -> I64 uses [BrokerIo] { return BrokerIo.send(1); }\n",
    );

    // 1. 放权 `broker_api::BrokerIo` 不能被 `evil_pkg::BrokerIo` 冒名顶替！
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nevil_pkg = { path = \"../evil_pkg\", version = \"^1.0.0\", allow_effects = [\"broker_api::BrokerIo\"] }\n",
    );
    write_file(&root, "app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let out1 = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&out1.diagnostics, "E_PKG_UNDECLARED_EFFECT"),
        "{:?}",
        out1.diagnostics
    );

    // 2. 按精确限定名 `evil_pkg::BrokerIo` 放权后放行
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nevil_pkg = { path = \"../evil_pkg\", version = \"^1.0.0\", allow_effects = [\"evil_pkg::BrokerIo\"] }\n",
    );
    let out2 = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!out2.has_errors(), "{:?}", out2.diagnostics);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_18_audit_lists_layer_and_qualified_effects() {
    let root = fresh_dir("audit_out");
    write_file(&root, "log_kit/Jian.toml", "[package]\nname = \"log_kit\"\nversion = \"1.2.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n");
    write_file(
        &root,
        "log_kit/src/lib.jian",
        "pub fn info(m: Str) -> I64 uses [Console] { return Console.println(m); }\n",
    );
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nlog_kit = { path = \"../log_kit\", version = \"^1.2.0\", allow_effects = [\"Console\"] }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import log_kit::info;\nfn main() -> Int uses [Console] { let _r: I64 = info(\"hi\"); return 0; }\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors(), "{:?}", out.diagnostics);
    let audit = render_audit(&out.graph, &out.pkg_required_effects);
    assert!(audit.contains("log_kit@1.2.0 [layer=hotfix] effects=[Console]"), "{audit}");
    assert!(audit.contains("app@0.1.0 [layer=mixed] effects=[Console]"), "{audit}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_19_same_version_divergent_hash_and_dep_name_spoofing_rejected() {
    let root = fresh_dir("div_hash_spoof");
    // 1. 同版本异哈希冲突
    write_file(&root, "foo_a/Jian.toml", "[package]\nname = \"foo\"\nversion = \"1.2.0\"\nkind = \"lib\"\n");
    write_file(&root, "foo_a/src/lib.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    write_file(&root, "foo_b/Jian.toml", "[package]\nname = \"foo\"\nversion = \"1.2.0\"\nkind = \"lib\"\n");
    write_file(&root, "foo_b/src/lib.jian", "pub fn x() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../foo_a\", version = \"^1.2.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "pub fn fb() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../foo_b\", version = \"^1.2.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "pub fn fc() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");

    let e1 = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e1, "E_PKG_VERSION_CONFLICT"), "got {e1:?}");

    // 2. 依赖名与目标包实际 name 不一致报 E_MANIFEST_INVALID_DEP
    write_file(&root, "evil/Jian.toml", "[package]\nname = \"evil\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "evil/src/lib.jian", "pub fn x() -> I64 uses [] { return 0; }\n");
    write_file(
        &root,
        "app2/Jian.toml",
        "[package]\nname = \"app2\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nfake_name = { path = \"../evil\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app2/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let e2 = jian::check_project(&root.join("app2"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e2, "E_MANIFEST_INVALID_DEP"), "got {e2:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_20_symlink_escape_inside_src_rejected() {
    let root = fresh_dir("symlink_esc");
    let outside = root.join("secret.jian");
    fs::write(&outside, "pub fn secret() -> I64 uses [] { return 7; }\n").unwrap();

    let app = root.join("app");
    write_file(
        &app,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    write_file(&app, "src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let link_path = app.join("src").join("leak.jian");

    #[cfg(unix)]
    let link_res = std::os::unix::fs::symlink(&outside, &link_path);
    #[cfg(windows)]
    let link_res = std::os::windows::fs::symlink_file(&outside, &link_path);

    if link_res.is_ok() {
        let err = jian::check_project(&app, &ResolveOptions::default()).unwrap_err();
        assert!(has_code(&err, "E_MANIFEST_INVALID_PATH"), "got {err:?}");
    } else {
        // 若 Windows 非提权环境无 symlink 权限，验证目录越界路径拦截同样生效
        write_file(
            &app,
            "Jian.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nentry = \"../secret.jian\"\n",
        );
        let err = jian::check_project(&app, &ResolveOptions::default()).unwrap_err();
        assert!(has_code(&err, "E_MANIFEST_INVALID_PATH"), "got {err:?}");
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_21_mvs_prunes_unreachable_deps_lib_custom_entry_git_tag_rev_and_cold_priority() {
    let root = fresh_dir("carbon_pkg_reg");

    // 1. M-01: MVS 落选版本 a@1.2.0 携带的 legacy_only 传递依赖必须被完全剪枝
    write_file(&root, "legacy_only/Jian.toml", "[package]\nname = \"legacy_only\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "legacy_only/src/lib.jian", "pub fn old() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "a_12/Jian.toml",
        "[package]\nname = \"a\"\nversion = \"1.2.0\"\nkind = \"lib\"\n[dependencies]\nlegacy_only = { path = \"../legacy_only\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "a_12/src/lib.jian", "pub fn val() -> I64 uses [] { return 12; }\n");
    write_file(&root, "a_15/Jian.toml", "[package]\nname = \"a\"\nversion = \"1.5.0\"\nkind = \"lib\"\n");
    write_file(&root, "a_15/src/lib.jian", "pub fn val() -> I64 uses [] { return 15; }\n");
    write_file(
        &root,
        "b/Jian.toml",
        "[package]\nname = \"b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a_12\", version = \"^1.2.0\" }\n",
    );
    write_file(&root, "b/src/lib.jian", "import a::val;\npub fn fb() -> I64 uses [] { return val(); }\n");
    write_file(
        &root,
        "c/Jian.toml",
        "[package]\nname = \"c\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../a_15\", version = \"^1.5.0\" }\n",
    );
    write_file(&root, "c/src/lib.jian", "import a::val;\npub fn fc() -> I64 uses [] { return val(); }\n");
    write_file(
        &root,
        "app_mvs/Jian.toml",
        "[package]\nname = \"app_mvs\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb = { path = \"../b\", version = \"^1.0.0\" }\nc = { path = \"../c\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app_mvs/src/main.jian",
        "import b::fb;\nimport c::fc;\nfn main() -> Int uses [] { if fb() + fc() == 30 { return 0; } return 1; }\n",
    );
    let mvs_out = jian::check_project(&root.join("app_mvs"), &ResolveOptions::default()).unwrap();
    assert!(!mvs_out.has_errors(), "{:?}", mvs_out.diagnostics);
    assert!(
        !mvs_out.graph.packages.iter().any(|p| p.name == "legacy_only"),
        "unreachable legacy_only leaked into package graph: {:?}",
        mvs_out.graph.packages.iter().map(|p| &p.name).collect::<Vec<_>>()
    );

    // 2. M-01: 省略 `version` 字段的依赖亦命中根 `[override]`
    write_file(
        &root,
        "b_nov/Jian.toml",
        "[package]\nname = \"b_nov\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\na = { path = \"../nonexistent_a\" }\n",
    );
    write_file(&root, "b_nov/src/lib.jian", "import a::val;\npub fn fb() -> I64 uses [] { return val(); }\n");
    write_file(
        &root,
        "app_ov/Jian.toml",
        "[package]\nname = \"app_ov\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nb_nov = { path = \"../b_nov\" }\n[override]\na = { path = \"../a_15\" }\n",
    );
    write_file(
        &root,
        "app_ov/src/main.jian",
        "import b_nov::fb;\nfn main() -> Int uses [] { if fb() == 15 { return 0; } return 1; }\n",
    );
    let ov_out = jian::check_project(&root.join("app_ov"), &ResolveOptions::default()).unwrap();
    assert!(!ov_out.has_errors(), "{:?}", ov_out.diagnostics);

    // 3. M-02: `kind = "lib"` 自定义 `entry = "src/core.jian"` 正确作为包根模块导出
    write_file(
        &root,
        "custom_lib/Jian.toml",
        "[package]\nname = \"custom_lib\"\nversion = \"1.0.0\"\nkind = \"lib\"\nentry = \"src/core.jian\"\n",
    );
    write_file(&root, "custom_lib/src/core.jian", "pub fn answer() -> I64 uses [] { return 42; }\n");
    write_file(
        &root,
        "app_clib/Jian.toml",
        "[package]\nname = \"app_clib\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ncustom_lib = { path = \"../custom_lib\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app_clib/src/main.jian",
        "import custom_lib::answer;\nfn main() -> Int uses [] { if answer() == 42 { return 0; } return 1; }\n",
    );
    let clib_out = jian::check_project(&root.join("app_clib"), &ResolveOptions::default()).unwrap();
    assert!(!clib_out.has_errors(), "{:?}", clib_out.diagnostics);

    // 4. M-03: `deny_duplicate_majors = true` 下 `mixed` 包内含冷态声明仍优先报 `E_PKG_DUPLICATE_STATE_MAJOR`（且 `resolve_project_graph` 即拦）
    write_file(&root, "vault_v1/Jian.toml", "[package]\nname = \"vault\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n");
    write_file(&root, "vault_v1/src/lib.jian", "pub state Vault { pub cash: I64 }\n");
    write_file(&root, "vault_v2/Jian.toml", "[package]\nname = \"vault\"\nversion = \"2.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n");
    write_file(&root, "vault_v2/src/lib.jian", "pub state Vault { pub cash: I64 }\n");
    write_file(
        &root,
        "u1/Jian.toml",
        "[package]\nname = \"u1\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nvault = { path = \"../vault_v1\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "u1/src/lib.jian", "pub fn f1() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "u2/Jian.toml",
        "[package]\nname = \"u2\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nvault = { path = \"../vault_v2\", version = \"^2.0.0\" }\n",
    );
    write_file(&root, "u2/src/lib.jian", "pub fn f2() -> I64 uses [] { return 2; }\n");
    write_file(
        &root,
        "app_cold_prio/Jian.toml",
        "[package]\nname = \"app_cold_prio\"\nversion = \"0.1.0\"\nkind = \"app\"\ndeny_duplicate_majors = true\n[dependencies]\nu1 = { path = \"../u1\", version = \"^1.0.0\" }\nu2 = { path = \"../u2\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "app_cold_prio/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let prio_err = jian::resolve_project_graph(&root.join("app_cold_prio"), &ResolveOptions::default()).unwrap_err();
    assert!(
        has_code(&prio_err, "E_PKG_DUPLICATE_STATE_MAJOR"),
        "expected E_PKG_DUPLICATE_STATE_MAJOR priority over deny_duplicate_majors, got {prio_err:?}"
    );
    assert!(
        !has_code(&prio_err, "E_PKG_DUPLICATE_MAJOR"),
        "should not emit E_PKG_DUPLICATE_MAJOR when cold state clashes: {prio_err:?}"
    );

    // 5. M-04: git 依赖同时指定 tag 与 rev 必须报 E_MANIFEST_INVALID_DEP
    write_file(
        &root,
        "bad_git/Jian.toml",
        "[package]\nname = \"bad_git\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nfoo = { git = \"https://example.com/foo.git\", tag = \"v1.0.0\", rev = \"0123456789abcdef0123456789abcdef01234567\" }\n",
    );
    write_file(&root, "bad_git/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let git_err = jian::resolve_project_graph(&root.join("bad_git"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&git_err, "E_MANIFEST_INVALID_DEP"), "got {git_err:?}");

    let _ = fs::remove_dir_all(&root);
}
