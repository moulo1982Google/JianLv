//! Step 1B T2 核心测试套件（14 组）：目录即模块防火墙、路径、三档可见性、6 类泄露、单位后缀激活与跨包效应隔离。

use jian::diag::Diagnostic;
use jian::pkg::ResolveOptions;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_t2_{}_{}_{}",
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

fn compile_and_run_project(dir: &Path, tag: &str) -> i32 {
    let (rust_code, _) = jian::compile_project_to_rust_bin(dir, &ResolveOptions::default())
        .unwrap_or_else(|e| panic!("compile failed for {tag}: {e:?}"));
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
        .expect("rustc");
    assert!(
        out.status.success(),
        "rustc failed for {tag}:\n{}\n--- code ---\n{rust_code}",
        String::from_utf8_lossy(&out.stderr)
    );
    let st = Command::new(&exe).status().expect("run");
    let _ = fs::remove_dir_all(&tmp);
    st.code().unwrap_or(-1)
}

#[test]
fn t2_01_dir_as_module_and_cross_pkg_submodule_imports_e2e() {
    let root = fresh_dir("dir_mod_ok");
    write_file(
        &root,
        "dep/Jian.toml",
        "[package]\nname = \"dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(&root, "dep/src/lib.jian", "pub fn root_val() -> I64 uses [] { return 10; }\n");
    write_file(
        &root,
        "dep/src/math/fixed.jian",
        "pub fn calc(x: I64) -> I64 uses [] { return x * 3; }\n",
    );

    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ndep = { path = \"../dep\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/util.jian",
        "pub(pkg) fn bump(n: I64) -> I64 uses [] { return n + 2; }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        r#"import dep::root_val;
import dep::math::fixed as mf;
import pkg::util::{ bump as add_two };

fn main() -> Int uses [] {
    let total: I64 = add_two(root_val() + mf::calc(10));
    if total == 42 {
        return 0;
    }
    return 1;
}
"#,
    );

    assert_eq!(compile_and_run_project(&root.join("app"), "dir_mod_ok"), 0);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t2_02_mod_firewall_bans_mod_jian_lib_dir_invalid_name_and_sibling_conflict() {
    // 1. 禁止 mod.jian
    let d1 = fresh_dir("ban_mod");
    write_file(&d1, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d1, "src/lib.jian", "pub fn x() -> I64 uses [] { return 0; }\n");
    write_file(&d1, "src/risk/mod.jian", "pub fn r() -> I64 uses [] { return 1; }\n");
    let e1 = jian::check_project(&d1, &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e1, "E_MOD_FORBIDDEN_MOD_FILE"), "got {e1:?}");

    // 2. 禁止 src/lib/x.jian 与 src/main/x.jian
    let d2 = fresh_dir("ban_lib_dir");
    write_file(&d2, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d2, "src/lib.jian", "pub fn x() -> I64 uses [] { return 0; }\n");
    write_file(&d2, "src/lib/sub.jian", "pub fn s() -> I64 uses [] { return 1; }\n");
    let e2 = jian::check_project(&d2, &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e2, "E_MOD_INVALID_NAME"), "got {e2:?}");

    let d2b = fresh_dir("ban_main_dir");
    write_file(&d2b, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"app\"\n");
    write_file(&d2b, "src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    write_file(&d2b, "src/main/sub.jian", "pub fn s() -> I64 uses [] { return 1; }\n");
    let e2b = jian::check_project(&d2b, &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e2b, "E_MOD_INVALID_NAME"), "got {e2b:?}");

    // 3. 非法文件名（大写开头 / 保留字）
    let d3 = fresh_dir("bad_name");
    write_file(&d3, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d3, "src/lib.jian", "pub fn x() -> I64 uses [] { return 0; }\n");
    write_file(&d3, "src/BadName.jian", "pub fn y() -> I64 uses [] { return 1; }\n");
    let e3 = jian::check_project(&d3, &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e3, "E_MOD_INVALID_NAME"), "got {e3:?}");

    // 4. 同级符号冲突：`src/a.jian` 声明 `b` 撞 `src/a/b.jian`
    let d4 = fresh_dir("sibling_conflict");
    write_file(&d4, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d4, "src/lib.jian", "pub fn root() -> I64 uses [] { return 0; }\n");
    write_file(&d4, "src/a.jian", "pub fn b() -> I64 uses [] { return 1; }\n");
    write_file(&d4, "src/a/b.jian", "pub fn inner() -> I64 uses [] { return 2; }\n");
    let out4 = jian::check_project(&d4, &ResolveOptions::default()).unwrap();
    assert!(has_code(&out4.diagnostics, "E_MOD_PATH_CONFLICT"), "{:?}", out4.diagnostics);

    for d in [d1, d2, d2b, d3, d4] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn t2_03_wildcard_imports_and_redundant_pkg_lib_rejected() {
    let d = fresh_dir("wild_lib");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d, "src/math.jian", "pub fn a() -> I64 uses [] { return 1; }\n");
    write_file(
        &d,
        "src/lib.jian",
        "import pkg::math::*;\nimport pkg::math::{ * };\nimport pkg::lib::a;\npub fn f() -> I64 uses [] { return 0; }\n",
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let wild_cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_IMPORT_WILDCARD_FORBIDDEN")
        .count();
    assert_eq!(wild_cnt, 2, "{:?}", out.diagnostics);
    assert!(
        has_code(&out.diagnostics, "E_IMPORT_UNKNOWN_MODULE"),
        "{:?}",
        out.diagnostics
    );

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_04_intra_package_module_cycle_rejected() {
    let d = fresh_dir("mod_cycle");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d, "src/lib.jian", "pub fn root() -> I64 uses [] { return 0; }\n");
    write_file(&d, "src/a.jian", "import pkg::b::fb;\npub fn fa() -> I64 uses [] { return fb(); }\n");
    write_file(&d, "src/b.jian", "import pkg::a::fa;\npub fn fb() -> I64 uses [] { return fa(); }\n");

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    assert!(has_code(&out.diagnostics, "E_MOD_CYCLE"), "{:?}", out.diagnostics);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_05_phantom_dependency_import_rejected() {
    let root = fresh_dir("phantom");
    write_file(&root, "lib_b/Jian.toml", "[package]\nname = \"lib_b\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "lib_b/src/lib.jian", "pub fn secret() -> I64 uses [] { return 9; }\n");
    write_file(
        &root,
        "lib_a/Jian.toml",
        "[package]\nname = \"lib_a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nlib_b = { path = \"../lib_b\", version = \"^1.0.0\" }\n",
    );
    write_file(&root, "lib_a/src/lib.jian", "import lib_b::secret;\npub fn ok() -> I64 uses [] { return secret(); }\n");
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nlib_a = { path = \"../lib_a\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import lib_b::secret;\nfn main() -> Int uses [] { return secret(); }\n",
    );

    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&out.diagnostics, "E_IMPORT_UNDECLARED_DEP"),
        "{:?}",
        out.diagnostics
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t2_06_three_tier_item_visibility_enforced() {
    let root = fresh_dir("item_vis");
    write_file(&root, "dep/Jian.toml", "[package]\nname = \"dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &root,
        "dep/src/inner.jian",
        "fn priv_f() -> I64 uses [] { return 1; }\npub(pkg) fn pkg_f() -> I64 uses [] { return 2; }\npub fn pub_f() -> I64 uses [] { return 3; }\n",
    );
    // 同包允许访问 pub(pkg)，禁访问 priv_f
    write_file(
        &root,
        "dep/src/lib.jian",
        "import pkg::inner::{ pkg_f, pub_f };\npub fn sum() -> I64 uses [] { return pkg_f() + pub_f(); }\n",
    );

    // 跨包禁止访问 pub(pkg)
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\ndep = { path = \"../dep\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        "import dep::inner::pkg_f;\nfn main() -> Int uses [] { return pkg_f(); }\n",
    );
    let out = jian::check_project(&root.join("app"), &ResolveOptions::default()).unwrap();
    assert!(has_code(&out.diagnostics, "E_VISIBILITY_ITEM"), "{:?}", out.diagnostics);

    // 改为仅访问 pub 符号则实跑通过
    write_file(
        &root,
        "app/src/main.jian",
        "import dep::sum;\nfn main() -> Int uses [] {\n    if sum() == 5 { return 0; }\n    return 1;\n}\n",
    );
    assert_eq!(compile_and_run_project(&root.join("app"), "vis_ok"), 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t2_07_field_visibility_read_write_ctor_and_pattern_enforced() {
    let d = fresh_dir("field_vis");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &d,
        "src/data.jian",
        r#"pub struct Boxed {
    pub open: I64,
    secret: I64,
}
pub fn make() -> Boxed uses [] {
    return Boxed { open: 10, secret: 20 };
}
"#,
    );
    write_file(
        &d,
        "src/lib.jian",
        r#"import pkg::data::{ Boxed, make };

pub fn bad_read() -> I64 uses [] {
    let b: Boxed = make();
    return b.secret;
}
pub fn bad_write() -> I64 uses [] {
    let mut b: Boxed = make();
    b.secret = 1;
    return b.open;
}
pub fn bad_ctor() -> Boxed uses [] {
    return Boxed { open: 1, secret: 2 };
}
pub fn bad_pat() -> I64 uses [] {
    let b: Boxed = make();
    return match b {
        Boxed { open, secret } => open + secret,
    };
}
"#,
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_VISIBILITY_FIELD")
        .count();
    assert!(cnt >= 4, "expected >=4 E_VISIBILITY_FIELD, got {:?}", out.diagnostics);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_08_visibility_leak_across_fn_struct_enum_and_sm() {
    let d = fresh_dir("vis_leak_basic");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &d,
        "src/lib.jian",
        r#"struct Hidden { x: I64 }

pub fn leak_fn(h: Hidden) -> Hidden uses [] {
    return h;
}
pub struct LeakStruct {
    pub h: Hidden,
}
pub enum LeakEnum {
    Wrap(Hidden),
}
pub state machine LeakSm {
    initial state S { h: Hidden }
    terminal state T {}
    event Go {}
    on S + Go -> T {}
}
"#,
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_VISIBILITY_LEAK")
        .count();
    assert!(cnt >= 4, "expected >=4 E_VISIBILITY_LEAK, got {:?}", out.diagnostics);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_09_import_name_conflict_and_alias_disambiguation() {
    let d = fresh_dir("imp_conflict");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"app\"\n");
    write_file(&d, "src/a.jian", "pub fn val() -> I64 uses [] { return 20; }\n");
    write_file(&d, "src/b.jian", "pub fn val() -> I64 uses [] { return 22; }\n");

    // 冲突场景：二次导入同名与保留名冲突
    write_file(
        &d,
        "src/main.jian",
        "import pkg::a::val;\nimport pkg::b::val;\nimport pkg::a::val as Price;\nfn main() -> Int uses [] { return val(); }\n",
    );
    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_IMPORT_NAME_CONFLICT")
        .count();
    assert!(cnt >= 2, "{:?}", out.diagnostics);

    // 使用 `as` 消歧后实跑通过
    write_file(
        &d,
        "src/main.jian",
        "import pkg::a::val as va;\nimport pkg::b::val as vb;\nfn main() -> Int uses [] {\n    if va() + vb() == 42 { return 0; }\n    return 1;\n}\n",
    );
    assert_eq!(compile_and_run_project(&d, "imp_alias"), 0);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_10_unit_suffix_explicit_activation_and_dup_rejection() {
    let d = fresh_dir("unit_suffix");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"app\"\n");
    write_file(&d, "src/a.jian", "pub unit Tick = Fixed<scale = 4> suffix tk;\n");
    write_file(&d, "src/b.jian", "pub unit Token = Fixed<scale = 4> suffix tk;\n");

    // 1. 模块别名 import pkg::a; 不激活 `_tk` 后缀
    write_file(
        &d,
        "src/main.jian",
        "import pkg::a;\nfn main() -> Int uses [] {\n    let x: a::Tick = 1.5_tk;\n    return x.raw();\n}\n",
    );
    let out1 = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    assert!(has_code(&out1.diagnostics, "E_LEX_INVALID_NUMBER"), "{:?}", out1.diagnostics);

    // 2. 显式导入双同后缀单位报 E_DUP_UNIT_SUFFIX
    write_file(
        &d,
        "src/main.jian",
        "import pkg::a::Tick;\nimport pkg::b::Token;\nfn main() -> Int uses [] { return 0; }\n",
    );
    let out2 = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    assert!(has_code(&out2.diagnostics, "E_DUP_UNIT_SUFFIX"), "{:?}", out2.diagnostics);

    // 3. 显式导入单个 Tick 后 `_tk` 生效并实跑通过
    write_file(
        &d,
        "src/main.jian",
        "import pkg::a::Tick;\nfn main() -> Int uses [] {\n    let x: Tick = 2.5_tk;\n    if x.raw() == 25000 { return 0; }\n    return 1;\n}\n",
    );
    assert_eq!(compile_and_run_project(&d, "unit_suf_ok"), 0);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_11_cross_pkg_same_named_effects_have_independent_identities() {
    let root = fresh_dir("same_eff");
    write_file(&root, "pa/Jian.toml", "[package]\nname = \"pa\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &root,
        "pa/src/lib.jian",
        "pub effect Bus { fn ping() -> I64; }\npub fn call_a() -> I64 uses [Bus] { return Bus.ping(); }\n",
    );
    write_file(&root, "pb/Jian.toml", "[package]\nname = \"pb\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &root,
        "pb/src/lib.jian",
        "pub effect Bus { fn ping() -> I64; }\npub fn call_b() -> I64 uses [Bus] { return Bus.ping(); }\n",
    );
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"lib\"\n[dependencies]\npa = { path = \"../pa\", version = \"^1.0.0\", allow_effects = [\"pa::Bus\"] }\npb = { path = \"../pb\", version = \"^1.0.0\", allow_effects = [\"pb::Bus\"] }\n",
    );
    write_file(
        &root,
        "app/src/lib.jian",
        r#"import pa::{ Bus as BusA, call_a };
import pb::{ Bus as BusB, call_b };

pub fn both() -> I64 uses [BusA, BusB] {
    return call_a() + call_b();
}
"#,
    );

    let (rust_code, _) =
        jian::compile_project_to_rust(&root.join("app"), &ResolveOptions::default()).unwrap();
    // 用 rustc --crate-type lib -D warnings 核验两同名 effect trait 零碰撞编译通过
    let tmp = fresh_dir("same_eff_rs");
    let rs = tmp.join("lib.rs");
    fs::write(&rs, &rust_code).unwrap();
    let out = Command::new("rustc")
        .args(["--crate-type", "lib", "-D", "warnings"])
        .arg(&rs)
        .arg("-o")
        .arg(tmp.join("libout.rlib"))
        .output()
        .expect("rustc");
    assert!(
        out.status.success(),
        "rustc failed:\n{}\n{rust_code}",
        String::from_utf8_lossy(&out.stderr)
    );

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t2_12_invalid_visibility_positions_rejected() {
    let cases = [
        "pub import pkg::a;\n",
        "pub state module;\n",
        "pub enum E { pub A }\n",
        "pub state machine M { initial state S { pub x: I64 } terminal state T {} event E {} on S + E -> T {} }\n",
    ];
    for src in cases {
        let out = jian::check_source("bad_vis.jian", src);
        assert!(
            has_code(&out.diagnostics, "E_PARSE_INVALID_VISIBILITY"),
            "src:\n{src}\ndiags: {:?}",
            out.diagnostics
        );
    }
}

#[test]
fn t2_13_multi_segment_generic_range_paths_and_rest_pattern_visibility() {
    let d = fresh_dir("multi_seg_pat");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"app\"\n");
    write_file(
        &d,
        "src/types.jian",
        r#"pub unit Tick = Fixed<scale = 4> suffix tk;
pub struct Foo {
    pub pub_f: I64,
    priv_f: I64,
}
pub fn mk_foo() -> Foo uses [] {
    return Foo { pub_f: 42, priv_f: 9 };
}
pub state machine Order {
    initial state Pending { qty: I64 }
    terminal state Done {}
    event Cancel {}
    deny Pending + Cancel;
}
"#,
    );
    write_file(
        &d,
        "src/main.jian",
        r#"import pkg::types as t;
import pkg::types::Tick;

fn main() -> Int uses [] {
    let px: t::Tick<1.0_tk..=5.0_tk> = 2.0_tk;
    let none_ord: Option<t::Order> = Option<t::Order>::None;
    let f: t::Foo = t::mk_foo();
    let v: I64 = match f {
        t::Foo { pub_f, .. } => pub_f,
    };
    let o: t::Order = t::Order::Pending { qty: 1 };
    let res: Result<t::Order, t::Order::Error> = o.step(t::Order::Event::Cancel {});
    let ok_err: Bool = match res {
        Result::Ok(_) => false,
        Result::Err(t::Order::Error::Denied { state, event }) => state == "Pending" && event == "Cancel",
        Result::Err(_) => false,
    };
    if px.raw() == 20000 && none_ord.is_none() && v == 42 && ok_err {
        return 0;
    }
    return 1;
}
"#,
    );
    assert_eq!(compile_and_run_project(&d, "multi_seg_ok"), 0);

    // 反例 1：alias<I32>::Foo::Bar 语法非法
    let bad_parse = jian::check_source(
        "bad.jian",
        "fn f() -> I64 uses [] { let x: I64 = alias<I32>::Foo::Bar; return x; }\n",
    );
    assert!(
        has_code(&bad_parse.diagnostics, "E_PARSE_EXPECTED"),
        "{:?}",
        bad_parse.diagnostics
    );

    // 反例 2：显式提及 `priv_f: _` 仍报 E_VISIBILITY_FIELD
    write_file(
        &d,
        "src/main.jian",
        "import pkg::types as t;\nfn main() -> Int uses [] {\n    let f: t::Foo = t::mk_foo();\n    return match f { t::Foo { pub_f, priv_f: _ } => pub_f };\n}\n",
    );
    let out_bad = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&out_bad.diagnostics, "E_VISIBILITY_FIELD"),
        "{:?}",
        out_bad.diagnostics
    );

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t2_14_visibility_leak_full_matrix_unit_reads_uses_and_state_field() {
    let d = fresh_dir("vis_leak_matrix");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &d,
        "src/lib.jian",
        r#"unit PrivUnit = Fixed<scale = 4> suffix pu;
state PrivState { pub v: I64 }
effect PrivEff { fn ping() -> I64; }
pub(pkg) struct PkgOnly { pub x: I64 }

pub fn leak_unit() -> PrivUnit uses [] {
    return PrivUnit::from_raw(1);
}
pub fn leak_reads(s: StateView<PrivState>) -> I64 reads [PrivState] uses [] {
    return s.v;
}
pub fn leak_uses() -> I64 uses [PrivEff] {
    return PrivEff.ping();
}
pub state PubState {
    pub inner: PkgOnly,
}
"#,
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_VISIBILITY_LEAK")
        .count();
    assert!(cnt >= 4, "expected >=4 E_VISIBILITY_LEAK, got {:?}", out.diagnostics);

    let _ = fs::remove_dir_all(&d);
}
