//! `v0.2.0` 编译器核心模块边界与诊断覆盖率加固测试集。
//! 聚焦覆盖 `ast` / `types` / `checker_pat` / `manifest` / `pkg` / `checker` 的真实边界与诊断分支。

use jian::ast::{
    BinaryOp, ConstCap, EffectDecl, EnumDecl, FnDecl, Item, ModuleKind, ScalarBound,
    ScalarBoundKind, StateBlockDecl, StateMachineDecl, StructDecl, TypeRef, UnitDecl, Visibility,
};
use jian::diag::{Diagnostic, Span};
use jian::manifest::{parse_manifest, CompatBucket, LockFile, PkgKind, PkgLayer};
use jian::pkg::{
    build_lockfile, normalize_display_path, select_target_app, verify_lock_effects, ResolveOptions,
};
use jian::types::Ty;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("jian_cov_{}_{}_{}", std::process::id(), n, tag));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("create temp dir");
    p
}

fn write_file(dir: &Path, rel: &str, content: &str) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(p, content).expect("write file");
}

fn has_code(diags: &[Diagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

#[test]
fn cov_01_ast_and_types_display_and_edge_helpers() {
    let sp = Span::new(1, 1, 2);
    assert_eq!(Visibility::Private.as_str(), "private");
    assert_eq!(Visibility::PubPkg.as_str(), "pub(pkg)");
    assert_eq!(Visibility::Pub.as_str(), "pub");
    assert_eq!(ModuleKind::Normal.as_str(), "normal");
    assert_eq!(ModuleKind::State.as_str(), "state module");
    assert_eq!(ModuleKind::Hotfix.as_str(), "hotfix module");
    assert_eq!(PkgKind::App.as_str(), "app");
    assert_eq!(PkgKind::Lib.as_str(), "lib");

    let items = [
        Item::Effect(EffectDecl {
            vis: Visibility::Pub,
            name: "E".to_string(),
            methods: vec![],
            span: sp,
        }),
        Item::Fn(FnDecl {
            vis: Visibility::Private,
            is_const: false,
            is_async: false,
            name: "f".to_string(),
            type_params: vec![],
            params: vec![],
            ret_ty: TypeRef::Unit,
            effects: vec![],
            reads: vec![],
            requires: vec![],
            ensures: vec![],
            body: vec![],
            span: sp,
        }),
        Item::StateMachine(StateMachineDecl {
            vis: Visibility::PubPkg,
            derives: vec![],
            name: "Sm".to_string(),
            states: vec![],
            events: vec![],
            rules: vec![],
            span: sp,
        }),
        Item::Struct(StructDecl {
            vis: Visibility::Pub,
            derives: vec![],
            name: "St".to_string(),
            fields: vec![],
            span: sp,
        }),
        Item::StateBlock(StateBlockDecl {
            vis: Visibility::Pub,
            derives: vec![],
            name: "Sb".to_string(),
            fields: vec![],
            span: sp,
        }),
        Item::Enum(EnumDecl {
            vis: Visibility::Private,
            derives: vec![],
            name: "En".to_string(),
            variants: vec![],
            span: sp,
        }),
        Item::Unit(UnitDecl {
            vis: Visibility::Pub,
            name: "U".to_string(),
            scale: 4,
            scale_span: sp,
            suffix: Some(("u".to_string(), sp)),
            span: sp,
        }),
    ];
    let names: Vec<&str> = items.iter().map(Item::name).collect();
    assert_eq!(names, vec!["E", "f", "Sm", "St", "Sb", "En", "U"]);
    assert_eq!(items[0].vis(), Visibility::Pub);
    assert_eq!(items[2].vis(), Visibility::PubPkg);
    assert_eq!(items[6].span(), sp);

    // TypeRef 与 ScalarBound / BinaryOp 格式化
    let b_int = ScalarBound {
        neg: true,
        kind: ScalarBoundKind::Int {
            raw: 10,
            suffix: Some("i32".to_string()),
        },
        span: sp,
    };
    let b_fix = ScalarBound {
        neg: false,
        kind: ScalarBoundKind::Dec {
            int_part: "1".to_string(),
            frac_part: "25".to_string(),
            suffix: "px".to_string(),
        },
        span: sp,
    };
    assert_eq!(b_int.to_string(), "-10_i32");
    assert_eq!(b_fix.to_string(), "1.25_px");
    assert_eq!(TypeRef::Unit.to_string(), "Unit");
    assert_eq!(TypeRef::Bool.to_string(), "Bool");
    assert_eq!(TypeRef::Str.to_string(), "Str");
    assert_eq!(
        TypeRef::Named {
            name: "I32".to_string(),
            type_args: vec![],
            range: Some(Box::new((b_int.clone(), b_fix.clone()))),
            span: sp,
        }
        .to_string(),
        "I32<-10_i32..=1.25_px>"
    );
    assert_eq!(
        TypeRef::Qualified {
            segments: vec!["a".to_string(), "Price".to_string()],
            type_args: vec![],
            range: Some(Box::new((b_int, b_fix))),
            span: sp,
        }
        .to_string(),
        "a::Price<-10_i32..=1.25_px>"
    );
    assert_eq!(
        TypeRef::Option(Box::new(TypeRef::Bool)).to_string(),
        "Option<Bool>"
    );
    assert_eq!(
        TypeRef::Result(Box::new(TypeRef::Unit), Box::new(TypeRef::Str)).to_string(),
        "Result<Unit, Str>"
    );
    assert_eq!(
        TypeRef::Array(Box::new(TypeRef::Bool), ConstCap::Lit(4, sp)).to_string(),
        "Array<Bool, 4>"
    );
    assert_eq!(
        TypeRef::Slice(Box::new(TypeRef::Str)).to_string(),
        "Slice<Str>"
    );
    assert_eq!(
        TypeRef::FixedStr(ConstCap::Lit(8, sp)).to_string(),
        "FixedStr<8>"
    );
    assert_eq!(
        TypeRef::RingBuf(Box::new(TypeRef::Bool), ConstCap::Lit(2, sp)).to_string(),
        "RingBuf<Bool, 2>"
    );
    assert_eq!(
        TypeRef::StateView(
            Box::new(TypeRef::Qualified {
                segments: vec!["core".to_string(), "Book".to_string()],
                type_args: vec![],
                range: None,
                span: sp,
            }),
            sp
        )
        .to_string(),
        "StateView<core::Book>"
    );
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Rem,
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
        BinaryOp::And,
        BinaryOp::Or,
    ] {
        assert!(!op.as_str().is_empty());
    }

    // types.rs: fixed_price / fixed_qty / is_refined / display_with / U16 完整端到端
    assert!(!Ty::fixed_price().is_refined());
    assert!(!Ty::fixed_qty().is_refined());
    assert!(Ty::Bps { min: 0, max: 100 }.is_refined());
    let dmap = HashMap::new();
    assert_eq!(
        Ty::StateView("p::Book".to_string()).display_with(&dmap),
        "StateView<p::Book>"
    );
    assert_eq!(
        Ty::StateMachineEvent("p::Ord".to_string()).display_with(&dmap),
        "p::Ord::Event"
    );
    assert_eq!(Ty::Never.display_with(&dmap), "Never");
    assert_eq!(Ty::Bps { min: 0, max: 100 }.display_with(&dmap), "Bps<0..=100>");

    // 覆盖 U16 词法/类型/代码生成，以及热层嵌套 struct/enum 藏冷态与冷块穿透 struct-variant/Result/SM::Event
    let u16_src = r#"fn f(x: U16) -> U16 uses [] {
    let y: U16 = 42_u16;
    return x + y;
}
"#;
    let rust = jian::compile_to_rust("u16.jian", u16_src).unwrap().0;
    assert!(rust.contains("u16"), "{rust}");

    let pen_src = r#"state machine EvSm {
    initial state A {}
    terminal state B {}
    event Send { msg: Str }
    on A + Send -> B {}
}
enum StructVarStr {
    Msg { text: Str },
    Empty,
}
state BadCold {
    pub r: Result<I64, Str>,
    pub e: StructVarStr,
    pub ev: EvSm::Event,
}
"#;
    let pen = jian::check_source("pen_extra.jian", pen_src);
    let cnt = pen
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_NON_COLD_FIELD")
        .count();
    assert_eq!(cnt, 3, "{:?}", pen.diagnostics);

    // hotfix 禁止通过 struct / enum / Result 包装持有冷态或状态机（覆盖 types.rs contains_state_or_sm）
    let root = fresh_dir("hotfix_wrap_state");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    );
    write_file(
        &root,
        "src/cold.jian",
        r#"state module;
pub state Boxed { pub v: I64 }
pub state machine M {
    initial state I {}
    terminal state T {}
    event E {}
    on I + E -> T {}
}
pub struct WrapStruct { pub b: Boxed }
pub enum WrapEnum { Has(M), None }
"#,
    );
    write_file(
        &root,
        "src/hot.jian",
        r#"hotfix module;
import pkg::cold::WrapStruct;
import pkg::cold::WrapEnum;
import pkg::cold::Boxed;
pub fn bad1(w: WrapStruct) -> I64 uses [] { return 0; }
pub fn bad2(e: WrapEnum) -> I64 uses [] { return 0; }
pub fn bad3(r: Result<I64, Boxed>) -> I64 uses [] { return 0; }
"#,
    );
    write_file(&root, "src/lib.jian", "pub fn ok() -> I64 uses [] { return 1; }\n");
    let hout = jian::check_project(&root, &ResolveOptions::default()).unwrap();
    let hcnt = hout
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_HOTFIX_STATEFUL")
        .count();
    assert!(hcnt >= 3, "{:?}", hout.diagnostics);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cov_02_manifest_toml_parser_and_lockfile_error_matrix() {
    let cases: &[(&str, &str)] = &[
        // 禁构钩子（顶层表 / 键 / workspace / dependencies / override / 点分表）
        ("[build]\ncmd = \"x\"\n", "E_MANIFEST_FORBIDDEN_HOOK"),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nscripts = \"bad\"\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        (
            "[workspace]\nmembers = [\"a\"]\nhooks = \"bad\"\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../b\", build = \"x\" }\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override]\nfoo = { path = \"../b\", scripts = \"x\" }\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies.foo]\npath = \"../foo\"\nbuild = \"x\"\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override.foo]\npath = \"../foo\"\nhooks = \"x\"\n",
            "E_MANIFEST_FORBIDDEN_HOOK",
        ),
        // 未知顶层表、未知键、非法点分依赖/override 表名
        ("top_bad = \"x\"\n", "E_MANIFEST_UNKNOWN_KEY"),
        ("build = \"x\"\n", "E_MANIFEST_FORBIDDEN_HOOK"),
        ("[unknown_tbl]\na = \"1\"\n", "E_MANIFEST_UNKNOWN_KEY"),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nextra = \"x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        (
            "[workspace]\nmembers = [\"a\"]\nextra = \"x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies.a.b]\npath = \"../x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override.a.b]\npath = \"../x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies.foo]\npath = \"../foo\"\nfoo_extra = \"x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override.foo]\npath = \"../foo\"\nov_extra = \"x\"\n",
            "E_MANIFEST_UNKNOWN_KEY",
        ),
        // package 校验：缺字段、非法名/版本/kind/layer/entry/deny_duplicate_majors
        ("[package]\nname = \"1bad\"\nversion = \"1.0.0\"\nkind = \"lib\"\n", "E_MOD_INVALID_NAME"),
        ("[package]\nversion = \"1.0.0\"\nkind = \"lib\"\n", "E_MANIFEST_PARSE"),
        ("[package]\nname = \"a\"\nkind = \"lib\"\n", "E_MANIFEST_PARSE"),
        ("[package]\nname = \"a\"\nversion = \"not.semver\"\nkind = \"lib\"\n", "E_MANIFEST_INVALID_VERSION"),
        ("[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"bin\"\n", "E_MANIFEST_PARSE"),
        ("[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"bogus\"\n", "E_MANIFEST_PARSE"),
        ("[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nentry = \"src/a.txt\"\n", "E_MANIFEST_INVALID_PATH"),
        ("[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\nentry = 123\n", "E_MANIFEST_INVALID_PATH"),
        ("[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\ndeny_duplicate_majors = \"yes\"\n", "E_MANIFEST_PARSE"),
        // workspace 校验：members 类型错误与越界路径
        ("[workspace]\nmembers = \"not_arr\"\n", "E_MANIFEST_PARSE"),
        ("[workspace]\nmembers = [123]\n", "E_MANIFEST_PARSE"),
        ("[workspace]\nmembers = [\"../escape\"]\n", "E_MANIFEST_INVALID_PATH"),
        // dependencies / override 校验：非内联表、非法依赖名、path+git 并存、缺来源、非法版本/tag/rev/allow_effects
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = \"1.0.0\"\n",
            "E_MANIFEST_INVALID_DEP",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override]\nfoo = \"1.0.0\"\n",
            "E_MANIFEST_INVALID_DEP",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\n1bad = { path = \"../x\" }\n",
            "E_MOD_INVALID_NAME",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", git = \"https://example.com/a.git\", tag = \"v1\" }\n",
            "E_MANIFEST_INVALID_DEP",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { version = \"^1.0.0\" }\n",
            "E_MANIFEST_INVALID_DEP",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"\" }\n",
            "E_MANIFEST_INVALID_PATH",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", tag = \"v1\" }\n",
            "E_MANIFEST_INVALID_DEP",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", version = \"bad\" }\n",
            "E_MANIFEST_INVALID_VERSION",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", version = 123 }\n",
            "E_MANIFEST_INVALID_VERSION",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override]\nfoo = { path = \"../x\", version = \"bad\" }\n",
            "E_MANIFEST_INVALID_VERSION",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[override]\nfoo = { path = \"../x\", version = 123 }\n",
            "E_MANIFEST_INVALID_VERSION",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { git = \"https://example.com/a.git\", tag = \"-bad\" }\n",
            "E_MANIFEST_INVALID_GIT_URL",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { git = \"https://example.com/a.git\", rev = \"bad rev\" }\n",
            "E_MANIFEST_INVALID_GIT_URL",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", allow_effects = \"Console\" }\n",
            "E_MANIFEST_PARSE",
        ),
        (
            "[package]\nname = \"a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../x\", allow_effects = [123] }\n",
            "E_MANIFEST_PARSE",
        ),
        // TOML 语法边界：未闭合字符串、缺等号、空文档
        ("[package]\nname = \"unterminated\n", "E_MANIFEST_PARSE"),
        ("[package]\nname \"missing_eq\"\n", "E_MANIFEST_PARSE"),
        ("# comment only\n", "E_MANIFEST_PARSE"),
    ];
    for (idx, (src, exp)) in cases.iter().enumerate() {
        let res = parse_manifest(Path::new("Jian.toml"), src);
        let errs = res.expect_err(&format!("case #{idx} expected error {exp} for:\n{src}"));
        assert!(
            has_code(&errs, exp),
            "case #{idx} expected {exp}, got {errs:?}\nsrc:\n{src}"
        );
    }

    // 正例：点分表 `[dependencies.foo]`、`[override.bar]`、字符串转义、带注释与多段 inline table
    let ok_toml = r#"# 顶层注释
[package]
name = "demo"
version = "1.2.3"
kind = "app"

[dependencies.foo]
path = "../foo"
version = "=1.2.3"
allow_effects = ["Console"]

[override.foo]
path = "../foo_ov"
version = "1.2.3"
"#;
    let m = parse_manifest(Path::new("Jian.toml"), ok_toml).expect("valid dotted manifest");
    assert_eq!(m.dependencies.len(), 1);
    assert_eq!(m.overrides.len(), 1);

    // LockFile::parse 错误路径与转义渲染往返
    let lock_bad_cases: &[(&str, &str)] = &[
        ("lock_version = \"not_int\"\n", "E_MANIFEST_PARSE"),
        ("missing_ver = \"x\"\n", "E_MANIFEST_PARSE"),
        ("lock_version = 1\n[[unknown]]\nname = \"a\"\n", "E_MANIFEST_UNKNOWN_KEY"),
        ("lock_version = 1\n[[package]]\nversion = \"1.0.0\"\nbucket = \"1\"\n", "E_MANIFEST_PARSE"),
        ("lock_version = 1\n[[package]]\nname = \"a\"\nbucket = \"1\"\n", "E_MANIFEST_PARSE"),
        ("lock_version = 1\n[[package]]\nname = \"a\"\nversion = \"bad\"\nbucket = \"1\"\n", "E_MANIFEST_INVALID_VERSION"),
        ("lock_version = 1\n[[package]]\nname = \"a\"\nversion = \"1.0.0\"\nbucket = \"bad\"\n", "E_MANIFEST_INVALID_VERSION"),
    ];
    for (src, exp) in lock_bad_cases {
        let errs = LockFile::parse("Jian.lock", src).unwrap_err();
        assert!(has_code(&errs, exp), "expected {exp}, got {errs:?}");
    }
    let lf = LockFile {
        lock_version: 1,
        packages: vec![jian::manifest::LockPackage {
            name: "p".to_string(),
            version: jian::manifest::SemVer::parse("1.0.0").unwrap(),
            bucket: CompatBucket::Major(1),
            layer: PkgLayer::Mixed,
            source: "path:a\\\"b\nc\rd\te".to_string(),
            git_commit: None,
            content_sha256: "0".repeat(64),
            required_effects: vec![],
            dependencies: vec![],
        }],
    };
    let rendered = lf.render();
    let reparsed = LockFile::parse("Jian.lock", &rendered).expect("reparse escaped lock");
    assert_eq!(reparsed.packages[0].source, lf.packages[0].source);
}

#[test]
fn cov_03_pkg_graph_errors_git_rev_lock_drifts_and_target_selection() {
    let root = fresh_dir("pkg_cov");

    // 1. 缺 Jian.toml / 非 [package] 依赖 / 缺 src / 缺入口文件 / 目录冲突 / 非法子目录名 / 空 workspace
    let missing_dir = root.join("no_manifest");
    fs::create_dir_all(&missing_dir).unwrap();
    let e = jian::resolve_project_graph(&missing_dir, &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_MANIFEST_INVALID_PATH"), "{e:?}");

    write_file(&root, "empty_ws/Jian.toml", "[workspace]\nmembers = []\n");
    let e = jian::resolve_project_graph(&root.join("empty_ws"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_MANIFEST_PARSE"), "{e:?}");

    write_file(&root, "no_src/Jian.toml", "[package]\nname = \"no_src\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    let e = jian::resolve_project_graph(&root.join("no_src"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_MANIFEST_INVALID_PATH"), "{e:?}");

    write_file(&root, "no_entry/Jian.toml", "[package]\nname = \"no_entry\"\nversion = \"1.0.0\"\nkind = \"app\"\n");
    write_file(&root, "no_entry/src/helper.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    let e = jian::resolve_project_graph(&root.join("no_entry"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_MANIFEST_INVALID_PATH"), "{e:?}");

    write_file(&root, "bad_subdir/Jian.toml", "[package]\nname = \"bad_subdir\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "bad_subdir/src/lib.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    write_file(&root, "bad_subdir/src/1bad/a.jian", "pub fn y() -> I64 uses [] { return 2; }\n");
    let e = jian::resolve_project_graph(&root.join("bad_subdir"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_MOD_INVALID_NAME"), "{e:?}");

    // 2. override 期望版本与目标实际版本不符 -> E_PKG_VERSION_CONFLICT
    write_file(&root, "ov_dep/Jian.toml", "[package]\nname = \"d\"\nversion = \"1.2.0\"\nkind = \"lib\"\n");
    write_file(&root, "ov_dep/src/lib.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    write_file(
        &root,
        "ov_bad/Jian.toml",
        "[package]\nname = \"ov_bad\"\nversion = \"0.1.0\"\nkind = \"app\"\n[override]\nd = { path = \"../ov_dep\", version = \"1.9.0\" }\n",
    );
    write_file(&root, "ov_bad/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let e = jian::resolve_project_graph(&root.join("ov_bad"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e, "E_PKG_VERSION_CONFLICT"), "{e:?}");

    // 3. Git rev 精确 commit 检出 + 错误 Git ref 失败路径
    let repo = root.join("rev_repo");
    write_file(&repo, "Jian.toml", "[package]\nname = \"rev_dep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&repo, "src/lib.jian", "pub fn v() -> I64 uses [] { return 9; }\n");
    let git_run = |args: &[&str]| -> String {
        let out = Command::new("git").args(args).current_dir(&repo).output().expect("git");
        assert!(out.status.success(), "{:?}: {}", args, String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    git_run(&["init", "-q"]);
    git_run(&["config", "user.email", "t@jian.dev"]);
    git_run(&["config", "user.name", "t"]);
    git_run(&["add", "."]);
    git_run(&["commit", "-q", "-m", "init"]);
    let sha = git_run(&["rev-parse", "HEAD"]);
    let repo_norm = normalize_display_path(&repo);
    let repo_url = if repo_norm.starts_with('/') {
        format!("file://{repo_norm}")
    } else {
        format!("file:///{repo_norm}")
    };

    write_file(
        &root,
        "rev_app/Jian.toml",
        &format!(
            "[package]\nname = \"rev_app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nrev_dep = {{ git = \"{repo_url}\", rev = \"{sha}\", version = \"^1.0.0\" }}\n"
        ),
    );
    write_file(&root, "rev_app/src/main.jian", "import rev_dep::v;\nfn main() -> Int uses [] { let _x: I64 = v(); return 0; }\n");
    let cache = root.join("git_cache");
    let g_ok = jian::check_project(
        &root.join("rev_app"),
        &ResolveOptions {
            cache_dir: Some(cache.clone()),
            ..ResolveOptions::default()
        },
    )
    .unwrap();
    assert!(!g_ok.has_errors(), "{:?}", g_ok.diagnostics);
    assert!(g_ok.graph.packages[0].entry_module_index().is_some());
    assert!(g_ok.graph.packages[1].entry_module_index().is_some());

    // select_target_app 异常路径（未知包名、选中 lib 包）
    let e_unk = select_target_app(&g_ok.graph, Some("nonexistent")).unwrap_err();
    assert!(has_code(&e_unk, "E_WORKSPACE_AMBIGUOUS_TARGET"), "{e_unk:?}");
    let e_lib = select_target_app(&g_ok.graph, Some("rev_dep")).unwrap_err();
    assert!(has_code(&e_lib, "E_WORKSPACE_AMBIGUOUS_TARGET"), "{e_lib:?}");

    // `--frozen` 锁文件多类漂移：包数量不一致、缺包、版本不匹配、依赖边变化、效应漂移
    let base_lock = build_lockfile(&g_ok.graph, &g_ok.pkg_required_effects);
    let mut short_lock = base_lock.clone();
    short_lock.packages.pop();
    fs::write(&g_ok.graph.lock_path, short_lock.render()).unwrap();
    let e = jian::resolve_project_graph(
        &root.join("rev_app"),
        &ResolveOptions {
            frozen: true,
            cache_dir: Some(cache.clone()),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e, "E_LOCK_OUTDATED"), "{e:?}");

    let mut wrong_name = base_lock.clone();
    wrong_name.packages[0].name = "other_pkg".to_string();
    fs::write(&g_ok.graph.lock_path, wrong_name.render()).unwrap();
    let e = jian::resolve_project_graph(
        &root.join("rev_app"),
        &ResolveOptions {
            frozen: true,
            cache_dir: Some(cache.clone()),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e, "E_LOCK_OUTDATED"), "{e:?}");

    let mut wrong_ver = base_lock.clone();
    wrong_ver.packages[0].version = jian::manifest::SemVer::parse("1.9.9").unwrap();
    fs::write(&g_ok.graph.lock_path, wrong_ver.render()).unwrap();
    let e = jian::resolve_project_graph(
        &root.join("rev_app"),
        &ResolveOptions {
            frozen: true,
            cache_dir: Some(cache.clone()),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e, "E_LOCK_OUTDATED"), "{e:?}");

    let mut wrong_deps = base_lock.clone();
    wrong_deps.packages[1].dependencies = vec!["ghost@1.0.0".to_string()];
    fs::write(&g_ok.graph.lock_path, wrong_deps.render()).unwrap();
    let e = jian::resolve_project_graph(
        &root.join("rev_app"),
        &ResolveOptions {
            frozen: true,
            cache_dir: Some(cache.clone()),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e, "E_LOCK_OUTDATED"), "{e:?}");

    fs::write(&g_ok.graph.lock_path, base_lock.render()).unwrap();
    let mut drifted_effs: HashMap<usize, Vec<String>> = HashMap::new();
    drifted_effs.insert(g_ok.graph.packages[0].id, vec!["Console".to_string()]);
    let e = verify_lock_effects(&g_ok.graph, &drifted_effs).unwrap_err();
    assert!(has_code(&e, "E_LOCK_HASH_MISMATCH"), "{e:?}");
    fs::remove_file(&g_ok.graph.lock_path).unwrap();
    let e = verify_lock_effects(&g_ok.graph, &drifted_effs).unwrap_err();
    assert!(has_code(&e, "E_LOCK_OUTDATED"), "{e:?}");

    write_file(
        &root,
        "bad_ref_app/Jian.toml",
        &format!(
            "[package]\nname = \"bad_ref_app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nrev_dep = {{ git = \"{repo_url}\", tag = \"no_such_tag\" }}\n"
        ),
    );
    write_file(&root, "bad_ref_app/src/main.jian", "fn main() -> Int uses [] { return 0; }\n");
    let e = jian::resolve_project_graph(
        &root.join("bad_ref_app"),
        &ResolveOptions {
            cache_dir: Some(cache),
            ..ResolveOptions::default()
        },
    )
    .unwrap_err();
    assert!(has_code(&e, "E_MANIFEST_INVALID_GIT_URL"), "{e:?}");

    // 4. 离线 vendor 无 version 前缀回退匹配、vendor 包名冒名拦截、以及工作区成员缺 Jian.toml / 非 [package]
    write_file(
        &root,
        "v_fallback/Jian.toml",
        "[package]\nname = \"v_fallback\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nvdep = { path = \"../missing_upstream\" }\n",
    );
    write_file(&root, "v_fallback/src/main.jian", "import vdep::ok;\nfn main() -> Int uses [] { let _x: I64 = ok(); return 0; }\n");
    write_file(&root, "v_fallback/vendor/vdep-b1/Jian.toml", "[package]\nname = \"vdep\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&root, "v_fallback/vendor/vdep-b1/src/lib.jian", "pub fn ok() -> I64 uses [] { return 1; }\n");
    let v_ok = jian::check_project(&root.join("v_fallback"), &ResolveOptions::default()).unwrap();
    assert!(!v_ok.has_errors(), "{:?}", v_ok.diagnostics);

    // vendor 目录内包名与依赖名不符 -> E_MANIFEST_INVALID_DEP
    write_file(&root, "v_fallback/vendor/vdep-b1/Jian.toml", "[package]\nname = \"spoofed\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    let e_vspoof = jian::resolve_project_graph(&root.join("v_fallback"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e_vspoof, "E_MANIFEST_INVALID_DEP"), "{e_vspoof:?}");

    // 工作区成员缺 Jian.toml -> E_MANIFEST_INVALID_PATH；成员非 [package] -> E_MANIFEST_PARSE
    write_file(&root, "ws_missing_m/Jian.toml", "[workspace]\nmembers = [\"m1\"]\n");
    fs::create_dir_all(root.join("ws_missing_m/m1")).unwrap();
    let e_wm = jian::resolve_project_graph(&root.join("ws_missing_m"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e_wm, "E_MANIFEST_INVALID_PATH"), "{e_wm:?}");

    write_file(&root, "ws_nested_ws/Jian.toml", "[workspace]\nmembers = [\"m1\"]\n");
    write_file(&root, "ws_nested_ws/m1/Jian.toml", "[workspace]\nmembers = [\"sub\"]\n");
    let e_wn = jian::resolve_project_graph(&root.join("ws_nested_ws"), &ResolveOptions::default()).unwrap_err();
    assert!(has_code(&e_wn, "E_MANIFEST_PARSE"), "{e_wn:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cov_04_checker_pat_intervals_sm_event_match_and_rebind_scan() {
    let pat_src = r#"state machine Ev {
    initial state A {}
    terminal state B {}
    event Go { n: I64 }
    event Stop {}
    on A + Go -> B {}
    on A + Stop -> B {}
}
fn ok_intervals(x: I32<0..=10>, u: Unit, ev: Ev::Event) -> I64 uses [] {
    let a: I64 = match x {
        0..=3 => 1,
        4..=7 => 2,
        6..=10 => 3,
    };
    let b: I64 = match u {
        _ => 1,
    };
    let c: I64 = match ev {
        Ev::Event::Go { n } => n,
        Ev::Event::Stop {} => 0,
    };
    return a + b + c;
}
fn missing_mid(x: I32<0..=10>) -> I64 uses [] {
    return match x {
        0..=3 => 1,
        6..=10 => 2,
    };
}
fn missing_hi(x: I32<0..=10>) -> I64 uses [] {
    return match x {
        0..=5 => 1,
    };
}
fn missing_ev(ev: Ev::Event) -> I64 uses [] {
    return match ev {
        Ev::Event::Go { n } => n,
    };
}
"#;
    let out = jian::check_source("pat_cov.jian", pat_src);
    let non_ex = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_MATCH_NON_EXHAUSTIVE")
        .count();
    assert_eq!(non_ex, 3, "{:?}", out.diagnostics);

    let rebind_src = r#"struct Pair { pub a: I64, pub b: I64 }
fn take2(x: I64, y: I64) -> I64 uses [] { return x + y; }
fn loop_rebind_all() -> I64 uses [] {
    let a0: Array<I64, 2> = [1, 2];
    let mut a1: Array<I64, 2> = [3, 4];
    let mut sl: Slice<I64> = a0.as_slice();
    let mut opt_sl: Option<Slice<I64>> = Option::Some(a0.as_slice());
    let mut idx_arr: Array<I64, 2> = [0, 1];
    for i in 0_i64..3 {
        if i == 0 {
            let mut local_s: Slice<I64> = a1.as_slice();
            local_s = a1.as_slice();
            sl = local_s;
            continue;
        } else if i == 1 {
            opt_sl = Option::Some(a1.as_slice());
            let _p: Pair = Pair { a: take2(1, 2), b: idx_arr[0] };
            let _arr: Array<I64, 2> = [1, 2];
            let _rep: Array<I64, 2> = [1; 2];
            idx_arr[0] = 5;
            for v in a0.as_slice() {
                let _k: I64 = v;
            }
            let _m: I64 = match opt_sl {
                Option::Some(s) => {
                    sl = s;
                    0
                },
                Option::None => 0,
            };
            break;
        } else {
            a1[0] = 99;
        }
    }
    return sl[0];
}
"#;
    let rout = jian::check_source("rebind_cov.jian", rebind_src);
    assert!(
        has_code(&rout.diagnostics, "E_SLICE_ALIAS_MUTATION"),
        "{:?}",
        rout.diagnostics
    );
}

#[test]
fn cov_05_checker_decl_contract_range_and_literal_diagnostics() {
    let s1 = r#"effect E1 { fn ping(x: I64) -> I64; fn ping(x: I64) -> I64; }
effect E1 { fn pong() -> I64; }
struct S { pub a: I64, pub a: I64 }
state Sb { pub a: I64, pub a: I64 }
state machine M { initial state I {} terminal state T {} event Go {} on I + Go -> T {} }
state machine M { initial state I {} terminal state T {} event Go {} on I + Go -> T {} }

fn dup_fn(a: I64, a: I64) -> I64 uses [GhostEff]
    requires 123
    requires false
    requires if true { return false; } else { false }
    ensures 456
    ensures false
{
    let _u: I64 = ghost_fn();
    let _e: I64 = E1.missing();
    let _ea: I64 = E1.ping();
    let st: S = S { a: 1 };
    let _f: I64 = st.missing;
    let sb: Sb = Sb { a: 1 };
    let _sf: I64 = sb.missing;
    ghost_var = 1;
    break;
    continue;
    return a;
}
fn dup_fn() -> I64 uses [] { return 0; }
fn arity_bad() -> I64 uses [] { return dup_fn(1, 2, 3); }
"#;
    let o1 = jian::check_source("decl_err.jian", s1);
    for code in [
        "E_DUP_EFFECT",
        "E_DUP_EFFECT_METHOD",
        "E_DUP_FIELD",
        "E_DUP_SM",
        "E_DUP_FN",
        "E_DUP_PARAM",
        "E_UNKNOWN_EFFECT",
        "E_UNKNOWN_EFFECT_METHOD",
        "E_UNKNOWN_FN",
        "E_UNKNOWN_FIELD",
        "E_UNKNOWN_IDENT",
        "E_ARG_COUNT",
        "E_CONTRACT_TYPE",
        "E_CONTRACT_UNSAT",
        "E_LOOP_CONTROL_OUTSIDE",
        "E_FORBIDDEN_CONTROL_FLOW",
    ] {
        assert!(has_code(&o1.diagnostics, code), "missing {code} in {:?}", o1.diagnostics);
    }

    let s2 = r#"fn range_errs(
    a: I32<10..=5>,
    b: Bps<200..=100>,
    c: I8<-200..=10>,
    d: U8<-1..=10>,
    e: Price<10.0_px..=5.0_px>,
    f: Price<0.123456789_px..=1.0_px>,
    g: Price<99999999999999999999.0_px..=100000000000000000000.0_px>,
    h: UnknownTy,
    wide: I32<0..=20>,
    neg_min: I64<-9223372036854775808..=0>,
    neg_px: Price<-10.0_px..=10.0_px>,
) -> I64 uses [] {
    let _sub: I32<0..=10> = wide;
    let _pt: I32<5..=5> = 6_i32;
    let _neg_ov: I64 = -neg_min;
    let _neg_p: Price = -neg_px;
    let _ov_i8: I8 = 200_i8;
    let _ov_u8: U8 = 300_u8;
    let _ov_i16: I16 = 40000_i16;
    let _ov_u16: U16 = 70000_u16;
    let _ov_i32: I32 = 3000000000_i32;
    let _ov_u32: U32 = 5000000000_u32;
    let _ov_u64: U64 = 19999999999999999999_u64;
    let _ov_px: Price = 99999999999999999999.0_px;
    let _bp: Price<0.0_px..=10.0_px> = 20.0_px;
    return 0;
}
"#;
    let o2 = jian::check_source("range_err.jian", s2);
    for code in [
        "E_INVALID_RANGE",
        "E_PARSE_UNKNOWN_TYPE",
        "E_RANGE_VIOLATION",
        "E_RANGE_OVERFLOW",
        "E_INT_LITERAL_RANGE",
        "E_FIXED_PRECISION",
        "E_FIXED_OVERFLOW",
    ] {
        assert!(has_code(&o2.diagnostics, code), "missing {code} in {:?}", o2.diagnostics);
    }
}

#[test]
fn cov_06_checker_expr_containers_sm_and_pattern_diagnostics() {
    let s1 = r#"state Book { pub arr: Array<RingBuf<I64, 2>, 2> }
fn expr_errs(v: StateView<Book>) -> I64 reads [Book] uses [] {
    let _add: I64 = true + false;
    let _mul: Price = 1.0_px * 2.0_px;
    let _div: I64 = "a" / 2;
    let _div2: Price = 1.0_px / 2.0_qty;
    let _rem: I64 = true % false;
    let _cmp: Bool = true < false;
    let _not: Bool = !123;
    let _neg: I64 = -true;
    if 123 { return 1; }
    let _ife: I64 = if 123 { 1 } else { 2 };
    for x in 123 { let _k: I64 = x; }
    let arr: Array<I64, 2> = [1, 2];
    let _bi1: I64 = arr[true];
    let _bi2: I64 = 123[0];
    let _c1: Array<I64, 0> = [];
    let _c2: FixedStr<0> = FixedStr<0>::empty();
    let _c3: RingBuf<I64, 0> = RingBuf<I64, 0>::new();
    let _a1: Bool = (Option::None == Option::None);
    let _a2: Bool = (Result::Ok(1) == Result::Ok(1));
    let _a3: U64 = FixedStr::empty().len();
    let _a4: U64 = RingBuf::new().len();
    let _w1: Option<I64> = Option::Some(1, 2);
    let _w2: Result<I64, I64> = Result::Ok();
    let _w3: Result<I64, I64> = Result::Err();
    let _w4: Option<FixedStr<4>> = FixedStr<4>::from_str();
    let _w5: Option<FixedStr<4>> = FixedStr<4>::from_ascii();
    let _w6: RingBuf<I64, 2> = RingBuf<I64, 2>::new(1);
    let _w7: I32 = I32::from();
    let _w8: Option<I32> = I32::try_from();
    let _w9: I32 = I32<I64>::from(1);
    let _w10: Price = Price::from_raw();
    let _w11: Option<Price> = Price::from_int();
    let _w12: Price = Price::bogus();
    let _w13: I64 = arr.get();
    let _w14: Option<Slice<I64>> = arr.slice(0_u64);
    let _w15: I64 = arr.bogus();
    let mut rb_arr: Array<RingBuf<I64, 2>, 2> = [RingBuf<I64, 2>::new(), RingBuf<I64, 2>::new()];
    let _mv1: Option<RingBuf<I64, 2>> = rb_arr.get(0_u64);
    let sl_rb: Slice<RingBuf<I64, 2>> = rb_arr.as_slice();
    let _mv2: Option<RingBuf<I64, 2>> = sl_rb.get(0_u64);
    let _mv3: RingBuf<I64, 2> = v.arr[0_u64];
    let _s_oob: I64 = state.x;
    let _e_oob: I64 = event.x;
    return 0;
}
"#;
    let o1 = jian::check_source("expr_err.jian", s1);
    for code in [
        "E_TYPE_MISMATCH",
        "E_INVALID_CAPACITY",
        "E_TYPE_ANNOTATION_NEEDED",
        "E_ARG_COUNT",
        "E_UNKNOWN_METHOD",
        "E_MOVE_OUT_OF_CONTAINER",
        "E_STATE_VIEW_IMMUTABLE",
        "E_SM_SCOPE",
    ] {
        assert!(has_code(&o1.diagnostics, code), "missing {code} in {:?}", o1.diagnostics);
    }

    let s2 = r#"state machine BadSm1 {
    initial terminal state Both {}
    initial state S1 { x: I64, x: I64 }
    state S1 { y: I64 }
    terminal state End { z: I64 }
    event E1 { a: I64, a: I64 }
    event E1 { b: I64 }
    on NoState + E1 -> End { z: 1 }
    on S1 + NoEv -> End { z: 1 }
    on S1 + E1 -> NoTo { z: 1 }
    on End + E1 -> End { z: 1 }
    on S1 + E1 when 123 -> End { z: event.missing, z: 2, extra: 3 }
    on S1 + E1 -> End {}
    deny End + E1;
    deny NoState + E1;
    deny S1 + NoEv;
    deny S1 + E1;
}
state machine NoInit {
    state A {}
    terminal state B {}
    event E {}
    on A + E -> B {}
}
"#;
    let o2 = jian::check_source("sm_err.jian", s2);
    for code in [
        "E_SM_INVALID_STATE_FLAGS",
        "E_SM_INITIAL_STATE",
        "E_SM_DUP_STATE",
        "E_SM_DUP_EVENT",
        "E_SM_DUP_FIELD",
        "E_SM_UNKNOWN_STATE",
        "E_SM_UNKNOWN_EVENT",
        "E_SM_TERMINAL_TRANSITION",
        "E_SM_DUPLICATE_TRANSITION",
        "E_SM_EXTRA_FIELD",
        "E_SM_MISSING_FIELD",
        "E_SM_UNKNOWN_FIELD",
        "E_TYPE_MISMATCH",
    ] {
        assert!(has_code(&o2.diagnostics, code), "missing {code} in {:?}", o2.diagnostics);
    }

    let s3 = r#"struct P { pub a: I64, pub b: I64 }
state Sb { pub v: I64 }
enum En { U, T(I64, I64), S { k: I64 } }
state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
fn pat_errs(p: P, sb: Sb, en: En, sm: Sm, ev: Sm::Event, x: I64, opt: Option<I64>, res: Result<I64, I64>) -> I64 uses [] {
    let _e1: En = En::Missing;
    let _e2: En = En::T(1);
    let _e3: Sm = Sm::Missing {};
    let _e4: Sm::Event = Sm::Event::Missing {};
    let _e5: Sm::Error = Sm::Error::Missing {};
    let _e6: Sm::Error = Sm::Error::Denied { state: "A", event: "Go" };
    let _m1: I64 = match p { P { a: v, b: v } => v };
    let _m2: I64 = match sb { Sb { v } => v };
    let _m3: I64 = match en {
        En::Missing => 0,
        En::T(a) => a,
        En::MissingT(a) => a,
        En::MissingS { k } => k,
        true => 1,
        _ => 2,
    };
    let _m4: I64 = match sm {
        Sm::Missing {} => 0,
        P { a, b } => a + b,
        _ => 1,
    };
    let _m5: I64 = match ev {
        Sm::Event::Missing {} => 0,
        _ => 1,
    };
    let _m6: I64 = match x {
        10..=5 => 0,
        true => 1,
        _ => 2,
    };
    let _m7: I64 = match opt {
        Option::Some(a, b) => a + b,
        Option::Ghost => 0,
        _ => 1,
    };
    let _m8: I64 = match res {
        Result::Ok(a, b) => a + b,
        Result::Err(a, b) => a + b,
        Result::Ghost => 0,
        _ => 1,
    };
    return 0;
}
"#;
    let o3 = jian::check_source("pat_err.jian", s3);
    for code in [
        "E_PAT_DUP_BINDING",
        "E_UNKNOWN_VARIANT",
        "E_SM_UNKNOWN_STATE",
        "E_SM_UNKNOWN_EVENT",
        "E_ARG_COUNT",
        "E_TYPE_MISMATCH",
        "E_INVALID_RANGE",
    ] {
        assert!(has_code(&o3.diagnostics, code), "missing {code} in {:?}", o3.diagnostics);
    }
}
