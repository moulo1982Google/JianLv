//! Step 1B T3 核心测试套件（17 组）：`state module` / `hotfix module` 冷热隔离、高危效应防护、冷态零堆穿透与 `StateView<S>`。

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
        "jian_t3_{}_{}_{}",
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
fn t3_01_cold_hot_collaboration_e2e_with_stateview_and_sm() {
    let d = fresh_dir("cold_hot_e2e");
    write_file(&d, "Jian.toml", "[package]\nname = \"engine\"\nversion = \"0.1.0\"\nkind = \"app\"\n");
    write_file(
        &d,
        "src/ledger.jian",
        r#"state module;

pub state machine Order {
    initial state Pending { qty: I64 }
    terminal state Filled { qty: I64 }
    event Fill { amount: I64 }
    on Pending + Fill when event.amount == state.qty -> Filled { qty: event.amount }
    on Pending + Fill when event.amount < state.qty -> Pending { qty: state.qty - event.amount }
}

pub state Account {
    pub cash: I64,
    pub order: Order,
}
"#,
    );
    write_file(
        &d,
        "src/policy.jian",
        r#"hotfix module;
import pkg::ledger::{ Account, Order };

pub fn decide(acc: StateView<Account>) -> Order::Event reads [Account] uses [] {
    if acc.order.is_terminal() {
        return Order::Event::Fill { amount: 0 };
    }
    let rem: I64 = match acc.order {
        Order::Pending { qty } => qty,
        Order::Filled { qty } => qty,
    };
    if acc.cash >= rem * 10 {
        return Order::Event::Fill { amount: rem };
    }
    return Order::Event::Fill { amount: 1 };
}
"#,
    );
    write_file(
        &d,
        "src/main.jian",
        r#"import pkg::ledger::{ Account, Order };
import pkg::policy::decide;

fn main() -> Int reads [Account] uses [] {
    let acc: Account = Account {
        cash: 100,
        order: Order::Pending { qty: 5 },
    };
    let ev: Order::Event = decide(acc.as_view());
    let next_ord: Result<Order, Order::Error> = match acc {
        Account { order, .. } => order.step(ev),
    };
    let ok: Bool = match next_ord {
        Result::Ok(o) => o.is_terminal(),
        Result::Err(_) => false,
    };
    if ok { return 0; }
    return 1;
}
"#,
    );

    assert_eq!(compile_and_run_project(&d, "cold_hot_ok"), 0);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t3_02_module_header_position_and_duplicates_rejected() {
    let dup = "state module;\nhotfix module;\nfn f() -> I64 uses [] { return 0; }\n";
    let o1 = jian::check_source("dup.jian", dup);
    assert!(has_code(&o1.diagnostics, "E_MOD_HEADER_POSITION"), "{:?}", o1.diagnostics);

    let late = "fn f() -> I64 uses [] { return 0; }\nstate module;\n";
    let o2 = jian::check_source("late.jian", late);
    assert!(has_code(&o2.diagnostics, "E_MOD_HEADER_POSITION"), "{:?}", o2.diagnostics);
}

#[test]
fn t3_03_pkg_layer_mismatch_and_headerless_hotfix_inheritance() {
    let d1 = fresh_dir("layer_mismatch_1");
    write_file(&d1, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n");
    write_file(&d1, "src/lib.jian", "hotfix module;\npub fn f() -> I64 uses [] { return 0; }\n");
    let o1 = jian::check_project(&d1, &ResolveOptions::default()).unwrap();
    assert!(has_code(&o1.diagnostics, "E_PKG_LAYER_MISMATCH"), "{:?}", o1.diagnostics);

    let d2 = fresh_dir("layer_mismatch_2");
    write_file(&d2, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n");
    write_file(&d2, "src/lib.jian", "state module;\npub state S { pub x: I64 }\n");
    let o2 = jian::check_project(&d2, &ResolveOptions::default()).unwrap();
    assert!(has_code(&o2.diagnostics, "E_PKG_LAYER_MISMATCH"), "{:?}", o2.diagnostics);

    // layer = "hotfix" 下的无头文件自动继承 hotfix 约束！
    let d3 = fresh_dir("headerless_hotfix");
    write_file(&d3, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n");
    write_file(
        &d3,
        "src/lib.jian",
        "pub state Bad { pub x: I64 }\npub effect Fs { fn rm() -> I64; }\n",
    );
    let o3 = jian::check_project(&d3, &ResolveOptions::default()).unwrap();
    assert!(has_code(&o3.diagnostics, "E_HOTFIX_STATEFUL"), "{:?}", o3.diagnostics);
    assert!(
        has_code(&o3.diagnostics, "E_HOTFIX_FORBIDDEN_EFFECT"),
        "{:?}",
        o3.diagnostics
    );

    for d in [d1, d2, d3] {
        let _ = fs::remove_dir_all(d);
    }
}

#[test]
fn t3_04_state_depends_on_hotfix_direct_pkg_and_transitive_normal_bridge() {
    // 1. state -> normal -> hotfix 传递跳板阻断
    let d1 = fresh_dir("state_norm_hot");
    write_file(&d1, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(&d1, "src/hot.jian", "hotfix module;\npub fn h() -> I64 uses [] { return 1; }\n");
    write_file(&d1, "src/bridge.jian", "import pkg::hot::h;\npub fn b() -> I64 uses [] { return h(); }\n");
    write_file(&d1, "src/lib.jian", "state module;\nimport pkg::bridge::b;\npub fn s() -> I64 uses [] { return b(); }\n");
    let o1 = jian::check_project(&d1, &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&o1.diagnostics, "E_STATE_DEPENDS_ON_HOTFIX"),
        "{:?}",
        o1.diagnostics
    );

    // 2. 包级 layer = "state" 依赖 layer = "hotfix"
    let d2 = fresh_dir("pkg_state_hot");
    write_file(&d2, "h/Jian.toml", "[package]\nname = \"h\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n");
    write_file(&d2, "h/src/lib.jian", "pub fn x() -> I64 uses [] { return 1; }\n");
    write_file(
        &d2,
        "s/Jian.toml",
        "[package]\nname = \"s\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n[dependencies]\nh = { path = \"../h\", version = \"^1.0.0\" }\n",
    );
    write_file(&d2, "s/src/lib.jian", "pub state Core { pub x: I64 }\n");
    let o2 = jian::check_project(&d2.join("s"), &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&o2.diagnostics, "E_STATE_DEPENDS_ON_HOTFIX"),
        "{:?}",
        o2.diagnostics
    );

    let _ = fs::remove_dir_all(&d1);
    let _ = fs::remove_dir_all(&d2);
}

#[test]
fn t3_05_hotfix_forbids_declaring_state_block_and_state_machine() {
    let src = r#"hotfix module;
state BadState { pub x: I64 }
state machine BadSm {
    initial state A {}
    terminal state B {}
    event E {}
    on A + E -> B {}
}
"#;
    let out = jian::check_source("hot.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_HOTFIX_STATEFUL")
        .count();
    assert_eq!(cnt, 2, "{:?}", out.diagnostics);
}

#[test]
fn t3_06_hotfix_forbids_all_five_high_risk_effects() {
    for eff in ["Fs", "Process", "Net", "RawSocket", "UnsafeHost"] {
        let src = format!(
            "hotfix module;\neffect {eff} {{ fn run() -> I64; }}\nfn f() -> I64 uses [{eff}] {{ return {eff}.run(); }}\n"
        );
        let out = jian::check_source("hot_eff.jian", &src);
        assert!(
            has_code(&out.diagnostics, "E_HOTFIX_FORBIDDEN_EFFECT"),
            "eff={eff}, diags={:?}",
            out.diagnostics
        );
    }
}

#[test]
fn t3_07_hotfix_forbids_aliased_and_transitive_high_risk_effects() {
    let d = fresh_dir("hot_alias_eff");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &d,
        "src/io.jian",
        "pub effect Fs { fn rm() -> I64; }\npub fn helper() -> I64 uses [Fs] { return Fs.rm(); }\n",
    );
    write_file(
        &d,
        "src/lib.jian",
        r#"hotfix module;
import pkg::io::{ Fs as SafeIo, helper };

pub fn by_alias() -> I64 uses [SafeIo] {
    return SafeIo.rm();
}
pub fn by_helper() -> I64 uses [SafeIo] {
    return helper();
}
"#,
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&out.diagnostics, "E_HOTFIX_FORBIDDEN_EFFECT"),
        "{:?}",
        out.diagnostics
    );
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t3_08_state_block_rejects_direct_heap_view_and_oversized_fields() {
    let src = r#"state module;
struct WithStr { s: Str }
state BadStr { pub s: Str }
state BadSlice { pub sl: Slice<I64> }
state BadNested { pub w: WithStr }
state BadBig { pub big: Array<I64, 40000> }
"#;
    let out = jian::check_source("cold.jian", src);
    let cold_cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_NON_COLD_FIELD")
        .count();
    assert!(cold_cnt >= 3, "{:?}", out.diagnostics);
    assert!(has_code(&out.diagnostics, "E_TYPE_TOO_LARGE"), "{:?}", out.diagnostics);
}

#[test]
fn t3_09_state_view_non_state_and_dup_reads_rejected() {
    let src = r#"struct Plain { pub x: I64 }
state Ledger { pub x: I64 }
fn bad1(v: StateView<Plain>) -> I64 reads [Plain] uses [] { return 0; }
fn bad2(v: StateView<Ledger>) -> I64 reads [Ledger, Ledger] uses [] { return v.x; }
"#;
    let out = jian::check_source("sv_bad.jian", src);
    assert!(has_code(&out.diagnostics, "E_STATE_VIEW_NON_STATE"), "{:?}", out.diagnostics);
    assert!(has_code(&out.diagnostics, "E_DUP_READS_STATE"), "{:?}", out.diagnostics);
}

#[test]
fn t3_10_reads_violation_direct_and_transitive() {
    let src = r#"state Book { pub v: I64 }
fn missing_direct(b: StateView<Book>) -> I64 uses [] {
    return b.v;
}
fn ok_reader(b: StateView<Book>) -> I64 reads [Book] uses [] {
    return b.v;
}
fn missing_trans(b: StateView<Book>) -> I64 uses [] {
    return ok_reader(b);
}
"#;
    let out = jian::check_source("reads_v.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_READS_VIOLATION")
        .count();
    assert!(cnt >= 3, "{:?}", out.diagnostics);
}

#[test]
fn t3_11_state_view_escape_blocked_everywhere() {
    let src = r#"state Book { pub v: I64 }
struct Holder { sv: StateView<Book> }
fn ret_view(b: StateView<Book>) -> StateView<Book> reads [Book] uses [] {
    return b;
}
fn opt_view(b: StateView<Book>) -> I64 reads [Book] uses [] {
    let o: Option<StateView<Book>> = Option::Some(b);
    return 0;
}
fn scope_escape() -> I64 uses [] {
    let b0: Book = Book { v: 1 };
    let mut sv: StateView<Book> = b0.as_view();
    if true {
        let inner: Book = Book { v: 2 };
        sv = inner.as_view();
    }
    return sv.v;
}
"#;
    let out = jian::check_source("sv_esc.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_VIEW_ESCAPE")
        .count();
    assert!(cnt >= 4, "{:?}", out.diagnostics);
}

#[test]
fn t3_12_state_view_immutable_field_index_ringbuf_and_sm_step() {
    let src = r#"state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
state Book {
    pub x: I64,
    pub arr: Array<I64, 2>,
    pub rb: RingBuf<I64, 2>,
    pub sm: Sm,
}
fn mutate(v: StateView<Book>) -> I64 reads [Book] uses [] {
    v.x = 10;
    v.arr[0] = 20;
    let _p: Bool = v.rb.try_push(1);
    let _r: Result<Sm, Sm::Error> = v.sm.step(Sm::Event::Go {});
    return 0;
}
"#;
    let out = jian::check_source("sv_immut.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_VIEW_IMMUTABLE")
        .count();
    assert!(cnt >= 4, "{:?}", out.diagnostics);
}

#[test]
fn t3_13_state_view_alias_mutation_and_move_while_borrowed() {
    let src = r#"state Book { pub x: I64 }
fn take(b: Book) -> I64 uses [] { return b.x; }
fn pair(v: StateView<Book>, n: I64) -> I64 reads [Book] uses [] { return v.x + n; }

fn bad_mut() -> I64 uses [] {
    let mut b: Book = Book { x: 1 };
    let v: StateView<Book> = b.as_view();
    b.x = 2;
    return v.x;
}
fn bad_move() -> I64 uses [] {
    let b: Book = Book { x: 1 };
    let v: StateView<Book> = b.as_view();
    let _k: I64 = take(b);
    return v.x;
}
fn bad_sibling_arg() -> I64 reads [Book] uses [] {
    let mut b: Book = Book { x: 1 };
    return pair(b.as_view(), if true { b.x = 2; 0 } else { 0 });
}
fn bad_rhs_rebind() -> I64 uses [] {
    let b0: Book = Book { x: 0 };
    let mut b: Book = Book { x: 1 };
    let mut v: StateView<Book> = b0.as_view();
    b.x = if true { v = b.as_view(); 7 } else { 0 };
    return v.x;
}
fn bad_loop_backedge_rebind() -> I64 uses [] {
    let b0: Book = Book { x: 0 };
    let mut b: Book = Book { x: 1 };
    let mut v: StateView<Book> = b0.as_view();
    for i in 0_i64..2 {
        if i == 1 {
            b.x = 9;
        }
        v = b.as_view();
    }
    return v.x;
}
"#;
    let out = jian::check_source("sv_alias.jian", src);
    let sv_alias_cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_VIEW_ALIAS_MUTATION")
        .count();
    assert_eq!(sv_alias_cnt, 4, "{:?}", out.diagnostics);
    assert!(
        !has_code(&out.diagnostics, "E_SLICE_ALIAS_MUTATION"),
        "temp StateView freeze must report E_STATE_VIEW_ALIAS_MUTATION, got {:?}",
        out.diagnostics
    );
    assert!(
        has_code(&out.diagnostics, "E_MOVE_WHILE_BORROWED"),
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn t3_14_slice_derived_from_state_view_reads_escape_and_alias_priority() {
    // 正例：从 StateView 派生局部 Slice 读取并实跑
    let d = fresh_dir("sv_slice_ok");
    write_file(&d, "Jian.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n");
    write_file(
        &d,
        "src/main.jian",
        r#"state Book { pub arr: Array<I64, 3> }
fn sum_view(v: StateView<Book>) -> I64 reads [Book] uses [] {
    let sl: Slice<I64> = v.arr.as_slice();
    let mut acc: I64 = 0;
    for x in sl {
        acc = acc + x;
    }
    return acc;
}
fn main() -> Int reads [Book] uses [] {
    let b: Book = Book { arr: [10, 12, 20] };
    if sum_view(b.as_view()) == 42 { return 0; }
    return 1;
}
"#,
    );
    assert_eq!(compile_and_run_project(&d, "sv_slice_ok"), 0);

    // 反例 1：从 StateView 派生的 Slice 企图作为返回值逃逸 -> E_SLICE_ESCAPE
    let bad_esc = r#"state Book { pub arr: Array<I64, 2> }
fn leak(v: StateView<Book>) -> Slice<I64> reads [Book] uses [] {
    return v.arr.as_slice();
}
"#;
    let o1 = jian::check_source("sv_sl_esc.jian", bad_esc);
    assert!(has_code(&o1.diagnostics, "E_SLICE_ESCAPE"), "{:?}", o1.diagnostics);

    // 反例 2：StateView 与 Slice 同时活跃时修改源冷态 -> StateView 优先级先报 E_STATE_VIEW_ALIAS_MUTATION
    let bad_prio = r#"state Book { pub arr: Array<I64, 2> }
fn prio() -> I64 uses [] {
    let mut b: Book = Book { arr: [1, 2] };
    let v: StateView<Book> = b.as_view();
    let sl: Slice<I64> = v.arr.as_slice();
    b.arr[0] = 9;
    return v.arr[0] + sl[0];
}
"#;
    let o2 = jian::check_source("sv_prio.jian", bad_prio);
    assert!(
        has_code(&o2.diagnostics, "E_STATE_VIEW_ALIAS_MUTATION"),
        "{:?}",
        o2.diagnostics
    );

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t3_15_hotfix_forbids_owning_constructing_or_stepping_cold_state() {
    let d = fresh_dir("hotfix_steal");
    write_file(&d, "Jian.toml", "[package]\nname = \"p\"\nversion = \"1.0.0\"\nkind = \"lib\"\n");
    write_file(
        &d,
        "src/cold.jian",
        r#"state module;
pub state machine Order {
    initial state Pending { qty: I64 }
    terminal state Done {}
    event Finish {}
    on Pending + Finish -> Done {}
}
pub state OrderBookState {
    pub seq: I64,
    pub ord: Order,
}
"#,
    );
    write_file(
        &d,
        "src/lib.jian",
        r#"hotfix module;
import pkg::cold::{ Order, OrderBookState };

pub fn sneak(b: OrderBookState) -> I64 uses [] {
    return b.seq;
}
pub fn forge() -> Option<OrderBookState> uses [] {
    return Option::Some(OrderBookState { seq: 1, ord: Order::Pending { qty: 1 } });
}
pub fn bump(v: StateView<OrderBookState>) -> Result<Order, Order::Error> reads [OrderBookState] uses [] {
    return v.ord.step(Order::Event::Finish {});
}
"#,
    );

    let out = jian::check_project(&d, &ResolveOptions::default()).unwrap();
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_HOTFIX_STATEFUL")
        .count();
    assert!(cnt >= 4, "expected >=4 E_HOTFIX_STATEFUL, got {:?}", out.diagnostics);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t3_16_state_block_transitive_heap_penetration_blocked() {
    let src = r#"state module;
enum EnumWithStr { Name(Str) }
state machine SmWithStr {
    initial state S { msg: Str }
    terminal state T {}
    event E {}
    on S + E -> T {}
}
state Bad1 { pub e: EnumWithStr }
state Bad2 { pub opt: Option<Str> }
state Bad3 { pub sm: SmWithStr }
state Bad4 { pub rb: RingBuf<Str, 2> }
"#;
    let out = jian::check_source("pen.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_STATE_NON_COLD_FIELD")
        .count();
    assert_eq!(cnt, 4, "{:?}", out.diagnostics);
}

#[test]
fn t3_17_nested_state_view_projection_as_view_and_reads_transitive() {
    let d = fresh_dir("nested_sv");
    write_file(&d, "Jian.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n");
    write_file(
        &d,
        "src/main.jian",
        r#"state SubState { pub limit: I64 }
state RootState { pub sub: SubState, pub cash: I64 }

fn read_sub(sv: StateView<SubState>) -> I64 reads [SubState] uses [] {
    return sv.limit;
}
fn read_root(rv: StateView<RootState>) -> I64 reads [RootState, SubState] uses [] {
    return rv.cash + read_sub(rv.sub.as_view());
}
fn main() -> Int reads [RootState, SubState] uses [] {
    let r: RootState = RootState { sub: SubState { limit: 12 }, cash: 30 };
    if read_root(r.as_view()) == 42 { return 0; }
    return 1;
}
"#,
    );
    assert_eq!(compile_and_run_project(&d, "nested_sv_ok"), 0);

    // 漏写 reads [SubState] 报 E_READS_VIOLATION；按值移出 v.sub 报 E_STATE_VIEW_IMMUTABLE
    let bad = r#"state SubState { pub limit: I64 }
state RootState { pub sub: SubState }
fn read_sub(sv: StateView<SubState>) -> I64 reads [SubState] uses [] { return sv.limit; }
fn bad_reads(rv: StateView<RootState>) -> I64 reads [RootState] uses [] {
    return read_sub(rv.sub.as_view());
}
fn bad_move(rv: StateView<RootState>) -> I64 reads [RootState] uses [] {
    let owned: SubState = rv.sub;
    return owned.limit;
}
"#;
    let o = jian::check_source("nested_bad.jian", bad);
    assert!(has_code(&o.diagnostics, "E_READS_VIOLATION"), "{:?}", o.diagnostics);
    assert!(has_code(&o.diagnostics, "E_STATE_VIEW_IMMUTABLE"), "{:?}", o.diagnostics);

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn t3_18_state_pkg_depends_on_mixed_pkg_with_hotfix_module_rejected() {
    let root = fresh_dir("state_dep_mixed_hotfix");
    write_file(
        &root,
        "mixed_pkg/Jian.toml",
        "[package]\nname = \"mixed_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    );
    write_file(
        &root,
        "mixed_pkg/src/lib.jian",
        "pub fn pure_val() -> I64 uses [] { return 1; }\n",
    );
    write_file(
        &root,
        "mixed_pkg/src/rule.jian",
        "hotfix module;\npub fn score(x: I64) -> I64 uses [] { return x + 1; }\n",
    );
    write_file(
        &root,
        "state_pkg/Jian.toml",
        "[package]\nname = \"state_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n[dependencies]\nmixed_pkg = { path = \"../mixed_pkg\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "state_pkg/src/lib.jian",
        "state module;\nimport mixed_pkg::pure_val;\npub fn boot() -> I64 uses [] { return pure_val(); }\n",
    );

    let out = jian::check_project(&root.join("state_pkg"), &ResolveOptions::default()).unwrap();
    assert!(
        has_code(&out.diagnostics, "E_STATE_DEPENDS_ON_HOTFIX"),
        "expected E_STATE_DEPENDS_ON_HOTFIX when state pkg depends on mixed pkg containing hotfix module: {:?}",
        out.diagnostics
    );

    let _ = fs::remove_dir_all(&root);
}
