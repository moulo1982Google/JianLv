//! Step 1B T4 核心测试套件（21 组）：一等 `state machine` 类型化、三档所有权与全覆盖控制流敏感 Move 检查器。

use jian::diag::Diagnostic;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_t4_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn has_code(diags: &[Diagnostic], code: &str) -> bool {
    diags.iter().any(|d| d.code == code)
}

fn compile_and_run_single(src: &str, tag: &str) -> i32 {
    let (rust_code, _) = jian::compile_to_rust_bin(&format!("{tag}.jian"), src)
        .unwrap_or_else(|e| panic!("compile_to_rust_bin failed for {tag}: {e:?}"));
    let tmp = fresh_dir(tag);
    let rs = tmp.join("main.rs");
    let exe = tmp.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs, &rust_code).expect("write rs");
    // 故意使用裸 `rustc -D warnings`（默认 Edition 2015）验证只读 match 与全部生成代码 Edition 无关！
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
        "rustc -D warnings failed for {tag}:\n{}\n--- code ---\n{rust_code}",
        String::from_utf8_lossy(&out.stderr)
    );
    let st = Command::new(&exe).status().expect("run exe");
    let _ = fs::remove_dir_all(&tmp);
    st.code().unwrap_or(-1)
}

const ORDER_SM: &str = r#"state machine Order {
    initial state Pending { qty: Qty }
    state Accepted { sys_id: Str, leaves: Qty }
    state PendingCancel { sys_id: Str, leaves: Qty }
    terminal state Filled { sys_id: Str, filled: Qty }

    event Ack { sys_id: Str }
    event ReqCancel {}
    event CancelRej { code: I32 }
    event Fill { fill_qty: Qty }

    on Pending + Ack -> Accepted { sys_id: event.sys_id, leaves: state.qty }
    deny Pending + ReqCancel;
    deny Pending + CancelRej;
    deny Pending + Fill;

    on Accepted + ReqCancel -> PendingCancel { sys_id: state.sys_id, leaves: state.leaves }
    on Accepted + Fill when event.fill_qty < state.leaves -> Accepted { sys_id: state.sys_id, leaves: state.leaves - event.fill_qty }
    on Accepted + Fill when event.fill_qty == state.leaves -> Filled { sys_id: state.sys_id, filled: event.fill_qty }
    deny Accepted + Ack;
    deny Accepted + CancelRej;

    on PendingCancel + CancelRej -> Accepted { sys_id: state.sys_id, leaves: state.leaves }
    deny PendingCancel + Ack;
    deny PendingCancel + ReqCancel;
    deny PendingCancel + Fill;
}
"#;

#[test]
fn t4_01_first_class_state_machine_full_lifecycle_e2e() {
    let src = format!(
        r#"{ORDER_SM}

fn main() -> Int uses [] {{
    let o0: Order = Order::Pending {{ qty: 5.0_qty }};
    if o0.is_terminal() {{ return 10; }}

    let r1: Result<Order, Order::Error> = o0.step(Order::Event::Ack {{ sys_id: "ORD1" }});
    let o1: Order = match r1 {{
        Result::Ok(o) => o,
        Result::Err(_) => {{ return 11; }},
    }};
    let r2: Result<Order, Order::Error> = o1.step(Order::Event::ReqCancel {{}});
    let o2: Order = match r2 {{
        Result::Ok(o) => o,
        Result::Err(_) => {{ return 12; }},
    }};
    let r3: Result<Order, Order::Error> = o2.step(Order::Event::CancelRej {{ code: 26_i32 }});
    let o3: Order = match r3 {{
        Result::Ok(o) => o,
        Result::Err(_) => {{ return 13; }},
    }};
    let r4: Result<Order, Order::Error> = o3.step(Order::Event::Fill {{ fill_qty: 2.0_qty }});
    let o4: Order = match r4 {{
        Result::Ok(o) => o,
        Result::Err(_) => {{ return 14; }},
    }};
    let r5: Result<Order, Order::Error> = o4.step(Order::Event::Fill {{ fill_qty: 3.0_qty }});
    let o5: Order = match r5 {{
        Result::Ok(o) => o,
        Result::Err(_) => {{ return 15; }},
    }};
    if !o5.is_terminal() {{ return 16; }}

    let final_qty: Qty = match o5 {{
        Order::Filled {{ filled, .. }} => filled,
        _ => 0,
    }};
    if final_qty != 3.0_qty {{ return 17; }}

    let after: Result<Order, Order::Error> = o5.step(Order::Event::ReqCancel {{}});
    let is_term_err: Bool = match after {{
        Result::Ok(_) => false,
        Result::Err(Order::Error::TerminalState {{ state }}) => state == "Filled",
        Result::Err(_) => false,
    }};
    if !is_term_err {{ return 18; }}

    let o_deny: Order = Order::Pending {{ qty: 1.0_qty }};
    let denied: Result<Order, Order::Error> = o_deny.step(Order::Event::ReqCancel {{}});
    let is_denied: Bool = match denied {{
        Result::Ok(_) => false,
        Result::Err(Order::Error::Denied {{ state, event }}) => state == "Pending" && event == "ReqCancel",
        Result::Err(_) => false,
    }};
    if is_denied {{ return 0; }}
    return 19;
}}
"#
    );
    assert_eq!(compile_and_run_single(&src, "t4_01_sm_e2e"), 0);
}

#[test]
fn t4_02_state_machine_as_param_return_option_struct_and_state_field_e2e() {
    let src = r#"state machine Gate {
    initial state Closed { id: I64 }
    terminal state Opened { id: I64 }
    event Open {}
    on Closed + Open -> Opened { id: state.id }
}
struct Wrap { pub g: Gate }
state Ledger { pub g: Gate, pub tag: I64 }

fn advance(g: Gate) -> Option<Gate> uses [] {
    return match g.step(Gate::Event::Open {}) {
        Result::Ok(next) => Option::Some(next),
        Result::Err(_) => Option::None,
    };
}
fn main() -> Int uses [] {
    let w: Wrap = Wrap { g: Gate::Closed { id: 7 } };
    let next_opt: Option<Gate> = match w {
        Wrap { g } => advance(g),
    };
    let g2: Gate = match next_opt {
        Option::Some(x) => x,
        Option::None => { return 2; },
    };
    let led: Ledger = Ledger { g: g2, tag: 99 };
    if led.g.is_terminal() && led.tag == 99 { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(src, "t4_02_sm_wrap"), 0);
}

#[test]
fn t4_03_state_machine_reserved_names_event_and_error_rejected() {
    let src = r#"state machine Bad {
    initial state Event {}
    terminal state Error {}
    event Event {}
    on Event + Event -> Error {}
}
"#;
    let out = jian::check_source("sm_res.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_SM_RESERVED_NAME")
        .count();
    assert_eq!(cnt, 3, "{:?}", out.diagnostics);
}

#[test]
fn t4_04_constructing_non_initial_state_rejected() {
    let src = format!(
        "{ORDER_SM}\nfn bad() -> Order uses [] {{ return Order::Filled {{ sys_id: \"x\", filled: 1.0_qty }}; }}\n"
    );
    let out = jian::check_source("non_init.jian", &src);
    assert!(
        has_code(&out.diagnostics, "E_SM_NON_INITIAL_CONSTRUCT"),
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn t4_05_use_after_step_move_rejected() {
    let src = format!(
        r#"{ORDER_SM}
fn bad() -> Bool uses [] {{
    let o: Order = Order::Pending {{ qty: 1.0_qty }};
    let _r: Result<Order, Order::Error> = o.step(Order::Event::Ack {{ sys_id: "1" }});
    return o.is_terminal();
}}
"#
    );
    let out = jian::check_source("uam_step.jian", &src);
    assert!(has_code(&out.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", out.diagnostics);
}

#[test]
fn t4_06_clone_on_state_machine_and_composite_linear_rejected() {
    let src = r#"state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
struct Wrap { pub sm: Sm }
fn bad() -> I64 uses [] {
    let s: Sm = Sm::A {};
    let _c1: Sm = s.clone();
    let w: Wrap = Wrap { sm: s };
    let _c2: Wrap = w.clone();
    return 0;
}
"#;
    let out = jian::check_source("no_clone.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_SM_NOT_CLONEABLE")
        .count();
    assert_eq!(cnt, 2, "{:?}", out.diagnostics);
}

#[test]
fn t4_07_linear_and_composite_linear_forbidden_in_containers() {
    let src = r#"state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
struct Wrap { pub sm: Sm }
fn bad1(a: Array<Sm, 2>) -> I64 uses [] { return 0; }
fn bad2(b: Slice<Option<Sm>>) -> I64 uses [] { return 0; }
fn bad3() -> I64 uses [] {
    let _rb: RingBuf<Wrap, 2> = RingBuf<Wrap, 2>::new();
    return 0;
}
"#;
    let out = jian::check_source("sm_cont.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_SM_IN_CONTAINER_FORBIDDEN")
        .count();
    assert!(cnt >= 3, "{:?}", out.diagnostics);
}

#[test]
fn t4_08_ringbuf_stateblock_move_clone_and_value_array_stays_copy() {
    // 1. Move 复用报 E_USE_AFTER_MOVE
    let bad = r#"state Book { pub x: I64 }
fn take_rb(r: RingBuf<I32, 2>) -> u64_bad uses [] { return 0; }
fn bad_rb() -> U64 uses [] {
    let r: RingBuf<I32, 2> = RingBuf<I32, 2>::new();
    let r2: RingBuf<I32, 2> = r;
    return r.len() + r2.len();
}
fn bad_sb() -> I64 uses [] {
    let b: Book = Book { x: 1 };
    let b2: Book = b;
    return b.x + b2.x;
}
"#;
    let o = jian::check_source("mv_rb.jian", bad);
    let cnt = o
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_USE_AFTER_MOVE")
        .count();
    assert!(cnt >= 2, "{:?}", o.diagnostics);

    // 2. 显式 `.clone()` 后双份均可用，且纯值 `Array<I32, 4>` 保持 ValueCopy，端到端实跑通过
    let ok = r#"state Book { pub x: I64 }
fn main() -> Int uses [] {
    let mut r1: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    let _p: Bool = r1.try_push(10_i32);
    let r2: RingBuf<I32, 3> = r1.clone();
    let b1: Book = Book { x: 20 };
    let b2: Book = b1.clone();
    let arr: Array<I32, 4> = [1_i32, 2_i32, 3_i32, 4_i32];
    let arr_copy1: Array<I32, 4> = arr;
    let arr_copy2: Array<I32, 4> = arr;
    if r1.len() == 1_u64 && r2.len() == 1_u64 && b1.x + b2.x == 40 && arr_copy1[3] + arr_copy2[0] == 5_i32 {
        return 0;
    }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_08_clone_copy"), 0);
}

#[test]
fn t4_09_same_expr_double_consume_and_wildcard_let_drop() {
    let src = r#"state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
fn pair(a: Sm, b: Sm) -> I64 uses [] { return 0; }
fn bad() -> Bool uses [] {
    let s1: Sm = Sm::A {};
    let _x: I64 = pair(s1, s1);
    let rb: RingBuf<I32, 2> = RingBuf<I32, 2>::new();
    let _arr: Array<RingBuf<I32, 2>, 2> = [rb, rb];
    let s2: Sm = Sm::A {};
    let _: Sm = s2;
    return s2.is_terminal();
}
"#;
    let out = jian::check_source("dbl_consume.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_USE_AFTER_MOVE")
        .count();
    assert_eq!(cnt, 3, "{:?}", out.diagnostics);
}

#[test]
fn t4_10_if_branch_move_whole_var_revive_and_diverging_branch() {
    // 反例：单分支移动后使用
    let bad = r#"state Book { pub x: I64 }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn f(c: Bool) -> I64 uses [] {
    let b: Book = Book { x: 1 };
    if c {
        let _k: I64 = sink(b);
    }
    return b.x;
}
"#;
    let o = jian::check_source("if_mv.jian", bad);
    assert!(has_code(&o.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", o.diagnostics);

    // 正例：let mut 整体重赋复活（含 `x = f(x);`）与发散分支不污染活路径
    let ok = r#"state Book { pub x: I64 }
fn bump(b: Book) -> Book uses [] { return Book { x: b.x + 1 }; }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn run_case(early: Bool) -> I64 uses [] {
    let mut b: Book = Book { x: 40 };
    b = bump(b);
    if early {
        let _k: I64 = sink(b);
        return 99;
    }
    b = bump(b);
    return b.x;
}
fn main() -> Int uses [] {
    if run_case(false) == 42 && run_case(true) == 99 { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_10_revive"), 0);
}

#[test]
fn t4_11_match_readonly_vs_consuming_move() {
    // 正例：只读 match 解构 Copy 字段后继续 step()
    let ok = format!(
        r#"{ORDER_SM}
fn main() -> Int uses [] {{
    let o: Order = Order::Pending {{ qty: 4.0_qty }};
    let q: Qty = match o {{
        Order::Pending {{ qty }} => qty,
        _ => 0,
    }};
    let r: Result<Order, Order::Error> = o.step(Order::Event::Ack {{ sys_id: "ok" }});
    if q == 4.0_qty && r.is_ok() {{ return 0; }}
    return 1;
}}
"#
    );
    assert_eq!(compile_and_run_single(&ok, "t4_11_ro_match"), 0);

    // 反例：含 Move 字段绑定消耗整个变量后再次使用 -> E_USE_AFTER_MOVE
    let bad = r#"state Book { pub rb: RingBuf<I32, 2>, pub x: I64 }
fn f() -> I64 uses [] {
    let b: Book = Book { rb: RingBuf<I32, 2>::new(), x: 1 };
    let _r: RingBuf<I32, 2> = match b {
        Book { rb, .. } => rb,
    };
    return b.x;
}
"#;
    let o = jian::check_source("cons_match.jian", bad);
    assert!(has_code(&o.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", o.diagnostics);
}

#[test]
fn t4_12_loop_backedge_move_revive_and_break_maybe_moved() {
    // 1. 回边移动外层变量报错 E_USE_AFTER_MOVE_IN_LOOP
    let bad_loop = r#"state Book { pub x: I64 }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn f() -> I64 uses [] {
    let b: Book = Book { x: 1 };
    for _ in 0..3 {
        let _k: I64 = sink(b);
    }
    return 0;
}
"#;
    let o1 = jian::check_source("loop_mv.jian", bad_loop);
    assert!(has_code(&o1.diagnostics, "E_USE_AFTER_MOVE_IN_LOOP"), "{:?}", o1.diagnostics);

    // 2. break 跳出路径不报回边错，但循环后变成 MaybeMoved 使用报 E_USE_AFTER_MOVE
    let bad_break = r#"state Book { pub x: I64 }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn f() -> I64 uses [] {
    let b: Book = Book { x: 1 };
    for _ in 0..3 {
        let _k: I64 = sink(b);
        break;
    }
    return b.x;
}
"#;
    let o2 = jian::check_source("loop_brk.jian", bad_break);
    assert!(!has_code(&o2.diagnostics, "E_USE_AFTER_MOVE_IN_LOOP"), "{:?}", o2.diagnostics);
    assert!(has_code(&o2.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", o2.diagnostics);

    // 3. 循环内重赋复活合法并端到端实跑
    let ok = r#"state Book { pub x: I64 }
fn bump(b: Book) -> Book uses [] { return Book { x: b.x + 10 }; }
fn main() -> Int uses [] {
    let mut b: Book = Book { x: 12 };
    for _ in 0..3 {
        b = bump(b);
    }
    if b.x == 42 { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_12_loop_ok"), 0);
}

#[test]
fn t4_13_short_circuit_and_or_move_yields_maybe_moved() {
    let src = r#"state Book { pub x: I64 }
fn take(b: Book) -> Bool uses [] { return b.x > 0; }
fn f(flag: Bool) -> I64 uses [] {
    let b: Book = Book { x: 1 };
    let _ok: Bool = flag && take(b);
    return b.x;
}
"#;
    let out = jian::check_source("sc_mv.jian", src);
    assert!(has_code(&out.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", out.diagnostics);
}

#[test]
fn t4_14_partial_move_forbidden_and_field_assign_does_not_revive() {
    let src = r#"state machine Sm {
    initial state A {}
    terminal state B {}
    event Go {}
    on A + Go -> B {}
}
struct Holder { pub sm: Sm, pub opt: Option<Sm>, pub tag: I64 }
fn sink(h: Holder) -> I64 uses [] { return h.tag; }

fn bad_step(h: Holder) -> Result<Sm, Sm::Error> uses [] {
    return h.sm.step(Sm::Event::Go {});
}
fn bad_let(h: Holder) -> I64 uses [] {
    let _o: Sm = h.sm;
    return 0;
}
fn bad_try(h: Holder) -> Option<I64> uses [] {
    let _o: Sm = h.opt?;
    return Option::Some(0);
}
fn bad_no_revive() -> I64 uses [] {
    let mut h: Holder = Holder { sm: Sm::A {}, opt: Option::None, tag: 1 };
    let _k: I64 = sink(h);
    h.tag = 2;
    return h.tag;
}
"#;
    let out = jian::check_source("partial_mv.jian", src);
    let pm_cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_PARTIAL_MOVE_FORBIDDEN")
        .count();
    assert!(pm_cnt >= 3, "{:?}", out.diagnostics);
    assert!(has_code(&out.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", out.diagnostics);
}

#[test]
fn t4_15_move_out_of_container_array_repeat_vs_borrow_and_pop_front() {
    // 1. 反例矩阵
    let bad = r#"fn bad() -> I64 uses [] {
    let a: Array<RingBuf<I32, 2>, 2> = [RingBuf<I32, 2>::new(), RingBuf<I32, 2>::new()];
    let _x: RingBuf<I32, 2> = a[0_u64];
    for r in a {
        let _l: U64 = r.len();
    }
    let _g: Option<RingBuf<I32, 2>> = a.get(0_u64);
    let rb: RingBuf<RingBuf<I32, 2>, 2> = RingBuf<RingBuf<I32, 2>, 2>::new();
    let _last: Option<RingBuf<I32, 2>> = rb.last();
    let one: RingBuf<I32, 2> = RingBuf<I32, 2>::new();
    let _rep: Array<RingBuf<I32, 2>, 2> = [one; 2];
    return 0;
}
"#;
    let o = jian::check_source("cont_mv.jian", bad);
    let cont_cnt = o
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_MOVE_OUT_OF_CONTAINER")
        .count();
    assert!(cont_cnt >= 4, "{:?}", o.diagnostics);
    assert!(has_code(&o.diagnostics, "E_MOVE_IN_ARRAY_REPEAT"), "{:?}", o.diagnostics);

    // 2. 正例：借用位 `a[0].len()`、`holder.rb.clone()` 与 `rb_of_rbs.pop_front()`、`[one; 1]` 端到端实跑通过
    let ok = r#"struct Holder { pub rb: RingBuf<I32, 2> }
fn main() -> Int uses [] {
    let a: Array<RingBuf<I32, 2>, 1> = [RingBuf<I32, 2>::new(); 1];
    let l0: U64 = a[0_u64].len();
    let h: Holder = Holder { rb: RingBuf<I32, 2>::new() };
    let c: RingBuf<I32, 2> = h.rb.clone();
    let mut outer: RingBuf<RingBuf<I32, 2>, 2> = RingBuf<RingBuf<I32, 2>, 2>::new();
    let _ok: Bool = outer.try_push(c);
    let popped: Option<RingBuf<I32, 2>> = outer.pop_front();
    let mut cnt: I64 = 0;
    for _ in a {
        cnt = cnt + 1;
    }
    if l0 == 0_u64 && popped.is_some() && cnt == 1 { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_15_cont_ok"), 0);
}

#[test]
fn t4_16_move_while_borrowed_by_slice_stateview_or_for_rejected() {
    let src = r#"state Book { pub arr: Array<I64, 2> }
fn sink_b(b: Book) -> I64 uses [] { return b.arr[0_u64]; }
fn sink_rb(r: RingBuf<I64, 2>) -> U64 uses [] { return r.len(); }

fn bad_sv() -> I64 uses [] {
    let b: Book = Book { arr: [1, 2] };
    let v: StateView<Book> = b.as_view();
    let _k: I64 = sink_b(b);
    return v.arr[0_u64];
}
fn bad_for() -> I64 uses [] {
    let rb: RingBuf<I64, 2> = RingBuf<I64, 2>::new();
    for x in rb {
        let _l: U64 = sink_rb(rb);
    }
    return 0;
}
"#;
    let out = jian::check_source("mv_borr.jian", src);
    let cnt = out
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_MOVE_WHILE_BORROWED")
        .count();
    assert_eq!(cnt, 2, "{:?}", out.diagnostics);
}

#[test]
fn t4_17_ensures_referencing_moved_param_rejected() {
    let src = r#"state Book { pub x: I64 }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn bad(b: Book) -> I64 uses []
    ensures result == b.x
{
    let k: I64 = sink(b);
    return k;
}
"#;
    let out = jian::check_source("ens_mv.jian", src);
    assert!(
        has_code(&out.diagnostics, "E_ENSURES_MOVED_PARAM"),
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn t4_18_readonly_borrow_ops_do_not_consume_move_values_e2e() {
    let src = r#"state Book { pub rb: RingBuf<I32, 3>, pub tag: I64 }
fn main() -> Int uses [] {
    let mut r1: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    let _p1: Bool = r1.try_push(7_i32);
    let mut r2: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    let _p2: Bool = r2.try_push(7_i32);
    let eq_ok: Bool = r1 == r2;
    let len_sum: U64 = r1.len() + r2.len();
    let b: Book = Book { rb: r1, tag: 42 };
    let t1: I64 = b.tag;
    let t2: I64 = b.tag;
    if eq_ok && len_sum == 2_u64 && t1 == 42 && t2 == 42 { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(src, "t4_18_ro_eq"), 0);
}

#[test]
fn t4_19_state_machine_transition_move_fields_single_ok_double_and_guard_rejected() {
    // 1. 正例：含嵌套 RingBuf / ChildSm 的状态机单次线性移入下一状态，端到端实跑通过
    let ok = r#"state machine Child {
    initial state Init { v: I64 }
    terminal state Done { v: I64 }
    event Fin {}
    on Init + Fin -> Done { v: state.v }
}
state machine Parent {
    initial state S1 { ch: Child, buf: RingBuf<I32, 2> }
    terminal state S2 { ch: Child, buf: RingBuf<I32, 2> }
    event Go {}
    on S1 + Go when state.buf.len() == 1_u64 -> S2 { ch: state.ch, buf: state.buf }
}
fn main() -> Int uses [] {
    let mut b: RingBuf<I32, 2> = RingBuf<I32, 2>::new();
    let _p: Bool = b.try_push(9_i32);
    let p: Parent = Parent::S1 { ch: Child::Init { v: 1 }, buf: b };
    let next: Result<Parent, Parent::Error> = p.step(Parent::Event::Go {});
    if next.is_ok() { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_19_sm_mv_ok"), 0);

    // 2. 反例：when 守卫消费 state.buf 报 E_MOVE_IN_GUARD；同一 on 双次移出 state.buf 报 E_USE_AFTER_MOVE
    let bad = r#"fn consume(r: RingBuf<I32, 2>) -> Bool uses [] { return r.len() == 0_u64; }
state machine BadSm {
    initial state S1 { buf: RingBuf<I32, 2> }
    terminal state S2 { a: RingBuf<I32, 2>, b: RingBuf<I32, 2> }
    event Go {}
    on S1 + Go when consume(state.buf) -> S2 { a: state.buf, b: state.buf }
}
"#;
    let out = jian::check_source("sm_guard_mv.jian", bad);
    assert!(has_code(&out.diagnostics, "E_MOVE_IN_GUARD"), "{:?}", out.diagnostics);
    assert!(has_code(&out.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", out.diagnostics);
}

#[test]
fn t4_20_readonly_match_complex_bindings_edition2015_and_arm_borrow_freeze() {
    // 1. 正例：只读 match 同时绑定 Str、精化定点与嵌套结构体，且在裸 `rustc -D warnings` (Edition 2015) 下实跑通过！
    let ok = r#"struct Meta { pub label: Str, pub fee: Bps<0..=100> }
state machine Job {
    initial state Running { title: Str, meta: Meta, px: Price<1.0_px..=100.0_px> }
    terminal state Done {}
    event Stop {}
    on Running + Stop -> Done {}
}
fn main() -> Int uses [] {
    let j: Job = Job::Running {
        title: "alpha",
        meta: Meta { label: "m1", fee: 5 },
        px: 12.5_px,
    };
    let ok_read: Bool = match j {
        Job::Running { title, meta: Meta { label, fee }, px } =>
            title == "alpha" && label == "m1" && fee == 5 && px == 12.5_px,
        Job::Done {} => false,
    };
    let res: Result<Job, Job::Error> = j.step(Job::Event::Stop {});
    if ok_read && res.is_ok() { return 0; }
    return 1;
}
"#;
    assert_eq!(compile_and_run_single(ok, "t4_20_ed2015"), 0);

    // 2. 反例：在只读 match 臂内企图修改或消费被匹配的 Move 变量 -> E_MOVE_WHILE_BORROWED / E_SLICE_ALIAS_MUTATION
    let bad = r#"state machine Job {
    initial state Running { id: I64 }
    terminal state Done {}
    event Stop {}
    on Running + Stop -> Done {}
}
fn bad_arm() -> I64 uses [] {
    let mut j: Job = Job::Running { id: 1 };
    let _x: I64 = match j {
        Job::Running { id } => {
            let _r: Result<Job, Job::Error> = j.step(Job::Event::Stop {});
            id
        },
        Job::Done {} => 0,
    };
    return 0;
}
fn bad_arm_mut() -> I64 uses [] {
    let mut j: Job = Job::Running { id: 1 };
    let _x: I64 = match j {
        Job::Running { id } => {
            j = Job::Running { id: 2 };
            id
        },
        Job::Done {} => 0,
    };
    return 0;
}
"#;
    let out = jian::check_source("ro_match_freeze.jian", bad);
    assert!(
        has_code(&out.diagnostics, "E_MOVE_WHILE_BORROWED"),
        "{:?}",
        out.diagnostics
    );
    assert!(
        has_code(&out.diagnostics, "E_SLICE_ALIAS_MUTATION"),
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn t4_21_assign_rhs_order_method_recv_freeze_and_requires_move_traps() {
    let src = r#"state Book { pub x: I64 }
fn consume_b(b: Book) -> I64 uses [] { return b.x; }
fn consume_rb(r: RingBuf<I64, 2>) -> I64 uses [] { return 1; }

fn trap_assign() -> I64 uses [] {
    let mut b: Book = Book { x: 1 };
    b.x = consume_b(b);
    return 0;
}
fn trap_recv() -> I64 uses [] {
    let mut rb: RingBuf<I64, 2> = RingBuf<I64, 2>::new();
    let _ok: Bool = rb.try_push(consume_rb(rb));
    return 0;
}
fn trap_requires(b: Book) -> I64 uses []
    requires consume_b(b) > 0
{
    return b.x;
}
"#;
    let out = jian::check_source("traps.jian", src);
    assert!(has_code(&out.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", out.diagnostics);
    assert!(
        has_code(&out.diagnostics, "E_MOVE_WHILE_BORROWED"),
        "{:?}",
        out.diagnostics
    );
    assert!(
        has_code(&out.diagnostics, "E_MOVE_IN_CONTRACT"),
        "{:?}",
        out.diagnostics
    );
}

#[test]
fn t4_22_carbon_soundness_match_escape_eq_freeze_sm_flow_and_try_ensures() {
    // 1. C-01 / R2-C01: match 表达式模式绑定与非块临时右值视图逃逸（含实参位置与 let 绑定位置，StateView 与 Slice）
    let c01 = r#"state Book { pub cash: I64 }
fn make_book() -> Book uses [] { return Book { cash: 1 }; }
fn read_book(v: StateView<Book>) -> I64 reads [Book] uses [] { return v.cash; }
fn sum_sl(s: Slice<I64>) -> I64 uses [] { return 0; }
fn esc_sv_expr(opt_b: Option<Book>) -> I64 reads [Book] uses [] {
    return read_book(match opt_b {
        Option::Some(b) => b.as_view(),
        Option::None => { return 0; },
    });
}
fn esc_sv_block(opt_b: Option<Book>) -> I64 reads [Book] uses [] {
    return read_book(match opt_b {
        Option::Some(b) => { b.as_view() },
        Option::None => { return 0; },
    });
}
fn esc_sl_expr(opt_a: Option<Array<I64, 2>>) -> I64 uses [] {
    return sum_sl(match opt_a {
        Option::Some(a) => a.as_slice(),
        Option::None => { return 0; },
    });
}
fn esc_temp_rvalue_in_arm(flag: Bool) -> I64 reads [Book] uses [] {
    let outer: Book = Book { cash: 2 };
    let a: I64 = read_book(match flag {
        true => make_book().as_view(),
        false => outer.as_view(),
    });
    let s: Slice<I64> = match flag {
        true => [1, 2].as_slice(),
        false => [3, 4].as_slice(),
    };
    return a + s[0];
}
"#;
    let o1 = jian::check_source("c01.jian", c01);
    let sv_esc = o1.diagnostics.iter().filter(|d| d.code == "E_STATE_VIEW_ESCAPE").count();
    let sl_esc = o1.diagnostics.iter().filter(|d| d.code == "E_SLICE_ESCAPE").count();
    assert_eq!(sv_esc, 3, "{:?}", o1.diagnostics);
    assert_eq!(sl_esc, 3, "{:?}", o1.diagnostics);

    // 2. C-02: Move 类型 == / != 在右操作数求值期间冻结左操作数根变量
    let c02 = r#"state Book { pub x: I64 }
fn consume_and_make(b: Book) -> Book uses [] { return Book { x: b.x + 1 }; }
fn bad_eq() -> Int uses [] {
    let mut b: Book = Book { x: 10 };
    let _eq1: Bool = (b == consume_and_make(b));
    let mut b2: Book = Book { x: 10 };
    let _eq2: Bool = (b2 == if true { b2 = Book { x: 20 }; Book { x: 20 } } else { Book { x: 20 } });
    return 0;
}
"#;
    let o2 = jian::check_source("c02.jian", c02);
    assert!(has_code(&o2.diagnostics, "E_MOVE_WHILE_BORROWED"), "{:?}", o2.diagnostics);
    assert!(has_code(&o2.diagnostics, "E_SLICE_ALIAS_MUTATION"), "{:?}", o2.diagnostics);

    // 3. C-03: 状态机转移内 state.<f> / event.<f> 统一接入借用冻结与分支合并
    let c03_bad = r#"state machine Child {
    initial state Init { v: I64 }
    terminal state End {}
    event Done {}
    on Init + Done -> End {}
}
fn take_two(s: Slice<RingBuf<I64, 2>>, a: Array<RingBuf<I64, 2>, 2>) -> I64 uses [] { return 0; }
fn consume_rb(r: RingBuf<I64, 2>) -> Bool uses [] { return true; }
state machine Host {
    initial state S1 { ch: Child, arr: Array<RingBuf<I64, 2>, 2>, rb: RingBuf<I64, 2>, flag: Bool }
    terminal state S2 { ch: Child, n: I64, rb: RingBuf<I64, 2> }
    event Go {}
    on S1 + Go -> S2 {
        ch: match state.ch {
            Child::Init { v } => state.ch,
            Child::End {} => state.ch,
        },
        n: take_two(state.arr.as_slice(), state.arr),
        rb: if true {
            let _short: Bool = state.flag && consume_rb(state.rb);
            state.rb
        } else {
            state.rb
        },
    }
}
"#;
    let o3 = jian::check_source("c03_bad.jian", c03_bad);
    let mwb = o3.diagnostics.iter().filter(|d| d.code == "E_MOVE_WHILE_BORROWED").count();
    assert!(mwb >= 3, "expected >=3 E_MOVE_WHILE_BORROWED, got {:?}", o3.diagnostics);
    assert!(has_code(&o3.diagnostics, "E_USE_AFTER_MOVE"), "{:?}", o3.diagnostics);

    // C-03 正例 E2E：分支移交 state.ch + m-04 Option<Str>::is_some() 经真 rustc -D warnings 实跑
    let c03_ok = r#"state machine Child {
    initial state Init { v: I64 }
    terminal state End {}
    event Done {}
    on Init + Done -> End {}
}
state machine Host {
    initial state S1 { ch: Child, flag: Bool }
    terminal state S2 { ch: Child }
    event Go {}
    on S1 + Go -> S2 {
        ch: if state.flag { state.ch } else { state.ch },
    }
}
state Book { pub x: I64 }
fn shadow_result_param(result: Book) -> I64 uses []
    ensures result >= 0
{
    let moved: Book = result;
    return moved.x;
}
fn main() -> Int uses [] {
    let h: Host = Host::S1 { ch: Child::Init { v: 7 }, flag: true };
    let opt_s: Option<Str> = Option::Some("ok");
    let ok_str: Bool = opt_s.is_some();
    let v: I64 = shadow_result_param(Book { x: 5 });
    return match h.step(Host::Event::Go {}) {
        Result::Ok(Host::S2 { ch }) => match ch {
            Child::Init { v: cv } => if ok_str && cv + v == 12 { 0 } else { 1 },
            Child::End {} => 2,
        },
        Result::Ok(Host::S1 { .. }) => 4,
        Result::Err(_) => 3,
    };
}
"#;
    assert_eq!(compile_and_run_single(c03_ok, "c03_ok"), 0);

    // 4. C-04: `?` 早返回在发散分支消费 ensures 引用的 Move 形参必须报 E_ENSURES_MOVED_PARAM
    let c04 = r#"enum Void {}
state Book { pub x: I64 }
fn sink(b: Book) -> I64 uses [] { return b.x; }
fn exploit(b: Book, opt: Option<Void>) -> Option<I64> uses []
    ensures result.is_none() || b.x >= 0
{
    if opt.is_none() {
        let _dead: I64 = sink(b);
        let v: Void = opt?;
        match v {}
    }
    return Option::Some(b.x);
}
"#;
    let o4 = jian::check_source("c04.jian", c04);
    assert!(has_code(&o4.diagnostics, "E_ENSURES_MOVED_PARAM"), "{:?}", o4.diagnostics);
}
