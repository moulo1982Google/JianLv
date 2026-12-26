//! 简律 (Jian) Step 1A 测试套件：T3（模式匹配、容器、非逃逸 Slice 与循环 16 组）+ T5（回归与门禁 7 组）。

use jian::i18n::{Locale, MessageCatalog};
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn assert_has_code(src: &str, expected_code: &str) {
    let out = jian::check_source("test.jian", src);
    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    for d in &out.diagnostics {
        assert!(!d.format_text(&zh).contains("<missing-i18n-key"));
        assert!(!d.format_text(&en).contains("<missing-i18n-key"));
    }
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "expected {expected_code}, got: {:?}",
        out.diagnostics
    );
}

fn compile_and_run_bin(tag: &str, src: &str) -> (bool, String, String, usize) {
    let (rust_code, warnings) =
        jian::compile_to_rust_bin(&format!("{tag}.jian"), src).unwrap_or_else(|diags| {
            panic!("expected {tag} to compile, got diagnostics: {diags:?}");
        });
    assert!(rust_code.contains("#![forbid(unsafe_code)]"));

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "jian_s1a_t35_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::create_dir_all(&tmp_dir);
    let rs_path = tmp_dir.join("main.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs_path, &rust_code).unwrap();

    let compile = Command::new("rustc")
        .arg("-D")
        .arg("warnings")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("invoke rustc");
    assert!(
        compile.status.success(),
        "rustc -D warnings failed for {tag}:\n{}\n--- generated ---\n{rust_code}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&exe_path).output().expect("run compiled bin");
    let _ = fs::remove_dir_all(&tmp_dir);
    (
        run.status.success(),
        String::from_utf8_lossy(&run.stdout).into_owned(),
        String::from_utf8_lossy(&run.stderr).into_owned(),
        warnings.len(),
    )
}

// ============================================================================
// T3 · 模式匹配、容器、非逃逸 Slice 与有界循环（16 组）
// ============================================================================

#[test]
fn t3_01_match_exhaustiveness_enum_option_bool() {
    assert_has_code(
        "enum E { A, B } fn f(e: E) -> I32 uses [] { return match e { E::A => 1 }; }",
        "E_MATCH_NON_EXHAUSTIVE",
    );
    assert_has_code(
        "fn f(o: Option<I32>) -> I32 uses [] { return match o { Option::Some(x) => x }; }",
        "E_MATCH_NON_EXHAUSTIVE",
    );
    assert_has_code(
        "fn f(o: Option<Bool>) -> I32 uses [] { return match o { Option::Some(true) => 1, Option::None => 0 }; }",
        "E_MATCH_NON_EXHAUSTIVE",
    );
}

#[test]
fn t3_02_match_unreachable_arm_warning() {
    let out1 = jian::check_source(
        "u1.jian",
        "fn f(x: I32) -> I32 uses [] { return match x { _ => 0, 1 => 1 }; }",
    );
    assert!(!out1.has_errors());
    assert!(out1
        .diagnostics
        .iter()
        .any(|d| d.code == "W_MATCH_UNREACHABLE_ARM"));

    let out2 = jian::check_source(
        "u2.jian",
        "fn f(o: Option<I32>) -> I32 uses [] { return match o { Option::Some(x) => x, Option::Some(1) => 2, Option::None => 0 }; }",
    );
    assert!(!out2.has_errors());
    assert!(out2
        .diagnostics
        .iter()
        .any(|d| d.code == "W_MATCH_UNREACHABLE_ARM"));

    // R2-03: 精化 U8<0..=5> 匹配 6 => 2 必须仅产出 W_MATCH_UNREACHABLE_ARM，绝不误报 E_RANGE_VIOLATION
    let out3 = jian::check_source(
        "u3.jian",
        "fn f(x: U8<0..=5>) -> I32 uses [] { return match x { 0..=5 => 1, 6 => 2 }; }",
    );
    assert!(!out3.has_errors(), "unexpected errors: {:?}", out3.diagnostics);
    assert!(out3
        .diagnostics
        .iter()
        .any(|d| d.code == "W_MATCH_UNREACHABLE_ARM"));
}

#[test]
fn t3_03_match_or_pattern_and_range_exhaustiveness() {
    assert_has_code(
        "enum E { A(I32), B } fn f(e: E) -> I32 uses [] { return match e { E::A(x) | E::B => 1 }; }",
        "E_PAT_OR_BINDING_MISMATCH",
    );

    let src = r#"
fn classify(x: U8<0..=5>) -> I32 uses [] {
    return match x {
        0_u8..=2_u8 | 3_u8..=5_u8 => 1
    };
}
fn main() -> Int uses [] {
    let x: U8<0..=5> = 4;
    if classify(x) == 1 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, w) = compile_and_run_bin("t3_03", src);
    assert!(ok && w == 0, "t3_03 failed: stderr={stderr}, warnings={w}");
}

#[test]
fn t3_04_match_struct_and_enum_field_patterns() {
    assert_has_code(
        "struct Pair { a: I32, b: I32 } fn f(p: Pair) -> I32 uses [] { return match p { Pair { a } => a }; }",
        "E_PAT_MISSING_FIELD",
    );
    assert_has_code(
        "struct Pair { a: I32, b: I32 } fn f(p: Pair) -> I32 uses [] { return match p { Pair { a, z: _ } => a }; }",
        "E_PAT_UNKNOWN_FIELD",
    );
    assert_has_code(
        "struct Pair { a: I32, b: I32 } fn f(p: Pair) -> I32 uses [] { return match p { Pair { a: x, b: x } => x }; }",
        "E_PAT_DUP_BINDING",
    );

    let src = r#"
struct Pair { a: I32, b: I32 }
fn main() -> Int uses [] {
    let p: Pair = Pair { a: 7, b: 9 };
    let v: I32 = match p {
        Pair { a, .. } => a,
    };
    if v == 7 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_04", src);
    assert!(ok, "t3_04 failed: {stderr}");
}

#[test]
fn t3_05_if_expr_missing_else_and_never_unify() {
    assert_has_code(
        "fn f(c: Bool) -> I32 uses [] { let x: I32 = if c { 1 }; return x; }",
        "E_IF_EXPR_MISSING_ELSE",
    );

    let src = r#"
enum E { A, B }
fn pick(c: Bool, e: E) -> I32 uses [] {
    let x: I32 = if c { 10 } else { return 99; };
    match e {
        E::A => { return x + 1; }
        E::B => { return x + 2; }
    }
}
fn main() -> Int uses [] {
    if pick(true, E::A) == 11 && pick(true, E::B) == 12 && pick(false, E::A) == 99 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_05", src);
    assert!(ok, "t3_05 failed: {stderr}");
}

#[test]
fn t3_06_slice_escape_rejected_everywhere() {
    assert_has_code(
        "fn f(a: Array<I32, 2>) -> Slice<I32> uses [] { return a.as_slice(); }",
        "E_SLICE_ESCAPE",
    );
    assert_has_code(
        "fn f(a: Array<I32, 2>) -> Option<Slice<I32>> uses [] { return a.slice(0, 1); }",
        "E_SLICE_ESCAPE",
    );
    assert_has_code("struct S { s: Slice<I32> }", "E_SLICE_ESCAPE");
    assert_has_code(
        "fn f(x: Array<Slice<I32>, 2>) -> I32 uses [] { return 0; }",
        "E_SLICE_ESCAPE",
    );
    assert_has_code(
        "effect E { fn f() -> Slice<U8>; }",
        "E_SLICE_ESCAPE",
    );
    assert_has_code(
        "fn f(a: Array<I32, 2>) -> I32 uses [] { let _r: Result<Slice<I32>, Str> = Result::Ok(a.as_slice()); return 0; }",
        "E_SLICE_ESCAPE",
    );
    assert_has_code(
        "fn f(a: Array<I32, 2>) -> I32 uses [] { let _o: Option<Option<Slice<I32>>> = Option::Some(a.slice(0, 1)); return 0; }",
        "E_SLICE_ESCAPE",
    );
}

#[test]
fn t3_07_slice_alias_mutation_rejected() {
    let src = r#"
fn f() -> Option<I32> uses [] {
    let mut a: Array<I32, 4> = [1, 2, 3, 4];
    let s: Slice<I32> = a.as_slice();
    let _ok: Bool = a.set(0, 9);
    let v: Option<I32> = s.get(0);
    return v;
}
"#;
    let out = jian::check_source("t3_07.jian", src);
    assert!(
        out.diagnostics.iter().all(|d| d.code != "E_TYPE_MISMATCH"),
        "expected bidirectional typing on [1,2,3,4], got: {:?}",
        out.diagnostics
    );
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.code == "E_SLICE_ALIAS_MUTATION"),
        "expected E_SLICE_ALIAS_MUTATION, got: {:?}",
        out.diagnostics
    );
}

#[test]
fn t3_08_array_and_slice_e2e_bounds() {
    let src = r#"
fn sum(s: Slice<I32>) -> I32 uses [] {
    let mut acc: I32 = 0;
    for x in s {
        acc = acc + x;
    }
    return acc;
}
fn main() -> Int uses [] {
    let mut a: Array<I32, 4> = [10_i32; 4];
    let _ok: Bool = a.set(2, 25);
    let g3: Option<I32> = a.get(3);
    let g4: Option<I32> = a.get(4);
    let total: I32 = match a.slice(1, 3) {
        Option::Some(sub) => sum(sub),
        Option::None => -1,
    };
    if g3 == Option::Some(10_i32) && g4.is_none() && total == 35 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_08", src);
    assert!(ok, "t3_08 failed: {stderr}");
}

#[test]
fn t3_09_fixed_str_zero_alloc_and_ascii_ops() {
    let src = r#"
fn main() -> Int uses [] {
    let s: Option<FixedStr<8>> = FixedStr<8>::from_str("rb2705");
    let too_long: Option<FixedStr<8>> = FixedStr<8>::from_str("123456789");
    let bad_bytes: Array<U8, 2> = [65, 128];
    let bad_ascii: Option<FixedStr<8>> = FixedStr<8>::from_ascii(bad_bytes.as_slice());
    let ok_bytes: Array<U8, 2> = [97, 103];
    let ok_ascii: Option<FixedStr<8>> = FixedStr<8>::from_ascii(ok_bytes.as_slice());
    let passed: Bool = match s {
        Option::Some(fs) => {
            let up: FixedStr<8> = fs.to_ascii_uppercase();
            fs.len() == 6_u64 && fs.byte_at(0) == Option::Some(114_u8) && up.eq_str("RB2705")
        },
        Option::None => false,
    };
    let ascii_ok: Bool = match ok_ascii {
        Option::Some(fs) => fs.to_ascii_uppercase().eq_str("AG"),
        Option::None => false,
    };
    if passed && too_long.is_none() && bad_ascii.is_none() && ascii_ok {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_09", src);
    assert!(ok, "t3_09 failed: {stderr}");
}

#[test]
fn t3_10_ringbuf_fifo_overwrite_and_iter() {
    let src = r#"
fn main() -> Int uses [] {
    let mut rb: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    let e1: Option<I32> = rb.push_overwrite(1);
    let e2: Option<I32> = rb.push_overwrite(2);
    let e3: Option<I32> = rb.push_overwrite(3);
    let e4: Option<I32> = rb.push_overwrite(4);
    let e5: Option<I32> = rb.push_overwrite(5);
    let mut acc: I32 = 0;
    for x in rb {
        acc = acc * 10 + x;
    }
    let last_v: Option<I32> = rb.last();
    let p1: Option<I32> = rb.pop_front();
    let _c: Unit = rb.clear();
    if e1.is_none()
        && e2.is_none()
        && e3.is_none()
        && e4 == Option::Some(1_i32)
        && e5 == Option::Some(2_i32)
        && acc == 345
        && last_v == Option::Some(5_i32)
        && p1 == Option::Some(3_i32)
        && rb.is_empty()
    {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_10", src);
    assert!(ok, "t3_10 failed: {stderr}");
}

#[test]
fn t3_11_bounded_for_max_bound_and_zero_trip() {
    assert_has_code(
        "fn f() -> I32 uses [] { break; return 0; }",
        "E_LOOP_CONTROL_OUTSIDE",
    );
    assert_has_code(
        "fn f() -> I32 uses [] { continue; return 0; }",
        "E_LOOP_CONTROL_OUTSIDE",
    );

    let src = r#"
fn main() -> Int uses [] {
    let mut cnt: U32 = 0;
    for i in 250_u8..=255_u8 {
        cnt = cnt + 1;
    }
    let mut zero_trip: I32 = 0;
    for _ in 5..3 {
        zero_trip = zero_trip + 1;
    }
    let mut sum: I32 = 0;
    for k in 0_i32..10_i32 {
        if k == 2 {
            continue;
        }
        if k == 5 {
            break;
        }
        sum = sum + k;
    }
    // 0 + 1 + 3 + 4 = 8
    if cnt == 6 && zero_trip == 0 && sum == 8 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_11", src);
    assert!(ok, "t3_11 failed: {stderr}");
}

#[test]
fn t3_12_for_return_analysis_and_mut_guard() {
    assert_has_code(
        "fn f(n: I64) -> I64 uses [] { for i in 0..n { return i; } }",
        "E_MISSING_RETURN",
    );
    assert_has_code(
        "fn f() -> I32 uses [] { let x: I32 = 1; x = 2; return x; }",
        "E_ASSIGN_IMMUTABLE",
    );
    assert_has_code(
        "fn f() -> I32 uses [] { for i in 0_i32..3_i32 { i = 2; } return 0; }",
        "E_ASSIGN_IMMUTABLE",
    );
}

#[test]
fn t3_13_container_invalid_capacity_and_stack_size_cap() {
    assert_has_code(
        "fn f() -> I32 uses [] { let _a: Array<I32, 1> = []; return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(a: Array<I32, 0>) -> I32 uses [] { return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(a: Array<I32, 70000>) -> I32 uses [] { return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(s: FixedStr<0>) -> I32 uses [] { return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(s: FixedStr<5000>) -> I32 uses [] { return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(rb: RingBuf<I32, 0>) -> I32 uses [] { return 0; }",
        "E_INVALID_CAPACITY",
    );
    assert_has_code(
        "fn f(huge: Array<FixedStr<4096>, 128>) -> I32 uses [] { return 0; }",
        "E_TYPE_TOO_LARGE",
    );
}

#[test]
fn t3_14_non_copy_containers_and_ensures_e2e() {
    let src = r#"
enum Phase { Open(Str), Closed }
struct Tag { label: Str, phase: Phase }

fn check_non_copy(t: Tag) -> Bool
    uses []
    ensures result == (t == t)
{
    let mut rb_s: RingBuf<Str, 3> = RingBuf<Str, 3>::new();
    let _ok: Bool = rb_s.try_push("hello");
    let mut rb_p: RingBuf<Phase, 3> = RingBuf<Phase, 3>::new();
    let _p1: Option<Phase> = rb_p.push_overwrite(t.phase);
    let _p2: Option<Phase> = rb_p.push_overwrite(Phase::Closed);
    let arr: Array<Tag, 4> = [t; 4];
    let first: Tag = arr[0];

    // 验证逻辑 FIFO 判等：回绕后的 [3, 4, 5] 与未回绕的 [3, 4, 5] 必须相等
    let mut rb1: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    rb1.push_overwrite(1);
    rb1.push_overwrite(2);
    rb1.push_overwrite(3);
    rb1.push_overwrite(4);
    rb1.push_overwrite(5);
    let mut rb2: RingBuf<I32, 3> = RingBuf<I32, 3>::new();
    rb2.try_push(3);
    rb2.try_push(4);
    rb2.try_push(5);

    return first == t && rb1 == rb2 && rb_s.get(0) == Option::Some("hello") && rb_p.len() == 2_u64;
}

fn main() -> Int uses [] {
    let t: Tag = Tag { label: "k", phase: Phase::Open("ok") };
    if check_non_copy(t) {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_14", src);
    assert!(ok, "t3_14 failed: {stderr}");
}

#[test]
fn t3_15_slice_block_escape_immut_index_and_loop_mutation() {
    // 1. if 块内局部 Array.as_slice() 逃逸至外层 let
    assert_has_code(
        r#"
fn f(flag: Bool) -> I32 uses [] {
    let outer: Array<I32, 2> = [1, 2];
    let s: Slice<I32> = if flag {
        let tmp: Array<I32, 2> = [3, 4];
        tmp.as_slice()
    } else {
        outer.as_slice()
    };
    return s[0];
}
"#,
        "E_SLICE_ESCAPE",
    );

    // 2. let mut s: Slice<I32> 不可穿越 Slice 修改元素
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let a: Array<I32, 2> = [1, 2];
    let mut s: Slice<I32> = a.as_slice();
    s[0] = 9;
    return s[0];
}
"#,
        "E_ASSIGN_IMMUTABLE",
    );

    // 3. Option<Slice<I32>> 冻结原数组
    assert_has_code(
        r#"
fn f() -> Bool uses [] {
    let mut a: Array<I32, 3> = [1, 2, 3];
    let sub: Option<Slice<I32>> = a.slice(0, 2);
    a[0] = 9;
    return sub.is_some();
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 4. holder.arr 切片冻结 holder
    assert_has_code(
        r#"
struct Holder { arr: Array<I32, 2> }
fn f() -> Option<I32> uses [] {
    let mut h: Holder = Holder { arr: [1, 2] };
    let s: Slice<I32> = h.arr.as_slice();
    h = Holder { arr: [3, 4] };
    return s.get(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 5. for 遍历期间修改源容器（Array 与 RingBuf）
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    for x in a {
        let _ok: Bool = a.set(0, x);
    }
    return 0;
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut rb: RingBuf<I32, 2> = RingBuf<I32, 2>::new();
    rb.try_push(1);
    for x in rb {
        let _ok: Bool = rb.try_push(x);
    }
    return 0;
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 6. R2-02: 循环回边活跃期冲突（循环外定义 s，循环内先读 s 再改 a）
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut a: Array<I32, 4> = [1, 2, 3, 4];
    let s: Slice<I32> = a.as_slice();
    for i in 0_u64..2_u64 {
        let _v: Option<I32> = s.get(i);
        let _ok: Bool = a.set(0, 99);
    }
    return 0;
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
}

#[test]
fn t3_16_rustc_deny_warnings_codegen_traps_e2e() {
    let src = r#"
struct Order { loop: U8, ref: I32, where: I32, super: I32, crate: I32 }

fn test_traps(x: U8<0..=5>, o: Order) -> I32 uses [] {
    let mut unused_mut_var: I32 = o.ref + o.where + o.super + o.crate;
    let m: I32 = match x {
        0_u8..=5_u8 => 1,
        6_u8 => 2,
    };
    if m == 1 {
        return unused_mut_var + I32::from(o.loop);
    } else {
        return 0;
    }
    let _dead: I32 = 123;
    return _dead;
}

fn main() -> Int uses [] {
    let o: Order = Order { loop: 1, ref: 2, where: 3, super: 4, crate: 5 };
    let x: U8<0..=5> = 3;
    if test_traps(x, o) == 15 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, warn_cnt) = compile_and_run_bin("t3_16", src);
    assert!(ok, "t3_16 failed: {stderr}");
    assert!(warn_cnt >= 1, "expected W_MATCH_UNREACHABLE_ARM warning");
}

#[test]
fn t3_17_if_stmt_block_tail_checked_and_else_if_missing_else() {
    // 1. 值块内语句位 if 的尾表达式必须经过完整类型检查，禁止跳过未定义标识符或非 Unit 尾表达式
    assert_has_code(
        r#"
fn f(c: Bool) -> I32 uses [] {
    let x: I32 = if true {
        if c { unknown_ident }
        0
    } else {
        0
    };
    return x;
}
"#,
        "E_UNKNOWN_IDENT",
    );
    assert_has_code(
        r#"
fn f(c: Bool) -> I32 uses [] {
    let x: I32 = if true {
        if c { 1 }
        2
    } else {
        0
    };
    return x;
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 2. 块尾未闭合的 `if ... else if ...`（缺最终 else）必须报 E_IF_EXPR_MISSING_ELSE
    assert_has_code(
        r#"
fn f(c1: Bool, c2: Bool) -> I32 uses [] {
    let x: I32 = if true {
        if c1 { 1 } else if c2 { 2 }
    } else {
        0
    };
    return x;
}
"#,
        "E_IF_EXPR_MISSING_ELSE",
    );

    // 3. Minor #2: `if` 表达式越界字面量的诊断 span 必须指向实际越界分支，而非条件表达式
    let out = jian::check_source(
        "span.jian",
        "fn f(c: Bool) -> I32<1..=5> uses [] {\n    let x: I32<1..=5> = if c {\n        99\n    } else {\n        1\n    };\n    return x;\n}\n",
    );
    let d = out
        .diagnostics
        .iter()
        .find(|d| d.code == "E_RANGE_VIOLATION")
        .expect("expected E_RANGE_VIOLATION");
    assert_eq!(d.span.line, 3, "span should point to literal 99 on line 3, got {:?}", d.span);
}

#[test]
fn t3_18_slice_soundness_match_block_shadow_and_siblings() {
    // 1. match 解构出的 Slice 必须继承原数组根变量并阻止别名修改
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut a: Array<I32, 4> = [1, 2, 3, 4];
    match a.slice(0, 2) {
        Option::Some(s) => {
            let _ok: Bool = a.set(0, 99);
            return s[0];
        }
        Option::None => { return 0; }
    }
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 2. match 解构出的块内局部 Slice 赋值给外层 mut Slice 必报 E_SLICE_ESCAPE
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let outer: Array<I32, 2> = [1, 2];
    let mut out: Slice<I32> = outer.as_slice();
    if true {
        let local: Array<I32, 2> = [3, 4];
        match local.slice(0, 1) {
            Option::Some(s) => { out = s; }
            Option::None => {}
        }
    }
    return out[0];
}
"#,
        "E_SLICE_ESCAPE",
    );

    // 3. 值块直接作为实参或方法接收者逃逸局部 Slice 必报 E_SLICE_ESCAPE
    assert_has_code(
        r#"
fn sum(s: Slice<I32>) -> I32 uses [] { return s[0]; }
fn f(c: Bool) -> I32 uses [] {
    let outer: Array<I32, 2> = [1, 2];
    return sum(if c {
        let tmp: Array<I32, 2> = [3, 4];
        tmp.as_slice()
    } else {
        outer.as_slice()
    });
}
"#,
        "E_SLICE_ESCAPE",
    );
    assert_has_code(
        r#"
fn f(c: Bool) -> U64 uses [] {
    let outer: Array<I32, 2> = [1, 2];
    return (if c {
        let tmp: Array<I32, 2> = [3, 4];
        tmp.as_slice()
    } else {
        outer.as_slice()
    }).len();
}
"#,
        "E_SLICE_ESCAPE",
    );

    // 4. 内层同名遮蔽 Slice 变量 `s` 绝不能绕过外层活跃 Slice 冻结检查
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let s: Slice<I32> = a.as_slice();
    if true {
        let s: I32 = 0;
        let _ok: Bool = a.set(0, 99);
        let _use: I32 = s;
    }
    return s[0];
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 5. 内层同名遮蔽根数组 `a` 修改的是内层副本，绝不误报且可正常编译运行
    let shadow_root_ok = r#"
fn main() -> Int uses [] {
    let mut a: Array<I32, 2> = [10, 20];
    let s: Slice<I32> = a.as_slice();
    if true {
        let mut a: Array<I32, 2> = [1, 2];
        let _ok: Bool = a.set(0, 99);
    }
    if s[0] == 10 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr, _) = compile_and_run_bin("t3_18_shadow_ok", shadow_root_ok);
    assert!(ok, "inner shadowed root should compile and run: {stderr}");

    // 6. 同一表达式内同级子表达式冲突（函数实参、下标与后续读取）必报 E_SLICE_ALIAS_MUTATION
    assert_has_code(
        r#"
fn two(s: Slice<I32>, b: Bool) -> I32 uses [] { return if b { s[0] } else { 0 }; }
fn f() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    return two(a.as_slice(), a.set(0, 99));
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn two_rev(b: Bool, v: I32) -> I32 uses [] { return if b { v } else { 0 }; }
fn f() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let s: Slice<I32> = a.as_slice();
    return two_rev(a.set(0, 99), s[0]);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn f() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    return a.as_slice()[if true { let _ok: Bool = a.set(0, 99); 0_u64 } else { 0_u64 }];
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 7. R2-01: 外层 mut Slice 在 Stmt::Match / IfExpr (ValueBlock) / for 循环回边重绑均必须回流冻结新数组根
    assert_has_code(
        r#"
fn hole_stmt_match(flag: Bool) -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    match flag {
        true => { s = b.as_slice(); }
        false => {}
    }
    let _ok: Bool = b.set(0, 99);
    return s[0];
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_if_expr(flag: Bool) -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    let _tag: I32 = if flag { s = b.as_slice(); 1 } else { 0 };
    let _ok: Bool = b.set(0, 99);
    return s[0];
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_loop_backedge() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    for i in 0_u64..3_u64 {
        if i == 1_u64 {
            let _ok: Bool = b.set(0, 99);
        }
        let _v: I32 = s[0];
        if i == 0_u64 {
            s = b.as_slice();
        }
    }
    return 0;
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_loop_match_rebind() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    for i in 0_u64..3_u64 {
        if i == 1_u64 {
            let _ok: Bool = b.set(0, 99);
        }
        let _v: I32 = s[0];
        if i == 0_u64 {
            match b.slice(0_u64, 1_u64) {
                Option::Some(x) => { s = x; }
                Option::None => {}
            }
        }
    }
    return 0;
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 8. R3-02: 同级子表达式重绑 + 赋值右侧重绑 + 可变方法实参内重绑均必须拦截 E_SLICE_ALIAS_MUTATION
    assert_has_code(
        r#"
fn hole_sibling_rebind() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    let _flags: Array<Bool, 2> = [
        if true { s = b.as_slice(); true } else { false },
        b.set(0_u64, 99)
    ];
    return s.get(0_u64).unwrap_or(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_assign_rhs_rebind() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    b = if true { s = b.as_slice(); [9, 9] } else { [9, 9] };
    return s.get(0_u64).unwrap_or(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_assign_lhs_index_after_rhs_rebind() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    a[if b.set(0_u64, 99) { 0_u64 } else { 0_u64 }] = if true { s = b.as_slice(); 1 } else { 1 };
    return s.get(0_u64).unwrap_or(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    assert_has_code(
        r#"
fn hole_set_arg_rebind() -> I32 uses [] {
    let mut a: Array<I32, 2> = [1, 2];
    let mut b: Array<I32, 2> = [3, 4];
    let mut s: Slice<I32> = a.as_slice();
    let _ok: Bool = b.set(if true { s = b.as_slice(); 0_u64 } else { 0_u64 }, 99);
    return s.get(0_u64).unwrap_or(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 9. 负向不误报 + rustc -D warnings 实跑：
    //    (a) 同作用域无条件覆盖释放旧数组；
    //    (b) R3-01: `b.set(0, b.get(1).unwrap_or(0))` 经 __JianArrayExt 两阶段借用正常编译实跑；
    //    (c) R3-03: 循环内 `idx_arr.set(0, ...)` 与 `a.slice(idx_arr[0], 2)` 绝不将下标数组误判为切片借用源
    let rebind_ok = r#"
fn main() -> Int uses [] {
    let mut a: Array<I32, 2> = [10, 20];
    let mut b: Array<I32, 2> = [30, 40];
    let mut s: Slice<I32> = a.as_slice();
    s = b.as_slice();
    let _ok: Bool = a.set(0_u64, 99);
    // R3-01: 自读赋值两阶段借用
    let mut c: Array<I32, 2> = [10, 20];
    let _self_set: Bool = c.set(0_u64, c.get(1_u64).unwrap_or(0));
    // R3-03: 循环内下标数组 `idx_arr` 不应被 `slice(idx_arr[0], 2)` 误冻
    let mut idx_arr: Array<U64, 2> = [0_u64, 1_u64];
    for i in 0_u64..2_u64 {
        let _u: Bool = idx_arr.set(0_u64, i);
        let _v: I32 = s[0];
        s = b.slice(idx_arr[0], 2_u64).unwrap_or(s);
    }
    if a[0] == 99 && c[0] == 20 && s[0] == 40 && idx_arr[0] == 1_u64 {
        return 0;
    }
    return 1;
}
"#;
    let (ok_rb, _, stderr_rb, _) = compile_and_run_bin("t3_18_rebind_ok", rebind_ok);
    assert!(ok_rb, "unconditional rebind, two-phase set, and idx_arr loop should pass: {stderr_rb}");
}

#[test]
fn t3_19_nested_refined_match_and_stmt_match_e2e() {
    // 语句位 match 分支类型不一致必须在 Jian 检查阶段报错（不泄漏到 rustc）
    assert_has_code(
        r#"
fn f(o: Option<I32>) -> I32 uses [] {
    match o {
        Option::Some(v) => v,
        Option::None => true,
    }
    return 0;
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 嵌套 Price 模式、嵌套精化 Option<U8<0..=5>> 无顶层通配符自动兜底、语句位 match 调用 Console.println
    let src = r#"
fn score_px(o: Option<Price>) -> I32 uses [] {
    return match o {
        Option::Some(100.0_px) => 100,
        Option::Some(0.0_px..=50.0_px) => 50,
        _ => 0,
    };
}
fn score_ref(o: Option<U8<0..=5>>) -> I32 uses [] {
    return match o {
        Option::Some(0_u8..=5_u8) => 1,
        Option::None => 0,
    };
}
fn main() -> Int uses [Console] {
    let x: U8<0..=5> = 3;
    let opt: Option<U8<0..=5>> = Option::Some(x);
    match opt {
        Option::Some(_) => Console.println("stmt match ok"),
        Option::None => Console.println("none"),
    }
    if score_px(Option::Some(100.0_px)) == 100
        && score_px(Option::Some(25.0_px)) == 50
        && score_px(Option::None) == 0
        && score_ref(opt) == 1
        && score_ref(Option::None) == 0
    {
        return 0;
    }
    return 1;
}
"#;
    let (ok, stdout, stderr, _) = compile_and_run_bin("t3_19", src);
    assert!(ok && stdout.contains("stmt match ok"), "t3_19 failed: {stderr}");
}

#[test]
fn t3_20_codegen_hygiene_collision_set_eval_rem_euclid_never() {
    // 1. 用户定义 struct String / struct Console 与大小写仅差首字母的 effect 互不冲突
    let src_hygiene = r#"
struct String { v: I32 }
struct Console { v: I32 }
effect Clock { fn now() -> I64; }
effect clock { fn tick() -> I64; }

fn read_both() -> I64 uses [Clock, clock] {
    return Clock.now() + clock.tick();
}

fn early(c: Bool) -> Option<I32> uses [] {
    if c {
        let _x: Option<I32> = Option::Some(if true { return Option::Some(7); } else { return Option::Some(7); });
        return _x;
    }
    return Option::None;
}

fn main() -> Int uses [Console] {
    let s: String = String { v: 1 };
    let c: Console = Console { v: 2 };
    // Array.set 越界时仍必须急切求值第 2 实参（不能短路吞掉副作用）
    let mut hits: I32 = 0;
    let mut arr: Array<I32, 2> = [1, 2];
    let ok_set: Bool = arr.set(99_u64, if true { hits = hits + 1; 42 } else { 0 });
    Console.println("hygiene ok");
    if s.v + c.v == 3 && !ok_set && hits == 1 && early(true) == Option::Some(7_i32) {
        return 0;
    }
    return 1;
}
"#;
    let (ok, stdout, stderr, _) = compile_and_run_bin("t3_20_hygiene", src_hygiene);
    assert!(ok && stdout.contains("hygiene ok"), "t3_20_hygiene failed: {stderr}");

    // 2. (-128_i8).rem_euclid(-1_i8) 在 rustc -O（release 优化）下也必须触发 Jian 确定性 trap
    let src_rem = r#"
fn main() -> Int uses [] {
    let a: I8 = -128_i8;
    let b: I8 = -1_i8;
    let _r: I8 = a.rem_euclid(b);
    return 0;
}
"#;
    let (rust_code, _) = jian::compile_to_rust_bin("t3_20_rem.jian", src_rem).unwrap();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("jian_s1a_t320_opt_{}_{}", std::process::id(), seq));
    let _ = fs::create_dir_all(&tmp_dir);
    let rs_path = tmp_dir.join("main.rs");
    let exe_path = tmp_dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    fs::write(&rs_path, &rust_code).unwrap();
    let compile = Command::new("rustc")
        .args(["-O", "-D", "warnings"])
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("invoke rustc -O");
    assert!(
        compile.status.success(),
        "rustc -O failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&exe_path).output().expect("run opt bin");
    let _ = fs::remove_dir_all(&tmp_dir);
    let err = String::from_utf8_lossy(&run.stderr);
    assert!(
        !run.status.success() && err.contains("Jian integer rem_euclid"),
        "expected Jian integer rem_euclid trap under -O, stderr={err}"
    );
}

// ============================================================================
// T5 · 既有回归、LSP 与多语言词表门禁（8 组）
// ============================================================================

#[test]
fn t5_01_zh_and_en_catalogs_cover_all_step1a_keys() {
    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    let required = [
        "E_LEX_INVALID_NUMBER.msg",
        "E_LEX_FLOAT_FORBIDDEN.msg",
        "E_PARSE_RETURN_VALUE.msg",
        "E_DUP_TYPE.msg",
        "E_RESERVED_TYPE_NAME.msg",
        "E_DUP_FIELD.msg",
        "E_DUP_VARIANT.msg",
        "E_RECURSIVE_TYPE.msg",
        "E_TYPE_TOO_LARGE.msg",
        "E_INVALID_FIXED_SCALE.msg",
        "E_DUP_UNIT_SUFFIX.msg",
        "E_FIXED_PRECISION.msg",
        "E_FIXED_OVERFLOW.msg",
        "E_FIXED_LITERAL_REQUIRED.msg",
        "E_INT_LITERAL_RANGE.msg",
        "E_RANGE_OVERFLOW.msg",
        "E_LOSSY_CONVERSION.msg",
        "E_INVALID_CAPACITY.msg",
        "E_SLICE_ESCAPE.msg",
        "E_SLICE_ALIAS_MUTATION.loop.msg",
        "E_SLICE_ALIAS_MUTATION.slice.msg",
        "E_ASSIGN_IMMUTABLE.var.msg",
        "E_INVALID_ASSIGN_TARGET.msg",
        "E_IF_EXPR_MISSING_ELSE.msg",
        "E_MATCH_NON_EXHAUSTIVE.msg",
        "W_MATCH_UNREACHABLE_ARM.msg",
        "E_PAT_UNKNOWN_FIELD.msg",
        "E_PAT_MISSING_FIELD.msg",
        "E_PAT_DUP_BINDING.msg",
        "E_PAT_OR_BINDING_MISMATCH.msg",
        "E_TRY_NON_RESULT.msg",
        "E_TRY_RETURN_MISMATCH.msg",
        "E_TRY_FORBIDDEN_CONTEXT.msg",
        "E_FORBIDDEN_CONTROL_FLOW.msg",
        "E_TYPE_ANNOTATION_NEEDED.msg",
        "E_LOOP_CONTROL_OUTSIDE.msg",
        "E_STRUCT_MISSING_FIELD.msg",
        "E_STRUCT_EXTRA_FIELD.msg",
        "E_STRUCT_DUP_FIELD.msg",
        "E_UNKNOWN_VARIANT.msg",
        "E_UNKNOWN_FIELD.msg",
        "E_UNKNOWN_METHOD.msg",
    ];
    for key in required {
        assert!(
            zh.get_template(key).is_some(),
            "missing zh template for {key}"
        );
        assert!(
            en.get_template(key).is_some(),
            "missing en template for {key}"
        );
    }
}

#[test]
fn t5_02_main_accepts_i64_alias_and_hello_compatible() {
    let src = r#"
fn main() -> I64 uses [Console] {
    Console.println("i64 main ok");
    return 0;
}
"#;
    let (ok, stdout, stderr, _) = compile_and_run_bin("t5_02", src);
    assert!(ok, "t5_02 failed: {stderr}");
    assert!(stdout.contains("i64 main ok"));
}

#[test]
fn t5_03_bad_cases_examples_keep_exact_codes() {
    let e1 = jian::check_source("effect_leak.jian", include_str!("../examples/bad_cases/effect_leak.jian"));
    assert!(e1.diagnostics.iter().any(|d| d.code == "E_EFFECT_VIOLATION"));
    let e2 = jian::check_source("typestate_bug.jian", include_str!("../examples/bad_cases/typestate_bug.jian"));
    assert!(e2.diagnostics.iter().any(|d| d.code == "E_SM_UNKNOWN_FIELD"));
    assert!(e2.diagnostics.iter().any(|d| d.code == "E_SM_NON_EXHAUSTIVE"));
    let e3 = jian::check_source("unit_and_range.jian", include_str!("../examples/bad_cases/unit_and_range.jian"));
    assert!(e3.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"));
    assert!(e3.diagnostics.iter().any(|d| d.code == "E_RANGE_VIOLATION"));
}

#[test]
fn t5_04_lsp_symbols_hover_and_colon_colon_definition() {
    let exe = env!("CARGO_BIN_EXE_jian");
    let mut child = Command::new(exe)
        .args(["lsp", "--lang", "zh"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jian lsp");

    let doc = concat!(
        "unit Tick = Fixed<scale = 4> suffix tk;\n",
        "struct Quote { px: Price }\n",
        "enum SessionPhase { Open, Closed }\n",
        "fn main() -> Int uses [] {\n",
        "    let p: SessionPhase = SessionPhase::Closed;\n",
        "    let q: Price = Price::from_raw(10);\n",
        "    return 0;\n",
        "}\n"
    );
    let doc_json = doc.replace('\n', "\\n");
    let frame = |s: &str| format!("Content-Length: {}\r\n\r\n{}", s.len(), s);
    let mut payload = String::new();
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
    ));
    payload.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///d:/s1a.jian","languageId":"jian","version":1,"text":"{doc_json}"}}}}}}"#
    )));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///d:/s1a.jian"}}}"#,
    ));
    // 光标停在 `SessionPhase::Closed` 的 `Closed` 上（第 4 行第 42 列）
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///d:/s1a.jian"},"position":{"line":4,"character":42}}}"#,
    ));
    // 光标停在 `Price::from_raw` 的 `from_raw` 上（第 5 行第 28 列）
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///d:/s1a.jian"},"position":{"line":5,"character":28}}}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":5,"method":"shutdown","params":null}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","method":"exit","params":null}"#,
    ));

    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    drop(child.stdin.take());

    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"Quote\""), "missing struct symbol: {stdout}");
    assert!(stdout.contains("\"SessionPhase\""), "missing enum symbol: {stdout}");
    assert!(stdout.contains("\"Tick\""), "missing unit symbol: {stdout}");
    assert!(stdout.contains("\"line\":2"), "expected jump to SessionPhase::Closed line 2: {stdout}");
    assert!(stdout.contains("from_raw(raw: I64)"), "expected Price::from_raw hover: {stdout}");
}

#[test]
fn t5_05_unit_fn_and_state_machine_with_new_types() {
    // 裸 `return;` 报错且带补全 `return ();` 提示
    let bad_ret = jian::check_source("u.jian", "fn f() -> Unit uses [] { return; }");
    assert!(bad_ret.has_errors());
    assert!(bad_ret
        .diagnostics
        .iter()
        .any(|d| d.hint_key.as_deref() == Some("E_PARSE_RETURN_VALUE.hint")));

    let src = r#"
fn log_only(msg: Str) -> Unit uses [Console] {
    Console.println(msg);
    return ();
}

state machine RichOrder {
    initial state Pending { sym: Option<FixedStr<16>>, seq: U32 }
    terminal state Done { sym: Option<FixedStr<16>>, total: Notional }
    event Confirm { px: Price, qty: Qty }

    on Pending + Confirm when state.sym.is_some() -> Done {
        sym: state.sym,
        total: event.px * event.qty,
    }
    on Pending + Confirm when state.sym.is_none() -> Done {
        sym: state.sym,
        total: 0,
    }
}

fn main() -> Int uses [Console] {
    let _u: Unit = log_only("unit ok");
    return 0;
}
"#;
    let (ok, stdout, stderr, _) = compile_and_run_bin("t5_05", src);
    assert!(ok, "t5_05 failed: {stderr}");
    assert!(stdout.contains("unit ok"));
}

#[test]
fn t5_06_generated_rust_forbids_unsafe() {
    // M-06: 编译器 crate 本身（lib.rs & main.rs）与生成 Rust 均强约束 #![forbid(unsafe_code)]
    assert!(include_str!("../src/lib.rs").contains("#![forbid(unsafe_code)]"));
    assert!(include_str!("../src/main.rs").contains("#![forbid(unsafe_code)]"));
    let (code, _) = jian::compile_to_rust(
        "clean.jian",
        "fn add(a: I32, b: I32) -> I32 uses [] { return a + b; }",
    )
    .unwrap();
    assert!(code.contains("#![forbid(unsafe_code)]"));
    assert!(!code.contains("unsafe {"));
}

#[test]
fn t5_07_zero_external_deps_preserved() {
    // Workspace 拆分后：jian-vm 保持绝对零依赖，jian-core 与根包仅允许引用本仓 path Crate
    let vm_toml = include_str!("../crates/jian-vm/Cargo.toml");
    let vm_deps = vm_toml.split("[dependencies]").nth(1).unwrap_or("").trim();
    assert!(
        vm_deps.is_empty(),
        "crates/jian-vm must keep zero external dependencies, found: {vm_deps}"
    );
    let root_toml = include_str!("../Cargo.toml");
    let root_deps = root_toml.split("[dependencies]").nth(1).unwrap_or("");
    for line in root_deps.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            break;
        }
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        assert!(
            t.contains("path = \"crates/"),
            "root Cargo.toml must only depend on local workspace crates, found: {t}"
        );
    }
}

#[test]
fn t5_08_lsp_lossy_completion_and_qualified_def_isolation() {
    let exe = env!("CARGO_BIN_EXE_jian");
    let mut child = Command::new(exe)
        .args(["lsp", "--lang", "zh"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jian lsp");

    let doc_incomplete = concat!(
        "enum SessionPhase { Open, Closed }\n",
        "fn from_raw() -> I64 uses [] { return 0; }\n",
        "fn main() -> Int uses [] {\n",
        "    let p: SessionPhase = SessionPhase::\n",
        "    let s: FixedStr<8> = FixedStr<8>::\n",
        "    let o: Option<I32> = Option::\n",
        "    let q: Price = Price::from_raw(10);\n",
        "    return 0;\n",
        "}\n"
    );
    let doc_json = doc_incomplete.replace('\n', "\\n");
    let frame = |s: &str| format!("Content-Length: {}\r\n\r\n{}", s.len(), s);
    let mut payload = String::new();
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
    ));
    payload.push_str(&frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///d:/lossy.jian","languageId":"jian","version":1,"text":"{doc_json}"}}}}}}"#
    )));
    // 行 3: `    let p: SessionPhase = SessionPhase::` (col 40)
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///d:/lossy.jian"},"position":{"line":3,"character":40}}}"#,
    ));
    // 行 4: `    let s: FixedStr<8> = FixedStr<8>::` (col 38)
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///d:/lossy.jian"},"position":{"line":4,"character":38}}}"#,
    ));
    // 行 5: `    let o: Option<I32> = Option::` (col 33)
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///d:/lossy.jian"},"position":{"line":5,"character":33}}}"#,
    ));
    // 行 6: `    let q: Price = Price::from_raw(10);` 光标在 `from_raw` (col 28) -> 不得误跳到用户同名 `fn from_raw`
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":5,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///d:/lossy.jian"},"position":{"line":6,"character":28}}}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","id":6,"method":"shutdown","params":null}"#,
    ));
    payload.push_str(&frame(
        r#"{"jsonrpc":"2.0","method":"exit","params":null}"#,
    ));

    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    drop(child.stdin.take());

    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"label\":\"Open\""), "expected SessionPhase::Open completion: {stdout}");
    assert!(stdout.contains("\"label\":\"Closed\""), "expected SessionPhase::Closed completion: {stdout}");
    assert!(stdout.contains("\"label\":\"from_str\""), "expected FixedStr<8>::from_str completion: {stdout}");
    assert!(stdout.contains("\"label\":\"Some\""), "expected Option::Some completion: {stdout}");
    assert!(stdout.contains("\"label\":\"None\""), "expected Option::None completion: {stdout}");
    assert!(
        stdout.contains(r#""id":5,"result":null"#),
        "Price::from_raw definition must NOT jump to unrelated top-level fn from_raw: {stdout}"
    );
}
