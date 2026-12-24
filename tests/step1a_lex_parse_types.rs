//! 简律 (Jian) Step 1A 测试套件：T1（词法与解析 12 组）+ T2（类型、位宽、定点与精化 17 组）。

use jian::i18n::{Locale, MessageCatalog};
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn assert_has_code(src: &str, expected_code: &str) {
    let out = jian::check_source("test.jian", src);
    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    for d in &out.diagnostics {
        let zt = d.format_text(&zh);
        let et = d.format_text(&en);
        assert!(
            !zt.contains("<missing-i18n-key"),
            "missing zh i18n key in: {zt}"
        );
        assert!(
            !et.contains("<missing-i18n-key"),
            "missing en i18n key in: {et}"
        );
    }
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "expected diagnostic {expected_code}, got: {:?}",
        out.diagnostics
    );
}

fn compile_and_run_bin(tag: &str, src: &str) -> (bool, String, String) {
    let (rust_code, _warnings) =
        jian::compile_to_rust_bin(&format!("{tag}.jian"), src).unwrap_or_else(|diags| {
            panic!("expected {tag} to compile, got diagnostics: {diags:?}");
        });
    assert!(
        rust_code.contains("#![forbid(unsafe_code)]"),
        "generated code must forbid unsafe"
    );

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "jian_s1a_t12_{}_{}_{}",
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
    )
}

// ============================================================================
// T1 · 词法与语法解析（12 组）
// ============================================================================

#[test]
fn t1_01_i64_min_i128_min_and_u64_max_lex_parse_e2e() {
    let src = r#"
fn main() -> Int uses [] {
    let a: I64 = -9223372036854775808_i64;
    let b: I128 = -170141183460469231731687303715884105728_i128;
    let c: U64 = 18446744073709551615_u64;
    let d: I8 = -128_i8;
    let e: I16 = -32768_i16;
    let f: I32 = -2147483648_i32;
    if a < 0 && b < 0 && c > 0 && d < 0 && e < 0 && f < 0 {
        let a_ok: Bool = a.checked_sub(1_i64).is_none();
        let b_ok: Bool = b.checked_sub(1_i128).is_none();
        let c_ok: Bool = c.checked_add(1_u64).is_none();
        let d_ok: Bool = d.checked_sub(1_i8).is_none();
        let e_ok: Bool = e.checked_sub(1_i16).is_none();
        let f_ok: Bool = f.checked_sub(1_i32).is_none();
        if a_ok && b_ok && c_ok && d_ok && e_ok && f_ok {
            return 0;
        }
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_01", src);
    assert!(ok, "t1_01 failed: {stderr}");
}

#[test]
fn t1_02_range_vs_decimal_lookahead() {
    let src = r#"
fn main() -> Int uses [] {
    let mut sum: I64 = 0;
    for i in 0..10 {
        sum = sum + i;
    }
    let mut cnt: U32 = 0;
    for j in 250_u8..=255_u8 {
        cnt = cnt + 1;
    }
    let m: Option<I64> = 100_i64.checked_add(1);
    let cmp_ok: Bool = 1_i32 < 2_i32;
    let fs: Option<FixedStr<8>> = FixedStr<8>::from_str("x");
    if sum == 45 && cnt == 6 && m == Option::Some(101) && cmp_ok && fs.is_some() {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_02", src);
    assert!(ok, "t1_02 failed: {stderr}");
}

#[test]
fn t1_03_bare_float_rejected() {
    let src = "fn f() -> Price uses [] { let x: Price = 3.14; return x; }";
    assert_has_code(src, "E_LEX_FLOAT_FORBIDDEN");
}

#[test]
fn t1_04_no_underscore_suffix_rejected() {
    assert_has_code(
        "fn f() -> U32 uses [] { let x: U32 = 42u32; return x; }",
        "E_LEX_INVALID_NUMBER",
    );
    assert_has_code(
        "fn f() -> Int uses [] { let y: Int = 100_; return y; }",
        "E_LEX_INVALID_NUMBER",
    );
}

#[test]
fn t1_05_struct_lit_disambiguation() {
    let src = r#"
struct Pt { x: I32, y: I32 }
enum Ev { Move { x: I32, y: I32 }, Stop }
fn main() -> Int uses [] {
    let a: I32 = 1;
    let b: I32 = 1;
    let p: Pt = Pt { x: 1, y: 2 };
    let e: Ev = Ev::Move { x: 1, y: 2 };
    if a == b {
        if (Pt { x: 1, y: 2 }) == p && (Ev::Move { x: 1, y: 2 }) == e {
            return 0;
        }
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_05", src);
    assert!(ok, "t1_05 failed: {stderr}");
}

#[test]
fn t1_06_else_if_chain_stmt_and_expr() {
    let src = r#"
fn classify(x: I32) -> I32 uses [] {
    let mut tag: I32 = 0;
    if x < 0 {
        tag = -1;
    } else if x == 0 {
        tag = 0;
    } else {
        tag = 1;
    }
    let v: I32 = if tag < 0 {
        if x < -10 {
            tag = -2;
        }
        -x
    } else if tag == 0 {
        0
    } else {
        x
    };
    return v;
}
fn main() -> Int uses [] {
    if classify(-15) == 15 && classify(0) == 0 && classify(7) == 7 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_06", src);
    assert!(ok, "t1_06 failed: {stderr}");
}

#[test]
fn t1_07_postfix_chain_and_try() {
    let src = r#"
struct Boxed { name: Str }
fn sym_len(arr: Array<Boxed, 2>) -> Option<U64> uses [] {
    let n: U64 = FixedStr<8>::from_str(arr[0].name)?.len();
    return Option::Some(n);
}
fn main() -> Int uses [] {
    let arr: Array<Boxed, 2> = [Boxed { name: "rb2705" }, Boxed { name: "ag2701" }];
    if sym_len(arr) == Option::Some(6_u64) {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_07", src);
    assert!(ok, "t1_07 failed: {stderr}");
}

#[test]
fn t1_08_unit_context_keyword_suffix() {
    let src = r#"
unit Tick = Fixed<scale = 4> suffix tk;
struct S { suffix: I32, scale: I32 }
fn main() -> Int uses [] {
    let t: Tick = 1.2500_tk;
    let s: S = S { suffix: 3, scale: 4 };
    if t.raw() == 12500 && s.suffix + s.scale == 7 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_08", src);
    assert!(ok, "t1_08 failed: {stderr}");
}

#[test]
fn t1_09_enum_all_three_variant_kinds_and_empty() {
    let src = r#"
enum A { Closed, Code(I32), Detail { px: Price, ok: Bool } }
enum B { Closed }
enum Empty {}
fn absurd(e: Empty) -> I32 uses [] {
    return match e {};
}
fn score(a: A, b: B) -> I32 uses [] {
    let v: I32 = match a {
        A::Closed => 1,
        A::Code(c) => c,
        A::Detail { px, ok } => if ok && px > 0 { 10 } else { 0 },
    };
    let bv: I32 = match b {
        B::Closed => 2,
    };
    return v + bv;
}
fn main() -> Int uses [] {
    let r1: I32 = score(A::Closed, B::Closed);
    let r2: I32 = score(A::Code(5), B::Closed);
    let r3: I32 = score(A::Detail { px: 1.5_px, ok: true }, B::Closed);
    if r1 == 3 && r2 == 7 && r3 == 12 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_09", src);
    assert!(ok, "t1_09 failed: {stderr}");
}

#[test]
fn t1_10_invalid_assign_target_rejected() {
    assert_has_code(
        "fn f(a: I32, b: I32) -> I32 uses [] { (a + b) = 1; return 0; }",
        "E_INVALID_ASSIGN_TARGET",
    );
    assert_has_code(
        "fn g() -> I32 uses [] { return 1; } fn f() -> I32 uses [] { g() = 2; return 0; }",
        "E_INVALID_ASSIGN_TARGET",
    );
    assert_has_code(
        "fn f() -> Bool uses [] { return [1_i32, 2_i32].set(0, 9); }",
        "E_ASSIGN_IMMUTABLE",
    );
}

#[test]
fn t1_11_lex_u128_overflow_and_double_underscore() {
    assert_has_code(
        "fn f() -> Int uses [] { return 99999999999999999999999999999999999999999; }",
        "E_LEX_INT_OVERFLOW",
    );
    assert_has_code(
        "fn f() -> Int uses [] { return 1__000; }",
        "E_LEX_INVALID_NUMBER",
    );
    assert_has_code(
        "fn f() -> U32 uses [] { return 42_u32_bad; }",
        "E_LEX_INVALID_NUMBER",
    );
    assert_has_code(
        "fn f(a: Array<I32, 4_px>) -> I32 uses [] { return a[0]; }",
        "E_PARSE_EXPECTED_INT",
    );
}

#[test]
fn t1_12_enum_unit_variant_in_if_cond_and_wildcard_for() {
    let src = r#"
enum SessionPhase { Open, Closed }
fn main() -> Int uses [] {
    let phase: SessionPhase = SessionPhase::Closed;
    let mut n: I32 = 0;
    if phase == SessionPhase::Closed {
        for _ in 0..4 {
            let _: I32 = 1;
            n = n + 1;
        }
    }
    let m: I32 = match phase {
        SessionPhase::Open => 0,
        SessionPhase::Closed => n
    };
    if m == 4 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t1_12", src);
    assert!(ok, "t1_12 failed: {stderr}");
}

// ============================================================================
// T2 · 类型、位宽、定点与精化正反例（17 组）
// ============================================================================

#[test]
fn t2_01_exact_width_no_implicit_cast() {
    assert_has_code(
        "fn f(a: I32, b: I64) -> I64 uses [] { let _x: I64 = a + b; return 0; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> U8 uses [] { let x: U8 = 256; return x; }",
        "E_INT_LITERAL_RANGE",
    );
    assert_has_code(
        "fn f() -> I8 uses [] { let y: I8 = -129; return y; }",
        "E_INT_LITERAL_RANGE",
    );
    assert_has_code(
        "fn f() -> U32 uses [] { let z: U32 = -1; return z; }",
        "E_INT_LITERAL_RANGE",
    );
    assert_has_code(
        "fn f() -> U8 uses [] { return -1_u8; }",
        "E_INT_LITERAL_RANGE",
    );
}

#[test]
fn t2_02_lossless_from_vs_checked_try_from() {
    assert_has_code(
        "fn f(a: I64) -> I32 uses [] { return I32::from(a); }",
        "E_LOSSY_CONVERSION",
    );
    assert_has_code(
        "fn f(a: I32) -> U32 uses [] { return U32::from(a); }",
        "E_LOSSY_CONVERSION",
    );
    let src = r#"
fn main() -> Int uses [] {
    let a: I32 = 42;
    let wide: I64 = I64::from(a);
    let big: I64 = 9223372036854775807_i64;
    let narrow_fail: Option<I32> = I32::try_from(big);
    let narrow_ok: Option<I32> = I32::try_from(wide);
    let w128: I128 = I128::from(big);
    if wide == 42 && narrow_fail.is_none() && narrow_ok == Option::Some(42_i32) && w128 > 0 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_02", src);
    assert!(ok, "t2_02 failed: {stderr}");
}

#[test]
fn t2_03_fixed_bare_nonzero_int_rejected() {
    assert_has_code(
        "fn f() -> Price uses [] { let p: Price = 3000; return p; }",
        "E_FIXED_LITERAL_REQUIRED",
    );
    assert_has_code(
        "fn f(p: Price<10..=100>) -> Price uses [] { return p; }",
        "E_FIXED_LITERAL_REQUIRED",
    );
    let src = r#"
fn main() -> Int uses [] {
    let z: Price = 0;
    let p: Price = 10.5_px;
    if z == 0 && p > 0 && 0 < p {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_03", src);
    assert!(ok, "t2_03 failed: {stderr}");
}

#[test]
fn t2_04_fixed_precision_and_overflow() {
    assert_has_code(
        "fn f() -> Price uses [] { return 1.123456789_px; }",
        "E_FIXED_PRECISION",
    );
    assert_has_code(
        "fn f() -> Price uses [] { return 999999999999.0_px; }",
        "E_FIXED_OVERFLOW",
    );
    assert_has_code(
        "unit Bad = Fixed<scale = 13>;",
        "E_INVALID_FIXED_SCALE",
    );
}

#[test]
fn t2_05_fixed_dimensional_algebra() {
    assert_has_code(
        "fn f(p: Price, q: Qty) -> Price uses [] { return p + q; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f(p: Price, n: Notional) -> Price uses [] { return p + n; }",
        "E_TYPE_MISMATCH",
    );
    let src = r#"
unit UsdPrice = Fixed<scale = 8> suffix usd;
fn main() -> Int uses [] {
    let px: Price = 100.00_px;
    let qty: Qty = 2.5_qty;
    let nt: Notional = px * qty;
    let bps: Bps<0..=1000> = 100;
    let fee: Notional = nt * bps;
    let u: UsdPrice = 200.0_usd;
    let u_fee: UsdPrice = u * bps;
    let ticks: I64 = 4.1235_px / 0.001_px;
    let rem: Price = 4.1235_px % 0.001_px;
    if nt == 250.00_nt && fee == 2.50_nt && u_fee == 2.0_usd && ticks == 4123 && rem == 0.0005_px {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_05", src);
    assert!(ok, "t2_05 failed: {stderr}");
}

#[test]
fn t2_06_generalized_refinement_and_bps_neg() {
    assert_has_code(
        "fn f(a: I32<1..=10>) -> I32<2..=10> uses [] { return a; }",
        "E_RANGE_VIOLATION",
    );
    assert_has_code(
        "fn f(b: Bps<-9223372036854775808..=0>) -> Bps<0..=10> uses [] { let _x: Bps<0..=10> = -b; return 0; }",
        "E_RANGE_OVERFLOW",
    );
    let src = r#"
fn widen(a: I32<1..=10>) -> I32<0..=20> uses [] {
    return a;
}
fn flip(slip: Bps<-50..=100>) -> Bps<-100..=100> uses [] {
    let neg: Bps<-100..=100> = -slip;
    return neg;
}
fn main() -> Int uses [] {
    let a: I32<1..=10> = 5;
    let b: I32<0..=20> = widen(a);
    let s: Bps<-50..=100> = 25;
    let f: Bps<-100..=100> = flip(s);
    if b == 5 && f == -25 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_06", src);
    assert!(ok, "t2_06 failed: {stderr}");
}

#[test]
fn t2_07_recursive_type_cycle_rejected() {
    assert_has_code("struct Node { next: Node }", "E_RECURSIVE_TYPE");
    assert_has_code(
        "enum A { B(B) } struct B { a: A }",
        "E_RECURSIVE_TYPE",
    );
}

#[test]
fn t2_08_reserved_and_dup_type_rejected() {
    assert_has_code("struct Price { x: I32 }", "E_RESERVED_TYPE_NAME");
    assert_has_code("struct Foo { x: I32 } enum Foo { A }", "E_DUP_TYPE");
    assert_has_code("unit A = Fixed<scale = 8> suffix px;", "E_DUP_UNIT_SUFFIX");
    assert_has_code("unit B = Fixed<scale = 4> suffix u32;", "E_DUP_UNIT_SUFFIX");
}

#[test]
fn t2_09_checked_overflow_traps_at_runtime() {
    // 1. i64::MAX + 1 必须触发 Jian 运行期 trap 退出非零
    let trap_add = r#"
fn main() -> Int uses [] {
    let m: I64 = 9223372036854775807_i64;
    let _x: I64 = m + 1;
    return 0;
}
"#;
    let (ok1, _, err1) = compile_and_run_bin("t2_09_add", trap_add);
    assert!(!ok1 && err1.contains("Jian "), "expected Jian trap on i64::MAX + 1, stderr={err1}");

    // 2. i64::MIN / -1 必须 trap
    let trap_div = r#"
fn main() -> Int uses [] {
    let m: I64 = -9223372036854775808_i64;
    let d: I64 = -1;
    let _x: I64 = m / d;
    return 0;
}
"#;
    let (ok2, _, err2) = compile_and_run_bin("t2_09_div", trap_div);
    assert!(!ok2 && err2.contains("Jian "), "expected Jian trap on i64::MIN / -1, stderr={err2}");

    // 3. i64::MIN % -1 必须 trap
    let trap_rem = r#"
fn main() -> Int uses [] {
    let m: I64 = -9223372036854775808_i64;
    let d: I64 = -1;
    let _x: I64 = m % d;
    return 0;
}
"#;
    let (ok3, _, err3) = compile_and_run_bin("t2_09_rem", trap_rem);
    assert!(!ok3 && err3.contains("Jian "), "expected Jian trap on i64::MIN % -1, stderr={err3}");

    // 4. i128::MIN / -1 必须 trap
    let trap_i128 = r#"
fn main() -> Int uses [] {
    let m: I128 = -170141183460469231731687303715884105728_i128;
    let d: I128 = -1_i128;
    let _x: I128 = m / d;
    return 0;
}
"#;
    let (ok_i128, _, err_i128) = compile_and_run_bin("t2_09_i128", trap_i128);
    assert!(
        !ok_i128 && err_i128.contains("Jian "),
        "expected Jian trap on i128::MIN / -1, stderr={err_i128}"
    );

    // 5. Price(i64::MAX) + Price(1) 必须 trap，而 checked_add 返回 Option::None
    let trap_px = r#"
fn main() -> Int uses [] {
    let p: Price = Price::from_raw(9223372036854775807_i64);
    let _x: Price = p + Price::from_raw(1);
    return 0;
}
"#;
    let (ok4, _, err4) = compile_and_run_bin("t2_09_px", trap_px);
    assert!(!ok4 && err4.contains("Jian "), "expected Jian trap on Price overflow, stderr={err4}");

    let safe_checked = r#"
fn main() -> Int uses [] {
    let p: Price = Price::from_raw(9223372036854775807_i64);
    if p.checked_add(Price::from_raw(1)).is_none() {
        return 0;
    }
    return 1;
}
"#;
    let (ok5, _, stderr) = compile_and_run_bin("t2_09_safe", safe_checked);
    assert!(ok5, "checked_add failed: {stderr}");
}

#[test]
fn t2_10_try_operator_option_and_result() {
    let src = r#"
fn half(x: I32) -> Option<I32> uses [] {
    if x % 2 == 0 {
        return Option::Some(x / 2);
    }
    return Option::None;
}
fn sum_halves(a: I32, b: I32) -> Option<I32> uses [] {
    let x: I32 = half(a)? + half(b)?;
    return Option::Some(x);
}
fn parse_pos(x: I32) -> Result<I32, Str> uses [] {
    if x > 0 {
        return Result::Ok(x);
    }
    return Result::Err("non-positive");
}
fn add_pos(a: I32, b: I32) -> Result<I32, Str> uses [] {
    let s: I32 = parse_pos(a)? + parse_pos(b)?;
    return Result::Ok(s);
}
fn main() -> Int uses [] {
    let o1: Option<I32> = sum_halves(4, 6);
    let o2: Option<I32> = sum_halves(4, 5);
    let r1: Result<I32, Str> = add_pos(3, 4);
    let r2: Result<I32, Str> = add_pos(3, -1);
    if o1.unwrap_or(0) == 5 && o2.is_none() && r1.is_ok() && r2.is_err() {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_10", src);
    assert!(ok, "t2_10 failed: {stderr}");
}

#[test]
fn t2_11_try_operator_negative_cases() {
    assert_has_code(
        "fn f(x: I32) -> Option<I32> uses [] { let _y: I32 = x?; return Option::None; }",
        "E_TRY_NON_RESULT",
    );
    assert_has_code(
        "fn f(x: Option<I32>) -> Result<I32, Str> uses [] { let y: I32 = x?; return Result::Ok(y); }",
        "E_TRY_RETURN_MISMATCH",
    );
    assert_has_code(
        "fn f(x: Result<I32, I32>) -> Result<I32, Str> uses [] { let y: I32 = x?; return Result::Ok(y); }",
        "E_TRY_RETURN_MISMATCH",
    );
    assert_has_code(
        "fn f(opt: Option<I32>) -> Option<I32> uses [] requires opt? == 1 { return opt; }",
        "E_TRY_FORBIDDEN_CONTEXT",
    );
}

#[test]
fn t2_12_div_and_rem_by_zero_rejected() {
    assert_has_code("fn f(x: I64) -> I64 uses [] { return x / 0; }", "E_DIV_BY_ZERO");
    assert_has_code("fn f(x: I64) -> I64 uses [] { return x % 0; }", "E_DIV_BY_ZERO");
    assert_has_code("fn f(p: Price) -> Price uses [] { return p % 0_px; }", "E_DIV_BY_ZERO");
    assert_has_code("fn f(p: Price) -> I64 uses [] { return p / 0_px; }", "E_DIV_BY_ZERO");
}

#[test]
fn t2_13_fixed_min_i64_literal_and_neg_notional_saturate_e2e() {
    let src = r#"
fn notional_saturating(px: Price, qty: Qty, mult: I64) -> Notional uses [] {
    let p128: I128 = I128::from(px.raw());
    let q128: I128 = I128::from(qty.raw());
    let m128: I128 = I128::from(mult);
    let prod: Option<I128> = match p128.checked_mul(q128) {
        Option::Some(v) => v.checked_mul(m128),
        Option::None => Option::None,
    };
    let raw: I64 = match prod {
        Option::Some(p) => match I64::try_from(p / 100_000_000_i128) {
            Option::Some(v) => v,
            Option::None => if p < 0 { -9223372036854775808_i64 } else { 9223372036854775807_i64 },
        },
        Option::None => {
            let neg: Bool = (px.raw() < 0) != ((qty.raw() < 0) != (mult < 0));
            if px.raw() == 0 || qty.raw() == 0 || mult == 0 {
                0
            } else if neg {
                -9223372036854775808_i64
            } else {
                9223372036854775807_i64
            }
        },
    };
    return Notional::from_raw(raw);
}
fn main() -> Int uses [] {
    let min_px: Price = -92233720368.54775808_px;
    let sat_neg: Notional = notional_saturating(min_px, 1000.0_qty, 10);
    if min_px.raw() == -9223372036854775808_i64 && sat_neg.raw() == -9223372036854775808_i64 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_13", src);
    assert!(ok, "t2_13 failed: {stderr}");
}

#[test]
fn t2_14_refined_var_arithmetic_and_branch_merge() {
    // 凸包合并可证伪测试：I32<1..=5> ∪ I32<6..=10> 取负为 I32<-10..=-1>，收窄到 I32<-9..=-1> 必报 E_RANGE_VIOLATION
    assert_has_code(
        r#"
fn bad_hull(a: I32<1..=5>, b: I32<6..=10>, c: Bool) -> I32<-9..=-1> uses [] {
    let neg_hull: I32<-9..=-1> = -(if c { a } else { b });
    return neg_hull;
}
"#,
        "E_RANGE_VIOLATION",
    );

    let src = r#"
fn calc(x: I32<5..=10>, a: I32<1..=5>, b: I32<6..=10>, c: Bool) -> I32 uses [] {
    let neg_hull: I32<-10..=-1> = -(if c { a } else { b });
    let hull_plus: I32 = (if c { a } else { b }) + 1;
    if x < 100 {
        return x + 1 - neg_hull + hull_plus;
    }
    return 0;
}
fn main() -> Int uses [] {
    let x: I32<5..=10> = 7;
    let a: I32<1..=5> = 3;
    let b: I32<6..=10> = 8;
    if calc(x, a, b, true) == 15 && calc(x, a, b, false) == 25 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_14", src);
    assert!(ok, "t2_14 failed: {stderr}");
}

#[test]
fn t2_15_struct_enum_decl_and_ctor_negative_diagnostics() {
    assert_has_code("struct S { a: I32, a: U32 }", "E_DUP_FIELD");
    assert_has_code("enum E { A, A }", "E_DUP_VARIANT");
    assert_has_code(
        "struct S { a: I32, b: I32 } fn f() -> S uses [] { return S { a: 1 }; }",
        "E_STRUCT_MISSING_FIELD",
    );
    assert_has_code(
        "struct S { a: I32 } fn f() -> S uses [] { return S { a: 1, z: 2 }; }",
        "E_STRUCT_EXTRA_FIELD",
    );
    assert_has_code(
        "struct S { a: I32 } fn f() -> S uses [] { return S { a: 1, a: 2 }; }",
        "E_STRUCT_DUP_FIELD",
    );
    assert_has_code(
        "enum E { A } fn f() -> E uses [] { return E::Nope; }",
        "E_UNKNOWN_VARIANT",
    );
    assert_has_code(
        "struct S { a: I32 } fn f(s: S) -> I32 uses [] { return s.nope; }",
        "E_UNKNOWN_FIELD",
    );
    assert_has_code(
        "fn f(x: I32) -> I32 uses [] { return x.nope(); }",
        "E_UNKNOWN_METHOD",
    );
    assert_has_code(
        "fn f() -> Bool uses [] { return Option::None == Option::None; }",
        "E_TYPE_ANNOTATION_NEEDED",
    );
    assert_has_code(
        "enum E { A, B } fn f() -> Bool uses [] { return E::A < E::B; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> Bool uses [] { return true < false; }",
        "E_TYPE_MISMATCH",
    );
}

#[test]
fn t2_16_indirect_unboxed_recursive_types_rejected() {
    assert_has_code("struct Node { next: Option<Node> }", "E_RECURSIVE_TYPE");
    assert_has_code("struct R { v: Result<R, Str> }", "E_RECURSIVE_TYPE");
    assert_has_code("struct A { xs: Array<A, 2> }", "E_RECURSIVE_TYPE");
    assert_has_code("struct B { rb: RingBuf<B, 2> }", "E_RECURSIVE_TYPE");
}

#[test]
fn t2_17_try_ensures_violation_traps_and_forbidden_return() {
    // 1. `?` 早返回必须仍经过 `ensures` 检验并在违约时 trap
    let src = r#"
fn fail_early(x: Result<I32, Str>) -> Result<I32, Str>
    uses []
    ensures result == Result::Ok(1)
{
    let v: I32 = x?;
    return Result::Ok(v);
}
fn main() -> Int uses [] {
    let _r: Result<I32, Str> = fail_early(Result::Err("boom"));
    return 0;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_17", src);
    assert!(
        !ok && stderr.contains("Jian "),
        "expected Jian ensures trap on ? early return Err, stderr={stderr}"
    );

    // 2. 纯谓词（requires / ensures / 状态机 when 守卫与字段初始化）内禁止 return / break
    assert_has_code(
        "fn f(x: I32) -> I32 uses [] requires if x < 0 { return 0; } else { true } { return x; }",
        "E_FORBIDDEN_CONTROL_FLOW",
    );
    assert_has_code(
        "fn f(x: I32) -> I32 uses [] ensures if result < 0 { return 0; } else { true } { return x; }",
        "E_FORBIDDEN_CONTROL_FLOW",
    );
    assert_has_code(
        r#"
state machine M {
    initial state S1 { v: I32 }
    terminal state S2 { v: I32 }
    event E { x: I32 }
    on S1 + E when if event.x > 0 { return 0; } else { true } -> S2 { v: 1 }
}
"#,
        "E_FORBIDDEN_CONTROL_FLOW",
    );
    assert_has_code(
        r#"
state machine M {
    initial state S1 { v: I32 }
    terminal state S2 { v: I32 }
    event E { x: I32 }
    on S1 + E -> S2 { v: if event.x > 0 { return 0; } else { 1 } }
}
"#,
        "E_FORBIDDEN_CONTROL_FLOW",
    );
}

#[test]
fn t2_18_bidirectional_arithmetic_and_negation() {
    assert_has_code(
        "fn f() -> I32 uses [] { let x: I32 = 1 + 2_i64; return x; }",
        "E_TYPE_MISMATCH",
    );
    let src = r#"
fn main() -> Int uses [] {
    let a: I32 = 1 + 2;
    let b: I32 = -(1 + 2);
    let c: U32 = (10 + 20) * 3;
    let d: I16 = (100 - 40) / 2;
    if a == 3 && b == -3 && c == 90 && d == 30 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_18", src);
    assert!(ok, "t2_18 failed: {stderr}");
}

#[test]
fn t2_19_match_binding_preserves_refinement() {
    // 拆包后的绑定保留精化区间，收窄依然报错
    assert_has_code(
        r#"
fn bad(opt: Option<I32<1..=10>>) -> I32<2..=10> uses [] {
    return match opt {
        Option::Some(v) => v,
        Option::None => 2,
    };
}
"#,
        "E_RANGE_VIOLATION",
    );

    let src = r#"
struct FeeWrap { bps: Bps<0..=1000> }
fn extract_bps(opt: Option<Bps<0..=1000>>) -> Bps<0..=1000> uses [] {
    return match opt {
        Option::Some(b) => b,
        Option::None => 0,
    };
}
fn extract_wrap(w: FeeWrap) -> Bps<0..=1000> uses [] {
    return match w {
        FeeWrap { bps } => bps,
    };
}
fn main() -> Int uses [] {
    let b: Bps<0..=1000> = 250;
    let o: Option<Bps<0..=1000>> = Option::Some(b);
    let r1: Bps<0..=1000> = extract_bps(o);
    let r2: Bps<0..=1000> = extract_wrap(FeeWrap { bps: b });
    if r1 == 250 && r2 == 250 {
        return 0;
    }
    return 1;
}
"#;
    let (ok, _, stderr) = compile_and_run_bin("t2_19", src);
    assert!(ok, "t2_19 failed: {stderr}");
}

#[test]
fn t2_20_strict_path_type_args_validation() {
    assert_has_code(
        "fn f() -> Option<I32> uses [] { return Option<I32, I32>::None; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> Option<I32> uses [] { return Option<8>::None; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> Option<I32> uses [] { return Option<I32, I32>::Some(1); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> Result<I32, Str> uses [] { return Result<I32>::Ok(1); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> FixedStr<8> uses [] { return FixedStr<I32>::empty(); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> FixedStr<8> uses [] { return FixedStr<8, 16>::empty(); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> RingBuf<I32, 4> uses [] { return RingBuf<I32>::new(); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> RingBuf<I32, 4> uses [] { return RingBuf<4, I32>::new(); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f(x: I8) -> I32 uses [] { return I32<I64>::from(x); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "fn f() -> Price uses [] { return Price<8>::from_raw(1); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "enum Side { Buy } fn f() -> Side uses [] { return Side<I32>::Buy; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "enum Ev { A(I32), S { x: I32 } } fn f() -> Ev uses [] { return Ev<I32>::A(1); }",
        "E_TYPE_MISMATCH",
    );
    assert_has_code(
        "enum Ev { A(I32), S { x: I32 } } fn f() -> Ev uses [] { return Ev<I32>::S { x: 1 }; }",
        "E_TYPE_MISMATCH",
    );
}

#[test]
fn t2_21_alignment_aware_stack_size_and_diamond_dag_linear() {
    // 1. 含对齐填充的容器超过 256KB 必须触发 E_TYPE_TOO_LARGE
    // Option<I128> = 32B => 10_000 * 32 = 320_000B > 256KB
    assert_has_code(
        "fn f(rb: RingBuf<I128, 10000>) -> U64 uses [] { return rb.len(); }",
        "E_TYPE_TOO_LARGE",
    );
    // BadAlign { a: U8, b: I128 } 对齐填充至 32B => 15_000 * 32 = 480_000B > 256KB
    assert_has_code(
        "struct BadAlign { a: U8, b: I128 } fn f(a: Array<BadAlign, 15000>) -> U64 uses [] { return a.len(); }",
        "E_TYPE_TOO_LARGE",
    );

    // 2. 32 层菱形 DAG：线性记忆化 O(V+E) 必须在毫秒级完成，绝不指数退化卡死
    let mut dag_struct = String::from("struct S0 { x: U8 }\n");
    for i in 1..=32 {
        dag_struct.push_str(&format!("struct S{i} {{ a: S{}, b: S{} }}\n", i - 1, i - 1));
    }
    dag_struct.push_str("fn f(s: S32) -> I32 uses [] { return 0; }\n");
    assert_has_code(&dag_struct, "E_TYPE_TOO_LARGE");

    // 32 层菱形 enum DAG（枚举尺寸取变体最大值，总栈尺寸仅 O(32)，应零报错且毫秒级通过）
    let mut dag_enum = String::from("enum E0 { Leaf(U8) }\n");
    for i in 1..=32 {
        dag_enum.push_str(&format!("enum E{i} {{ L(E{}), R(E{}) }}\n", i - 1, i - 1));
    }
    dag_enum.push_str("fn f(e: E32) -> I32 uses [] { return 0; }\n");
    let out = jian::check_source("diamond_enum.jian", &dag_enum);
    assert!(
        !out.has_errors(),
        "32-layer diamond enum should pass linearly: {:?}",
        out.diagnostics
    );
}
