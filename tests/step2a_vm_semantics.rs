//! Step 2A 测试套件 T3：`jian-vm` Tier-0 完整运行语义与边界矩阵（T3-01..T3-29）。

use jian::jbc_verify::verify_jbc_bytes;
use jian::pkg::ResolveOptions;
use jian::vm::{
    func_uses_fast_reg_path, CaptureHost, HostVal, Vm, VmArg, VmConfig, VmTrap, VmTrapError,
};
use jian::{compile_to_jbc, run_source_on_vm, VmRunError};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "jian_step2a_vm_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn write_file(base: &Path, rel: &str, content: &str) {
    let p = base.join(rel);
    if let Some(par) = p.parent() {
        fs::create_dir_all(par).unwrap();
    }
    fs::write(p, content).unwrap();
}

fn run_ok(src: &str) -> (i64, String) {
    let mut host = CaptureHost::new();
    match run_source_on_vm("test.jian", src, VmConfig::default(), &mut host) {
        Ok((code, _)) => (code, host.stdout),
        Err(VmRunError::Diagnostics(ds)) => {
            let cat = jian::i18n::MessageCatalog::builtin(jian::i18n::Locale::Zh);
            let txt: Vec<String> = ds.iter().map(|d| d.format_text(&cat)).collect();
            panic!("expected OK, got diagnostics:\n{}", txt.join("\n"));
        }
        Err(VmRunError::Trap(t)) => {
            let cat = jian::i18n::MessageCatalog::builtin(jian::i18n::Locale::Zh);
            panic!("expected OK, got VM trap:\n{}", t.format_text(&cat));
        }
    }
}

fn run_trap(src: &str) -> VmTrapError {
    let mut host = CaptureHost::new();
    match run_source_on_vm("trap.jian", src, VmConfig::default(), &mut host) {
        Ok((code, out)) => panic!("expected VM trap, got exit={code}, stdout={out:?}"),
        Err(VmRunError::Diagnostics(ds)) => {
            let cat = jian::i18n::MessageCatalog::builtin(jian::i18n::Locale::Zh);
            let txt: Vec<String> = ds.iter().map(|d| d.format_text(&cat)).collect();
            panic!("expected VM trap, got compile/verify error:\n{}", txt.join("\n"));
        }
        Err(VmRunError::Trap(e)) => e,
    }
}

#[test]
fn t3_01_all_9_int_widths_arith_cmp_and_extremes() {
    let src = r#"
fn main() -> I64 uses [] {
    let a8: I8 = -128_i8;
    let b8: I8 = 127_i8;
    let c8: I8 = a8 + b8;
    let a16: I16 = -32768_i16;
    let b16: I16 = 32767_i16;
    let c16: I16 = a16 + b16;
    let a32: I32 = -2147483648_i32;
    let b32: I32 = 2147483647_i32;
    let c32: I32 = a32 + b32;
    let a64: I64 = -9223372036854775808_i64;
    let b64: I64 = 9223372036854775807_i64;
    let c64: I64 = a64 + b64;
    let u8v: U8 = 255_u8 - 5_u8;
    let u16v: U16 = 65535_u16 / 255_u16;
    let u32v: U32 = 100000_u32 % 97_u32;
    let u64v: U64 = 18446744073709551615_u64 - 18446744073709551600_u64;
    let a128: I128 = -170141183460469231731687303715884105728_i128;
    let b128: I128 = 170141183460469231731687303715884105727_i128;
    let c128: I128 = a128 + b128;
    let mut score: I64 = 0;
    if c8 == -1_i8 { score = score + 1; }
    if c16 == -1_i16 { score = score + 2; }
    if c32 == -1_i32 { score = score + 4; }
    if c64 == -1_i64 { score = score + 8; }
    if u8v == 250_u8 { score = score + 16; }
    if u16v == 257_u16 { score = score + 32; }
    if u32v == 90_u32 { score = score + 64; }
    if u64v == 15_u64 { score = score + 128; }
    if c128 == -1_i128 && (-10_i128 / 3_i128 == -3_i128) && (-10_i128 % 3_i128 == -1_i128) {
        score = score + 256;
    }
    return score;
}
"#;
    assert_eq!(run_ok(src).0, 511);
}

#[test]
fn t3_02_overflow_and_div_by_zero_trap_precision() {
    let e1 = run_trap("fn main() -> I64 uses [] { let x: I8 = 127_i8; let y: I8 = x + 1_i8; return I64::from(y); }");
    assert_eq!(e1.trap, VmTrap::IntOverflow);
    assert!(e1.backtrace[0].line >= 1);

    let e2 = run_trap("fn main() -> I64 uses [] { let x: I64 = -9223372036854775808_i64; return x / -1; }");
    assert_eq!(e2.trap, VmTrap::IntOverflow);

    let e3 = run_trap("fn main() -> I64 uses [] { let x: I128 = -170141183460469231731687303715884105728_i128; let y: I128 = -x; if y == 0_i128 { return 0; } return 1; }");
    assert_eq!(e3.trap, VmTrap::IntOverflow);

    let e4 = run_trap("fn main() -> I64 uses [] { let p: Price = Price::from_raw(9223372036854775807_i64); let q: Price = p + Price::from_raw(1); return q.raw(); }");
    assert_eq!(e4.trap, VmTrap::FixedOverflow);

    let e5 = run_trap("fn main() -> I64 uses [] { let p: Price = Price::from_raw(9223372036854775807_i64); let q: Qty = Qty::from_raw(9223372036854775807_i64); let n: Notional = p * q; return n.raw(); }");
    assert_eq!(e5.trap, VmTrap::FixedOverflow);

    let e6 = run_trap("fn main() -> I64 uses [] { let p: Price = Price::from_raw(-9223372036854775808_i64); let np: Price = -p; return np.raw(); }");
    assert_eq!(e6.trap, VmTrap::FixedOverflow);

    let e7 = run_trap("fn main() -> I64 uses [] { let z: I64 = 0; return 10 / z; }");
    assert_eq!(e7.trap, VmTrap::DivByZero);

    let e8 = run_trap("fn main() -> I64 uses [] { let p: Price = 10.0_px; let z: Price = 0; return p / z; }");
    assert_eq!(e8.trap, VmTrap::DivByZero);
}

#[test]
fn t3_03_int_methods_and_conversions() {
    let src = r#"
fn main() -> I64 uses [] {
    let mut acc: I64 = 0;
    let c1: Option<I8> = 127_i8.checked_add(1_i8);
    if c1.is_none() { acc = acc + 1; }
    let c2: Option<I8> = 10_i8.checked_mul(5_i8);
    if c2.unwrap_or(0_i8) == 50_i8 { acc = acc + 2; }
    let c3: Option<I64> = 10.checked_div(0);
    if c3.is_none() { acc = acc + 4; }
    let c4: Option<I8> = (-128_i8).abs();
    if c4.is_none() { acc = acc + 8; }
    let s1: I8 = 120_i8.saturating_add(20_i8);
    if s1 == 127_i8 { acc = acc + 16; }
    let s2: I8 = (-128_i8).saturating_abs();
    if s2 == 127_i8 { acc = acc + 32; }
    let r1: I64 = (-7).rem_euclid(4);
    if r1 == 1 { acc = acc + 64; }
    let m1: U32 = 10_u32.min(20_u32) + 10_u32.max(20_u32);
    if m1 == 30_u32 { acc = acc + 128; }
    let w: I128 = I128::from(1000_u64);
    let n_ok: Option<U16> = U16::try_from(w);
    let n_bad: Option<U8> = U8::try_from(w);
    if n_ok.unwrap_or(0_u16) == 1000_u16 && n_bad.is_none() { acc = acc + 256; }
    return acc;
}
"#;
    assert_eq!(run_ok(src).0, 511);

    let e_rem = run_trap("fn main() -> I64 uses [] { let x: I64 = -9223372036854775808_i64; return x.rem_euclid(-1); }");
    assert_eq!(e_rem.trap, VmTrap::IntOverflow);
}

#[test]
fn t3_04_fixed_and_custom_units_all_scales() {
    let src = r#"
unit Tick0 = Fixed<scale = 0> suffix tk0;
unit Rate4 = Fixed<scale = 4> suffix r4;
unit Nano12 = Fixed<scale = 12> suffix n12;

fn main() -> I64 uses [] {
    let p: Price = 3500.25_px;
    let q: Qty = 2.5_qty;
    let n: Notional = p * q;
    let bps: Bps<0..=1000> = 10;
    let fee: Notional = n * bps;
    let t0: Tick0 = 42_tk0;
    let r4: Rate4 = 1.2500_r4;
    let r4_from: Rate4 = Rate4::from_int(3).unwrap_or(0);
    let n12: Nano12 = 0.000000000005_n12;
    let div_u: I64 = 10.0_px / 2.5_px;
    let rem_u: Price = 10.5_px % 4.0_px;
    let mut ok: I64 = 0;
    if n.raw() == 875062500000 { ok = ok + 1; }
    if fee.raw() == 875062500 { ok = ok + 2; }
    if t0.raw() == 42 { ok = ok + 4; }
    if (r4 + r4_from).raw() == 42500 { ok = ok + 8; }
    if n12.raw() == 5 { ok = ok + 16; }
    if div_u == 4 && rem_u == 2.5_px { ok = ok + 32; }
    if (-5.0_px).abs().unwrap_or(0) == 5.0_px { ok = ok + 64; }
    if Price::from_raw(9223372036854775807_i64).checked_add(1.0_px).is_none() { ok = ok + 128; }
    if Price::from_raw(9223372036854775807_i64).saturating_add(1.0_px).raw() == 9223372036854775807_i64 { ok = ok + 256; }
    return ok;
}
"#;
    assert_eq!(run_ok(src).0, 511);
}

#[test]
fn t3_05_refinement_requires_and_ensures_including_try() {
    let src_req = r#"
fn f(x: I64) -> I64 uses [] requires x > 0 { return x; }
fn main() -> I64 uses [] { return f(0); }
"#;
    assert_eq!(run_trap(src_req).trap, VmTrap::RequiresViolation);

    let src_ens = r#"
fn g(x: Option<I64>) -> Option<I64> uses [] ensures result.is_some() {
    let v: I64 = x?;
    return Option::Some(v + 1);
}
fn main() -> I64 uses [] {
    let r: Option<I64> = g(Option::None);
    return r.unwrap_or(0);
}
"#;
    assert_eq!(run_trap(src_ens).trap, VmTrap::EnsuresViolation);

    // 精化参数经运行时间接调用校验（通过 Vm::call 传入非法精化参数）
    let src_ref = r#"
pub fn check_bps(b: Bps<0..=100>) -> I64 uses [] {
    let n: Notional = 100.0_px * 100.0_qty;
    let fee: Notional = n * b;
    return fee.raw();
}
fn main() -> I64 uses [] {
    let b: Bps<0..=100> = 50;
    return check_bps(b);
}
"#;
    let (bytes, _) = compile_to_jbc("ref.jian", src_ref).unwrap();
    let verified = verify_jbc_bytes("ref.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(
        vm.call_by_name("check_bps", &[VmArg::Val(HostVal::I64(50))], &mut host)
            .unwrap(),
        HostVal::I64(5_000_000_000)
    );
    let err = vm
        .call_by_name("check_bps", &[VmArg::Val(HostVal::I64(101))], &mut host)
        .unwrap_err();
    assert_eq!(err.trap, VmTrap::RefinementViolation);
}

#[test]
fn t3_06_option_result_and_nested_try() {
    let src = r#"
fn half_pos(x: I64) -> Result<I64, Str> uses [] {
    if x < 0 { return Result::Err("neg"); }
    return Result::Ok(x / 2);
}
fn pipe(a: I64, b: I64) -> Result<I64, Str> uses [] {
    let x: I64 = half_pos(a)?;
    let y: I64 = half_pos(b)?;
    return Result::Ok(x + y);
}
fn opt_add(a: Option<I64>, b: Option<I64>) -> Option<I64> uses [] {
    let x: I64 = a?;
    let y: I64 = b?;
    return Option::Some(x + y);
}
fn main() -> I64 uses [] {
    let r1: Result<I64, Str> = pipe(10, 20);
    let r2: Result<I64, Str> = pipe(10, -2);
    let o1: Option<I64> = opt_add(Option::Some(3), Option::Some(4));
    let o2: Option<I64> = opt_add(Option::Some(3), Option::None);
    let mut score: I64 = 0;
    if r1.is_ok() { score = score + 1; }
    if r2.is_err() { score = score + 2; }
    if o1.unwrap_or(0) == 7 && o2.is_none() { score = score + 4; }
    match r1 {
        Result::Ok(v) => { if v == 15 { score = score + 8; } },
        Result::Err(_) => {},
    }
    match r2 {
        Result::Ok(_) => {},
        Result::Err(e) => { if e == "neg" { score = score + 16; } },
    }
    return score;
}
"#;
    assert_eq!(run_ok(src).0, 31);
}

#[test]
fn t3_07_arrays_repeat_single_eval_str_i128_struct_and_oob() {
    let src = r#"
effect Counter { fn inc() -> I64; }
struct Pair { x: I64, y: I64 }

fn make_init() -> I64 uses [Counter] {
    return Counter.inc();
}

fn main() -> I64 uses [Counter] {
    let a: Array<I64, 4> = [make_init(); 4];
    let mut strs: Array<Str, 2> = ["hi", "jian"];
    let bigs: Array<I128, 2> = [100_i128, 200_i128];
    let mut ps: Array<Pair, 2> = [Pair { x: 1, y: 2 }, Pair { x: 3, y: 4 }];
    let ok_set: Bool = ps.set(1_u64, Pair { x: 10, y: 20 });
    let bad_set: Bool = ps.set(9_u64, Pair { x: 0, y: 0 });
    let strs_clone: Array<Str, 2> = strs.clone();
    strs[0_u64] = "updated";
    let mut s: I64 = a[0_u64] + a[3_u64];
    if ok_set && !bad_set && ps[1_u64].x == 10 && ps.get(9_u64).is_none() { s = s + 100; }
    if strs[0_u64] == "updated" && strs_clone[0_u64] == "hi" { s = s + 200; }
    if bigs[0_u64] + bigs[1_u64] == 300_i128 && a.len() == 4_u64 { s = s + 400; }
    return s;
}
"#;
    let (bytes, _) = compile_to_jbc("arr.jian", src).unwrap();
    let verified = verify_jbc_bytes("arr.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let calls_ptr = std::rc::Rc::new(std::cell::Cell::new(0i64));
    let c2 = calls_ptr.clone();
    host.register("Counter", move |m, _| {
        assert_eq!(m, "inc");
        let v = c2.get() + 1;
        c2.set(v);
        Ok(HostVal::I64(v * 10))
    });
    let code = vm.run_main(&mut host).unwrap();
    let calls = calls_ptr.get();
    // init 仅求值 1 次（返回 10），a[0]+a[3]=20，加 100+200+400 = 720
    assert_eq!(calls, 1);
    assert_eq!(code, 720);

    let oob = run_trap("fn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; return a[2_u64]; }");
    assert_eq!(oob.trap, VmTrap::IndexOutOfBounds);
}

#[test]
fn t3_08_slice_and_opt_slice_sub_iter_and_oob() {
    let src = r#"
fn sum_slice(s: Slice<I64>) -> I64 uses [] {
    let mut acc: I64 = 0;
    for x in s {
        acc = acc + x;
    }
    return acc;
}
fn main() -> I64 uses [] {
    let a: Array<I64, 5> = [10, 20, 30, 40, 50];
    let sl: Slice<I64> = a.as_slice();
    let sub1: Option<Slice<I64>> = sl.slice(1_u64, 4_u64);
    let bad1: Option<Slice<I64>> = sl.slice(4_u64, 2_u64);
    let bad2: Option<Slice<I64>> = a.slice(0_u64, 6_u64);
    let mut acc: I64 = 0;
    match sub1 {
        Option::Some(s) => {
            acc = sum_slice(s);
            let sub2: Option<Slice<I64>> = s.slice(1_u64, 3_u64);
            match sub2 {
                Option::Some(s2) => { acc = acc + s2[0_u64] + s2.get(1_u64).unwrap_or(0); },
                Option::None => {},
            }
        },
        Option::None => {},
    }
    if bad1.is_none() && bad2.is_none() && !sl.is_empty() && sl.len() == 5_u64 {
        acc = acc + 1;
    }
    return acc;
}
"#;
    // sub1 = [20,30,40] -> 90; sub2 = [30,40] -> +70; +1 => 161
    assert_eq!(run_ok(src).0, 161);

    let oob = run_trap("fn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; let s: Slice<I64> = a.as_slice(); return s[5_u64]; }");
    assert_eq!(oob.trap, VmTrap::IndexOutOfBounds);
}

#[test]
fn t3_09_fixed_str_all_methods_utf8_and_ascii() {
    let src = r#"
fn main() -> I64 uses [] {
    let e: FixedStr<8> = FixedStr<8>::empty();
    let ok_s: Option<FixedStr<8>> = FixedStr<8>::from_str("abc");
    let utf8_ok: Option<FixedStr<8>> = FixedStr<8>::from_str("简律");
    let too_long: Option<FixedStr<4>> = FixedStr<4>::from_str("hello");
    let bytes: Array<U8, 3> = [97_u8, 98_u8, 99_u8];
    let bad_bytes: Array<U8, 2> = [65_u8, 200_u8];
    let asc_ok: Option<FixedStr<8>> = FixedStr<8>::from_ascii(bytes.as_slice());
    let asc_bad: Option<FixedStr<8>> = FixedStr<8>::from_ascii(bad_bytes.as_slice());
    let mut score: I64 = 0;
    if e.is_empty() && e.cap() == 8_u64 { score = score + 1; }
    if too_long.is_none() && asc_bad.is_none() { score = score + 2; }
    if utf8_ok.is_some() {
        let u: FixedStr<8> = utf8_ok.unwrap_or(e);
        if u.len() == 6_u64 && u.eq_str("简律") { score = score + 4; }
    }
    let fs: FixedStr<8> = ok_s.unwrap_or(e);
    let up: FixedStr<8> = fs.to_ascii_uppercase();
    if up.eq_str("ABC") && fs.byte_at(1_u64).unwrap_or(0_u8) == 98_u8 && fs.byte_at(9_u64).is_none() {
        score = score + 8;
    }
    if asc_ok.unwrap_or(e) == fs { score = score + 16; }
    return score;
}
"#;
    assert_eq!(run_ok(src).0, 31);
}

#[test]
fn t3_10_ringbuf_all_methods_fifo_and_logical_eq() {
    let src = r#"
fn main() -> I64 uses [] {
    let mut r1: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    let p1: Bool = r1.try_push(10);
    let p2: Bool = r1.try_push(20);
    let p3: Bool = r1.try_push(30);
    let p4: Bool = r1.try_push(40);
    let ev: Option<I64> = r1.push_overwrite(40);
    // r1 现在为 FIFO [20, 30, 40]，head = 1
    let mut r2: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    let _: Bool = r2.try_push(20);
    let _: Bool = r2.try_push(30);
    let _: Bool = r2.try_push(40);
    // r2 现在为 FIFO [20, 30, 40]，head = 0 -> 异 head 逻辑相等!
    let mut score: I64 = 0;
    if p1 && p2 && p3 && !p4 && r1.is_full() && r1.cap() == 3_u64 { score = score + 1; }
    if ev.unwrap_or(0) == 10 { score = score + 2; }
    if r1 == r2 { score = score + 4; }
    if r1.get(0_u64).unwrap_or(0) == 20 && r1.last().unwrap_or(0) == 40 { score = score + 8; }
    let mut fifo_sum: I64 = 0;
    let mut weight: I64 = 1;
    for x in r1 {
        fifo_sum = fifo_sum + x * weight;
        weight = weight * 10;
    }
    // 20*1 + 30*10 + 40*100 = 4320
    if fifo_sum == 4320 { score = score + 16; }
    let popped: Option<I64> = r1.pop_front();
    if popped.unwrap_or(0) == 20 && r1.len() == 2_u64 { score = score + 32; }
    r1.clear();
    if r1.is_empty() && r1.pop_front().is_none() { score = score + 64; }
    return score;
}
"#;
    assert_eq!(run_ok(src).0, 127);
}

#[test]
fn t3_11_short_circuit_and_or() {
    let src = r#"
effect Ping { fn tick() -> Bool; }
fn main() -> I64 uses [Ping] {
    let z: I64 = 0;
    let a: Bool = false && ((1 / z) == 0);
    let b: Bool = true || ((1 / z) == 0);
    let c: Bool = false && Ping.tick();
    let d: Bool = true || Ping.tick();
    let e: Bool = true && Ping.tick();
    if !a && b && !c && d && e { return 1; }
    return 0;
}
"#;
    let (bytes, _) = compile_to_jbc("sc.jian", src).unwrap();
    let verified = verify_jbc_bytes("sc.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let cnt = std::rc::Rc::new(std::cell::Cell::new(0i64));
    let c2 = cnt.clone();
    let mut host = CaptureHost::new();
    host.register("Ping", move |_, _| {
        c2.set(c2.get() + 1);
        Ok(HostVal::Bool(true))
    });
    assert_eq!(vm.run_main(&mut host).unwrap(), 1);
    assert_eq!(cnt.get(), 1);
}

#[test]
fn t3_12_full_boundary_overflow_free_for_range() {
    let src = r#"
fn main() -> I64 uses [] {
    let mut c_u8: I64 = 0;
    for _ in 0_u8..=255_u8 {
        c_u8 = c_u8 + 1;
    }
    let mut c_max: I64 = 0;
    for _ in 9223372036854775805_i64..=9223372036854775807_i64 {
        c_max = c_max + 1;
    }
    let mut c_empty: I64 = 0;
    for _ in 5..3 {
        c_empty = c_empty + 1;
    }
    let mut c_bc: I64 = 0;
    for i in 0..=10 {
        if i == 2 { continue; }
        if i == 6 { break; }
        c_bc = c_bc + i;
    }
    let mut c_128: I128 = 0_i128;
    for x in 170141183460469231731687303715884105725_i128..=170141183460469231731687303715884105727_i128 {
        if x > 0_i128 { c_128 = c_128 + 1_i128; }
    }
    // c_u8=256, c_max=3, c_empty=0, c_bc=0+1+3+4+5=13, c_128=3 -> sum=275
    let c128_i64: I64 = I64::try_from(c_128).unwrap_or(0);
    return c_u8 + c_max + c_empty + c_bc + c128_i64;
}
"#;
    assert_eq!(run_ok(src).0, 275);
}

#[test]
fn t3_13_complex_match_or_patterns_ranges_and_readonly() {
    let src = r#"
enum Shape {
    Dot,
    Line(I64),
    Rect { w: I64, h: I64 },
    Boxed { r: RingBuf<I64, 2>, tag: I64 },
}
fn classify(n: I64) -> I64 uses [] {
    return match n {
        0 | 1 => 10,
        2..=5 => 20,
        _ => 30,
    };
}
fn area(s: Shape) -> I64 uses [] {
    return match s {
        Shape::Dot => 1,
        Shape::Line(l) => l,
        Shape::Rect { w, h } => w * h,
        Shape::Boxed { tag, .. } => tag,
    };
}
fn main() -> I64 uses [] {
    let mut rb: RingBuf<I64, 2> = RingBuf<I64, 2>::new();
    let _: Bool = rb.try_push(7);
    let sh: Shape = Shape::Boxed { r: rb, tag: 99 };
    // 只读借用 match 不消费 Move 值 sh，后续仍可再次使用
    let t1: I64 = match sh {
        Shape::Boxed { tag, .. } => tag,
        _ => 0,
    };
    let t2: I64 = area(sh);
    return classify(0) + classify(4) + classify(9) + area(Shape::Rect { w: 3, h: 4 }) + t1 + t2;
}
"#;
    // 10 + 20 + 30 + 12 + 99 + 99 = 270
    assert_eq!(run_ok(src).0, 270);
}

#[test]
fn t3_14_state_machine_non_first_initial_state_guards_deny_terminal() {
    // 专门将 terminal state 写在 initial state 之前（回归 R2-m01！）
    let src = r#"
state machine Ticket {
    terminal state Filled { total: Qty }
    terminal state Canceled { filled: Qty }
    state Active { target: Qty, filled: Qty }
    initial state Draft { target: Qty }

    event Submit {}
    event Fill { qty: Qty }
    event Cancel {}

    on Draft + Submit -> Active { target: state.target, filled: 0 }
    deny Draft + Fill;
    on Draft + Cancel -> Canceled { filled: 0 }

    on Active + Fill when state.filled + event.qty >= state.target -> Filled {
        total: state.filled + event.qty
    }
    on Active + Fill when event.qty > 0 -> Active {
        target: state.target,
        filled: state.filled + event.qty
    }
    on Active + Cancel -> Canceled { filled: state.filled }
    deny Active + Submit;
}

fn main() -> I64 uses [] {
    let t0: Ticket = Ticket::Draft { target: 10.0_qty };
    let mut score: I64 = 0;
    if !t0.is_terminal() { score = score + 1; }
    // 1. Draft + Fill -> Denied
    let r_den: Result<Ticket, Ticket::Error> = Ticket::Draft { target: 10.0_qty }.step(Ticket::Event::Fill { qty: 1.0_qty });
    match r_den {
        Result::Err(Ticket::Error::Denied { state, event }) => {
            if state == "Draft" && event == "Fill" { score = score + 2; }
        },
        _ => {},
    }
    // 2. Draft -> Active -> Partial -> NoMatchingGuard(qty=0) -> Filled -> TerminalState
    let r1: Result<Ticket, Ticket::Error> = t0.step(Ticket::Event::Submit {});
    match r1 {
        Result::Ok(t1) => {
            let r2: Result<Ticket, Ticket::Error> = t1.step(Ticket::Event::Fill { qty: 4.0_qty });
            match r2 {
                Result::Ok(t2) => {
                    // 0_qty 不命中任何守卫 -> NoMatchingGuard
                    let r_ng: Result<Ticket, Ticket::Error> = Ticket::Draft { target: 10.0_qty }
                        .step(Ticket::Event::Submit {})
                        .is_ok();
                    let _unused: Bool = r_ng;
                    let r3: Result<Ticket, Ticket::Error> = t2.step(Ticket::Event::Fill { qty: 6.0_qty });
                    match r3 {
                        Result::Ok(t3) => {
                            if t3.is_terminal() { score = score + 4; }
                            let r_term: Result<Ticket, Ticket::Error> = t3.step(Ticket::Event::Cancel {});
                            match r_term {
                                Result::Err(Ticket::Error::TerminalState { state }) => {
                                    if state == "Filled" { score = score + 8; }
                                },
                                _ => {},
                            }
                        },
                        Result::Err(_) => {},
                    }
                },
                Result::Err(_) => {},
            }
        },
        Result::Err(_) => {},
    }
    // 专门测 NoMatchingGuard
    let a0: Result<Ticket, Ticket::Error> = Ticket::Draft { target: 10.0_qty }.step(Ticket::Event::Submit {});
    match a0 {
        Result::Ok(act) => {
            match act.step(Ticket::Event::Fill { qty: 0 }) {
                Result::Err(Ticket::Error::NoMatchingGuard { state, event }) => {
                    if state == "Active" && event == "Fill" { score = score + 16; }
                },
                _ => {},
            }
        },
        Result::Err(_) => {},
    }
    return score;
}
"#;
    // 上面 r_ng 行类型写的是 Result<Ticket, Ticket::Error> = .is_ok()，修正为 Bool
    let fixed_src = src.replace(
        "let r_ng: Result<Ticket, Ticket::Error> = Ticket::Draft { target: 10.0_qty }",
        "let r_ng: Bool = Ticket::Draft { target: 10.0_qty }",
    );
    assert_eq!(run_ok(&fixed_src).0, 31);
}

#[test]
fn t3_15_nested_struct_enum_dynamic_str_padding_equality() {
    let src = r#"
effect TextGen { fn dyn_str() -> Str; }
struct Padded { a: U8, b: I64, s: Str }
enum Mix { A(I64), B(Padded) }

fn main() -> I64 uses [TextGen] {
    let ds: Str = TextGen.dyn_str();
    let p1: Padded = Padded { a: 7_u8, b: 100, s: "alpha" };
    let p2: Padded = Padded { a: 7_u8, b: 100, s: ds };
    let mut m1: Mix = Mix::A(999999);
    m1 = Mix::B(p1);
    let m2: Mix = Mix::B(p2);
    if p1 == p2 && m1 == m2 { return 1; }
    return 0;
}
"#;
    let (bytes, _) = compile_to_jbc("eq.jian", src).unwrap();
    let verified = verify_jbc_bytes("eq.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    host.register("TextGen", |_, _| Ok(HostVal::Str("alpha".to_string())));
    assert_eq!(vm.run_main(&mut host).unwrap(), 1);
}

#[test]
fn t3_16_dps_non_aliasing_self_assign_and_overlap_copy() {
    let src = r#"
struct Vec2 { x: I64, y: I64 }
fn swap_inc(v: Vec2) -> Vec2 uses [] {
    return Vec2 { x: v.y + 1, y: v.x + 2 };
}
fn main() -> I64 uses [] {
    let mut v: Vec2 = Vec2 { x: 10, y: 20 };
    v = swap_inc(v);
    v = v;
    let mut arr: Array<Vec2, 2> = [v, Vec2 { x: 1, y: 2 }];
    let i: U64 = 0_u64;
    let j: U64 = 0_u64;
    arr[i] = arr[j];
    return arr[0_u64].x * 100 + arr[0_u64].y;
}
"#;
    // x = 21, y = 12 => 2112
    assert_eq!(run_ok(src).0, 2112);
}

#[test]
fn t3_17_and_t3_18_cold_state_view_dual_region_and_zero_heap_alloc() {
    let src = r#"
state Desk {
    items: Array<I64, 4>,
    scale: I64,
}
fn scan_view(v: StateView<Desk>, rounds: I64) -> I64 reads [Desk] uses [] {
    let sl: Slice<I64> = v.items.as_slice();
    let mut acc: I64 = 0;
    for _ in 0..rounds {
        for x in sl {
            acc = acc + x * v.scale;
        }
    }
    return acc;
}
fn main() -> I64 reads [Desk] uses [] {
    let d: Desk = Desk { items: [1, 2, 3, 4], scale: 5 };
    return scan_view(d.as_view(), 10);
}
"#;
    // Stack 区 StateView: (1+2+3+4)*5*10 = 500
    assert_eq!(run_ok(src).0, 500);

    // 宿主 cold_mem 区挂接 Desk，热循环 10,000 次验证零堆分配且指针地址全程不变（T3-18）
    let (bytes, _) = compile_to_jbc("cold_zero_heap.jian", src).unwrap();
    let verified = verify_jbc_bytes("cold_zero_heap.jbc", &bytes).unwrap();
    let desk_lid = verified
        .module()
        .cold_schemas
        .iter()
        .find(|c| c.canonical_name == "Desk")
        .unwrap()
        .layout_id;
    let cfg = VmConfig {
        track_stats: true,
        ..VmConfig::default()
    };
    let mut vm = Vm::new(verified, cfg).unwrap();
    let stack_addr_before = vm.stack_mem_addr();
    let reg_addr_before = vm.reg_stack_addr();
    let cold_addr_before = vm.cold_mem_addr();

    let mut init = Vec::new();
    for v in [10_i64, 20, 30, 40, 2] {
        init.extend_from_slice(&v.to_le_bytes());
    }
    let handle = vm.alloc_cold_state(desk_lid, Some(&init)).unwrap();
    let mut host = CaptureHost::new();
    let res = vm
        .call_by_name(
            "scan_view",
            &[VmArg::ColdView(&handle), VmArg::Val(HostVal::I64(10_000))],
            &mut host,
        )
        .unwrap();
    assert_eq!(res, HostVal::I64(2_000_000));
    assert_eq!(vm.stats.dynamic_str_allocs, 0);
    assert_eq!(vm.stack_mem_addr(), stack_addr_before);
    assert_eq!(vm.reg_stack_addr(), reg_addr_before);
    assert_eq!(vm.cold_mem_addr(), cold_addr_before);
}

#[test]
fn t3_19_capture_host_custom_effects_str_bytes_and_slice() {
    let src = r#"
struct Quote { px: I64, qty: I64 }
effect Broker {
    fn fetch_quote(sym: Str) -> Quote;
    fn sum_bytes(xs: Slice<I64>) -> I64;
    fn label() -> Str;
}
fn main() -> I64 uses [Broker] {
    let q: Quote = Broker.fetch_quote("IF2506");
    let a: Array<I64, 3> = [1, 2, 3];
    let s: I64 = Broker.sum_bytes(a.as_slice());
    let l: Str = Broker.label();
    if l == "OK" { return q.px + q.qty + s; }
    return 0;
}
"#;
    let (bytes, _) = compile_to_jbc("host_eff.jian", src).unwrap();
    let verified = verify_jbc_bytes("host_eff.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    host.register("Broker", |method, args| match method {
        "fetch_quote" => {
            assert_eq!(args, &[HostVal::Str("IF2506".to_string())]);
            let mut b = Vec::new();
            b.extend_from_slice(&3500_i64.to_le_bytes());
            b.extend_from_slice(&40_i64.to_le_bytes());
            Ok(HostVal::Bytes(b))
        }
        "sum_bytes" => {
            if let [HostVal::SliceBytes {
                elem_stride: 8,
                len: 3,
                data,
            }] = args
            {
                let mut sum = 0i64;
                for c in data.chunks_exact(8) {
                    sum += i64::from_le_bytes(c.try_into().unwrap());
                }
                Ok(HostVal::I64(sum))
            } else {
                Err("bad slice".to_string())
            }
        }
        "label" => Ok(HostVal::Str("OK".to_string())),
        _ => Err("unknown".to_string()),
    });
    assert_eq!(vm.run_main(&mut host).unwrap(), 3546);
}

#[test]
fn t3_20_recursion_and_stack_overflow_depth_and_bytes() {
    let src_ok = r#"
fn fib(n: I64) -> I64 uses [] {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}
fn main() -> I64 uses [] { return fib(12); }
"#;
    assert_eq!(run_ok(src_ok).0, 144);

    let src_deep = r#"
fn dive(n: I64) -> I64 uses [] {
    if n <= 0 { return 0; }
    return dive(n - 1) + 1;
}
fn main() -> I64 uses [] { return dive(200); }
"#;
    let (bytes, _) = compile_to_jbc("deep.jian", src_deep).unwrap();
    let verified = verify_jbc_bytes("deep.jbc", &bytes).unwrap();
    let mut vm = Vm::new(
        verified,
        VmConfig {
            max_call_depth: 32,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let mut host = CaptureHost::new();
    let err = vm.run_main(&mut host).unwrap_err();
    assert_eq!(err.trap, VmTrap::StackOverflow);

    // 超固定 max_stack_bytes 同样优雅触发 StackOverflow
    let src_big_frame = r#"
fn big(n: I64) -> I64 uses [] {
    let a: Array<I64, 512> = [n; 512];
    if n <= 0 { return a[0_u64]; }
    return big(n - 1) + a[1_u64];
}
fn main() -> I64 uses [] { return big(10); }
"#;
    let (bytes2, _) = compile_to_jbc("big_frame.jian", src_big_frame).unwrap();
    let verified2 = verify_jbc_bytes("big_frame.jbc", &bytes2).unwrap();
    let mut vm2 = Vm::new(
        verified2,
        VmConfig {
            max_stack_bytes: 8 * 1024,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let err2 = vm2.run_main(&mut host).unwrap_err();
    assert_eq!(err2.trap, VmTrap::StackOverflow);
}

#[test]
fn t3_21_fuel_limit_across_all_loop_forms() {
    for src in [
        "fn main() -> I64 uses [] { let mut s: I64 = 0; for i in 0..1000 { s = s + i; } return s; }",
        "fn main() -> I64 uses [] { let mut s: I64 = 0; for i in 0..=1000 { s = s + i; } return s; }",
        "fn main() -> I64 uses [] { let mut s: I128 = 0_i128; for i in 0_i128..1000_i128 { s = s + i; } return I64::try_from(s).unwrap_or(0); }",
    ] {
        let (bytes, _) = compile_to_jbc("fuel.jian", src).unwrap();
        let verified = verify_jbc_bytes("fuel.jbc", &bytes).unwrap();
        let mut vm_low = Vm::new(
            verified.clone(),
            VmConfig {
                fuel_limit: Some(200),
                ..VmConfig::default()
            },
        )
        .unwrap();
        let mut host = CaptureHost::new();
        assert_eq!(vm_low.run_main(&mut host).unwrap_err().trap, VmTrap::OutOfFuel);

        let mut vm_high = Vm::new(
            verified,
            VmConfig {
                fuel_limit: Some(500_000),
                ..VmConfig::default()
            },
        )
        .unwrap();
        assert!(vm_high.run_main(&mut host).unwrap() > 0);
    }
}

#[test]
fn t3_22_wide_register_function_over_256_regs() {
    let mut src = String::from("fn main() -> I64 uses [] {\n");
    for i in 0..300 {
        src.push_str(&format!("    let v{i}: I64 = {i};\n"));
    }
    src.push_str("    let mut sum: I64 = 0;\n");
    for i in 0..300 {
        src.push_str(&format!("    sum = sum + v{i};\n"));
    }
    src.push_str("    return sum;\n}\n");

    let (bytes, _) = compile_to_jbc("wide.jian", &src).unwrap();
    let verified = verify_jbc_bytes("wide.jbc", &bytes).unwrap();
    let f = &verified.module().functions[0];
    assert!(
        !func_uses_fast_reg_path(f),
        "expected > 256 regs, got {}",
        f.reg_types.len()
    );
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    // 0+1+...+299 = 44850
    assert_eq!(vm.run_main(&mut host).unwrap(), 44850);
}

#[test]
fn t3_23_never_diverging_control_flow_with_ensures() {
    let src = r#"
fn always_err(x: I64) -> Result<I64, Str> uses [] ensures result.is_err() {
    if x > 0 {
        return Result::Err("pos");
    } else {
        return Result::Err("nonpos");
    }
}
fn diverge_in_match(x: I64) -> I64 uses [] {
    let v: I64 = match x {
        1 => { return 111; },
        _ => 222,
    };
    return v;
}
fn main() -> I64 uses [] {
    let r: Result<I64, Str> = always_err(5);
    let a: I64 = diverge_in_match(1);
    let b: I64 = diverge_in_match(2);
    if r.is_err() { return a + b; }
    return 0;
}
"#;
    assert_eq!(run_ok(src).0, 333);
}

#[test]
fn t3_24_refined_exhaustive_match_fallback() {
    let src = r#"
pub fn map_tier(t: I64<1..=3>) -> I64 uses [] {
    return match t {
        1 => 10,
        2 => 20,
        3 => 30,
    };
}
fn main() -> I64 uses [] {
    return map_tier(1) + map_tier(2) + map_tier(3);
}
"#;
    assert_eq!(run_ok(src).0, 60);

    let (bytes, _) = compile_to_jbc("ref_match.jian", src).unwrap();
    let verified = verify_jbc_bytes("ref_match.jbc", &bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let err = vm
        .call_by_name("map_tier", &[VmArg::Val(HostVal::I64(99))], &mut host)
        .unwrap_err();
    assert_eq!(err.trap, VmTrap::RefinementViolation);
}

#[test]
fn t3_25_slice_opt_slice_and_bool_equality() {
    let src = r#"
struct Item { k: I64, v: U8 }
fn main() -> I64 uses [] {
    let a: Array<I64, 5> = [1, 2, 3, 2, 3];
    let s1: Slice<I64> = a.slice(1_u64, 3_u64).unwrap_or(a.as_slice());
    let s2: Slice<I64> = a.slice(3_u64, 5_u64).unwrap_or(a.as_slice());
    let s3: Slice<I64> = a.slice(0_u64, 2_u64).unwrap_or(a.as_slice());
    let o1: Option<Slice<I64>> = a.slice(1_u64, 3_u64);
    let o2: Option<Slice<I64>> = a.slice(3_u64, 5_u64);
    let o_none1: Option<Slice<I64>> = a.slice(9_u64, 1_u64);
    let o_none2: Option<Slice<I64>> = Option::None;

    let items: Array<Item, 4> = [
        Item { k: 1, v: 9_u8 },
        Item { k: 2, v: 8_u8 },
        Item { k: 1, v: 9_u8 },
        Item { k: 2, v: 8_u8 },
    ];
    let is1: Slice<Item> = items.slice(0_u64, 2_u64).unwrap_or(items.as_slice());
    let is2: Slice<Item> = items.slice(2_u64, 4_u64).unwrap_or(items.as_slice());

    let mut score: I64 = 0;
    if s1 == s2 && s1 != s3 { score = score + 1; }
    if o1 == o2 && o_none1 == o_none2 && o1 != o_none1 { score = score + 2; }
    if is1 == is2 { score = score + 4; }
    if (true == true) && (true != false) { score = score + 8; }
    return score;
}
"#;
    assert_eq!(run_ok(src).0, 15);
}

#[test]
fn t3_26_array_slice_try_passes_through_ensures() {
    let src = r#"
fn grab_first(a: Array<I64, 3>, s: U64, e: U64) -> Option<I64> uses [] ensures result.is_some() {
    let sl: Slice<I64> = a.slice(s, e)?;
    return sl.get(0_u64);
}
fn main() -> I64 uses [] {
    let a: Array<I64, 3> = [10, 20, 30];
    let r: Option<I64> = grab_first(a, 5_u64, 1_u64);
    return r.unwrap_or(0);
}
"#;
    assert_eq!(run_trap(src).trap, VmTrap::EnsuresViolation);
}

#[test]
fn t3_27_array_unit_oob_and_non_aligned_fixed_str_padding_eq() {
    let src_ok = r#"
enum Reuse {
    Big(I64, I64),
    Small(FixedStr<7>),
}
fn main() -> I64 uses [] {
    let a: Array<Unit, 4> = [(); 4];
    let u: Unit = a[3_u64];
    let _: Unit = u;
    let mut e1: Reuse = Reuse::Big(9223372036854775807_i64, -1);
    let fs1: FixedStr<7> = FixedStr<7>::from_str("abc").unwrap_or(FixedStr<7>::empty());
    let fs2: FixedStr<7> = FixedStr<7>::from_str("abc").unwrap_or(FixedStr<7>::empty());
    e1 = Reuse::Small(fs1);
    let e2: Reuse = Reuse::Small(fs2);
    if e1 == e2 && fs1 == fs2 { return 1; }
    return 0;
}
"#;
    assert_eq!(run_ok(src_ok).0, 1);

    let oob = run_trap("fn main() -> I64 uses [] { let a: Array<Unit, 4> = [(); 4]; let _: Unit = a[4_u64]; return 0; }");
    assert_eq!(oob.trap, VmTrap::IndexOutOfBounds);
}

#[test]
fn t3_28_hotfix_readonly_observes_nested_state_machine() {
    let dir = temp_dir("t3_28_hotfix_sm");
    write_file(
        &dir,
        "Jian.toml",
        "[workspace]\nmembers = [\"cold_st\", \"hot_logic\", \"app\"]\n",
    );
    write_file(
        &dir,
        "cold_st/Jian.toml",
        "[package]\nname = \"cold_st\"\nversion = \"0.1.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    );
    write_file(
        &dir,
        "cold_st/src/lib.jian",
        r#"state module;
pub state machine Ord {
    initial state Live { px: Price }
    terminal state Done { px: Price }
    event Close {}
    on Live + Close -> Done { px: state.px }
}
pub state Desk {
    pub order: Ord,
    pub tag: I64,
}
"#,
    );
    write_file(
        &dir,
        "hot_logic/Jian.toml",
        "[package]\nname = \"hot_logic\"\nversion = \"0.1.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncold_st = { path = \"../cold_st\" }\n",
    );
    write_file(
        &dir,
        "hot_logic/src/lib.jian",
        r#"hotfix module;
import cold_st::{ Desk, Ord };

pub fn inspect(v: StateView<Desk>) -> I64 reads [Desk] uses [] {
    let term: Bool = v.order.is_terminal();
    let px_raw: I64 = match v.order {
        Ord::Live { px } => px.raw(),
        Ord::Done { px } => px.raw() + 1,
    };
    if term { return px_raw + v.tag; }
    return px_raw;
}
"#,
    );
    write_file(
        &dir,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\ncold_st = { path = \"../cold_st\" }\nhot_logic = { path = \"../hot_logic\" }\n",
    );
    write_file(
        &dir,
        "app/src/main.jian",
        r#"import cold_st::{ Desk, Ord };
import hot_logic::inspect;

fn main() -> I64 reads [Desk] uses [] {
    let d: Desk = Desk { order: Ord::Live { px: 1.0_px }, tag: 7 };
    return inspect(d.as_view());
}
"#,
    );

    let mut host = CaptureHost::new();
    let (code, _) = jian::run_project_on_vm(
        &dir,
        &ResolveOptions::default(),
        VmConfig::default(),
        &mut host,
    )
    .expect("hotfix readonly observation of nested state machine must pass verifier and run");
    assert_eq!(code, 100_000_000);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t3_29_param_named_result_shadowing_in_requires_body_and_ensures() {
    let src = r#"
fn f(result: I64) -> I64 uses [] requires result > 0 ensures result == 100 {
    return result * 10;
}
fn main() -> I64 uses [] {
    return f(10);
}
"#;
    assert_eq!(run_ok(src).0, 100);

    let bad_req = r#"
fn f(result: I64) -> I64 uses [] requires result > 0 ensures result == 100 {
    return 100;
}
fn main() -> I64 uses [] { return f(0); }
"#;
    assert_eq!(run_trap(bad_req).trap, VmTrap::RequiresViolation);

    let bad_ens = r#"
fn f(result: I64) -> I64 uses [] requires result > 0 ensures result == 100 {
    return result + 1;
}
fn main() -> I64 uses [] { return f(10); }
"#;
    assert_eq!(run_trap(bad_ens).trap, VmTrap::EnsuresViolation);
}
