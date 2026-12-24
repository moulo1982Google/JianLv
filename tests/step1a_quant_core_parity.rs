//! 简律 (Jian) Step 1A 路线图硬准出门槛测试：T4（`quant_core` 真实定点与日历向量 100% 位级对拍，8 组）。
//!
//! 所有金融定点计算与交易时段日历逻辑均以**纯简律 (`uses []`、零堆分配)**编写，
//! 经 `jian::compile_to_rust_bin` 编译为 `#![forbid(unsafe_code)]` Rust 并由 `rustc -D warnings` 实跑验真。

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn run_jian_parity(tag: &str, src: &str) {
    let (rust_code, warnings) =
        jian::compile_to_rust_bin(&format!("{tag}.jian"), src).unwrap_or_else(|diags| {
            panic!("{tag} failed Jian static check: {diags:?}");
        });
    assert!(
        warnings.is_empty(),
        "{tag} produced unexpected Jian warnings: {warnings:?}"
    );
    assert!(rust_code.contains("#![forbid(unsafe_code)]"));

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!(
        "jian_s1a_t4_{}_{}_{}",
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

    let run = Command::new(&exe_path).output().expect("run parity bin");
    let _ = fs::remove_dir_all(&tmp_dir);
    assert!(
        run.status.success(),
        "{tag} parity assertion failed! exit={:?}, stdout={}, stderr={}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn t4_01_exact_decimal_no_float_drift() {
    let src = r#"
fn main() -> Int uses [] {
    let a: Price = 0.1_px;
    let b: Price = 0.2_px;
    let c: Price = 0.3_px;
    if a + b == c && c.raw() == 30_000_000 {
        return 0;
    }
    return 1;
}
"#;
    run_jian_parity("t4_01", src);
}

#[test]
fn t4_02_tick_and_lot_alignment() {
    let src = r#"
fn is_price_aligned(px: Price, tick: Price) -> Bool uses [] {
    return tick > 0 && (px % tick) == 0;
}
fn round_to_tick(px: Price, tick: Price) -> Price uses [] {
    if tick <= 0 {
        return px;
    }
    let steps: I64 = px / tick;
    return steps * tick;
}
fn is_qty_aligned(q: Qty, lot: Qty) -> Bool uses [] {
    return lot > 0 && (q % lot) == 0;
}
fn main() -> Int uses [] {
    let tick: Price = 0.001_px;
    let valid_px: Price = 4.123_px;
    let invalid_px: Price = 4.1235_px;
    let lot: Qty = 100_qty;
    if is_price_aligned(valid_px, tick)
        && !is_price_aligned(invalid_px, tick)
        && round_to_tick(invalid_px, tick) == valid_px
        && is_qty_aligned(300_qty, lot)
        && !is_qty_aligned(150_qty, lot)
    {
        return 0;
    }
    return 1;
}
"#;
    run_jian_parity("t4_02", src);
}

#[test]
fn t4_03_notional_large_value_without_overflow() {
    let src = r#"
fn main() -> Int uses [] {
    let px: Price = 100_000.00_px;
    let qty: Qty = 50.0_qty;
    let notional: Notional = px * qty;
    if notional == 5_000_000.00_nt && notional.raw() == 500_000_000_000_000 {
        return 0;
    }
    return 1;
}
"#;
    run_jian_parity("t4_03", src);
}

#[test]
fn t4_04_extreme_deviation_bps_and_abs_diff_saturate_pure_jian_i128() {
    let src = r#"
fn checked_notional(px: Price, qty: Qty, multiplier: I64) -> Option<Notional> uses [] {
    let p1: I128 = I128::from(px.raw()).checked_mul(I128::from(qty.raw()))?;
    let prod: I128 = p1.checked_mul(I128::from(multiplier))?;
    let scaled: I128 = prod / 100_000_000_i128;
    let raw: I64 = I64::try_from(scaled)?;
    return Option::Some(Notional::from_raw(raw));
}

fn notional_saturating(px: Price, qty: Qty, multiplier: I64) -> Notional uses [] {
    return match checked_notional(px, qty, multiplier) {
        Option::Some(v) => v,
        Option::None => {
            if px.raw() == 0 || qty.raw() == 0 || multiplier == 0 {
                0
            } else {
                let sign_neg: Bool = (px.raw() < 0) != ((qty.raw() < 0) != (multiplier < 0));
                if sign_neg {
                    Notional::from_raw(-9223372036854775808_i64)
                } else {
                    Notional::from_raw(9223372036854775807_i64)
                }
            }
        },
    };
}

fn abs_diff_raw(a: Price, b: Price) -> I64 uses [] {
    let diff: I128 = (I128::from(a.raw()) - I128::from(b.raw())).saturating_abs();
    return match I64::try_from(diff) {
        Option::Some(v) => v,
        Option::None => 9223372036854775807_i64,
    };
}

fn deviation_bps(px: Price, reference: Price) -> I64 uses [] {
    if reference.raw() <= 0 {
        return 9223372036854775807_i64;
    }
    let diff: I128 = (I128::from(px.raw()) - I128::from(reference.raw())).saturating_abs();
    let scaled: I128 = match diff.checked_mul(10_000_i128) {
        Option::Some(v) => v,
        Option::None => { return 9223372036854775807_i64; },
    };
    let bps: I128 = scaled / I128::from(reference.raw());
    return match I64::try_from(bps) {
        Option::Some(v) => v,
        Option::None => 9223372036854775807_i64,
    };
}

fn main() -> Int uses [] {
    // 1. 极端饱和对拍 fixed.rs
    let p_low: Price = Price::from_raw(1);
    let p_high: Price = Price::from_raw(1_000_000_000_000_000);
    let ok1: Bool = deviation_bps(p_high, p_low) == 9223372036854775807_i64;

    // 2. 跨符号大额不早饱和（R2-01 核心对拍向量：精确 18_333 bps）
    let p_neg: Price = Price::from_raw(-5_000_000_000_000_000_000);
    let p_ref: Price = Price::from_raw(6_000_000_000_000_000_000);
    let ok2: Bool = deviation_bps(p_neg, p_ref) == 18_333;

    // 3. 三因子单次缩放不丢精度（R2-01 核心对拍向量：0.00001_px * 0.0055_qty * 1000 == raw 5_500）
    let ok3: Bool = checked_notional(0.00001_px, 0.0055_qty, 1000) == Option::Some(Notional::from_raw(5_500));

    // 4. 负向大额饱和到 i64::MIN 及 abs_diff(MAX, MIN) == MAX
    let neg_sat: Notional = notional_saturating(Price::from_raw(-9223372036854775808_i64), 10.0_qty, 10);
    let ok4: Bool = neg_sat.raw() == -9223372036854775808_i64
        && abs_diff_raw(Price::from_raw(9223372036854775807_i64), Price::from_raw(-9223372036854775808_i64))
            == 9223372036854775807_i64;

    if ok1 && ok2 && ok3 && ok4 {
        return 0;
    }
    return 1;
}
"#;
    run_jian_parity("t4_04", src);
}

/// 共享的纯简律 `session_calendar` 核心算法片段，供 T4-05..T4-08 复用。
const SESSION_CALENDAR_JIAN_LIB: &str = r#"
enum SessionPhase {
    ContinuousTrading,
    CallAuction,
    Break,
    Closed,
}

enum MarketCalendarKind {
    AlwaysOpen24x7,
    CnCommodityDay,
    CnCommodityNight2300,
    CnCommodityNight0100,
    CnCommodityNight0230,
    CnIndexFutures,
    CnTreasuryFutures,
}

struct CnHolidayCalendar {
    closed_dates: Array<U32, 32>,
    closed_len: U8,
    no_night_dates: Array<U32, 32>,
    no_night_len: U8,
}

struct SessionSchedule {
    kind: MarketCalendarKind,
    holidays: CnHolidayCalendar,
}

struct CompositeSessionSchedule {
    schedules: Array<SessionSchedule, 8>,
    len: U8,
}

struct BjParts {
    bj_day_index: U64,
    dow: U8,
    sec_of_day: U32,
    today_yyyymmdd: U32,
    prev_dow: U8,
    prev_yyyymmdd: U32,
}

fn empty_holidays() -> CnHolidayCalendar uses [] {
    return CnHolidayCalendar {
        closed_dates: [0_u32; 32],
        closed_len: 0,
        no_night_dates: [0_u32; 32],
        no_night_len: 0,
    };
}

fn always_open_sched() -> SessionSchedule uses [] {
    return SessionSchedule {
        kind: MarketCalendarKind::AlwaysOpen24x7,
        holidays: empty_holidays(),
    };
}

fn civil_yyyymmdd_from_days(days: I64) -> U32 uses [] {
    let z: I64 = days + 719_468;
    let era: I64 = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe: U64 = U64::try_from(z - era * 146_097).unwrap_or(0_u64);
    let yoe: U64 = (doe - doe / 1460_u64 + doe / 36524_u64 - doe / 146_096_u64) / 365_u64;
    let y: I64 = I64::try_from(yoe).unwrap_or(0) + era * 400;
    let doy: U64 = doe - (365_u64 * yoe + yoe / 4_u64 - yoe / 100_u64);
    let mp: U64 = (5_u64 * doy + 2_u64) / 153_u64;
    let d: U64 = doy - (153_u64 * mp + 2_u64) / 5_u64 + 1_u64;
    let m: U64 = if mp < 10_u64 { mp + 3_u64 } else { mp - 9_u64 };
    let year: I64 = y + if m <= 2_u64 { 1 } else { 0 };
    if year <= 0 {
        return 0;
    }
    let y32: U32 = U32::try_from(year).unwrap_or(0);
    let m32: U32 = U32::try_from(m).unwrap_or(0);
    let d32: U32 = U32::try_from(d).unwrap_or(0);
    return y32 * 10_000_u32 + m32 * 100_u32 + d32;
}

fn bj_ts(year: I64, month: I64, day: I64, hour: U64, min: U64, sec: U64) -> U64 uses [] {
    let y: I64 = year - if month <= 2 { 1 } else { 0 };
    let era: I64 = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe: U64 = U64::try_from(y - era * 400).unwrap_or(0_u64);
    let m_adj: U64 = U64::try_from(month + if month > 2 { -3 } else { 9 }).unwrap_or(0_u64);
    let doy: U64 = (153_u64 * m_adj + 2_u64) / 5_u64 + U64::try_from(day).unwrap_or(0_u64) - 1_u64;
    let doe: U64 = yoe * 365_u64 + yoe / 4_u64 - yoe / 100_u64 + doy;
    let days: I64 = era * 146_097 + I64::try_from(doe).unwrap_or(0) - 719_468;
    let bj_secs: U64 = U64::try_from(days).unwrap_or(0_u64) * 86_400_u64 + hour * 3600_u64 + min * 60_u64 + sec;
    let utc_secs: U64 = bj_secs - 28_800_u64;
    return utc_secs * 1_000_000_000_u64;
}

fn decompose_bj(ts_ns: U64) -> BjParts uses [] {
    let bj_total_secs: U64 = (ts_ns / 1_000_000_000_u64).saturating_add(28_800_u64);
    let bj_day_index: U64 = bj_total_secs / 86_400_u64;
    let dow: U8 = U8::try_from((bj_day_index + 4_u64) % 7_u64).unwrap_or(0);
    let sec_of_day: U32 = U32::try_from(bj_total_secs % 86_400_u64).unwrap_or(0);
    let day_i64: I64 = I64::try_from(bj_day_index).unwrap_or(0);
    let today_yyyymmdd: U32 = civil_yyyymmdd_from_days(day_i64);
    let prev_day_i64: I64 = day_i64 - 1;
    let prev_dow: U8 = U8::try_from((prev_day_i64 + 4).rem_euclid(7)).unwrap_or(0);
    let prev_yyyymmdd: U32 = civil_yyyymmdd_from_days(prev_day_i64);
    return BjParts {
        bj_day_index: bj_day_index,
        dow: dow,
        sec_of_day: sec_of_day,
        today_yyyymmdd: today_yyyymmdd,
        prev_dow: prev_dow,
        prev_yyyymmdd: prev_yyyymmdd,
    };
}

fn bj_day_sec_to_utc_ns(bj_day_index: U64, sec_of_day: U32) -> U64 uses [] {
    let utc_sec: U64 = (bj_day_index * 86_400_u64)
        .saturating_add(U64::from(sec_of_day))
        .saturating_sub(28_800_u64);
    return utc_sec.saturating_mul(1_000_000_000_u64);
}

fn prev_night_2100_utc_ns(bj_day_index: U64) -> U64 uses [] {
    let utc_sec: U64 = (bj_day_index * 86_400_u64).saturating_sub(39_600_u64);
    return utc_sec.saturating_mul(1_000_000_000_u64);
}

fn prev_night_2055_utc_ns(bj_day_index: U64) -> U64 uses [] {
    let utc_sec: U64 = (bj_day_index * 86_400_u64).saturating_sub(39_900_u64);
    return utc_sec.saturating_mul(1_000_000_000_u64);
}

fn is_closed_date(h: CnHolidayCalendar, yyyymmdd: U32) -> Bool uses [] {
    let len: U64 = U64::from(h.closed_len).min(32_u64);
    for i in 0_u64..len {
        if h.closed_dates[i] == yyyymmdd {
            return true;
        }
    }
    return false;
}

fn is_no_night_date(h: CnHolidayCalendar, yyyymmdd: U32) -> Bool uses [] {
    let len: U64 = U64::from(h.no_night_len).min(32_u64);
    for i in 0_u64..len {
        if h.no_night_dates[i] == yyyymmdd {
            return true;
        }
    }
    return false;
}

fn post_midnight_end_sec(kind: MarketCalendarKind) -> U32 uses [] {
    return match kind {
        MarketCalendarKind::CnCommodityNight0100 => 3_600_u32,
        MarketCalendarKind::CnCommodityNight0230 => 9_000_u32,
        _ => 0_u32,
    };
}

fn evening_end_sec(kind: MarketCalendarKind) -> U32 uses [] {
    return match kind {
        MarketCalendarKind::CnCommodityNight2300 => 82_800_u32,
        MarketCalendarKind::CnCommodityNight0100 | MarketCalendarKind::CnCommodityNight0230 => 86_400_u32,
        _ => 0_u32,
    };
}

fn has_night_session(kind: MarketCalendarKind) -> Bool uses [] {
    return match kind {
        MarketCalendarKind::CnCommodityNight2300
        | MarketCalendarKind::CnCommodityNight0100
        | MarketCalendarKind::CnCommodityNight0230 => true,
        _ => false,
    };
}

fn is_trading_day(h: CnHolidayCalendar, dow: U8, yyyymmdd: U32) -> Bool uses [] {
    return dow >= 1_u8 && dow <= 5_u8 && !is_closed_date(h, yyyymmdd);
}

fn has_night_on(sched: SessionSchedule, dow: U8, yyyymmdd: U32) -> Bool uses [] {
    return has_night_session(sched.kind)
        && is_trading_day(sched.holidays, dow, yyyymmdd)
        && !is_no_night_date(sched.holidays, yyyymmdd);
}

fn phase_at(sched: SessionSchedule, ts_ns: U64) -> SessionPhase uses [] {
    if sched.kind == MarketCalendarKind::AlwaysOpen24x7 {
        return SessionPhase::ContinuousTrading;
    }
    let bj: BjParts = decompose_bj(ts_ns);
    let pm_end: U32 = post_midnight_end_sec(sched.kind);
    if pm_end > 0_u32 && bj.sec_of_day < pm_end && has_night_on(sched, bj.prev_dow, bj.prev_yyyymmdd) {
        return SessionPhase::ContinuousTrading;
    }
    if !is_trading_day(sched.holidays, bj.dow, bj.today_yyyymmdd) {
        return SessionPhase::Closed;
    }
    let sec: U32 = bj.sec_of_day;
    return match sched.kind {
        MarketCalendarKind::AlwaysOpen24x7 => SessionPhase::ContinuousTrading,
        MarketCalendarKind::CnCommodityDay
        | MarketCalendarKind::CnCommodityNight2300
        | MarketCalendarKind::CnCommodityNight0100
        | MarketCalendarKind::CnCommodityNight0230 => {
            if sec >= 32_100_u32 && sec < 32_400_u32 {
                SessionPhase::CallAuction
            } else if (sec >= 32_400_u32 && sec < 36_900_u32)
                || (sec >= 37_800_u32 && sec < 41_400_u32)
                || (sec >= 48_600_u32 && sec < 54_000_u32)
            {
                SessionPhase::ContinuousTrading
            } else if (sec >= 36_900_u32 && sec < 37_800_u32)
                || (sec >= 41_400_u32 && sec < 48_600_u32)
            {
                SessionPhase::Break
            } else if has_night_on(sched, bj.dow, bj.today_yyyymmdd) {
                if sec >= 75_300_u32 && sec < 75_600_u32 {
                    SessionPhase::CallAuction
                } else if sec >= 75_600_u32 && sec < evening_end_sec(sched.kind) {
                    SessionPhase::ContinuousTrading
                } else {
                    SessionPhase::Closed
                }
            } else {
                SessionPhase::Closed
            }
        },
        MarketCalendarKind::CnIndexFutures => {
            if sec >= 33_900_u32 && sec < 34_200_u32 {
                SessionPhase::CallAuction
            } else if (sec >= 34_200_u32 && sec < 41_400_u32)
                || (sec >= 46_800_u32 && sec < 54_000_u32)
            {
                SessionPhase::ContinuousTrading
            } else if sec >= 41_400_u32 && sec < 46_800_u32 {
                SessionPhase::Break
            } else {
                SessionPhase::Closed
            }
        },
        MarketCalendarKind::CnTreasuryFutures => {
            if sec >= 33_900_u32 && sec < 34_200_u32 {
                SessionPhase::CallAuction
            } else if (sec >= 34_200_u32 && sec < 41_400_u32)
                || (sec >= 46_800_u32 && sec < 54_900_u32)
            {
                SessionPhase::ContinuousTrading
            } else if sec >= 41_400_u32 && sec < 46_800_u32 {
                SessionPhase::Break
            } else {
                SessionPhase::Closed
            }
        },
    };
}

fn is_connectable_at(sched: SessionSchedule, ts_ns: U64, pre_open_buffer_secs: U32) -> Bool uses [] {
    let ph: SessionPhase = phase_at(sched, ts_ns);
    if ph == SessionPhase::ContinuousTrading || ph == SessionPhase::CallAuction {
        return true;
    }
    let bj: BjParts = decompose_bj(ts_ns);
    if !is_trading_day(sched.holidays, bj.dow, bj.today_yyyymmdd) {
        return false;
    }
    let sec: U32 = bj.sec_of_day;
    let buf: U32 = pre_open_buffer_secs;
    return match sched.kind {
        MarketCalendarKind::AlwaysOpen24x7 => true,
        MarketCalendarKind::CnCommodityDay
        | MarketCalendarKind::CnCommodityNight2300
        | MarketCalendarKind::CnCommodityNight0100
        | MarketCalendarKind::CnCommodityNight0230 => {
            let win1: Bool = sec >= 32_100_u32.saturating_sub(buf) && sec < 32_100_u32;
            let win2: Bool = sec >= 37_800_u32.saturating_sub(buf) && sec < 37_800_u32;
            let win3: Bool = sec >= 48_600_u32.saturating_sub(buf) && sec < 48_600_u32;
            let win_n: Bool = has_night_on(sched, bj.dow, bj.today_yyyymmdd)
                && sec >= 75_300_u32.saturating_sub(buf) && sec < 75_300_u32;
            win1 || win2 || win3 || win_n
        },
        MarketCalendarKind::CnIndexFutures | MarketCalendarKind::CnTreasuryFutures => {
            let win1: Bool = sec >= 33_900_u32.saturating_sub(buf) && sec < 33_900_u32;
            let win2: Bool = sec >= 46_800_u32.saturating_sub(buf) && sec < 46_800_u32;
            win1 || win2
        },
    };
}

fn current_continuous_start_ns(sched: SessionSchedule, ts_ns: U64) -> Option<U64> uses [] {
    if sched.kind == MarketCalendarKind::AlwaysOpen24x7 {
        return Option::None;
    }
    let bj: BjParts = decompose_bj(ts_ns);
    let pm_end: U32 = post_midnight_end_sec(sched.kind);
    if pm_end > 0_u32 && bj.sec_of_day < pm_end && has_night_on(sched, bj.prev_dow, bj.prev_yyyymmdd) {
        return Option::Some(prev_night_2100_utc_ns(bj.bj_day_index));
    }
    if !is_trading_day(sched.holidays, bj.dow, bj.today_yyyymmdd) {
        return Option::None;
    }
    let sec: U32 = bj.sec_of_day;
    return match sched.kind {
        MarketCalendarKind::AlwaysOpen24x7 => Option::None,
        MarketCalendarKind::CnCommodityDay
        | MarketCalendarKind::CnCommodityNight2300
        | MarketCalendarKind::CnCommodityNight0100
        | MarketCalendarKind::CnCommodityNight0230 => {
            if sec >= 32_400_u32 && sec < 36_900_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 32_400_u32))
            } else if sec >= 37_800_u32 && sec < 41_400_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 37_800_u32))
            } else if sec >= 48_600_u32 && sec < 54_000_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 48_600_u32))
            } else if has_night_on(sched, bj.dow, bj.today_yyyymmdd)
                && sec >= 75_600_u32 && sec < evening_end_sec(sched.kind)
            {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 75_600_u32))
            } else {
                Option::None
            }
        },
        MarketCalendarKind::CnIndexFutures => {
            if sec >= 34_200_u32 && sec < 41_400_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 34_200_u32))
            } else if sec >= 46_800_u32 && sec < 54_000_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 46_800_u32))
            } else {
                Option::None
            }
        },
        MarketCalendarKind::CnTreasuryFutures => {
            if sec >= 34_200_u32 && sec < 41_400_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 34_200_u32))
            } else if sec >= 46_800_u32 && sec < 54_900_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 46_800_u32))
            } else {
                Option::None
            }
        },
    };
}

fn current_session_open_ns(sched: SessionSchedule, ts_ns: U64) -> Option<U64> uses [] {
    if sched.kind == MarketCalendarKind::AlwaysOpen24x7 {
        return Option::None;
    }
    let bj: BjParts = decompose_bj(ts_ns);
    let pm_end: U32 = post_midnight_end_sec(sched.kind);
    if pm_end > 0_u32 && bj.sec_of_day < pm_end && has_night_on(sched, bj.prev_dow, bj.prev_yyyymmdd) {
        return Option::Some(prev_night_2055_utc_ns(bj.bj_day_index));
    }
    if !is_trading_day(sched.holidays, bj.dow, bj.today_yyyymmdd) {
        return Option::None;
    }
    let sec: U32 = bj.sec_of_day;
    return match sched.kind {
        MarketCalendarKind::AlwaysOpen24x7 => Option::None,
        MarketCalendarKind::CnCommodityDay
        | MarketCalendarKind::CnCommodityNight2300
        | MarketCalendarKind::CnCommodityNight0100
        | MarketCalendarKind::CnCommodityNight0230 => {
            if sec >= 32_100_u32 && sec < 54_000_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 32_100_u32))
            } else if has_night_on(sched, bj.dow, bj.today_yyyymmdd)
                && sec >= 75_300_u32 && sec < evening_end_sec(sched.kind)
            {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 75_300_u32))
            } else {
                Option::None
            }
        },
        MarketCalendarKind::CnIndexFutures => {
            if sec >= 33_900_u32 && sec < 54_000_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 33_900_u32))
            } else {
                Option::None
            }
        },
        MarketCalendarKind::CnTreasuryFutures => {
            if sec >= 33_900_u32 && sec < 54_900_u32 {
                Option::Some(bj_day_sec_to_utc_ns(bj.bj_day_index, 33_900_u32))
            } else {
                Option::None
            }
        },
    };
}

fn day_session_close_ns_for_bj_day(sched: SessionSchedule, bj_day_index: U64) -> Option<U64> uses [] {
    if sched.kind == MarketCalendarKind::AlwaysOpen24x7 {
        return Option::None;
    }
    let dow: U8 = U8::try_from((bj_day_index + 4_u64) % 7_u64).unwrap_or(0);
    let ymd: U32 = civil_yyyymmdd_from_days(I64::try_from(bj_day_index).unwrap_or(0));
    if !is_trading_day(sched.holidays, dow, ymd) {
        return Option::None;
    }
    let close_sec: U32 = match sched.kind {
        MarketCalendarKind::CnTreasuryFutures => 54_900_u32,
        _ => 54_000_u32,
    };
    return Option::Some(bj_day_sec_to_utc_ns(bj_day_index, close_sec));
}

fn day_session_close_ns(sched: SessionSchedule, ts_ns: U64) -> Option<U64> uses [] {
    let bj: BjParts = decompose_bj(ts_ns);
    return day_session_close_ns_for_bj_day(sched, bj.bj_day_index);
}

fn for_cn_futures_symbol(sym: FixedStr<16>, holidays: CnHolidayCalendar) -> SessionSchedule uses [] {
    let mut buf: Array<U8, 8> = [0_u8; 8];
    let mut len: U64 = 0;
    let total: U64 = sym.len();
    for i in 0_u64..total {
        let b: U8 = sym.byte_at(i).unwrap_or(0_u8);
        // 跳过前导 ASCII 空白（空格 / \t / \n / \r）
        if len == 0_u64 && (b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8) {
            continue;
        }
        // 遇到 '.' (46) 或非 ASCII 字母即停止收集前缀
        let is_upper: Bool = b >= 65_u8 && b <= 90_u8;
        let is_lower: Bool = b >= 97_u8 && b <= 122_u8;
        if is_upper || is_lower {
            if len < 8_u64 {
                buf[len] = b;
                len = len + 1_u64;
            }
        } else {
            break;
        }
    }
    let prefix_opt: Option<FixedStr<8>> = match buf.slice(0_u64, len) {
        Option::Some(sl) => FixedStr<8>::from_ascii(sl),
        Option::None => Option::None,
    };
    let prefix: FixedStr<8> = prefix_opt.unwrap_or(FixedStr<8>::empty()).to_ascii_uppercase();
    let kind: MarketCalendarKind = if prefix.eq_str("AG") || prefix.eq_str("AU") || prefix.eq_str("SC") {
        MarketCalendarKind::CnCommodityNight0230
    } else if prefix.eq_str("CU") || prefix.eq_str("AL") || prefix.eq_str("ZN") || prefix.eq_str("PB")
        || prefix.eq_str("NI") || prefix.eq_str("SN") || prefix.eq_str("AO") || prefix.eq_str("BC")
        || prefix.eq_str("SS")
    {
        MarketCalendarKind::CnCommodityNight0100
    } else if prefix.eq_str("IF") || prefix.eq_str("IC") || prefix.eq_str("IM") || prefix.eq_str("IH") {
        MarketCalendarKind::CnIndexFutures
    } else if prefix.eq_str("T") || prefix.eq_str("TF") || prefix.eq_str("TS") || prefix.eq_str("TL") {
        MarketCalendarKind::CnTreasuryFutures
    } else if prefix.eq_str("LC") || prefix.eq_str("SI") || prefix.eq_str("PS") || prefix.eq_str("EC")
        || prefix.eq_str("JD") || prefix.eq_str("LH") || prefix.eq_str("PK") || prefix.eq_str("CJ")
        || prefix.eq_str("AP") || prefix.eq_str("UR") || prefix.eq_str("SF") || prefix.eq_str("SM")
        || prefix.eq_str("WR") || prefix.eq_str("FB") || prefix.eq_str("BB") || prefix.eq_str("WH")
        || prefix.eq_str("PM") || prefix.eq_str("RI") || prefix.eq_str("JR") || prefix.eq_str("LR")
        || prefix.eq_str("RS") || prefix.eq_str("CY")
    {
        MarketCalendarKind::CnCommodityDay
    } else {
        MarketCalendarKind::CnCommodityNight2300
    };
    return SessionSchedule { kind: kind, holidays: holidays };
}

fn latest_due_day_close_ns(comp: CompositeSessionSchedule, ts_ns: U64, grace_ns: U64) -> Option<U64> uses [] {
    let len: U64 = U64::from(comp.len).min(8_u64);
    if len == 0_u64 {
        return Option::None;
    }
    for i in 0_u64..len {
        if comp.schedules[i].kind == MarketCalendarKind::AlwaysOpen24x7 {
            return Option::None;
        }
    }
    let bj: BjParts = decompose_bj(ts_ns);
    let mut best_close: Option<U64> = Option::None;
    for k in 0_u64..=3_u64 {
        let cand_day: U64 = match bj.bj_day_index.checked_sub(k) {
            Option::Some(d) => d,
            Option::None => { continue; },
        };
        let mut day_max_close: Option<U64> = Option::None;
        for i in 0_u64..len {
            let c_opt: Option<U64> = day_session_close_ns_for_bj_day(comp.schedules[i], cand_day);
            match c_opt {
                Option::Some(c) => {
                    day_max_close = Option::Some(match day_max_close {
                        Option::Some(prev) => prev.max(c),
                        Option::None => c,
                    });
                },
                Option::None => {},
            }
        }
        match day_max_close {
            Option::Some(day_close) => {
                let due_ts: U64 = day_close.saturating_add(grace_ns);
                if due_ts <= ts_ns {
                    best_close = Option::Some(match best_close {
                        Option::Some(prev) => prev.max(day_close),
                        Option::None => day_close,
                    });
                }
            },
            Option::None => {},
        }
    }
    return best_close;
}
"#;

#[test]
fn t4_05_session_calendar_civil_yyyymmdd_and_negative_epoch() {
    let src = format!(
        r#"{SESSION_CALENDAR_JIAN_LIB}
fn main() -> Int uses [] {{
    let d_neg1: U32 = civil_yyyymmdd_from_days(-1);
    let dow_neg1: I64 = (-1 + 4).rem_euclid(7);
    let d_epoch: U32 = civil_yyyymmdd_from_days(0);
    let d_leap: U32 = civil_yyyymmdd_from_days(11_016);
    let bj_thu: BjParts = decompose_bj(bj_ts(2026, 11, 26, 9, 0, 0));
    let bj_ny: BjParts = decompose_bj(bj_ts(2027, 1, 1, 0, 30, 0));
    if d_neg1 == 19691231_u32
        && dow_neg1 == 3
        && d_epoch == 19700101_u32
        && d_leap == 20000229_u32
        && bj_thu.today_yyyymmdd == 20261126_u32
        && bj_thu.dow == 4_u8
        && bj_ny.today_yyyymmdd == 20270101_u32
        && bj_ny.prev_yyyymmdd == 20261231_u32
    {{
        return 0;
    }}
    return 1;
}}
"#
    );
    run_jian_parity("t4_05", &src);
}

#[test]
fn t4_06_commodity_day_breaks_call_auction_and_connectable_exact_boundaries() {
    let src = format!(
        r#"{SESSION_CALENDAR_JIAN_LIB}
fn main() -> Int uses [] {{
    let sym: FixedStr<16> = FixedStr<16>::from_str("rb2701").unwrap_or(FixedStr<16>::empty());
    let sched: SessionSchedule = for_cn_futures_symbol(sym, empty_holidays());
    let ok_phases: Bool =
        phase_at(sched, bj_ts(2026, 11, 26, 8, 54, 59)) == SessionPhase::Closed
        && phase_at(sched, bj_ts(2026, 11, 26, 8, 55, 0)) == SessionPhase::CallAuction
        && phase_at(sched, bj_ts(2026, 11, 26, 8, 59, 59)) == SessionPhase::CallAuction
        && phase_at(sched, bj_ts(2026, 11, 26, 9, 0, 0)) == SessionPhase::ContinuousTrading
        && phase_at(sched, bj_ts(2026, 11, 26, 10, 14, 59)) == SessionPhase::ContinuousTrading
        && phase_at(sched, bj_ts(2026, 11, 26, 10, 15, 0)) == SessionPhase::Break
        && phase_at(sched, bj_ts(2026, 11, 26, 10, 29, 59)) == SessionPhase::Break
        && phase_at(sched, bj_ts(2026, 11, 26, 10, 30, 0)) == SessionPhase::ContinuousTrading
        && phase_at(sched, bj_ts(2026, 11, 26, 11, 30, 0)) == SessionPhase::Break
        && phase_at(sched, bj_ts(2026, 11, 26, 13, 29, 59)) == SessionPhase::Break
        && phase_at(sched, bj_ts(2026, 11, 26, 13, 30, 0)) == SessionPhase::ContinuousTrading
        && phase_at(sched, bj_ts(2026, 11, 26, 14, 59, 59)) == SessionPhase::ContinuousTrading
        && phase_at(sched, bj_ts(2026, 11, 26, 15, 0, 0)) == SessionPhase::Closed;

    let ok_conn: Bool =
        is_connectable_at(sched, bj_ts(2026, 11, 26, 8, 50, 0), 300_u32)
        && !is_connectable_at(sched, bj_ts(2026, 11, 26, 10, 15, 0), 300_u32)
        && !is_connectable_at(sched, bj_ts(2026, 11, 26, 10, 24, 59), 300_u32)
        && is_connectable_at(sched, bj_ts(2026, 11, 26, 10, 25, 0), 300_u32)
        && !is_connectable_at(sched, bj_ts(2026, 11, 26, 12, 0, 0), 300_u32)
        && is_connectable_at(sched, bj_ts(2026, 11, 26, 13, 25, 0), 300_u32);

    if ok_phases && ok_conn {{
        return 0;
    }}
    return 1;
}}
"#
    );
    run_jian_parity("t4_06", &src);
}

#[test]
fn t4_07_overnight_sessions_weekend_and_day_close_boundaries() {
    let src = format!(
        r#"{SESSION_CALENDAR_JIAN_LIB}
fn main() -> Int uses [] {{
    let h: CnHolidayCalendar = empty_holidays();
    let rb: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("rb2701").unwrap_or(FixedStr<16>::empty()), h);
    let cu: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("cu2701").unwrap_or(FixedStr<16>::empty()), h);
    let ag: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("ag2701").unwrap_or(FixedStr<16>::empty()), h);
    let t: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("T2703").unwrap_or(FixedStr<16>::empty()), h);

    let ok_night: Bool =
        phase_at(rb, bj_ts(2026, 11, 26, 20, 55, 0)) == SessionPhase::CallAuction
        && phase_at(rb, bj_ts(2026, 11, 26, 21, 0, 0)) == SessionPhase::ContinuousTrading
        && phase_at(rb, bj_ts(2026, 11, 26, 23, 0, 0)) == SessionPhase::Closed
        && phase_at(cu, bj_ts(2026, 11, 26, 23, 30, 0)) == SessionPhase::ContinuousTrading
        && phase_at(cu, bj_ts(2026, 11, 27, 0, 30, 0)) == SessionPhase::ContinuousTrading
        && phase_at(cu, bj_ts(2026, 11, 27, 1, 0, 0)) == SessionPhase::Closed
        && phase_at(ag, bj_ts(2026, 11, 27, 1, 0, 0)) == SessionPhase::ContinuousTrading
        && phase_at(ag, bj_ts(2026, 11, 27, 2, 29, 59)) == SessionPhase::ContinuousTrading
        && phase_at(ag, bj_ts(2026, 11, 27, 2, 30, 0)) == SessionPhase::Closed
        && phase_at(ag, bj_ts(2026, 11, 28, 2, 29, 0)) == SessionPhase::ContinuousTrading
        && phase_at(ag, bj_ts(2026, 11, 28, 2, 30, 0)) == SessionPhase::Closed
        && phase_at(ag, bj_ts(2026, 11, 30, 0, 30, 0)) == SessionPhase::Closed;

    let if_sched: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("IF2701").unwrap_or(FixedStr<16>::empty()), h);
    let ts_0030: U64 = bj_ts(2026, 11, 27, 0, 30, 0);
    let day_0855: Option<U64> = Option::Some(bj_ts(2026, 11, 26, 8, 55, 0));
    let night_2055: Option<U64> = Option::Some(bj_ts(2026, 11, 26, 20, 55, 0));
    let fin_0925: Option<U64> = Option::Some(bj_ts(2026, 11, 26, 9, 25, 0));
    let ok_starts: Bool =
        current_continuous_start_ns(ag, ts_0030) == Option::Some(bj_ts(2026, 11, 26, 21, 0, 0))
        && current_session_open_ns(ag, ts_0030) == night_2055
        // 宏观开盘跨集合竞价 / 盘间休盘不重置，休市返回 None（与 session_calendar.rs 100% 对拍）
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 8, 57, 0)) == day_0855
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 10, 20, 0)) == day_0855
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 10, 45, 0)) == day_0855
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 14, 0, 0)) == day_0855
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 15, 0, 0)).is_none()
        && current_session_open_ns(rb, bj_ts(2026, 11, 26, 21, 30, 0)) == night_2055
        && current_session_open_ns(if_sched, bj_ts(2026, 11, 26, 12, 0, 0)) == fin_0925
        && current_session_open_ns(if_sched, bj_ts(2026, 11, 26, 15, 0, 0)).is_none()
        && current_session_open_ns(t, bj_ts(2026, 11, 26, 15, 10, 0)) == fin_0925
        && current_session_open_ns(t, bj_ts(2026, 11, 26, 15, 15, 0)).is_none();

    let ts_thu: U64 = bj_ts(2026, 11, 26, 10, 0, 0);
    let ok_closes: Bool =
        day_session_close_ns(rb, ts_thu) == Option::Some(bj_ts(2026, 11, 26, 15, 0, 0))
        && day_session_close_ns(t, ts_thu) == Option::Some(bj_ts(2026, 11, 26, 15, 15, 0));

    if ok_night && ok_starts && ok_closes {{
        return 0;
    }}
    return 1;
}}
"#
    );
    run_jian_parity("t4_07", &src);
}

#[test]
fn t4_08_holidays_symbol_mapping_and_composite_latest_due_close() {
    let src = format!(
        r#"{SESSION_CALENDAR_JIAN_LIB}
fn main() -> Int uses [] {{
    let mut h: CnHolidayCalendar = empty_holidays();
    h.closed_dates[0] = 20261126_u32;
    h.closed_len = 1_u8;
    h.no_night_dates[0] = 20261127_u32;
    h.no_night_len = 1_u8;

    let ag_hol: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("ag2701").unwrap_or(FixedStr<16>::empty()), h);
    let au_shfe: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("AU2702.SHFE").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let ih_cffex: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("IH2701.CFFEX").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let t_sched: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("T2703").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let ma_sched: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("MA701").unwrap_or(FixedStr<16>::empty()), empty_holidays());

    let au_ws: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("  \tau2702.SHFE").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let ps_day: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("PS2701").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let ur_day: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("UR701").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let lh_day: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("LH2701").unwrap_or(FixedStr<16>::empty()), empty_holidays());
    let cy_day: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("CY701").unwrap_or(FixedStr<16>::empty()), empty_holidays());

    let ok_sym: Bool =
        au_shfe.kind == MarketCalendarKind::CnCommodityNight0230
        && au_ws.kind == MarketCalendarKind::CnCommodityNight0230
        && ih_cffex.kind == MarketCalendarKind::CnIndexFutures
        && t_sched.kind == MarketCalendarKind::CnTreasuryFutures
        && ma_sched.kind == MarketCalendarKind::CnCommodityNight2300
        && ps_day.kind == MarketCalendarKind::CnCommodityDay
        && ur_day.kind == MarketCalendarKind::CnCommodityDay
        && lh_day.kind == MarketCalendarKind::CnCommodityDay
        && cy_day.kind == MarketCalendarKind::CnCommodityDay;

    let ok_hol: Bool =
        phase_at(ag_hol, bj_ts(2026, 11, 26, 10, 0, 0)) == SessionPhase::Closed
        && phase_at(ag_hol, bj_ts(2026, 11, 27, 0, 30, 0)) == SessionPhase::Closed
        && phase_at(ag_hol, bj_ts(2026, 11, 27, 10, 0, 0)) == SessionPhase::ContinuousTrading
        && phase_at(ag_hol, bj_ts(2026, 11, 27, 21, 30, 0)) == SessionPhase::Closed
        && phase_at(ag_hol, bj_ts(2026, 11, 28, 1, 0, 0)) == SessionPhase::Closed;

    // CompositeSessionSchedule: MA701 (15:00) + T2703 (15:15) 跨周末宽限期 300s 对拍
    let mut comp: CompositeSessionSchedule = CompositeSessionSchedule {{
        schedules: [always_open_sched(); 8],
        len: 2_u8,
    }};
    comp.schedules[0] = ma_sched;
    comp.schedules[1] = t_sched;
    let grace_ns: U64 = 300_000_000_000_u64;

    let ok_comp: Bool =
        latest_due_day_close_ns(comp, bj_ts(2026, 11, 27, 15, 6, 0), grace_ns)
            == Option::Some(bj_ts(2026, 11, 26, 15, 15, 0))
        && latest_due_day_close_ns(comp, bj_ts(2026, 11, 27, 15, 21, 0), grace_ns)
            == Option::Some(bj_ts(2026, 11, 27, 15, 15, 0))
        && latest_due_day_close_ns(comp, bj_ts(2026, 11, 30, 8, 0, 0), grace_ns)
            == Option::Some(bj_ts(2026, 11, 27, 15, 15, 0));

    // 单边休市（周五 T2703 休市、MA701 开市 -> 15:06:00 到期当日 15:00:00）
    let mut h_fri: CnHolidayCalendar = empty_holidays();
    h_fri.closed_dates[0] = 20261127_u32;
    h_fri.closed_len = 1_u8;
    let t_closed_fri: SessionSchedule = for_cn_futures_symbol(FixedStr<16>::from_str("T2703").unwrap_or(FixedStr<16>::empty()), h_fri);
    comp.schedules[1] = t_closed_fri;
    let ok_single_hol: Bool =
        latest_due_day_close_ns(comp, bj_ts(2026, 11, 27, 15, 6, 0), grace_ns)
            == Option::Some(bj_ts(2026, 11, 27, 15, 0, 0));

    if ok_sym && ok_hol && ok_comp && ok_single_hol {{
        return 0;
    }}
    return 1;
}}
"#
    );
    run_jian_parity("t4_08", &src);
}
