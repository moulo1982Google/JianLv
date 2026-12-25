//! Step 3A Phase D L2 百万轮 Tier-0 vs Tier-1/AOT 差分模糊测试网与 1-minimal `ddmin` 自动缩减器（`T6-01..03`）。
//!
//! - `t6_01_ten_thousand_rounds_default_ci_differential`：默认 `cargo test` 执行 `10,000` 轮（Debug `< 3s`），
//!   覆盖全 10 组指令（64位/窄整数/I128/定点/Bps/密集 JumpTable/for/struct/enum/Option/Result/Array/Slice/FixedStr/RingBuf/
//!   StateView/state machine/with/async+await/随机 `--fuel`）与抽样 `AotEngine` 三端对拍；
//! - `t6_02_auto_reducer_synthetic_oracle_self_test`：注入人工合成偏差预言机，验证 `>= 25` 语句自动缩减至 `<= 4` 行；
//! - `l2_one_million_rounds_tier0_vs_tier1_differential`（`#[ignore]`）：Release 验收门禁实跑足额 `1,000,000` 轮（0 偏差）。

use jian_core::compile_to_jbc;
use jian_jit::{AotCompiler, AotEngine, CraneliftJitEngine};
use jian_vm::abi::ModuleKind;
use jian_vm::jbc::{
    enc_br, enc_ri, enc_rrr, encode_jbc, JbcFunc, JbcModule, Opcode, RegTy, JBC_FORMAT_MAJOR,
    JBC_FORMAT_MINOR,
};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::ExecutionTier;
use jian_vm::vm::{CaptureHost, HostVal, Vm, VmArg, VmConfig, VmTrapError};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroStep};
use std::collections::VecDeque;
use std::time::Instant;

/// 确定性 SplitMix64 伪随机数发生器（跨平台 bit-exact 可复现）。
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi as i128 - lo as i128 + 1) as u64;
        lo.wrapping_add((self.next_u64() % span) as i64)
    }
}

/// 可结构化删减与数值收缩的合法简律语句节点（供随机生成与 `ddmin` 自动缩减器共用）。
#[derive(Clone, Debug, PartialEq, Eq)]
enum GenStmt {
    AddConst { dst: usize, k: i64 },
    SubVar { dst: usize, src: usize },
    MulSmall { dst: usize, k: i64 },
    SafeDiv { dst: usize, src: usize, k: i64 },
    SafeRem { dst: usize, src: usize, k: i64 },
    MayDivTrap { dst: usize, denom_var: usize, bias: i64 },
    FixedSettlement { dst: usize, px_base: i64, qty_base: i64, bps: i64 },
    FixedFromIntCheck { dst: usize, src: usize },
    NarrowI8U8 { dst: usize, src: usize, delta: i64 },
    I128Accum { dst: usize, src: usize, mul: i64 },
    DenseMatch { dst: usize, sel_var: usize },
    BoundedLoop { dst: usize, bound: i64, step: i64 },
    CallHelper { dst: usize, src: usize },
    ArraySliceCheck { dst: usize, lo: u64, hi: u64 },
    FixedStrCheck { dst: usize, mode: u8 },
    RingBufCheck { dst: usize, v1: i64, v2: i64 },
    WithEffect { dst: usize, base: i64 },
    StateMachineStep { dst: usize, delta: i64 },
    ColdViewRead { dst: usize },
    StrEqCheck { dst: usize, flip: bool },
}

/// 可渲染为完整 `.jian` 源码并参与 `ddmin` 缩减的程序表示。
#[derive(Clone, Debug)]
struct GenProgram {
    stmts: Vec<GenStmt>,
    inputs: [i64; 3],
    fuel: Option<u64>,
}

impl GenProgram {
    fn render_source(&self) -> String {
        let mut s = String::with_capacity(2048);
        s.push_str(
            r#"unit Rate4 = Fixed<scale = 4> suffix r4;
effect Oracle { fn peek(v: I64) -> I64; }
enum Tag { T0, T1, T2, T3, T4, T5, T6, T7 }
struct Pair { a: I64, b: I64 }
state Ledger { px: Price, qty: Qty, flag: Bool }
state machine Gate {
    initial state Closed { n: I64 }
    state Open { n: I64 }
    terminal state Locked { n: I64 }
    event Kick { d: I64 }
    event Seal {}
    on Closed + Kick -> Open { n: state.n + event.d }
    on Open + Kick -> Closed { n: state.n + event.d }
    on Closed + Seal -> Locked { n: state.n }
    on Open + Seal -> Locked { n: state.n }
}

fn helper_pair(x: I64) -> Pair uses [] {
    let a: I64 = (x % 1000) * 3 + 7;
    let b: I64 = (x % 500) - 11;
    return Pair { a: a, b: b };
}

fn helper_i128(x: I64) -> I128 uses [] {
    return I128::from(x) * I128::from(100000_i64) + I128::from(13_i64);
}

fn helper_tag(k: I64) -> Tag uses [] {
    let m: I64 = if k < 0 { (-k) % 8 } else { k % 8 };
    if m == 0 { return Tag::T0; }
    if m == 1 { return Tag::T1; }
    if m == 2 { return Tag::T2; }
    if m == 3 { return Tag::T3; }
    if m == 4 { return Tag::T4; }
    if m == 5 { return Tag::T5; }
    if m == 6 { return Tag::T6; }
    return Tag::T7;
}

fn run_case(a: I64, b: I64, c: I64, view: StateView<Ledger>) -> I64 reads [Ledger] uses [] {
    let mut v0: I64 = a % 10000;
    let mut v1: I64 = b % 10000;
    let mut v2: I64 = c % 10000;
    let mut v3: I64 = (a % 97) - (b % 89);
"#,
        );
        for (idx, st) in self.stmts.iter().enumerate() {
            match *st {
                GenStmt::AddConst { dst, k } => {
                    s.push_str(&format!("    v{dst} = (v{dst} % 1000000) + ({k});\n"));
                }
                GenStmt::SubVar { dst, src } => {
                    s.push_str(&format!("    v{dst} = (v{dst} % 1000000) - (v{src} % 100000);\n"));
                }
                GenStmt::MulSmall { dst, k } => {
                    s.push_str(&format!("    v{dst} = (v{dst} % 10000) * ({k});\n"));
                }
                GenStmt::SafeDiv { dst, src, k } => {
                    let denom = if k == 0 { 3 } else { k };
                    s.push_str(&format!(
                        "    v{dst} = (v{dst} % 1000000) + ((v{src} % 100000) / ({denom}));\n"
                    ));
                }
                GenStmt::SafeRem { dst, src, k } => {
                    let denom = if k == 0 { 5 } else { k };
                    s.push_str(&format!(
                        "    v{dst} = (v{dst} % 1000000) + ((v{src} % 100000) % ({denom}));\n"
                    ));
                }
                GenStmt::MayDivTrap {
                    dst,
                    denom_var,
                    bias,
                } => {
                    s.push_str(&format!(
                        "    let d_{idx}: I64 = (v{denom_var} % 7) + ({bias});\n    v{dst} = (v{dst} % 100000) / d_{idx};\n"
                    ));
                }
                GenStmt::FixedSettlement {
                    dst,
                    px_base,
                    qty_base,
                    bps,
                } => {
                    let bps_clamped = bps.clamp(0, 10000);
                    s.push_str(&format!(
                        "    let px_{idx}: Price = Price::from_raw((({px_base}) + (v{dst} % 50)) * 100000000);\n\
                         \x20   let qty_{idx}: Qty = Qty::from_raw(({qty_base}) * 100000000);\n\
                         \x20   let nt_{idx}: Notional = px_{idx} * qty_{idx};\n\
                         \x20   let bps_{idx}: Bps<0..=10000> = {bps_clamped};\n\
                         \x20   let fee_{idx}: Notional = nt_{idx} * bps_{idx};\n\
                         \x20   v{dst} = ((v{dst} % 100000) + ((nt_{idx}.raw() + fee_{idx}.raw()) / 100000000)) % 1000000;\n"
                    ));
                }
                GenStmt::FixedFromIntCheck { dst, src } => {
                    s.push_str(&format!(
                        "    let fi_{idx}: Option<Rate4> = Rate4::from_int(v{src} % 500);\n\
                         \x20   match fi_{idx} {{ Option::Some(rv) => {{ v{dst} = (v{dst} % 100000) + (rv.raw() / 100); }} Option::None => {{ v{dst} = v{dst} - 1; }} }}\n"
                    ));
                }
                GenStmt::NarrowI8U8 { dst, src, delta } => {
                    let d = delta.clamp(-30, 30);
                    s.push_str(&format!(
                        "    let n8_{idx}: I8 = I8::try_from(v{src} % 60).unwrap_or(0_i8);\n\
                         \x20   let u8_{idx}: U8 = U8::try_from(if v{src} < 0 {{ (-v{src}) % 100 }} else {{ v{src} % 100 }}).unwrap_or(1_u8);\n\
                         \x20   let s8_{idx}: I8 = n8_{idx}.saturating_add({d}_i8);\n\
                         \x20   v{dst} = (v{dst} % 100000) + I64::from(s8_{idx}) + I64::from(u8_{idx});\n"
                    ));
                }
                GenStmt::I128Accum { dst, src, mul } => {
                    s.push_str(&format!(
                        "    let w_{idx}: I128 = helper_i128(v{src} % 1000) + I128::from(({mul}) * 10_i64);\n\
                         \x20   let r_{idx}: I128 = w_{idx} / I128::from(1000_i64);\n\
                         \x20   v{dst} = (v{dst} % 100000) + I64::try_from(r_{idx}).unwrap_or(0);\n"
                    ));
                }
                GenStmt::DenseMatch { dst, sel_var } => {
                    s.push_str(&format!(
                        "    let t_{idx}: Tag = helper_tag(v{sel_var});\n\
                         \x20   let dm_{idx}: I64 = match t_{idx} {{\n\
                         \x20       Tag::T0 => 11, Tag::T1 => -7, Tag::T2 => 23, Tag::T3 => 31,\n\
                         \x20       Tag::T4 => -19, Tag::T5 => 41, Tag::T6 => 53, Tag::T7 => -29,\n\
                         \x20   }};\n\
                         \x20   v{dst} = (v{dst} % 100000) + dm_{idx};\n"
                    ));
                }
                GenStmt::BoundedLoop { dst, bound, step } => {
                    let b = bound.clamp(0, 12);
                    s.push_str(&format!(
                        "    for i_{idx} in 0..{b} {{ v{dst} = (v{dst} % 100000) + i_{idx} + ({step}); }}\n"
                    ));
                }
                GenStmt::CallHelper { dst, src } => {
                    s.push_str(&format!(
                        "    let p_{idx}: Pair = helper_pair(v{src});\n\
                         \x20   v{dst} = (v{dst} % 100000) + p_{idx}.a - p_{idx}.b;\n"
                    ));
                }
                GenStmt::ArraySliceCheck { dst, lo, hi } => {
                    s.push_str(&format!(
                        "    let arr_{idx}: Array<I64, 4> = [v0 % 100, v1 % 100, v2 % 100, v3 % 100];\n\
                         \x20   let sub_{idx}: Option<Slice<I64>> = arr_{idx}.slice({lo}_u64, {hi}_u64);\n\
                         \x20   match sub_{idx} {{\n\
                         \x20       Option::Some(sl) => {{ let mut sm: I64 = 0; for e in sl {{ sm = sm + e; }} v{dst} = (v{dst} % 100000) + sm; }}\n\
                         \x20       Option::None => {{ v{dst} = (v{dst} % 100000) - 5; }}\n\
                         \x20   }}\n"
                    ));
                }
                GenStmt::FixedStrCheck { dst, mode } => {
                    let lit = if mode % 2 == 0 { "ok" } else { "too-long-text" };
                    s.push_str(&format!(
                        "    let fs_{idx}: Option<FixedStr<4>> = FixedStr<4>::from_str(\"{lit}\");\n\
                         \x20   if fs_{idx}.is_some() {{ v{dst} = (v{dst} % 100000) + 17; }} else {{ v{dst} = (v{dst} % 100000) - 3; }}\n"
                    ));
                }
                GenStmt::RingBufCheck { dst, v1, v2 } => {
                    s.push_str(&format!(
                        "    let mut rb_{idx}: RingBuf<I64, 2> = RingBuf<I64, 2>::new();\n\
                         \x20   let _: Bool = rb_{idx}.try_push({v1});\n\
                         \x20   let _: Bool = rb_{idx}.try_push({v2});\n\
                         \x20   let ev_{idx}: Option<I64> = rb_{idx}.push_overwrite(v{dst} % 100);\n\
                         \x20   v{dst} = (v{dst} % 100000) + ev_{idx}.unwrap_or(0) + rb_{idx}.last().unwrap_or(0);\n"
                    ));
                }
                GenStmt::WithEffect { dst, base } => {
                    s.push_str(&format!(
                        "    let wv_{idx}: I64 = with Oracle {{ fn peek(x: I64) -> I64 {{ return (x % 1000) + ({base}); }} }} in {{ Oracle.peek(v{dst}) }};\n\
                         \x20   v{dst} = (v{dst} % 100000) + wv_{idx};\n"
                    ));
                }
                GenStmt::StateMachineStep { dst, delta } => {
                    s.push_str(&format!(
                        "    let g0_{idx}: Gate = Gate::Closed {{ n: v{dst} % 100 }};\n\
                         \x20   let g1_{idx}: Gate = match g0_{idx}.step(Gate::Event::Kick {{ d: {delta} }}) {{ Result::Ok(x) => x, Result::Err(_) => {{ return -1; }} }};\n\
                         \x20   let g2_{idx}: Gate = match g1_{idx}.step(Gate::Event::Seal {{}}) {{ Result::Ok(x) => x, Result::Err(_) => {{ return -2; }} }};\n\
                         \x20   if g2_{idx}.is_terminal() {{ v{dst} = (v{dst} % 100000) + 29; }}\n\
                         \x20   let _: Gate = g2_{idx};\n"
                    ));
                }
                GenStmt::ColdViewRead { dst } => {
                    s.push_str(&format!(
                        "    if view.flag {{ v{dst} = (v{dst} % 100000) + ((view.px.raw() + view.qty.raw()) / 100000000); }} else {{ v{dst} = (v{dst} % 100000) - 1; }}\n"
                    ));
                }
                GenStmt::StrEqCheck { dst, flip } => {
                    let rhs = if flip { "jian-a" } else { "jian-b" };
                    s.push_str(&format!(
                        "    let s_{idx}: Str = \"jian-a\";\n\
                         \x20   if s_{idx} == \"{rhs}\" {{ v{dst} = (v{dst} % 100000) + 13; }} else {{ v{dst} = (v{dst} % 100000) - 13; }}\n"
                    ));
                }
            }
        }
        s.push_str("    return (v0 + v1 * 3 + v2 * 7 + v3 * 11) % 1000000007;\n}\n");
        s
    }
}

fn random_stmt(rng: &mut SplitMix64, allow_trap: bool) -> GenStmt {
    let dst = rng.range_usize(4);
    let src = rng.range_usize(4);
    let max_kind = if allow_trap { 20 } else { 19 };
    let kind = rng.range_usize(max_kind);
    match kind {
        0 => GenStmt::AddConst {
            dst,
            k: rng.range_i64(-500, 500),
        },
        1 => GenStmt::SubVar { dst, src },
        2 => GenStmt::MulSmall {
            dst,
            k: rng.range_i64(-17, 17),
        },
        3 => GenStmt::SafeDiv {
            dst,
            src,
            k: rng.range_i64(-11, 11),
        },
        4 => GenStmt::SafeRem {
            dst,
            src,
            k: rng.range_i64(-13, 13),
        },
        5 => GenStmt::FixedSettlement {
            dst,
            px_base: rng.range_i64(100, 3000),
            qty_base: rng.range_i64(1, 30),
            bps: rng.range_i64(0, 500),
        },
        6 => GenStmt::FixedFromIntCheck { dst, src },
        7 => GenStmt::NarrowI8U8 {
            dst,
            src,
            delta: rng.range_i64(-30, 30),
        },
        8 => GenStmt::I128Accum {
            dst,
            src,
            mul: rng.range_i64(-50, 50),
        },
        9 => GenStmt::DenseMatch { dst, sel_var: src },
        10 => GenStmt::BoundedLoop {
            dst,
            bound: rng.range_i64(0, 10),
            step: rng.range_i64(-5, 9),
        },
        11 => GenStmt::CallHelper { dst, src },
        12 => {
            // 包含正常区间与越界区间（触发 OPT_SLICE_NONE）
            let lo = rng.range_usize(6) as u64;
            let hi = rng.range_usize(6) as u64;
            GenStmt::ArraySliceCheck { dst, lo, hi }
        }
        13 => GenStmt::FixedStrCheck {
            dst,
            mode: rng.range_usize(2) as u8,
        },
        14 => GenStmt::RingBufCheck {
            dst,
            v1: rng.range_i64(-50, 50),
            v2: rng.range_i64(-50, 50),
        },
        15 => GenStmt::WithEffect {
            dst,
            base: rng.range_i64(-40, 40),
        },
        16 => GenStmt::StateMachineStep {
            dst,
            delta: rng.range_i64(-20, 20),
        },
        17 => GenStmt::ColdViewRead { dst },
        18 => GenStmt::StrEqCheck {
            dst,
            flip: rng.range_usize(2) == 0,
        },
        _ => GenStmt::MayDivTrap {
            dst,
            denom_var: src,
            bias: rng.range_i64(-2, 2),
        },
    }
}

fn generate_program(rng: &mut SplitMix64, stmt_count: usize, allow_trap: bool) -> GenProgram {
    let mut stmts = Vec::with_capacity(stmt_count);
    for _ in 0..stmt_count {
        stmts.push(random_stmt(rng, allow_trap));
    }
    GenProgram {
        stmts,
        inputs: [
            rng.range_i64(-1000, 1000),
            rng.range_i64(-1000, 1000),
            rng.range_i64(-1000, 1000),
        ],
        fuel: None,
    }
}

/// 1-minimal `ddmin` 自动最小复现缩减器：
/// 先按块删减语句直至 1-minimal，再收缩常量、循环上界、输入参数与 Fuel 配额。
fn reduce_mismatch<F>(initial: &GenProgram, mut reproduces: F) -> GenProgram
where
    F: FnMut(&GenProgram) -> bool,
{
    assert!(
        reproduces(initial),
        "reduce_mismatch precondition violated: initial program does not reproduce"
    );
    let mut best = initial.clone();

    // 阶段 1：Zeller 经典 ddmin 块删减（先试补集、再试分块，直至 n == len 且单删均不再复现）
    let mut n = 2usize;
    while best.stmts.len() >= 2 {
        let len = best.stmts.len();
        let cur_n = n;
        let chunk = len.div_ceil(cur_n);
        let mut reduced = false;

        // 优先尝试仅保留某 1 个分块（快速大幅缩小）
        for i in 0..cur_n {
            let start = i * chunk;
            if start >= len {
                break;
            }
            let end = (start + chunk).min(len);
            if end - start == len {
                continue;
            }
            let mut cand = best.clone();
            cand.stmts = best.stmts[start..end].to_vec();
            if reproduces(&cand) {
                best = cand;
                n = 2;
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }

        // 再尝试删除某 1 个分块（保留其补集）
        for i in 0..cur_n {
            let start = i * chunk;
            if start >= len {
                break;
            }
            let end = (start + chunk).min(len);
            let mut cand = best.clone();
            cand.stmts = Vec::with_capacity(len - (end - start));
            cand.stmts.extend_from_slice(&best.stmts[..start]);
            cand.stmts.extend_from_slice(&best.stmts[end..]);
            if reproduces(&cand) {
                best = cand;
                n = (cur_n - 1).max(2);
                reduced = true;
                break;
            }
        }
        if !reduced {
            if cur_n >= len {
                break;
            }
            n = (cur_n * 2).min(len);
        }
    }

    // 阶段 2：向 0 收缩输入参数、燃料配额、循环上界与常量值
    if let Some(f) = best.fuel {
        let mut cand = best.clone();
        cand.fuel = None;
        if reproduces(&cand) {
            best = cand;
        } else if f > 1 {
            let mut cand2 = best.clone();
            cand2.fuel = Some(f / 2);
            if reproduces(&cand2) {
                best = cand2;
            }
        }
    }
    for idx in 0..3 {
        while best.inputs[idx] != 0 {
            let mut cand = best.clone();
            cand.inputs[idx] /= 2;
            if cand.inputs[idx] == best.inputs[idx] {
                cand.inputs[idx] = 0;
            }
            if reproduces(&cand) {
                best = cand;
            } else {
                break;
            }
        }
    }
    for s_idx in 0..best.stmts.len() {
        // 收缩语句内整型常量与循环上界向 0/1 逼近（闭环 Minor-03）
        let mut shrink_int = |val: i64, floor: i64, get_mut: &dyn Fn(&mut GenStmt) -> &mut i64, best: &mut GenProgram| {
            let mut cur = val;
            while cur != floor {
                let next = if cur > floor {
                    floor + (cur - floor) / 2
                } else {
                    floor - (floor - cur) / 2
                };
                let next = if next == cur { floor } else { next };
                let mut cand = best.clone();
                *get_mut(&mut cand.stmts[s_idx]) = next;
                if reproduces(&cand) {
                    *best = cand;
                    cur = next;
                } else {
                    break;
                }
            }
        };
        match best.stmts[s_idx].clone() {
            GenStmt::AddConst { k, .. } => shrink_int(
                k,
                0,
                &|st| match st {
                    GenStmt::AddConst { k, .. } => k,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::MulSmall { k, .. } => shrink_int(
                k,
                1,
                &|st| match st {
                    GenStmt::MulSmall { k, .. } => k,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::SafeDiv { k, .. } => shrink_int(
                k,
                1,
                &|st| match st {
                    GenStmt::SafeDiv { k, .. } => k,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::SafeRem { k, .. } => shrink_int(
                k,
                1,
                &|st| match st {
                    GenStmt::SafeRem { k, .. } => k,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::MayDivTrap { bias, .. } => shrink_int(
                bias,
                0,
                &|st| match st {
                    GenStmt::MayDivTrap { bias, .. } => bias,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::FixedSettlement {
                px_base,
                qty_base,
                bps,
                ..
            } => {
                shrink_int(
                    px_base,
                    1,
                    &|st| match st {
                        GenStmt::FixedSettlement { px_base, .. } => px_base,
                        _ => unreachable!(),
                    },
                    &mut best,
                );
                shrink_int(
                    qty_base,
                    1,
                    &|st| match st {
                        GenStmt::FixedSettlement { qty_base, .. } => qty_base,
                        _ => unreachable!(),
                    },
                    &mut best,
                );
                shrink_int(
                    bps,
                    0,
                    &|st| match st {
                        GenStmt::FixedSettlement { bps, .. } => bps,
                        _ => unreachable!(),
                    },
                    &mut best,
                );
            }
            GenStmt::BoundedLoop { bound, step, .. } => {
                shrink_int(
                    bound,
                    1,
                    &|st| match st {
                        GenStmt::BoundedLoop { bound, .. } => bound,
                        _ => unreachable!(),
                    },
                    &mut best,
                );
                shrink_int(
                    step,
                    0,
                    &|st| match st {
                        GenStmt::BoundedLoop { step, .. } => step,
                        _ => unreachable!(),
                    },
                    &mut best,
                );
            }
            GenStmt::I128Accum { mul, .. } => shrink_int(
                mul,
                1,
                &|st| match st {
                    GenStmt::I128Accum { mul, .. } => mul,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::WithEffect { base, .. } => shrink_int(
                base,
                0,
                &|st| match st {
                    GenStmt::WithEffect { base, .. } => base,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            GenStmt::StateMachineStep { delta, .. } => shrink_int(
                delta,
                0,
                &|st| match st {
                    GenStmt::StateMachineStep { delta, .. } => delta,
                    _ => unreachable!(),
                },
                &mut best,
            ),
            _ => {}
        }
    }
    best
}

fn assert_outcome_exact_eq(
    label: &str,
    r0: &Result<HostVal, VmTrapError>,
    r1: &Result<HostVal, VmTrapError>,
) {
    match (r0, r1) {
        (Ok(v0), Ok(v1)) => assert_eq!(v0, v1, "{label}: value mismatch"),
        (Err(e0), Err(e1)) => {
            assert_eq!(e0.trap, e1.trap, "{label}: trap mismatch\n  t0={e0:?}\n  t1={e1:?}");
            assert_eq!(e0.index_oob, e1.index_oob, "{label}: index_oob mismatch");
            assert_eq!(e0.fuel_limit, e1.fuel_limit, "{label}: fuel_limit mismatch");
            assert_eq!(
                e0.backtrace, e1.backtrace,
                "{label}: backtrace mismatch\n  t0={:?}\n  t1={:?}",
                e0.backtrace, e1.backtrace
            );
        }
        _ => panic!("{label}: outcome mismatch\n  tier0={r0:?}\n  tier1={r1:?}"),
    }
}

fn make_ledger_bytes(px_whole: i64, qty_whole: i64, flag: bool, total_size: usize) -> Vec<u8> {
    let mut b = vec![0u8; total_size];
    b[0..8].copy_from_slice(&(px_whole * 100_000_000).to_le_bytes());
    b[8..16].copy_from_slice(&(qty_whole * 100_000_000).to_le_bytes());
    if total_size > 16 {
        b[16] = u8::from(flag);
    }
    b
}

/// 执行 `prog_count` 个随机生成程序 × `vecs_per_prog` 组随机输入/燃料/冷态向量的 Tier-0 vs Tier-1（+ 抽样 AOT）对拍。
fn run_differential_campaign(
    seed: u64,
    prog_count: usize,
    vecs_per_prog: usize,
    aot_sample_every: usize,
) -> usize {
    let mut rng = SplitMix64::new(seed);
    let mut total_rounds = 0usize;
    let mut host0 = CaptureHost::new();
    let mut host1 = CaptureHost::new();
    let mut host_a = CaptureHost::new();

    for p_idx in 0..prog_count {
        let stmt_cnt = 8 + rng.range_usize(14);
        let allow_trap = p_idx % 3 == 0;
        let prog = generate_program(&mut rng, stmt_cnt, allow_trap);
        let src = prog.render_source();
        let fname = format!("l2_p{p_idx}.jian");
        let (jbc_bytes, _) =
            compile_to_jbc(&fname, &src).unwrap_or_else(|e| panic!("compile {fname} failed: {e:?}\n{src}"));
        let verified: VerifiedModule = verify_jbc_bytes(&fname, &jbc_bytes)
            .unwrap_or_else(|e| panic!("verify {fname} failed: {e:?}"));

        let fn_id = verified
            .module()
            .functions
            .iter()
            .position(|f| f.name == "run_case")
            .expect("run_case fn_id") as u32;
        let ledger_lid = verified.module().cold_schemas[0].layout_id;
        let ledger_sz = verified.module().layouts[ledger_lid as usize].size as usize;

        let mut vm0 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let mut vm1 = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let eng1 = CraneliftJitEngine::compile_all_eager(&verified).expect("compile JIT");
        vm1.attach_tier1(Box::new(eng1), ExecutionTier::JitEager);

        let check_aot = aot_sample_every > 0 && p_idx % aot_sample_every == 0;
        let mut vm_aot = if check_aot {
            let jaot = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).expect("compile AOT");
            let eng_a = AotEngine::load_verified(&verified, &jbc_bytes, &jaot).expect("load AOT");
            let mut v = Vm::new(verified.clone(), VmConfig::default()).unwrap();
            v.attach_tier1(Box::new(eng_a), ExecutionTier::JitEager);
            Some(v)
        } else {
            None
        };

        let init0 = make_ledger_bytes(3500, 2, true, ledger_sz);
        let h0 = vm0.alloc_cold_state(ledger_lid, Some(&init0)).unwrap();
        let h1 = vm1.alloc_cold_state(ledger_lid, Some(&init0)).unwrap();
        let ha = vm_aot
            .as_mut()
            .map(|v| v.alloc_cold_state(ledger_lid, Some(&init0)).unwrap());

        for v_idx in 0..vecs_per_prog {
            let a = rng.range_i64(-100_000, 100_000);
            let b = rng.range_i64(-100_000, 100_000);
            let c = rng.range_i64(-100_000, 100_000);
            // 20% 向量随机设置紧张的 Fuel 配额，精准对拍安全点扣费与 OutOfFuel 位置
            let fuel = if v_idx % 5 == 0 {
                Some(5 + (rng.next_u64() % 180))
            } else {
                None
            };
            // 定期刷新冷态数据（px / qty / flag）
            if v_idx % 20 == 0 {
                let lb = make_ledger_bytes(
                    rng.range_i64(100, 5000),
                    rng.range_i64(1, 50),
                    rng.range_usize(2) == 0,
                    ledger_sz,
                );
                vm0.write_cold_bytes(&h0, &lb).unwrap();
                vm1.write_cold_bytes(&h1, &lb).unwrap();
                if let (Some(va), Some(ref cha)) = (vm_aot.as_mut(), &ha) {
                    va.write_cold_bytes(cha, &lb).unwrap();
                }
            }

            vm0.reset_fuel(fuel);
            vm1.reset_fuel(fuel);
            let r0 = vm0.call(
                fn_id,
                &[
                    VmArg::Val(HostVal::I64(a)),
                    VmArg::Val(HostVal::I64(b)),
                    VmArg::Val(HostVal::I64(c)),
                    VmArg::ColdView(&h0),
                ],
                &mut host0,
            );
            let r1 = vm1.call(
                fn_id,
                &[
                    VmArg::Val(HostVal::I64(a)),
                    VmArg::Val(HostVal::I64(b)),
                    VmArg::Val(HostVal::I64(c)),
                    VmArg::ColdView(&h1),
                ],
                &mut host1,
            );
            assert_outcome_exact_eq(
                &format!("p={p_idx} v={v_idx} fuel={fuel:?} args=({a},{b},{c})"),
                &r0,
                &r1,
            );

            if let (Some(va), Some(ref cha)) = (vm_aot.as_mut(), &ha) {
                if v_idx < 10 {
                    va.reset_fuel(fuel);
                    let ra = va.call(
                        fn_id,
                        &[
                            VmArg::Val(HostVal::I64(a)),
                            VmArg::Val(HostVal::I64(b)),
                            VmArg::Val(HostVal::I64(c)),
                            VmArg::ColdView(cha),
                        ],
                        &mut host_a,
                    );
                    assert_outcome_exact_eq(
                        &format!("AOT p={p_idx} v={v_idx} fuel={fuel:?}"),
                        &r0,
                        &ra,
                    );
                }
            }

            total_rounds += 1;
        }
    }
    total_rounds
}

struct SimpleAsyncHost(VecDeque<AsyncEffectOutcome>);
impl jian_vm::vm::HostHandler for SimpleAsyncHost {
    fn call_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        let base = match args.first() {
            Some(HostVal::I64(x)) => *x,
            _ => 0,
        };
        Ok(HostVal::I64(base.wrapping_add(7)))
    }
}
impl AsyncHost for SimpleAsyncHost {
    fn call_async_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        _args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        Ok(self
            .0
            .pop_front()
            .unwrap_or(AsyncEffectOutcome::Ready(HostVal::I64(11))))
    }
}

#[test]
fn t6_01_ten_thousand_rounds_default_ci_differential() {
    // 12 个覆盖全 20 类语句节点的随机合法程序 × 834 组随机输入/燃料/冷态向量 = 10,008 轮 + 1,500 轮低层 .jbc 极端字节码边界三端对拍
    let rounds = run_differential_campaign(0x5EED_3A01_u64, 12, 834, 4);
    assert!(rounds >= 10_000);
    let low_rounds = run_low_level_jbc_differential(0x5EED_3A02_u64, 1_500);
    assert_eq!(low_rounds, 1_500);

    // 附带验证随机 async + with + fuel 协程差分（200 轮）
    let async_src = r#"
effect Ch {
    async fn recv(x: I64) -> I64;
    fn bump(x: I64) -> I64;
}
async fn worker(seed: I64) -> I64 uses [Ch] {
    let r: I64 = with Ch {
        async fn recv(x: I64) -> I64 {
            let v: I64 = await Ch.recv(x + 1);
            return v + 3;
        }
        fn bump(x: I64) -> I64 { return x * 2 + 1; }
    } in {
        let a: I64 = await Ch.recv(seed);
        let mut s: I64 = a;
        for i in 0..4 { s = s + Ch.bump(i + seed % 5); }
        let b: I64 = await Ch.recv(s);
        s + b
    };
    return r + Ch.bump(seed);
}
"#;
    let (bytes, _) = compile_to_jbc("l2_async.jian", async_src).unwrap();
    let ver = verify_jbc_bytes("l2_async.jbc", &bytes).unwrap();
    let mut rng = SplitMix64::new(0xA51C_CAFE);
    for r in 0..200 {
        let seed = rng.range_i64(-500, 500);
        let fuel = if r % 2 == 0 {
            Some(5 + (rng.next_u64() % 110))
        } else {
            None
        };
        let cfg = VmConfig {
            fuel_limit: fuel,
            ..VmConfig::default()
        };
        let mut vm0 = Vm::new(ver.clone(), cfg.clone()).unwrap();
        let mut vm1 = Vm::new(ver.clone(), cfg).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut h0 = SimpleAsyncHost(VecDeque::from([
            AsyncEffectOutcome::Pending(1),
            AsyncEffectOutcome::Pending(2),
        ]));
        let mut h1 = SimpleAsyncHost(VecDeque::from([
            AsyncEffectOutcome::Pending(1),
            AsyncEffectOutcome::Pending(2),
        ]));
        let mut s0 = vm0.spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(seed))], &mut h0);
        let mut s1 = vm1.spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(seed))], &mut h1);
        loop {
            match (s0, s1) {
                (Ok(CoroStep::Ready(v0)), Ok(CoroStep::Ready(v1))) => {
                    assert_eq!(v0, v1);
                    break;
                }
                (
                    Ok(CoroStep::Pending {
                        coro: c0,
                        wait_token: t0,
                    }),
                    Ok(CoroStep::Pending {
                        coro: c1,
                        wait_token: t1,
                    }),
                ) => {
                    assert_eq!(t0, t1);
                    let rv = HostVal::I64(rng.range_i64(-50, 50));
                    s0 = vm0.resume_coro(c0, Ok(rv.clone()), &mut h0);
                    s1 = vm1.resume_coro(c1, Ok(rv), &mut h1);
                }
                (Err(e0), Err(e1)) => {
                    assert_outcome_exact_eq("l2 async coro", &Err(e0), &Err(e1));
                    break;
                }
                (o0, o1) => panic!("l2 async divergence: t0={o0:?} t1={o1:?}"),
            }
        }
    }
}

/// 低层合法 `.jbc` 字节码边界指令序列差分器（规格书 §8.1 + 闭环 Major-03）：
/// 专门压测高层安全随机程序难以触及的 128 位 `MulPriceQty`/`MulFixedBps` 宽乘与正负溢出边界、
/// 条件常量控制流、`LoopIncLtI64`/`U64` 极值与随机 Fuel 切分（Tier-0 vs Tier-1 JIT vs AOT）。
fn run_low_level_jbc_differential(seed: u64, rounds: usize) -> usize {
    let f_pq_bps_chain = JbcFunc {
        name: "low_fixed_extremes".to_string(),
        file: "l2_low.jbc".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 3,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        reg_types: vec![RegTy::I64, RegTy::I64, RegTy::I64, RegTy::I64, RegTy::I64],
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_rrr(Opcode::MulPriceQty, 0, 3, 0, 1),
            enc_rrr(Opcode::MulFixedBps, 0, 4, 3, 2),
            enc_rrr(Opcode::Ret, 0, 0, 4, 0),
        ],
        line_table: vec![(0, 1)],
    };
    let f_cond_const_div = JbcFunc {
        name: "low_cond_const_div".to_string(),
        file: "l2_low.jbc".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 3,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        reg_types: vec![
            RegTy::Bool,
            RegTy::I64,
            RegTy::I64,
            RegTy::I64,
            RegTy::I64,
        ],
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_br(Opcode::BrIfFalse, 1, 0, 0),
            enc_ri(Opcode::ConstI32Sign, 0, 3, 7),
            enc_rrr(Opcode::DivI64, 0, 4, 1, 3),
            enc_rrr(Opcode::AddI64, 0, 4, 4, 2),
            enc_rrr(Opcode::Ret, 0, 0, 4, 0),
        ],
        line_table: vec![(0, 2)],
    };
    let f_loop_i64 = JbcFunc {
        name: "low_loop_i64".to_string(),
        file: "l2_low.jbc".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 2,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        reg_types: vec![RegTy::I64, RegTy::I64, RegTy::I64],
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 2, 1),
            enc_br(Opcode::LoopIncLtI64, -2, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: vec![(0, 3)],
    };

    let m = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: jian_vm::layout::compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        layouts: Vec::new(),
        cold_schemas: Vec::new(),
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        jump_tables: Vec::new(),
        functions: vec![f_pq_bps_chain, f_cond_const_div, f_loop_i64],
    };
    let bytes = encode_jbc(&m).expect("encode low-level jbc");
    let ver = verify_jbc_bytes("l2_low.jbc", &bytes).expect("verify low-level jbc");

    let mut vm0 = Vm::new(ver.clone(), VmConfig::default()).unwrap();
    let mut vm1 = Vm::new(ver.clone(), VmConfig::default()).unwrap();
    let eng1 = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
    vm1.attach_tier1(Box::new(eng1), ExecutionTier::JitEager);
    let jaot = AotCompiler::compile_module_to_jaot(&ver, &bytes).unwrap();
    let eng_a = AotEngine::load_verified(&ver, &bytes, &jaot).unwrap();
    let mut vma = Vm::new(ver.clone(), VmConfig::default()).unwrap();
    vma.attach_tier1(Box::new(eng_a), ExecutionTier::JitEager);

    let extremes_i64: &[i64] = &[
        i64::MIN,
        i64::MIN + 1,
        -1_000_000_000_000_000,
        -100_000_000,
        -10_000,
        -9_999,
        -7,
        -1,
        0,
        1,
        3,
        5,
        7,
        9_999,
        10_000,
        10_001,
        100_000_000,
        100_000_001,
        1_000_000_000_000_000,
        i64::MAX - 1,
        i64::MAX,
    ];
    let mut rng = SplitMix64::new(seed);
    let mut h0 = CaptureHost::new();
    let mut h1 = CaptureHost::new();
    let mut ha = CaptureHost::new();

    for r in 0..rounds {
        let mode = r % 3;
        let fuel = if r % 4 == 0 {
            Some(1 + (rng.next_u64() % 12))
        } else {
            None
        };
        vm0.reset_fuel(fuel);
        vm1.reset_fuel(fuel);
        vma.reset_fuel(fuel);
        let (fid, raw_args): (u32, Vec<u64>) = match mode {
            0 => {
                let a = if r % 2 == 0 {
                    extremes_i64[rng.range_usize(extremes_i64.len())]
                } else {
                    rng.next_u64() as i64
                };
                let b = if r % 2 == 0 {
                    extremes_i64[rng.range_usize(extremes_i64.len())]
                } else {
                    rng.next_u64() as i64
                };
                let c = extremes_i64[rng.range_usize(extremes_i64.len())];
                (0, vec![a as u64, b as u64, c as u64])
            }
            1 => {
                let cond = rng.next_u64() & 1;
                let x = extremes_i64[rng.range_usize(extremes_i64.len())];
                let y = extremes_i64[rng.range_usize(extremes_i64.len())];
                (1, vec![cond, x as u64, y as u64])
            }
            _ => {
                let base = extremes_i64[rng.range_usize(extremes_i64.len())];
                let delta = rng.range_i64(-2, 6);
                let bound = base.saturating_add(delta);
                (2, vec![base as u64, bound as u64])
            }
        };
        let r0 = vm0.call_raw(fid, &raw_args, &mut h0);
        let r1 = vm1.call_raw(fid, &raw_args, &mut h1);
        let ra = vma.call_raw(fid, &raw_args, &mut ha);
        let check_raw = |tag: &str,
                         a: &Result<jian_vm::vm::RawRet, VmTrapError>,
                         b: &Result<jian_vm::vm::RawRet, VmTrapError>| match (a, b) {
            (Ok(x), Ok(y)) => assert_eq!(x, y, "{tag} round={r} fid={fid} args={raw_args:?}"),
            (Err(e0), Err(e1)) => {
                assert_eq!(e0.trap, e1.trap, "{tag} trap mismatch round={r}");
                assert_eq!(e0.backtrace, e1.backtrace, "{tag} bt mismatch round={r}");
            }
            _ => panic!("{tag} outcome mismatch round={r}: {a:?} vs {b:?}"),
        };
        check_raw("low-jbc JIT", &r0, &r1);
        check_raw("low-jbc AOT", &r0, &ra);
    }
    rounds
}

#[test]
fn t6_02_auto_reducer_synthetic_oracle_self_test() {
    // 构造 30 条语句的复杂程序，其中第 9 条与第 23 条组合触发人工合成偏差预言机
    let mut rng = SplitMix64::new(0xD00D_F00D);
    let mut prog = generate_program(&mut rng, 30, false);
    prog.inputs = [9876, -5432, 1234];
    prog.stmts[9] = GenStmt::DenseMatch { dst: 1, sel_var: 0 };
    prog.stmts[23] = GenStmt::FixedSettlement {
        dst: 1,
        px_base: 1200,
        qty_base: 5,
        bps: 25,
    };

    // 合成偏差预言机：仅当程序同时包含 DenseMatch(dst=1) 与 FixedSettlement(dst=1) 且按顺序出现时复现
    let oracle = |p: &GenProgram| -> bool {
        let mut saw_match = false;
        for st in &p.stmts {
            if matches!(st, GenStmt::DenseMatch { dst: 1, .. }) {
                saw_match = true;
            } else if saw_match && matches!(st, GenStmt::FixedSettlement { dst: 1, .. }) {
                return true;
            }
        }
        false
    };

    let minimal = reduce_mismatch(&prog, oracle);
    assert!(
        minimal.stmts.len() <= 4,
        "expected ddmin to reduce 30 statements to <= 4, got {}:\n{:?}",
        minimal.stmts.len(),
        minimal.stmts
    );
    assert_eq!(minimal.stmts.len(), 2, "expected exact 1-minimal 2 statements");
    assert_eq!(minimal.inputs, [0, 0, 0], "expected inputs shrunk to 0");
    assert_eq!(
        minimal.stmts[1],
        GenStmt::FixedSettlement {
            dst: 1,
            px_base: 1,
            qty_base: 1,
            bps: 0,
        },
        "expected ddmin Phase 2 to shrink statement constants to minimal floor"
    );
    assert!(oracle(&minimal), "minimal program must still trigger oracle");

    // 验证缩减后的 `.jian` 源码仍然 100% 合法可编译并通过 `.jbc` 校验
    let src = minimal.render_source();
    let (bytes, _) = compile_to_jbc("reduced.jian", &src).expect("reduced source must compile");
    verify_jbc_bytes("reduced.jbc", &bytes).expect("reduced jbc must verify");
}

#[test]
#[ignore = "Release 门禁百万轮差分对拍：使用 cargo test --release -p jian-jit --test step3a_l2_differential -- --ignored --nocapture 运行"]
fn l2_one_million_rounds_tier0_vs_tier1_differential() {
    let t0 = Instant::now();
    // 500 个随机合法程序 × 2,000 组随机输入/燃料/冷态向量 = 1,000,000 轮 + 10,000 轮低层 .jbc 极端字节码边界三端对拍
    let hi_rounds = run_differential_campaign(0x0100_0000_3A01_u64, 500, 2_000, 25);
    let lo_rounds = run_low_level_jbc_differential(0x0100_0000_3A02_u64, 10_000);
    assert_eq!(hi_rounds, 1_000_000);
    assert_eq!(lo_rounds, 10_000);
    println!(
        "[L2 PASS] {} high-level + {} low-level JBC rounds Tier-0 vs Tier-1 (+ AOT) 0 divergences in {:.2}s",
        hi_rounds,
        lo_rounds,
        t0.elapsed().as_secs_f64()
    );
}
