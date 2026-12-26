//! 简律 (Jian) Step 1A 模式匹配完备性/不可达性分析与 `Slice` 活跃度辅助模块。
//!
//! 职责：
//! 1. 基于广义构造器集合与有序闭区间合并算法，提供可判定、零漏报的 `match` 穷尽性校验（`E_MATCH_NON_EXHAUSTIVE`）
//!    与不可达分支告警（`W_MATCH_UNREACHABLE_ARM`），含递归嵌套模式（如 `Option::Some(true/false)`）与空枚举 `Never`；
//! 2. 收集块/语句/循环体中的变量读取集合，支撑 `Slice<T>` 循环回边活跃期延伸冻结分析。

use crate::ast::*;
use crate::types::{EnumVariantDefKind, Ty, TypeTables};
use std::collections::{BTreeMap, HashMap, HashSet};

/// 用于完备性与不可达性分析的规范化抽象模式树（仅保留结构与离散区间信息）。
#[derive(Clone, Debug)]
pub enum NormPat {
    Wild,
    Bool(bool),
    /// 闭区间 `[lo, hi]`（用于整数、定点 raw 值与 `Bps`）。
    Range(i128, i128),
    /// 具名构造器（枚举变体、`Option::Some`/`None`、`Result::Ok`/`Err`、`Struct`）及其子位置模式。
    Ctor(String, Vec<NormPat>),
    Or(Vec<NormPat>),
}

/// 合并有序闭区间集合并判断目标域 `[dom_lo, dom_hi]` 是否已被完全覆盖。
fn intervals_cover_domain(intervals: &[(i128, i128)], dom_lo: i128, dom_hi: i128) -> bool {
    if dom_lo > dom_hi {
        return true;
    }
    let mut clipped: Vec<(i128, i128)> = intervals
        .iter()
        .filter_map(|&(a, b)| {
            if b < dom_lo || a > dom_hi {
                None
            } else {
                Some((a.max(dom_lo), b.min(dom_hi)))
            }
        })
        .collect();
    if clipped.is_empty() {
        return false;
    }
    clipped.sort_unstable();
    let cur_lo = clipped[0].0;
    let mut cur_hi = clipped[0].1;
    if cur_lo > dom_lo {
        return false;
    }
    for (a, b) in clipped.into_iter().skip(1) {
        // 避免 `cur_hi + 1` 在 `i128::MAX` 处溢出
        let contiguous = if cur_hi == i128::MAX {
            true
        } else {
            a <= cur_hi + 1
        };
        if contiguous {
            cur_hi = cur_hi.max(b);
        } else {
            return false;
        }
    }
    cur_lo <= dom_lo && cur_hi >= dom_hi
}

/// 在目标域 `[dom_lo, dom_hi]` 中寻找首个未被 `intervals` 覆盖的区间样本，用于精确诊断提示。
fn first_missing_in_domain(
    intervals: &[(i128, i128)],
    dom_lo: i128,
    dom_hi: i128,
) -> Option<i128> {
    if dom_lo > dom_hi {
        return None;
    }
    let mut clipped: Vec<(i128, i128)> = intervals
        .iter()
        .filter_map(|&(a, b)| {
            if b < dom_lo || a > dom_hi {
                None
            } else {
                Some((a.max(dom_lo), b.min(dom_hi)))
            }
        })
        .collect();
    clipped.sort_unstable();
    let mut cursor = dom_lo;
    for (a, b) in clipped {
        if a > cursor {
            return Some(cursor);
        }
        if b >= cursor {
            if b == dom_hi || b == i128::MAX {
                return None;
            }
            cursor = b + 1;
        }
    }
    if cursor <= dom_hi {
        Some(cursor)
    } else {
        None
    }
}

/// 展开或模式为扁平模式行列表。
fn flatten_or(p: &NormPat) -> Vec<NormPat> {
    match p {
        NormPat::Or(alts) => alts.iter().flat_map(flatten_or).collect(),
        other => vec![other.clone()],
    }
}

/// 构造某类型的全部有限构造器清单（名称 + 各位置子类型），涵盖 `Unit`/`Option`/`Result`/`Struct`/`Enum`/`StateBlock`/`StateMachine`/`Event`/`Error`。
fn finite_ctors(ty: &Ty, tables: TypeTables<'_>) -> Option<Vec<(String, Vec<Ty>)>> {
    match ty {
        Ty::Unit => Some(vec![("()".to_string(), vec![])]),
        Ty::Option(inner) => Some(vec![
            ("Option::None".to_string(), vec![]),
            ("Option::Some".to_string(), vec![(**inner).clone()]),
        ]),
        Ty::Result(ok, err) => Some(vec![
            ("Result::Ok".to_string(), vec![(**ok).clone()]),
            ("Result::Err".to_string(), vec![(**err).clone()]),
        ]),
        Ty::Struct(name) => tables.structs.get(name).map(|sd| {
            vec![(
                name.clone(),
                sd.fields.iter().map(|(_, t)| t.clone()).collect(),
            )]
        }),
        Ty::StateBlock(name) => tables.state_blocks.get(name).map(|sb| {
            vec![(
                name.clone(),
                sb.fields.iter().map(|(_, t)| t.clone()).collect(),
            )]
        }),
        Ty::Enum(name) => tables.enums.get(name).map(|ed| {
            ed.variants
                .iter()
                .map(|v| {
                    let sub_tys = match &v.kind {
                        EnumVariantDefKind::Unit => vec![],
                        EnumVariantDefKind::Tuple(ts) => ts.clone(),
                        EnumVariantDefKind::Struct(fs) => {
                            fs.iter().map(|(_, t)| t.clone()).collect()
                        }
                    };
                    (format!("{name}::{}", v.name), sub_tys)
                })
                .collect()
        }),
        Ty::StateMachine(name) => tables.state_machines.get(name).map(|sm| {
            sm.states
                .iter()
                .map(|(sname, fs, _)| {
                    (
                        format!("{name}::{sname}"),
                        fs.iter().map(|(_, t)| t.clone()).collect(),
                    )
                })
                .collect()
        }),
        Ty::StateMachineEvent(name) => tables.state_machines.get(name).map(|sm| {
            sm.events
                .iter()
                .map(|(ename, fs)| {
                    (
                        format!("{name}::Event::{ename}"),
                        fs.iter().map(|(_, t)| t.clone()).collect(),
                    )
                })
                .collect()
        }),
        Ty::StateMachineError(name) => Some(vec![
            (
                format!("{name}::Error::Denied"),
                vec![Ty::Str, Ty::Str],
            ),
            (
                format!("{name}::Error::TerminalState"),
                vec![Ty::Str],
            ),
            (
                format!("{name}::Error::NoMatchingGuard"),
                vec![Ty::Str, Ty::Str],
            ),
        ]),
        _ => None,
    }
}

fn scalar_domain(ty: &Ty) -> Option<(i128, i128)> {
    match ty {
        Ty::Int { width, range } => Some(range.unwrap_or_else(|| width.bounds_i128())),
        Ty::Fixed { range, .. } => Some(range.unwrap_or((i64::MIN as i128, i64::MAX as i128))),
        Ty::Bps { min, max } => Some((*min as i128, *max as i128)),
        _ => None,
    }
}

/// 核心 Maranget 风格实用性判定：在已覆盖模式矩阵 `matrix` 下，候选行 `row` 是否匹配至少一个尚未覆盖的新值。
///
/// `types` 为各列类型；当 `row` 全为 `Wild` 时即等价于检查 `matrix` 是否尚未覆尽（若返回 `true` 则未覆尽）。
pub fn is_useful(
    matrix: &[Vec<NormPat>],
    row: &[NormPat],
    types: &[Ty],
    tables: TypeTables<'_>,
) -> bool {
    if types.is_empty() {
        return matrix.is_empty();
    }

    let first_ty = &types[0];
    let rest_tys = &types[1..];
    let first_pat = &row[0];
    let rest_row = &row[1..];

    // 1. 展开候选行首列或模式：任一备选有用即整体有用
    if let NormPat::Or(alts) = first_pat {
        let mut expanded_matrix = matrix.to_vec();
        for alt in alts {
            let mut sub_row = vec![alt.clone()];
            sub_row.extend_from_slice(rest_row);
            if is_useful(&expanded_matrix, &sub_row, types, tables) {
                return true;
            }
            expanded_matrix.push(sub_row);
        }
        return false;
    }

    // 展开矩阵首列的或模式
    let mut flat_matrix: Vec<Vec<NormPat>> = Vec::with_capacity(matrix.len());
    for mrow in matrix {
        for alt in flatten_or(&mrow[0]) {
            let mut r = vec![alt];
            r.extend_from_slice(&mrow[1..]);
            flat_matrix.push(r);
        }
    }

    // 2. 布尔类型（2 构造器）
    if matches!(first_ty, Ty::Bool) {
        return match first_pat {
            NormPat::Bool(b) => {
                let spec = specialize_bool(&flat_matrix, *b);
                is_useful(&spec, rest_row, rest_tys, tables)
            }
            NormPat::Wild => {
                for b in [false, true] {
                    let spec = specialize_bool(&flat_matrix, b);
                    if is_useful(&spec, rest_row, rest_tys, tables) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        };
    }

    // 3. 离散有序标量（精确整数 / 定点 / Bps）：按被匹配类型域做区间分割
    if let Some((dom_lo, dom_hi)) = scalar_domain(first_ty) {
        if dom_lo > dom_hi {
            return false;
        }
        let target_interval = match first_pat {
            NormPat::Wild => (dom_lo, dom_hi),
            NormPat::Range(a, b) => {
                if *b < dom_lo || *a > dom_hi || a > b {
                    // 候选区间完全落在合法域之外，不可能匹配任何运行期合法值
                    return false;
                }
                ((*a).max(dom_lo), (*b).min(dom_hi))
            }
            _ => return false,
        };

        // 收集首列所有原子区间端点，将 target_interval 切分为若干互不重叠的基本分段
        let mut points: Vec<i128> = vec![target_interval.0];
        if target_interval.1 < i128::MAX {
            points.push(target_interval.1 + 1);
        }
        for mrow in &flat_matrix {
            if let NormPat::Range(a, b) = mrow[0] {
                if b >= target_interval.0 && a <= target_interval.1 {
                    let ca = a.max(target_interval.0);
                    let cb = b.min(target_interval.1);
                    points.push(ca);
                    if cb < i128::MAX {
                        points.push(cb + 1);
                    }
                }
            }
        }
        points.sort_unstable();
        points.dedup();

        // 对每个基本段 `[seg_lo, seg_hi]` 检验剩余列是否有新值未被覆盖
        for idx in 0..points.len() {
            let seg_lo = points[idx];
            if seg_lo > target_interval.1 {
                break;
            }
            let seg_hi = if idx + 1 < points.len() {
                (points[idx + 1] - 1).min(target_interval.1)
            } else {
                target_interval.1
            };
            if seg_lo > seg_hi {
                continue;
            }
            let spec: Vec<Vec<NormPat>> = flat_matrix
                .iter()
                .filter_map(|mrow| match mrow[0] {
                    NormPat::Wild => Some(mrow[1..].to_vec()),
                    NormPat::Range(a, b) if a <= seg_lo && b >= seg_hi => Some(mrow[1..].to_vec()),
                    _ => None,
                })
                .collect();
            if is_useful(&spec, rest_row, rest_tys, tables) {
                return true;
            }
        }
        return false;
    }

    // 4. 有限代数构造器（Unit / Option / Result / Struct / Enum / StateBlock / StateMachine / Event / Error）
    if let Some(ctors) = finite_ctors(first_ty, tables) {
        if ctors.is_empty() {
            return false;
        }
        return match first_pat {
            NormPat::Ctor(cname, sub_pats) => {
                let Some((_, sub_tys)) = ctors.iter().find(|(n, _)| n == cname) else {
                    return false;
                };
                let spec = specialize_ctor(&flat_matrix, cname, sub_tys.len());
                let mut new_row = sub_pats.clone();
                new_row.extend_from_slice(rest_row);
                let mut new_tys = sub_tys.clone();
                new_tys.extend_from_slice(rest_tys);
                is_useful(&spec, &new_row, &new_tys, tables)
            }
            NormPat::Wild => {
                for (cname, sub_tys) in &ctors {
                    let spec = specialize_ctor(&flat_matrix, cname, sub_tys.len());
                    let mut new_row = vec![NormPat::Wild; sub_tys.len()];
                    new_row.extend_from_slice(rest_row);
                    let mut new_tys = sub_tys.clone();
                    new_tys.extend_from_slice(rest_tys);
                    if is_useful(&spec, &new_row, &new_tys, tables) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        };
    }

    // 5. 开放域类型（Str / Array / FixedStr / RingBuf / Slice / StateView）：仅 Wild 覆尽
    let default_mat: Vec<Vec<NormPat>> = flat_matrix
        .iter()
        .filter_map(|mrow| match mrow[0] {
            NormPat::Wild => Some(mrow[1..].to_vec()),
            _ => None,
        })
        .collect();
    is_useful(&default_mat, rest_row, rest_tys, tables)
}

fn specialize_bool(matrix: &[Vec<NormPat>], val: bool) -> Vec<Vec<NormPat>> {
    matrix
        .iter()
        .filter_map(|mrow| match mrow[0] {
            NormPat::Bool(b) if b == val => Some(mrow[1..].to_vec()),
            NormPat::Wild => Some(mrow[1..].to_vec()),
            _ => None,
        })
        .collect()
}

fn specialize_ctor(matrix: &[Vec<NormPat>], cname: &str, arity: usize) -> Vec<Vec<NormPat>> {
    matrix
        .iter()
        .filter_map(|mrow| match &mrow[0] {
            NormPat::Ctor(n, sub) if n == cname => {
                let mut r = sub.clone();
                r.extend_from_slice(&mrow[1..]);
                Some(r)
            }
            NormPat::Wild => {
                let mut r = vec![NormPat::Wild; arity];
                r.extend_from_slice(&mrow[1..]);
                Some(r)
            }
            _ => None,
        })
        .collect()
}

/// 构造一个可读的缺失模式示例字符串（用于 `E_MATCH_NON_EXHAUSTIVE` 精准诊断）。
pub fn witness_missing(
    matrix: &[Vec<NormPat>],
    ty: &Ty,
    tables: TypeTables<'_>,
) -> String {
    let mut flat: Vec<Vec<NormPat>> = Vec::new();
    for mrow in matrix {
        for alt in flatten_or(&mrow[0]) {
            flat.push(vec![alt]);
        }
    }
    if matches!(ty, Ty::Bool) {
        for b in [false, true] {
            let spec = specialize_bool(&flat, b);
            if spec.is_empty() {
                return b.to_string();
            }
        }
    }
    if let Some((lo, hi)) = scalar_domain(ty) {
        let mut intervals = Vec::new();
        for r in &flat {
            match r[0] {
                NormPat::Wild => intervals.push((lo, hi)),
                NormPat::Range(a, b) => intervals.push((a, b)),
                _ => {}
            }
        }
        if !intervals_cover_domain(&intervals, lo, hi) {
            if let Some(m) = first_missing_in_domain(&intervals, lo, hi) {
                return m.to_string();
            }
        }
    }
    if let Some(ctors) = finite_ctors(ty, tables) {
        for (cname, sub_tys) in &ctors {
            let spec = specialize_ctor(&flat, cname, sub_tys.len());
            let wild_row = vec![NormPat::Wild; sub_tys.len()];
            if is_useful(&spec, &wild_row, sub_tys, tables) {
                if sub_tys.is_empty() {
                    return cname.clone();
                }
                if sub_tys.len() == 1 {
                    let sub_w = witness_missing(&spec, &sub_tys[0], tables);
                    return format!("{cname}({sub_w})");
                }
                return format!("{cname}(...)");
            }
        }
    }
    "_".to_string()
}

/// 辅助函数：收集单个模式中的绑定集合及类型（检测重复绑定与或模式绑定一致性）。
pub fn bindings_signature(binds: &BTreeMap<String, Ty>) -> Vec<(String, Ty)> {
    binds.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

// ============================================================================
// Slice 活跃度分析：按绑定 VarId（支持块内同名遮蔽隔离）收集被读取的变量 ID 集合
// ============================================================================

/// 在当前作用域可见映射 `visible: name -> VarId` 下，收集语句序列（及可选块尾表达式）中所有引用外层变量的 `VarId`
/// （自动屏蔽内层新 `let`/`for`/`match` 同名遮蔽）。
pub fn collect_read_var_ids_in_stmts_and_tail(
    stmts: &[Stmt],
    tail: Option<&Expr>,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_stmts_and_tail_impl::<false>(stmts, tail, visible, out);
}

/// 收集语句序列中所有引用外层变量的 `VarId`（含对裸外层变量及其字段/下标赋值左值根），
/// 专供 `with` 处理器方法捕获审计，完整覆盖 `else if` 链、表达式内嵌块、`match` 模式遮蔽与嵌套 `with`。
pub fn collect_outer_var_refs_incl_assigns_in_stmts(
    stmts: &[Stmt],
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_stmts_and_tail_impl::<true>(stmts, None, visible, out);
}

fn collect_var_ids_in_stmts_and_tail_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    stmts: &[Stmt],
    tail: Option<&Expr>,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    let mut cur = visible.clone();
    for s in stmts {
        collect_var_ids_in_stmt_impl::<INCLUDE_ASSIGN_ROOTS>(s, &mut cur, out);
    }
    if let Some(t) = tail {
        collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(t, &cur, out);
    }
}

pub fn collect_read_var_ids_in_stmts(
    stmts: &[Stmt],
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_read_var_ids_in_stmts_and_tail(stmts, None, visible, out);
}

pub fn collect_read_var_ids_in_match_arms(
    arms: &[MatchArm],
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    for arm in arms {
        let mut arm_vis = visible.clone();
        for p in &arm.patterns {
            remove_pattern_bindings(p, &mut arm_vis);
        }
        collect_read_var_ids_in_expr(&arm.body, &arm_vis, out);
    }
}

pub fn collect_read_var_ids_in_if_branches(
    node: &IfNode,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_read_var_ids_in_block(&node.then_block, visible, out);
    if let Some(ref eb) = node.else_branch {
        match eb.as_ref() {
            ElseBranch::Block(b) => collect_read_var_ids_in_block(b, visible, out),
            ElseBranch::ElseIf(inner) => collect_read_var_ids_in_if(inner, visible, out),
        }
    }
}

pub fn collect_read_var_ids_in_block(
    block: &Block,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_block_impl::<false>(block, visible, out);
}

fn collect_var_ids_in_block_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    block: &Block,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    let mut cur = visible.clone();
    for s in &block.stmts {
        collect_var_ids_in_stmt_impl::<INCLUDE_ASSIGN_ROOTS>(s, &mut cur, out);
    }
    if let Some(ref tail) = block.tail {
        collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(tail, &cur, out);
    }
}

pub fn collect_read_var_ids_in_stmt(
    stmt: &Stmt,
    visible: &mut HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_stmt_impl::<false>(stmt, visible, out);
}

fn collect_var_ids_in_stmt_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    stmt: &Stmt,
    visible: &mut HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    match stmt {
        Stmt::Let { name, value, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(value, visible, out);
            // 内层同名 `let` 遮蔽后续语句对该名字的外层绑定引用
            if let Some(n) = name {
                visible.remove(n);
            }
        }
        Stmt::Assign { target, value, .. } => {
            collect_var_ids_in_assign_target_impl::<INCLUDE_ASSIGN_ROOTS>(target, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(value, visible, out);
        }
        Stmt::If(node) => collect_var_ids_in_if_impl::<INCLUDE_ASSIGN_ROOTS>(node, visible, out),
        Stmt::Match {
            scrutinee, arms, ..
        } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(scrutinee, visible, out);
            for arm in arms {
                let mut arm_vis = visible.clone();
                for p in &arm.patterns {
                    remove_pattern_bindings(p, &mut arm_vis);
                }
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(&arm.body, &arm_vis, out);
            }
        }
        Stmt::ForRange {
            var,
            start,
            end,
            body,
            ..
        } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(start, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(end, visible, out);
            let mut loop_vis = visible.clone();
            if let Some(v) = var {
                loop_vis.remove(v);
            }
            collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(body, &loop_vis, out);
        }
        Stmt::ForIter {
            var, iter, body, ..
        } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(iter, visible, out);
            let mut loop_vis = visible.clone();
            if let Some(v) = var {
                loop_vis.remove(v);
            }
            collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(body, &loop_vis, out);
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => {}
        Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(value, visible, out)
        }
    }
}

fn remove_pattern_bindings(pat: &Pattern, visible: &mut HashMap<String, usize>) {
    match &pat.kind {
        PatternKind::Binding(n) => {
            visible.remove(n);
        }
        PatternKind::VariantTuple { pats, .. } => {
            for p in pats {
                remove_pattern_bindings(p, visible);
            }
        }
        PatternKind::VariantStruct { fields, .. } | PatternKind::Struct { fields, .. } => {
            for (_, p, _) in fields {
                remove_pattern_bindings(p, visible);
            }
        }
        _ => {}
    }
}

pub fn collect_read_var_ids_in_assign_target_indices(
    target: &Expr,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_assign_target_impl::<false>(target, visible, out);
}

fn collect_var_ids_in_assign_target_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    target: &Expr,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    match &target.kind {
        ExprKind::Ident(n) if INCLUDE_ASSIGN_ROOTS => {
            if let Some(&vid) = visible.get(n) {
                out.insert(vid);
            }
        }
        ExprKind::FieldAccess { base, .. } => {
            collect_var_ids_in_assign_target_impl::<INCLUDE_ASSIGN_ROOTS>(base, visible, out)
        }
        ExprKind::Index { base, index } => {
            collect_var_ids_in_assign_target_impl::<INCLUDE_ASSIGN_ROOTS>(base, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(index, visible, out);
        }
        _ => {}
    }
}

fn collect_read_var_ids_in_if(
    node: &IfNode,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_if_impl::<false>(node, visible, out);
}

fn collect_var_ids_in_if_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    node: &IfNode,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(&node.cond, visible, out);
    collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(&node.then_block, visible, out);
    if let Some(ref eb) = node.else_branch {
        match eb.as_ref() {
            ElseBranch::Block(b) => {
                collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(b, visible, out)
            }
            ElseBranch::ElseIf(inner) => {
                collect_var_ids_in_if_impl::<INCLUDE_ASSIGN_ROOTS>(inner, visible, out)
            }
        }
    }
}

pub fn collect_read_var_ids_in_expr(
    expr: &Expr,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    collect_var_ids_in_expr_impl::<false>(expr, visible, out);
}

fn collect_var_ids_in_expr_impl<const INCLUDE_ASSIGN_ROOTS: bool>(
    expr: &Expr,
    visible: &HashMap<String, usize>,
    out: &mut HashSet<usize>,
) {
    match &expr.kind {
        ExprKind::Ident(name) => {
            if let Some(&vid) = visible.get(name) {
                out.insert(vid);
            }
        }
        ExprKind::FieldAccess { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Try { expr: base } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(base, visible, out);
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(receiver, visible, out);
            for a in args {
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(a, visible, out);
            }
        }
        ExprKind::Index { base, index } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(base, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(index, visible, out);
        }
        ExprKind::FnCall { args, .. } | ExprKind::PathCall { args, .. } => {
            for a in args {
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(a, visible, out);
            }
        }
        ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
            for (_, e, _) in fields {
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(e, visible, out);
            }
        }
        ExprKind::ArrayLit { elems } => {
            for e in elems {
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(e, visible, out);
            }
        }
        ExprKind::ArrayRepeat { init, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(init, visible, out)
        }
        ExprKind::Binary { left, right, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(left, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(right, visible, out);
        }
        ExprKind::If(node) => collect_var_ids_in_if_impl::<INCLUDE_ASSIGN_ROOTS>(node, visible, out),
        ExprKind::Match { scrutinee, arms } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(scrutinee, visible, out);
            for arm in arms {
                let mut arm_vis = visible.clone();
                for p in &arm.patterns {
                    remove_pattern_bindings(p, &mut arm_vis);
                }
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(&arm.body, &arm_vis, out);
            }
        }
        ExprKind::Block(b) => {
            collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(b, visible, out)
        }
        ExprKind::Await { call } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(call, visible, out)
        }
        ExprKind::With(w) => {
            for m in &w.methods {
                let mut m_vis = visible.clone();
                for p in &m.params {
                    m_vis.remove(&p.name);
                }
                collect_var_ids_in_stmts_and_tail_impl::<INCLUDE_ASSIGN_ROOTS>(
                    &m.body, None, &m_vis, out,
                );
            }
            collect_var_ids_in_block_impl::<INCLUDE_ASSIGN_ROOTS>(&w.body, visible, out);
        }
        ExprKind::Range { start, end, .. } => {
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(start, visible, out);
            collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(end, visible, out);
        }
        ExprKind::EmbedBytes { args }
        | ExprKind::EmbedStr { args }
        | ExprKind::Format { args } => {
            for a in args {
                collect_var_ids_in_expr_impl::<INCLUDE_ASSIGN_ROOTS>(a, visible, out);
            }
        }
        ExprKind::UnitLit
        | ExprKind::IntLit { .. }
        | ExprKind::DecLit { .. }
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::SelfVal
        | ExprKind::StateField { .. }
        | ExprKind::EventField { .. }
        | ExprKind::PathValue { .. } => {}
    }
}

/// 线性单趟预扫描循环体：收集所有对外层可变 `Slice` 绑定执行重赋值的源外层变量 `VarId`（含通过块内局部 `let` 或 `match` 解构中转的别名），
/// 支撑 `for` 循环回边活跃期延伸冻结分析。
pub fn collect_outer_slice_rebind_sources_in_block(
    block: &Block,
    outer_visible: &HashMap<String, usize>,
    outer_slice_vids: &HashSet<usize>,
) -> HashMap<usize, HashSet<usize>> {
    let mut rebinds: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut vis = outer_visible.clone();
    let mut locals: HashMap<String, HashSet<usize>> = HashMap::new();
    for s in &block.stmts {
        scan_rebind_stmt(s, &mut vis, &mut locals, outer_slice_vids, &mut rebinds);
    }
    if let Some(ref t) = block.tail {
        let mut sink = HashSet::new();
        scan_rebind_expr(t, &vis, &locals, outer_slice_vids, &mut rebinds, &mut sink);
    }
    rebinds
}

fn bind_pattern_sources(
    pat: &Pattern,
    scrut_srcs: &HashSet<usize>,
    visible: &mut HashMap<String, usize>,
    locals: &mut HashMap<String, HashSet<usize>>,
) {
    match &pat.kind {
        PatternKind::Binding(n) => {
            visible.remove(n);
            locals.insert(n.clone(), scrut_srcs.clone());
        }
        PatternKind::VariantTuple { pats, .. } => {
            for p in pats {
                bind_pattern_sources(p, scrut_srcs, visible, locals);
            }
        }
        PatternKind::VariantStruct { fields, .. } | PatternKind::Struct { fields, .. } => {
            for (_, p, _) in fields {
                bind_pattern_sources(p, scrut_srcs, visible, locals);
            }
        }
        _ => {}
    }
}

fn scan_rebind_block(
    block: &Block,
    visible: &HashMap<String, usize>,
    locals: &HashMap<String, HashSet<usize>>,
    outer_slice_vids: &HashSet<usize>,
    rebinds: &mut HashMap<usize, HashSet<usize>>,
    out_sources: &mut HashSet<usize>,
) {
    let mut cur_vis = visible.clone();
    let mut cur_locals = locals.clone();
    for s in &block.stmts {
        scan_rebind_stmt(s, &mut cur_vis, &mut cur_locals, outer_slice_vids, rebinds);
    }
    if let Some(ref tail) = block.tail {
        scan_rebind_expr(
            tail,
            &cur_vis,
            &cur_locals,
            outer_slice_vids,
            rebinds,
            out_sources,
        );
    }
}

fn scan_rebind_if(
    node: &IfNode,
    visible: &HashMap<String, usize>,
    locals: &HashMap<String, HashSet<usize>>,
    outer_slice_vids: &HashSet<usize>,
    rebinds: &mut HashMap<usize, HashSet<usize>>,
    out_sources: &mut HashSet<usize>,
) {
    let mut cond_sink = HashSet::new();
    scan_rebind_expr(
        &node.cond,
        visible,
        locals,
        outer_slice_vids,
        rebinds,
        &mut cond_sink,
    );
    scan_rebind_block(
        &node.then_block,
        visible,
        locals,
        outer_slice_vids,
        rebinds,
        out_sources,
    );
    if let Some(ref eb) = node.else_branch {
        match eb.as_ref() {
            ElseBranch::Block(b) => {
                scan_rebind_block(b, visible, locals, outer_slice_vids, rebinds, out_sources);
            }
            ElseBranch::ElseIf(inner) => {
                scan_rebind_if(inner, visible, locals, outer_slice_vids, rebinds, out_sources);
            }
        }
    }
}

fn scan_rebind_assign_indices(
    target: &Expr,
    visible: &HashMap<String, usize>,
    locals: &HashMap<String, HashSet<usize>>,
    outer_slice_vids: &HashSet<usize>,
    rebinds: &mut HashMap<usize, HashSet<usize>>,
) {
    match &target.kind {
        ExprKind::FieldAccess { base, .. } => {
            scan_rebind_assign_indices(base, visible, locals, outer_slice_vids, rebinds);
        }
        ExprKind::Index { base, index } => {
            scan_rebind_assign_indices(base, visible, locals, outer_slice_vids, rebinds);
            let mut sink = HashSet::new();
            scan_rebind_expr(index, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        _ => {}
    }
}

fn scan_rebind_stmt(
    stmt: &Stmt,
    visible: &mut HashMap<String, usize>,
    locals: &mut HashMap<String, HashSet<usize>>,
    outer_slice_vids: &HashSet<usize>,
    rebinds: &mut HashMap<usize, HashSet<usize>>,
) {
    match stmt {
        Stmt::Let { name, value, .. } => {
            let mut srcs = HashSet::new();
            scan_rebind_expr(value, visible, locals, outer_slice_vids, rebinds, &mut srcs);
            if let Some(n) = name {
                visible.remove(n);
                locals.insert(n.clone(), srcs);
            }
        }
        Stmt::Assign { target, value, .. } => {
            scan_rebind_assign_indices(target, visible, locals, outer_slice_vids, rebinds);
            let mut val_srcs = HashSet::new();
            scan_rebind_expr(
                value,
                visible,
                locals,
                outer_slice_vids,
                rebinds,
                &mut val_srcs,
            );
            if let ExprKind::Ident(name) = &target.kind {
                if let Some(&outer_vid) = visible.get(name) {
                    if outer_slice_vids.contains(&outer_vid) {
                        rebinds.entry(outer_vid).or_default().extend(val_srcs);
                    }
                } else if let Some(local_srcs) = locals.get_mut(name) {
                    local_srcs.extend(val_srcs);
                }
            }
        }
        Stmt::If(node) => {
            let mut sink = HashSet::new();
            scan_rebind_if(node, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        Stmt::Match {
            scrutinee, arms, ..
        } => {
            let mut scrut_srcs = HashSet::new();
            scan_rebind_expr(
                scrutinee,
                visible,
                locals,
                outer_slice_vids,
                rebinds,
                &mut scrut_srcs,
            );
            for arm in arms {
                let mut arm_vis = visible.clone();
                let mut arm_locals = locals.clone();
                for p in &arm.patterns {
                    bind_pattern_sources(p, &scrut_srcs, &mut arm_vis, &mut arm_locals);
                }
                let mut sink = HashSet::new();
                scan_rebind_expr(
                    &arm.body,
                    &arm_vis,
                    &arm_locals,
                    outer_slice_vids,
                    rebinds,
                    &mut sink,
                );
            }
        }
        Stmt::ForRange {
            var,
            start,
            end,
            body,
            ..
        } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(start, visible, locals, outer_slice_vids, rebinds, &mut sink);
            scan_rebind_expr(end, visible, locals, outer_slice_vids, rebinds, &mut sink);
            let mut loop_vis = visible.clone();
            let mut loop_locals = locals.clone();
            if let Some(v) = var {
                loop_vis.remove(v);
                loop_locals.remove(v);
            }
            scan_rebind_block(
                body,
                &loop_vis,
                &loop_locals,
                outer_slice_vids,
                rebinds,
                &mut sink,
            );
        }
        Stmt::ForIter {
            var, iter, body, ..
        } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(iter, visible, locals, outer_slice_vids, rebinds, &mut sink);
            let mut loop_vis = visible.clone();
            let mut loop_locals = locals.clone();
            if let Some(v) = var {
                loop_vis.remove(v);
                loop_locals.remove(v);
            }
            scan_rebind_block(
                body,
                &loop_vis,
                &loop_locals,
                outer_slice_vids,
                rebinds,
                &mut sink,
            );
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => {}
        Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(value, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
    }
}

fn scan_rebind_expr(
    expr: &Expr,
    visible: &HashMap<String, usize>,
    locals: &HashMap<String, HashSet<usize>>,
    outer_slice_vids: &HashSet<usize>,
    rebinds: &mut HashMap<usize, HashSet<usize>>,
    out_sources: &mut HashSet<usize>,
) {
    match &expr.kind {
        ExprKind::Ident(name) => {
            if let Some(&vid) = visible.get(name) {
                out_sources.insert(vid);
            } else if let Some(srcs) = locals.get(name) {
                out_sources.extend(srcs.iter().copied());
            }
        }
        ExprKind::FieldAccess { base, .. } | ExprKind::Try { expr: base } => {
            scan_rebind_expr(base, visible, locals, outer_slice_vids, rebinds, out_sources);
        }
        ExprKind::Unary { expr: base, .. } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(base, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => match method.as_str() {
            // 仅 `as_slice`/`slice`/`as_view` 从接收者派生非逃逸借用；实参仅为下标偏移量，绝不向上污染借用源
            "as_slice" | "slice" | "as_view" => {
                scan_rebind_expr(
                    receiver,
                    visible,
                    locals,
                    outer_slice_vids,
                    rebinds,
                    out_sources,
                );
                for a in args {
                    let mut sink = HashSet::new();
                    scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, &mut sink);
                }
            }
            // `Option<Slice<T>>::unwrap_or(fallback)` 可能透传接收者或备选实参的切片借用
            "unwrap_or" => {
                scan_rebind_expr(
                    receiver,
                    visible,
                    locals,
                    outer_slice_vids,
                    rebinds,
                    out_sources,
                );
                for a in args {
                    scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, out_sources);
                }
            }
            _ => {
                let mut sink = HashSet::new();
                scan_rebind_expr(
                    receiver,
                    visible,
                    locals,
                    outer_slice_vids,
                    rebinds,
                    &mut sink,
                );
                for a in args {
                    scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, &mut sink);
                }
            }
        },
        ExprKind::Index { base, index } => {
            scan_rebind_expr(base, visible, locals, outer_slice_vids, rebinds, out_sources);
            let mut idx_sink = HashSet::new();
            scan_rebind_expr(index, visible, locals, outer_slice_vids, rebinds, &mut idx_sink);
        }
        ExprKind::PathCall { path, args, .. } => {
            if path.len() == 2
                && matches!(
                    (path[0].as_str(), path[1].as_str()),
                    ("Option", "Some") | ("Result", "Ok")
                )
            {
                for a in args {
                    scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, out_sources);
                }
            } else {
                let mut sink = HashSet::new();
                for a in args {
                    scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, &mut sink);
                }
            }
        }
        ExprKind::FnCall { args, .. } => {
            let mut sink = HashSet::new();
            for a in args {
                scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, &mut sink);
            }
        }
        ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
            let mut sink = HashSet::new();
            for (_, e, _) in fields {
                scan_rebind_expr(e, visible, locals, outer_slice_vids, rebinds, &mut sink);
            }
        }
        ExprKind::ArrayLit { elems } => {
            let mut sink = HashSet::new();
            for e in elems {
                scan_rebind_expr(e, visible, locals, outer_slice_vids, rebinds, &mut sink);
            }
        }
        ExprKind::ArrayRepeat { init, .. } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(init, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        ExprKind::Binary { left, right, .. } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(left, visible, locals, outer_slice_vids, rebinds, &mut sink);
            scan_rebind_expr(right, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        ExprKind::If(node) => {
            scan_rebind_if(node, visible, locals, outer_slice_vids, rebinds, out_sources);
        }
        ExprKind::Match { scrutinee, arms } => {
            let mut scrut_srcs = HashSet::new();
            scan_rebind_expr(
                scrutinee,
                visible,
                locals,
                outer_slice_vids,
                rebinds,
                &mut scrut_srcs,
            );
            for arm in arms {
                let mut arm_vis = visible.clone();
                let mut arm_locals = locals.clone();
                for p in &arm.patterns {
                    bind_pattern_sources(p, &scrut_srcs, &mut arm_vis, &mut arm_locals);
                }
                scan_rebind_expr(
                    &arm.body,
                    &arm_vis,
                    &arm_locals,
                    outer_slice_vids,
                    rebinds,
                    out_sources,
                );
            }
        }
        ExprKind::Block(b) => {
            scan_rebind_block(b, visible, locals, outer_slice_vids, rebinds, out_sources);
        }
        ExprKind::Await { call } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(call, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        ExprKind::With(w) => {
            for m in &w.methods {
                let mut m_vis = visible.clone();
                let mut m_locals = locals.clone();
                for p in &m.params {
                    m_vis.remove(&p.name);
                    m_locals.remove(&p.name);
                }
                for s in &m.body {
                    scan_rebind_stmt(s, &mut m_vis, &mut m_locals, outer_slice_vids, rebinds);
                }
            }
            scan_rebind_block(&w.body, visible, locals, outer_slice_vids, rebinds, out_sources);
        }
        ExprKind::Range { start, end, .. } => {
            let mut sink = HashSet::new();
            scan_rebind_expr(start, visible, locals, outer_slice_vids, rebinds, &mut sink);
            scan_rebind_expr(end, visible, locals, outer_slice_vids, rebinds, &mut sink);
        }
        ExprKind::EmbedBytes { args }
        | ExprKind::EmbedStr { args }
        | ExprKind::Format { args } => {
            for a in args {
                let mut sink = HashSet::new();
                scan_rebind_expr(a, visible, locals, outer_slice_vids, rebinds, &mut sink);
            }
        }
        ExprKind::UnitLit
        | ExprKind::IntLit { .. }
        | ExprKind::DecLit { .. }
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::SelfVal
        | ExprKind::StateField { .. }
        | ExprKind::EventField { .. }
        | ExprKind::PathValue { .. } => {}
    }
}
