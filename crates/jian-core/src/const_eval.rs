//! 简律 (Jian) Step 3B 统一拓扑 DAG `const fn` / `const` 编译期求值沙盒。
//!
//! 严格遵循 `docs/design/step-3b-traits-iterators-derive-const-fmt.md` §6.1（闭环 Critical-03）：
//! - 将 `TypeDefNode(T)`、`WireBytesNode(T::BYTES_LEN)`、`ConstNode(C)`、`ConstFnNode(F)` 纳入同一有向依赖图；
//! - 扫描依赖时完整覆盖类型注解、容量路径 `ConstCap`、精化边界 `ScalarBound`、表达式体与 **`match` 常量模式**；
//! - 执行 Tarjan 强连通分量（SCC）分解：
//!   - 纯 `ConstFnNode` 环（递归/互递归）合法放行，运行期由 1,000,000 fuel 与 64 层调用深度封顶；
//!   - 任何经过 `ConstNode` 或 `WireBytesNode` 的环立即报 `E_CONST_CYCLE`（含 `struct Loop { b: Array<U8, Loop::BYTES_LEN> }`）；
//!   - 纯 `TypeDefNode` 环交由既有 `validate_module_types_post_sigs` 统一报 `E_RECURSIVE_TYPE`；
//! - 按逆拓扑序（依赖先于被依赖）逐项解析类型字段 + `@derive` 派生、`const fn` 体静态校验，
//!   并在 `jian-vm` Tier-0 隔离沙盒（`fuel_limit = Some(1_000_000)`、`max_call_depth = 64`、
//!   `max_stack_bytes = 256 KiB`、`max_cold_bytes = 0`、`max_coroutines = 0`、`ConstNoopHost`）中求值所有顶层 `const`。

use crate::ast::*;
use crate::checker::{CheckCtx, Checker, VarEntry};
use crate::checker_scope::{ModuleScope, SymKind};
use crate::diag::{Diagnostic, Span};
use crate::mir::{self, ConstEvalModule};
use crate::types::{ConstDef, IntWidth, OwnershipKind, Ty};
use jian_vm::jbc;
use jian_vm::jbc_verify;
use jian_vm::vm::{ConstNoopHost, HostVal, Vm, VmConfig, VmTrap};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

/// 编译期常量求值沙盒最大指令步数（Fuel）。
pub const CONST_EVAL_FUEL_LIMIT: u64 = 1_000_000;
/// 编译期常量求值沙盒最大调用栈深度。
pub const CONST_EVAL_MAX_CALL_DEPTH: u32 = 64;
/// 编译期常量求值沙盒最大栈字节数（256 KiB）。
pub const CONST_EVAL_MAX_STACK_BYTES: usize = 256 * 1024;
/// 单个顶层 `const` 值的最大栈布局字节数（64 KiB）。
pub const MAX_CONST_TYPE_BYTES: usize = 65_536;

/// 统一拓扑 DAG 模块输入视图。
pub(crate) struct DagModInput<'a> {
    pub(crate) mod_id: usize,
    pub(crate) file: String,
    pub(crate) scope: ModuleScope,
    pub(crate) base_dir: Option<PathBuf>,
    pub(crate) program: &'a Program,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum DagNode {
    TypeDef(String),
    WireBytes(String),
    Const(String),
    ConstFn(String),
}

struct NodeLoc {
    mod_idx: usize,
    item_idx: usize,
    display_name: String,
    span: Span,
}

impl Checker {
    /// 阶段 1a 尾声：登记本模块的顶层 `const` 占位与 `const fn` 标记，同时拦截 `const fn` 头部非法修饰符。
    pub(crate) fn collect_module_const_names(&mut self, mod_id: usize, prog: &Program) {
        let mut seen_consts = HashSet::new();
        for item in &prog.items {
            match item {
                Item::Const(c) => {
                    if !seen_consts.insert(c.name.clone()) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DUP_FN",
                                "E_DUP_FN.msg",
                                &self.file,
                                c.span,
                            )
                            .with_arg("name", &c.name)
                            .with_symbol(&c.name),
                        );
                        continue;
                    }
                    let key = self.scope.canonicalize_local(&c.name);
                    self.info.const_defs.insert(
                        key.clone(),
                        ConstDef {
                            canonical_key: key.clone(),
                            name: c.name.clone(),
                            mod_id,
                            vis: c.vis,
                            ty: Ty::Unit,
                            evaluated: None,
                        },
                    );
                    if !self.scope.is_multi_module {
                        self.register_item_meta(crate::checker_scope::ItemMeta {
                            canonical_key: key,
                            def_name: c.name.clone(),
                            kind: SymKind::Const,
                            pkg_id: self.scope.pkg_id,
                            mod_id: self.scope.mod_id,
                            vis: c.vis,
                            forbidden_in_hotfix: false,
                            canonical_effect_id: None,
                        });
                    }
                }
                Item::Fn(f) => {
                    let key = self.scope.canonicalize_local(&f.name);
                    self.known_fn_keys.insert(key.clone());
                    if f.is_const {
                        self.info.const_fns.insert(key);
                    }
                }
                _ => {}
            }
        }
    }

    /// 阶段 1b-0：构建全仓统一拓扑 DAG，按依赖序解析类型字段/派生、`const fn` 与 `const` 沙盒求值。
    pub(crate) fn run_unified_const_dag(&mut self, mods: &[DagModInput<'_>]) {
        // 1. 收集所有节点定位表
        let mut node_locs: HashMap<DagNode, NodeLoc> = HashMap::new();
        let mut all_nodes: BTreeSet<DagNode> = BTreeSet::new();

        for (mi, m) in mods.iter().enumerate() {
            for (item_idx, item) in m.program.items.iter().enumerate() {
                match item {
                    Item::Struct(s) => {
                        let key = m.scope.canonicalize_local(&s.name);
                        let n = DagNode::TypeDef(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: s.name.clone(),
                            span: s.span,
                        });
                    }
                    Item::StateBlock(sb) => {
                        let key = m.scope.canonicalize_local(&sb.name);
                        let n = DagNode::TypeDef(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: sb.name.clone(),
                            span: sb.span,
                        });
                    }
                    Item::Enum(e) => {
                        let key = m.scope.canonicalize_local(&e.name);
                        let n = DagNode::TypeDef(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: e.name.clone(),
                            span: e.span,
                        });
                    }
                    Item::StateMachine(sm) => {
                        let key = m.scope.canonicalize_local(&sm.name);
                        let n = DagNode::TypeDef(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: sm.name.clone(),
                            span: sm.span,
                        });
                    }
                    Item::Const(c) => {
                        let key = m.scope.canonicalize_local(&c.name);
                        let n = DagNode::Const(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: c.name.clone(),
                            span: c.span,
                        });
                    }
                    Item::Fn(f) if f.is_const && f.type_params.is_empty() => {
                        let key = m.scope.canonicalize_local(&f.name);
                        let n = DagNode::ConstFn(key.clone());
                        all_nodes.insert(n.clone());
                        node_locs.entry(n).or_insert(NodeLoc {
                            mod_idx: mi,
                            item_idx,
                            display_name: f.name.clone(),
                            span: f.span,
                        });
                    }
                    Item::Impl(im)
                        if im.trait_path.len() == 1 && im.trait_path[0] == "Debug" =>
                    {
                        // 预扫全工程用户手写 `impl Debug` 目标类型规范键，供 `const` 求值阶段精准拦截非派生 `format(...)`
                        let target_segs: Option<Vec<String>> = match &im.target_ty {
                            TypeRef::Named { name, .. } => Some(vec![name.clone()]),
                            TypeRef::Qualified { segments, .. } => Some(segments.clone()),
                            _ => None,
                        };
                        if let Some(segs) = target_segs {
                            if let Some((key, kind)) = self.lookup_sym_readonly(&segs, &m.scope) {
                                let tkey = match kind {
                                    SymKind::Struct => Some(format!("Struct:{key}")),
                                    SymKind::StateBlock => Some(format!("State:{key}")),
                                    SymKind::Enum => Some(format!("Enum:{key}")),
                                    SymKind::StateMachine => Some(format!("SM:{key}")),
                                    SymKind::Unit => Some(format!("Fixed:{key}")),
                                    _ => None,
                                };
                                if let Some(tk) = tkey {
                                    self.custom_debug_targets.insert(tk);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 若全仓既无顶层 `const` 也无 `const fn` 且无 `ConstCap::Path`，可跳过零成本返回
        let has_any_const_work = all_nodes
            .iter()
            .any(|n| matches!(n, DagNode::Const(_) | DagNode::ConstFn(_)))
            || mods.iter().any(|m| program_uses_const_cap_path(m.program));
        if !has_any_const_work {
            return;
        }

        // 2. 构建有向依赖边：`u -> v` 表示 `u` 依赖 `v`（必须先完成 `v` 再处理 `u`）
        let mut adj: BTreeMap<DagNode, BTreeSet<DagNode>> = BTreeMap::new();
        for n in &all_nodes {
            adj.entry(n.clone()).or_default();
        }

        let mut wire_nodes_needed: BTreeSet<String> = BTreeSet::new();
        for m in mods {
            for item in &m.program.items {
                match item {
                    Item::Struct(s) => {
                        let key = m.scope.canonicalize_local(&s.name);
                        let u = DagNode::TypeDef(key);
                        let mut deps = BTreeSet::new();
                        for f in &s.fields {
                            self.scan_typeref_deps(&f.ty, &m.scope, &mut deps, false);
                        }
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    Item::StateBlock(sb) => {
                        let key = m.scope.canonicalize_local(&sb.name);
                        let u = DagNode::TypeDef(key);
                        let mut deps = BTreeSet::new();
                        for f in &sb.fields {
                            self.scan_typeref_deps(&f.ty, &m.scope, &mut deps, false);
                        }
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    Item::Enum(e) => {
                        let key = m.scope.canonicalize_local(&e.name);
                        let u = DagNode::TypeDef(key);
                        let mut deps = BTreeSet::new();
                        for v in &e.variants {
                            match &v.kind {
                                EnumVariantKind::Unit => {}
                                EnumVariantKind::Tuple(tys) => {
                                    for tr in tys {
                                        self.scan_typeref_deps(tr, &m.scope, &mut deps, false);
                                    }
                                }
                                EnumVariantKind::Struct(fs) => {
                                    for f in fs {
                                        self.scan_typeref_deps(&f.ty, &m.scope, &mut deps, false);
                                    }
                                }
                            }
                        }
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    Item::StateMachine(sm) => {
                        let key = m.scope.canonicalize_local(&sm.name);
                        let u = DagNode::TypeDef(key);
                        let mut deps = BTreeSet::new();
                        for st in &sm.states {
                            for f in &st.fields {
                                self.scan_typeref_deps(&f.ty, &m.scope, &mut deps, false);
                            }
                        }
                        for ev in &sm.events {
                            for f in &ev.fields {
                                self.scan_typeref_deps(&f.ty, &m.scope, &mut deps, false);
                            }
                        }
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    Item::Const(c) => {
                        let key = m.scope.canonicalize_local(&c.name);
                        let u = DagNode::Const(key);
                        let mut deps = BTreeSet::new();
                        self.scan_typeref_deps(&c.ty, &m.scope, &mut deps, false);
                        self.scan_expr_deps(&c.value, &m.scope, &mut deps);
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    Item::Fn(f) if f.is_const && f.type_params.is_empty() => {
                        let key = m.scope.canonicalize_local(&f.name);
                        let u = DagNode::ConstFn(key);
                        let mut deps = BTreeSet::new();
                        for p in &f.params {
                            self.scan_typeref_deps(&p.ty, &m.scope, &mut deps, false);
                        }
                        self.scan_typeref_deps(&f.ret_ty, &m.scope, &mut deps, false);
                        for r in &f.requires {
                            self.scan_expr_deps(r, &m.scope, &mut deps);
                        }
                        for e in &f.ensures {
                            self.scan_expr_deps(e, &m.scope, &mut deps);
                        }
                        self.scan_stmts_deps(&f.body, &m.scope, &mut deps);
                        self.record_dag_edges(&u, deps, &mut adj, &mut wire_nodes_needed);
                    }
                    _ => {}
                }
            }
        }

        // 闭包展开所有被引用到的 `WireBytes(T)` 节点：每个 `WireBytes(T)` 依赖 `TypeDef(T)` 及字段类型对应的 `WireBytes(U)`
        let mut wire_queue: Vec<String> = wire_nodes_needed.iter().cloned().collect();
        let mut wire_expanded: HashSet<String> = HashSet::new();
        while let Some(tk) = wire_queue.pop() {
            if !wire_expanded.insert(tk.clone()) {
                continue;
            }
            let wn = DagNode::WireBytes(tk.clone());
            all_nodes.insert(wn.clone());
            let entry = adj.entry(wn.clone()).or_default();
            let td_node = DagNode::TypeDef(tk.clone());
            if node_locs.contains_key(&td_node) {
                entry.insert(td_node.clone());
            }
            if let Some(loc) = node_locs.get(&td_node) {
                let m = &mods[loc.mod_idx];
                let mut sub_deps = BTreeSet::new();
                match &m.program.items[loc.item_idx] {
                    Item::Struct(s) => {
                        for f in &s.fields {
                            self.scan_typeref_deps(&f.ty, &m.scope, &mut sub_deps, true);
                        }
                    }
                    Item::StateBlock(sb) => {
                        for f in &sb.fields {
                            self.scan_typeref_deps(&f.ty, &m.scope, &mut sub_deps, true);
                        }
                    }
                    Item::Enum(e) => {
                        for v in &e.variants {
                            match &v.kind {
                                EnumVariantKind::Unit => {}
                                EnumVariantKind::Tuple(tys) => {
                                    for tr in tys {
                                        self.scan_typeref_deps(tr, &m.scope, &mut sub_deps, true);
                                    }
                                }
                                EnumVariantKind::Struct(fs) => {
                                    for f in fs {
                                        self.scan_typeref_deps(&f.ty, &m.scope, &mut sub_deps, true);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                for d in sub_deps {
                    if let DagNode::WireBytes(ref sub_tk) = d {
                        if !wire_expanded.contains(sub_tk) {
                            wire_queue.push(sub_tk.clone());
                        }
                    }
                    adj.entry(wn.clone()).or_default().insert(d);
                }
            }
        }

        // 3. Tarjan 强连通分量分解（产出的 SCC 天然按“依赖在前、被依赖在后”逆拓扑序排列）
        let sccs = tarjan_scc(&all_nodes, &adj);

        // 4. 逐 SCC 执行循环裁决与按需解析/求值
        for scc in sccs {
            let has_cycle = scc.len() > 1
                || (scc.len() == 1
                    && adj
                        .get(&scc[0])
                        .is_some_and(|edges| edges.contains(&scc[0])));

            if has_cycle {
                let all_const_fns = scc.iter().all(|n| matches!(n, DagNode::ConstFn(_)));
                let has_const_or_wire = scc
                    .iter()
                    .any(|n| matches!(n, DagNode::Const(_) | DagNode::WireBytes(_)));

                if all_const_fns {
                    // 合法的 `const fn` 自递归 / 互递归：先统一注册全部签名，再依次检查函数体
                    for n in &scc {
                        if let DagNode::ConstFn(ref fk) = n {
                            if let Some(loc) = node_locs.get(n) {
                                self.resolve_dag_const_fn_sig(mods, loc, fk);
                            }
                        }
                    }
                    for n in &scc {
                        if let DagNode::ConstFn(ref fk) = n {
                            if let Some(loc) = node_locs.get(n) {
                                self.check_dag_const_fn_body(mods, loc, fk);
                            }
                        }
                    }
                    continue;
                }

                if has_const_or_wire {
                    // 检测到常量或 `T::BYTES_LEN` 容量循环依赖 -> 报 `E_CONST_CYCLE`
                    let mut cycle_parts: Vec<String> = scc
                        .iter()
                        .map(|n| self.dag_node_label(n, &node_locs))
                        .collect();
                    if let Some(first) = cycle_parts.first().cloned() {
                        cycle_parts.push(first);
                    }
                    let cycle_str = cycle_parts.join(" -> ");
                    // 选取 SCC 中第一个有源码定位的节点上报（优先 `Const`，其次 `TypeDef`）
                    let report_node = scc
                        .iter()
                        .find(|n| matches!(n, DagNode::Const(_)) && node_locs.contains_key(*n))
                        .or_else(|| scc.iter().find(|n| node_locs.contains_key(*n)))
                        .unwrap_or(&scc[0]);
                    if let Some(loc) = node_locs.get(report_node) {
                        let m = &mods[loc.mod_idx];
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_CONST_CYCLE",
                                "E_CONST_CYCLE.msg",
                                &m.file,
                                loc.span,
                            )
                            .with_arg("cycle", cycle_str),
                        );
                    }
                    for n in &scc {
                        match n {
                            DagNode::TypeDef(tk) | DagNode::WireBytes(tk) => {
                                self.cyclic_types.insert(tk.clone());
                                self.resolved_type_defs.insert(tk.clone());
                                self.derived_type_defs.insert(tk.clone());
                                self.failed_const_nodes.insert(tk.clone());
                            }
                            DagNode::Const(ck) => {
                                self.failed_const_nodes.insert(ck.clone());
                            }
                            DagNode::ConstFn(fk) => {
                                self.failed_const_nodes.insert(fk.clone());
                                self.checked_const_fns.insert(fk.clone());
                            }
                        }
                    }
                    continue;
                }

                // 纯 `TypeDef` 环（无常量与 `BYTES_LEN` 参与）：照常解析字段，交由后续 `validate_module_types_post_sigs` 报 `E_RECURSIVE_TYPE`
                for n in &scc {
                    if let DagNode::TypeDef(ref tk) = n {
                        if let Some(loc) = node_locs.get(n) {
                            self.resolve_dag_type_def(mods, loc, tk);
                        }
                    }
                }
                continue;
            }

            // 单节点无自环
            let node = &scc[0];
            match node {
                DagNode::TypeDef(tk) => {
                    if let Some(loc) = node_locs.get(node) {
                        self.resolve_dag_type_def(mods, loc, tk);
                    }
                }
                DagNode::WireBytes(_) => {
                    // 底层 `TypeDef` 及其 `@derive(Bytes)` 已在前序 SCC 解析就绪，无需额外动作
                }
                DagNode::ConstFn(fk) => {
                    if let Some(loc) = node_locs.get(node) {
                        self.resolve_dag_const_fn_sig(mods, loc, fk);
                        self.check_dag_const_fn_body(mods, loc, fk);
                    }
                }
                DagNode::Const(ck) => {
                    if let Some(loc) = node_locs.get(node) {
                        self.resolve_and_eval_dag_const(mods, loc, ck);
                    }
                }
            }
        }
    }

    fn record_dag_edges(
        &self,
        u: &DagNode,
        deps: BTreeSet<DagNode>,
        adj: &mut BTreeMap<DagNode, BTreeSet<DagNode>>,
        wire_nodes_needed: &mut BTreeSet<String>,
    ) {
        for d in deps {
            if let DagNode::WireBytes(ref tk) = d {
                wire_nodes_needed.insert(tk.clone());
            }
            adj.entry(u.clone()).or_default().insert(d);
        }
    }

    fn dag_node_label(&self, node: &DagNode, locs: &HashMap<DagNode, NodeLoc>) -> String {
        match node {
            DagNode::TypeDef(k) => locs
                .get(node)
                .map(|l| l.display_name.clone())
                .unwrap_or_else(|| self.display_key(k)),
            DagNode::WireBytes(k) => {
                let base = locs
                    .get(&DagNode::TypeDef(k.clone()))
                    .map(|l| l.display_name.clone())
                    .unwrap_or_else(|| self.display_key(k));
                format!("{base}::BYTES_LEN")
            }
            DagNode::Const(k) => locs
                .get(node)
                .map(|l| l.display_name.clone())
                .unwrap_or_else(|| self.display_key(k)),
            DagNode::ConstFn(k) => locs
                .get(node)
                .map(|l| l.display_name.clone())
                .unwrap_or_else(|| self.display_key(k)),
        }
    }

    fn resolve_dag_type_def(&mut self, mods: &[DagModInput<'_>], loc: &NodeLoc, tk: &str) {
        if self.resolved_type_defs.contains(tk) {
            return;
        }
        let m = &mods[loc.mod_idx];
        self.switch_module_with_base(&m.file, m.scope.clone(), m.base_dir.clone());
        let item = &m.program.items[loc.item_idx];
        self.resolve_single_type_def(item);
        self.resolved_type_defs.insert(tk.to_string());
        if !self.derived_type_defs.contains(tk) {
            self.collect_single_type_derives(m.mod_id, item);
            self.derived_type_defs.insert(tk.to_string());
        }
    }

    fn resolve_dag_const_fn_sig(&mut self, mods: &[DagModInput<'_>], loc: &NodeLoc, fk: &str) {
        let m = &mods[loc.mod_idx];
        self.switch_module_with_base(&m.file, m.scope.clone(), m.base_dir.clone());
        let Item::Fn(ref f) = m.program.items[loc.item_idx] else {
            return;
        };
        let mut header_ok = true;
        if f.is_async {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_FN_ASYNC_FORBIDDEN",
                    "E_CONST_FN_ASYNC_FORBIDDEN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("name", &f.name),
            );
            header_ok = false;
        }
        if !f.effects.is_empty() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_FN_EFFECT_FORBIDDEN",
                    "E_CONST_FN_EFFECT_FORBIDDEN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("name", &f.name),
            );
            header_ok = false;
        }
        if !f.reads.is_empty() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                    "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("context", &f.name)
                .with_arg("detail", "reads [...]"),
            );
            header_ok = false;
        }
        self.collect_single_fn_sig(m.mod_id, loc.item_idx, f);
        if let Some((ptys, rty, _)) = self.info.fn_sigs.get(fk).cloned() {
            for (p, pt) in f.params.iter().zip(ptys.iter()) {
                if pt.contains_hot_handle(self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_FORBIDDEN_IN_PURE",
                            "E_STD_HOT_FORBIDDEN_IN_PURE.msg",
                            &self.file,
                            p.span,
                        )
                        .with_arg("context", &f.name),
                    );
                    header_ok = false;
                } else if self.const_fn_forbids_ty(pt) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                            "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                            &self.file,
                            p.span,
                        )
                        .with_arg("context", &f.name)
                        .with_arg("detail", format!("parameter type '{}'", self.fmt_ty(pt))),
                    );
                    header_ok = false;
                }
            }
            if rty.contains_hot_handle(self.tables()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STD_HOT_FORBIDDEN_IN_PURE",
                        "E_STD_HOT_FORBIDDEN_IN_PURE.msg",
                        &self.file,
                        f.span,
                    )
                    .with_arg("context", &f.name),
                );
                header_ok = false;
            } else if self.const_fn_forbids_ty(&rty) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                        &self.file,
                        f.span,
                    )
                    .with_arg("context", &f.name)
                    .with_arg("detail", format!("return type '{}'", self.fmt_ty(&rty))),
                );
                header_ok = false;
            }
        }
        if !header_ok {
            self.failed_const_nodes.insert(fk.to_string());
        }
    }

    fn check_dag_const_fn_body(&mut self, mods: &[DagModInput<'_>], loc: &NodeLoc, fk: &str) {
        if self.checked_const_fns.contains(fk) {
            return;
        }
        let m = &mods[loc.mod_idx];
        self.switch_module_with_base(&m.file, m.scope.clone(), m.base_dir.clone());
        let Item::Fn(ref f) = m.program.items[loc.item_idx] else {
            return;
        };
        let err_before = self
            .diags
            .iter()
            .filter(|d| d.severity == crate::diag::Severity::Error)
            .count();
        self.check_fn_with_const_mode(f, true);
        let err_after = self
            .diags
            .iter()
            .filter(|d| d.severity == crate::diag::Severity::Error)
            .count();
        if err_after > err_before {
            self.failed_const_nodes.insert(fk.to_string());
        }
        self.checked_const_fns.insert(fk.to_string());
    }

    fn const_fn_forbids_ty(&self, ty: &Ty) -> bool {
        ty.contains_state_or_sm(self.tables())
            || matches!(ty.strip_refinement(), Ty::StateView(_))
            || ty.contains_hot_handle(self.tables())
    }

    fn validate_const_decl_ty(&self, ty: &Ty) -> Result<(), String> {
        let base = ty.strip_refinement();
        if base.contains_hot_handle(self.tables()) {
            return Err("std::hot managed types are forbidden in const".to_string());
        }
        match &base {
            Ty::Unit
            | Ty::Bool
            | Ty::Int { .. }
            | Ty::Fixed { .. }
            | Ty::Bps { .. }
            | Ty::Str
            | Ty::FixedStr(_) => Ok(()),
            Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => Err("std::hot managed types are forbidden in const".to_string()),
            Ty::StateBlock(_) | Ty::StateMachine(_) | Ty::StateView(_) | Ty::Slice(_) => {
                Err("cold state, state machine, StateView and Slice are forbidden in const".to_string())
            }
            Ty::RingBuf(_, _) => Err("RingBuf is forbidden in top-level const".to_string()),
            Ty::StateMachineEvent(_) | Ty::StateMachineError(_) => {
                Err("state machine types are forbidden in const".to_string())
            }
            Ty::Iter(_) | Ty::TypeParam { .. } | Ty::AssocProj { .. } | Ty::Never => {
                Err("iterator or generic type is forbidden in const".to_string())
            }
            Ty::Option(inner) => self.validate_const_decl_ty(inner),
            Ty::Result(ok, err) => {
                self.validate_const_decl_ty(ok)?;
                self.validate_const_decl_ty(err)
            }
            Ty::Array(elem, _) => self.validate_const_decl_ty(elem),
            Ty::Struct(k) => {
                if base.ownership_kind(self.tables()) == OwnershipKind::MoveLinear {
                    return Err("MoveLinear type is forbidden in const".to_string());
                }
                if let Some(sd) = self.info.structs.get(k) {
                    for (_, ft) in &sd.fields {
                        self.validate_const_decl_ty(ft)?;
                    }
                }
                Ok(())
            }
            Ty::Enum(k) => {
                if base.ownership_kind(self.tables()) == OwnershipKind::MoveLinear {
                    return Err("MoveLinear type is forbidden in const".to_string());
                }
                if let Some(ed) = self.info.enums.get(k) {
                    for v in &ed.variants {
                        match &v.kind {
                            crate::types::EnumVariantDefKind::Unit => {}
                            crate::types::EnumVariantDefKind::Tuple(ts) => {
                                for t in ts {
                                    self.validate_const_decl_ty(t)?;
                                }
                            }
                            crate::types::EnumVariantDefKind::Struct(fs) => {
                                for (_, t) in fs {
                                    self.validate_const_decl_ty(t)?;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn resolve_and_eval_dag_const(&mut self, mods: &[DagModInput<'_>], loc: &NodeLoc, ck: &str) {
        let m = &mods[loc.mod_idx];
        self.switch_module_with_base(&m.file, m.scope.clone(), m.base_dir.clone());
        let Item::Const(ref c) = m.program.items[loc.item_idx] else {
            return;
        };

        let err_before = self
            .diags
            .iter()
            .filter(|d| d.severity == crate::diag::Severity::Error)
            .count();

        let Some(const_ty) = self.resolve_type(&c.ty, c.span, true) else {
            self.failed_const_nodes.insert(ck.to_string());
            return;
        };
        if let Some(cd) = self.info.const_defs.get_mut(ck) {
            cd.ty = const_ty.clone();
        }

        // 1. 校验顶层 const 允许的类型与 <= 64 KiB 栈大小上限
        if let Err(detail) = self.validate_const_decl_ty(&const_ty) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_INVALID_TYPE",
                    "E_CONST_INVALID_TYPE.msg",
                    &self.file,
                    c.span,
                )
                .with_arg("name", &c.name)
                .with_arg("ty", self.fmt_ty(&const_ty))
                .with_arg("detail", detail),
            );
            self.failed_const_nodes.insert(ck.to_string());
            return;
        }
        let sz = const_ty.static_size_bytes(self.tables());
        if sz > MAX_CONST_TYPE_BYTES {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_INVALID_TYPE",
                    "E_CONST_INVALID_TYPE.msg",
                    &self.file,
                    c.span,
                )
                .with_arg("name", &c.name)
                .with_arg("ty", self.fmt_ty(&const_ty))
                .with_arg(
                    "detail",
                    format!("size {sz} bytes exceeds 64 KiB limit ({MAX_CONST_TYPE_BYTES})"),
                ),
            );
            self.failed_const_nodes.insert(ck.to_string());
            return;
        }

        // 2. 在严格常量上下文中静态类型检查初始化表达式
        self.rebound_slice_roots.clear();
        self.move_states.clear();
        self.loop_outer_live_stack.clear();
        self.loop_break_moves_stack.clear();
        let env: HashMap<String, VarEntry> = HashMap::new();
        let ctx = CheckCtx {
            fn_name: c.name.clone(),
            ret_ty: const_ty.clone(),
            allowed_effects: HashSet::new(),
            allowed_reads: HashSet::new(),
            in_pure_predicate: false,
            in_contract: false,
            in_sm_guard: false,
            in_const_ctx: true,
            is_async_fn: false,
            in_slice_for_loop: false,
            has_temp_view_in_expr: false,
            direct_await_expr_id: None,
            ensures_param_vids: Vec::new(),
            loop_depth: 0,
            scope_depth: 0,
            future_reads: HashSet::new(),
            for_frozen_roots: HashSet::new(),
            active_slices: HashMap::new(),
            temp_frozen_roots: Vec::new(),
            state_fields: None,
            event_fields: None,
            state_field_vids: None,
            event_field_vids: None,
        };
        if let Some((vty, _)) = self.check_expr(&c.value, &env, &ctx, Some(&const_ty)) {
            self.check_assignable(&const_ty, &vty, &c.value, c.value.span, &c.name);
        }

        let err_after = self
            .diags
            .iter()
            .filter(|d| d.severity == crate::diag::Severity::Error)
            .count();
        if err_after > err_before || !self.failed_const_nodes.is_empty() && self.expr_touches_failed(&c.value, &m.scope) {
            self.failed_const_nodes.insert(ck.to_string());
            return;
        }

        // 3. 零开销直通快路径（纯直接 embed_bytes / embed_str 初始化无需额外构造 262k 指令字节码）
        if matches!(c.value.kind, ExprKind::EmbedBytes { .. }) {
            if let Some(bytes) = self.info.embedded_bytes.get(&c.value.id) {
                let hv = HostVal::Array(bytes.iter().copied().map(HostVal::U8).collect());
                if let Some(cd) = self.info.const_defs.get_mut(ck) {
                    cd.evaluated = Some(hv);
                }
                return;
            }
        }
        if matches!(c.value.kind, ExprKind::EmbedStr { .. }) {
            if let Some(s) = self.info.embedded_strs.get(&c.value.id) {
                let hv = HostVal::Str(s.clone());
                if let Some(cd) = self.info.const_defs.get_mut(ck) {
                    cd.evaluated = Some(hv);
                }
                return;
            }
        }

        // 4. 在 `jian-vm` Tier-0 隔离沙盒中执行求值
        match self.eval_const_expr_in_vm(mods, loc.mod_idx, c, &const_ty) {
            Ok(val) => {
                if let Some(cd) = self.info.const_defs.get_mut(ck) {
                    cd.evaluated = Some(val);
                }
            }
            Err(ConstEvalErr::FuelExceeded) => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_EVAL_FUEL_EXCEEDED",
                        "E_CONST_EVAL_FUEL_EXCEEDED.msg",
                        &self.file,
                        c.span,
                    )
                    .with_arg("name", &c.name)
                    .with_arg("limit", CONST_EVAL_FUEL_LIMIT.to_string()),
                );
                self.failed_const_nodes.insert(ck.to_string());
            }
            Err(ConstEvalErr::Trap(detail)) => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_EVAL_TRAP",
                        "E_CONST_EVAL_TRAP.msg",
                        &self.file,
                        c.span,
                    )
                    .with_arg("name", &c.name)
                    .with_arg("detail", detail),
                );
                self.failed_const_nodes.insert(ck.to_string());
            }
        }
    }

    fn expr_touches_failed(&self, expr: &Expr, scope: &ModuleScope) -> bool {
        let mut deps = BTreeSet::new();
        self.scan_expr_deps(expr, scope, &mut deps);
        deps.iter().any(|d| match d {
            DagNode::TypeDef(k) | DagNode::WireBytes(k) | DagNode::Const(k) | DagNode::ConstFn(k) => {
                self.failed_const_nodes.contains(k)
            }
        })
    }

    fn eval_const_expr_in_vm(
        &mut self,
        mods: &[DagModInput<'_>],
        owner_mod_idx: usize,
        c: &ConstDecl,
        const_ty: &Ty,
    ) -> Result<HostVal, ConstEvalErr> {
        let owner_m = &mods[owner_mod_idx];
        let eval_fn_name = format!("__jian_const_eval_{}", c.name);
        let eval_fn_key = owner_m.scope.canonicalize_local(&eval_fn_name);
        let eval_fn = FnDecl {
            vis: Visibility::Private,
            is_async: false,
            is_const: true,
            name: eval_fn_name,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: c.ty.clone(),
            reads: Vec::new(),
            effects: Vec::new(),
            requires: Vec::new(),
            ensures: Vec::new(),
            body: vec![Stmt::Return {
                value: c.value.clone(),
                span: c.value.span,
            }],
            span: c.span,
        };

        // 临时注入合成求值入口签名，降级完毕立即撤销
        self.info
            .fn_sigs
            .insert(eval_fn_key.clone(), (Vec::new(), const_ty.clone(), Vec::new()));
        self.info.fn_reads.insert(eval_fn_key.clone(), Vec::new());

        let eval_mods: Vec<ConstEvalModule<'_>> = mods
            .iter()
            .enumerate()
            .map(|(mi, dm)| {
                let mut fns: Vec<&FnDecl> = Vec::new();
                for item in &dm.program.items {
                    if let Item::Fn(f) = item {
                        if f.is_const && f.type_params.is_empty() {
                            let fk = dm.scope.canonicalize_local(&f.name);
                            if self.checked_const_fns.contains(&fk)
                                && !self.failed_const_nodes.contains(&fk)
                            {
                                fns.push(f);
                            }
                        }
                    }
                }
                ConstEvalModule {
                    file: dm.file.clone(),
                    key_prefix: dm.scope.key_prefix.clone(),
                    module_kind: dm.scope.module_kind,
                    const_fns: fns,
                    extra_eval_fn: if mi == owner_mod_idx {
                        Some(&eval_fn)
                    } else {
                        None
                    },
                }
            })
            .collect();

        let jbc_mod_res = mir::lower_const_eval_to_jbc(&eval_mods, &self.info);

        self.info.fn_sigs.remove(&eval_fn_key);
        self.info.fn_reads.remove(&eval_fn_key);

        let jbc_mod = jbc_mod_res.map_err(ConstEvalErr::Trap)?;
        let bytes = jbc::encode_jbc(&jbc_mod).map_err(ConstEvalErr::Trap)?;
        let verified = jbc_verify::verify_jbc_bytes(&owner_m.file, &bytes)
            .map_err(|ds| ConstEvalErr::Trap(format!("jbc verify failed: {} diagnostics", ds.len())))?;

        let eval_fn_id = verified
            .module()
            .functions
            .iter()
            .position(|f| f.name == eval_fn_key)
            .ok_or_else(|| ConstEvalErr::Trap(format!("const eval fn '{eval_fn_key}' missing")))?
            as u32;

        let config = VmConfig {
            max_call_depth: CONST_EVAL_MAX_CALL_DEPTH,
            max_stack_bytes: CONST_EVAL_MAX_STACK_BYTES,
            max_cold_bytes: 0,
            max_regs_total: 64 * 1024,
            fuel_limit: Some(CONST_EVAL_FUEL_LIMIT),
            enable_hot_counters: false,
            track_stats: false,
            exec_tier: jian_vm::jit_hook::ExecutionTier::Tier0,
            max_coroutines: 0,
            ..VmConfig::default()
        };
        let mut vm = Vm::new(verified, config)
            .map_err(|d| ConstEvalErr::Trap(format!("sandbox init failed: {}", d.code)))?;
        let mut host = ConstNoopHost;
        match vm.call_structured(eval_fn_id, &[], &mut host) {
            Ok(v) => Ok(v),
            Err(err) => match err.trap {
                VmTrap::OutOfFuel => Err(ConstEvalErr::FuelExceeded),
                other => Err(ConstEvalErr::Trap(format!("{other:?}"))),
            },
        }
    }

    // ==================== 静态 AST 依赖扫描（只读，不产生诊断） ====================

    fn lookup_sym_readonly(&self, segs: &[String], scope: &ModuleScope) -> Option<(String, SymKind)> {
        match segs {
            [name] => {
                if let Some(sym) = scope.local_syms.get(name) {
                    return Some((sym.canonical_key.clone(), sym.kind));
                }
                if !scope.is_multi_module {
                    if self.info.const_defs.contains_key(name) {
                        return Some((name.clone(), SymKind::Const));
                    }
                    if self.info.structs.contains_key(name) {
                        return Some((name.clone(), SymKind::Struct));
                    }
                    if self.info.state_blocks.contains_key(name) {
                        return Some((name.clone(), SymKind::StateBlock));
                    }
                    if self.info.enums.contains_key(name) {
                        return Some((name.clone(), SymKind::Enum));
                    }
                    if self.info.state_machines.contains_key(name) {
                        return Some((name.clone(), SymKind::StateMachine));
                    }
                    if self.info.units.contains_key(name) {
                        return Some((name.clone(), SymKind::Unit));
                    }
                    if self.info.const_fns.contains(name) || self.info.fn_sigs.contains_key(name) {
                        return Some((name.clone(), SymKind::Fn));
                    }
                }
                if let Some(sym) = scope.imported_syms.get(name) {
                    return Some((sym.canonical_key.clone(), sym.kind));
                }
                None
            }
            [alias, item_name] => {
                let target_mod = scope.imported_mods.get(alias)?;
                let sym = target_mod.items.get(item_name)?;
                Some((sym.canonical_key.clone(), sym.kind))
            }
            _ => None,
        }
    }

    fn scan_const_cap_deps(
        &self,
        cap: &ConstCap,
        scope: &ModuleScope,
        out: &mut BTreeSet<DagNode>,
    ) {
        if let ConstCap::Path(segs, _) = cap {
            if segs.len() >= 2 && segs.last().map(String::as_str) == Some("BYTES_LEN") {
                if let Some((key, kind)) = self.lookup_sym_readonly(&segs[..segs.len() - 1], scope)
                {
                    if matches!(
                        kind,
                        SymKind::Struct | SymKind::StateBlock | SymKind::Enum | SymKind::StateMachine
                    ) {
                        out.insert(DagNode::WireBytes(key));
                    }
                }
            } else if let Some((key, SymKind::Const)) = self.lookup_sym_readonly(segs, scope) {
                out.insert(DagNode::Const(key));
            }
        }
    }

    fn scan_scalar_bound_deps(
        &self,
        sb: &ScalarBound,
        scope: &ModuleScope,
        out: &mut BTreeSet<DagNode>,
    ) {
        if let ScalarBoundKind::ConstPath(ref segs) = sb.kind {
            if let Some((key, SymKind::Const)) = self.lookup_sym_readonly(segs, scope) {
                out.insert(DagNode::Const(key));
            }
        }
    }

    fn scan_typeref_deps(
        &self,
        tr: &TypeRef,
        scope: &ModuleScope,
        out: &mut BTreeSet<DagNode>,
        as_wire_bytes: bool,
    ) {
        match tr {
            TypeRef::Unit | TypeRef::Bool | TypeRef::Str => {}
            TypeRef::Named {
                name,
                type_args,
                range,
                ..
            } => {
                for ta in type_args {
                    self.scan_typeref_deps(ta, scope, out, as_wire_bytes);
                }
                if let Some(r) = range {
                    self.scan_scalar_bound_deps(&r.0, scope, out);
                    self.scan_scalar_bound_deps(&r.1, scope, out);
                }
                if let Some((key, kind)) =
                    self.lookup_sym_readonly(std::slice::from_ref(name), scope)
                {
                    match kind {
                        SymKind::Struct
                        | SymKind::StateBlock
                        | SymKind::Enum
                        | SymKind::StateMachine => {
                            out.insert(if as_wire_bytes {
                                DagNode::WireBytes(key)
                            } else {
                                DagNode::TypeDef(key)
                            });
                        }
                        SymKind::Const => {
                            out.insert(DagNode::Const(key));
                        }
                        _ => {}
                    }
                }
            }
            TypeRef::Qualified {
                segments,
                type_args,
                range,
                ..
            } => {
                for ta in type_args {
                    self.scan_typeref_deps(ta, scope, out, as_wire_bytes);
                }
                if let Some(r) = range {
                    self.scan_scalar_bound_deps(&r.0, scope, out);
                    self.scan_scalar_bound_deps(&r.1, scope, out);
                }
                if segments.len() >= 2 && segments.last().map(String::as_str) == Some("BYTES_LEN") {
                    if let Some((key, kind)) =
                        self.lookup_sym_readonly(&segments[..segments.len() - 1], scope)
                    {
                        if matches!(
                            kind,
                            SymKind::Struct
                                | SymKind::StateBlock
                                | SymKind::Enum
                                | SymKind::StateMachine
                        ) {
                            out.insert(DagNode::WireBytes(key));
                        }
                    }
                } else if let Some((key, kind)) = self.lookup_sym_readonly(segments, scope) {
                    match kind {
                        SymKind::Struct
                        | SymKind::StateBlock
                        | SymKind::Enum
                        | SymKind::StateMachine => {
                            out.insert(if as_wire_bytes {
                                DagNode::WireBytes(key)
                            } else {
                                DagNode::TypeDef(key)
                            });
                        }
                        SymKind::Const => {
                            out.insert(DagNode::Const(key));
                        }
                        _ => {}
                    }
                }
            }
            TypeRef::Option(inner) | TypeRef::Slice(inner) => {
                self.scan_typeref_deps(inner, scope, out, as_wire_bytes);
            }
            TypeRef::Result(ok, err) => {
                self.scan_typeref_deps(ok, scope, out, as_wire_bytes);
                self.scan_typeref_deps(err, scope, out, as_wire_bytes);
            }
            TypeRef::Array(elem, cap) | TypeRef::RingBuf(elem, cap) => {
                self.scan_typeref_deps(elem, scope, out, as_wire_bytes);
                self.scan_const_cap_deps(cap, scope, out);
            }
            TypeRef::FixedStr(cap) => {
                self.scan_const_cap_deps(cap, scope, out);
            }
            TypeRef::StateView(inner, _) => {
                self.scan_typeref_deps(inner, scope, out, false);
            }
        }
    }

    fn scan_path_args_deps(
        &self,
        args: &[PathArg],
        scope: &ModuleScope,
        out: &mut BTreeSet<DagNode>,
        as_wire_bytes: bool,
    ) {
        for a in args {
            match a {
                PathArg::Type(tr) => self.scan_typeref_deps(tr, scope, out, as_wire_bytes),
                PathArg::ConstCap(c) => self.scan_const_cap_deps(c, scope, out),
            }
        }
    }

    fn scan_pattern_deps(&self, pat: &Pattern, scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        match &pat.kind {
            PatternKind::Wildcard | PatternKind::Bool(_) => {}
            PatternKind::Binding(name) => {
                if let Some((key, SymKind::Const)) =
                    self.lookup_sym_readonly(std::slice::from_ref(name), scope)
                {
                    out.insert(DagNode::Const(key));
                }
            }
            PatternKind::Scalar(sb) => self.scan_scalar_bound_deps(sb, scope, out),
            PatternKind::ScalarRange { start, end } => {
                self.scan_scalar_bound_deps(start, scope, out);
                self.scan_scalar_bound_deps(end, scope, out);
            }
            PatternKind::VariantUnit { path } => {
                if let Some((key, SymKind::Const)) = self.lookup_sym_readonly(path, scope) {
                    out.insert(DagNode::Const(key));
                } else if path.len() >= 2 {
                    if let Some((key, SymKind::Enum)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
            }
            PatternKind::VariantTuple { path, pats } => {
                if path.len() >= 2 {
                    if let Some((key, SymKind::Enum)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
                for p in pats {
                    self.scan_pattern_deps(p, scope, out);
                }
            }
            PatternKind::VariantStruct { path, fields, .. } => {
                if let Some((key, kind)) = self.lookup_sym_readonly(path, scope) {
                    if matches!(kind, SymKind::Struct | SymKind::StateBlock) {
                        out.insert(DagNode::TypeDef(key));
                    }
                } else if path.len() >= 2 {
                    if let Some((key, SymKind::Enum)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
                for (_, p, _) in fields {
                    self.scan_pattern_deps(p, scope, out);
                }
            }
            PatternKind::Struct {
                struct_name,
                fields,
                ..
            } => {
                if let Some((key, kind)) =
                    self.lookup_sym_readonly(std::slice::from_ref(struct_name), scope)
                {
                    if matches!(kind, SymKind::Struct | SymKind::StateBlock) {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
                for (_, p, _) in fields {
                    self.scan_pattern_deps(p, scope, out);
                }
            }
        }
    }

    fn scan_stmts_deps(&self, stmts: &[Stmt], scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        for stmt in stmts {
            self.scan_stmt_deps(stmt, scope, out);
        }
    }

    fn scan_block_deps(&self, blk: &Block, scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        self.scan_stmts_deps(&blk.stmts, scope, out);
        if let Some(ref tail) = blk.tail {
            self.scan_expr_deps(tail, scope, out);
        }
    }

    fn scan_if_deps(&self, node: &IfNode, scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        self.scan_expr_deps(&node.cond, scope, out);
        self.scan_block_deps(&node.then_block, scope, out);
        if let Some(ref eb) = node.else_branch {
            match eb.as_ref() {
                ElseBranch::Block(b) => self.scan_block_deps(b, scope, out),
                ElseBranch::ElseIf(ei) => self.scan_if_deps(ei, scope, out),
            }
        }
    }

    fn scan_stmt_deps(&self, stmt: &Stmt, scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        match stmt {
            Stmt::Let { ty, value, .. } => {
                self.scan_typeref_deps(ty, scope, out, false);
                self.scan_expr_deps(value, scope, out);
            }
            Stmt::Assign { target, value, .. } => {
                self.scan_expr_deps(target, scope, out);
                self.scan_expr_deps(value, scope, out);
            }
            Stmt::If(node) => self.scan_if_deps(node, scope, out),
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                self.scan_expr_deps(scrutinee, scope, out);
                for arm in arms {
                    for pat in &arm.patterns {
                        self.scan_pattern_deps(pat, scope, out);
                    }
                    self.scan_expr_deps(&arm.body, scope, out);
                }
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                self.scan_expr_deps(start, scope, out);
                self.scan_expr_deps(end, scope, out);
                self.scan_block_deps(body, scope, out);
            }
            Stmt::ForIter { iter, body, .. } => {
                self.scan_expr_deps(iter, scope, out);
                self.scan_block_deps(body, scope, out);
            }
            Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
                self.scan_expr_deps(value, scope, out);
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }

    fn scan_expr_deps(&self, expr: &Expr, scope: &ModuleScope, out: &mut BTreeSet<DagNode>) {
        match &expr.kind {
            ExprKind::UnitLit
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::IntLit { .. }
            | ExprKind::DecLit { .. }
            | ExprKind::SelfVal
            | ExprKind::StateField { .. }
            | ExprKind::EventField { .. } => {}
            ExprKind::Ident(name) => {
                if let Some((key, kind)) =
                    self.lookup_sym_readonly(std::slice::from_ref(name), scope)
                {
                    match kind {
                        SymKind::Const => {
                            out.insert(DagNode::Const(key));
                        }
                        SymKind::Fn if self.info.const_fns.contains(&key) => {
                            out.insert(DagNode::ConstFn(key));
                        }
                        _ => {}
                    }
                }
            }
            ExprKind::FieldAccess { base, .. } => self.scan_expr_deps(base, scope, out),
            ExprKind::Index { base, index } => {
                self.scan_expr_deps(base, scope, out);
                self.scan_expr_deps(index, scope, out);
            }
            ExprKind::Unary { expr: inner, .. } | ExprKind::Try { expr: inner } => {
                self.scan_expr_deps(inner, scope, out);
            }
            ExprKind::Binary { left, right, .. } => {
                self.scan_expr_deps(left, scope, out);
                self.scan_expr_deps(right, scope, out);
            }
            ExprKind::Range { start, end, .. } => {
                self.scan_expr_deps(start, scope, out);
                self.scan_expr_deps(end, scope, out);
            }
            ExprKind::FnCall {
                callee,
                type_args,
                args,
            } => {
                if let Some((key, SymKind::Fn)) =
                    self.lookup_sym_readonly(std::slice::from_ref(callee), scope)
                {
                    if self.info.const_fns.contains(&key) {
                        out.insert(DagNode::ConstFn(key));
                    }
                }
                for tr in type_args {
                    self.scan_typeref_deps(tr, scope, out, false);
                }
                for a in args {
                    self.scan_expr_deps(a, scope, out);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.scan_expr_deps(receiver, scope, out);
                for a in args {
                    self.scan_expr_deps(a, scope, out);
                }
            }
            ExprKind::PathValue { path, type_args } => {
                let is_bytes_len =
                    path.len() >= 2 && path.last().map(String::as_str) == Some("BYTES_LEN");
                self.scan_path_args_deps(type_args, scope, out, is_bytes_len);
                if is_bytes_len {
                    if let Some((key, kind)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        if matches!(
                            kind,
                            SymKind::Struct
                                | SymKind::StateBlock
                                | SymKind::Enum
                                | SymKind::StateMachine
                        ) {
                            out.insert(DagNode::WireBytes(key));
                        }
                    }
                } else if let Some((key, kind)) = self.lookup_sym_readonly(path, scope) {
                    match kind {
                        SymKind::Const => {
                            out.insert(DagNode::Const(key));
                        }
                        SymKind::Fn if self.info.const_fns.contains(&key) => {
                            out.insert(DagNode::ConstFn(key));
                        }
                        _ => {}
                    }
                } else if path.len() >= 2 {
                    if let Some((key, kind)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        if matches!(
                            kind,
                            SymKind::Struct | SymKind::StateBlock | SymKind::Enum | SymKind::StateMachine
                        ) {
                            out.insert(DagNode::TypeDef(key));
                        }
                    }
                }
            }
            ExprKind::PathCall {
                path,
                type_args,
                turbofish,
                args,
            } => {
                self.scan_path_args_deps(type_args, scope, out, false);
                for tr in turbofish {
                    self.scan_typeref_deps(tr, scope, out, false);
                }
                if let Some((key, SymKind::Fn)) = self.lookup_sym_readonly(path, scope) {
                    if self.info.const_fns.contains(&key) {
                        out.insert(DagNode::ConstFn(key));
                    }
                } else if path.len() >= 2 {
                    if let Some((key, kind)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        if matches!(
                            kind,
                            SymKind::Struct | SymKind::StateBlock | SymKind::Enum | SymKind::StateMachine
                        ) {
                            out.insert(DagNode::TypeDef(key));
                        }
                    }
                }
                for a in args {
                    self.scan_expr_deps(a, scope, out);
                }
            }
            ExprKind::PathStruct {
                path,
                type_args,
                fields,
            } => {
                self.scan_path_args_deps(type_args, scope, out, false);
                if let Some((key, kind)) = self.lookup_sym_readonly(path, scope) {
                    if matches!(kind, SymKind::Struct | SymKind::StateBlock) {
                        out.insert(DagNode::TypeDef(key));
                    }
                } else if path.len() >= 2 {
                    if let Some((key, SymKind::Enum)) =
                        self.lookup_sym_readonly(&path[..path.len() - 1], scope)
                    {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
                for (_, fe, _) in fields {
                    self.scan_expr_deps(fe, scope, out);
                }
            }
            ExprKind::StructLit { name, fields } => {
                if let Some((key, kind)) =
                    self.lookup_sym_readonly(std::slice::from_ref(name), scope)
                {
                    if matches!(kind, SymKind::Struct | SymKind::StateBlock) {
                        out.insert(DagNode::TypeDef(key));
                    }
                }
                for (_, fe, _) in fields {
                    self.scan_expr_deps(fe, scope, out);
                }
            }
            ExprKind::ArrayLit { elems } => {
                for el in elems {
                    self.scan_expr_deps(el, scope, out);
                }
            }
            ExprKind::ArrayRepeat { init, count } => {
                self.scan_expr_deps(init, scope, out);
                self.scan_const_cap_deps(count, scope, out);
            }
            ExprKind::If(node) => self.scan_if_deps(node, scope, out),
            ExprKind::Match { scrutinee, arms } => {
                self.scan_expr_deps(scrutinee, scope, out);
                for arm in arms {
                    for pat in &arm.patterns {
                        self.scan_pattern_deps(pat, scope, out);
                    }
                    self.scan_expr_deps(&arm.body, scope, out);
                }
            }
            ExprKind::Block(blk) => self.scan_block_deps(blk, scope, out),
            ExprKind::Await { call } => self.scan_expr_deps(call, scope, out),
            ExprKind::With(w) => {
                self.scan_block_deps(&w.body, scope, out);
                for m in &w.methods {
                    self.scan_stmts_deps(&m.body, scope, out);
                }
            }
            ExprKind::Format { args }
            | ExprKind::EmbedBytes { args }
            | ExprKind::EmbedStr { args } => {
                for a in args {
                    self.scan_expr_deps(a, scope, out);
                }
            }
        }
    }

    // ==================== 常量值提取辅助（供精化边界、容量槽与模式匹配复用） ====================

    /// 从已求值的 `ConstDef` 中提取带符号 `i128` 标量整数（支持 `I8..I128`/`U8..U64` 及 `Bps`）。
    pub(crate) fn extract_const_int_i128(
        &self,
        const_key: &str,
        expected_width: IntWidth,
    ) -> Option<i128> {
        let cd = self.info.const_defs.get(const_key)?;
        let val = cd.evaluated.as_ref()?;
        match (cd.ty.strip_refinement(), val) {
            (Ty::Int { width, .. }, _) if width == expected_width => host_val_to_i128(val),
            (Ty::Bps { .. }, HostVal::I64(v)) if expected_width == IntWidth::I64 => Some(*v as i128),
            _ => None,
        }
    }

    /// 从已求值的 `ConstDef` 中提取精确 `Fixed` 标量值（要求单位规范键一致）。
    pub(crate) fn extract_const_fixed_i64(&self, const_key: &str, unit_key: &str) -> Option<i64> {
        let cd = self.info.const_defs.get(const_key)?;
        let val = cd.evaluated.as_ref()?;
        match (cd.ty.strip_refinement(), val) {
            (Ty::Fixed { name, .. }, HostVal::I64(v)) if name == unit_key => Some(*v),
            _ => None,
        }
    }

    /// 从已求值的 `ConstDef` 中提取非负容量整数（`U8..U64` 或非负有符号整数，供 `ConstCap` 使用）。
    pub(crate) fn extract_const_cap_u128(&self, const_key: &str) -> Option<u128> {
        let cd = self.info.const_defs.get(const_key)?;
        let val = cd.evaluated.as_ref()?;
        if !matches!(cd.ty.strip_refinement(), Ty::Int { .. }) {
            return None;
        }
        let v = host_val_to_i128(val)?;
        u128::try_from(v).ok()
    }
}

pub(crate) fn host_val_to_i128(val: &HostVal) -> Option<i128> {
    match val {
        HostVal::I8(v) => Some(*v as i128),
        HostVal::I16(v) => Some(*v as i128),
        HostVal::I32(v) => Some(*v as i128),
        HostVal::I64(v) => Some(*v as i128),
        HostVal::I128(v) => Some(*v),
        HostVal::U8(v) => Some(*v as i128),
        HostVal::U16(v) => Some(*v as i128),
        HostVal::U32(v) => Some(*v as i128),
        HostVal::U64(v) => Some(*v as i128),
        _ => None,
    }
}

enum ConstEvalErr {
    FuelExceeded,
    Trap(String),
}

fn program_uses_const_cap_path(prog: &Program) -> bool {
    fn tr_has_path(tr: &TypeRef) -> bool {
        match tr {
            TypeRef::Array(elem, cap) | TypeRef::RingBuf(elem, cap) => {
                matches!(cap, ConstCap::Path(_, _)) || tr_has_path(elem)
            }
            TypeRef::FixedStr(cap) => matches!(cap, ConstCap::Path(_, _)),
            TypeRef::Option(i) | TypeRef::Slice(i) | TypeRef::StateView(i, _) => tr_has_path(i),
            TypeRef::Result(a, b) => tr_has_path(a) || tr_has_path(b),
            TypeRef::Named { range, .. } | TypeRef::Qualified { range, .. } => range
                .as_ref()
                .is_some_and(|r| {
                    matches!(r.0.kind, ScalarBoundKind::ConstPath(_))
                        || matches!(r.1.kind, ScalarBoundKind::ConstPath(_))
                }),
            _ => false,
        }
    }
    fn path_arg_has_path(pa: &PathArg) -> bool {
        match pa {
            PathArg::Type(tr) => tr_has_path(tr),
            PathArg::ConstCap(cap) => matches!(cap, ConstCap::Path(_, _)),
        }
    }
    fn expr_has_path(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::ArrayRepeat { init, count } => {
                matches!(count, ConstCap::Path(_, _)) || expr_has_path(init)
            }
            ExprKind::PathValue { path, type_args } => {
                path.last().map(String::as_str) == Some("BYTES_LEN")
                    || type_args.iter().any(path_arg_has_path)
            }
            ExprKind::FnCall { type_args, args, .. } => {
                type_args.iter().any(tr_has_path) || args.iter().any(expr_has_path)
            }
            ExprKind::PathCall {
                type_args,
                turbofish,
                args,
                ..
            } => {
                type_args.iter().any(path_arg_has_path)
                    || turbofish.iter().any(tr_has_path)
                    || args.iter().any(expr_has_path)
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                expr_has_path(receiver) || args.iter().any(expr_has_path)
            }
            ExprKind::FieldAccess { base, .. }
            | ExprKind::Unary { expr: base, .. }
            | ExprKind::Try { expr: base }
            | ExprKind::Await { call: base } => expr_has_path(base),
            ExprKind::Index { base, index } => expr_has_path(base) || expr_has_path(index),
            ExprKind::Binary { left, right, .. }
            | ExprKind::Range {
                start: left,
                end: right,
                ..
            } => expr_has_path(left) || expr_has_path(right),
            ExprKind::StructLit { fields, .. } | ExprKind::PathStruct { fields, .. } => {
                fields.iter().any(|(_, v, _)| expr_has_path(v))
            }
            ExprKind::ArrayLit { elems }
            | ExprKind::Format { args: elems }
            | ExprKind::EmbedBytes { args: elems }
            | ExprKind::EmbedStr { args: elems } => elems.iter().any(expr_has_path),
            ExprKind::If(node) => if_has_path(node),
            ExprKind::Match { scrutinee, arms } => {
                expr_has_path(scrutinee) || arms.iter().any(|a| expr_has_path(&a.body))
            }
            ExprKind::Block(b) => {
                stmts_has_path(&b.stmts) || b.tail.as_deref().is_some_and(expr_has_path)
            }
            ExprKind::With(w) => {
                w.methods.iter().any(|m| stmts_has_path(&m.body))
                    || stmts_has_path(&w.body.stmts)
                    || w.body.tail.as_deref().is_some_and(expr_has_path)
            }
            _ => false,
        }
    }
    fn if_has_path(node: &IfNode) -> bool {
        if expr_has_path(&node.cond)
            || stmts_has_path(&node.then_block.stmts)
            || node.then_block.tail.as_deref().is_some_and(expr_has_path)
        {
            return true;
        }
        match node.else_branch.as_deref() {
            Some(ElseBranch::Block(b)) => {
                stmts_has_path(&b.stmts) || b.tail.as_deref().is_some_and(expr_has_path)
            }
            Some(ElseBranch::ElseIf(inner)) => if_has_path(inner),
            None => false,
        }
    }
    fn stmts_has_path(stmts: &[Stmt]) -> bool {
        for s in stmts {
            let hit = match s {
                Stmt::Let { ty, value, .. } => tr_has_path(ty) || expr_has_path(value),
                Stmt::Assign { target, value, .. } => {
                    expr_has_path(target) || expr_has_path(value)
                }
                Stmt::Return { value, .. } | Stmt::Expr { value, .. } => expr_has_path(value),
                Stmt::If(node) => if_has_path(node),
                Stmt::Match {
                    scrutinee, arms, ..
                } => expr_has_path(scrutinee) || arms.iter().any(|a| expr_has_path(&a.body)),
                Stmt::ForRange {
                    start, end, body, ..
                } => expr_has_path(start) || expr_has_path(end) || stmts_has_path(&body.stmts),
                Stmt::ForIter { iter, body, .. } => {
                    expr_has_path(iter) || stmts_has_path(&body.stmts)
                }
                Stmt::Break { .. } | Stmt::Continue { .. } => false,
            };
            if hit {
                return true;
            }
        }
        false
    }
    for item in &prog.items {
        match item {
            Item::Struct(s) => {
                if s.fields.iter().any(|f| tr_has_path(&f.ty)) {
                    return true;
                }
            }
            Item::StateBlock(sb) => {
                if sb.fields.iter().any(|f| tr_has_path(&f.ty)) {
                    return true;
                }
            }
            Item::Enum(e) => {
                for v in &e.variants {
                    match &v.kind {
                        EnumVariantKind::Unit => {}
                        EnumVariantKind::Tuple(ts) if ts.iter().any(tr_has_path) => return true,
                        EnumVariantKind::Struct(fs) if fs.iter().any(|f| tr_has_path(&f.ty)) => {
                            return true;
                        }
                        _ => {}
                    }
                }
            }
            Item::StateMachine(sm)
                if sm
                    .states
                    .iter()
                    .any(|s| s.fields.iter().any(|f| tr_has_path(&f.ty)))
                    || sm
                        .events
                        .iter()
                        .any(|e| e.fields.iter().any(|f| tr_has_path(&f.ty)))
                    || sm.rules.iter().any(|tr| match tr {
                        TransitionRule::On {
                            guard, field_inits, ..
                        } => {
                            guard.as_ref().is_some_and(expr_has_path)
                                || field_inits.iter().any(|(_, e, _)| expr_has_path(e))
                        }
                        TransitionRule::Deny { .. } => false,
                    }) =>
            {
                return true;
            }
            Item::Trait(t) => {
                for m in &t.methods {
                    if m.params.iter().any(|p| tr_has_path(&p.ty)) || tr_has_path(&m.ret_ty) {
                        return true;
                    }
                }
            }
            Item::Effect(e) => {
                for m in &e.methods {
                    if m.params.iter().any(|p| tr_has_path(&p.ty)) || tr_has_path(&m.ret_ty) {
                        return true;
                    }
                }
            }
            Item::Fn(f) => {
                if f.type_params
                    .iter()
                    .any(|tp| tp.bound.assoc.as_ref().is_some_and(|a| tr_has_path(&a.ty)))
                    || f.params.iter().any(|p| tr_has_path(&p.ty))
                    || tr_has_path(&f.ret_ty)
                    || f.requires.iter().any(expr_has_path)
                    || f.ensures.iter().any(expr_has_path)
                    || stmts_has_path(&f.body)
                {
                    return true;
                }
            }
            Item::Impl(im)
                if tr_has_path(&im.target_ty)
                    || im.assoc_types.iter().any(|a| tr_has_path(&a.ty))
                    || im.methods.iter().any(|m| {
                        m.params.iter().any(|p| tr_has_path(&p.ty))
                            || tr_has_path(&m.ret_ty)
                            || m.requires.iter().any(expr_has_path)
                            || m.ensures.iter().any(expr_has_path)
                            || stmts_has_path(&m.body)
                    }) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// 标准 Tarjan 强连通分量分解（输出 SCC 列表按逆拓扑序排列：依赖先于被依赖）。
fn tarjan_scc(
    nodes: &BTreeSet<DagNode>,
    adj: &BTreeMap<DagNode, BTreeSet<DagNode>>,
) -> Vec<Vec<DagNode>> {
    struct State<'a> {
        adj: &'a BTreeMap<DagNode, BTreeSet<DagNode>>,
        index: usize,
        indices: HashMap<DagNode, usize>,
        lowlink: HashMap<DagNode, usize>,
        on_stack: HashSet<DagNode>,
        stack: Vec<DagNode>,
        sccs: Vec<Vec<DagNode>>,
    }

    fn strongconnect(v: &DagNode, st: &mut State<'_>) {
        let cur = st.index;
        st.index += 1;
        st.indices.insert(v.clone(), cur);
        st.lowlink.insert(v.clone(), cur);
        st.stack.push(v.clone());
        st.on_stack.insert(v.clone());

        if let Some(neighbors) = st.adj.get(v) {
            for w in neighbors {
                if !st.indices.contains_key(w) {
                    strongconnect(w, st);
                    let wl = st.lowlink[w];
                    let vl = st.lowlink[v];
                    if wl < vl {
                        st.lowlink.insert(v.clone(), wl);
                    }
                } else if st.on_stack.contains(w) {
                    let wi = st.indices[w];
                    let vl = st.lowlink[v];
                    if wi < vl {
                        st.lowlink.insert(v.clone(), wi);
                    }
                }
            }
        }

        if st.lowlink[v] == st.indices[v] {
            let mut comp = Vec::new();
            while let Some(w) = st.stack.pop() {
                st.on_stack.remove(&w);
                let done = w == *v;
                comp.push(w);
                if done {
                    break;
                }
            }
            st.sccs.push(comp);
        }
    }

    let mut st = State {
        adj,
        index: 0,
        indices: HashMap::new(),
        lowlink: HashMap::new(),
        on_stack: HashSet::new(),
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for n in nodes {
        if !st.indices.contains_key(n) {
            strongconnect(n, &mut st);
        }
    }
    st.sccs
}
