//! 简律 (Jian) Step 1B `Checker` 扩展方法：多模块路径解析、可见性校验、冷热防火墙、非逃逸视图与 Move 所有权检查。

use crate::ast::*;
use crate::checker::{CheckCtx, Checker, SliceRoots, VarEntry};
use crate::checker_scope::{
    is_forbidden_hotfix_effect_name, ItemMeta, MoveState, SymKind, ViewKind,
};
use crate::diag::{Diagnostic, Span};
use crate::types::{OwnershipKind, Ty, TypeTables};
use std::collections::{HashMap, HashSet};

impl Checker {
    pub(crate) fn tables(&self) -> TypeTables<'_> {
        self.info.tables()
    }

    pub(crate) fn fmt_ty(&self, ty: &Ty) -> String {
        ty.display_with(&self.info.type_display)
    }

    pub(crate) fn display_key(&self, key: &str) -> String {
        self.info
            .type_display
            .get(key)
            .cloned()
            .unwrap_or_else(|| key.to_string())
    }

    pub(crate) fn type_contains_view(&self, ty: &Ty) -> bool {
        let t = self.tables();
        ty.contains_slice(t) || ty.contains_state_view(t)
    }

    pub(crate) fn type_view_kind(&self, ty: &Ty) -> Option<ViewKind> {
        let t = self.tables();
        if ty.contains_state_view(t) {
            Some(ViewKind::StateView)
        } else if ty.contains_slice(t) {
            Some(ViewKind::Slice)
        } else {
            None
        }
    }

    pub(crate) fn emit_state_view_escape(&mut self, state_key: &str, span: Span) {
        let dn = self.display_key(state_key);
        self.diags.push(
            Diagnostic::error_key(
                "E_STATE_VIEW_ESCAPE",
                "E_STATE_VIEW_ESCAPE.msg",
                &self.file,
                span,
            )
            .with_arg("state", dn)
            .with_hint_key("E_STATE_VIEW_ESCAPE.hint"),
        );
    }

    /// 校验 `StateView<S>` 与 `Slice<T>` 在类型位置（形参/局部绑定）的合法性。
    pub(crate) fn check_local_view_type(&mut self, ty: &Ty, span: Span) {
        let t = self.tables();
        if ty.contains_state_view(t) {
            if !ty.is_valid_local_state_view_type(t) {
                let s = self.extract_first_state_view_key(ty).unwrap_or_default();
                self.emit_state_view_escape(&s, span);
            }
        } else if !ty.is_valid_local_slice_type(t) {
            self.emit_slice_escape(span);
        }
    }

    /// 校验返回值、字段与容器元素中禁止任何 `Slice<T>` 或 `StateView<S>`。
    pub(crate) fn check_no_view_escape(&mut self, ty: &Ty, span: Span) {
        let t = self.tables();
        if ty.contains_state_view(t) {
            let s = self.extract_first_state_view_key(ty).unwrap_or_default();
            self.emit_state_view_escape(&s, span);
        } else if ty.contains_slice(t) {
            self.emit_slice_escape(span);
        }
    }

    pub(crate) fn extract_first_state_view_key(&self, ty: &Ty) -> Option<String> {
        match ty {
            Ty::StateView(k) => Some(k.clone()),
            Ty::Option(i)
            | Ty::Array(i, _)
            | Ty::Slice(i)
            | Ty::RingBuf(i, _)
            | Ty::HotList(i)
            | Ty::HotSet(i) => self.extract_first_state_view_key(i),
            Ty::Result(ok, err) | Ty::HotMap(ok, err) => self
                .extract_first_state_view_key(ok)
                .or_else(|| self.extract_first_state_view_key(err)),
            _ => None,
        }
    }

    /// 检查 `hotfix module` 中禁止按值出现 `StateBlock` 或 `StateMachine`（含嵌套）。
    pub(crate) fn check_hotfix_no_direct_state_value(&mut self, ty: &Ty, span: Span) {
        if self.scope.module_kind != ModuleKind::Hotfix {
            return;
        }
        if ty.contains_state_or_sm(self.tables()) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_HOTFIX_STATEFUL",
                    "E_HOTFIX_STATEFUL.direct_value.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(ty)),
            );
        }
    }

    /// 检查 `hotfix module` 禁止直接/别名/传递调用高危保留系统效应。
    pub(crate) fn check_hotfix_effect_allowed(&mut self, eff_key: &str, span: Span) {
        if self.scope.module_kind != ModuleKind::Hotfix {
            return;
        }
        let forbidden = self
            .scope
            .item_meta
            .get(eff_key)
            .map_or_else(|| is_forbidden_hotfix_effect_name(eff_key), |m| m.forbidden_in_hotfix);
        if forbidden {
            let dn = self
                .scope
                .item_meta
                .get(eff_key)
                .map_or_else(|| eff_key.to_string(), |m| m.def_name.clone());
            self.diags.push(
                Diagnostic::error_key(
                    "E_HOTFIX_FORBIDDEN_EFFECT",
                    "E_HOTFIX_FORBIDDEN_EFFECT.msg",
                    &self.file,
                    span,
                )
                .with_arg("effect", dn),
            );
        }
    }

    /// 校验字段访问可见性（读、写、构造、显式模式匹配共用）。
    pub(crate) fn check_field_visibility(
        &mut self,
        owner_key: &str,
        field_name: &str,
        field_vis: Visibility,
        span: Span,
    ) -> bool {
        if !self.scope.is_multi_module {
            return true;
        }
        if let Some(meta) = self.scope.item_meta.get(owner_key) {
            if !self.scope.can_access(meta.pkg_id, meta.mod_id, field_vis) {
                let dn = self.display_key(owner_key);
                self.diags.push(
                    Diagnostic::error_key(
                        "E_VISIBILITY_FIELD",
                        "E_VISIBILITY_FIELD.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("owner", dn)
                    .with_arg("field", field_name),
                );
                return false;
            }
        }
        true
    }

    /// 解析 1~2 段顶层符号路径（如 `Foo` 或 `alias::Foo`），自动执行跨模块可见性校验。
    pub(crate) fn resolve_symbol_head(
        &mut self,
        segments: &[String],
        span: Span,
    ) -> Option<(String, SymKind)> {
        match segments {
            [name] => {
                // 1. 优先查当前模块本地声明
                if let Some(sym) = self.scope.local_syms.get(name) {
                    return Some((sym.canonical_key.clone(), sym.kind));
                }
                // 单文件兼容兜底（不依赖 local_syms 预填充时直接按类型表查）
                if !self.scope.is_multi_module {
                    if self.info.structs.contains_key(name) {
                        return Some((name.clone(), SymKind::Struct));
                    }
                    if self.info.state_blocks.contains_key(name) {
                        return Some((name.clone(), SymKind::StateBlock));
                    }
                    if self.info.enums.contains_key(name) {
                        return Some((name.clone(), SymKind::Enum));
                    }
                    if self.info.units.contains_key(name) {
                        return Some((name.clone(), SymKind::Unit));
                    }
                    if self.info.state_machines.contains_key(name) {
                        return Some((name.clone(), SymKind::StateMachine));
                    }
                    if self.info.effect_sigs.contains_key(name) {
                        return Some((name.clone(), SymKind::Effect));
                    }
                    if self.info.fn_sigs.contains_key(name) {
                        return Some((name.clone(), SymKind::Fn));
                    }
                    if let Some(td) = self.info.traits.get(name) {
                        if !td.is_builtin {
                            return Some((name.clone(), SymKind::Trait));
                        }
                    }
                    if self.info.generic_fns.contains_key(name) {
                        return Some((name.clone(), SymKind::Fn));
                    }
                    if self.info.const_defs.contains_key(name) {
                        return Some((name.clone(), SymKind::Const));
                    }
                    if self.known_fn_keys.contains(name) {
                        return Some((name.clone(), SymKind::Fn));
                    }
                }
                // 2. 查当前模块显式导入符号（须优先于内置特征如 `Json`/`Eq`，避免 `import std::hot::Json` 被 `@derive(Json)` 遮蔽）
                if let Some(sym) = self.scope.imported_syms.get(name) {
                    return Some((sym.canonical_key.clone(), sym.kind));
                }
                if !self.scope.is_multi_module && self.info.traits.contains_key(name) {
                    return Some((name.clone(), SymKind::Trait));
                }
                // 3. 内置 Console 效应全局可用
                if name == "Console" {
                    return Some(("Console".to_string(), SymKind::Effect));
                }
                None
            }
            [alias, item_name] => {
                let target_mod = self.scope.imported_mods.get(alias)?.clone();
                let Some(sym) = target_mod.items.get(item_name) else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPORT_UNKNOWN_SYMBOL",
                            "E_IMPORT_UNKNOWN_SYMBOL.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("module", &target_mod.display_path)
                        .with_arg("symbol", item_name),
                    );
                    return None;
                };
                if !self.scope.can_access(sym.pkg_id, sym.mod_id, sym.vis) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_VISIBILITY_ITEM",
                            "E_VISIBILITY_ITEM.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("symbol", format!("{alias}::{item_name}")),
                    );
                    return None;
                }
                Some((sym.canonical_key.clone(), sym.kind))
            }
            [p0, p1, sym] if p0 == "std" && p1 == "host" => {
                let key = if sym == "Console" {
                    "Console".to_string()
                } else {
                    format!("std::host::{sym}")
                };
                let imported_here = self
                    .scope
                    .imported_mods
                    .values()
                    .any(|m| m.pkg_id == crate::std_host::STD_HOST_PKG_ID)
                    || self
                        .scope
                        .imported_syms
                        .values()
                        .any(|s| s.canonical_key == key);
                if !imported_here {
                    return None;
                }
                let meta = self.scope.item_meta.get(&key)?;
                Some((meta.canonical_key.clone(), meta.kind))
            }
            [p0, p1, sym] if p0 == "std" && p1 == "hot" => {
                let key = format!("std::hot::{sym}");
                let imported_here = self
                    .scope
                    .imported_mods
                    .values()
                    .any(|m| m.pkg_id == crate::std_hot::STD_HOT_PKG_ID)
                    || self
                        .scope
                        .imported_syms
                        .values()
                        .any(|s| s.canonical_key == key);
                if !imported_here {
                    return None;
                }
                let meta = self.scope.item_meta.get(&key)?;
                Some((meta.canonical_key.clone(), meta.kind))
            }
            _ => None,
        }
    }

    /// 解析 `uses [...]` 中的效应路径（支持 `Console`、`Log`、`alias::Log`）。
    pub(crate) fn resolve_effect_path(&mut self, segments: &[String], span: Span) -> Option<String> {
        if segments.len() == 1 && segments[0] == "Console" {
            return Some("Console".to_string());
        }
        if let Some((key, SymKind::Effect)) = self.resolve_symbol_head(segments, span) {
            return Some(key);
        }
        // 单文件模式兜底
        if !self.scope.is_multi_module
            && segments.len() == 1
            && self.info.effect_sigs.contains_key(&segments[0])
        {
            return Some(segments[0].clone());
        }
        None
    }

    /// 解析 `reads [...]` 中的冷态块路径（支持 `Book`、`alias::Book`）。
    pub(crate) fn resolve_state_block_path(
        &mut self,
        segments: &[String],
        span: Span,
    ) -> Option<String> {
        if let Some((key, kind)) = self.resolve_symbol_head(segments, span) {
            if kind == SymKind::StateBlock {
                return Some(key);
            }
            self.diags.push(
                Diagnostic::error_key(
                    "E_STATE_VIEW_NON_STATE",
                    "E_STATE_VIEW_NON_STATE.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", segments.join("::")),
            );
            return None;
        }
        self.diags.push(
            Diagnostic::error_key(
                "E_STATE_VIEW_NON_STATE",
                "E_STATE_VIEW_NON_STATE.msg",
                &self.file,
                span,
            )
            .with_arg("ty", segments.join("::")),
        );
        None
    }

    /// 解析表达式级 `Effect.method(...)` 的接收者（支持本地/导入 `Eff` 及模块限定 `alias::Eff`）。
    pub(crate) fn try_resolve_effect_receiver(
        &mut self,
        receiver: &Expr,
        env: &HashMap<String, VarEntry>,
    ) -> Option<String> {
        match &receiver.kind {
            ExprKind::Ident(name) => {
                if env.contains_key(name) {
                    return None;
                }
                if name == "Console" {
                    return Some("Console".to_string());
                }
                if let Some((key, SymKind::Effect)) =
                    self.resolve_symbol_head(std::slice::from_ref(name), receiver.span)
                {
                    return Some(key);
                }
                None
            }
            ExprKind::PathValue { path, type_args }
                if type_args.is_empty()
                    && (path.len() == 2
                        || (path.len() == 3 && path[0] == "std" && path[1] == "host")) =>
            {
                if path.len() == 3 || self.scope.imported_mods.contains_key(&path[0]) {
                    if let Some((key, SymKind::Effect)) =
                        self.resolve_symbol_head(path, receiver.span)
                    {
                        return Some(key);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// 判断表达式是否根植于某 `StateView<S>` 局部变量/形参（供 `hotfix` 借用豁免与只读投影判断）。
    pub(crate) fn expr_is_rooted_in_state_view(
        &self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Ident(name) => env
                .get(name)
                .is_some_and(|e| matches!(e.ty, Ty::StateView(_))),
            ExprKind::FieldAccess { base, .. } | ExprKind::Index { base, .. } => {
                self.expr_is_rooted_in_state_view(base, env)
            }
            _ => false,
        }
    }

    /// 提取视图派生根列表：若接收者根变量本身为 `StateView`/`Slice`，继承其全部源根；否则指向该根变量本身。
    pub(crate) fn derive_view_roots(
        &self,
        receiver: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> SliceRoots {
        match self.expr_root_var(receiver, env, ctx) {
            Some((rvid, rname, rdepth)) => {
                if let Some(entry) = env.get(&rname) {
                    if self.type_contains_view(&entry.ty) {
                        return self.effective_slice_roots(entry.var_id, &entry.slice_roots);
                    }
                }
                vec![(rvid, rname, rdepth)]
            }
            None => vec![(0, "__temp".to_string(), ctx.scope_depth + 1)],
        }
    }

    /// 按确定性优先级检查活跃视图别名冲突（先 `StateView` 后 `Slice`，闭环 m-01）。
    pub(crate) fn check_active_view_conflict(
        &mut self,
        root_vid: usize,
        root_name: &str,
        span: Span,
        active_views: &HashMap<usize, (String, ViewKind, SliceRoots)>,
        live_reads: &HashSet<usize>,
    ) -> bool {
        // 第一优先级：活跃 StateView
        for (sv_id, (sv_name, kind, sv_roots)) in active_views {
            if *kind != ViewKind::StateView || !live_reads.contains(sv_id) {
                continue;
            }
            let eff_roots = self.effective_slice_roots(*sv_id, sv_roots);
            if eff_roots.iter().any(|(rvid, _, _)| *rvid == root_vid) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STATE_VIEW_ALIAS_MUTATION",
                        "E_STATE_VIEW_ALIAS_MUTATION.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("name", root_name)
                    .with_arg("view", sv_name),
                );
                return true;
            }
        }
        // 第二优先级：活跃 Slice
        for (sv_id, (sv_name, kind, sv_roots)) in active_views {
            if *kind != ViewKind::Slice || !live_reads.contains(sv_id) {
                continue;
            }
            let eff_roots = self.effective_slice_roots(*sv_id, sv_roots);
            if eff_roots.iter().any(|(rvid, _, _)| *rvid == root_vid) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SLICE_ALIAS_MUTATION",
                        "E_SLICE_ALIAS_MUTATION.slice.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("name", root_name)
                    .with_arg("slice", sv_name),
                );
                return true;
            }
        }
        false
    }

    /// 检查根变量此刻是否正处于任意活跃只读借用期间（`for` / 同表达式临时冻结 / 活跃 `StateView` / 活跃 `Slice`）。
    pub(crate) fn is_var_actively_borrowed(
        &self,
        root_vid: usize,
        ctx: &CheckCtx<'_>,
        live_reads: &HashSet<usize>,
    ) -> bool {
        if ctx.for_frozen_roots.contains(&root_vid) {
            return true;
        }
        if ctx
            .temp_frozen_roots
            .iter()
            .any(|(vid, _, _)| *vid == root_vid)
        {
            return true;
        }
        for (sv_id, (_, _, sv_roots)) in &ctx.active_slices {
            if !live_reads.contains(sv_id) {
                continue;
            }
            let eff_roots = self.effective_slice_roots(*sv_id, sv_roots);
            if eff_roots.iter().any(|(rvid, _, _)| *rvid == root_vid) {
                return true;
            }
        }
        false
    }

    /// 读取或消费局部变量 `Ident` 时执行完整 Move 检查（闭环 C-01 / M-05 / R2-M02）。
    pub(crate) fn check_var_use_or_move(
        &mut self,
        expr_id: usize,
        name: &str,
        entry: &VarEntry,
        span: Span,
        ctx: &CheckCtx<'_>,
        consume: bool,
    ) {
        let ok = entry.ty.ownership_kind(self.tables());
        if !ok.is_move() {
            return;
        }
        if let Some(moved_sp) = self
            .move_states
            .get(&entry.var_id)
            .copied()
            .and_then(MoveState::moved_span)
        {
            self.diags.push(
                Diagnostic::error_key("E_USE_AFTER_MOVE", "E_USE_AFTER_MOVE.msg", &self.file, span)
                    .with_arg("name", name)
                    .with_arg("moved_line", moved_sp.line.to_string())
                    .with_hint_key("E_USE_AFTER_MOVE.hint"),
            );
            return;
        }
        if !consume {
            return;
        }
        if entry.is_borrowed_self {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MOVE_OUT_OF_BORROWED_SELF",
                    "E_MOVE_OUT_OF_BORROWED_SELF.msg",
                    &self.file,
                    span,
                )
                .with_arg("detail", format!("cannot move `{name}` out of read-only `self`")),
            );
            return;
        }
        if ctx.in_contract {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MOVE_IN_CONTRACT",
                    "E_MOVE_IN_CONTRACT.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", name),
            );
            return;
        }
        if self.is_var_actively_borrowed(entry.var_id, ctx, &ctx.future_reads) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MOVE_WHILE_BORROWED",
                    "E_MOVE_WHILE_BORROWED.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", name),
            );
            return;
        }
        self.move_states
            .insert(entry.var_id, MoveState::Moved(span));
        self.info.move_consume_exprs.insert(expr_id);
    }

    /// 在状态机 `when` 守卫与 `field_inits` 中对 `state.<f>` / `event.<f>` 执行统一线性 Move 与借用冻结检查。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_sm_slot_use_or_move(
        &mut self,
        expr_id: usize,
        vid: usize,
        slot_key: &str,
        ty: &Ty,
        span: Span,
        ctx: &CheckCtx<'_>,
        consume: bool,
    ) {
        if !ty.ownership_kind(self.tables()).is_move() {
            return;
        }
        if let Some(moved_sp) = self
            .move_states
            .get(&vid)
            .copied()
            .and_then(MoveState::moved_span)
        {
            self.diags.push(
                Diagnostic::error_key(
                    "E_USE_AFTER_MOVE",
                    "E_USE_AFTER_MOVE.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", slot_key)
                .with_arg("moved_line", moved_sp.line.to_string())
                .with_hint_key("E_USE_AFTER_MOVE.hint"),
            );
            return;
        }
        if !consume {
            return;
        }
        if ctx.in_sm_guard {
            self.diags.push(
                Diagnostic::error_key("E_MOVE_IN_GUARD", "E_MOVE_IN_GUARD.msg", &self.file, span)
                    .with_arg("name", slot_key),
            );
            return;
        }
        if vid != 0 && self.is_var_actively_borrowed(vid, ctx, &ctx.future_reads) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MOVE_WHILE_BORROWED",
                    "E_MOVE_WHILE_BORROWED.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", slot_key),
            );
            return;
        }
        if vid != 0 {
            self.move_states.insert(vid, MoveState::Moved(span));
        }
        self.info.move_consume_exprs.insert(expr_id);
    }

    /// 检查容器元素类型是否合法（禁止任何复合 `MoveLinear` 类型装入 `Array`/`Slice`/`RingBuf`，闭环 R2-M02）。
    pub(crate) fn check_container_elem_not_linear(&mut self, elem_ty: &Ty, span: Span) {
        if elem_ty.ownership_kind(self.tables()) == OwnershipKind::MoveLinear {
            self.diags.push(
                Diagnostic::error_key(
                    "E_SM_IN_CONTAINER_FORBIDDEN",
                    "E_SM_IN_CONTAINER_FORBIDDEN.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(elem_ty)),
            );
        }
    }

    /// 校验在 `continue` 或循环尾部回边时，外层原本存活的 Move 变量不得处于已移动态（闭环 T4-12）。
    pub(crate) fn check_loop_backedge_moves(
        &mut self,
        outer_live: &[(usize, String)],
        span: Span,
    ) {
        for (vid, name) in outer_live {
            if let Some(st) = self.move_states.get(vid).copied() {
                if st.moved_span().is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_USE_AFTER_MOVE_IN_LOOP",
                            "E_USE_AFTER_MOVE_IN_LOOP.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("name", name),
                    );
                }
            }
        }
    }

    /// 检查 `ensures` 引用的形参在当前 `return` 路径上未被移动（闭环 T4-17）。
    pub(crate) fn check_ensures_params_still_live(
        &mut self,
        ctx: &CheckCtx<'_>,
        span: Span,
    ) {
        for (vid, pname) in &ctx.ensures_param_vids {
            if self
                .move_states
                .get(vid)
                .copied()
                .and_then(MoveState::moved_span)
                .is_some()
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ENSURES_MOVED_PARAM",
                        "E_ENSURES_MOVED_PARAM.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("name", pname),
                );
            }
        }
    }

    /// 判断 `match` 的全部模式分支是否都不绑定任何 Move 类型变量（决定只读借用 vs 消费）。
    pub(crate) fn match_arms_bind_any_move(
        &self,
        scrut_ty: &Ty,
        arms: &[MatchArm],
    ) -> bool {
        let t = self.tables();
        if !scrut_ty.ownership_kind(t).is_move() {
            return false;
        }
        for arm in arms {
            for pat in &arm.patterns {
                if self.pat_binds_any_move(pat, scrut_ty) {
                    return true;
                }
            }
        }
        false
    }

    fn pat_binds_any_move(&self, pat: &Pattern, base_ty: &Ty) -> bool {
        let t = self.tables();
        match &pat.kind {
            PatternKind::Wildcard
            | PatternKind::Bool(_)
            | PatternKind::Scalar(_)
            | PatternKind::ScalarRange { .. }
            | PatternKind::VariantUnit { .. } => false,
            PatternKind::Binding(_) => base_ty.ownership_kind(t).is_move(),
            PatternKind::VariantTuple { path, pats } => {
                let sub_tys = self.peek_tuple_pat_sub_tys(path, base_ty);
                pats.iter()
                    .enumerate()
                    .any(|(i, p)| sub_tys.get(i).is_some_and(|st| self.pat_binds_any_move(p, st)))
            }
            PatternKind::Struct { fields, .. } | PatternKind::VariantStruct { fields, .. } => {
                let fmap = self.peek_struct_pat_field_tys(&pat.kind, base_ty);
                fields
                    .iter()
                    .any(|(fnm, fp, _)| fmap.get(fnm).is_some_and(|ft| self.pat_binds_any_move(fp, ft)))
            }
        }
    }

    fn peek_tuple_pat_sub_tys(&self, path: &[String], base_ty: &Ty) -> Vec<Ty> {
        if path.len() == 2 && path[0] == "Option" && path[1] == "Some" {
            if let Ty::Option(inner) = base_ty {
                return vec![(**inner).clone()];
            }
        }
        if path.len() == 2 && path[0] == "Result" {
            if let Ty::Result(ok, err) = base_ty {
                return if path[1] == "Ok" {
                    vec![(**ok).clone()]
                } else {
                    vec![(**err).clone()]
                };
            }
        }
        if let Ty::Enum(ename) = base_ty {
            if let Some(vname) = path.last() {
                if let Some(ed) = self.info.enums.get(ename) {
                    if let Some(v) = ed.variants.iter().find(|v| &v.name == vname) {
                        if let crate::types::EnumVariantDefKind::Tuple(ts) = &v.kind {
                            return ts.clone();
                        }
                    }
                }
            }
        }
        vec![]
    }

    fn peek_struct_pat_field_tys(&self, kind: &PatternKind, base_ty: &Ty) -> HashMap<String, Ty> {
        let mut map = HashMap::new();
        match base_ty {
            Ty::Struct(sname) => {
                if let Some(sd) = self.info.structs.get(sname) {
                    for (n, ty) in &sd.fields {
                        map.insert(n.clone(), ty.clone());
                    }
                }
            }
            Ty::StateBlock(sname) => {
                if let Some(sb) = self.info.state_blocks.get(sname) {
                    for (n, ty) in &sb.fields {
                        map.insert(n.clone(), ty.clone());
                    }
                }
            }
            Ty::Enum(ename) => {
                if let PatternKind::VariantStruct { path, .. } = kind {
                    if let Some(vname) = path.last() {
                        if let Some(ed) = self.info.enums.get(ename) {
                            if let Some(v) = ed.variants.iter().find(|v| &v.name == vname) {
                                if let crate::types::EnumVariantDefKind::Struct(fs) = &v.kind {
                                    for (n, ty) in fs {
                                        map.insert(n.clone(), ty.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ty::StateMachine(sm_key) => {
                if let PatternKind::VariantStruct { path, .. } = kind {
                    if let Some(sname) = path.last() {
                        if let Some(sm) = self.info.state_machines.get(sm_key) {
                            if let Some((_, fs, _)) = sm.states.iter().find(|(n, _, _)| n == sname) {
                                for (n, ty) in fs {
                                    map.insert(n.clone(), ty.clone());
                                }
                            }
                        }
                    }
                }
            }
            Ty::StateMachineEvent(sm_key) => {
                if let PatternKind::VariantStruct { path, .. } = kind {
                    if let Some(ename) = path.last() {
                        if let Some(sm) = self.info.state_machines.get(sm_key) {
                            if let Some((_, fs)) = sm.events.iter().find(|(n, _)| n == ename) {
                                for (n, ty) in fs {
                                    map.insert(n.clone(), ty.clone());
                                }
                            }
                        }
                    }
                }
            }
            Ty::StateMachineError(_) => {
                if let PatternKind::VariantStruct { path, .. } = kind {
                    if let Some(vname) = path.last() {
                        match vname.as_str() {
                            "Denied" | "NoMatchingGuard" => {
                                map.insert("state".to_string(), Ty::Str);
                                map.insert("event".to_string(), Ty::Str);
                            }
                            "TerminalState" => {
                                map.insert("state".to_string(), Ty::Str);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
        map
    }

    /// 供 `project_check` 复用的通用多模块类型名查表辅助（把本地未限定类型名补齐前缀）。
    pub(crate) fn register_item_meta(&mut self, meta: ItemMeta) {
        self.scope.item_meta.insert(meta.canonical_key.clone(), meta);
    }

    /// 供外层调用：返回左值路径最深层的字段名提示文本（用于 `E_PARTIAL_MOVE_FORBIDDEN`）。
    pub(crate) fn format_place_label(expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::Ident(n) => n.clone(),
            ExprKind::FieldAccess { base, field } => {
                format!("{}.{field}", Self::format_place_label(base))
            }
            ExprKind::Index { base, .. } => format!("{}[...]", Self::format_place_label(base)),
            ExprKind::StateField { field } => format!("state.{field}"),
            ExprKind::EventField { field } => format!("event.{field}"),
            _ => "<expr>".to_string(),
        }
    }

    /// 把 `active_slices` 里的 `(vid, name, depth)` 同步至 `rebound_slice_roots`（供 `StateView` / `Slice` 复用）。
    pub(crate) fn merge_view_roots_after_branch(
        outer_env: &mut HashMap<String, VarEntry>,
        active: &mut HashMap<usize, (String, ViewKind, SliceRoots)>,
        branch_env: &HashMap<String, VarEntry>,
        tables: TypeTables<'_>,
    ) {
        for (name, o_entry) in outer_env.iter_mut() {
            if let Some(b_entry) = branch_env.get(name) {
                if b_entry.var_id == o_entry.var_id && !b_entry.slice_roots.is_empty() {
                    let mut changed = false;
                    for root in &b_entry.slice_roots {
                        if !o_entry
                            .slice_roots
                            .iter()
                            .any(|r| r.0 == root.0 && r.2 == root.2)
                        {
                            o_entry.slice_roots.push(root.clone());
                            changed = true;
                        }
                    }
                    if changed {
                        let vk = if o_entry.ty.contains_state_view(tables) {
                            ViewKind::StateView
                        } else {
                            ViewKind::Slice
                        };
                        active.insert(o_entry.var_id, (name.clone(), vk, o_entry.slice_roots.clone()));
                    }
                }
            }
        }
    }
}
