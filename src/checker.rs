//! 简律 (Jian) Step 1A 静态类型、精化、定点量纲、模式匹配与非逃逸 `Slice` 检查器。

use crate::ast::*;
use crate::checker_pat::{
    bindings_signature, collect_outer_slice_rebind_sources_in_block,
    collect_read_var_ids_in_assign_target_indices, collect_read_var_ids_in_block,
    collect_read_var_ids_in_expr, collect_read_var_ids_in_if_branches,
    collect_read_var_ids_in_match_arms, collect_read_var_ids_in_stmts_and_tail, is_useful,
    witness_missing, NormPat,
};
use crate::diag::{Diagnostic, Span};
use crate::types::{
    fold_signed_u128, parse_fixed_scaled_i64, EnumDef, EnumVariantDef, EnumVariantDefKind,
    FixedLitError, FoldedConst, IntWidth, StructDef, Ty, TypeInfo, UnitDef, MAX_CONTAINER_CAP,
    MAX_FIXED_SCALE, MAX_FIXED_STR_CAP, MAX_STACK_TYPE_BYTES,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

pub fn check_program(file: &str, prog: &Program) -> Vec<Diagnostic> {
    check_program_with_info(file, prog).0
}

pub fn check_program_with_info(file: &str, prog: &Program) -> (Vec<Diagnostic>, TypeInfo) {
    let mut info = TypeInfo::default();
    // 预注册三个金融标准 `10^8` 定点单位
    for (name, suf) in [("Price", "px"), ("Qty", "qty"), ("Notional", "nt")] {
        info.units.insert(
            name.to_string(),
            UnitDef {
                name: name.to_string(),
                scale: 8,
                suffix: Some(suf.to_string()),
                builtin: true,
            },
        );
        info.unit_suffixes.insert(suf.to_string(), name.to_string());
    }
    // 预注册内置终端副作用 Console
    let mut console_methods = HashMap::new();
    console_methods.insert("println".to_string(), (vec![Ty::Str], Ty::i64()));
    console_methods.insert("print".to_string(), (vec![Ty::Str], Ty::i64()));
    info.effect_sigs
        .insert("Console".to_string(), console_methods);

    let mut c = Checker {
        file: file.to_string(),
        info,
        diags: Vec::new(),
        type_names: HashSet::new(),
        cyclic_types: HashSet::new(),
        next_var_id: 1,
        rebound_slice_roots: HashMap::new(),
    };
    c.collect_sigs(prog);
    c.check_items(prog);
    (c.diags, c.info)
}

/// Slice 底层根绑定：`var_id`（唯一绑定号，0 保留给临时值）、变量名、声明作用域深度。
type SliceRoot = (usize, String, usize);
type SliceRoots = Vec<SliceRoot>;
type ExprCheckRes = Option<(Ty, SliceRoots)>;
type PlaceInspectRes = Option<(Ty, bool, Option<(usize, String)>)>;

#[derive(Clone, Debug)]
struct VarEntry {
    var_id: usize,
    ty: Ty,
    mutable: bool,
    scope_depth: usize,
    /// 若该变量携带 `Slice<T>` 或 `Option<Slice<T>>`，记录其底层根变量及声明作用域深度。
    slice_roots: SliceRoots,
}

#[derive(Clone)]
struct CheckCtx<'a> {
    fn_name: String,
    ret_ty: Ty,
    allowed_effects: HashSet<String>,
    in_pure_predicate: bool,
    loop_depth: usize,
    scope_depth: usize,
    /// 外层块、后续同级子表达式或包围 `for` 循环体内后续可能读取的变量 `VarId` 集合。
    future_reads: HashSet<usize>,
    /// 当前正在执行 `for item in coll` 迭代的容器根变量 `VarId` 集合。
    for_frozen_roots: HashSet<usize>,
    /// 所有当前处于词法存活期的 `Slice` 变量绑定映射：`slice_var_id -> (展示名, 根绑定列表)`（不受内层同名遮蔽影响）。
    active_slices: HashMap<usize, (String, SliceRoots)>,
    /// 同一复合表达式内先求值子表达式产生并滞留在求值栈上的借用根：`(root_var_id, 展示名)`。
    temp_frozen_roots: Vec<(usize, String)>,
    state_fields: Option<(&'a str, &'a HashMap<String, Ty>)>,
    event_fields: Option<(&'a str, &'a HashMap<String, Ty>)>,
}

struct Checker {
    file: String,
    info: TypeInfo,
    diags: Vec<Diagnostic>,
    type_names: HashSet<String>,
    cyclic_types: HashSet<String>,
    next_var_id: usize,
    /// 函数级可变 `Slice` 跨分支 / 值块 / 循环回边累积重绑根表：`slice_var_id -> 累积根列表`。
    rebound_slice_roots: HashMap<usize, SliceRoots>,
}

fn is_reserved_type_name(name: &str) -> bool {
    matches!(
        name,
        "Unit"
            | "Bool"
            | "Str"
            | "Int"
            | "I8"
            | "I16"
            | "I32"
            | "I64"
            | "I128"
            | "U8"
            | "U16"
            | "U32"
            | "U64"
            | "Price"
            | "Qty"
            | "Notional"
            | "Bps"
            | "Option"
            | "Result"
            | "Array"
            | "Slice"
            | "FixedStr"
            | "RingBuf"
            | "Fixed"
            | "Never"
    )
}

impl Checker {
    fn register_type_name(&mut self, name: &str, span: Span) -> bool {
        if is_reserved_type_name(name) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_RESERVED_TYPE_NAME",
                    "E_RESERVED_TYPE_NAME.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", name)
                .with_symbol(name),
            );
            return false;
        }
        if !self.type_names.insert(name.to_string()) {
            self.diags.push(
                Diagnostic::error_key("E_DUP_TYPE", "E_DUP_TYPE.msg", &self.file, span)
                    .with_arg("name", name)
                    .with_symbol(name),
            );
            return false;
        }
        true
    }

    fn collect_sigs(&mut self, prog: &Program) {
        // 1a. 先收集全部类型名（unit / struct / enum），允许结构体与枚举任意相互引用
        for item in &prog.items {
            match item {
                Item::Unit(u) => {
                    if !self.register_type_name(&u.name, u.span) {
                        continue;
                    }
                    let scale = if u.scale > MAX_FIXED_SCALE as u128 {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_FIXED_SCALE",
                                "E_INVALID_FIXED_SCALE.msg",
                                &self.file,
                                u.scale_span,
                            )
                            .with_arg("scale", u.scale.to_string())
                            .with_arg("max", MAX_FIXED_SCALE.to_string()),
                        );
                        8u8
                    } else {
                        u.scale as u8
                    };
                    let mut final_suffix = None;
                    if let Some((ref tag, tsp)) = u.suffix {
                        if IntWidth::from_suffix(tag).is_some()
                            || self.info.unit_suffixes.contains_key(tag)
                        {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_UNIT_SUFFIX",
                                    "E_DUP_UNIT_SUFFIX.msg",
                                    &self.file,
                                    tsp,
                                )
                                .with_arg("suffix", tag)
                                .with_symbol(tag),
                            );
                        } else {
                            self.info.unit_suffixes.insert(tag.clone(), u.name.clone());
                            final_suffix = Some(tag.clone());
                        }
                    }
                    self.info.units.insert(
                        u.name.clone(),
                        UnitDef {
                            name: u.name.clone(),
                            scale,
                            suffix: final_suffix,
                            builtin: false,
                        },
                    );
                }
                Item::Struct(s) => {
                    if self.register_type_name(&s.name, s.span) {
                        self.info.structs.insert(
                            s.name.clone(),
                            StructDef {
                                name: s.name.clone(),
                                fields: Vec::new(),
                            },
                        );
                    }
                }
                Item::Enum(e) if self.register_type_name(&e.name, e.span) => {
                    self.info.enums.insert(
                        e.name.clone(),
                        EnumDef {
                            name: e.name.clone(),
                            variants: Vec::new(),
                        },
                    );
                }
                _ => {}
            }
        }

        // 1b. 填充 struct / enum 字段与变体类型（先跳过大小校验，待环检测完成后统一校验栈尺寸）
        for item in &prog.items {
            match item {
                Item::Struct(s) => {
                    if !self.info.structs.contains_key(&s.name) {
                        continue;
                    }
                    let mut seen = HashSet::new();
                    let mut fields = Vec::new();
                    for f in &s.fields {
                        if !seen.insert(f.name.clone()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_FIELD",
                                    "E_DUP_FIELD.msg",
                                    &self.file,
                                    f.span,
                                )
                                .with_arg("owner", &s.name)
                                .with_arg("field", &f.name),
                            );
                            continue;
                        }
                        if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
                            fields.push((f.name.clone(), ty));
                        }
                    }
                    if let Some(sd) = self.info.structs.get_mut(&s.name) {
                        sd.fields = fields;
                    }
                }
                Item::Enum(e) => {
                    if !self.info.enums.contains_key(&e.name) {
                        continue;
                    }
                    let mut seen_v = HashSet::new();
                    let mut variants = Vec::new();
                    for v in &e.variants {
                        if !seen_v.insert(v.name.clone()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_VARIANT",
                                    "E_DUP_VARIANT.msg",
                                    &self.file,
                                    v.span,
                                )
                                .with_arg("enum_name", &e.name)
                                .with_arg("variant", &v.name),
                            );
                            continue;
                        }
                        let kind = match &v.kind {
                            EnumVariantKind::Unit => EnumVariantDefKind::Unit,
                            EnumVariantKind::Tuple(tys) => {
                                let mut resolved = Vec::new();
                                for tr in tys {
                                    if let Some(t) =
                                        self.resolve_type(tr, tr.span_opt().unwrap_or(v.span), false)
                                    {
                                        resolved.push(t);
                                    }
                                }
                                EnumVariantDefKind::Tuple(resolved)
                            }
                            EnumVariantKind::Struct(fs) => {
                                let mut seen_f = HashSet::new();
                                let mut rfields = Vec::new();
                                for f in fs {
                                    if !seen_f.insert(f.name.clone()) {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_DUP_FIELD",
                                                "E_DUP_FIELD.msg",
                                                &self.file,
                                                f.span,
                                            )
                                            .with_arg("owner", format!("{}::{}", e.name, v.name))
                                            .with_arg("field", &f.name),
                                        );
                                        continue;
                                    }
                                    if let Some(t) = self.resolve_type(&f.ty, f.span, false) {
                                        rfields.push((f.name.clone(), t));
                                    }
                                }
                                EnumVariantDefKind::Struct(rfields)
                            }
                        };
                        variants.push(EnumVariantDef {
                            name: v.name.clone(),
                            kind,
                        });
                    }
                    if let Some(ed) = self.info.enums.get_mut(&e.name) {
                        ed.variants = variants;
                    }
                }
                _ => {}
            }
        }

        // 1c. 校验 struct/enum 字段中禁止任何间接/直接包含 Slice<T>（contains_slice 归纳规则）
        for item in &prog.items {
            match item {
                Item::Struct(s) => {
                    if let Some(sd) = self.info.structs.get(&s.name).cloned() {
                        for (idx, (_, fty)) in sd.fields.iter().enumerate() {
                            if fty.contains_slice(&self.info.structs, &self.info.enums) {
                                let sp = s.fields.get(idx).map_or(s.span, |f| f.span);
                                self.emit_slice_escape(sp);
                            }
                        }
                    }
                }
                Item::Enum(e) => {
                    if let Some(ed) = self.info.enums.get(&e.name).cloned() {
                        for (vidx, v) in ed.variants.iter().enumerate() {
                            let vsp = e.variants.get(vidx).map_or(e.span, |vd| vd.span);
                            match &v.kind {
                                EnumVariantDefKind::Unit => {}
                                EnumVariantDefKind::Tuple(ts) => {
                                    for t in ts {
                                        if t.contains_slice(&self.info.structs, &self.info.enums) {
                                            self.emit_slice_escape(vsp);
                                        }
                                    }
                                }
                                EnumVariantDefKind::Struct(fs) => {
                                    for (_, t) in fs {
                                        if t.contains_slice(&self.info.structs, &self.info.enums) {
                                            self.emit_slice_escape(vsp);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 1d. 递归类型三色 DFS 环检测 + 静态栈尺寸 256KB 校验
        self.detect_recursive_types(prog);
        for item in &prog.items {
            match item {
                Item::Struct(s) if !self.cyclic_types.contains(&s.name) => {
                    self.check_stack_size(&Ty::Struct(s.name.clone()), s.span);
                }
                Item::Enum(e) if !self.cyclic_types.contains(&e.name) => {
                    self.check_stack_size(&Ty::Enum(e.name.clone()), e.span);
                }
                _ => {}
            }
        }

        // 1e. 收集 effect / fn / state machine 顶层签名
        let mut sm_names = HashSet::new();
        for item in &prog.items {
            match item {
                Item::Effect(e) => {
                    if self.info.effect_sigs.contains_key(&e.name) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DUP_EFFECT",
                                "E_DUP_EFFECT.msg",
                                &self.file,
                                e.span,
                            )
                            .with_arg("name", &e.name)
                            .with_symbol(&e.name),
                        );
                        continue;
                    }
                    let mut methods = HashMap::new();
                    for m in &e.methods {
                        let mut p_tys = Vec::new();
                        for p in &m.params {
                            if let Some(ty) = self.resolve_type(&p.ty, p.span, true) {
                                if !ty.is_valid_local_slice_type(
                                    &self.info.structs,
                                    &self.info.enums,
                                ) {
                                    self.emit_slice_escape(p.span);
                                }
                                p_tys.push(ty);
                            }
                        }
                        let ret_ty = self
                            .resolve_type(&m.ret_ty, m.span, true)
                            .unwrap_or(Ty::Unit);
                        if ret_ty.contains_slice(&self.info.structs, &self.info.enums) {
                            self.emit_slice_escape(m.span);
                        }
                        if methods.contains_key(&m.name) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_EFFECT_METHOD",
                                    "E_DUP_EFFECT_METHOD.msg",
                                    &self.file,
                                    m.span,
                                )
                                .with_arg("effect", &e.name)
                                .with_arg("method", &m.name),
                            );
                        } else {
                            methods.insert(m.name.clone(), (p_tys, ret_ty));
                        }
                    }
                    self.info.effect_sigs.insert(e.name.clone(), methods);
                }
                Item::Fn(f) => {
                    if self.info.fn_sigs.contains_key(&f.name) {
                        self.diags.push(
                            Diagnostic::error_key("E_DUP_FN", "E_DUP_FN.msg", &self.file, f.span)
                                .with_arg("name", &f.name)
                                .with_symbol(&f.name),
                        );
                        continue;
                    }
                    let mut p_tys = Vec::new();
                    for p in &f.params {
                        let ty = self
                            .resolve_type(&p.ty, p.span, true)
                            .unwrap_or(Ty::i64());
                        if !ty.is_valid_local_slice_type(&self.info.structs, &self.info.enums) {
                            self.emit_slice_escape(p.span);
                        }
                        p_tys.push(ty);
                    }
                    let ret_ty = self
                        .resolve_type(&f.ret_ty, f.span, true)
                        .unwrap_or(Ty::Unit);
                    if ret_ty.contains_slice(&self.info.structs, &self.info.enums) {
                        self.emit_slice_escape(f.span);
                    }
                    let effs: Vec<String> = f.effects.iter().map(|(e, _)| e.clone()).collect();
                    self.info.fn_sigs.insert(f.name.clone(), (p_tys, ret_ty, effs));
                }
                Item::StateMachine(sm) if !sm_names.insert(sm.name.clone()) => {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_SM", "E_DUP_SM.msg", &self.file, sm.span)
                            .with_arg("name", &sm.name)
                            .with_symbol(&sm.name),
                    );
                }
                _ => {}
            }
        }
    }

    fn alloc_var_id(&mut self) -> usize {
        let id = self.next_var_id;
        self.next_var_id += 1;
        id
    }

    fn visible_var_ids(env: &HashMap<String, VarEntry>) -> HashMap<String, usize> {
        env.iter().map(|(k, v)| (k.clone(), v.var_id)).collect()
    }

    fn ctx_with_extra_exprs<'a>(
        &self,
        ctx: &CheckCtx<'a>,
        env: &HashMap<String, VarEntry>,
        extra: &[Expr],
    ) -> CheckCtx<'a> {
        if extra.is_empty() {
            return ctx.clone();
        }
        let mut out = ctx.clone();
        let vis = Self::visible_var_ids(env);
        for e in extra {
            collect_read_var_ids_in_expr(e, &vis, &mut out.future_reads);
        }
        out
    }

    fn ctx_with_extra_expr_refs<'a>(
        &self,
        ctx: &CheckCtx<'a>,
        env: &HashMap<String, VarEntry>,
        extra: &[&Expr],
    ) -> CheckCtx<'a> {
        if extra.is_empty() {
            return ctx.clone();
        }
        let mut out = ctx.clone();
        let vis = Self::visible_var_ids(env);
        for e in extra {
            collect_read_var_ids_in_expr(e, &vis, &mut out.future_reads);
        }
        out
    }

    fn freeze_if_slice(&self, ctx: &mut CheckCtx<'_>, ty: &Ty, roots: &SliceRoots) {
        if ty.contains_slice(&self.info.structs, &self.info.enums) {
            for (rvid, rname, _) in roots {
                if *rvid != 0 {
                    ctx.temp_frozen_roots.push((*rvid, rname.clone()));
                }
            }
        }
    }

    fn effective_slice_roots(&self, var_id: usize, base: &SliceRoots) -> SliceRoots {
        let mut out = base.clone();
        if let Some(extra) = self.rebound_slice_roots.get(&var_id) {
            for root in extra {
                if !out.iter().any(|r| r.0 == root.0 && r.2 == root.2) {
                    out.push(root.clone());
                }
            }
        }
        out
    }

    fn record_rebound_slice_roots(&mut self, var_id: usize, roots: &SliceRoots) -> bool {
        let entry = self.rebound_slice_roots.entry(var_id).or_default();
        let mut changed = false;
        for root in roots {
            if !entry.iter().any(|r| r.0 == root.0 && r.2 == root.2) {
                entry.push(root.clone());
                changed = true;
            }
        }
        changed
    }

    /// 预合入循环体内对外层可变 `Slice` 变量的全部重绑源，确保循环回边前半段也能感知后半段新借用的数组根。
    fn premerge_loop_slice_rebinds(
        &mut self,
        body: &Block,
        env: &HashMap<String, VarEntry>,
        loop_var: Option<&str>,
        active_slices: &mut HashMap<usize, (String, SliceRoots)>,
    ) {
        let outer_slice_vids: HashSet<usize> = env
            .values()
            .filter(|e| e.ty.contains_slice(&self.info.structs, &self.info.enums))
            .map(|e| e.var_id)
            .collect();
        if outer_slice_vids.is_empty() {
            return;
        }
        let mut outer_vis = Self::visible_var_ids(env);
        if let Some(vname) = loop_var {
            outer_vis.remove(vname);
        }
        let rebinds =
            collect_outer_slice_rebind_sources_in_block(body, &outer_vis, &outer_slice_vids);
        if rebinds.is_empty() {
            return;
        }
        let outer_by_vid: HashMap<usize, (&String, &VarEntry)> =
            env.iter().map(|(k, v)| (v.var_id, (k, v))).collect();

        // 传递闭包迭代（受 `outer_slice_vids.len() + 1` 上界保护，覆盖 `s2 = b.as_slice(); s = s2;` 链式重绑）
        for _ in 0..=outer_slice_vids.len() {
            let mut changed = false;
            for (&target_vid, src_vids) in &rebinds {
                let mut add_roots: SliceRoots = Vec::new();
                for &src_vid in src_vids {
                    if let Some(&(sname, sentry)) = outer_by_vid.get(&src_vid) {
                        if sentry.ty.contains_slice(&self.info.structs, &self.info.enums) {
                            let eff = self.effective_slice_roots(src_vid, &sentry.slice_roots);
                            add_roots.extend(eff);
                        } else if sentry.ty.contains_array(&self.info.structs) {
                            add_roots.push((src_vid, sname.clone(), sentry.scope_depth));
                        }
                    }
                }
                if !add_roots.is_empty() && self.record_rebound_slice_roots(target_vid, &add_roots)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.sync_env_active_slices(env, active_slices);
    }

    fn sync_env_active_slices(
        &self,
        env: &HashMap<String, VarEntry>,
        active: &mut HashMap<usize, (String, SliceRoots)>,
    ) {
        // 1. 刷新已存在的全部外层（含被内层同名遮蔽的）Slice 根集合
        for (&sv_id, (_, sv_roots)) in active.iter_mut() {
            if let Some(extra) = self.rebound_slice_roots.get(&sv_id) {
                for root in extra {
                    if !sv_roots.iter().any(|r| r.0 == root.0 && r.2 == root.2) {
                        sv_roots.push(root.clone());
                    }
                }
            }
        }
        // 2. 同步当前可见 env 中的 Slice 变量及其累积重绑根
        for (vname, entry) in env {
            if entry.ty.contains_slice(&self.info.structs, &self.info.enums) {
                let eff = self.effective_slice_roots(entry.var_id, &entry.slice_roots);
                active.insert(entry.var_id, (vname.clone(), eff));
            }
        }
    }

    fn merge_outer_slice_roots(
        outer_env: &mut HashMap<String, VarEntry>,
        active: &mut HashMap<usize, (String, SliceRoots)>,
        branch_env: &HashMap<String, VarEntry>,
    ) {
        for (name, o_entry) in outer_env.iter_mut() {
            if let Some(b_entry) = branch_env.get(name) {
                if b_entry.var_id == o_entry.var_id && !b_entry.slice_roots.is_empty() {
                    let mut changed = false;
                    for root in &b_entry.slice_roots {
                        if !o_entry.slice_roots.iter().any(|r| r.0 == root.0 && r.2 == root.2) {
                            o_entry.slice_roots.push(root.clone());
                            changed = true;
                        }
                    }
                    if changed {
                        active.insert(o_entry.var_id, (name.clone(), o_entry.slice_roots.clone()));
                    }
                }
            }
        }
    }

    fn emit_invalid_path_type_args(
        &mut self,
        type_name: &str,
        expected: &str,
        found_len: usize,
        span: Span,
    ) {
        self.diags.push(
            Diagnostic::error_key(
                "E_TYPE_MISMATCH",
                "E_TYPE_MISMATCH.assign.msg",
                &self.file,
                span,
            )
            .with_arg("context", format!("{type_name}<...>"))
            .with_arg("expected", expected)
            .with_arg("found", format!("{found_len} type argument(s)")),
        );
    }

    fn emit_slice_escape(&mut self, span: Span) {
        self.diags.push(
            Diagnostic::error_key("E_SLICE_ESCAPE", "E_SLICE_ESCAPE.msg", &self.file, span)
                .with_hint_key("E_SLICE_ESCAPE.hint"),
        );
    }

    fn detect_recursive_types(&mut self, prog: &Program) {
        let mut spans: HashMap<String, Span> = HashMap::new();
        for item in &prog.items {
            match item {
                Item::Struct(s) => {
                    spans.insert(s.name.clone(), s.span);
                }
                Item::Enum(e) => {
                    spans.insert(e.name.clone(), e.span);
                }
                _ => {}
            }
        }

        // 0 = 未访问, 1 = 访问中, 2 = 已完成
        let mut color: HashMap<String, u8> = HashMap::new();
        let all_names: Vec<String> = spans.keys().cloned().collect();
        for name in all_names {
            if color.get(&name).copied().unwrap_or(0) == 0 {
                self.dfs_type_cycle(&name, &mut color, &spans);
            }
        }
    }

    fn collect_type_deps(ty: &Ty, deps: &mut Vec<String>) {
        match ty {
            Ty::Struct(n) | Ty::Enum(n) => deps.push(n.clone()),
            Ty::Option(inner) | Ty::Array(inner, _) | Ty::RingBuf(inner, _) => {
                Self::collect_type_deps(inner, deps);
            }
            Ty::Result(ok, err) => {
                Self::collect_type_deps(ok, deps);
                Self::collect_type_deps(err, deps);
            }
            _ => {}
        }
    }

    fn dfs_type_cycle(
        &mut self,
        node: &str,
        color: &mut HashMap<String, u8>,
        spans: &HashMap<String, Span>,
    ) -> bool {
        color.insert(node.to_string(), 1);
        let mut deps = Vec::new();
        if let Some(sd) = self.info.structs.get(node) {
            for (_, fty) in &sd.fields {
                Self::collect_type_deps(fty, &mut deps);
            }
        } else if let Some(ed) = self.info.enums.get(node) {
            for v in &ed.variants {
                match &v.kind {
                    EnumVariantDefKind::Unit => {}
                    EnumVariantDefKind::Tuple(ts) => {
                        for t in ts {
                            Self::collect_type_deps(t, &mut deps);
                        }
                    }
                    EnumVariantDefKind::Struct(fs) => {
                        for (_, t) in fs {
                            Self::collect_type_deps(t, &mut deps);
                        }
                    }
                }
            }
        }

        let mut in_cycle = false;
        for dep in deps {
            match color.get(&dep).copied().unwrap_or(0) {
                1 => {
                    in_cycle = true;
                    if self.cyclic_types.insert(node.to_string()) {
                        let sp = spans.get(node).copied().unwrap_or_default();
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_RECURSIVE_TYPE",
                                "E_RECURSIVE_TYPE.msg",
                                &self.file,
                                sp,
                            )
                            .with_arg("name", node)
                            .with_symbol(node),
                        );
                    }
                }
                0 if self.dfs_type_cycle(&dep, color, spans) => {
                    in_cycle = true;
                    self.cyclic_types.insert(node.to_string());
                }
                _ => {}
            }
        }
        color.insert(node.to_string(), 2);
        in_cycle
    }

    fn check_stack_size(&mut self, ty: &Ty, span: Span) {
        if let Ty::Struct(n) | Ty::Enum(n) = ty {
            if self.cyclic_types.contains(n) {
                return;
            }
        }
        let sz = ty.static_size_bytes(&self.info.structs, &self.info.enums);
        if sz > MAX_STACK_TYPE_BYTES {
            self.diags.push(
                Diagnostic::error_key("E_TYPE_TOO_LARGE", "E_TYPE_TOO_LARGE.msg", &self.file, span)
                    .with_arg("ty", ty.to_string())
                    .with_arg("size", sz.to_string())
                    .with_arg("limit", MAX_STACK_TYPE_BYTES.to_string()),
            );
        }
    }

    fn eval_int_bound(&mut self, bound: &ScalarBound, width: IntWidth) -> Option<i128> {
        match &bound.kind {
            ScalarBoundKind::Int { raw, suffix } => {
                if let Some(suf) = suffix {
                    if IntWidth::from_suffix(suf) != Some(width) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                bound.span,
                            )
                            .with_arg("context", "range bound")
                            .with_arg("expected", width.jian_name())
                            .with_arg("found", format!("_{suf}")),
                        );
                        return None;
                    }
                }
                let Some(val) = fold_signed_u128(bound.neg, *raw) else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INT_LITERAL_RANGE",
                            "E_INT_LITERAL_RANGE.msg",
                            &self.file,
                            bound.span,
                        )
                        .with_arg("val", bound.to_string())
                        .with_arg("ty", width.jian_name()),
                    );
                    return None;
                };
                let (lo, hi) = width.bounds_i128();
                if val < lo || val > hi {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INT_LITERAL_RANGE",
                            "E_INT_LITERAL_RANGE.msg",
                            &self.file,
                            bound.span,
                        )
                        .with_arg("val", val.to_string())
                        .with_arg("ty", width.jian_name()),
                    );
                    return None;
                }
                Some(val)
            }
            ScalarBoundKind::Dec { .. } => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        bound.span,
                    )
                    .with_arg("context", "range bound")
                    .with_arg("expected", width.jian_name())
                    .with_arg("found", bound.to_string()),
                );
                None
            }
        }
    }

    fn eval_fixed_bound(&mut self, bound: &ScalarBound, unit: &UnitDef) -> Option<i64> {
        match &bound.kind {
            ScalarBoundKind::Int { raw, suffix } => match suffix {
                None => {
                    if *raw == 0 {
                        Some(0)
                    } else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_FIXED_LITERAL_REQUIRED",
                                "E_FIXED_LITERAL_REQUIRED.msg",
                                &self.file,
                                bound.span,
                            )
                            .with_arg("unit", &unit.name)
                            .with_arg("val", bound.to_string())
                            .with_hint_key("E_FIXED_LITERAL_REQUIRED.hint"),
                        );
                        None
                    }
                }
                Some(suf) => {
                    if self.info.unit_suffixes.get(suf).map(String::as_str)
                        != Some(unit.name.as_str())
                    {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                bound.span,
                            )
                            .with_arg("context", "fixed bound")
                            .with_arg("expected", &unit.name)
                            .with_arg("found", format!("_{suf}")),
                        );
                        return None;
                    }
                    let s = raw.to_string();
                    match parse_fixed_scaled_i64(bound.neg, &s, "", unit.scale) {
                        Ok(v) => Some(v),
                        Err(FixedLitError::TooManyDecimals) => unreachable!(),
                        Err(FixedLitError::Overflow) => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_FIXED_OVERFLOW",
                                    "E_FIXED_OVERFLOW.msg",
                                    &self.file,
                                    bound.span,
                                )
                                .with_arg("val", bound.to_string())
                                .with_arg("unit", &unit.name),
                            );
                            None
                        }
                    }
                }
            },
            ScalarBoundKind::Dec {
                int_part,
                frac_part,
                suffix,
            } => {
                if self.info.unit_suffixes.get(suffix).map(String::as_str)
                    != Some(unit.name.as_str())
                {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            bound.span,
                        )
                        .with_arg("context", "fixed bound")
                        .with_arg("expected", &unit.name)
                        .with_arg("found", format!("_{suffix}")),
                    );
                    return None;
                }
                match parse_fixed_scaled_i64(bound.neg, int_part, frac_part, unit.scale) {
                    Ok(v) => Some(v),
                    Err(FixedLitError::TooManyDecimals) => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_FIXED_PRECISION",
                                "E_FIXED_PRECISION.msg",
                                &self.file,
                                bound.span,
                            )
                            .with_arg("val", bound.to_string())
                            .with_arg("scale", unit.scale.to_string()),
                        );
                        None
                    }
                    Err(FixedLitError::Overflow) => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_FIXED_OVERFLOW",
                                "E_FIXED_OVERFLOW.msg",
                                &self.file,
                                bound.span,
                            )
                            .with_arg("val", bound.to_string())
                            .with_arg("unit", &unit.name),
                        );
                        None
                    }
                }
            }
        }
    }

    fn resolve_type(&mut self, tr: &TypeRef, fallback_span: Span, check_size: bool) -> Option<Ty> {
        let ty = match tr {
            TypeRef::Unit => Ty::Unit,
            TypeRef::Bool => Ty::Bool,
            TypeRef::Str => Ty::Str,
            TypeRef::Option(inner) => {
                let it = self.resolve_type(inner, fallback_span, check_size)?;
                Ty::Option(Box::new(it))
            }
            TypeRef::Result(ok, err) => {
                let ot = self.resolve_type(ok, fallback_span, check_size)?;
                let et = self.resolve_type(err, fallback_span, check_size)?;
                Ty::Result(Box::new(ot), Box::new(et))
            }
            TypeRef::Array(elem, cap, csp) => {
                if *cap == 0 || *cap > MAX_CONTAINER_CAP as u128 {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_CAPACITY",
                            "E_INVALID_CAPACITY.msg",
                            &self.file,
                            *csp,
                        )
                        .with_arg("kind", "Array")
                        .with_arg("cap", cap.to_string())
                        .with_arg("max", MAX_CONTAINER_CAP.to_string()),
                    );
                    return None;
                }
                let et = self.resolve_type(elem, *csp, check_size)?;
                if et.contains_slice(&self.info.structs, &self.info.enums) {
                    self.emit_slice_escape(*csp);
                }
                Ty::Array(Box::new(et), *cap as usize)
            }
            TypeRef::Slice(elem) => {
                let et = self.resolve_type(elem, fallback_span, check_size)?;
                if et.contains_slice(&self.info.structs, &self.info.enums) {
                    self.emit_slice_escape(fallback_span);
                }
                Ty::Slice(Box::new(et))
            }
            TypeRef::FixedStr(cap, csp) => {
                if *cap == 0 || *cap > MAX_FIXED_STR_CAP as u128 {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_CAPACITY",
                            "E_INVALID_CAPACITY.msg",
                            &self.file,
                            *csp,
                        )
                        .with_arg("kind", "FixedStr")
                        .with_arg("cap", cap.to_string())
                        .with_arg("max", MAX_FIXED_STR_CAP.to_string()),
                    );
                    return None;
                }
                Ty::FixedStr(*cap as usize)
            }
            TypeRef::RingBuf(elem, cap, csp) => {
                if *cap == 0 || *cap > MAX_CONTAINER_CAP as u128 {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_CAPACITY",
                            "E_INVALID_CAPACITY.msg",
                            &self.file,
                            *csp,
                        )
                        .with_arg("kind", "RingBuf")
                        .with_arg("cap", cap.to_string())
                        .with_arg("max", MAX_CONTAINER_CAP.to_string()),
                    );
                    return None;
                }
                let et = self.resolve_type(elem, *csp, check_size)?;
                if et.contains_slice(&self.info.structs, &self.info.enums) {
                    self.emit_slice_escape(*csp);
                }
                Ty::RingBuf(Box::new(et), *cap as usize)
            }
            TypeRef::Named { name, range, span } => {
                if let Some(w) = IntWidth::from_type_name(name) {
                    let r = if let Some(bounds) = range {
                        let (lo_b, hi_b) = bounds.as_ref();
                        let lo = self.eval_int_bound(lo_b, w)?;
                        let hi = self.eval_int_bound(hi_b, w)?;
                        if lo > hi {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_RANGE",
                                    "E_INVALID_RANGE.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("min", lo.to_string())
                                .with_arg("max", hi.to_string())
                                .with_hint_key("E_INVALID_RANGE.hint"),
                            );
                        }
                        Some((lo, hi))
                    } else {
                        None
                    };
                    Ty::Int { width: w, range: r }
                } else if name == "Bps" {
                    let Some(bounds) = range else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_PARSE_UNKNOWN_TYPE",
                                "E_PARSE_UNKNOWN_TYPE.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("ty", "Bps"),
                        );
                        return None;
                    };
                    let (lo_b, hi_b) = bounds.as_ref();
                    let lo = self.eval_int_bound(lo_b, IntWidth::I64)? as i64;
                    let hi = self.eval_int_bound(hi_b, IntWidth::I64)? as i64;
                    if lo > hi {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("min", lo.to_string())
                            .with_arg("max", hi.to_string())
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    Ty::Bps { min: lo, max: hi }
                } else if let Some(u) = self.info.units.get(name).cloned() {
                    let r = if let Some(bounds) = range {
                        let (lo_b, hi_b) = bounds.as_ref();
                        let lo = self.eval_fixed_bound(lo_b, &u)? as i128;
                        let hi = self.eval_fixed_bound(hi_b, &u)? as i128;
                        if lo > hi {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_RANGE",
                                    "E_INVALID_RANGE.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("min", lo.to_string())
                                .with_arg("max", hi.to_string())
                                .with_hint_key("E_INVALID_RANGE.hint"),
                            );
                        }
                        Some((lo, hi))
                    } else {
                        None
                    };
                    Ty::Fixed {
                        name: u.name,
                        scale: u.scale,
                        range: r,
                    }
                } else if self.info.structs.contains_key(name) {
                    if range.is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("min", "?")
                            .with_arg("max", "?")
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    Ty::Struct(name.clone())
                } else if self.info.enums.contains_key(name) {
                    if range.is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("min", "?")
                            .with_arg("max", "?")
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    Ty::Enum(name.clone())
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_PARSE_UNKNOWN_TYPE",
                            "E_PARSE_UNKNOWN_TYPE.msg",
                            &self.file,
                            *span,
                        )
                        .with_arg("ty", name),
                    );
                    return None;
                }
            }
        };
        if check_size {
            self.check_stack_size(&ty, tr.span_opt().unwrap_or(fallback_span));
        }
        Some(ty)
    }

    fn check_items(&mut self, prog: &Program) {
        for item in &prog.items {
            match item {
                Item::Fn(f) => self.check_fn(f),
                Item::StateMachine(sm) => self.check_state_machine(sm),
                _ => {}
            }
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        self.rebound_slice_roots.clear();
        let mut allowed_effects = HashSet::new();
        for (ename, esp) in &f.effects {
            if !self.info.effect_sigs.contains_key(ename) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_EFFECT",
                        "E_UNKNOWN_EFFECT.uses.msg",
                        &self.file,
                        *esp,
                    )
                    .with_arg("fn_name", &f.name)
                    .with_arg("effect", ename)
                    .with_symbol(ename)
                    .with_hint_key("E_UNKNOWN_EFFECT.uses.hint"),
                );
            } else if !allowed_effects.insert(ename.clone()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_DUP_USES_EFFECT",
                        "E_DUP_USES_EFFECT.msg",
                        &self.file,
                        *esp,
                    )
                    .with_arg("fn_name", &f.name)
                    .with_arg("effect", ename)
                    .with_symbol(ename)
                    .with_hint_key("E_DUP_USES_EFFECT.hint"),
                );
            }
        }

        let (param_tys, ret_ty) = self
            .info
            .fn_sigs
            .get(&f.name)
            .map(|(ps, rt, _)| (ps.clone(), rt.clone()))
            .unwrap_or_else(|| (vec![], Ty::Unit));

        let mut env: HashMap<String, VarEntry> = HashMap::new();
        let mut init_active_slices: HashMap<usize, (String, SliceRoots)> = HashMap::new();
        for (p, ty) in f.params.iter().zip(param_tys) {
            let vid = self.alloc_var_id();
            let roots = if ty.contains_slice(&self.info.structs, &self.info.enums) {
                let r = vec![(vid, p.name.clone(), 0)];
                init_active_slices.insert(vid, (p.name.clone(), r.clone()));
                r
            } else {
                vec![]
            };
            if env
                .insert(
                    p.name.clone(),
                    VarEntry {
                        var_id: vid,
                        ty,
                        mutable: false,
                        scope_depth: 0,
                        slice_roots: roots,
                    },
                )
                .is_some()
            {
                self.diags.push(
                    Diagnostic::error_key("E_DUP_PARAM", "E_DUP_PARAM.msg", &self.file, p.span)
                        .with_arg("fn_name", &f.name)
                        .with_arg("param", &p.name),
                );
            }
        }

        // 前置契约 requires（纯谓词，禁副作用、禁 ? / return / break / continue）
        let pure_ctx = CheckCtx {
            fn_name: f.name.clone(),
            ret_ty: ret_ty.clone(),
            allowed_effects: HashSet::new(),
            in_pure_predicate: true,
            loop_depth: 0,
            scope_depth: 0,
            future_reads: HashSet::new(),
            for_frozen_roots: HashSet::new(),
            active_slices: init_active_slices.clone(),
            temp_frozen_roots: Vec::new(),
            state_fields: None,
            event_fields: None,
        };
        for req in &f.requires {
            if let Some((ty, _)) = self.check_expr(req, &env, &pure_ctx, Some(&Ty::Bool)) {
                if ty != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.requires.msg",
                            &self.file,
                            req.span,
                        )
                        .with_expected_found("Bool", ty.to_string()),
                    );
                } else if matches!(req.kind, ExprKind::BoolLit(false)) {
                    self.diags.push(Diagnostic::error_key(
                        "E_CONTRACT_UNSAT",
                        "E_CONTRACT_UNSAT.requires.msg",
                        &self.file,
                        req.span,
                    ));
                }
            }
        }

        // 后置契约 ensures（绑定 result: ret_ty）
        let mut ensures_env = env.clone();
        let res_vid = self.alloc_var_id();
        ensures_env.insert(
            "result".to_string(),
            VarEntry {
                var_id: res_vid,
                ty: ret_ty.clone(),
                mutable: false,
                scope_depth: 0,
                slice_roots: vec![],
            },
        );
        for ens in &f.ensures {
            if let Some((ty, _)) = self.check_expr(ens, &ensures_env, &pure_ctx, Some(&Ty::Bool)) {
                if ty != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.ensures.msg",
                            &self.file,
                            ens.span,
                        )
                        .with_expected_found("Bool", ty.to_string()),
                    );
                } else if matches!(ens.kind, ExprKind::BoolLit(false)) {
                    self.diags.push(Diagnostic::error_key(
                        "E_CONTRACT_UNSAT",
                        "E_CONTRACT_UNSAT.ensures.msg",
                        &self.file,
                        ens.span,
                    ));
                }
            }
        }

        let body_ctx = CheckCtx {
            fn_name: f.name.clone(),
            ret_ty: ret_ty.clone(),
            allowed_effects,
            in_pure_predicate: false,
            loop_depth: 0,
            scope_depth: 0,
            future_reads: HashSet::new(),
            for_frozen_roots: HashSet::new(),
            active_slices: init_active_slices,
            temp_frozen_roots: Vec::new(),
            state_fields: None,
            event_fields: None,
        };
        let (returns, _) = self.check_stmts(&f.body, None, &mut env, &body_ctx);
        if !returns {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MISSING_RETURN",
                    "E_MISSING_RETURN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("fn_name", &f.name)
                .with_arg("ret_ty", ret_ty.to_string())
                .with_symbol(&f.name)
                .with_hint_key("E_MISSING_RETURN.hint"),
            );
        }
    }

    /// 检查语句序列（可选含块尾表达式 `tail` 的读取集合），
    /// 返回 `(guaranteed_return, diverges_block)`：
    /// - `guaranteed_return`：全路径必以 `return` 退出函数（`break`/`continue` 不计入）；
    /// - `diverges_block`：全路径必跳转离开当前块（含 `return` / `break` / `continue` / `Never`，供 `ValueBlock` 定型为 `Ty::Never`）。
    fn check_stmts(
        &mut self,
        stmts: &[Stmt],
        tail: Option<&Expr>,
        env: &mut HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> (bool, bool) {
        let mut guaranteed_return = false;
        let mut diverges_block = false;
        let mut cur_active_slices = ctx.active_slices.clone();
        self.sync_env_active_slices(env, &mut cur_active_slices);

        for (idx, stmt) in stmts.iter().enumerate() {
            // 每步均从函数级重绑表刷新活跃 Slice 根（覆盖 Stmt::Match / ValueBlock / 表达式内对外部 mut Slice 的重绑）
            self.sync_env_active_slices(env, &mut cur_active_slices);
            // 计算“本条语句之后（含外层块后续与包围 for 循环体）”会被读取的全部外层 VarId（严格屏蔽后续同名遮蔽）
            let vis = Self::visible_var_ids(env);
            let mut after_reads = ctx.future_reads.clone();
            collect_read_var_ids_in_stmts_and_tail(&stmts[idx + 1..], tail, &vis, &mut after_reads);
            let mut stmt_ctx = ctx.clone();
            stmt_ctx.future_reads = after_reads;
            stmt_ctx.active_slices = cur_active_slices.clone();

            match stmt {
                Stmt::Let {
                    name,
                    mutable,
                    ty,
                    value,
                    span,
                } => {
                    let resolved_ty = self.resolve_type(ty, *span, true);
                    if let Some(ref rty) = resolved_ty {
                        if !rty.is_valid_local_slice_type(&self.info.structs, &self.info.enums) {
                            self.emit_slice_escape(*span);
                        }
                    }
                    let mut val_roots = Vec::new();
                    if let Some((vty, roots)) =
                        self.check_expr(value, env, &stmt_ctx, resolved_ty.as_ref())
                    {
                        if let Some(ref expected) = resolved_ty {
                            self.check_assignable(expected, &vty, value, *span, &stmt_ctx.fn_name);
                            if expected.contains_slice(&self.info.structs, &self.info.enums) {
                                // 词法作用域深度逃逸检查：`d_root <= scope_depth`
                                if roots.iter().any(|(_, _, d)| *d > stmt_ctx.scope_depth) {
                                    self.emit_slice_escape(*span);
                                }
                                val_roots = roots;
                            }
                        }
                        if vty == Ty::Never {
                            guaranteed_return = true;
                            diverges_block = true;
                        }
                    }
                    if let (Some(vname), Some(rty)) = (name, resolved_ty) {
                        let vid = self.alloc_var_id();
                        if rty.contains_slice(&self.info.structs, &self.info.enums) {
                            cur_active_slices.insert(vid, (vname.clone(), val_roots.clone()));
                        }
                        env.insert(
                            vname.clone(),
                            VarEntry {
                                var_id: vid,
                                ty: rty,
                                mutable: *mutable,
                                scope_depth: stmt_ctx.scope_depth,
                                slice_roots: val_roots,
                            },
                        );
                    }
                }
                Stmt::Assign {
                    target,
                    value,
                    span,
                } => {
                    // 按 Rust 真实求值顺序：先求值右侧 `value`，再求值左侧 `target`（含其下标）并写入。
                    let expected_target_ty = self.peek_place_ty(target, env);
                    let mut val_ctx = stmt_ctx.clone();
                    collect_read_var_ids_in_assign_target_indices(
                        target,
                        &vis,
                        &mut val_ctx.future_reads,
                    );
                    let val_res =
                        self.check_expr(value, env, &val_ctx, expected_target_ty.as_ref());

                    // 右侧求值可能重绑外部 mut Slice，同步重绑表并冻结右侧产出的临时 Slice 后再检验左值
                    let mut lhs_ctx = stmt_ctx.clone();
                    self.sync_env_active_slices(env, &mut lhs_ctx.active_slices);
                    if let Some((ref vty, ref roots)) = val_res {
                        self.freeze_if_slice(&mut lhs_ctx, vty, roots);
                    }
                    let mut lhs_reads = stmt_ctx.future_reads.clone();
                    collect_read_var_ids_in_assign_target_indices(target, &vis, &mut lhs_reads);
                    let (target_ty, _) =
                        self.check_lvalue_mutable(target, env, &lhs_ctx, &lhs_reads);

                    let mut val_roots = Vec::new();
                    if let Some((vty, roots)) = val_res {
                        if let Some(ref tty) = target_ty {
                            self.check_assignable(tty, &vty, value, *span, &stmt_ctx.fn_name);
                            if tty.contains_slice(&self.info.structs, &self.info.enums) {
                                if let ExprKind::Ident(ref vname) = target.kind {
                                    if let Some(entry) = env.get(vname) {
                                        if roots.iter().any(|(_, _, d)| *d > entry.scope_depth) {
                                            self.emit_slice_escape(*span);
                                        }
                                    }
                                }
                                val_roots = roots;
                            }
                        }
                        if vty == Ty::Never {
                            guaranteed_return = true;
                            diverges_block = true;
                        }
                    }
                    if let ExprKind::Ident(ref vname) = target.kind {
                        if let Some(entry) = env.get_mut(vname) {
                            if entry.ty.contains_slice(&self.info.structs, &self.info.enums) {
                                let vid = entry.var_id;
                                let decl_depth = entry.scope_depth;
                                if stmt_ctx.scope_depth == decl_depth {
                                    // 同作用域无条件覆盖：精准替换根集合并清除早先分支残留
                                    entry.slice_roots = val_roots.clone();
                                    self.rebound_slice_roots.remove(&vid);
                                    cur_active_slices.insert(vid, (vname.clone(), val_roots));
                                } else {
                                    // 嵌套分支 / 值块 / 循环内重绑：与既有根求并集并回流至函数级累积表
                                    let prev_roots = entry.slice_roots.clone();
                                    self.record_rebound_slice_roots(vid, &prev_roots);
                                    self.record_rebound_slice_roots(vid, &val_roots);
                                    let merged = self.effective_slice_roots(vid, &val_roots);
                                    entry.slice_roots = merged.clone();
                                    cur_active_slices.insert(vid, (vname.clone(), merged));
                                }
                            }
                        }
                    }
                }
                Stmt::If(node) => {
                    let (ret, div) =
                        self.check_if_stmt(node, env, &mut cur_active_slices, &stmt_ctx);
                    if ret {
                        guaranteed_return = true;
                    }
                    if div {
                        diverges_block = true;
                    }
                }
                Stmt::Match {
                    id,
                    scrutinee,
                    arms,
                    span,
                } => {
                    let (_, _, all_ret, all_div) =
                        self.check_match(*id, scrutinee, arms, *span, env, &stmt_ctx, None, false);
                    if all_ret {
                        guaranteed_return = true;
                    }
                    if all_div {
                        diverges_block = true;
                    }
                }
                Stmt::ForRange {
                    var,
                    start,
                    end,
                    body,
                    span,
                    ..
                } => {
                    let mut body_vis = vis.clone();
                    if let Some(vname) = var {
                        body_vis.remove(vname);
                    }
                    let mut loop_body_reads = HashSet::new();
                    collect_read_var_ids_in_block(body, &body_vis, &mut loop_body_reads);

                    let mut range_ctx = stmt_ctx.clone();
                    range_ctx.future_reads.extend(loop_body_reads.iter().copied());
                    let (sty_opt, ety_opt) = self.check_binary_pair_contextual(
                        start,
                        end,
                        env,
                        &range_ctx,
                        true,
                        None,
                    );
                    let mut iter_ty = Ty::i64();
                    if let (Some(sty), Some(ety)) = (sty_opt, ety_opt) {
                        let sb = sty.strip_refinement();
                        let eb = ety.strip_refinement();
                        if !matches!(sb, Ty::Int { .. }) || sb != eb {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.assign.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("context", "for range")
                                .with_arg("expected", "matching integer range bounds")
                                .with_arg("found", format!("{sty}..{ety}")),
                            );
                        } else {
                            iter_ty = sb;
                        }
                    }
                    let mut loop_ctx = stmt_ctx.clone();
                    loop_ctx.loop_depth += 1;
                    loop_ctx.scope_depth += 1;
                    // 循环回边活跃期延伸：预合入循环体内对外部 mut Slice 的重绑根 + 循环体读集
                    self.premerge_loop_slice_rebinds(
                        body,
                        env,
                        var.as_deref(),
                        &mut loop_ctx.active_slices,
                    );
                    loop_ctx.future_reads.extend(loop_body_reads);
                    let mut loop_env = env.clone();
                    if let Some(vname) = var {
                        let vid = self.alloc_var_id();
                        loop_env.insert(
                            vname.clone(),
                            VarEntry {
                                var_id: vid,
                                ty: iter_ty,
                                mutable: false,
                                scope_depth: loop_ctx.scope_depth,
                                slice_roots: vec![],
                            },
                        );
                    }
                    let _ = self.check_stmts(&body.stmts, None, &mut loop_env, &loop_ctx);
                    Self::merge_outer_slice_roots(env, &mut cur_active_slices, &loop_env);
                }
                Stmt::ForIter {
                    var,
                    iter,
                    body,
                    span,
                } => {
                    let mut body_vis = vis.clone();
                    if let Some(vname) = var {
                        body_vis.remove(vname);
                    }
                    let mut loop_body_reads = HashSet::new();
                    collect_read_var_ids_in_block(body, &body_vis, &mut loop_body_reads);

                    let mut loop_ctx = stmt_ctx.clone();
                    loop_ctx.loop_depth += 1;
                    loop_ctx.scope_depth += 1;
                    self.premerge_loop_slice_rebinds(
                        body,
                        env,
                        var.as_deref(),
                        &mut loop_ctx.active_slices,
                    );
                    loop_ctx.future_reads.extend(loop_body_reads.iter().copied());

                    // 若迭代对象源自某根变量，在循环期间按 VarId 冻结该根变量（防止 `for x in a { a.set(...); }`）
                    if let Some((root_vid, _, _)) = self.expr_root_var(iter, env) {
                        loop_ctx.for_frozen_roots.insert(root_vid);
                    }

                    let mut iter_ctx = stmt_ctx.clone();
                    iter_ctx.future_reads.extend(loop_body_reads);
                    let mut elem_ty = Ty::i64();
                    if let Some((ity, roots)) = self.check_expr(iter, env, &iter_ctx, None) {
                        for (rvid, _, _) in roots {
                            if rvid != 0 {
                                loop_ctx.for_frozen_roots.insert(rvid);
                            }
                        }
                        match ity {
                            Ty::Array(et, _) | Ty::Slice(et) | Ty::RingBuf(et, _) => {
                                elem_ty = *et;
                            }
                            other => {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_MISMATCH",
                                        "E_TYPE_MISMATCH.assign.msg",
                                        &self.file,
                                        *span,
                                    )
                                    .with_arg("context", "for iterator")
                                    .with_arg("expected", "Array | Slice | RingBuf")
                                    .with_arg("found", other.to_string()),
                                );
                            }
                        }
                    }
                    let mut loop_env = env.clone();
                    if let Some(vname) = var {
                        let vid = self.alloc_var_id();
                        loop_env.insert(
                            vname.clone(),
                            VarEntry {
                                var_id: vid,
                                ty: elem_ty,
                                mutable: false,
                                scope_depth: loop_ctx.scope_depth,
                                slice_roots: vec![],
                            },
                        );
                    }
                    let _ = self.check_stmts(&body.stmts, None, &mut loop_env, &loop_ctx);
                    Self::merge_outer_slice_roots(env, &mut cur_active_slices, &loop_env);
                }
                Stmt::Break { span } | Stmt::Continue { span } => {
                    if stmt_ctx.in_pure_predicate {
                        self.diags.push(Diagnostic::error_key(
                            "E_FORBIDDEN_CONTROL_FLOW",
                            "E_FORBIDDEN_CONTROL_FLOW.msg",
                            &self.file,
                            *span,
                        ));
                    } else if stmt_ctx.loop_depth == 0 {
                        self.diags.push(Diagnostic::error_key(
                            "E_LOOP_CONTROL_OUTSIDE",
                            "E_LOOP_CONTROL_OUTSIDE.msg",
                            &self.file,
                            *span,
                        ));
                    }
                    diverges_block = true;
                }
                Stmt::Return { value, span } => {
                    if stmt_ctx.in_pure_predicate {
                        self.diags.push(Diagnostic::error_key(
                            "E_FORBIDDEN_CONTROL_FLOW",
                            "E_FORBIDDEN_CONTROL_FLOW.msg",
                            &self.file,
                            *span,
                        ));
                    }
                    if let Some((vty, _)) =
                        self.check_expr(value, env, &stmt_ctx, Some(&stmt_ctx.ret_ty))
                    {
                        self.check_assignable(
                            &stmt_ctx.ret_ty,
                            &vty,
                            value,
                            *span,
                            &stmt_ctx.fn_name,
                        );
                    }
                    guaranteed_return = true;
                    diverges_block = true;
                }
                Stmt::Expr { value, .. } => {
                    if let Some((vty, _)) = self.check_expr(value, env, &stmt_ctx, None) {
                        if vty == Ty::Never {
                            guaranteed_return = true;
                            diverges_block = true;
                        }
                    }
                }
            }
        }
        (guaranteed_return, diverges_block)
    }

    fn check_if_stmt(
        &mut self,
        node: &IfNode,
        env: &mut HashMap<String, VarEntry>,
        active_slices: &mut HashMap<usize, (String, SliceRoots)>,
        ctx: &CheckCtx<'_>,
    ) -> (bool, bool) {
        let vis = Self::visible_var_ids(env);
        let mut cond_ctx = ctx.clone();
        collect_read_var_ids_in_if_branches(node, &vis, &mut cond_ctx.future_reads);
        if let Some((cty, _)) = self.check_expr(&node.cond, env, &cond_ctx, Some(&Ty::Bool)) {
            if cty != Ty::Bool && cty != Ty::Never {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.if_cond.msg",
                        &self.file,
                        node.cond.span,
                    )
                    .with_expected_found("Bool", cty.to_string()),
                );
            }
        }
        let mut inner_ctx = ctx.clone();
        inner_ctx.scope_depth += 1;
        let mut then_env = env.clone();
        let (mut then_ret, mut then_div) = self.check_stmts(
            &node.then_block.stmts,
            node.then_block.tail.as_deref(),
            &mut then_env,
            &inner_ctx,
        );
        if let Some(ref tail) = node.then_block.tail {
            let mut tail_ctx = inner_ctx.clone();
            self.sync_env_active_slices(&then_env, &mut tail_ctx.active_slices);
            if let Some((tty, _)) = self.check_expr(tail, &then_env, &tail_ctx, Some(&Ty::Unit)) {
                if tty == Ty::Never {
                    then_ret = true;
                    then_div = true;
                } else {
                    self.check_assignable(&Ty::Unit, &tty, tail, tail.span, "if stmt");
                }
            }
        }
        let (else_ret, else_div) = match node.else_branch.as_deref() {
            None => (false, false),
            Some(ElseBranch::Block(b)) => {
                let mut else_env = env.clone();
                let (mut eret, mut ediv) =
                    self.check_stmts(&b.stmts, b.tail.as_deref(), &mut else_env, &inner_ctx);
                if let Some(ref tail) = b.tail {
                    let mut tail_ctx = inner_ctx.clone();
                    self.sync_env_active_slices(&else_env, &mut tail_ctx.active_slices);
                    if let Some((ety, _)) =
                        self.check_expr(tail, &else_env, &tail_ctx, Some(&Ty::Unit))
                    {
                        if ety == Ty::Never {
                            eret = true;
                            ediv = true;
                        } else {
                            self.check_assignable(&Ty::Unit, &ety, tail, tail.span, "if stmt");
                        }
                    }
                }
                Self::merge_outer_slice_roots(env, active_slices, &else_env);
                (eret, ediv)
            }
            Some(ElseBranch::ElseIf(inner)) => {
                let mut else_env = env.clone();
                let mut else_active = active_slices.clone();
                let res = self.check_if_stmt(inner, &mut else_env, &mut else_active, ctx);
                Self::merge_outer_slice_roots(env, active_slices, &else_env);
                res
            }
        };
        Self::merge_outer_slice_roots(env, active_slices, &then_env);
        (then_ret && else_ret, then_div && else_div)
    }

    /// 提取左值/路径表达式的根局部变量 `(var_id, name, scope_depth)`（若有）。
    fn expr_root_var(&self, expr: &Expr, env: &HashMap<String, VarEntry>) -> Option<SliceRoot> {
        match &expr.kind {
            ExprKind::Ident(name) => env
                .get(name)
                .map(|e| (e.var_id, name.clone(), e.scope_depth)),
            ExprKind::FieldAccess { base, .. } | ExprKind::Index { base, .. } => {
                self.expr_root_var(base, env)
            }
            _ => None,
        }
    }

    /// 只读前瞻左值路径的期望类型（不求值下标表达式、不产出诊断），用于 `Stmt::Assign` 先检右侧再检左侧时的双向类型传播。
    fn peek_place_ty(&self, expr: &Expr, env: &HashMap<String, VarEntry>) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Ident(name) => env.get(name).map(|e| e.ty.clone()),
            ExprKind::FieldAccess { base, field } => {
                let bty = self.peek_place_ty(base, env)?;
                if let Ty::Struct(sname) = bty {
                    self.info
                        .structs
                        .get(&sname)
                        .and_then(|sd| sd.fields.iter().find(|(n, _)| n == field))
                        .map(|(_, t)| t.clone())
                } else {
                    None
                }
            }
            ExprKind::Index { base, .. } => match self.peek_place_ty(base, env)? {
                Ty::Array(et, _) | Ty::Slice(et) => Some(*et),
                _ => None,
            },
            _ => None,
        }
    }

    /// 实时结合 `self.rebound_slice_roots` 检查 `root_vid` 是否与任一仍存活且后续被读取的 `Slice` 冲突，命中则报 `E_SLICE_ALIAS_MUTATION`。
    fn check_active_slice_conflict(
        &mut self,
        root_vid: usize,
        root_name: &str,
        span: Span,
        active_slices: &HashMap<usize, (String, SliceRoots)>,
        live_reads: &HashSet<usize>,
    ) -> bool {
        for (sv_id, (sv_name, sv_roots)) in active_slices {
            if !live_reads.contains(sv_id) {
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

    /// 校验赋值目标或可变方法接收者：必须为 `let mut` 为根、不穿越 `Slice<T>`，且未被活跃 `Slice`、`for` 迭代或同表达式求值栈借用冻结。
    /// 返回 `(Option<目标类型>, 是否已报出别名冲突)`。
    fn check_lvalue_mutable(
        &mut self,
        target: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        live_reads: &HashSet<usize>,
    ) -> (Option<Ty>, bool) {
        // 1. 递归验证路径是否合法并顺便类型检查其中的下标表达式
        let Some((ty, crosses_slice, root_info_opt)) = self.inspect_place(target, env, ctx) else {
            return (None, false);
        };
        let Some((root_vid, root_name)) = root_info_opt else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ASSIGN_IMMUTABLE",
                    "E_ASSIGN_IMMUTABLE.rvalue.msg",
                    &self.file,
                    target.span,
                )
                .with_hint_key("E_ASSIGN_IMMUTABLE.hint"),
            );
            return (Some(ty), false);
        };
        if crosses_slice {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ASSIGN_IMMUTABLE",
                    "E_ASSIGN_IMMUTABLE.slice.msg",
                    &self.file,
                    target.span,
                )
                .with_arg("name", &root_name)
                .with_hint_key("E_ASSIGN_IMMUTABLE.hint"),
            );
            return (Some(ty), false);
        }
        let Some(entry) = env.get(&root_name) else {
            return (Some(ty), false);
        };
        if !entry.mutable {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ASSIGN_IMMUTABLE",
                    "E_ASSIGN_IMMUTABLE.var.msg",
                    &self.file,
                    target.span,
                )
                .with_arg("name", &root_name)
                .with_hint_key("E_ASSIGN_IMMUTABLE.hint"),
            );
            return (Some(ty), false);
        }

        // 2. 按唯一 VarId 检查是否被 `for` 迭代冻结、被同表达式求值栈临时 Slice 冻结，或被仍活跃的外层/局部 Slice 视图冻结
        let is_rebinding_slice_itself = matches!(target.kind, ExprKind::Ident(_))
            && entry.ty.contains_slice(&self.info.structs, &self.info.enums);
        let mut aliased = false;
        if !is_rebinding_slice_itself {
            if ctx.for_frozen_roots.contains(&root_vid) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SLICE_ALIAS_MUTATION",
                        "E_SLICE_ALIAS_MUTATION.loop.msg",
                        &self.file,
                        target.span,
                    )
                    .with_arg("name", &root_name),
                );
                aliased = true;
            } else if let Some((_, slice_lbl)) = ctx
                .temp_frozen_roots
                .iter()
                .find(|(vid, _)| *vid == root_vid)
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SLICE_ALIAS_MUTATION",
                        "E_SLICE_ALIAS_MUTATION.slice.msg",
                        &self.file,
                        target.span,
                    )
                    .with_arg("name", &root_name)
                    .with_arg("slice", slice_lbl),
                );
                aliased = true;
            } else {
                aliased = self.check_active_slice_conflict(
                    root_vid,
                    &root_name,
                    target.span,
                    &ctx.active_slices,
                    live_reads,
                );
            }
        }
        (Some(ty), aliased)
    }

    /// 检验左值路径并返回 `(结果类型, 是否穿越 Slice, Option<(根 VarId, 根变量名)>)`。
    fn inspect_place(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> PlaceInspectRes {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let Some(entry) = env.get(name) else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_IDENT",
                            "E_UNKNOWN_IDENT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", name)
                        .with_symbol(name),
                    );
                    return None;
                };
                self.info.expr_tys.insert(expr.id, entry.ty.clone());
                Some((entry.ty.clone(), false, Some((entry.var_id, name.clone()))))
            }
            ExprKind::FieldAccess { base, field } => {
                let (bty, crossed, root) = self.inspect_place(base, env, ctx)?;
                let fty = self.resolve_field_access(&bty, field, expr.span)?;
                self.info.expr_tys.insert(expr.id, fty.clone());
                Some((fty, crossed, root))
            }
            ExprKind::Index { base, index } => {
                let base_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[index]);
                let (bty, crossed, root) = self.inspect_place(base, env, &base_ctx)?;
                let mut idx_ctx = ctx.clone();
                if let Some((rvid, ref rname)) = root {
                    idx_ctx.temp_frozen_roots.push((rvid, rname.clone()));
                }
                if let Some((ity, _)) = self.check_expr(index, env, &idx_ctx, Some(&Ty::u64())) {
                    self.check_assignable(&Ty::u64(), &ity, index, index.span, "index");
                }
                match bty {
                    Ty::Array(et, _) => {
                        self.info.expr_tys.insert(expr.id, (*et).clone());
                        Some((*et, crossed, root))
                    }
                    Ty::Slice(et) => {
                        self.info.expr_tys.insert(expr.id, (*et).clone());
                        Some((*et, true, root))
                    }
                    other => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("context", "index")
                            .with_arg("expected", "Array | Slice")
                            .with_arg("found", other.to_string()),
                        );
                        None
                    }
                }
            }
            _ => {
                let (ty, _) = self.check_expr(expr, env, ctx, None)?;
                Some((ty, false, None))
            }
        }
    }

    fn resolve_field_access(&mut self, base_ty: &Ty, field: &str, span: Span) -> Option<Ty> {
        if let Ty::Struct(sname) = base_ty {
            if let Some(sd) = self.info.structs.get(sname) {
                if let Some((_, fty)) = sd.fields.iter().find(|(fnm, _)| fnm == field) {
                    return Some(fty.clone());
                }
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_FIELD",
                        "E_UNKNOWN_FIELD.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("ty", sname)
                    .with_arg("field", field)
                    .with_symbol(format!("{sname}.{field}")),
                );
                return None;
            }
        }
        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_FIELD", "E_UNKNOWN_FIELD.msg", &self.file, span)
                .with_arg("ty", base_ty.to_string())
                .with_arg("field", field),
        );
        None
    }

    /// 判断表达式是否为纯无后缀整数字面量或其纯算术/取负树（支撑双向整型上下文推导）。
    fn is_contextual_int_expr(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::IntLit { suffix: None, .. } => true,
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => Self::is_contextual_int_expr(inner),
            ExprKind::Binary {
                op:
                    BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Rem,
                left,
                right,
            } => Self::is_contextual_int_expr(left) && Self::is_contextual_int_expr(right),
            _ => false,
        }
    }

    fn const_scalar_zero(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::IntLit { raw: 0, .. } => true,
            ExprKind::DecLit {
                int_part,
                frac_part,
                ..
            } => {
                int_part.bytes().all(|b| b == b'0') && frac_part.bytes().all(|b| b == b'0')
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => Self::const_scalar_zero(inner),
            _ => false,
        }
    }

    /// 原子折叠 `IntLit`、`DecLit`、`-IntLit`、`-DecLit`，绝不提前对内层正字面量按 `MAX` 截断误报。
    fn try_check_atomic_literal(
        &mut self,
        expr: &Expr,
        expected: Option<&Ty>,
    ) -> Option<ExprCheckRes> {
        enum LitForm<'a> {
            Int {
                neg: bool,
                raw: u128,
                suffix: Option<&'a str>,
            },
            Dec {
                neg: bool,
                int_part: &'a str,
                frac_part: &'a str,
                suffix: &'a str,
            },
        }
        let form = match &expr.kind {
            ExprKind::IntLit { raw, suffix } => LitForm::Int {
                neg: false,
                raw: *raw,
                suffix: suffix.as_deref(),
            },
            ExprKind::DecLit {
                int_part,
                frac_part,
                suffix,
            } => LitForm::Dec {
                neg: false,
                int_part,
                frac_part,
                suffix,
            },
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => match &inner.kind {
                ExprKind::IntLit { raw, suffix } => LitForm::Int {
                    neg: true,
                    raw: *raw,
                    suffix: suffix.as_deref(),
                },
                ExprKind::DecLit {
                    int_part,
                    frac_part,
                    suffix,
                } => LitForm::Dec {
                    neg: true,
                    int_part,
                    frac_part,
                    suffix,
                },
                _ => return None,
            },
            _ => return None,
        };

        let result: Option<Ty> = match form {
            LitForm::Int { neg, raw, suffix } => match suffix {
                Some(suf) => {
                    if let Some(w) = IntWidth::from_suffix(suf) {
                        if neg && !w.is_signed() {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", format!("-{raw}_{suf}"))
                                .with_arg("ty", w.jian_name()),
                            );
                            None
                        } else if let Some(v) = fold_signed_u128(neg, raw) {
                            let (lo, hi) = w.bounds_i128();
                            if v < lo || v > hi {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_INT_LITERAL_RANGE",
                                        "E_INT_LITERAL_RANGE.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("val", v.to_string())
                                    .with_arg("ty", w.jian_name()),
                                );
                                None
                            } else {
                                self.info
                                    .folded_consts
                                    .insert(expr.id, FoldedConst::Int(w, v));
                                Some(Ty::Int {
                                    width: w,
                                    range: Some((v, v)),
                                })
                            }
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", raw.to_string())
                                .with_arg("ty", w.jian_name()),
                            );
                            None
                        }
                    } else if let Some(uname) = self.info.unit_suffixes.get(suf).cloned() {
                        let u = self.info.units[&uname].clone();
                        let s = raw.to_string();
                        match parse_fixed_scaled_i64(neg, &s, "", u.scale) {
                            Ok(v) => {
                                self.info
                                    .folded_consts
                                    .insert(expr.id, FoldedConst::Fixed(u.name.clone(), v));
                                Some(Ty::Fixed {
                                    name: u.name,
                                    scale: u.scale,
                                    range: Some((v as i128, v as i128)),
                                })
                            }
                            Err(_) => {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_FIXED_OVERFLOW",
                                        "E_FIXED_OVERFLOW.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("val", format!("{raw}_{suf}"))
                                    .with_arg("unit", &u.name),
                                );
                                None
                            }
                        }
                    } else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_LEX_INVALID_NUMBER",
                                "E_LEX_INVALID_NUMBER.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("raw", format!("{raw}_{suf}"))
                            .with_hint_key("E_LEX_INVALID_NUMBER.hint"),
                        );
                        None
                    }
                }
                None => match expected {
                    Some(Ty::Fixed {
                        name,
                        scale,
                        range: _,
                    }) => {
                        if raw == 0 {
                            self.info
                                .folded_consts
                                .insert(expr.id, FoldedConst::Fixed(name.clone(), 0));
                            Some(Ty::Fixed {
                                name: name.clone(),
                                scale: *scale,
                                range: Some((0, 0)),
                            })
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_FIXED_LITERAL_REQUIRED",
                                    "E_FIXED_LITERAL_REQUIRED.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("unit", name)
                                .with_arg("val", if neg { format!("-{raw}") } else { raw.to_string() })
                                .with_hint_key("E_FIXED_LITERAL_REQUIRED.hint"),
                            );
                            None
                        }
                    }
                    Some(Ty::Bps { min, max }) => {
                        let Some(v) = fold_signed_u128(neg, raw) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", raw.to_string())
                                .with_arg("ty", format!("Bps<{min}..={max}>")),
                            );
                            return Some(None);
                        };
                        if v < *min as i128 || v > *max as i128 {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_RANGE_VIOLATION",
                                    "E_RANGE_VIOLATION.lit.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", v.to_string())
                                .with_arg("min", min.to_string())
                                .with_arg("max", max.to_string())
                                .with_expected_found(format!("Bps<{min}..={max}>"), v.to_string())
                                .with_hint_key("E_RANGE_VIOLATION.lit.hint"),
                            );
                            None
                        } else {
                            self.info
                                .folded_consts
                                .insert(expr.id, FoldedConst::Bps(v as i64));
                            Some(Ty::Bps {
                                min: v as i64,
                                max: v as i64,
                            })
                        }
                    }
                    Some(Ty::Int { width, .. }) => {
                        let Some(v) = fold_signed_u128(neg, raw) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", raw.to_string())
                                .with_arg("ty", width.jian_name()),
                            );
                            return Some(None);
                        };
                        let (lo, hi) = width.bounds_i128();
                        if v < lo || v > hi {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", v.to_string())
                                .with_arg("ty", width.jian_name()),
                            );
                            None
                        } else {
                            self.info
                                .folded_consts
                                .insert(expr.id, FoldedConst::Int(*width, v));
                            Some(Ty::Int {
                                width: *width,
                                range: Some((v, v)),
                            })
                        }
                    }
                    _ => {
                        // 无整型上下文期望时默认推导为 I64 (Int)
                        let Some(v) = fold_signed_u128(neg, raw) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", raw.to_string())
                                .with_arg("ty", "I64"),
                            );
                            return Some(None);
                        };
                        let (lo, hi) = IntWidth::I64.bounds_i128();
                        if v < lo || v > hi {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INT_LITERAL_RANGE",
                                    "E_INT_LITERAL_RANGE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("val", v.to_string())
                                .with_arg("ty", "I64"),
                            );
                            None
                        } else {
                            self.info
                                .folded_consts
                                .insert(expr.id, FoldedConst::Int(IntWidth::I64, v));
                            Some(Ty::Int {
                                width: IntWidth::I64,
                                range: Some((v, v)),
                            })
                        }
                    }
                },
            },
            LitForm::Dec {
                neg,
                int_part,
                frac_part,
                suffix,
            } => {
                let Some(uname) = self.info.unit_suffixes.get(suffix).cloned() else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_LEX_INVALID_NUMBER",
                            "E_LEX_INVALID_NUMBER.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("raw", format!("{int_part}.{frac_part}_{suffix}"))
                        .with_hint_key("E_LEX_INVALID_NUMBER.hint"),
                    );
                    return Some(None);
                };
                let u = self.info.units[&uname].clone();
                match parse_fixed_scaled_i64(neg, int_part, frac_part, u.scale) {
                    Ok(v) => {
                        self.info
                            .folded_consts
                            .insert(expr.id, FoldedConst::Fixed(u.name.clone(), v));
                        Some(Ty::Fixed {
                            name: u.name,
                            scale: u.scale,
                            range: Some((v as i128, v as i128)),
                        })
                    }
                    Err(FixedLitError::TooManyDecimals) => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_FIXED_PRECISION",
                                "E_FIXED_PRECISION.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("val", format!("{int_part}.{frac_part}_{suffix}"))
                            .with_arg("scale", u.scale.to_string()),
                        );
                        None
                    }
                    Err(FixedLitError::Overflow) => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_FIXED_OVERFLOW",
                                "E_FIXED_OVERFLOW.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("val", format!("{int_part}.{frac_part}_{suffix}"))
                            .with_arg("unit", &u.name),
                        );
                        None
                    }
                }
            }
        };

        if let Some(ref ty) = result {
            self.info.expr_tys.insert(expr.id, ty.clone());
        }
        Some(result.map(|t| (t, vec![])))
    }

    fn check_assignable(
        &mut self,
        expected: &Ty,
        found: &Ty,
        expr: &Expr,
        span: Span,
        context: &str,
    ) {
        if *found == Ty::Never || expected == found {
            return;
        }
        match (expected, found) {
            (
                Ty::Int {
                    width: ew,
                    range: er,
                },
                Ty::Int {
                    width: fw,
                    range: fr,
                },
            ) if ew == fw => match (er, fr) {
                (None, _) => return, // 精化整数可无损退化为基整数
                (Some((emin, emax)), Some((fmin, fmax))) => {
                    if fmin >= emin && fmax <= emax {
                        return;
                    }
                    if fmin == fmax {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_RANGE_VIOLATION",
                                "E_RANGE_VIOLATION.lit.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("val", fmin.to_string())
                            .with_arg("min", emin.to_string())
                            .with_arg("max", emax.to_string())
                            .with_symbol(context)
                            .with_expected_found(expected.to_string(), fmin.to_string())
                            .with_hint_key("E_RANGE_VIOLATION.lit.hint"),
                        );
                    } else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_RANGE_VIOLATION",
                                "E_RANGE_VIOLATION.subrange.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("fmin", fmin.to_string())
                            .with_arg("fmax", fmax.to_string())
                            .with_arg("min", emin.to_string())
                            .with_arg("max", emax.to_string())
                            .with_arg("wmin", (*emin).min(*fmin).to_string())
                            .with_arg("wmax", (*emax).max(*fmax).to_string())
                            .with_symbol(context)
                            .with_expected_found(expected.to_string(), found.to_string())
                            .with_hint_key("E_RANGE_VIOLATION.subrange.hint"),
                        );
                    }
                    return;
                }
                (Some(_), None) => {}
            },
            (
                Ty::Fixed {
                    name: en,
                    range: er,
                    ..
                },
                Ty::Fixed {
                    name: fn_,
                    range: fr,
                    ..
                },
            ) if en == fn_ => match (er, fr) {
                (None, _) => return,
                (Some((emin, emax)), Some((fmin, fmax))) => {
                    if fmin >= emin && fmax <= emax {
                        return;
                    }
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_RANGE_VIOLATION",
                            "E_RANGE_VIOLATION.subrange.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("fmin", fmin.to_string())
                        .with_arg("fmax", fmax.to_string())
                        .with_arg("min", emin.to_string())
                        .with_arg("max", emax.to_string())
                        .with_arg("wmin", (*emin).min(*fmin).to_string())
                        .with_arg("wmax", (*emax).max(*fmax).to_string())
                        .with_symbol(context)
                        .with_expected_found(expected.to_string(), found.to_string())
                        .with_hint_key("E_RANGE_VIOLATION.subrange.hint"),
                    );
                    return;
                }
                (Some(_), None) => {}
            },
            (Ty::Bps { min, max }, Ty::Bps { min: fmin, max: fmax }) => {
                if fmin >= min && fmax <= max {
                    return;
                }
                if fmin == fmax {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_RANGE_VIOLATION",
                            "E_RANGE_VIOLATION.lit.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("val", fmin.to_string())
                        .with_arg("min", min.to_string())
                        .with_arg("max", max.to_string())
                        .with_symbol(context)
                        .with_expected_found(expected.to_string(), fmin.to_string())
                        .with_hint_key("E_RANGE_VIOLATION.lit.hint"),
                    );
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_RANGE_VIOLATION",
                            "E_RANGE_VIOLATION.subrange.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("fmin", fmin.to_string())
                        .with_arg("fmax", fmax.to_string())
                        .with_arg("min", min.to_string())
                        .with_arg("max", max.to_string())
                        .with_arg("wmin", (*min).min(*fmin).to_string())
                        .with_arg("wmax", (*max).max(*fmax).to_string())
                        .with_symbol(context)
                        .with_expected_found(expected.to_string(), found.to_string())
                        .with_hint_key("E_RANGE_VIOLATION.subrange.hint"),
                    );
                }
                return;
            }
            (Ty::Option(e_in), Ty::Option(f_in)) => {
                self.check_assignable(e_in, f_in, expr, span, context);
                return;
            }
            (Ty::Result(e_ok, e_err), Ty::Result(f_ok, f_err)) => {
                self.check_assignable(e_ok, f_ok, expr, span, context);
                self.check_assignable(e_err, f_err, expr, span, context);
                return;
            }
            (Ty::Array(e_el, en), Ty::Array(f_el, fn_)) if en == fn_ => {
                self.check_assignable(e_el, f_el, expr, span, context);
                return;
            }
            (Ty::Slice(e_el), Ty::Slice(f_el)) => {
                self.check_assignable(e_el, f_el, expr, span, context);
                return;
            }
            (Ty::RingBuf(e_el, en), Ty::RingBuf(f_el, fn_)) if en == fn_ => {
                self.check_assignable(e_el, f_el, expr, span, context);
                return;
            }
            _ => {}
        }

        self.diags.push(
            Diagnostic::error_key(
                "E_TYPE_MISMATCH",
                "E_TYPE_MISMATCH.assign.msg",
                &self.file,
                span,
            )
            .with_arg("context", context)
            .with_arg("expected", expected.to_string())
            .with_arg("found", found.to_string())
            .with_symbol(context)
            .with_expected_found(expected.to_string(), found.to_string()),
        );
    }

    /// 合并两个分支类型（支持 `Never` 吸收与同基类型不同精化区间凸包合并）。
    fn unify_branch_tys(&mut self, a: &Ty, b: &Ty, span: Span, context: &str) -> Ty {
        if *a == Ty::Never {
            return b.clone();
        }
        if *b == Ty::Never || a == b {
            return a.clone();
        }
        match (a, b) {
            (
                Ty::Int {
                    width: wa,
                    range: ra,
                },
                Ty::Int {
                    width: wb,
                    range: rb,
                },
            ) if wa == wb => {
                let merged = match (ra, rb) {
                    (Some((a1, a2)), Some((b1, b2))) => Some(((*a1).min(*b1), (*a2).max(*b2))),
                    _ => None,
                };
                Ty::Int {
                    width: *wa,
                    range: merged,
                }
            }
            (
                Ty::Fixed {
                    name: na,
                    scale: sa,
                    range: ra,
                },
                Ty::Fixed {
                    name: nb,
                    range: rb,
                    ..
                },
            ) if na == nb => {
                let merged = match (ra, rb) {
                    (Some((a1, a2)), Some((b1, b2))) => Some(((*a1).min(*b1), (*a2).max(*b2))),
                    _ => None,
                };
                Ty::Fixed {
                    name: na.clone(),
                    scale: *sa,
                    range: merged,
                }
            }
            (
                Ty::Bps {
                    min: a1,
                    max: a2,
                },
                Ty::Bps {
                    min: b1,
                    max: b2,
                },
            ) => Ty::Bps {
                min: (*a1).min(*b1),
                max: (*a2).max(*b2),
            },
            (Ty::Option(ia), Ty::Option(ib)) => {
                Ty::Option(Box::new(self.unify_branch_tys(ia, ib, span, context)))
            }
            (Ty::Result(oa, ea), Ty::Result(ob, eb)) => Ty::Result(
                Box::new(self.unify_branch_tys(oa, ob, span, context)),
                Box::new(self.unify_branch_tys(ea, eb, span, context)),
            ),
            _ => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", context)
                    .with_arg("expected", a.to_string())
                    .with_arg("found", b.to_string())
                    .with_expected_found(a.to_string(), b.to_string()),
                );
                a.clone()
            }
        }
    }

    /// 对二元操作数对执行双向期望类型传播（强制剥离精化区间，避免 `x: I32<5..=10>; x + 1` 误报），
    /// 并维护同表达式左到右求值的 Slice 读集与临时借用冻结。
    fn check_binary_pair_contextual(
        &mut self,
        left: &Expr,
        right: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        same_type_sides: bool,
        expected: Option<&Ty>,
    ) -> (Option<Ty>, Option<Ty>) {
        if Self::is_contextual_int_expr(left) && Self::is_contextual_int_expr(right) {
            let exp_int = expected.and_then(|t| match t.strip_refinement() {
                Ty::Int { width, .. } => Some(Ty::Int { width, range: None }),
                _ => None,
            });
            let lty = self
                .check_expr(left, env, ctx, exp_int.as_ref())
                .map(|(t, _)| t);
            let rty = self
                .check_expr(right, env, ctx, exp_int.as_ref())
                .map(|(t, _)| t);
            return (lty, rty);
        }
        if Self::is_contextual_int_expr(left) && !Self::is_contextual_int_expr(right) {
            let rty = self.check_expr(right, env, ctx, None).map(|(t, _)| t);
            let l_exp = rty.as_ref().map(|rt| {
                if same_type_sides {
                    rt.strip_refinement()
                } else if matches!(rt, Ty::Fixed { .. }) {
                    Ty::i64()
                } else {
                    rt.strip_refinement()
                }
            });
            let lty = self
                .check_expr(left, env, ctx, l_exp.as_ref())
                .map(|(t, _)| t);
            (lty, rty)
        } else {
            let left_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[right]);
            let left_res = self.check_expr(left, env, &left_ctx, None);
            let mut right_ctx = ctx.clone();
            let lty = left_res.map(|(t, roots)| {
                self.freeze_if_slice(&mut right_ctx, &t, &roots);
                t
            });
            let r_exp = if Self::is_contextual_int_expr(right) {
                lty.as_ref().map(|lt| {
                    if same_type_sides {
                        lt.strip_refinement()
                    } else if matches!(lt, Ty::Fixed { .. }) {
                        Ty::i64()
                    } else {
                        lt.strip_refinement()
                    }
                })
            } else if same_type_sides {
                lty.as_ref().map(Ty::strip_refinement)
            } else {
                None
            };
            let rty = self
                .check_expr(right, env, &right_ctx, r_exp.as_ref())
                .map(|(t, _)| t);
            (lty, rty)
        }
    }

    fn check_expr(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        // 优先尝试原子有符号字面量折叠（含 `-i64::MIN` / `-i128::MIN` / `-92233720368.54775808_px`）
        if let Some(res) = self.try_check_atomic_literal(expr, expected) {
            return res;
        }

        let res: ExprCheckRes = match &expr.kind {
            ExprKind::UnitLit => Some((Ty::Unit, vec![])),
            ExprKind::BoolLit(_) => Some((Ty::Bool, vec![])),
            ExprKind::StrLit(_) => Some((Ty::Str, vec![])),
            ExprKind::IntLit { .. } | ExprKind::DecLit { .. } => unreachable!(),
            ExprKind::Ident(name) => match env.get(name) {
                Some(entry) => {
                    let roots = if entry.ty.contains_slice(&self.info.structs, &self.info.enums) {
                        self.effective_slice_roots(entry.var_id, &entry.slice_roots)
                    } else {
                        vec![]
                    };
                    Some((entry.ty.clone(), roots))
                }
                None => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_IDENT",
                            "E_UNKNOWN_IDENT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", name)
                        .with_symbol(name),
                    );
                    None
                }
            },
            ExprKind::StateField { field } => {
                let Some((state_name, fields)) = ctx.state_fields else {
                    self.diags.push(Diagnostic::error_key(
                        "E_SM_SCOPE",
                        "E_SM_SCOPE.state.msg",
                        &self.file,
                        expr.span,
                    ));
                    return None;
                };
                match fields.get(field) {
                    Some(ty) => Some((ty.clone(), vec![])),
                    None => {
                        let valid: Vec<&str> = fields.keys().map(String::as_str).collect();
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_FIELD",
                                "E_SM_UNKNOWN_FIELD.state.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("state", state_name)
                            .with_arg("field", field)
                            .with_symbol(format!("{state_name}.{field}"))
                            .with_expected_found(format!("{valid:?}"), field.clone())
                            .with_hint_key("E_SM_UNKNOWN_FIELD.state.hint"),
                        );
                        None
                    }
                }
            }
            ExprKind::EventField { field } => {
                let Some((event_name, fields)) = ctx.event_fields else {
                    self.diags.push(Diagnostic::error_key(
                        "E_SM_SCOPE",
                        "E_SM_SCOPE.event.msg",
                        &self.file,
                        expr.span,
                    ));
                    return None;
                };
                match fields.get(field) {
                    Some(ty) => Some((ty.clone(), vec![])),
                    None => {
                        let valid: Vec<&str> = fields.keys().map(String::as_str).collect();
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_FIELD",
                                "E_SM_UNKNOWN_FIELD.event.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("event", event_name)
                            .with_arg("field", field)
                            .with_symbol(format!("{event_name}.{field}"))
                            .with_expected_found(format!("{valid:?}"), field.clone()),
                        );
                        None
                    }
                }
            }
            ExprKind::FieldAccess { base, field } => {
                let (bty, _) = self.check_expr(base, env, ctx, None)?;
                let fty = self.resolve_field_access(&bty, field, expr.span)?;
                Some((fty, vec![]))
            }
            ExprKind::Index { base, index } => {
                let base_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[index]);
                let (bty, broots) = self.check_expr(base, env, &base_ctx, None)?;
                let mut idx_ctx = ctx.clone();
                self.freeze_if_slice(&mut idx_ctx, &bty, &broots);
                if matches!(bty, Ty::Array(_, _)) {
                    if let Some((rvid, rname, _)) = self.expr_root_var(base, env) {
                        idx_ctx.temp_frozen_roots.push((rvid, rname));
                    }
                }
                if let Some((ity, _)) = self.check_expr(index, env, &idx_ctx, Some(&Ty::u64())) {
                    self.check_assignable(&Ty::u64(), &ity, index, index.span, "index");
                }
                match bty {
                    Ty::Array(et, _) | Ty::Slice(et) => Some((*et, vec![])),
                    other => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("context", "index")
                            .with_arg("expected", "Array | Slice")
                            .with_arg("found", other.to_string()),
                        );
                        None
                    }
                }
            }
            ExprKind::Try { expr: inner } => {
                if ctx.in_pure_predicate {
                    self.diags.push(Diagnostic::error_key(
                        "E_TRY_FORBIDDEN_CONTEXT",
                        "E_TRY_FORBIDDEN_CONTEXT.msg",
                        &self.file,
                        expr.span,
                    ));
                }
                let (ity, iroots) = self.check_expr(inner, env, ctx, None)?;
                match ity {
                    Ty::Option(ok_ty) => {
                        if !matches!(ctx.ret_ty, Ty::Option(_)) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TRY_RETURN_MISMATCH",
                                    "E_TRY_RETURN_MISMATCH.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("expected", "Option<...>")
                                .with_arg("found", ctx.ret_ty.to_string()),
                            );
                        }
                        Some((*ok_ty, iroots))
                    }
                    Ty::Result(ok_ty, err_ty) => {
                        match &ctx.ret_ty {
                            Ty::Result(_, ret_err) if ret_err.as_ref() == err_ty.as_ref() => {}
                            _ => {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TRY_RETURN_MISMATCH",
                                        "E_TRY_RETURN_MISMATCH.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("expected", format!("Result<..., {err_ty}>"))
                                    .with_arg("found", ctx.ret_ty.to_string()),
                                );
                            }
                        }
                        Some((*ok_ty, vec![]))
                    }
                    other => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TRY_NON_RESULT",
                                "E_TRY_NON_RESULT.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("ty", other.to_string()),
                        );
                        None
                    }
                }
            }
            ExprKind::FnCall { callee, args } => {
                let Some((param_tys, ret_ty, effs)) = self.info.fn_sigs.get(callee).cloned() else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_FN",
                            "E_UNKNOWN_FN.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", callee)
                        .with_symbol(callee),
                    );
                    return None;
                };
                let mut missing: Vec<String> = effs
                    .into_iter()
                    .filter(|e| !ctx.allowed_effects.contains(e))
                    .collect();
                missing.sort();
                missing.dedup();
                for eff in missing {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_EFFECT_VIOLATION",
                            "E_EFFECT_VIOLATION.transitive.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("context", &ctx.fn_name)
                        .with_arg("callee", callee)
                        .with_arg("effect", &eff)
                        .with_symbol(callee)
                        .with_expected_found(format!("uses [..., {eff}]"), eff.clone())
                        .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
                    );
                }
                if args.len() != param_tys.len() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ARG_COUNT",
                            "E_ARG_COUNT.fn.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("callee", callee)
                        .with_arg("expected", param_tys.len().to_string())
                        .with_arg("found", args.len().to_string())
                        .with_symbol(callee),
                    );
                }
                let mut seq_ctx = ctx.clone();
                for (i, arg) in args.iter().enumerate() {
                    let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
                    let exp_p = param_tys.get(i);
                    if let Some((aty, aroots)) = self.check_expr(arg, env, &arg_ctx, exp_p) {
                        if let Some(pty) = exp_p {
                            self.check_assignable(pty, &aty, arg, arg.span, callee);
                        }
                        self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
                    }
                }
                Some((ret_ty, vec![]))
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.check_method_or_effect_call(expr.id, receiver, method, args, expr.span, env, ctx),
            ExprKind::PathValue {
                type_name,
                type_args,
                member,
            } => self.check_path_value(type_name, type_args, member, expr.span, expected),
            ExprKind::PathCall {
                type_name,
                type_args,
                member,
                args,
            } => self.check_path_call(type_name, type_args, member, args, expr.span, env, ctx, expected),
            ExprKind::PathStruct {
                type_name,
                type_args,
                member,
                fields,
            } => self.check_path_struct(type_name, type_args, member, fields, expr.span, env, ctx),
            ExprKind::StructLit { name, fields } => {
                self.check_struct_lit(name, fields, expr.span, env, ctx)
            }
            ExprKind::ArrayLit { elems } => {
                if elems.is_empty() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_CAPACITY",
                            "E_INVALID_CAPACITY.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("kind", "Array")
                        .with_arg("cap", "0")
                        .with_arg("max", MAX_CONTAINER_CAP.to_string()),
                    );
                    return None;
                }
                let exp_elem = match expected {
                    Some(Ty::Array(et, _)) => Some(et.as_ref()),
                    _ => None,
                };
                let mut elem_ty: Option<Ty> = exp_elem.cloned();
                let mut seq_ctx = ctx.clone();
                for (i, el) in elems.iter().enumerate() {
                    let el_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &elems[i + 1..]);
                    if let Some((t, er)) = self.check_expr(el, env, &el_ctx, elem_ty.as_ref()) {
                        match &elem_ty {
                            Some(et) => {
                                self.check_assignable(et, &t, el, el.span, "array literal");
                            }
                            None => elem_ty = Some(t.strip_refinement()),
                        }
                        self.freeze_if_slice(&mut seq_ctx, &t, &er);
                    }
                }
                let et = elem_ty?;
                if et.contains_slice(&self.info.structs, &self.info.enums) {
                    self.emit_slice_escape(expr.span);
                }
                let arr_ty = Ty::Array(Box::new(et), elems.len());
                self.check_stack_size(&arr_ty, expr.span);
                Some((arr_ty, vec![]))
            }
            ExprKind::ArrayRepeat {
                init,
                count,
                count_span,
            } => {
                if *count == 0 || *count > MAX_CONTAINER_CAP as u128 {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_CAPACITY",
                            "E_INVALID_CAPACITY.msg",
                            &self.file,
                            *count_span,
                        )
                        .with_arg("kind", "Array")
                        .with_arg("cap", count.to_string())
                        .with_arg("max", MAX_CONTAINER_CAP.to_string()),
                    );
                    return None;
                }
                let exp_elem = match expected {
                    Some(Ty::Array(et, _)) => Some(et.as_ref()),
                    _ => None,
                };
                let (et, _) = self.check_expr(init, env, ctx, exp_elem)?;
                let final_et = exp_elem.cloned().unwrap_or_else(|| et.strip_refinement());
                if let Some(ex) = exp_elem {
                    self.check_assignable(ex, &et, init, init.span, "array repeat");
                }
                if final_et.contains_slice(&self.info.structs, &self.info.enums) {
                    self.emit_slice_escape(expr.span);
                }
                let arr_ty = Ty::Array(Box::new(final_et), *count as usize);
                self.check_stack_size(&arr_ty, expr.span);
                Some((arr_ty, vec![]))
            }
            ExprKind::Unary { op, expr: inner } => {
                let inner_exp = match op {
                    UnaryOp::Neg if Self::is_contextual_int_expr(inner) => {
                        expected.and_then(|t| match t.strip_refinement() {
                            Ty::Int { width, .. } if width.is_signed() => Some(Ty::Int {
                                width,
                                range: None,
                            }),
                            _ => None,
                        })
                    }
                    _ => None,
                };
                let (ity, _) = self.check_expr(inner, env, ctx, inner_exp.as_ref())?;
                match op {
                    UnaryOp::Neg => match ity {
                        Ty::Int { width, range } if width.is_signed() => {
                            if let Some((lo, hi)) = range {
                                let (wlo, whi) = width.bounds_i128();
                                let new_lo = hi.checked_neg();
                                let new_hi = lo.checked_neg();
                                match (new_lo, new_hi) {
                                    (Some(nl), Some(nh)) if nl >= wlo && nh <= whi => {
                                        Some((
                                            Ty::Int {
                                                width,
                                                range: Some((nl, nh)),
                                            },
                                            vec![],
                                        ))
                                    }
                                    _ => {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_RANGE_OVERFLOW",
                                                "E_RANGE_OVERFLOW.msg",
                                                &self.file,
                                                expr.span,
                                            )
                                            .with_arg("ty", width.jian_name()),
                                        );
                                        None
                                    }
                                }
                            } else {
                                Some((Ty::Int { width, range: None }, vec![]))
                            }
                        }
                        Ty::Fixed { name, scale, range } => {
                            if let Some((lo, hi)) = range {
                                let nl = -hi;
                                let nh = -lo;
                                if nl < i64::MIN as i128 || nh > i64::MAX as i128 {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_RANGE_OVERFLOW",
                                            "E_RANGE_OVERFLOW.msg",
                                            &self.file,
                                            expr.span,
                                        )
                                        .with_arg("ty", &name),
                                    );
                                    None
                                } else {
                                    Some((
                                        Ty::Fixed {
                                            name,
                                            scale,
                                            range: Some((nl, nh)),
                                        },
                                        vec![],
                                    ))
                                }
                            } else {
                                Some((
                                    Ty::Fixed {
                                        name,
                                        scale,
                                        range: None,
                                    },
                                    vec![],
                                ))
                            }
                        }
                        Ty::Bps { min, max } => {
                            let nl = -(max as i128);
                            let nh = -(min as i128);
                            if nl < i64::MIN as i128 || nh > i64::MAX as i128 {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_RANGE_OVERFLOW",
                                        "E_RANGE_OVERFLOW.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("ty", format!("Bps<{min}..={max}>")),
                                );
                                None
                            } else {
                                Some((
                                    Ty::Bps {
                                        min: nl as i64,
                                        max: nh as i64,
                                    },
                                    vec![],
                                ))
                            }
                        }
                        other => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.neg.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", other.to_string())
                                .with_expected_found("signed Int | Fixed | Bps", other.to_string()),
                            );
                            None
                        }
                    },
                    UnaryOp::Not => {
                        if ity == Ty::Bool {
                            Some((Ty::Bool, vec![]))
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.not.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", ity.to_string())
                                .with_expected_found("Bool", ity.to_string()),
                            );
                            None
                        }
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                self.check_binary(*op, left, right, expr.span, env, ctx, expected)
            }
            ExprKind::If(node) => self.check_if_expr(node, env, ctx, expected),
            ExprKind::Match { scrutinee, arms } => {
                let (ty_opt, roots, _, _) =
                    self.check_match(expr.id, scrutinee, arms, expr.span, env, ctx, expected, true);
                ty_opt.map(|t| (t, roots))
            }
            ExprKind::Block(blk) => self.check_value_block(blk, env, ctx, expected),
        };

        if let Some((ref ty, _)) = res {
            self.info.expr_tys.insert(expr.id, ty.clone());
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn check_binary(
        &mut self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        let same_sides = !matches!(op, BinaryOp::Mul | BinaryOp::Div);
        let arith_exp = if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem
        ) {
            expected
        } else {
            None
        };
        let (lty, rty) =
            self.check_binary_pair_contextual(left, right, env, ctx, same_sides, arith_exp);
        let (lty, rty) = (lty?, rty?);
        let lb = lty.strip_refinement();
        let rb = rty.strip_refinement();

        let res_ty = match op {
            BinaryOp::Add | BinaryOp::Sub => match (&lb, &rb) {
                (Ty::Int { width: wa, .. }, Ty::Int { width: wb, .. }) if wa == wb => {
                    Some(Ty::Int {
                        width: *wa,
                        range: None,
                    })
                }
                (Ty::Fixed { name: na, scale: sa, .. }, Ty::Fixed { name: nb, .. })
                    if na == nb =>
                {
                    Some(Ty::Fixed {
                        name: na.clone(),
                        scale: *sa,
                        range: None,
                    })
                }
                _ => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.add_sub.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("op", op.as_str())
                        .with_arg("lty", lty.to_string())
                        .with_arg("rty", rty.to_string())
                        .with_expected_found(lty.to_string(), rty.to_string())
                        .with_hint_key("E_TYPE_MISMATCH.add_sub.hint"),
                    );
                    None
                }
            },
            BinaryOp::Mul => match (&lb, &rb) {
                (Ty::Int { width: wa, .. }, Ty::Int { width: wb, .. }) if wa == wb => {
                    Some(Ty::Int {
                        width: *wa,
                        range: None,
                    })
                }
                (
                    Ty::Fixed { name: a, .. },
                    Ty::Fixed { name: b, .. },
                ) if (a == "Price" && b == "Qty") || (a == "Qty" && b == "Price") => {
                    Some(Ty::fixed_notional())
                }
                // 通用规则：任意 Fixed 单位均可乘 Bps
                (Ty::Fixed { name, scale, .. }, Ty::Bps { .. })
                | (Ty::Bps { .. }, Ty::Fixed { name, scale, .. }) => Some(Ty::Fixed {
                    name: name.clone(),
                    scale: *scale,
                    range: None,
                }),
                (Ty::Fixed { name, scale, .. }, Ty::Int { width: IntWidth::I64, .. })
                | (Ty::Int { width: IntWidth::I64, .. }, Ty::Fixed { name, scale, .. }) => {
                    Some(Ty::Fixed {
                        name: name.clone(),
                        scale: *scale,
                        range: None,
                    })
                }
                _ => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.mul.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("lty", lty.to_string())
                        .with_arg("rty", rty.to_string()),
                    );
                    None
                }
            },
            BinaryOp::Div => {
                if Self::const_scalar_zero(right) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_DIV_BY_ZERO",
                            "E_DIV_BY_ZERO.msg",
                            &self.file,
                            right.span,
                        )
                        .with_hint_key("E_DIV_BY_ZERO.hint"),
                    );
                    return None;
                }
                match (&lb, &rb) {
                    (Ty::Int { width: wa, .. }, Ty::Int { width: wb, .. }) if wa == wb => {
                        Some(Ty::Int {
                            width: *wa,
                            range: None,
                        })
                    }
                    // 同量纲定点相除得无量纲 I64 整数倍（支撑 `(px / tick) * tick`）
                    (Ty::Fixed { name: na, .. }, Ty::Fixed { name: nb, .. }) if na == nb => {
                        Some(Ty::i64())
                    }
                    (Ty::Fixed { name, scale, .. }, Ty::Int { width: IntWidth::I64, .. }) => {
                        Some(Ty::Fixed {
                            name: name.clone(),
                            scale: *scale,
                            range: None,
                        })
                    }
                    _ => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.div.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("lty", lty.to_string())
                            .with_arg("rty", rty.to_string()),
                        );
                        None
                    }
                }
            }
            BinaryOp::Rem => {
                if Self::const_scalar_zero(right) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_DIV_BY_ZERO",
                            "E_DIV_BY_ZERO.msg",
                            &self.file,
                            right.span,
                        )
                        .with_hint_key("E_DIV_BY_ZERO.hint"),
                    );
                    return None;
                }
                match (&lb, &rb) {
                    (Ty::Int { width: wa, .. }, Ty::Int { width: wb, .. }) if wa == wb => {
                        Some(Ty::Int {
                            width: *wa,
                            range: None,
                        })
                    }
                    (Ty::Fixed { name: na, scale: sa, .. }, Ty::Fixed { name: nb, .. })
                        if na == nb =>
                    {
                        Some(Ty::Fixed {
                            name: na.clone(),
                            scale: *sa,
                            range: None,
                        })
                    }
                    _ => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.div.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("lty", lty.to_string())
                            .with_arg("rty", rty.to_string()),
                        );
                        None
                    }
                }
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                if lb == rb {
                    Some(Ty::Bool)
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.cmp.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("lty", lty.to_string())
                        .with_arg("rty", rty.to_string())
                        .with_expected_found(lty.to_string(), rty.to_string()),
                    );
                    None
                }
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                if lb == rb && lb.is_ordered_scalar() {
                    Some(Ty::Bool)
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.cmp.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("lty", lty.to_string())
                        .with_arg("rty", rty.to_string())
                        .with_expected_found(lty.to_string(), rty.to_string()),
                    );
                    None
                }
            }
            BinaryOp::And | BinaryOp::Or => {
                if lty == Ty::Bool && rty == Ty::Bool {
                    Some(Ty::Bool)
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.logic.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("op", op.as_str())
                        .with_arg("lty", lty.to_string())
                        .with_arg("rty", rty.to_string())
                        .with_expected_found("Bool", format!("{lty}, {rty}")),
                    );
                    None
                }
            }
        };
        res_ty.map(|t| (t, vec![]))
    }

    #[allow(clippy::too_many_arguments)]
    fn check_method_or_effect_call(
        &mut self,
        expr_id: usize,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        // 1. 识别 `Effect.method(...)` 副作用调用（非局部变量且已注册为 Effect）
        if let ExprKind::Ident(eff_name) = &receiver.kind {
            if !env.contains_key(eff_name) && self.info.effect_sigs.contains_key(eff_name) {
                self.info.effect_calls.insert(expr_id);
                if !ctx.allowed_effects.contains(eff_name) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_EFFECT_VIOLATION",
                            "E_EFFECT_VIOLATION.direct.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("context", &ctx.fn_name)
                        .with_arg("effect", eff_name)
                        .with_arg("method", method)
                        .with_symbol(format!("{eff_name}.{method}"))
                        .with_expected_found(format!("uses [..., {eff_name}]"), eff_name.clone())
                        .with_hint_key("E_EFFECT_VIOLATION.direct.hint"),
                    );
                }
                let Some((params, ret_ty)) = self
                    .info
                    .effect_sigs
                    .get(eff_name)
                    .and_then(|m| m.get(method))
                    .cloned()
                else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_EFFECT_METHOD",
                            "E_UNKNOWN_EFFECT_METHOD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("effect", eff_name)
                        .with_arg("method", method)
                        .with_symbol(format!("{eff_name}.{method}")),
                    );
                    return None;
                };
                if args.len() != params.len() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ARG_COUNT",
                            "E_ARG_COUNT.effect.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("effect", eff_name)
                        .with_arg("method", method)
                        .with_arg("expected", params.len().to_string())
                        .with_arg("found", args.len().to_string())
                        .with_symbol(format!("{eff_name}.{method}")),
                    );
                }
                let mut seq_ctx = ctx.clone();
                for (i, arg) in args.iter().enumerate() {
                    let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
                    let exp_p = params.get(i);
                    if let Some((aty, aroots)) = self.check_expr(arg, env, &arg_ctx, exp_p) {
                        if let Some(pty) = exp_p {
                            self.check_assignable(pty, &aty, arg, arg.span, method);
                        }
                        self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
                    }
                }
                return Some((ret_ty, vec![]));
            }
        }

        // 2. 普通值方法调用（严格维护 receiver -> args[0] -> args[1]... 左到右活跃读集与借用冻结）
        let is_mutating_method = matches!(
            method,
            "set" | "push_overwrite" | "try_push" | "pop_front" | "clear"
        );
        let mut args_ctx = ctx.clone();
        let mut already_aliased = false;
        let (rty, r_roots) = if is_mutating_method {
            let vis = Self::visible_var_ids(env);
            let mut cur_reads = ctx.future_reads.clone();
            for a in args {
                collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
            }
            let (ty_opt, aliased) = self.check_lvalue_mutable(receiver, env, ctx, &cur_reads);
            already_aliased = aliased;
            let ty = ty_opt?;
            if let Some((rvid, rname, _)) = self.expr_root_var(receiver, env) {
                args_ctx.temp_frozen_roots.push((rvid, rname));
            }
            (ty, vec![])
        } else {
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, args);
            let (ty, roots) = self.check_expr(receiver, env, &recv_ctx, None)?;
            self.freeze_if_slice(&mut args_ctx, &ty, &roots);
            if !args.is_empty()
                && matches!(ty, Ty::Array(_, _) | Ty::RingBuf(_, _) | Ty::FixedStr(_))
            {
                if let Some((rvid, rname, _)) = self.expr_root_var(receiver, env) {
                    args_ctx.temp_frozen_roots.push((rvid, rname));
                }
            }
            (ty, roots)
        };
        let base_rty = rty.strip_refinement();

        let check_arity = |this: &mut Self, exp: usize| -> bool {
            if args.len() != exp {
                this.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &this.file, span)
                        .with_arg("callee", format!("{base_rty}.{method}"))
                        .with_arg("expected", exp.to_string())
                        .with_arg("found", args.len().to_string()),
                );
                false
            } else {
                true
            }
        };

        let res = match base_rty.clone() {
            Ty::Int { width, .. } => {
                let int_ty = Ty::Int { width, range: None };
                match method {
                    "checked_add" | "checked_sub" | "checked_mul" | "checked_div" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&int_ty))
                            {
                                self.check_assignable(&int_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some((Ty::Option(Box::new(int_ty)), vec![]))
                    }
                    "saturating_add" | "saturating_sub" | "saturating_mul" | "min" | "max"
                    | "rem_euclid" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&int_ty))
                            {
                                self.check_assignable(&int_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some((int_ty, vec![]))
                    }
                    "abs" if width.is_signed() => {
                        let _ = check_arity(self, 0);
                        Some((Ty::Option(Box::new(int_ty)), vec![]))
                    }
                    "saturating_abs" if width.is_signed() => {
                        let _ = check_arity(self, 0);
                        Some((int_ty, vec![]))
                    }
                    _ => {
                        self.emit_unknown_method(&base_rty, method, span);
                        None
                    }
                }
            }
            Ty::Fixed { name, scale, .. } => {
                let u_ty = Ty::Fixed {
                    name,
                    scale,
                    range: None,
                };
                match method {
                    "raw" => {
                        let _ = check_arity(self, 0);
                        Some((Ty::i64(), vec![]))
                    }
                    "checked_add" | "checked_sub" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&u_ty))
                            {
                                self.check_assignable(&u_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some((Ty::Option(Box::new(u_ty)), vec![]))
                    }
                    "saturating_add" | "saturating_sub" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&u_ty))
                            {
                                self.check_assignable(&u_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some((u_ty, vec![]))
                    }
                    "abs" => {
                        let _ = check_arity(self, 0);
                        Some((Ty::Option(Box::new(u_ty)), vec![]))
                    }
                    "saturating_abs" => {
                        let _ = check_arity(self, 0);
                        Some((u_ty, vec![]))
                    }
                    _ => {
                        self.emit_unknown_method(&u_ty, method, span);
                        None
                    }
                }
            }
            Ty::Option(inner) => match method {
                "is_some" | "is_none" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Bool, vec![]))
                }
                "unwrap_or" => {
                    let mut roots = r_roots;
                    if check_arity(self, 1) {
                        if let Some((aty, aroots)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&inner))
                        {
                            self.check_assignable(&inner, &aty, &args[0], args[0].span, method);
                            roots.extend(aroots);
                        }
                    }
                    Some((*inner, roots))
                }
                _ => {
                    self.emit_unknown_method(&Ty::Option(inner), method, span);
                    None
                }
            },
            Ty::Result(ok, err) => match method {
                "is_ok" | "is_err" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Bool, vec![]))
                }
                _ => {
                    self.emit_unknown_method(&Ty::Result(ok, err), method, span);
                    None
                }
            },
            Ty::Array(elem, _) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::u64(), vec![]))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Option(elem), vec![]))
                }
                "set" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(&args_ctx, env, &args[1..]);
                        if let Some((ity, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &ity, &args[0], args[0].span, method);
                        }
                        if let Some((vty, _)) =
                            self.check_expr(&args[1], env, &args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[1], args[1].span, method);
                        }
                    }
                    Some((Ty::Bool, vec![]))
                }
                "as_slice" => {
                    let _ = check_arity(self, 0);
                    let roots = match self.expr_root_var(receiver, env) {
                        Some(triple) => vec![triple],
                        None => vec![(0, "__temp".to_string(), ctx.scope_depth + 1)],
                    };
                    Some((Ty::Slice(elem), roots))
                }
                "slice" => {
                    if check_arity(self, 2) {
                        for (i, a) in args.iter().enumerate() {
                            let a_ctx = self.ctx_with_extra_exprs(&args_ctx, env, &args[i + 1..]);
                            if let Some((aty, _)) =
                                self.check_expr(a, env, &a_ctx, Some(&Ty::u64()))
                            {
                                self.check_assignable(&Ty::u64(), &aty, a, a.span, method);
                            }
                        }
                    }
                    let roots = match self.expr_root_var(receiver, env) {
                        Some(triple) => vec![triple],
                        None => vec![(0, "__temp".to_string(), ctx.scope_depth + 1)],
                    };
                    Some((Ty::Option(Box::new(Ty::Slice(elem))), roots))
                }
                _ => {
                    self.emit_unknown_method(&base_rty, method, span);
                    None
                }
            },
            Ty::Slice(elem) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::u64(), vec![]))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Bool, vec![]))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Option(elem), vec![]))
                }
                "slice" => {
                    if check_arity(self, 2) {
                        for (i, a) in args.iter().enumerate() {
                            let a_ctx = self.ctx_with_extra_exprs(&args_ctx, env, &args[i + 1..]);
                            if let Some((aty, _)) =
                                self.check_expr(a, env, &a_ctx, Some(&Ty::u64()))
                            {
                                self.check_assignable(&Ty::u64(), &aty, a, a.span, method);
                            }
                        }
                    }
                    Some((Ty::Option(Box::new(Ty::Slice(elem))), r_roots))
                }
                _ => {
                    self.emit_unknown_method(&Ty::Slice(elem), method, span);
                    None
                }
            },
            Ty::FixedStr(cap) => match method {
                "len" | "cap" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::u64(), vec![]))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Bool, vec![]))
                }
                "byte_at" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some((
                        Ty::Option(Box::new(Ty::Int {
                            width: IntWidth::U8,
                            range: None,
                        })),
                        vec![],
                    ))
                }
                "to_ascii_uppercase" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::FixedStr(cap), vec![]))
                }
                "eq_str" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Bool, vec![]))
                }
                _ => {
                    self.emit_unknown_method(&Ty::FixedStr(cap), method, span);
                    None
                }
            },
            Ty::RingBuf(elem, _) => match method {
                "len" | "cap" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::u64(), vec![]))
                }
                "is_empty" | "is_full" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Bool, vec![]))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Option(elem), vec![]))
                }
                "last" | "pop_front" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Option(elem), vec![]))
                }
                "push_overwrite" => {
                    if check_arity(self, 1) {
                        if let Some((vty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Option(elem), vec![]))
                }
                "try_push" => {
                    if check_arity(self, 1) {
                        if let Some((vty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[0], args[0].span, method);
                        }
                    }
                    Some((Ty::Bool, vec![]))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some((Ty::Unit, vec![]))
                }
                _ => {
                    self.emit_unknown_method(&base_rty, method, span);
                    None
                }
            },
            other => {
                self.emit_unknown_method(&other, method, span);
                None
            }
        };
        // 可变方法实参求值期间可能重绑了外部 mut Slice 指向接收者，实参检毕后须实时复核活跃别名冲突
        if is_mutating_method && !already_aliased {
            if let Some((root_vid, root_name, _)) = self.expr_root_var(receiver, env) {
                self.check_active_slice_conflict(
                    root_vid,
                    &root_name,
                    receiver.span,
                    &ctx.active_slices,
                    &ctx.future_reads,
                );
            }
        }
        res
    }

    fn emit_unknown_method(&mut self, ty: &Ty, method: &str, span: Span) {
        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_METHOD", "E_UNKNOWN_METHOD.msg", &self.file, span)
                .with_arg("ty", ty.to_string())
                .with_arg("method", method)
                .with_symbol(format!("{ty}.{method}")),
        );
    }

    fn check_path_value(
        &mut self,
        type_name: &str,
        type_args: &[PathArg],
        member: &str,
        span: Span,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        if type_name == "Option" && member == "None" {
            let inner = if !type_args.is_empty() {
                match type_args {
                    [PathArg::Type(tr)] => self.resolve_type(tr, span, true)?,
                    _ => {
                        self.emit_invalid_path_type_args("Option", "Option<T>", type_args.len(), span);
                        return None;
                    }
                }
            } else if let Some(Ty::Option(t)) = expected {
                (**t).clone()
            } else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_ANNOTATION_NEEDED",
                        "E_TYPE_ANNOTATION_NEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("expr", "Option::None"),
                );
                return None;
            };
            let res_ty = Ty::Option(Box::new(inner));
            if !res_ty.is_valid_local_slice_type(&self.info.structs, &self.info.enums) {
                self.emit_slice_escape(span);
            }
            return Some((res_ty, vec![]));
        }

        if let Some(ed) = self.info.enums.get(type_name).cloned() {
            if !type_args.is_empty() {
                self.emit_invalid_path_type_args(
                    type_name,
                    "no type arguments",
                    type_args.len(),
                    span,
                );
                return None;
            }
            let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_VARIANT",
                        "E_UNKNOWN_VARIANT.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("enum_name", type_name)
                    .with_arg("variant", member),
                );
                return None;
            };
            if !matches!(v.kind, EnumVariantDefKind::Unit) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", format!("{type_name}::{member}"))
                    .with_arg("expected", "variant payload")
                    .with_arg("found", "unit variant"),
                );
                return None;
            }
            return Some((Ty::Enum(type_name.to_string()), vec![]));
        }

        self.diags.push(
            Diagnostic::error_key(
                "E_UNKNOWN_VARIANT",
                "E_UNKNOWN_VARIANT.msg",
                &self.file,
                span,
            )
            .with_arg("enum_name", type_name)
            .with_arg("variant", member),
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn check_path_call(
        &mut self,
        type_name: &str,
        type_args: &[PathArg],
        member: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        // 1. Option::Some(v)
        if type_name == "Option" && member == "Some" {
            let exp_inner = if !type_args.is_empty() {
                match type_args {
                    [PathArg::Type(tr)] => Some(self.resolve_type(tr, span, true)?),
                    _ => {
                        self.emit_invalid_path_type_args("Option", "Option<T>", type_args.len(), span);
                        return None;
                    }
                }
            } else if let Some(Ty::Option(t)) = expected {
                Some((**t).clone())
            } else {
                None
            };
            if args.len() != 1 {
                self.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                        .with_arg("callee", "Option::Some")
                        .with_arg("expected", "1")
                        .with_arg("found", args.len().to_string()),
                );
                return None;
            }
            let (vty, vroots) = self.check_expr(&args[0], env, ctx, exp_inner.as_ref())?;
            let final_in = exp_inner.clone().unwrap_or_else(|| vty.strip_refinement());
            if let Some(ex) = exp_inner {
                self.check_assignable(&ex, &vty, &args[0], args[0].span, "Option::Some");
            }
            let res_ty = Ty::Option(Box::new(final_in));
            if !res_ty.is_valid_local_slice_type(&self.info.structs, &self.info.enums) {
                self.emit_slice_escape(span);
            }
            return Some((res_ty, vroots));
        }

        // 2. Result::Ok(v) / Result::Err(e)
        if type_name == "Result" && (member == "Ok" || member == "Err") {
            let (exp_ok, exp_err) = if !type_args.is_empty() {
                match type_args {
                    [PathArg::Type(t1), PathArg::Type(t2)] => (
                        Some(self.resolve_type(t1, span, true)?),
                        Some(self.resolve_type(t2, span, true)?),
                    ),
                    _ => {
                        self.emit_invalid_path_type_args(
                            "Result",
                            "Result<T, E>",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                }
            } else if let Some(Ty::Result(ok, err)) = expected {
                (Some((**ok).clone()), Some((**err).clone()))
            } else {
                (None, None)
            };
            if args.len() != 1 {
                self.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                        .with_arg("callee", format!("Result::{member}"))
                        .with_arg("expected", "1")
                        .with_arg("found", args.len().to_string()),
                );
                return None;
            }

            let (ok_ty, err_ty) = if member == "Ok" {
                let (vty, _) = self.check_expr(&args[0], env, ctx, exp_ok.as_ref())?;
                let ok_t = exp_ok.clone().unwrap_or_else(|| vty.strip_refinement());
                if let Some(ex) = exp_ok {
                    self.check_assignable(&ex, &vty, &args[0], args[0].span, "Result::Ok");
                }
                let Some(err_t) = exp_err else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_ANNOTATION_NEEDED",
                            "E_TYPE_ANNOTATION_NEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("expr", "Result::Ok"),
                    );
                    return None;
                };
                (ok_t, err_t)
            } else {
                let (ety, _) = self.check_expr(&args[0], env, ctx, exp_err.as_ref())?;
                let err_t = exp_err.clone().unwrap_or_else(|| ety.strip_refinement());
                if let Some(ex) = exp_err {
                    self.check_assignable(&ex, &ety, &args[0], args[0].span, "Result::Err");
                }
                let Some(ok_t) = exp_ok else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_ANNOTATION_NEEDED",
                            "E_TYPE_ANNOTATION_NEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("expr", "Result::Err"),
                    );
                    return None;
                };
                (ok_t, err_t)
            };
            let res_ty = Ty::Result(Box::new(ok_ty), Box::new(err_ty));
            if res_ty.contains_slice(&self.info.structs, &self.info.enums) {
                self.emit_slice_escape(span);
            }
            return Some((res_ty, vec![]));
        }

        // 3. 精确位宽整数转换 `Target::from(x)` / `Target::try_from(x)`
        if let Some(target_w) = IntWidth::from_type_name(type_name) {
            if member == "from" || member == "try_from" {
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        type_name,
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return None;
                }
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", format!("{type_name}::{member}"))
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (aty, _) = self.check_expr(&args[0], env, ctx, None)?;
                let Ty::Int { width: src_w, .. } = aty else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[0].span,
                        )
                        .with_arg("context", format!("{type_name}::{member}"))
                        .with_arg("expected", "integer")
                        .with_arg("found", aty.to_string()),
                    );
                    return None;
                };
                let tgt = Ty::Int {
                    width: target_w,
                    range: None,
                };
                if member == "from" {
                    if !target_w.is_lossless_from(src_w) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_LOSSY_CONVERSION",
                                "E_LOSSY_CONVERSION.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("src", src_w.jian_name())
                            .with_arg("dst", target_w.jian_name())
                            .with_hint_key("E_LOSSY_CONVERSION.hint"),
                        );
                    }
                    return Some((tgt, vec![]));
                } else {
                    return Some((Ty::Option(Box::new(tgt)), vec![]));
                }
            }
        }

        // 4. 定点单位构造器 `Unit::from_raw(i64)` / `Unit::from_int(i64)`
        if let Some(u) = self.info.units.get(type_name).cloned() {
            if member == "from_raw" || member == "from_int" {
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        type_name,
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return None;
                }
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", format!("{type_name}::{member}"))
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                if let Some((aty, _)) = self.check_expr(&args[0], env, ctx, Some(&Ty::i64())) {
                    self.check_assignable(&Ty::i64(), &aty, &args[0], args[0].span, member);
                }
                let u_ty = Ty::Fixed {
                    name: u.name,
                    scale: u.scale,
                    range: None,
                };
                return if member == "from_raw" {
                    Some((u_ty, vec![]))
                } else {
                    Some((Ty::Option(Box::new(u_ty)), vec![]))
                };
            }
        }

        // 5. FixedStr<N>::empty() / from_str(Str) / from_ascii(Slice<U8>)
        if type_name == "FixedStr" {
            let cap_opt = if !type_args.is_empty() {
                match type_args {
                    [PathArg::ConstInt(n, csp)] => {
                        if *n == 0 || *n > MAX_FIXED_STR_CAP as u128 {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_CAPACITY",
                                    "E_INVALID_CAPACITY.msg",
                                    &self.file,
                                    *csp,
                                )
                                .with_arg("kind", "FixedStr")
                                .with_arg("cap", n.to_string())
                                .with_arg("max", MAX_FIXED_STR_CAP.to_string()),
                            );
                            return None;
                        }
                        Some(*n as usize)
                    }
                    _ => {
                        self.emit_invalid_path_type_args(
                            "FixedStr",
                            "FixedStr<N>",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                }
            } else if let Some(Ty::FixedStr(n)) = expected {
                Some(*n)
            } else if let Some(Ty::Option(inner)) = expected {
                if let Ty::FixedStr(n) = inner.as_ref() {
                    Some(*n)
                } else {
                    None
                }
            } else {
                None
            };
            let Some(cap) = cap_opt else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_ANNOTATION_NEEDED",
                        "E_TYPE_ANNOTATION_NEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("expr", format!("FixedStr::{member}")),
                );
                return None;
            };
            return match member {
                "empty" => {
                    if !args.is_empty() {
                        self.diags.push(
                            Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                .with_arg("callee", "FixedStr::empty")
                                .with_arg("expected", "0")
                                .with_arg("found", args.len().to_string()),
                        );
                    }
                    Some((Ty::FixedStr(cap), vec![]))
                }
                "from_str" => {
                    if args.len() != 1 {
                        self.diags.push(
                            Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                .with_arg("callee", "FixedStr::from_str")
                                .with_arg("expected", "1")
                                .with_arg("found", args.len().to_string()),
                        );
                    } else if let Some((aty, _)) =
                        self.check_expr(&args[0], env, ctx, Some(&Ty::Str))
                    {
                        self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, "from_str");
                    }
                    Some((Ty::Option(Box::new(Ty::FixedStr(cap))), vec![]))
                }
                "from_ascii" => {
                    let exp_arg = Ty::Slice(Box::new(Ty::Int {
                        width: IntWidth::U8,
                        range: None,
                    }));
                    if args.len() != 1 {
                        self.diags.push(
                            Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                .with_arg("callee", "FixedStr::from_ascii")
                                .with_arg("expected", "1")
                                .with_arg("found", args.len().to_string()),
                        );
                    } else if let Some((aty, _)) =
                        self.check_expr(&args[0], env, ctx, Some(&exp_arg))
                    {
                        self.check_assignable(&exp_arg, &aty, &args[0], args[0].span, "from_ascii");
                    }
                    Some((Ty::Option(Box::new(Ty::FixedStr(cap))), vec![]))
                }
                _ => {
                    self.emit_unknown_method(&Ty::FixedStr(cap), member, span);
                    None
                }
            };
        }

        // 6. RingBuf<T, N>::new()
        if type_name == "RingBuf" && member == "new" {
            let (elem_ty, cap) = if !type_args.is_empty() {
                match type_args {
                    [PathArg::Type(tr), PathArg::ConstInt(n, csp)] => {
                        if *n == 0 || *n > MAX_CONTAINER_CAP as u128 {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_CAPACITY",
                                    "E_INVALID_CAPACITY.msg",
                                    &self.file,
                                    *csp,
                                )
                                .with_arg("kind", "RingBuf")
                                .with_arg("cap", n.to_string())
                                .with_arg("max", MAX_CONTAINER_CAP.to_string()),
                            );
                            return None;
                        }
                        let et = self.resolve_type(tr, *csp, true)?;
                        (et, *n as usize)
                    }
                    _ => {
                        self.emit_invalid_path_type_args(
                            "RingBuf",
                            "RingBuf<T, N>",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                }
            } else if let Some(Ty::RingBuf(et, n)) = expected {
                ((**et).clone(), *n)
            } else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_ANNOTATION_NEEDED",
                        "E_TYPE_ANNOTATION_NEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("expr", "RingBuf::new"),
                );
                return None;
            };
            if !args.is_empty() {
                self.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                        .with_arg("callee", "RingBuf::new")
                        .with_arg("expected", "0")
                        .with_arg("found", args.len().to_string()),
                );
            }
            if elem_ty.contains_slice(&self.info.structs, &self.info.enums) {
                self.emit_slice_escape(span);
            }
            let rb = Ty::RingBuf(Box::new(elem_ty), cap);
            self.check_stack_size(&rb, span);
            return Some((rb, vec![]));
        }

        // 7. 用户枚举元组变体构造 `Enum::Variant(args...)`
        if let Some(ed) = self.info.enums.get(type_name).cloned() {
            if !type_args.is_empty() {
                self.emit_invalid_path_type_args(
                    type_name,
                    "no type arguments",
                    type_args.len(),
                    span,
                );
                return None;
            }
            let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_VARIANT",
                        "E_UNKNOWN_VARIANT.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("enum_name", type_name)
                    .with_arg("variant", member),
                );
                return None;
            };
            let EnumVariantDefKind::Tuple(ref field_tys) = v.kind else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", format!("{type_name}::{member}"))
                    .with_arg("expected", "tuple variant")
                    .with_arg("found", "non-tuple variant"),
                );
                return None;
            };
            if args.len() != field_tys.len() {
                self.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                        .with_arg("callee", format!("{type_name}::{member}"))
                        .with_arg("expected", field_tys.len().to_string())
                        .with_arg("found", args.len().to_string()),
                );
            }
            let mut seq_ctx = ctx.clone();
            for (i, arg) in args.iter().enumerate() {
                let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
                let exp_f = field_tys.get(i);
                if let Some((aty, aroots)) = self.check_expr(arg, env, &arg_ctx, exp_f) {
                    if let Some(fty) = exp_f {
                        self.check_assignable(fty, &aty, arg, arg.span, member);
                    }
                    self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
                }
            }
            return Some((Ty::Enum(type_name.to_string()), vec![]));
        }

        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_METHOD", "E_UNKNOWN_METHOD.msg", &self.file, span)
                .with_arg("ty", type_name)
                .with_arg("method", member),
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn check_path_struct(
        &mut self,
        type_name: &str,
        type_args: &[PathArg],
        member: &str,
        fields: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        if !type_args.is_empty() {
            self.emit_invalid_path_type_args(
                type_name,
                "no type arguments",
                type_args.len(),
                span,
            );
            return None;
        }
        let Some(ed) = self.info.enums.get(type_name).cloned() else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_UNKNOWN_VARIANT",
                    "E_UNKNOWN_VARIANT.msg",
                    &self.file,
                    span,
                )
                .with_arg("enum_name", type_name)
                .with_arg("variant", member),
            );
            return None;
        };
        let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_UNKNOWN_VARIANT",
                    "E_UNKNOWN_VARIANT.msg",
                    &self.file,
                    span,
                )
                .with_arg("enum_name", type_name)
                .with_arg("variant", member),
            );
            return None;
        };
        let EnumVariantDefKind::Struct(ref expected_fields) = v.kind else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TYPE_MISMATCH",
                    "E_TYPE_MISMATCH.assign.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", format!("{type_name}::{member}"))
                .with_arg("expected", "struct variant")
                .with_arg("found", "non-struct variant"),
            );
            return None;
        };
        let owner = format!("{type_name}::{member}");
        self.check_named_field_inits(&owner, expected_fields, fields, span, env, ctx);
        Some((Ty::Enum(type_name.to_string()), vec![]))
    }

    fn check_struct_lit(
        &mut self,
        name: &str,
        fields: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        let Some(sd) = self.info.structs.get(name).cloned() else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_PARSE_UNKNOWN_TYPE",
                    "E_PARSE_UNKNOWN_TYPE.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", name),
            );
            return None;
        };
        self.check_named_field_inits(name, &sd.fields, fields, span, env, ctx);
        Some((Ty::Struct(name.to_string()), vec![]))
    }

    fn check_named_field_inits(
        &mut self,
        owner: &str,
        expected_fields: &[(String, Ty)],
        inits: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) {
        let exp_map: HashMap<&str, &Ty> = expected_fields
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect();
        let mut seen = HashSet::new();
        let mut seq_ctx = ctx.clone();
        for (i, (fname, fexpr, fspan)) in inits.iter().enumerate() {
            if !seen.insert(fname.as_str()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STRUCT_DUP_FIELD",
                        "E_STRUCT_DUP_FIELD.msg",
                        &self.file,
                        *fspan,
                    )
                    .with_arg("owner", owner)
                    .with_arg("field", fname),
                );
                continue;
            }
            let Some(ety) = exp_map.get(fname.as_str()).copied() else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STRUCT_EXTRA_FIELD",
                        "E_STRUCT_EXTRA_FIELD.msg",
                        &self.file,
                        *fspan,
                    )
                    .with_arg("owner", owner)
                    .with_arg("field", fname),
                );
                continue;
            };
            let rest: Vec<&Expr> = inits[i + 1..].iter().map(|(_, e, _)| e).collect();
            let f_ctx = self.ctx_with_extra_expr_refs(&seq_ctx, env, &rest);
            if let Some((vty, vroots)) = self.check_expr(fexpr, env, &f_ctx, Some(ety)) {
                self.check_assignable(ety, &vty, fexpr, *fspan, owner);
                self.freeze_if_slice(&mut seq_ctx, &vty, &vroots);
            }
        }
        for (req_name, _) in expected_fields {
            if !seen.contains(req_name.as_str()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STRUCT_MISSING_FIELD",
                        "E_STRUCT_MISSING_FIELD.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("owner", owner)
                    .with_arg("field", req_name),
                );
            }
        }
    }

    fn check_value_block(
        &mut self,
        blk: &Block,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        let mut inner_ctx = ctx.clone();
        inner_ctx.scope_depth += 1;
        let mut inner_env = env.clone();
        let (_, stmts_diverge) =
            self.check_stmts(&blk.stmts, blk.tail.as_deref(), &mut inner_env, &inner_ctx);
        if let Some(ref tail) = blk.tail {
            let mut tail_ctx = inner_ctx.clone();
            self.sync_env_active_slices(&inner_env, &mut tail_ctx.active_slices);
            let (ty, roots) = self.check_expr(tail, &inner_env, &tail_ctx, expected)?;
            // 任何借用块内局部变量的 Slice/Option<Slice> 均不得作为值块结果逃逸到外层作用域
            if ty.contains_slice(&self.info.structs, &self.info.enums)
                && roots.iter().any(|(_, _, d)| *d > ctx.scope_depth)
            {
                self.emit_slice_escape(blk.span);
            }
            Some((ty, roots))
        } else if stmts_diverge {
            Some((Ty::Never, vec![]))
        } else {
            Some((Ty::Unit, vec![]))
        }
    }

    fn check_if_expr(
        &mut self,
        node: &IfNode,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        let vis = Self::visible_var_ids(env);
        let mut cond_ctx = ctx.clone();
        collect_read_var_ids_in_if_branches(node, &vis, &mut cond_ctx.future_reads);
        if let Some((cty, _)) = self.check_expr(&node.cond, env, &cond_ctx, Some(&Ty::Bool)) {
            if cty != Ty::Bool && cty != Ty::Never {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.if_cond.msg",
                        &self.file,
                        node.cond.span,
                    )
                    .with_expected_found("Bool", cty.to_string()),
                );
            }
        }
        let Some(ref eb) = node.else_branch else {
            self.diags.push(Diagnostic::error_key(
                "E_IF_EXPR_MISSING_ELSE",
                "E_IF_EXPR_MISSING_ELSE.msg",
                &self.file,
                node.span,
            ));
            let _ = self.check_value_block(&node.then_block, env, ctx, expected);
            return None;
        };

        let then_res = self.check_value_block(&node.then_block, env, ctx, expected);
        let else_res = match eb.as_ref() {
            ElseBranch::Block(b) => self.check_value_block(b, env, ctx, expected),
            ElseBranch::ElseIf(inner) => self.check_if_expr(inner, env, ctx, expected),
        };
        let ((tty, mut troots), (ety, eroots)) = (then_res?, else_res?);
        troots.extend(eroots);
        if let Some(ex) = expected {
            let then_expr = node.then_block.tail.as_deref().unwrap_or(&node.cond);
            let (else_span, else_expr): (Span, &Expr) = match eb.as_ref() {
                ElseBranch::Block(b) => (b.span, b.tail.as_deref().unwrap_or(&node.cond)),
                ElseBranch::ElseIf(inner) => (inner.span, &inner.cond),
            };
            if tty != Ty::Never {
                self.check_assignable(ex, &tty, then_expr, node.then_block.span, "if expr");
            }
            if ety != Ty::Never {
                self.check_assignable(ex, &ety, else_expr, else_span, "if expr");
            }
            let out_ty = if tty == Ty::Never && ety == Ty::Never {
                Ty::Never
            } else {
                ex.clone()
            };
            Some((out_ty, troots))
        } else {
            let merged = self.unify_branch_tys(&tty, &ety, node.span, "if expr");
            Some((merged, troots))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_match(
        &mut self,
        match_id: usize,
        scrutinee: &Expr,
        arms: &[MatchArm],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
        is_expr: bool,
    ) -> (Option<Ty>, SliceRoots, bool, bool) {
        let vis = Self::visible_var_ids(env);
        let mut scrut_ctx = ctx.clone();
        collect_read_var_ids_in_match_arms(arms, &vis, &mut scrut_ctx.future_reads);
        let Some((scrut_ty, scrut_roots)) = self.check_expr(scrutinee, env, &scrut_ctx, None) else {
            return (None, vec![], false, false);
        };
        let mut matrix: Vec<Vec<NormPat>> = Vec::new();
        let mut has_top_wildcard = false;
        let mut arm_ty_acc: Option<Ty> = None;
        let mut all_roots: SliceRoots = Vec::new();
        let mut all_arms_return = true;
        let mut all_arms_diverge = true;

        for arm in arms {
            let mut first_binds: Option<BTreeMap<String, Ty>> = None;
            let mut norm_alts = Vec::new();
            for pat in &arm.patterns {
                if matches!(pat.kind, PatternKind::Wildcard | PatternKind::Binding(_)) {
                    has_top_wildcard = true;
                }
                let mut binds = BTreeMap::new();
                // 向模式检查保留完整精化类型（如 Bps<0..=1000>、I32<1..=10>），仅在标量字面量模式求值时剥离精化区间
                let np = self.check_pattern(pat, &scrut_ty, &mut binds);
                if let Some(ref fb) = first_binds {
                    if bindings_signature(fb) != bindings_signature(&binds) {
                        self.diags.push(Diagnostic::error_key(
                            "E_PAT_OR_BINDING_MISMATCH",
                            "E_PAT_OR_BINDING_MISMATCH.msg",
                            &self.file,
                            pat.span,
                        ));
                    }
                } else {
                    first_binds = Some(binds);
                }
                norm_alts.push(np);
            }
            let arm_pat = if norm_alts.len() == 1 {
                norm_alts.pop().unwrap()
            } else {
                NormPat::Or(norm_alts)
            };

            if !is_useful(
                &matrix,
                std::slice::from_ref(&arm_pat),
                std::slice::from_ref(&scrut_ty),
                &self.info.structs,
                &self.info.enums,
            ) {
                self.diags.push(Diagnostic::warning_key(
                    "W_MATCH_UNREACHABLE_ARM",
                    "W_MATCH_UNREACHABLE_ARM.msg",
                    &self.file,
                    arm.span,
                ));
            }
            matrix.push(vec![arm_pat]);

            let mut arm_env = env.clone();
            let mut arm_ctx = ctx.clone();
            arm_ctx.scope_depth += 1;
            if let Some(binds) = first_binds {
                for (bname, bty) in binds {
                    let vid = self.alloc_var_id();
                    let broots = if bty.contains_slice(&self.info.structs, &self.info.enums) {
                        arm_ctx
                            .active_slices
                            .insert(vid, (bname.clone(), scrut_roots.clone()));
                        scrut_roots.clone()
                    } else {
                        vec![]
                    };
                    arm_env.insert(
                        bname,
                        VarEntry {
                            var_id: vid,
                            ty: bty,
                            mutable: false,
                            scope_depth: arm_ctx.scope_depth,
                            slice_roots: broots,
                        },
                    );
                }
            }

            if is_expr {
                if let Some((bty, broots)) =
                    self.check_expr(&arm.body, &arm_env, &arm_ctx, expected)
                {
                    if bty != Ty::Never {
                        all_arms_return = false;
                        all_arms_diverge = false;
                        if let Some(ex) = expected {
                            self.check_assignable(ex, &bty, &arm.body, arm.span, "match arm");
                        }
                    }
                    all_roots.extend(broots);
                    arm_ty_acc = Some(match arm_ty_acc {
                        None => bty,
                        Some(prev) => self.unify_branch_tys(&prev, &bty, arm.span, "match arm"),
                    });
                } else {
                    all_arms_return = false;
                    all_arms_diverge = false;
                }
            } else {
                match &arm.body.kind {
                    ExprKind::Block(blk) => {
                        let (ret, div) = self.check_stmts(
                            &blk.stmts,
                            blk.tail.as_deref(),
                            &mut arm_env,
                            &arm_ctx,
                        );
                        let (arm_ty, tail_returns, tail_diverges) = if let Some(ref t) = blk.tail {
                            let mut tail_ctx = arm_ctx.clone();
                            self.sync_env_active_slices(&arm_env, &mut tail_ctx.active_slices);
                            match self.check_expr(t, &arm_env, &tail_ctx, None) {
                                Some((ty, roots)) => {
                                    if ty.contains_slice(&self.info.structs, &self.info.enums)
                                        && roots.iter().any(|(_, _, d)| *d > ctx.scope_depth)
                                    {
                                        self.emit_slice_escape(blk.span);
                                    }
                                    let is_n = ty == Ty::Never;
                                    (Some(ty), is_n, is_n)
                                }
                                None => (None, false, false),
                            }
                        } else if div {
                            (Some(Ty::Never), false, true)
                        } else {
                            (Some(Ty::Unit), false, false)
                        };
                        if !(ret || tail_returns) {
                            all_arms_return = false;
                        }
                        if !(div || tail_diverges) {
                            all_arms_diverge = false;
                        }
                        if let Some(ty) = arm_ty {
                            arm_ty_acc = Some(match arm_ty_acc {
                                None => ty,
                                Some(prev) => {
                                    self.unify_branch_tys(&prev, &ty, arm.span, "match arm")
                                }
                            });
                        }
                    }
                    _ => {
                        if let Some((ty, _)) = self.check_expr(&arm.body, &arm_env, &arm_ctx, None)
                        {
                            if ty != Ty::Never {
                                all_arms_return = false;
                                all_arms_diverge = false;
                            }
                            arm_ty_acc = Some(match arm_ty_acc {
                                None => ty,
                                Some(prev) => {
                                    self.unify_branch_tys(&prev, &ty, arm.span, "match arm")
                                }
                            });
                        } else {
                            all_arms_return = false;
                            all_arms_diverge = false;
                        }
                    }
                }
            }
        }

        // 穷尽性检验
        let still_missing = is_useful(
            &matrix,
            &[NormPat::Wild],
            std::slice::from_ref(&scrut_ty),
            &self.info.structs,
            &self.info.enums,
        );
        if still_missing {
            let missing = witness_missing(&matrix, &scrut_ty, &self.info.structs, &self.info.enums);
            self.diags.push(
                Diagnostic::error_key(
                    "E_MATCH_NON_EXHAUSTIVE",
                    "E_MATCH_NON_EXHAUSTIVE.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", scrut_ty.to_string())
                .with_arg("missing", &missing)
                .with_hint_key("E_MATCH_NON_EXHAUSTIVE.hint"),
            );
            all_arms_return = false;
        } else if scrut_ty.contains_refinement(&self.info.structs, &self.info.enums)
            && !has_top_wildcard
        {
            self.info.refined_match_needs_fallback.insert(match_id);
        }

        let final_ty = if arms.is_empty() && !still_missing {
            Some(Ty::Never)
        } else if let Some(ex) = expected {
            if arm_ty_acc == Some(Ty::Never) {
                Some(Ty::Never)
            } else {
                Some(ex.clone())
            }
        } else {
            arm_ty_acc
        };
        (
            final_ty,
            all_roots,
            all_arms_return && !still_missing,
            all_arms_diverge && !still_missing,
        )
    }

    fn eval_pattern_scalar(&mut self, b: &ScalarBound, ty: &Ty) -> Option<i128> {
        let base_ty = ty.strip_refinement();
        match &base_ty {
            Ty::Int { width, .. } => self.eval_int_bound(b, *width),
            Ty::Bps { .. } => self.eval_int_bound(b, IntWidth::I64),
            Ty::Fixed { name, .. } => {
                let u = self.info.units.get(name)?.clone();
                self.eval_fixed_bound(b, &u).map(|v| v as i128)
            }
            _ => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        b.span,
                    )
                    .with_arg("context", "match pattern")
                    .with_arg("expected", base_ty.to_string())
                    .with_arg("found", b.to_string()),
                );
                None
            }
        }
    }

    fn check_pattern(
        &mut self,
        pat: &Pattern,
        base_ty: &Ty,
        binds: &mut BTreeMap<String, Ty>,
    ) -> NormPat {
        match &pat.kind {
            PatternKind::Wildcard => NormPat::Wild,
            PatternKind::Binding(name) => {
                if binds.insert(name.clone(), base_ty.clone()).is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_PAT_DUP_BINDING",
                            "E_PAT_DUP_BINDING.msg",
                            &self.file,
                            pat.span,
                        )
                        .with_arg("name", name),
                    );
                }
                NormPat::Wild
            }
            PatternKind::Bool(b) => {
                if *base_ty != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            pat.span,
                        )
                        .with_arg("context", "match pattern")
                        .with_arg("expected", base_ty.to_string())
                        .with_arg("found", "Bool"),
                    );
                    return NormPat::Wild;
                }
                NormPat::Bool(*b)
            }
            PatternKind::Scalar(sb) => match self.eval_pattern_scalar(sb, base_ty) {
                Some(v) => NormPat::Range(v, v),
                None => NormPat::Wild,
            },
            PatternKind::ScalarRange { start, end } => {
                let Some(lo) = self.eval_pattern_scalar(start, base_ty) else {
                    return NormPat::Wild;
                };
                let Some(hi) = self.eval_pattern_scalar(end, base_ty) else {
                    return NormPat::Wild;
                };
                if lo > hi {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_RANGE",
                            "E_INVALID_RANGE.msg",
                            &self.file,
                            pat.span,
                        )
                        .with_arg("min", lo.to_string())
                        .with_arg("max", hi.to_string())
                        .with_hint_key("E_INVALID_RANGE.hint"),
                    );
                    return NormPat::Wild;
                }
                NormPat::Range(lo, hi)
            }
            PatternKind::VariantUnit { enum_name, variant } => {
                if enum_name == "Option" && variant == "None" {
                    if !matches!(base_ty, Ty::Option(_)) {
                        self.emit_pat_mismatch(base_ty, "Option::None", pat.span);
                        return NormPat::Wild;
                    }
                    return NormPat::Ctor("Option::None".to_string(), vec![]);
                }
                if let Ty::Enum(ename) = base_ty {
                    if ename == enum_name {
                        if let Some(ed) = self.info.enums.get(ename) {
                            if let Some(v) = ed.variants.iter().find(|v| &v.name == variant) {
                                if matches!(v.kind, EnumVariantDefKind::Unit) {
                                    return NormPat::Ctor(format!("{ename}::{variant}"), vec![]);
                                }
                            } else {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_UNKNOWN_VARIANT",
                                        "E_UNKNOWN_VARIANT.msg",
                                        &self.file,
                                        pat.span,
                                    )
                                    .with_arg("enum_name", ename)
                                    .with_arg("variant", variant),
                                );
                                return NormPat::Wild;
                            }
                        }
                    }
                }
                self.emit_pat_mismatch(base_ty, &format!("{enum_name}::{variant}"), pat.span);
                NormPat::Wild
            }
            PatternKind::VariantTuple {
                enum_name,
                variant,
                pats,
            } => {
                if enum_name == "Option" && variant == "Some" {
                    if let Ty::Option(inner) = base_ty {
                        if pats.len() != 1 {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_ARG_COUNT",
                                    "E_ARG_COUNT.fn.msg",
                                    &self.file,
                                    pat.span,
                                )
                                .with_arg("callee", "Option::Some")
                                .with_arg("expected", "1")
                                .with_arg("found", pats.len().to_string()),
                            );
                            return NormPat::Wild;
                        }
                        let sub = self.check_pattern(&pats[0], inner, binds);
                        return NormPat::Ctor("Option::Some".to_string(), vec![sub]);
                    }
                    self.emit_pat_mismatch(base_ty, "Option::Some(...)", pat.span);
                    return NormPat::Wild;
                }
                if enum_name == "Result" && (variant == "Ok" || variant == "Err") {
                    if let Ty::Result(ok, err) = base_ty {
                        if pats.len() != 1 {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_ARG_COUNT",
                                    "E_ARG_COUNT.fn.msg",
                                    &self.file,
                                    pat.span,
                                )
                                .with_arg("callee", format!("Result::{variant}"))
                                .with_arg("expected", "1")
                                .with_arg("found", pats.len().to_string()),
                            );
                            return NormPat::Wild;
                        }
                        let inner = if variant == "Ok" { ok } else { err };
                        let sub = self.check_pattern(&pats[0], inner, binds);
                        return NormPat::Ctor(format!("Result::{variant}"), vec![sub]);
                    }
                    self.emit_pat_mismatch(base_ty, &format!("Result::{variant}(...)"), pat.span);
                    return NormPat::Wild;
                }
                if let Ty::Enum(ename) = base_ty {
                    if ename == enum_name {
                        if let Some(ed) = self.info.enums.get(ename).cloned() {
                            if let Some(v) = ed.variants.iter().find(|v| &v.name == variant) {
                                if let EnumVariantDefKind::Tuple(ref ftys) = v.kind {
                                    if pats.len() != ftys.len() {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_ARG_COUNT",
                                                "E_ARG_COUNT.fn.msg",
                                                &self.file,
                                                pat.span,
                                            )
                                            .with_arg("callee", format!("{ename}::{variant}"))
                                            .with_arg("expected", ftys.len().to_string())
                                            .with_arg("found", pats.len().to_string()),
                                        );
                                        return NormPat::Wild;
                                    }
                                    let subs: Vec<NormPat> = pats
                                        .iter()
                                        .zip(ftys.iter())
                                        .map(|(p, t)| self.check_pattern(p, t, binds))
                                        .collect();
                                    return NormPat::Ctor(format!("{ename}::{variant}"), subs);
                                }
                            } else {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_UNKNOWN_VARIANT",
                                        "E_UNKNOWN_VARIANT.msg",
                                        &self.file,
                                        pat.span,
                                    )
                                    .with_arg("enum_name", ename)
                                    .with_arg("variant", variant),
                                );
                                return NormPat::Wild;
                            }
                        }
                    }
                }
                self.emit_pat_mismatch(base_ty, &format!("{enum_name}::{variant}(...)"), pat.span);
                NormPat::Wild
            }
            PatternKind::VariantStruct {
                enum_name,
                variant,
                fields,
                has_rest,
            } => {
                if let Ty::Enum(ename) = base_ty {
                    if ename == enum_name {
                        if let Some(ed) = self.info.enums.get(ename).cloned() {
                            if let Some(v) = ed.variants.iter().find(|v| &v.name == variant) {
                                if let EnumVariantDefKind::Struct(ref decl_fields) = v.kind {
                                    let subs = self.check_struct_pat_fields(
                                        &format!("{ename}::{variant}"),
                                        decl_fields,
                                        fields,
                                        *has_rest,
                                        pat.span,
                                        binds,
                                    );
                                    return NormPat::Ctor(format!("{ename}::{variant}"), subs);
                                }
                            } else {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_UNKNOWN_VARIANT",
                                        "E_UNKNOWN_VARIANT.msg",
                                        &self.file,
                                        pat.span,
                                    )
                                    .with_arg("enum_name", ename)
                                    .with_arg("variant", variant),
                                );
                                return NormPat::Wild;
                            }
                        }
                    }
                }
                self.emit_pat_mismatch(
                    base_ty,
                    &format!("{enum_name}::{variant} {{ ... }}"),
                    pat.span,
                );
                NormPat::Wild
            }
            PatternKind::Struct {
                struct_name,
                fields,
                has_rest,
            } => {
                if let Ty::Struct(sname) = base_ty {
                    if sname == struct_name {
                        if let Some(sd) = self.info.structs.get(sname).cloned() {
                            let subs = self.check_struct_pat_fields(
                                sname,
                                &sd.fields,
                                fields,
                                *has_rest,
                                pat.span,
                                binds,
                            );
                            return NormPat::Ctor(sname.clone(), subs);
                        }
                    }
                }
                self.emit_pat_mismatch(base_ty, &format!("{struct_name} {{ ... }}"), pat.span);
                NormPat::Wild
            }
        }
    }

    fn check_struct_pat_fields(
        &mut self,
        owner: &str,
        decl_fields: &[(String, Ty)],
        pat_fields: &[(String, Pattern, Span)],
        has_rest: bool,
        span: Span,
        binds: &mut BTreeMap<String, Ty>,
    ) -> Vec<NormPat> {
        let mut by_name: HashMap<&str, &Pattern> = HashMap::new();
        for (fname, fpat, fspan) in pat_fields {
            if !decl_fields.iter().any(|(dn, _)| dn == fname) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_PAT_UNKNOWN_FIELD",
                        "E_PAT_UNKNOWN_FIELD.msg",
                        &self.file,
                        *fspan,
                    )
                    .with_arg("owner", owner)
                    .with_arg("field", fname),
                );
                continue;
            }
            if by_name.insert(fname.as_str(), fpat).is_some() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_PAT_DUP_BINDING",
                        "E_PAT_DUP_BINDING.msg",
                        &self.file,
                        *fspan,
                    )
                    .with_arg("name", fname),
                );
            }
        }
        let mut subs = Vec::with_capacity(decl_fields.len());
        for (dname, dty) in decl_fields {
            if let Some(fpat) = by_name.get(dname.as_str()) {
                subs.push(self.check_pattern(fpat, dty, binds));
            } else {
                if !has_rest {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_PAT_MISSING_FIELD",
                            "E_PAT_MISSING_FIELD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("owner", owner)
                        .with_arg("field", dname),
                    );
                }
                subs.push(NormPat::Wild);
            }
        }
        subs
    }

    fn emit_pat_mismatch(&mut self, expected: &Ty, found: &str, span: Span) {
        self.diags.push(
            Diagnostic::error_key(
                "E_TYPE_MISMATCH",
                "E_TYPE_MISMATCH.assign.msg",
                &self.file,
                span,
            )
            .with_arg("context", "match pattern")
            .with_arg("expected", expected.to_string())
            .with_arg("found", found),
        );
    }

    fn check_state_machine(&mut self, sm: &StateMachineDecl) {
        let mut states: HashMap<String, (&StateDecl, HashMap<String, Ty>)> = HashMap::new();
        let mut initial_states = Vec::new();
        for s in &sm.states {
            if s.is_initial {
                initial_states.push(s.name.clone());
            }
            if s.is_initial && s.is_terminal {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_INVALID_STATE_FLAGS",
                        "E_SM_INVALID_STATE_FLAGS.msg",
                        &self.file,
                        s.span,
                    )
                    .with_arg("state", &s.name),
                );
            }
            let mut flds = HashMap::new();
            for f in &s.fields {
                if let Some(ty) = self.resolve_type(&f.ty, f.span, true) {
                    if ty.contains_slice(&self.info.structs, &self.info.enums) {
                        self.emit_slice_escape(f.span);
                    }
                    if flds.insert(f.name.clone(), ty).is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUP_FIELD",
                                "E_SM_DUP_FIELD.state.msg",
                                &self.file,
                                f.span,
                            )
                            .with_arg("state", &s.name)
                            .with_arg("field", &f.name),
                        );
                    }
                }
            }
            self.info
                .sm_state_fields
                .insert((sm.name.clone(), s.name.clone()), flds.clone());
            if states.insert(s.name.clone(), (s, flds)).is_some() {
                self.diags.push(
                    Diagnostic::error_key("E_SM_DUP_STATE", "E_SM_DUP_STATE.msg", &self.file, s.span)
                        .with_arg("sm", &sm.name)
                        .with_arg("state", &s.name),
                );
            }
        }
        if initial_states.len() != 1 {
            self.diags.push(
                Diagnostic::error_key(
                    "E_SM_INITIAL_STATE",
                    "E_SM_INITIAL_STATE.msg",
                    &self.file,
                    sm.span,
                )
                .with_arg("sm", &sm.name)
                .with_arg("count", initial_states.len().to_string())
                .with_symbol(&sm.name)
                .with_hint_key("E_SM_INITIAL_STATE.hint"),
            );
        }

        let mut events: HashMap<String, HashMap<String, Ty>> = HashMap::new();
        for ev in &sm.events {
            let mut flds = HashMap::new();
            for f in &ev.fields {
                if let Some(ty) = self.resolve_type(&f.ty, f.span, true) {
                    if ty.contains_slice(&self.info.structs, &self.info.enums) {
                        self.emit_slice_escape(f.span);
                    }
                    if flds.insert(f.name.clone(), ty).is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUP_FIELD",
                                "E_SM_DUP_FIELD.event.msg",
                                &self.file,
                                f.span,
                            )
                            .with_arg("event", &ev.name)
                            .with_arg("field", &f.name),
                        );
                    }
                }
            }
            self.info
                .sm_event_fields
                .insert((sm.name.clone(), ev.name.clone()), flds.clone());
            if events.insert(ev.name.clone(), flds).is_some() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_DUP_EVENT",
                        "E_SM_DUP_EVENT.msg",
                        &self.file,
                        ev.span,
                    )
                    .with_arg("sm", &sm.name)
                    .with_arg("event", &ev.name),
                );
            }
        }

        let empty_env: HashMap<String, VarEntry> = HashMap::new();
        let mut handled: HashMap<(String, String), (bool, usize, bool)> = HashMap::new();
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();

        for rule in &sm.rules {
            match rule {
                TransitionRule::On {
                    from_state,
                    event,
                    guard,
                    to_state,
                    field_inits,
                    span,
                } => {
                    let Some((from_decl, from_fields)) = states.get(from_state) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.from.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("state", from_state)
                            .with_symbol(from_state),
                        );
                        continue;
                    };
                    if from_decl.is_terminal {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_TERMINAL_TRANSITION",
                                "E_SM_TERMINAL_TRANSITION.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("state", from_state)
                            .with_symbol(from_state),
                        );
                    }
                    let Some(ev_fields) = events.get(event) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_EVENT",
                                "E_SM_UNKNOWN_EVENT.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("event", event)
                            .with_symbol(event),
                        );
                        continue;
                    };
                    let Some((_, to_fields)) = states.get(to_state) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.to.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("state", to_state)
                            .with_symbol(to_state),
                        );
                        continue;
                    };

                    let key = (from_state.clone(), event.clone());
                    let entry = handled.entry(key).or_insert((false, 0, false));
                    let conflicts = entry.0
                        || (guard.is_none() && (entry.2 || entry.1 > 0))
                        || (guard.is_some() && entry.2);
                    if conflicts {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUPLICATE_TRANSITION",
                                "E_SM_DUPLICATE_TRANSITION.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("from", from_state)
                            .with_arg("event", event),
                        );
                    }
                    if guard.is_some() {
                        entry.1 += 1;
                    } else {
                        entry.2 = true;
                    }
                    adj.entry(from_state.clone())
                        .or_default()
                        .push(to_state.clone());

                    let sm_ctx = CheckCtx {
                        fn_name: format!("{}.{from_state}+{event}", sm.name),
                        ret_ty: Ty::Unit,
                        allowed_effects: HashSet::new(),
                        in_pure_predicate: true,
                        loop_depth: 0,
                        scope_depth: 0,
                        future_reads: HashSet::new(),
                        for_frozen_roots: HashSet::new(),
                        active_slices: HashMap::new(),
                        temp_frozen_roots: Vec::new(),
                        state_fields: Some((from_state.as_str(), from_fields)),
                        event_fields: Some((event.as_str(), ev_fields)),
                    };

                    if let Some(g) = guard {
                        if let Some((gty, _)) =
                            self.check_expr(g, &empty_env, &sm_ctx, Some(&Ty::Bool))
                        {
                            if gty != Ty::Bool {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_MISMATCH",
                                        "E_TYPE_MISMATCH.guard.msg",
                                        &self.file,
                                        g.span,
                                    )
                                    .with_expected_found("Bool", gty.to_string()),
                                );
                            }
                        }
                    }

                    let mut initialized = HashSet::new();
                    for (fname, fexpr, fspan) in field_inits {
                        if !initialized.insert(fname.clone()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_DUP_FIELD",
                                    "E_SM_DUP_FIELD.init.msg",
                                    &self.file,
                                    *fspan,
                                )
                                .with_arg("state", to_state)
                                .with_arg("field", fname),
                            );
                            continue;
                        }
                        let Some(expected_ty) = to_fields.get(fname) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_EXTRA_FIELD",
                                    "E_SM_EXTRA_FIELD.msg",
                                    &self.file,
                                    *fspan,
                                )
                                .with_arg("state", to_state)
                                .with_arg("field", fname)
                                .with_symbol(format!("{to_state}.{fname}")),
                            );
                            continue;
                        };
                        if let Some((vty, _)) =
                            self.check_expr(fexpr, &empty_env, &sm_ctx, Some(expected_ty))
                        {
                            self.check_assignable(expected_ty, &vty, fexpr, *fspan, &sm_ctx.fn_name);
                        }
                    }
                    for req_field in to_fields.keys() {
                        if !initialized.contains(req_field) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_MISSING_FIELD",
                                    "E_SM_MISSING_FIELD.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("from", from_state)
                                .with_arg("event", event)
                                .with_arg("to", to_state)
                                .with_arg("field", req_field)
                                .with_symbol(format!("{to_state}.{req_field}"))
                                .with_hint_key("E_SM_MISSING_FIELD.hint"),
                            );
                        }
                    }
                }
                TransitionRule::Deny {
                    from_state,
                    event,
                    span,
                } => {
                    if let Some((from_decl, _)) = states.get(from_state) {
                        if from_decl.is_terminal {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_TERMINAL_TRANSITION",
                                    "E_SM_TERMINAL_TRANSITION.deny.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("state", from_state),
                            );
                        }
                    } else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("state", from_state),
                        );
                        continue;
                    }
                    if !events.contains_key(event) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_EVENT",
                                "E_SM_UNKNOWN_EVENT.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("event", event),
                        );
                        continue;
                    }
                    let key = (from_state.clone(), event.clone());
                    let entry = handled.entry(key).or_insert((false, 0, false));
                    if entry.0 || entry.1 > 0 || entry.2 {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUPLICATE_TRANSITION",
                                "E_SM_DUPLICATE_TRANSITION.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("from", from_state)
                            .with_arg("event", event),
                        );
                    }
                    entry.0 = true;
                }
            }
        }

        // 所有非终态 × 所有事件穷尽检验
        for s in &sm.states {
            if s.is_terminal {
                continue;
            }
            for ev in &sm.events {
                if !handled.contains_key(&(s.name.clone(), ev.name.clone())) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_SM_NON_EXHAUSTIVE",
                            "E_SM_NON_EXHAUSTIVE.msg",
                            &self.file,
                            s.span,
                        )
                        .with_arg("sm", &sm.name)
                        .with_arg("state", &s.name)
                        .with_arg("event", &ev.name)
                        .with_symbol(format!("{}.{}+{}", sm.name, s.name, ev.name))
                        .with_hint_key("E_SM_NON_EXHAUSTIVE.hint"),
                    );
                }
            }
        }

        // 初始态可达性告警
        if initial_states.len() == 1 {
            let mut visited = HashSet::new();
            let mut q = VecDeque::new();
            visited.insert(initial_states[0].clone());
            q.push_back(initial_states[0].clone());
            while let Some(cur) = q.pop_front() {
                if let Some(nexts) = adj.get(&cur) {
                    for nxt in nexts {
                        if visited.insert(nxt.clone()) {
                            q.push_back(nxt.clone());
                        }
                    }
                }
            }
            for s in &sm.states {
                if !visited.contains(&s.name) {
                    self.diags.push(
                        Diagnostic::warning_key(
                            "W_SM_UNREACHABLE_STATE",
                            "W_SM_UNREACHABLE_STATE.msg",
                            &self.file,
                            s.span,
                        )
                        .with_arg("sm", &sm.name)
                        .with_arg("state", &s.name)
                        .with_arg("initial", &initial_states[0])
                        .with_symbol(&s.name),
                    );
                }
            }
        }
    }
}
