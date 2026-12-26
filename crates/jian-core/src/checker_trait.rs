//! 简律 (Jian) Step 3B 特征（`trait`）、实现（`impl`）、受限单态化与双层惰性迭代器静态检查器。
//!
//! 职责边界：
//! - 注册内置 6 大特征（`Iterator` / `Eq` / `Clone` / `Debug` / `Bytes` / `Json`）与用户 `trait`；
//! - 校验 `impl Trait for Target` 的按精确 `pkg_id` 孤儿规则、全局 Coherence、目标合法性、
//!   `uses`/`reads` 上限子集律、签名精确匹配、状态机只读约束与冷热隔离；
//! - 统一解析点号方法调用（含 `StateView<S>` 只读转发）、限定调用 `Trait::method(...)`、
//!   标量与聚合 `mut self` 精化不变性与借用冲突；
//! - 实现有界工作表单态化（深拷贝 `FnDecl` 并全局重编号 `Expr.id`/`Match.id`，防递归爆炸）；
//! - 实现双层惰性 `Iterator`（拥有型一等值迭代器 vs 借用型非逃逸管道视图）6 组合子、8 消费者与 `W_UNUSED_ITERATOR`。

use crate::ast::*;
use crate::checker::{CheckCtx, Checker, SliceRoots, VarEntry};
use crate::checker_pat::collect_read_var_ids_in_expr;
use crate::checker_scope::{ItemMeta, ModuleScope, MoveState, SymKind, ViewKind};
use crate::diag::{Diagnostic, Span};
use crate::types::{
    EnumVariantDefKind, FoldedConst, FormatArgMode, FormatPlan, GenericFnDef, GenericFnParamDef,
    ImplDef, ImplMethodInfo, IntWidth, IterMethodOp, IterPipeKind, MonoFnDecl,
    ResolvedMethodTarget, ResolvedPathTarget, TraitDef, TraitMethodDef, Ty, TypeInfo,
    MAX_ITER_CHAIN_DEPTH, MAX_MONO_DEPTH, MAX_MONO_INSTANCES, MAX_STACK_TYPE_BYTES,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// 内置保留特征归属包 ID 哨兵（绝不等于任何真实用户包 `pkg_id`，确保孤儿规则严格生效）。
pub const BUILTIN_TRAIT_PKG_ID: usize = usize::MAX;

/// 所有内置特征名称列表。
pub const BUILTIN_TRAIT_NAMES: &[&str] = &["Iterator", "Eq", "Clone", "Debug", "Bytes", "Json"];

/// 白名单允许的 5 个 `@derive(...)` 契约名。
pub const DERIVE_WHITELIST: &[&str] = &["Eq", "Clone", "Debug", "Bytes", "Json"];

/// 向 `TypeInfo` 预注册内置 6 大特征（`Iterator`/`Eq`/`Clone`/`Debug`/`Bytes`/`Json`）。
pub fn register_builtin_traits(info: &mut TypeInfo) {
    let self_ty = Ty::TypeParam {
        name: "Self".to_string(),
        bound_trait: String::new(),
        assoc_eq: None,
    };

    // 1. Iterator：仅允许纯 `uses []`，开放用户手写 `impl`
    let mut iter_methods = BTreeMap::new();
    iter_methods.insert(
        "next".to_string(),
        TraitMethodDef {
            name: "next".to_string(),
            receiver: ReceiverKind::MutSelf,
            params: vec![],
            ret_ty: Ty::Option(Box::new(Ty::AssocProj {
                param: "Self".to_string(),
                trait_key: "Iterator".to_string(),
                assoc: "Item".to_string(),
            })),
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Iterator".to_string(),
        TraitDef {
            canonical_key: "Iterator".to_string(),
            name: "Iterator".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: false,
            assoc_types: vec!["Item".to_string()],
            methods: iter_methods,
        },
    );

    // 2. Eq（仅允许 `@derive(Eq)` 或内置自动满足）
    let mut eq_methods = BTreeMap::new();
    eq_methods.insert(
        "eq".to_string(),
        TraitMethodDef {
            name: "eq".to_string(),
            receiver: ReceiverKind::RefSelf,
            params: vec![self_ty.clone()],
            ret_ty: Ty::Bool,
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Eq".to_string(),
        TraitDef {
            canonical_key: "Eq".to_string(),
            name: "Eq".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: true,
            assoc_types: vec![],
            methods: eq_methods,
        },
    );

    // 3. Clone（仅允许 `@derive(Clone)` 或内置自动满足）
    let mut clone_methods = BTreeMap::new();
    clone_methods.insert(
        "clone".to_string(),
        TraitMethodDef {
            name: "clone".to_string(),
            receiver: ReceiverKind::RefSelf,
            params: vec![],
            ret_ty: self_ty.clone(),
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Clone".to_string(),
        TraitDef {
            canonical_key: "Clone".to_string(),
            name: "Clone".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: true,
            assoc_types: vec![],
            methods: clone_methods,
        },
    );

    // 4. Debug（支持 `@derive(Debug)` 与用户手写 `impl Debug` 脱敏打印）
    let mut debug_methods = BTreeMap::new();
    debug_methods.insert(
        "debug_str".to_string(),
        TraitMethodDef {
            name: "debug_str".to_string(),
            receiver: ReceiverKind::RefSelf,
            params: vec![],
            ret_ty: Ty::Str,
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Debug".to_string(),
        TraitDef {
            canonical_key: "Debug".to_string(),
            name: "Debug".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: false,
            assoc_types: vec![],
            methods: debug_methods,
        },
    );

    // 5. Bytes（仅允许 `@derive(Bytes)` 或内置自动满足）
    let mut bytes_methods = BTreeMap::new();
    bytes_methods.insert(
        "to_bytes".to_string(),
        TraitMethodDef {
            name: "to_bytes".to_string(),
            receiver: ReceiverKind::RefSelf,
            params: vec![],
            ret_ty: Ty::AssocProj {
                param: "Self".to_string(),
                trait_key: "Bytes".to_string(),
                assoc: "Encoded".to_string(),
            },
            reads: vec![],
            effects: vec![],
        },
    );
    bytes_methods.insert(
        "from_bytes".to_string(),
        TraitMethodDef {
            name: "from_bytes".to_string(),
            receiver: ReceiverKind::None,
            params: vec![Ty::Slice(Box::new(Ty::Int {
                width: IntWidth::U8,
                range: None,
            }))],
            ret_ty: Ty::Result(Box::new(self_ty.clone()), Box::new(Ty::Str)),
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Bytes".to_string(),
        TraitDef {
            canonical_key: "Bytes".to_string(),
            name: "Bytes".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: true,
            assoc_types: vec!["Encoded".to_string()],
            methods: bytes_methods,
        },
    );

    // 6. Json（仅允许 `@derive(Json)` 或内置自动满足）
    let mut json_methods = BTreeMap::new();
    json_methods.insert(
        "to_json".to_string(),
        TraitMethodDef {
            name: "to_json".to_string(),
            receiver: ReceiverKind::RefSelf,
            params: vec![],
            ret_ty: Ty::Str,
            reads: vec![],
            effects: vec![],
        },
    );
    json_methods.insert(
        "from_json".to_string(),
        TraitMethodDef {
            name: "from_json".to_string(),
            receiver: ReceiverKind::None,
            params: vec![Ty::Str],
            ret_ty: Ty::Result(Box::new(self_ty), Box::new(Ty::Str)),
            reads: vec![],
            effects: vec![],
        },
    );
    info.traits.insert(
        "Json".to_string(),
        TraitDef {
            canonical_key: "Json".to_string(),
            name: "Json".to_string(),
            pkg_id: BUILTIN_TRAIT_PKG_ID,
            vis: Visibility::Pub,
            is_builtin: true,
            derive_only: true,
            assoc_types: vec![],
            methods: json_methods,
        },
    );
}

/// 向 `item_meta` 注册内置 6 大特征，供模块可见性与跨包解析统一查询。
pub fn register_builtin_trait_meta(item_meta: &mut HashMap<String, ItemMeta>) {
    for &tname in BUILTIN_TRAIT_NAMES {
        item_meta.insert(
            tname.to_string(),
            ItemMeta {
                canonical_key: tname.to_string(),
                def_name: tname.to_string(),
                kind: SymKind::Trait,
                pkg_id: BUILTIN_TRAIT_PKG_ID,
                mod_id: usize::MAX,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: None,
            },
        );
    }
}

/// 替换类型树中的 `Self` / 泛型类型参数 `T` 与关联类型投影 `Self::A` / `T::A`。
pub fn subst_ty(
    ty: &Ty,
    self_ty: Option<&Ty>,
    self_assocs: Option<&BTreeMap<String, Ty>>,
    tp_subst: &HashMap<String, Ty>,
    assoc_subst: &HashMap<(String, String), Ty>,
) -> Ty {
    match ty {
        Ty::TypeParam { name, .. } => {
            if name == "Self" {
                if let Some(st) = self_ty {
                    return st.clone();
                }
            }
            if let Some(rep) = tp_subst.get(name) {
                return rep.clone();
            }
            ty.clone()
        }
        Ty::AssocProj { param, assoc, .. } => {
            if param == "Self" {
                if let Some(amap) = self_assocs {
                    if let Some(rep) = amap.get(assoc) {
                        return rep.clone();
                    }
                }
            }
            if let Some(rep) = assoc_subst.get(&(param.clone(), assoc.clone())) {
                return rep.clone();
            }
            ty.clone()
        }
        Ty::Option(inner) => Ty::Option(Box::new(subst_ty(
            inner,
            self_ty,
            self_assocs,
            tp_subst,
            assoc_subst,
        ))),
        Ty::Result(ok, err) => Ty::Result(
            Box::new(subst_ty(ok, self_ty, self_assocs, tp_subst, assoc_subst)),
            Box::new(subst_ty(err, self_ty, self_assocs, tp_subst, assoc_subst)),
        ),
        Ty::Array(e, n) => Ty::Array(
            Box::new(subst_ty(e, self_ty, self_assocs, tp_subst, assoc_subst)),
            *n,
        ),
        Ty::Slice(e) => Ty::Slice(Box::new(subst_ty(
            e,
            self_ty,
            self_assocs,
            tp_subst,
            assoc_subst,
        ))),
        Ty::RingBuf(e, n) => Ty::RingBuf(
            Box::new(subst_ty(e, self_ty, self_assocs, tp_subst, assoc_subst)),
            *n,
        ),
        Ty::HotList(e) => Ty::HotList(Box::new(subst_ty(
            e,
            self_ty,
            self_assocs,
            tp_subst,
            assoc_subst,
        ))),
        Ty::HotMap(k, v) => Ty::HotMap(
            Box::new(subst_ty(k, self_ty, self_assocs, tp_subst, assoc_subst)),
            Box::new(subst_ty(v, self_ty, self_assocs, tp_subst, assoc_subst)),
        ),
        Ty::HotSet(e) => Ty::HotSet(Box::new(subst_ty(
            e,
            self_ty,
            self_assocs,
            tp_subst,
            assoc_subst,
        ))),
        other => other.clone(),
    }
}

/// 校验一个特征方法在候选解析时的结果。
#[derive(Clone, Debug)]
pub enum TraitMethodCandidate {
    UserOrDerivedImpl {
        trait_key: String,
        fn_key: String,
        receiver: ReceiverKind,
        target_ty: Ty,
        params: Vec<Ty>,
        ret_ty: Ty,
        reads: Vec<String>,
        effects: Vec<String>,
    },
    GenericParam {
        param_name: String,
        trait_key: String,
        method_name: String,
        receiver: ReceiverKind,
        params: Vec<Ty>,
        ret_ty: Ty,
        reads: Vec<String>,
        effects: Vec<String>,
    },
    BuiltinAuto {
        trait_key: String,
        method_name: String,
        receiver: ReceiverKind,
        target_ty: Ty,
        params: Vec<Ty>,
        ret_ty: Ty,
    },
}

/// 单态化待展开队列任务项。
#[derive(Clone, Debug)]
pub struct PendingMonoTask {
    pub mono_key: String,
    pub template_key: String,
    pub type_args: Vec<Ty>,
    pub depth: usize,
    pub call_span: Span,
    pub call_file: String,
}

impl Checker {
    /// 判断特征在当前模块作用域内是否可见（内置特征、本模块定义、直接导入或模块导入均可见）。
    pub(crate) fn is_trait_in_scope(&self, trait_key: &str) -> bool {
        if BUILTIN_TRAIT_NAMES.contains(&trait_key) {
            return true;
        }
        if self
            .scope
            .local_syms
            .values()
            .any(|s| s.kind == SymKind::Trait && s.canonical_key == trait_key)
        {
            return true;
        }
        if !self.scope.is_multi_module && self.info.traits.contains_key(trait_key) {
            return true;
        }
        if self
            .scope
            .imported_syms
            .values()
            .any(|s| s.kind == SymKind::Trait && s.canonical_key == trait_key)
        {
            return true;
        }
        false
    }

    /// 解析特征路径（支持内置 6 大特征、本模块 `Trait`、`alias::Trait`）。
    pub(crate) fn resolve_trait_path(&mut self, path: &[String], span: Span) -> Option<String> {
        if path.len() == 1 && BUILTIN_TRAIT_NAMES.contains(&path[0].as_str()) {
            return Some(path[0].clone());
        }
        let before = self.diags.len();
        if let Some((key, SymKind::Trait)) = self.resolve_symbol_head(path, span) {
            return Some(key);
        }
        if self.diags.len() == before {
            self.diags.push(
                Diagnostic::error_key(
                    "E_PARSE_UNKNOWN_TYPE",
                    "E_PARSE_UNKNOWN_TYPE.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", path.join("::")),
            );
        }
        None
    }

    /// 收集当前模块的 `Item::Trait` 名称占位（阶段 1a 调用）。
    pub(crate) fn collect_module_trait_names(&mut self, prog: &Program) {
        for item in &prog.items {
            if let Item::Trait(t) = item {
                if !self.register_type_name(&t.name, t.span) {
                    continue;
                }
                let key = self.scope.canonicalize_local(&t.name);
                if self.info.traits.contains_key(&key) {
                    continue;
                }
                self.info.traits.insert(
                    key.clone(),
                    TraitDef {
                        canonical_key: key.clone(),
                        name: t.name.clone(),
                        pkg_id: self.scope.pkg_id,
                        vis: t.vis,
                        is_builtin: false,
                        derive_only: false,
                        assoc_types: Vec::new(),
                        methods: BTreeMap::new(),
                    },
                );
                if !self.scope.is_multi_module {
                    self.register_item_meta(ItemMeta {
                        canonical_key: key,
                        def_name: t.name.clone(),
                        kind: SymKind::Trait,
                        pkg_id: self.scope.pkg_id,
                        mod_id: self.scope.mod_id,
                        vis: t.vis,
                        forbidden_in_hotfix: false,
                        canonical_effect_id: None,
                    });
                }
            }
        }
    }

    /// 收集当前模块全部 `Item::Trait` 签名（阶段 1b-1：须先于全工程 `impl` 与泛型函数签名解析）。
    pub(crate) fn collect_module_trait_sigs(&mut self, prog: &Program) {
        for item in &prog.items {
            let Item::Trait(t) = item else { continue };
            let tkey = self.scope.canonicalize_local(&t.name);
            let mut assoc_names = Vec::new();
            let mut assoc_seen = HashSet::new();
            for a in &t.assoc_types {
                if !assoc_seen.insert(a.name.clone()) {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_TYPE", "E_DUP_TYPE.msg", &self.file, a.span)
                            .with_arg("name", &a.name),
                    );
                } else {
                    assoc_names.push(a.name.clone());
                }
            }

            // 激活 trait 声明解析上下文：允许签名中使用 `Self` 与 `Self::Assoc`
            self.current_trait_key = Some(tkey.clone());
            self.current_trait_assocs = assoc_seen.clone();
            self.current_self_ty = Some(Ty::TypeParam {
                name: "Self".to_string(),
                bound_trait: tkey.clone(),
                assoc_eq: None,
            });
            self.current_self_assocs.clear();

            let mut methods = BTreeMap::new();
            for m in &t.methods {
                if methods.contains_key(&m.name) {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_FN", "E_DUP_FN.msg", &self.file, m.span)
                            .with_arg("name", &m.name),
                    );
                    continue;
                }
                let mut reads_vec = Vec::new();
                let mut reads_seen = HashSet::new();
                for (rpath, rsp) in &m.reads {
                    if let Some(skey) = self.resolve_state_block_path(rpath, *rsp) {
                        if !reads_seen.insert(skey.clone()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_READS_STATE",
                                    "E_DUP_READS_STATE.msg",
                                    &self.file,
                                    *rsp,
                                )
                                .with_arg("fn_name", &m.name)
                                .with_arg("state", self.display_key(&skey)),
                            );
                        } else {
                            reads_vec.push(skey);
                        }
                    }
                }
                let mut p_tys = Vec::with_capacity(m.params.len());
                for p in &m.params {
                    let ty = self
                        .resolve_type(&p.ty, p.span, false)
                        .unwrap_or(Ty::i64());
                    self.check_local_view_type(&ty, p.span);
                    p_tys.push(ty);
                }
                let ret_ty = self
                    .resolve_type(&m.ret_ty, m.span, false)
                    .unwrap_or(Ty::Unit);
                self.check_no_view_escape(&ret_ty, m.span);

                let mut effs = Vec::new();
                let mut effs_seen = HashSet::new();
                for (epath, esp) in &m.effects {
                    let before = self.diags.len();
                    let Some(ekey) = self.resolve_effect_path(epath, *esp) else {
                        if self.diags.len() == before {
                            let raw = epath.join("::");
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_UNKNOWN_EFFECT",
                                    "E_UNKNOWN_EFFECT.uses.msg",
                                    &self.file,
                                    *esp,
                                )
                                .with_arg("fn_name", &m.name)
                                .with_arg("effect", &raw)
                                .with_symbol(&raw)
                                .with_hint_key("E_UNKNOWN_EFFECT.uses.hint"),
                            );
                        }
                        continue;
                    };
                    if !effs_seen.insert(ekey.clone()) {
                        let raw = epath.join("::");
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DUP_USES_EFFECT",
                                "E_DUP_USES_EFFECT.msg",
                                &self.file,
                                *esp,
                            )
                            .with_arg("fn_name", &m.name)
                            .with_arg("effect", &raw),
                        );
                    } else {
                        effs.push(ekey);
                    }
                }

                methods.insert(
                    m.name.clone(),
                    TraitMethodDef {
                        name: m.name.clone(),
                        receiver: m.receiver,
                        params: p_tys,
                        ret_ty,
                        reads: reads_vec,
                        effects: effs,
                    },
                );
            }

            self.current_trait_key = None;
            self.current_trait_assocs.clear();
            self.current_self_ty = None;

            if let Some(td) = self.info.traits.get_mut(&tkey) {
                td.assoc_types = assoc_names;
                td.methods = methods;
            }
        }
    }

    /// 计算某个具体目标类型的归属 `pkg_id`（内置标量/容器返回 `None`）。
    fn target_type_pkg_id(&self, ty: &Ty) -> Option<usize> {
        match ty {
            Ty::Struct(k)
            | Ty::Enum(k)
            | Ty::StateBlock(k)
            | Ty::StateMachine(k)
            | Ty::Fixed { name: k, .. } => {
                if matches!(k.as_str(), "Price" | "Qty" | "Notional") {
                    return None;
                }
                if let Some(meta) = self.scope.item_meta.get(k) {
                    Some(meta.pkg_id)
                } else {
                    Some(self.scope.pkg_id)
                }
            }
            _ => None,
        }
    }

    /// 校验目标类型是否允许编写用户自定义 `impl`（闭环 `Critical-04` / `Critical-R2-01`）。
    fn validate_impl_target_ty(&mut self, ty: &Ty, span: Span) -> bool {
        if ty.contains_inline_refinement() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_IMPL_INVALID_TARGET",
                    "E_IMPL_INVALID_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", self.fmt_ty(ty))
                .with_arg(
                    "detail",
                    "refinement ranges (top-level or inside containers) are forbidden on `impl` target types",
                ),
            );
            return false;
        }
        match ty {
            Ty::StateView(_)
            | Ty::Slice(_)
            | Ty::Unit
            | Ty::Never
            | Ty::Option(_)
            | Ty::Result(_, _)
            | Ty::StateMachineEvent(_)
            | Ty::StateMachineError(_)
            | Ty::TypeParam { .. }
            | Ty::AssocProj { .. }
            | Ty::Iter(_) => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_IMPL_INVALID_TARGET",
                        "E_IMPL_INVALID_TARGET.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", self.fmt_ty(ty))
                    .with_arg(
                        "detail",
                        "built-in views, sum wrappers, Unit, and Never cannot have custom `impl` blocks",
                    ),
                );
                false
            }
            _ => true,
        }
    }

    /// 收集并静态校验当前模块的全部 `Item::Impl`（阶段 1b-2：在全部 `Trait` 与类型签名就绪后执行）。
    pub(crate) fn collect_module_impls(&mut self, mod_id: usize, prog: &Program) {
        for (item_idx, item) in prog.items.iter().enumerate() {
            let Item::Impl(im) = item else { continue };
            let Some(trait_key) = self.resolve_trait_path(&im.trait_path, im.trait_span) else {
                continue;
            };
            let Some(trait_def) = self.info.traits.get(&trait_key).cloned() else {
                continue;
            };

            // 1. 禁止用户手写内置派生独占契约（`Eq`/`Clone`/`Bytes`/`Json`）
            if trait_def.derive_only {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_IMPL_BUILTIN_DERIVE_ONLY",
                        "E_IMPL_BUILTIN_DERIVE_ONLY.msg",
                        &self.file,
                        im.trait_span,
                    )
                    .with_arg("trait_name", &trait_def.name),
                );
                continue;
            }

            let target_span = im.target_ty.span_opt().unwrap_or(im.span);
            let Some(target_ty) = self.resolve_type(&im.target_ty, target_span, false) else {
                continue;
            };
            if !self.validate_impl_target_ty(&target_ty, target_span) {
                continue;
            }

            // 2. 按精确 `pkg_id` 执行孤儿规则（彻底隔离多主版本兼容桶）
            let trait_local = trait_def.pkg_id == self.scope.pkg_id;
            let target_local = self.target_type_pkg_id(&target_ty) == Some(self.scope.pkg_id);
            if !trait_local && !target_local {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_IMPL_ORPHAN",
                        "E_IMPL_ORPHAN.msg",
                        &self.file,
                        im.span,
                    )
                    .with_arg("pkg", format!("pkg#{}", self.scope.pkg_id))
                    .with_arg("trait_name", self.display_key(&trait_key))
                    .with_arg("target", self.fmt_ty(&target_ty)),
                );
                continue;
            }

            // 3. 全局 Coherence 唯一性检验
            let target_key = target_ty.target_type_key();
            if self
                .info
                .impls
                .contains_key(&(trait_key.clone(), target_key.clone()))
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_IMPL_DUPLICATE",
                        "E_IMPL_DUPLICATE.msg",
                        &self.file,
                        im.span,
                    )
                    .with_arg("trait_name", self.display_key(&trait_key))
                    .with_arg("target", self.fmt_ty(&target_ty)),
                );
                continue;
            }

            // 4. `hotfix module` 严禁为 `StateBlock` / `StateMachine` 编写含 `mut self` 或构造关联函数的 `impl`
            let target_is_sm = matches!(target_ty, Ty::StateMachine(_));
            let target_is_state = matches!(target_ty, Ty::StateBlock(_));

            // 5. 校验关联类型绑定完备性与未知项
            self.current_self_ty = Some(target_ty.clone());
            self.current_self_assocs.clear();
            let mut assoc_map = BTreeMap::new();
            for ab in &im.assoc_types {
                if !trait_def.assoc_types.contains(&ab.name) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_UNKNOWN_ITEM",
                            "E_IMPL_UNKNOWN_ITEM.msg",
                            &self.file,
                            ab.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", &ab.name),
                    );
                    continue;
                }
                if assoc_map.contains_key(&ab.name) {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_TYPE", "E_DUP_TYPE.msg", &self.file, ab.span)
                            .with_arg("name", &ab.name),
                    );
                    continue;
                }
                if let Some(aty) = self.resolve_type(&ab.ty, ab.span, false) {
                    self.check_no_view_escape(&aty, ab.span);
                    assoc_map.insert(ab.name.clone(), aty);
                }
            }
            for req_a in &trait_def.assoc_types {
                if !assoc_map.contains_key(req_a) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_MISSING_ITEM",
                            "E_IMPL_MISSING_ITEM.msg",
                            &self.file,
                            im.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", req_a),
                    );
                }
            }
            self.current_self_assocs = assoc_map.clone();

            // 6. 校验全部方法签名、接收者、效应上限子集律、reads 上限子集律与状态机/冷热隔离
            let empty_tp = HashMap::new();
            let empty_ap = HashMap::new();
            let mut impl_methods = BTreeMap::new();

            for (m_idx, m) in im.methods.iter().enumerate() {
                let Some(tsig) = trait_def.methods.get(&m.name) else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_UNKNOWN_ITEM",
                            "E_IMPL_UNKNOWN_ITEM.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", &m.name),
                    );
                    continue;
                };
                if impl_methods.contains_key(&m.name) {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_FN", "E_DUP_FN.msg", &self.file, m.span)
                            .with_arg("name", &m.name),
                    );
                    continue;
                }

                // 接收者模式必须严格一致
                if m.receiver != tsig.receiver {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_SIG_MISMATCH",
                            "E_IMPL_SIG_MISMATCH.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", &m.name)
                        .with_arg("detail", "receiver mode (`self` / `mut self` / none) mismatch"),
                    );
                }

                // 状态机目标硬安全约束（闭环 Major-03 / T1-10）
                if target_is_sm {
                    if m.receiver != ReceiverKind::RefSelf {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_IMPL_SM_MUT_SELF_FORBIDDEN",
                                "E_IMPL_SM_MUT_SELF_FORBIDDEN.msg",
                                &self.file,
                                m.span,
                            )
                            .with_arg("trait_name", self.display_key(&trait_key))
                            .with_arg("target", self.fmt_ty(&target_ty))
                            .with_arg(
                                "detail",
                                "state machine trait methods must take read-only `self` (no `mut self` and no associated functions)",
                            ),
                        );
                    }
                    if matches!(m.name.as_str(), "step" | "is_terminal") {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_IMPL_SM_MUT_SELF_FORBIDDEN",
                                "E_IMPL_SM_MUT_SELF_FORBIDDEN.msg",
                                &self.file,
                                m.span,
                            )
                            .with_arg("trait_name", self.display_key(&trait_key))
                            .with_arg("target", self.fmt_ty(&target_ty))
                            .with_arg(
                                "detail",
                                "method name `step` / `is_terminal` is reserved on state machines",
                            ),
                        );
                    }
                }

                // `hotfix module` 禁止为冷状态块/状态机编写 `mut self` 或关联函数构造
                if self.scope.module_kind == ModuleKind::Hotfix
                    && (target_is_state || target_is_sm)
                    && m.receiver != ReceiverKind::RefSelf
                {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_HOTFIX_STATEFUL",
                            "E_HOTFIX_STATEFUL.state_value.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("ty", self.fmt_ty(&target_ty)),
                    );
                }

                // 解析参数与返回类型并对照代入 `Self`/`Self::Assoc` 后的特征签名
                let mut p_tys = Vec::with_capacity(m.params.len());
                for p in &m.params {
                    let ty = self
                        .resolve_type(&p.ty, p.span, false)
                        .unwrap_or(Ty::i64());
                    self.check_local_view_type(&ty, p.span);
                    self.check_hotfix_no_direct_state_value(&ty, p.span);
                    p_tys.push(ty);
                }
                let ret_ty = self
                    .resolve_type(&m.ret_ty, m.span, false)
                    .unwrap_or(Ty::Unit);
                self.check_no_view_escape(&ret_ty, m.span);
                self.check_hotfix_no_direct_state_value(&ret_ty, m.span);

                if target_is_sm && ret_ty.contains_state_or_sm(self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_SM_MUT_SELF_FORBIDDEN",
                            "E_IMPL_SM_MUT_SELF_FORBIDDEN.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg(
                            "detail",
                            "state machine trait method cannot return a type containing state or state machine",
                        ),
                    );
                }

                let exp_params: Vec<Ty> = tsig
                    .params
                    .iter()
                    .map(|pt| subst_ty(pt, Some(&target_ty), Some(&assoc_map), &empty_tp, &empty_ap))
                    .collect();
                let exp_ret = subst_ty(
                    &tsig.ret_ty,
                    Some(&target_ty),
                    Some(&assoc_map),
                    &empty_tp,
                    &empty_ap,
                );
                if p_tys.len() != exp_params.len() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_SIG_MISMATCH",
                            "E_IMPL_SIG_MISMATCH.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", &m.name)
                        .with_arg(
                            "detail",
                            format!("expected {} param(s), found {}", exp_params.len(), p_tys.len()),
                        ),
                    );
                } else {
                    for (idx, (got, exp)) in p_tys.iter().zip(exp_params.iter()).enumerate() {
                        if got != exp {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_IMPL_SIG_MISMATCH",
                                    "E_IMPL_SIG_MISMATCH.msg",
                                    &self.file,
                                    m.params[idx].span,
                                )
                                .with_arg("trait_name", self.display_key(&trait_key))
                                .with_arg("target", self.fmt_ty(&target_ty))
                                .with_arg("item", &m.name)
                                .with_arg(
                                    "detail",
                                    format!(
                                        "param #{} expected {}, found {}",
                                        idx + 1,
                                        self.fmt_ty(exp),
                                        self.fmt_ty(got)
                                    ),
                                ),
                            );
                        }
                    }
                }
                if ret_ty != exp_ret {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_SIG_MISMATCH",
                            "E_IMPL_SIG_MISMATCH.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", &m.name)
                        .with_arg(
                            "detail",
                            format!(
                                "return type expected {}, found {}",
                                self.fmt_ty(&exp_ret),
                                self.fmt_ty(&ret_ty)
                            ),
                        ),
                    );
                }

                // 解析 `reads [...]` 与 `uses [...]` 并检验上限子集律
                let mut reads_vec = Vec::new();
                let mut reads_seen = HashSet::new();
                for (rpath, rsp) in &m.reads {
                    if let Some(skey) = self.resolve_state_block_path(rpath, *rsp) {
                        if reads_seen.insert(skey.clone()) {
                            reads_vec.push(skey);
                        }
                    }
                }
                let trait_reads_set: HashSet<&str> =
                    tsig.reads.iter().map(String::as_str).collect();
                if reads_vec
                    .iter()
                    .any(|r| !trait_reads_set.contains(r.as_str()))
                {
                    let impl_r: Vec<String> =
                        reads_vec.iter().map(|r| self.display_key(r)).collect();
                    let trait_r: Vec<String> =
                        tsig.reads.iter().map(|r| self.display_key(r)).collect();
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TRAIT_READS_SUPERSET",
                            "E_TRAIT_READS_SUPERSET.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("method", &m.name)
                        .with_arg("impl_reads", impl_r.join(", "))
                        .with_arg("trait_reads", trait_r.join(", ")),
                    );
                }

                let mut effs = Vec::new();
                let mut effs_seen = HashSet::new();
                for (epath, esp) in &m.effects {
                    let before = self.diags.len();
                    let Some(ekey) = self.resolve_effect_path(epath, *esp) else {
                        if self.diags.len() == before {
                            let raw = epath.join("::");
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_UNKNOWN_EFFECT",
                                    "E_UNKNOWN_EFFECT.uses.msg",
                                    &self.file,
                                    *esp,
                                )
                                .with_arg("fn_name", &m.name)
                                .with_arg("effect", &raw),
                            );
                        }
                        continue;
                    };
                    self.check_hotfix_effect_allowed(&ekey, *esp);
                    if effs_seen.insert(ekey.clone()) {
                        effs.push(ekey);
                    }
                }
                let trait_effs_set: HashSet<&str> =
                    tsig.effects.iter().map(String::as_str).collect();
                if effs.iter().any(|e| !trait_effs_set.contains(e.as_str())) {
                    let impl_e: Vec<String> = effs.iter().map(|e| self.display_key(e)).collect();
                    let trait_e: Vec<String> =
                        tsig.effects.iter().map(|e| self.display_key(e)).collect();
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TRAIT_EFFECT_SUPERSET",
                            "E_TRAIT_EFFECT_SUPERSET.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("method", &m.name)
                        .with_arg("impl_effects", impl_e.join(", "))
                        .with_arg("trait_effects", trait_e.join(", ")),
                    );
                }

                let fn_key = format!("__impl__{trait_key}__for__{target_key}__{}", m.name);
                self.info
                    .impl_method_locs
                    .insert(fn_key.clone(), (mod_id, item_idx, m_idx));
                impl_methods.insert(
                    m.name.clone(),
                    ImplMethodInfo {
                        fn_key,
                        name: m.name.clone(),
                        receiver: m.receiver,
                        params: p_tys,
                        ret_ty,
                        reads: reads_vec,
                        effects: effs,
                    },
                );
            }

            // 检查是否漏实现任何特征方法
            for req_m in trait_def.methods.keys() {
                if !impl_methods.contains_key(req_m) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_MISSING_ITEM",
                            "E_IMPL_MISSING_ITEM.msg",
                            &self.file,
                            im.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", self.fmt_ty(&target_ty))
                        .with_arg("item", req_m),
                    );
                }
            }

            self.current_self_ty = None;
            self.current_self_assocs.clear();

            self.info.impls.insert(
                (trait_key.clone(), target_key.clone()),
                ImplDef {
                    trait_key,
                    target_ty,
                    target_key,
                    pkg_id: self.scope.pkg_id,
                    mod_id,
                    module_kind: self.scope.module_kind,
                    is_derived: false,
                    assoc_types: assoc_map,
                    methods: impl_methods,
                    ast_loc: Some((mod_id, item_idx)),
                },
            );
        }
    }

    /// 收集当前模块中带 `<T: Trait>` 的泛型函数签名并校验限定符（`const`/`async` 禁泛型，最多 4 个类型参数）。
    pub(crate) fn collect_generic_fn_sig(
        &mut self,
        mod_id: usize,
        item_idx: usize,
        f: &FnDecl,
        fn_key: &str,
    ) -> bool {
        if f.type_params.is_empty() {
            return false;
        }
        if f.is_async {
            self.diags.push(
                Diagnostic::error_key(
                    "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
                    "E_GENERIC_FN_QUALIFIER_FORBIDDEN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("name", &f.name)
                .with_arg("qualifier", "async"),
            );
        }
        if f.is_const {
            self.diags.push(
                Diagnostic::error_key(
                    "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
                    "E_GENERIC_FN_QUALIFIER_FORBIDDEN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("name", &f.name)
                .with_arg("qualifier", "const"),
            );
        }
        if f.type_params.len() > 4 {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TRAIT_SYNTAX_FORBIDDEN",
                    "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("detail", "at most 4 type parameters are allowed per generic function")
                .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
            );
        }

        let mut tp_defs = Vec::with_capacity(f.type_params.len());
        let mut tp_map = HashMap::new();
        for tp in &f.type_params {
            if tp_map.contains_key(&tp.name) {
                self.diags.push(
                    Diagnostic::error_key("E_DUP_TYPE", "E_DUP_TYPE.msg", &self.file, tp.span)
                        .with_arg("name", &tp.name),
                );
                continue;
            }
            let Some(trait_key) =
                self.resolve_trait_path(&tp.bound.trait_path, tp.bound.span)
            else {
                continue;
            };
            let assoc_eq = if let Some(ref ac) = tp.bound.assoc {
                let valid_assoc = self
                    .info
                    .traits
                    .get(&trait_key)
                    .is_some_and(|td| td.assoc_types.contains(&ac.name));
                if !valid_assoc {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_IMPL_UNKNOWN_ITEM",
                            "E_IMPL_UNKNOWN_ITEM.msg",
                            &self.file,
                            ac.span,
                        )
                        .with_arg("trait_name", self.display_key(&trait_key))
                        .with_arg("target", &tp.name)
                        .with_arg("item", &ac.name),
                    );
                    None
                } else {
                    self.resolve_type(&ac.ty, ac.span, false)
                        .map(|t| (ac.name.clone(), t))
                }
            } else {
                None
            };
            let def = GenericFnParamDef {
                name: tp.name.clone(),
                bound_trait: trait_key,
                assoc_eq,
            };
            tp_map.insert(tp.name.clone(), def.clone());
            tp_defs.push(def);
        }

        // 在泛型类型参数上下文中解析形参与返回类型
        self.current_type_params = tp_map;
        let mut reads_vec = Vec::new();
        let mut reads_set = HashSet::new();
        for (rpath, rsp) in &f.reads {
            if let Some(skey) = self.resolve_state_block_path(rpath, *rsp) {
                if reads_set.insert(skey.clone()) {
                    reads_vec.push(skey);
                }
            }
        }
        self.info.fn_reads.insert(fn_key.to_string(), reads_vec.clone());

        let mut p_tys = Vec::with_capacity(f.params.len());
        for p in &f.params {
            let ty = self
                .resolve_type(&p.ty, p.span, false)
                .unwrap_or(Ty::i64());
            self.check_local_view_type(&ty, p.span);
            p_tys.push(ty);
        }
        let ret_ty = self
            .resolve_type(&f.ret_ty, f.span, false)
            .unwrap_or(Ty::Unit);
        self.check_no_view_escape(&ret_ty, f.span);

        let mut effs = Vec::new();
        let mut effs_seen = HashSet::new();
        for (epath, esp) in &f.effects {
            let before = self.diags.len();
            let Some(ekey) = self.resolve_effect_path(epath, *esp) else {
                if self.diags.len() == before {
                    let raw = epath.join("::");
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_EFFECT",
                            "E_UNKNOWN_EFFECT.uses.msg",
                            &self.file,
                            *esp,
                        )
                        .with_arg("fn_name", &f.name)
                        .with_arg("effect", &raw),
                    );
                }
                continue;
            };
            self.check_hotfix_effect_allowed(&ekey, *esp);
            if effs_seen.insert(ekey.clone()) {
                effs.push(ekey);
            }
        }
        self.current_type_params.clear();

        self.info
            .fn_sigs
            .insert(fn_key.to_string(), (p_tys.clone(), ret_ty.clone(), effs.clone()));
        self.info.generic_fns.insert(
            fn_key.to_string(),
            GenericFnDef {
                canonical_key: fn_key.to_string(),
                mod_id,
                item_idx,
                file: self.file.clone(),
                key_prefix: self.scope.key_prefix.clone(),
                module_kind: self.scope.module_kind,
                type_params: tp_defs,
                param_tys: p_tys,
                ret_ty,
                reads: reads_vec,
                effects: effs,
            },
        );
        true
    }

    /// 检查当前模块全部 `Item::Impl` 方法体（在 `check_module_bodies` 中调用）。
    pub(crate) fn check_module_impl_bodies(&mut self, prog: &Program) {
        for item in &prog.items {
            let Item::Impl(im) = item else { continue };
            let Some(trait_key) = self.resolve_trait_path_silent(&im.trait_path) else {
                continue;
            };
            let target_span = im.target_ty.span_opt().unwrap_or(im.span);
            let Some(target_ty) = self.resolve_type_silent(&im.target_ty, target_span) else {
                continue;
            };
            let target_key = target_ty.target_type_key();
            let Some(impl_def) = self
                .info
                .impls
                .get(&(trait_key.clone(), target_key.clone()))
                .cloned()
            else {
                continue;
            };

            self.current_self_ty = Some(impl_def.target_ty.clone());
            self.current_self_assocs = impl_def.assoc_types.clone();

            for m in &im.methods {
                let Some(minfo) = impl_def.methods.get(&m.name).cloned() else {
                    continue;
                };
                self.check_impl_method_body(&impl_def.target_ty, m, &minfo);
            }

            self.current_self_ty = None;
            self.current_self_assocs.clear();
        }
    }

    /// 无诊断静默解析 trait 路径（供 `check_module_impl_bodies` 复用）。
    fn resolve_trait_path_silent(&self, path: &[String]) -> Option<String> {
        if path.len() == 1 && BUILTIN_TRAIT_NAMES.contains(&path[0].as_str()) {
            return Some(path[0].clone());
        }
        if path.len() == 1 {
            if let Some(s) = self.scope.local_syms.get(&path[0]) {
                if s.kind == SymKind::Trait {
                    return Some(s.canonical_key.clone());
                }
            }
            if let Some(s) = self.scope.imported_syms.get(&path[0]) {
                if s.kind == SymKind::Trait {
                    return Some(s.canonical_key.clone());
                }
            }
            if !self.scope.is_multi_module && self.info.traits.contains_key(&path[0]) {
                return Some(path[0].clone());
            }
        } else if path.len() == 2 {
            if let Some(imod) = self.scope.imported_mods.get(&path[0]) {
                if let Some(s) = imod.items.get(&path[1]) {
                    if s.kind == SymKind::Trait {
                        return Some(s.canonical_key.clone());
                    }
                }
            }
        }
        None
    }

    /// 静默解析目标类型（仅在 `collect_module_impls` 已经过校验后复用）。
    fn resolve_type_silent(&mut self, tr: &TypeRef, span: Span) -> Option<Ty> {
        let saved = self.diags.len();
        let res = self.resolve_type(tr, span, false);
        self.diags.truncate(saved);
        res
    }

    /// 检查单个 `impl` 方法体（绑定只读/可变 `self`、契约与返回检查）。
    fn check_impl_method_body(
        &mut self,
        target_ty: &Ty,
        m: &ImplMethodDef,
        minfo: &ImplMethodInfo,
    ) {
        self.rebound_slice_roots.clear();
        self.move_states.clear();
        self.loop_outer_live_stack.clear();
        self.loop_break_moves_stack.clear();

        let allowed_effects: HashSet<String> = minfo.effects.iter().cloned().collect();
        let allowed_reads: HashSet<String> = minfo.reads.iter().cloned().collect();

        let mut env: HashMap<String, VarEntry> = HashMap::new();
        let mut init_active_slices: HashMap<usize, (String, ViewKind, SliceRoots)> = HashMap::new();

        // 注入 `self` 接收者绑定（只读 `self` 标记 `is_borrowed_self = true`，可变 `mut self` 允许原地修改）
        if m.receiver != ReceiverKind::None {
            let vid = self.alloc_var_id();
            self.move_states.insert(vid, MoveState::Live);
            env.insert(
                "self".to_string(),
                VarEntry {
                    var_id: vid,
                    ty: target_ty.clone(),
                    mutable: m.receiver == ReceiverKind::MutSelf,
                    is_borrowed_self: m.receiver == ReceiverKind::RefSelf,
                    scope_depth: 0,
                    slice_roots: vec![],
                },
            );
        }

        for (p, ty) in m.params.iter().zip(minfo.params.iter()) {
            self.check_not_shadowing_const(&p.name, p.span);
            let vid = self.alloc_var_id();
            let roots = if let Some(vk) = self.type_view_kind(ty) {
                let r = vec![(vid, p.name.clone(), 0)];
                init_active_slices.insert(vid, (p.name.clone(), vk, r.clone()));
                r
            } else {
                vec![]
            };
            self.move_states.insert(vid, MoveState::Live);
            if env
                .insert(
                    p.name.clone(),
                    VarEntry {
                        var_id: vid,
                        ty: ty.clone(),
                        mutable: p.mutable,
                        is_borrowed_self: false,
                        scope_depth: 0,
                        slice_roots: roots,
                    },
                )
                .is_some()
            {
                self.diags.push(
                    Diagnostic::error_key("E_DUP_PARAM", "E_DUP_PARAM.msg", &self.file, p.span)
                        .with_arg("fn_name", &m.name)
                        .with_arg("param", &p.name),
                );
            }
        }

        let mut ensures_read_vids = HashSet::new();
        let mut param_vis = Self::visible_var_ids(&env);
        param_vis.remove("result");
        for ens in &m.ensures {
            collect_read_var_ids_in_expr(ens, &param_vis, &mut ensures_read_vids);
        }
        let ensures_param_vids: Vec<(usize, String)> = env
            .iter()
            .filter(|(n, e)| {
                n.as_str() != "self"
                    && ensures_read_vids.contains(&e.var_id)
                    && e.ty.ownership_kind(self.tables()).is_move()
            })
            .map(|(n, e)| (e.var_id, n.clone()))
            .collect();

        let pure_ctx = CheckCtx {
            fn_name: m.name.clone(),
            ret_ty: minfo.ret_ty.clone(),
            allowed_effects: HashSet::new(),
            allowed_reads: allowed_reads.clone(),
            in_pure_predicate: true,
            in_contract: true,
            in_sm_guard: false,
            in_const_ctx: false,
            is_async_fn: false,
            in_slice_for_loop: false,
            has_temp_view_in_expr: false,
            direct_await_expr_id: None,
            ensures_param_vids: Vec::new(),
            loop_depth: 0,
            scope_depth: 0,
            future_reads: HashSet::new(),
            for_frozen_roots: HashSet::new(),
            active_slices: init_active_slices.clone(),
            temp_frozen_roots: Vec::new(),
            state_fields: None,
            event_fields: None,
            state_field_vids: None,
            event_field_vids: None,
        };
        for req in &m.requires {
            if let Some((ty, _)) = self.check_expr(req, &env, &pure_ctx, Some(&Ty::Bool)) {
                if ty != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.requires.msg",
                            &self.file,
                            req.span,
                        )
                        .with_expected_found("Bool", self.fmt_ty(&ty)),
                    );
                }
            }
        }
        let mut ensures_env = env.clone();
        let res_vid = self.alloc_var_id();
        self.move_states.insert(res_vid, MoveState::Live);
        ensures_env.insert(
            "result".to_string(),
            VarEntry {
                var_id: res_vid,
                ty: minfo.ret_ty.clone(),
                mutable: false,
                is_borrowed_self: false,
                scope_depth: 0,
                slice_roots: vec![],
            },
        );
        for ens in &m.ensures {
            if let Some((ty, _)) = self.check_expr(ens, &ensures_env, &pure_ctx, Some(&Ty::Bool)) {
                if ty != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.ensures.msg",
                            &self.file,
                            ens.span,
                        )
                        .with_expected_found("Bool", self.fmt_ty(&ty)),
                    );
                }
            }
        }

        let body_ctx = CheckCtx {
            fn_name: m.name.clone(),
            ret_ty: minfo.ret_ty.clone(),
            allowed_effects,
            allowed_reads,
            in_pure_predicate: false,
            in_contract: false,
            in_sm_guard: false,
            in_const_ctx: false,
            is_async_fn: false,
            in_slice_for_loop: false,
            has_temp_view_in_expr: false,
            direct_await_expr_id: None,
            ensures_param_vids,
            loop_depth: 0,
            scope_depth: 0,
            future_reads: HashSet::new(),
            for_frozen_roots: HashSet::new(),
            active_slices: init_active_slices,
            temp_frozen_roots: Vec::new(),
            state_fields: None,
            event_fields: None,
            state_field_vids: None,
            event_field_vids: None,
        };
        let (returns, _) = self.check_stmts(&m.body, None, &mut env, &body_ctx);
        if !returns {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MISSING_RETURN",
                    "E_MISSING_RETURN.msg",
                    &self.file,
                    m.span,
                )
                .with_arg("fn_name", &m.name)
                .with_arg("ret_ty", self.fmt_ty(&minfo.ret_ty))
                .with_symbol(&m.name)
                .with_hint_key("E_MISSING_RETURN.hint"),
            );
        }
    }

    // ==================== 内置契约自动满足判定（闭环 Major-05 / T1-13） ====================

    /// 判断具体类型 `ty` 是否满足指定 `trait_key`（覆盖用户 `impl`、派生登记、拥有型迭代器与内置类型自动满足）。
    pub(crate) fn type_implements_trait(&self, trait_key: &str, ty: &Ty) -> bool {
        // 顶层或容器直接内嵌的精化标量无 `FieldDesc::refinement` 校验槽，严禁满足 `Bytes` / `Json`
        if matches!(trait_key, "Bytes" | "Json") && ty.contains_inline_refinement() {
            return false;
        }
        let base = ty.strip_refinement();
        if let Ty::TypeParam { bound_trait, .. } = &base {
            return bound_trait == trait_key;
        }
        // 1. 显式 `impl` 或 `@derive` 登记表
        let tkey = base.target_type_key();
        if self
            .info
            .impls
            .contains_key(&(trait_key.to_string(), tkey.clone()))
        {
            return true;
        }
        // 2. 拥有型一等值迭代器自动实现 `Iterator`
        if trait_key == "Iterator" {
            if let Ty::Iter(pipe) = &base {
                return !pipe.is_borrowed();
            }
        }
        // 3. 内置类型自动满足五大基础契约（`Eq`/`Clone`/`Debug`/`Bytes`/`Json`）
        self.builtin_type_auto_satisfies(trait_key, ty)
    }

    /// 递归检查内置标量与合格内置容器是否自动满足基础派生契约。
    pub(crate) fn builtin_type_auto_satisfies(&self, trait_key: &str, base: &Ty) -> bool {
        if !matches!(trait_key, "Eq" | "Clone" | "Debug" | "Bytes" | "Json") {
            return false;
        }
        if matches!(trait_key, "Bytes" | "Json") && base.contains_inline_refinement() {
            return false;
        }
        match base {
            Ty::Unit | Ty::Bool | Ty::Int { .. } | Ty::Fixed { .. } | Ty::Bps { .. } => true,
            Ty::Str => trait_key != "Bytes",
            Ty::FixedStr(_) => true,
            Ty::HotStrBuf | Ty::HotJson => matches!(trait_key, "Eq" | "Clone" | "Debug"),
            Ty::HotList(elem) | Ty::HotSet(elem) => {
                matches!(trait_key, "Eq" | "Clone" | "Debug")
                    && self.type_implements_trait(trait_key, elem)
            }
            Ty::HotMap(k, v) => {
                matches!(trait_key, "Eq" | "Clone" | "Debug")
                    && self.type_implements_trait(trait_key, k)
                    && self.type_implements_trait(trait_key, v)
            }
            Ty::Array(elem, _) => {
                if matches!(trait_key, "Bytes" | "Json") && elem.is_refined() {
                    return false;
                }
                self.type_implements_trait(trait_key, elem)
            }
            Ty::RingBuf(elem, _) => {
                if matches!(trait_key, "Bytes" | "Json") && elem.is_refined() {
                    return false;
                }
                self.type_implements_trait(trait_key, elem)
            }
            Ty::Option(inner) => {
                if matches!(trait_key, "Bytes" | "Json") && inner.is_refined() {
                    return false;
                }
                self.type_implements_trait(trait_key, inner)
            }
            Ty::Result(ok, err) => {
                if matches!(trait_key, "Bytes" | "Json") && (ok.is_refined() || err.is_refined()) {
                    return false;
                }
                self.type_implements_trait(trait_key, ok)
                    && self.type_implements_trait(trait_key, err)
            }
            // 用户定义类型查 `derived_traits` 或显式 `impl`（如手写 `impl Debug`）
            Ty::Struct(k) | Ty::Enum(k) | Ty::StateBlock(k) | Ty::StateMachine(k) => {
                self.info
                    .derived_traits
                    .get(k)
                    .is_some_and(|s| s.contains(trait_key))
                    || self
                        .info
                        .impls
                        .contains_key(&(trait_key.to_string(), base.target_type_key()))
            }
            _ => false,
        }
    }

    /// 查询类型实现 `trait_key` 时某关联类型 `assoc` 的具体绑定。
    pub(crate) fn lookup_trait_assoc_ty(
        &self,
        trait_key: &str,
        ty: &Ty,
        assoc: &str,
    ) -> Option<Ty> {
        let base = ty.strip_refinement();
        if let Ty::TypeParam {
            name,
            bound_trait,
            assoc_eq,
        } = &base
        {
            if bound_trait == trait_key {
                if let Some((an, aty)) = assoc_eq {
                    if an == assoc {
                        return Some((**aty).clone());
                    }
                }
                return Some(Ty::AssocProj {
                    param: name.clone(),
                    trait_key: trait_key.to_string(),
                    assoc: assoc.to_string(),
                });
            }
            return None;
        }
        if trait_key == "Iterator" && assoc == "Item" {
            if let Ty::Iter(pipe) = &base {
                return Some(pipe.item_ty());
            }
        }
        let tkey = base.target_type_key();
        if let Some(im) = self.info.impls.get(&(trait_key.to_string(), tkey)) {
            if let Some(aty) = im.assoc_types.get(assoc) {
                return Some(aty.clone());
            }
        }
        if trait_key == "Bytes" && assoc == "Encoded" && self.builtin_type_auto_satisfies("Bytes", &base) {
            if let Some(w) = self.static_wire_bytes_for_ty(&base) {
                return Some(Ty::Array(
                    Box::new(Ty::Int {
                        width: IntWidth::U8,
                        range: None,
                    }),
                    w.max(1),
                ));
            }
        }
        None
    }

    /// 查找类型 `rty` 上与当前作用域可见特征匹配的全部方法候选。
    pub(crate) fn find_trait_method_candidates(
        &self,
        rty: &Ty,
        method: &str,
    ) -> Vec<TraitMethodCandidate> {
        let base = rty.strip_refinement();
        // `StateView<S>` 允许只读投影调用 `S` 的只读 `self` 特征方法
        let (eff_ty, via_state_view) = match &base {
            Ty::StateView(skey) => (Ty::StateBlock(skey.clone()), true),
            other => (other.clone(), false),
        };
        // 点号方法只含 `self` / `mut self`（绝不含静态构造 `from_json`/`from_bytes`），
        // 对已存在的合法精化值（含整数字面量 `42_i64` 的单例精化）执行只读 `to_json`/`to_bytes` 序列化 100% 健全。
        let eff_for_builtin_method = eff_ty.strip_refinement_deep();

        // 1. 泛型参数 `T: Trait`：直接从约束特征签名提取方法
        if let Ty::TypeParam {
            name,
            bound_trait,
            assoc_eq,
        } = &eff_ty
        {
            if let Some(td) = self.info.traits.get(bound_trait) {
                if let Some(msig) = td.methods.get(method) {
                    if msig.receiver != ReceiverKind::None {
                        let mut assoc_map = BTreeMap::new();
                        if let Some((an, aty)) = assoc_eq {
                            assoc_map.insert(an.clone(), (**aty).clone());
                        } else {
                            for an in &td.assoc_types {
                                assoc_map.insert(
                                    an.clone(),
                                    Ty::AssocProj {
                                        param: name.clone(),
                                        trait_key: bound_trait.clone(),
                                        assoc: an.clone(),
                                    },
                                );
                            }
                        }
                        let empty_tp = HashMap::new();
                        let empty_ap = HashMap::new();
                        let params = msig
                            .params
                            .iter()
                            .map(|p| {
                                subst_ty(p, Some(&eff_ty), Some(&assoc_map), &empty_tp, &empty_ap)
                            })
                            .collect();
                        let ret_ty = subst_ty(
                            &msig.ret_ty,
                            Some(&eff_ty),
                            Some(&assoc_map),
                            &empty_tp,
                            &empty_ap,
                        );
                        return vec![TraitMethodCandidate::GenericParam {
                            param_name: name.clone(),
                            trait_key: bound_trait.clone(),
                            method_name: method.to_string(),
                            receiver: msig.receiver,
                            params,
                            ret_ty,
                            reads: msig.reads.clone(),
                            effects: msig.effects.clone(),
                        }];
                    }
                }
            }
            return vec![];
        }

        let tkey = eff_ty.target_type_key();
        let mut out = Vec::new();
        // 按确定性特征键顺序遍历，保证歧义诊断文本确定性
        let mut trait_keys: Vec<&String> = self.info.traits.keys().collect();
        trait_keys.sort();
        for tk in trait_keys {
            if !self.is_trait_in_scope(tk) {
                continue;
            }
            if let Some(im) = self.info.impls.get(&(tk.clone(), tkey.clone())) {
                if let Some(mi) = im.methods.get(method) {
                    if mi.receiver == ReceiverKind::None {
                        continue;
                    }
                    if via_state_view && mi.receiver != ReceiverKind::RefSelf {
                        continue;
                    }
                    if im.is_derived {
                        out.push(TraitMethodCandidate::BuiltinAuto {
                            trait_key: tk.clone(),
                            method_name: method.to_string(),
                            receiver: mi.receiver,
                            target_ty: eff_ty.clone(),
                            params: mi.params.clone(),
                            ret_ty: mi.ret_ty.clone(),
                        });
                    } else {
                        out.push(TraitMethodCandidate::UserOrDerivedImpl {
                            trait_key: tk.clone(),
                            fn_key: mi.fn_key.clone(),
                            receiver: mi.receiver,
                            target_ty: eff_ty.clone(),
                            params: mi.params.clone(),
                            ret_ty: mi.ret_ty.clone(),
                            reads: mi.reads.clone(),
                            effects: mi.effects.clone(),
                        });
                    }
                    continue;
                }
            }
            // 内置自动满足的契约方法（如 `x.eq(y)` / `x.debug_str()` / `x.to_json()` / `x.to_bytes()`）
            if self.builtin_type_auto_satisfies(tk, &eff_for_builtin_method) {
                if let Some(td) = self.info.traits.get(tk) {
                    if let Some(msig) = td.methods.get(method) {
                        if msig.receiver == ReceiverKind::None {
                            continue;
                        }
                        if via_state_view && msig.receiver != ReceiverKind::RefSelf {
                            continue;
                        }
                        let mut assoc_map = BTreeMap::new();
                        if tk == "Bytes" {
                            if let Some(wire) = self.static_wire_bytes_for_ty(&eff_ty) {
                                assoc_map.insert(
                                    "Encoded".to_string(),
                                    Ty::Array(
                                        Box::new(Ty::Int {
                                            width: IntWidth::U8,
                                            range: None,
                                        }),
                                        wire.max(1),
                                    ),
                                );
                            }
                        }
                        let empty_tp = HashMap::new();
                        let empty_ap = HashMap::new();
                        let params = msig
                            .params
                            .iter()
                            .map(|p| {
                                subst_ty(p, Some(&eff_ty), Some(&assoc_map), &empty_tp, &empty_ap)
                            })
                            .collect();
                        let ret_ty = subst_ty(
                            &msig.ret_ty,
                            Some(&eff_ty),
                            Some(&assoc_map),
                            &empty_tp,
                            &empty_ap,
                        );
                        out.push(TraitMethodCandidate::BuiltinAuto {
                            trait_key: tk.clone(),
                            method_name: method.to_string(),
                            receiver: msig.receiver,
                            target_ty: eff_ty.clone(),
                            params,
                            ret_ty,
                        });
                    }
                }
            }
        }
        out
    }

    /// 查找某个类型上不在作用域内、但确实实现了该方法的特征（用于发射精准 `E_TRAIT_NOT_IN_SCOPE`）。
    pub(crate) fn find_out_of_scope_trait_for_method(
        &self,
        rty: &Ty,
        method: &str,
    ) -> Option<String> {
        let base = rty.strip_refinement();
        let eff_ty = match &base {
            Ty::StateView(skey) => Ty::StateBlock(skey.clone()),
            other => other.clone(),
        };
        let tkey = eff_ty.target_type_key();
        let mut trait_keys: Vec<&String> = self.info.traits.keys().collect();
        trait_keys.sort();
        for tk in trait_keys {
            if self.is_trait_in_scope(tk) {
                continue;
            }
            if let Some(im) = self.info.impls.get(&(tk.clone(), tkey.clone())) {
                if im
                    .methods
                    .get(method)
                    .is_some_and(|m| m.receiver != ReceiverKind::None)
                {
                    return Some(tk.clone());
                }
            }
        }
        None
    }

    /// 静态估算类型的确定性小端定长字节数（带环保护，供内置 `Bytes` 契约推导 `Encoded = Array<U8, N>` 与 `T::BYTES_LEN`）。
    pub(crate) fn static_wire_bytes_for_ty(&self, ty: &Ty) -> Option<usize> {
        let mut visiting = HashSet::new();
        self.static_wire_bytes_for_ty_rec(ty, &mut visiting)
    }

    fn static_wire_bytes_for_ty_rec(
        &self,
        ty: &Ty,
        visiting: &mut HashSet<String>,
    ) -> Option<usize> {
        let base = ty.strip_refinement();
        match &base {
            Ty::Unit => Some(0),
            Ty::Bool => Some(1),
            Ty::Int { width, .. } => Some(width.byte_size()),
            Ty::Fixed { .. } | Ty::Bps { .. } => Some(8),
            Ty::FixedStr(n) => Some(4 + *n),
            Ty::Array(elem, n) => self
                .static_wire_bytes_for_ty_rec(elem, visiting)?
                .checked_mul(*n),
            Ty::RingBuf(elem, n) => self
                .static_wire_bytes_for_ty_rec(elem, visiting)?
                .checked_mul(*n)?
                .checked_add(4),
            Ty::Option(inner) => self
                .static_wire_bytes_for_ty_rec(inner, visiting)?
                .checked_add(1),
            Ty::Result(ok, err) => {
                let a = self.static_wire_bytes_for_ty_rec(ok, visiting)?;
                let b = self.static_wire_bytes_for_ty_rec(err, visiting)?;
                a.max(b).checked_add(1)
            }
            Ty::Struct(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let res = (|| {
                    let sd = self.info.structs.get(k)?;
                    let mut sum = 0usize;
                    for (_, ft) in &sd.fields {
                        sum = sum.checked_add(self.static_wire_bytes_for_ty_rec(ft, visiting)?)?;
                    }
                    Some(sum)
                })();
                visiting.remove(k);
                res
            }
            Ty::StateBlock(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let res = (|| {
                    let sb = self.info.state_blocks.get(k)?;
                    let mut sum = 0usize;
                    for (_, ft) in &sb.fields {
                        sum = sum.checked_add(self.static_wire_bytes_for_ty_rec(ft, visiting)?)?;
                    }
                    Some(sum)
                })();
                visiting.remove(k);
                res
            }
            Ty::Enum(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let res = (|| {
                    let ed = self.info.enums.get(k)?;
                    if ed.variants.is_empty() {
                        return None;
                    }
                    let tag_bytes = crate::types::sum_tag_bytes(ed.variants.len());
                    let mut max_p = 0usize;
                    for v in &ed.variants {
                        let mut p = 0usize;
                        match &v.kind {
                            EnumVariantDefKind::Unit => {}
                            EnumVariantDefKind::Tuple(ts) => {
                                for t in ts {
                                    p = p.checked_add(
                                        self.static_wire_bytes_for_ty_rec(t, visiting)?,
                                    )?;
                                }
                            }
                            EnumVariantDefKind::Struct(fs) => {
                                for (_, t) in fs {
                                    p = p.checked_add(
                                        self.static_wire_bytes_for_ty_rec(t, visiting)?,
                                    )?;
                                }
                            }
                        }
                        max_p = max_p.max(p);
                    }
                    tag_bytes.checked_add(max_p)
                })();
                visiting.remove(k);
                res
            }
            _ => None,
        }
    }

    // ==================== 支柱 3：@derive 白名单准入、T::BYTES_LEN 与 format(...) ====================

    /// 阶段 1a 末尾预记录所有类型声明上的 `@derive(...)`（立即校验未知项与重复项，便于字段解析期预知 `T::BYTES_LEN`）。
    pub(crate) fn collect_module_raw_derives(&mut self, prog: &Program) {
        for item in &prog.items {
            let (name, derives) = match item {
                Item::Struct(s) => (&s.name, &s.derives),
                Item::StateBlock(sb) => (&sb.name, &sb.derives),
                Item::Enum(e) => (&e.name, &e.derives),
                Item::StateMachine(sm) => (&sm.name, &sm.derives),
                _ => continue,
            };
            if derives.is_empty() {
                continue;
            }
            let key = self.scope.canonicalize_local(name);
            let mut seen = HashSet::new();
            for attr in derives {
                for di in &attr.items {
                    if !DERIVE_WHITELIST.contains(&di.name.as_str()) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DERIVE_UNKNOWN",
                                "E_DERIVE_UNKNOWN.msg",
                                &self.file,
                                di.span,
                            )
                            .with_arg("name", &di.name),
                        );
                        continue;
                    }
                    if !seen.insert(di.name.clone()) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DERIVE_DUPLICATE",
                                "E_DERIVE_DUPLICATE.msg",
                                &self.file,
                                di.span,
                            )
                            .with_arg("name", &di.name),
                        );
                        continue;
                    }
                    self.info
                        .derived_traits
                        .entry(key.clone())
                        .or_default()
                        .insert(di.name.clone());
                }
            }
        }
    }

    /// 阶段 1b-2b：在类型字段全部就绪后、用户 `impl` 之前校验 `@derive(...)` 递归准入矩阵并注册派生 `ImplDef`。
    pub(crate) fn collect_module_derives(&mut self, mod_id: usize, prog: &Program) {
        for item in &prog.items {
            self.collect_single_type_derives(mod_id, item);
        }
    }

    /// 针对单个类型声明校验并注册其 `@derive(...)`（支持统一拓扑 DAG 提前按需触发，重复调用幂等跳过）。
    pub(crate) fn collect_single_type_derives(&mut self, mod_id: usize, item: &Item) {
        let (name, target_ty, derives, is_sm, is_empty_enum) = match item {
            Item::Struct(s) => {
                let key = self.scope.canonicalize_local(&s.name);
                if self.derived_type_defs.contains(&key) {
                    return;
                }
                (&s.name, Ty::Struct(key), &s.derives, false, false)
            }
            Item::StateBlock(sb) => {
                let key = self.scope.canonicalize_local(&sb.name);
                if self.derived_type_defs.contains(&key) {
                    return;
                }
                (&sb.name, Ty::StateBlock(key), &sb.derives, false, false)
            }
            Item::Enum(e) => {
                let key = self.scope.canonicalize_local(&e.name);
                if self.derived_type_defs.contains(&key) {
                    return;
                }
                let empty = self
                    .info
                    .enums
                    .get(&key)
                    .is_some_and(|ed| ed.variants.is_empty());
                (&e.name, Ty::Enum(key), &e.derives, false, empty)
            }
            Item::StateMachine(sm) => {
                let key = self.scope.canonicalize_local(&sm.name);
                if self.derived_type_defs.contains(&key) {
                    return;
                }
                (&sm.name, Ty::StateMachine(key), &sm.derives, true, false)
            }
            _ => return,
        };
        if derives.is_empty() {
            return;
        }
        let target_key = target_ty.target_type_key();
        let disp_target = name.clone();
        let mut processed = HashSet::new();
        for attr in derives {
            for di in &attr.items {
                if !DERIVE_WHITELIST.contains(&di.name.as_str())
                    || !processed.insert(di.name.clone())
                {
                    continue;
                }
                let ok = match di.name.as_str() {
                    "Eq" => self.validate_derive_eq(&disp_target, &target_ty, di.span),
                    "Clone" => {
                        self.validate_derive_clone(&disp_target, &target_ty, is_sm, di.span)
                    }
                    "Debug" => true,
                    "Bytes" => self.validate_derive_bytes(
                        &disp_target,
                        &target_ty,
                        is_sm,
                        is_empty_enum,
                        di.span,
                    ),
                    "Json" => self.validate_derive_json(
                        &disp_target,
                        &target_ty,
                        is_sm,
                        is_empty_enum,
                        di.span,
                    ),
                    _ => false,
                };
                if !ok {
                    if let Some(set) = self.info.derived_traits.get_mut(&target_key) {
                        set.remove(&di.name);
                    }
                    continue;
                }
                self.register_derived_impl(&di.name, &target_ty, mod_id);
            }
        }
    }

    fn validate_derive_eq(&mut self, disp_target: &str, target_ty: &Ty, span: Span) -> bool {
        let mut visiting = HashSet::new();
        if let Some(bad) = self.find_view_or_slice_field(target_ty, &mut visiting) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Eq")
                .with_arg("detail", format!("contains non-equatable view/slice field '{bad}'")),
            );
            return false;
        }
        true
    }

    fn validate_derive_clone(
        &mut self,
        disp_target: &str,
        target_ty: &Ty,
        is_sm: bool,
        span: Span,
    ) -> bool {
        if is_sm || target_ty.ownership_kind(self.tables()).is_linear() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Clone")
                .with_arg("detail", "MoveLinear / state machine types cannot derive Clone"),
            );
            return false;
        }
        true
    }

    fn validate_derive_bytes(
        &mut self,
        disp_target: &str,
        target_ty: &Ty,
        is_sm: bool,
        is_empty_enum: bool,
        span: Span,
    ) -> bool {
        if is_sm || target_ty.ownership_kind(self.tables()).is_linear() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Bytes")
                .with_arg("detail", "MoveLinear / state machine types cannot derive Bytes"),
            );
            return false;
        }
        if is_empty_enum {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Bytes")
                .with_arg("detail", "0-variant empty enum cannot derive Bytes"),
            );
            return false;
        }
        let mut visiting = HashSet::new();
        if let Some((fld, fty, reason)) =
            self.check_bytes_fields_rec(target_ty, false, &mut visiting)
        {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
                    "E_DERIVE_BYTES_UNSUPPORTED_FIELD.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("field", fld)
                .with_arg("ty", self.fmt_ty(&fty))
                .with_arg("detail", reason),
            );
            return false;
        }
        let Some(wire) = self.static_wire_bytes_for_ty(target_ty) else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Bytes")
                .with_arg("detail", "unable to compute fixed wire byte length"),
            );
            return false;
        };
        let encoded_len = wire.max(1);
        if encoded_len > MAX_STACK_TYPE_BYTES {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Bytes")
                .with_arg(
                    "detail",
                    format!(
                        "encoded size {encoded_len} exceeds stack limit {MAX_STACK_TYPE_BYTES}"
                    ),
                ),
            );
            return false;
        }
        true
    }

    fn validate_derive_json(
        &mut self,
        disp_target: &str,
        target_ty: &Ty,
        is_sm: bool,
        is_empty_enum: bool,
        span: Span,
    ) -> bool {
        if is_sm || target_ty.ownership_kind(self.tables()).is_linear() {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Json")
                .with_arg("detail", "MoveLinear / state machine types cannot derive Json"),
            );
            return false;
        }
        if is_empty_enum {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Json")
                .with_arg("detail", "0-variant empty enum cannot derive Json"),
            );
            return false;
        }
        let mut visiting = HashSet::new();
        if let Some(reason) = self.check_json_fields_rec(target_ty, false, &mut visiting) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_DERIVE_UNSUPPORTED_TARGET",
                    "E_DERIVE_UNSUPPORTED_TARGET.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", disp_target)
                .with_arg("derive", "Json")
                .with_arg("detail", reason),
            );
            return false;
        }
        true
    }

    fn find_view_or_slice_field(&self, ty: &Ty, visiting: &mut HashSet<String>) -> Option<String> {
        match ty.strip_refinement() {
            Ty::StateView(_) | Ty::Slice(_) => Some(self.fmt_ty(ty)),
            Ty::Array(e, _)
            | Ty::RingBuf(e, _)
            | Ty::Option(e)
            | Ty::HotList(e)
            | Ty::HotSet(e) => self.find_view_or_slice_field(&e, visiting),
            Ty::Result(a, b) | Ty::HotMap(a, b) => self
                .find_view_or_slice_field(&a, visiting)
                .or_else(|| self.find_view_or_slice_field(&b, visiting)),
            Ty::Struct(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.structs.get(&k).and_then(|sd| {
                    sd.fields
                        .iter()
                        .find_map(|(fnm, ft)| self.find_view_or_slice_field(ft, visiting).map(|_| fnm.clone()))
                });
                visiting.remove(&k);
                out
            }
            Ty::StateBlock(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.state_blocks.get(&k).and_then(|sb| {
                    sb.fields
                        .iter()
                        .find_map(|(fnm, ft)| self.find_view_or_slice_field(ft, visiting).map(|_| fnm.clone()))
                });
                visiting.remove(&k);
                out
            }
            Ty::Enum(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.enums.get(&k).and_then(|ed| {
                    ed.variants.iter().find_map(|v| match &v.kind {
                        EnumVariantDefKind::Unit => None,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .find_map(|t| self.find_view_or_slice_field(t, visiting))
                            .map(|_| v.name.clone()),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .find_map(|(fnm, ft)| {
                                self.find_view_or_slice_field(ft, visiting)
                                    .map(|_| format!("{}::{fnm}", v.name))
                            }),
                    })
                });
                visiting.remove(&k);
                out
            }
            _ => None,
        }
    }

    /// 递归检查 `@derive(Bytes)` 的字段合法性（返回 `Some((字段路径, 字段类型, 原因))`）。
    fn check_bytes_fields_rec(
        &self,
        ty: &Ty,
        in_container: bool,
        visiting: &mut HashSet<String>,
    ) -> Option<(String, Ty, String)> {
        if in_container && ty.is_refined() {
            return Some((
                "<elem>".to_string(),
                ty.clone(),
                "refined scalar nested inside container is unsupported in @derive(Bytes)"
                    .to_string(),
            ));
        }
        match ty.strip_refinement() {
            Ty::Unit
            | Ty::Bool
            | Ty::Int { .. }
            | Ty::Fixed { .. }
            | Ty::Bps { .. }
            | Ty::FixedStr(_) => None,
            Ty::Str => Some((
                "<str>".to_string(),
                Ty::Str,
                "variable-length `Str` is forbidden in fixed-length @derive(Bytes); use `FixedStr<N>`"
                    .to_string(),
            )),
            Ty::StateView(_) | Ty::Slice(_) => Some((
                "<view>".to_string(),
                ty.clone(),
                "borrowed view/slice cannot be serialized".to_string(),
            )),
            Ty::StateMachine(_)
            | Ty::StateMachineEvent(_)
            | Ty::StateMachineError(_) => Some((
                "<sm>".to_string(),
                ty.clone(),
                "state machine cannot be serialized in @derive(Bytes)".to_string(),
            )),
            Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => Some((
                "<hot>".to_string(),
                ty.clone(),
                "std::hot managed handle cannot derive Bytes".to_string(),
            )),
            Ty::Array(e, _) | Ty::RingBuf(e, _) | Ty::Option(e) => {
                self.check_bytes_fields_rec(&e, true, visiting)
            }
            Ty::Result(a, b) => self
                .check_bytes_fields_rec(&a, true, visiting)
                .or_else(|| self.check_bytes_fields_rec(&b, true, visiting)),
            Ty::Struct(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.structs.get(&k).and_then(|sd| {
                    sd.fields.iter().find_map(|(fnm, ft)| {
                        self.check_bytes_fields_rec(ft, false, visiting)
                            .map(|(_, bad_ty, reason)| (fnm.clone(), bad_ty, reason))
                    })
                });
                visiting.remove(&k);
                out
            }
            Ty::StateBlock(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.state_blocks.get(&k).and_then(|sb| {
                    sb.fields.iter().find_map(|(fnm, ft)| {
                        self.check_bytes_fields_rec(ft, false, visiting)
                            .map(|(_, bad_ty, reason)| (fnm.clone(), bad_ty, reason))
                    })
                });
                visiting.remove(&k);
                out
            }
            Ty::Enum(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.enums.get(&k).and_then(|ed| {
                    if ed.variants.is_empty() {
                        return Some((
                            k.clone(),
                            Ty::Enum(k.clone()),
                            "nested 0-variant empty enum cannot be serialized".to_string(),
                        ));
                    }
                    ed.variants.iter().find_map(|v| match &v.kind {
                        EnumVariantDefKind::Unit => None,
                        EnumVariantDefKind::Tuple(ts) => ts.iter().enumerate().find_map(|(i, t)| {
                            self.check_bytes_fields_rec(t, false, visiting)
                                .map(|(_, bad_ty, reason)| (format!("{}#{i}", v.name), bad_ty, reason))
                        }),
                        EnumVariantDefKind::Struct(fs) => fs.iter().find_map(|(fnm, ft)| {
                            self.check_bytes_fields_rec(ft, false, visiting)
                                .map(|(_, bad_ty, reason)| {
                                    (format!("{}::{fnm}", v.name), bad_ty, reason)
                                })
                        }),
                    })
                });
                visiting.remove(&k);
                out
            }
            other => Some((
                "<field>".to_string(),
                other,
                "type unsupported in @derive(Bytes)".to_string(),
            )),
        }
    }

    /// 递归检查 `@derive(Json)` 的字段合法性（禁空枚举、状态机与容器内嵌精化）。
    fn check_json_fields_rec(
        &self,
        ty: &Ty,
        in_container: bool,
        visiting: &mut HashSet<String>,
    ) -> Option<String> {
        if in_container && ty.is_refined() {
            return Some(format!(
                "refined scalar '{}' nested inside container is unsupported in @derive(Json)",
                self.fmt_ty(ty)
            ));
        }
        match ty.strip_refinement() {
            Ty::Unit
            | Ty::Bool
            | Ty::Int { .. }
            | Ty::Fixed { .. }
            | Ty::Bps { .. }
            | Ty::Str
            | Ty::FixedStr(_) => None,
            Ty::StateView(_) | Ty::Slice(_) => {
                Some("borrowed view/slice cannot be serialized in @derive(Json)".to_string())
            }
            Ty::StateMachine(_)
            | Ty::StateMachineEvent(_)
            | Ty::StateMachineError(_) => {
                Some("state machine cannot be serialized in @derive(Json)".to_string())
            }
            Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => {
                Some("std::hot managed handle cannot derive Json".to_string())
            }
            Ty::Array(e, _) | Ty::RingBuf(e, _) | Ty::Option(e) => {
                self.check_json_fields_rec(&e, true, visiting)
            }
            Ty::Result(a, b) => self
                .check_json_fields_rec(&a, true, visiting)
                .or_else(|| self.check_json_fields_rec(&b, true, visiting)),
            Ty::Struct(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.structs.get(&k).and_then(|sd| {
                    sd.fields
                        .iter()
                        .find_map(|(_, ft)| self.check_json_fields_rec(ft, false, visiting))
                });
                visiting.remove(&k);
                out
            }
            Ty::StateBlock(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.state_blocks.get(&k).and_then(|sb| {
                    sb.fields
                        .iter()
                        .find_map(|(_, ft)| self.check_json_fields_rec(ft, false, visiting))
                });
                visiting.remove(&k);
                out
            }
            Ty::Enum(k) => {
                if !visiting.insert(k.clone()) {
                    return None;
                }
                let out = self.info.enums.get(&k).and_then(|ed| {
                    if ed.variants.is_empty() {
                        return Some(format!("nested 0-variant empty enum '{k}' cannot derive Json"));
                    }
                    ed.variants.iter().find_map(|v| match &v.kind {
                        EnumVariantDefKind::Unit => None,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .find_map(|t| self.check_json_fields_rec(t, false, visiting)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .find_map(|(_, ft)| self.check_json_fields_rec(ft, false, visiting)),
                    })
                });
                visiting.remove(&k);
                out
            }
            other => Some(format!(
                "type '{}' unsupported in @derive(Json)",
                self.fmt_ty(&other)
            )),
        }
    }

    /// 向 `self.info.impls` 登记单个 `@derive` 自动生成的 `ImplDef`（`is_derived = true`）。
    fn register_derived_impl(&mut self, trait_name: &str, target_ty: &Ty, mod_id: usize) {
        let Some(td) = self.info.traits.get(trait_name).cloned() else {
            return;
        };
        let target_key = target_ty.target_type_key();
        let mut assoc_types = BTreeMap::new();
        if trait_name == "Bytes" {
            let wire = self.static_wire_bytes_for_ty(target_ty).unwrap_or(1).max(1);
            assoc_types.insert(
                "Encoded".to_string(),
                Ty::Array(
                    Box::new(Ty::Int {
                        width: IntWidth::U8,
                        range: None,
                    }),
                    wire,
                ),
            );
        }
        let empty_tp = HashMap::new();
        let empty_ap = HashMap::new();
        let mut methods = BTreeMap::new();
        for (mname, msig) in &td.methods {
            let params = msig
                .params
                .iter()
                .map(|p| subst_ty(p, Some(target_ty), Some(&assoc_types), &empty_tp, &empty_ap))
                .collect();
            let ret_ty = subst_ty(
                &msig.ret_ty,
                Some(target_ty),
                Some(&assoc_types),
                &empty_tp,
                &empty_ap,
            );
            methods.insert(
                mname.clone(),
                ImplMethodInfo {
                    fn_key: format!("__derive__{trait_name}__{target_key}__{mname}"),
                    name: mname.clone(),
                    receiver: msig.receiver,
                    params,
                    ret_ty,
                    reads: Vec::new(),
                    effects: Vec::new(),
                },
            );
        }
        self.info.impls.insert(
            (trait_name.to_string(), target_key.clone()),
            ImplDef {
                trait_key: trait_name.to_string(),
                target_ty: target_ty.clone(),
                target_key,
                pkg_id: self.scope.pkg_id,
                mod_id,
                module_kind: self.scope.module_kind,
                is_derived: true,
                assoc_types,
                methods,
                ast_loc: None,
            },
        );
    }

    /// 解析容器容量或数组重复计数 `ConstCap`（支持整数字面量与 `T::BYTES_LEN` / `alias::T::BYTES_LEN`）。
    pub(crate) fn resolve_const_cap(
        &mut self,
        cap: &ConstCap,
        kind: &str,
        max_cap: usize,
    ) -> Option<usize> {
        let csp = cap.span();
        let cap_val: u128 = match cap {
            ConstCap::Lit(n, _) => *n,
            ConstCap::Path(segs, sp) => {
                if segs.len() >= 2 && segs.last().map(String::as_str) == Some("BYTES_LEN") {
                    let head = &segs[..segs.len() - 1];
                    let target_ty = self.resolve_named_or_qualified_type(head, None, *sp)?;
                    let base = target_ty.strip_refinement();
                    if !self.type_implements_trait("Bytes", &base) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TRAIT_NOT_SATISFIED",
                                "E_TRAIT_NOT_SATISFIED.msg",
                                &self.file,
                                *sp,
                            )
                            .with_arg("ty", self.fmt_ty(&base))
                            .with_arg("trait_name", "Bytes"),
                        );
                        return None;
                    }
                    let Some(wire) = self.static_wire_bytes_for_ty(&base) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_CAPACITY",
                                "E_INVALID_CAPACITY.msg",
                                &self.file,
                                *sp,
                            )
                            .with_arg("kind", kind)
                            .with_arg("cap", cap.to_string())
                            .with_arg("max", max_cap.to_string()),
                        );
                        return None;
                    };
                    wire.max(1) as u128
                } else {
                    let before = self.diags.len();
                    if let Some((const_key, SymKind::Const)) = self.resolve_symbol_head(segs, *sp) {
                        if self.failed_const_nodes.contains(&const_key) {
                            return None;
                        }
                        if let Some(v) = self.extract_const_cap_u128(&const_key) {
                            v
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_CAPACITY",
                                    "E_INVALID_CAPACITY.msg",
                                    &self.file,
                                    csp,
                                )
                                .with_arg("kind", kind)
                                .with_arg("cap", cap.to_string())
                                .with_arg("max", max_cap.to_string()),
                            );
                            return None;
                        }
                    } else {
                        if self.diags.len() == before {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_CAPACITY",
                                    "E_INVALID_CAPACITY.msg",
                                    &self.file,
                                    csp,
                                )
                                .with_arg("kind", kind)
                                .with_arg("cap", cap.to_string())
                                .with_arg("max", max_cap.to_string()),
                            );
                        }
                        return None;
                    }
                }
            }
        };
        if cap_val == 0 || cap_val > max_cap as u128 {
            self.diags.push(
                Diagnostic::error_key(
                    "E_INVALID_CAPACITY",
                    "E_INVALID_CAPACITY.msg",
                    &self.file,
                    csp,
                )
                .with_arg("kind", kind)
                .with_arg("cap", cap_val.to_string())
                .with_arg("max", max_cap.to_string()),
            );
            return None;
        }
        Some(cap_val as usize)
    }

    /// 处理值路径 `T::BYTES_LEN` / `alias::T::BYTES_LEN` / `FixedStr<8>::BYTES_LEN` / `I64::BYTES_LEN`。
    pub(crate) fn try_check_bytes_len_path_value(
        &mut self,
        expr_id: usize,
        path: &[String],
        type_args: &[PathArg],
        span: Span,
    ) -> Option<Option<(Ty, SliceRoots)>> {
        if path.len() < 2 || path.last().map(String::as_str) != Some("BYTES_LEN") {
            return None;
        }
        let head = &path[..path.len() - 1];
        let target_ty = if !type_args.is_empty() && head.len() == 1 {
            // 支持 `FixedStr<8>::BYTES_LEN` / `Array<I64, 4>::BYTES_LEN` / `Option<I64>::BYTES_LEN` 等泛型内置类型
            match head[0].as_str() {
                "FixedStr" => match type_args {
                    [arg0] => {
                        let Some(c) = self.path_arg_as_const_cap(arg0) else {
                            self.emit_invalid_path_type_args(
                                "FixedStr",
                                "FixedStr<N>",
                                type_args.len(),
                                span,
                            );
                            return Some(None);
                        };
                        let n = self.resolve_const_cap(&c, "FixedStr", crate::types::MAX_FIXED_STR_CAP)?;
                        Ty::FixedStr(n)
                    }
                    _ => {
                        self.emit_invalid_path_type_args("FixedStr", "FixedStr<N>", type_args.len(), span);
                        return Some(None);
                    }
                },
                "Array" => match type_args {
                    [PathArg::Type(t), cap_arg] => {
                        let Some(c) = self.path_arg_as_const_cap(cap_arg) else {
                            self.emit_invalid_path_type_args(
                                "Array",
                                "Array<T, N>",
                                type_args.len(),
                                span,
                            );
                            return Some(None);
                        };
                        let et = self.resolve_type(t, span, true)?;
                        let n = self.resolve_const_cap(&c, "Array", crate::types::MAX_CONTAINER_CAP)?;
                        Ty::Array(Box::new(et), n)
                    }
                    _ => {
                        self.emit_invalid_path_type_args("Array", "Array<T, N>", type_args.len(), span);
                        return Some(None);
                    }
                },
                "RingBuf" => match type_args {
                    [PathArg::Type(t), cap_arg] => {
                        let Some(c) = self.path_arg_as_const_cap(cap_arg) else {
                            self.emit_invalid_path_type_args(
                                "RingBuf",
                                "RingBuf<T, N>",
                                type_args.len(),
                                span,
                            );
                            return Some(None);
                        };
                        let et = self.resolve_type(t, span, true)?;
                        let n = self.resolve_const_cap(&c, "RingBuf", crate::types::MAX_CONTAINER_CAP)?;
                        Ty::RingBuf(Box::new(et), n)
                    }
                    _ => {
                        self.emit_invalid_path_type_args("RingBuf", "RingBuf<T, N>", type_args.len(), span);
                        return Some(None);
                    }
                },
                "Option" => match type_args {
                    [PathArg::Type(t)] => Ty::Option(Box::new(self.resolve_type(t, span, true)?)),
                    _ => {
                        self.emit_invalid_path_type_args("Option", "Option<T>", type_args.len(), span);
                        return Some(None);
                    }
                },
                "Result" => match type_args {
                    [PathArg::Type(o), PathArg::Type(e)] => Ty::Result(
                        Box::new(self.resolve_type(o, span, true)?),
                        Box::new(self.resolve_type(e, span, true)?),
                    ),
                    _ => {
                        self.emit_invalid_path_type_args("Result", "Result<T, E>", type_args.len(), span);
                        return Some(None);
                    }
                },
                _ => {
                    self.emit_invalid_path_type_args(&head[0], "no type arguments", type_args.len(), span);
                    return Some(None);
                }
            }
        } else {
            let Some(ty) = self.resolve_named_or_qualified_type(head, None, span) else {
                return Some(None);
            };
            ty
        };
        let base = target_ty.strip_refinement();
        if !self.type_implements_trait("Bytes", &base) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TRAIT_NOT_SATISFIED",
                    "E_TRAIT_NOT_SATISFIED.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(&base))
                .with_arg("trait_name", "Bytes"),
            );
            return Some(None);
        }
        let Some(wire) = self.static_wire_bytes_for_ty(&base) else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TRAIT_NOT_SATISFIED",
                    "E_TRAIT_NOT_SATISFIED.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(&base))
                .with_arg("trait_name", "Bytes"),
            );
            return Some(None);
        };
        let n = wire.max(1) as i128;
        self.info
            .resolved_paths
            .insert(expr_id, ResolvedPathTarget::TypeBytesLen(base));
        self.info
            .folded_consts
            .insert(expr_id, FoldedConst::Int(IntWidth::U64, n));
        Some(Some((
            Ty::Int {
                width: IntWidth::U64,
                range: Some((n, n)),
            },
            vec![],
        )))
    }

    /// 校验内建类型安全 `format("<tpl>", args...) -> Str` 并落盘 `FormatPlan`。
    pub(crate) fn check_format_expr(
        &mut self,
        expr_id: usize,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        let Some(first) = args.first() else {
            self.diags.push(Diagnostic::error_key(
                "E_FORMAT_NOT_LITERAL",
                "E_FORMAT_NOT_LITERAL.msg",
                &self.file,
                span,
            ));
            return None;
        };
        let ExprKind::StrLit(ref tpl) = first.kind else {
            // 仍检查首参以防漏报未定义符号
            let _ = self.check_expr_borrowed(first, env, ctx, None);
            self.diags.push(Diagnostic::error_key(
                "E_FORMAT_NOT_LITERAL",
                "E_FORMAT_NOT_LITERAL.msg",
                &self.file,
                first.span,
            ));
            return None;
        };
        let mut literals: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut chars = tpl.chars().peekable();
        let mut syntax_err: Option<String> = None;
        while let Some(ch) = chars.next() {
            match ch {
                '{' => match chars.peek().copied() {
                    Some('{') => {
                        chars.next();
                        cur.push('{');
                    }
                    Some('}') => {
                        chars.next();
                        literals.push(std::mem::take(&mut cur));
                    }
                    Some(other) => {
                        syntax_err = Some(format!(
                            "only `{{}}`, `{{{{` and `}}}}` are supported in format template, found `{{{other}`"
                        ));
                        break;
                    }
                    None => {
                        syntax_err = Some("unclosed `{` in format template".to_string());
                        break;
                    }
                },
                '}' => {
                    if chars.peek().copied() == Some('}') {
                        chars.next();
                        cur.push('}');
                    } else {
                        syntax_err = Some("unmatched `}` in format template (use `}}` to escape)".to_string());
                        break;
                    }
                }
                _ => cur.push(ch),
            }
        }
        if let Some(detail) = syntax_err {
            self.diags.push(
                Diagnostic::error_key("E_FORMAT_SYNTAX", "E_FORMAT_SYNTAX.msg", &self.file, first.span)
                    .with_arg("detail", detail),
            );
            return None;
        }
        literals.push(cur);
        let placeholder_count = literals.len() - 1;
        let value_args = &args[1..];
        if value_args.len() != placeholder_count {
            self.diags.push(
                Diagnostic::error_key(
                    "E_FORMAT_ARG_COUNT",
                    "E_FORMAT_ARG_COUNT.msg",
                    &self.file,
                    span,
                )
                .with_arg("expected", placeholder_count.to_string())
                .with_arg("found", value_args.len().to_string()),
            );
        }

        let mut arg_modes = Vec::with_capacity(value_args.len());
        let mut seq_ctx = ctx.clone();
        for (idx, arg) in value_args.iter().enumerate() {
            let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &value_args[idx + 1..]);
            let Some((aty, aroots)) = self.check_expr_borrowed(arg, env, &arg_ctx, None) else {
                continue;
            };
            self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
            let base = aty.strip_refinement();
            let eff_ty = match &base {
                Ty::StateView(skey) => Ty::StateBlock(skey.clone()),
                other => other.clone(),
            };
            let tkey = eff_ty.target_type_key();
            if let Some(im) = self.info.impls.get(&("Debug".to_string(), tkey.clone())).cloned() {
                if !im.is_derived {
                    if ctx.in_const_ctx {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_CONST_CALL_NON_CONST",
                                "E_CONST_CALL_NON_CONST.msg",
                                &self.file,
                                arg.span,
                            )
                            .with_arg("context", &ctx.fn_name)
                            .with_arg("callee", "Debug::debug_str"),
                        );
                        continue;
                    }
                    if let Some(mi) = im.methods.get("debug_str") {
                        // 校验用户自定义 `impl Debug::debug_str` 的 reads/uses 约束
                        for ek in &mi.effects {
                            if !ctx.allowed_effects.contains(ek) {
                                let eff_disp = self.display_key(ek);
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_EFFECT_VIOLATION",
                                        "E_EFFECT_VIOLATION.transitive.msg",
                                        &self.file,
                                        arg.span,
                                    )
                                    .with_arg("caller", &ctx.fn_name)
                                    .with_arg("callee", "Debug::debug_str")
                                    .with_arg("effect", &eff_disp)
                                    .with_expected_found(
                                        format!("uses [..., {eff_disp}]"),
                                        eff_disp.clone(),
                                    )
                                    .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
                                );
                            }
                        }
                        arg_modes.push(FormatArgMode::CustomDebugCall {
                            fn_key: mi.fn_key.clone(),
                            target_ty: eff_ty,
                        });
                        continue;
                    }
                }
                arg_modes.push(FormatArgMode::LayoutDisplay(eff_ty));
                continue;
            }
            // 阶段 1b-0（const 拓扑求值）早于 `collect_module_impls`，命中预扫手写 `impl Debug` 时精准报 `E_CONST_CALL_NON_CONST`
            if ctx.in_const_ctx && self.custom_debug_targets.contains(&tkey) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_CALL_NON_CONST",
                        "E_CONST_CALL_NON_CONST.msg",
                        &self.file,
                        arg.span,
                    )
                    .with_arg("context", &ctx.fn_name)
                    .with_arg("callee", "Debug::debug_str"),
                );
                continue;
            }
            if self.type_implements_trait("Debug", &eff_ty) {
                arg_modes.push(FormatArgMode::LayoutDisplay(eff_ty));
            } else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_FORMAT_ARG_TYPE",
                        "E_FORMAT_ARG_TYPE.msg",
                        &self.file,
                        arg.span,
                    )
                    .with_arg("index", (idx + 1).to_string())
                    .with_arg("ty", self.fmt_ty(&base)),
                );
            }
        }

        if arg_modes.len() == placeholder_count {
            self.info
                .format_plans
                .insert(expr_id, FormatPlan { literals, args: arg_modes });
        }
        Some((Ty::Str, vec![]))
    }

    /// 预判点号调用 `receiver.method(...)` 是否为特征 `mut self` 方法或迭代消费方法（用于在检查接收者前选定借用模式）。
    pub(crate) fn probe_method_receiver_mode(
        &self,
        receiver: &Expr,
        method: &str,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<ReceiverKind> {
        let pt = self.peek_place_ty(receiver, env, ctx)?;
        // 拥有型迭代器调 `next` 需要 `mut self`
        if method == "next" {
            if let Ty::Iter(pipe) = pt.strip_refinement() {
                if !pipe.is_borrowed() {
                    return Some(ReceiverKind::MutSelf);
                }
            }
        }
        let cands = self.find_trait_method_candidates(&pt, method);
        if cands.len() == 1 {
            return match &cands[0] {
                TraitMethodCandidate::UserOrDerivedImpl { receiver, .. }
                | TraitMethodCandidate::GenericParam { receiver, .. }
                | TraitMethodCandidate::BuiltinAuto { receiver, .. } => Some(*receiver),
            };
        }
        None
    }

    /// 检查点号特征方法调用（当固有方法未命中时进入；完整执行 `self`/`mut self` 精化不变性、效应上限、歧义与作用域检查）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_trait_dot_call(
        &mut self,
        expr_id: usize,
        receiver: &Expr,
        rty: &Ty,
        method: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        args_ctx: &CheckCtx<'_>,
        receiver_checked_as_mut: bool,
    ) -> Option<(Ty, SliceRoots)> {
        // 若处于泛型单态化体内且模板阶段已按泛型边界精确锁死唯一特征，则直接按该特征分派，避免多特征重叠误报歧义
        if let Some(pinned_tk) = self.current_mono_pinned_traits.get(&expr_id).cloned() {
            if let Some(cand) = self.resolve_single_trait_impl_method(&pinned_tk, rty, method) {
                return self.finish_trait_method_call(
                    expr_id,
                    Some((receiver, rty, receiver_checked_as_mut)),
                    cand,
                    args,
                    span,
                    env,
                    args_ctx,
                );
            }
        }
        let cands = self.find_trait_method_candidates(rty, method);
        if cands.is_empty() {
            if let Some(out_tk) = self.find_out_of_scope_trait_for_method(rty, method) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TRAIT_NOT_IN_SCOPE",
                        "E_TRAIT_NOT_IN_SCOPE.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("trait_name", self.display_key(&out_tk))
                    .with_arg("method", method),
                );
                return None;
            }
            self.emit_unknown_method(&rty.strip_refinement(), method, span);
            return None;
        }
        if cands.len() > 1 {
            let names: Vec<String> = cands
                .iter()
                .map(|c| match c {
                    TraitMethodCandidate::UserOrDerivedImpl { trait_key, .. }
                    | TraitMethodCandidate::GenericParam { trait_key, .. }
                    | TraitMethodCandidate::BuiltinAuto { trait_key, .. } => {
                        self.display_key(trait_key)
                    }
                })
                .collect();
            self.diags.push(
                Diagnostic::error_key(
                    "E_METHOD_AMBIGUOUS",
                    "E_METHOD_AMBIGUOUS.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", self.fmt_ty(&rty.strip_refinement()))
                .with_arg("method", method)
                .with_arg("candidates", names.join(", ")),
            );
            return None;
        }

        let cand = cands.into_iter().next().unwrap();
        self.finish_trait_method_call(
            expr_id,
            Some((receiver, rty, receiver_checked_as_mut)),
            cand,
            args,
            span,
            env,
            args_ctx,
        )
    }

    /// 校验限定路径特征调用 `Trait::method(recv, args...)` 或关联函数 `Trait::make(args...)`（由 `check_path_call` 接入）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_check_trait_path_call(
        &mut self,
        expr_id: usize,
        path: &[String],
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> Option<Option<(Ty, SliceRoots)>> {
        if path.len() < 2 {
            return None;
        }
        let head = &path[..path.len() - 1];
        let method = path.last().unwrap().as_str();

        // 1. 检查是否为 `T::method(...)`（泛型参数关联函数/方法）
        if head.len() == 1 {
            if let Some(tp_def) = self.current_type_params.get(&head[0]).cloned() {
                let Some(td) = self.info.traits.get(&tp_def.bound_trait).cloned() else {
                    return Some(None);
                };
                let Some(msig) = td.methods.get(method).cloned() else {
                    self.emit_unknown_method(
                        &Ty::TypeParam {
                            name: tp_def.name.clone(),
                            bound_trait: tp_def.bound_trait.clone(),
                            assoc_eq: tp_def.assoc_eq.clone().map(|(k, t)| (k, Box::new(t))),
                        },
                        method,
                        span,
                    );
                    return Some(None);
                };
                let tp_ty = Ty::TypeParam {
                    name: tp_def.name.clone(),
                    bound_trait: tp_def.bound_trait.clone(),
                    assoc_eq: tp_def.assoc_eq.clone().map(|(k, t)| (k, Box::new(t))),
                };
                let mut assoc_map = BTreeMap::new();
                if let Some((an, aty)) = tp_def.assoc_eq {
                    assoc_map.insert(an, aty);
                } else {
                    for an in &td.assoc_types {
                        assoc_map.insert(
                            an.clone(),
                            Ty::AssocProj {
                                param: tp_def.name.clone(),
                                trait_key: tp_def.bound_trait.clone(),
                                assoc: an.clone(),
                            },
                        );
                    }
                }
                let empty_tp = HashMap::new();
                let empty_ap = HashMap::new();
                let params: Vec<Ty> = msig
                    .params
                    .iter()
                    .map(|p| subst_ty(p, Some(&tp_ty), Some(&assoc_map), &empty_tp, &empty_ap))
                    .collect();
                let ret_ty = subst_ty(
                    &msig.ret_ty,
                    Some(&tp_ty),
                    Some(&assoc_map),
                    &empty_tp,
                    &empty_ap,
                );
                let cand = TraitMethodCandidate::GenericParam {
                    param_name: tp_def.name,
                    trait_key: tp_def.bound_trait,
                    method_name: method.to_string(),
                    receiver: msig.receiver,
                    params,
                    ret_ty,
                    reads: msig.reads,
                    effects: msig.effects,
                };
                return Some(self.check_ufcs_candidate(expr_id, cand, args, span, env, ctx));
            }
            // 单态化替换上下文中 `T::method(...)` 指向具体类型 `ConcreteType::method(...)`
            if let Some(concrete_ty) = self.current_type_subst.get(&head[0]).cloned() {
                return Some(self.check_concrete_type_assoc_call(
                    expr_id,
                    &concrete_ty,
                    method,
                    args,
                    span,
                    env,
                    ctx,
                ));
            }
        }

        // 2. 检查是否为 `Trait::method(...)` 或 `alias::Trait::method(...)`
        let trait_key = self.resolve_trait_path_silent(head)?;
        let td = self.info.traits.get(&trait_key)?.clone();
        let Some(msig) = td.methods.get(method).cloned() else {
            self.diags.push(
                Diagnostic::error_key("E_UNKNOWN_METHOD", "E_UNKNOWN_METHOD.msg", &self.file, span)
                    .with_arg("ty", self.display_key(&trait_key))
                    .with_arg("method", method),
            );
            return Some(None);
        };

        if msig.receiver == ReceiverKind::None {
            // 无 `self` 关联函数：尝试按 `expected` 类型定位目标类型实现
            let Some(exp_ty) = expected.cloned() else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_ANNOTATION_NEEDED",
                        "E_TYPE_ANNOTATION_NEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("expr", path.join("::")),
                );
                return Some(None);
            };
            // 对 `from_bytes` / `from_json` 的 `Result<Target, Str>` 自动拆外层 `Result` 找目标类型（保留原始精化供编解码守卫校验）
            let target_ty = if matches!(method, "from_bytes" | "from_json") {
                match &exp_ty {
                    Ty::Result(ok, _) => (**ok).clone(),
                    other => other.clone(),
                }
            } else {
                exp_ty.strip_refinement()
            };
            let Some(cand) = self.resolve_single_trait_impl_method(&trait_key, &target_ty, method)
            else {
                self.emit_unknown_method(&target_ty, method, span);
                return Some(None);
            };
            return Some(self.finish_trait_method_call(expr_id, None, cand, args, span, env, ctx));
        }

        // 有 `self` / `mut self` 接收者的 UFCS `Trait::method(recv, rest...)`
        if args.is_empty() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", path.join("::"))
                    .with_arg("expected", (msig.params.len() + 1).to_string())
                    .with_arg("found", "0"),
            );
            return Some(None);
        }
        let recv_expr = &args[0];
        let rest_args = &args[1..];
        let mut args_ctx = ctx.clone();
        let (rty, checked_mut) = if msig.receiver == ReceiverKind::MutSelf {
            let is_place = Self::is_place_expr(recv_expr);
            if is_place {
                if let Some(orig) = self.peek_place_ty(recv_expr, env, ctx) {
                    if orig.contains_inline_refinement() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                recv_expr.span,
                            )
                            .with_arg("context", format!("{method} (mut self refinement invariance)"))
                            .with_arg("expected", self.fmt_ty(&orig.strip_refinement_deep()))
                            .with_arg("found", self.fmt_ty(&orig)),
                        );
                        return Some(None);
                    }
                }
                let vis = Self::visible_var_ids(env);
                let mut cur_reads = ctx.future_reads.clone();
                for a in rest_args {
                    collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
                }
                let (ty_opt, _) =
                    self.check_lvalue_mutable(recv_expr, env, ctx, &cur_reads, false);
                let Some(t) = ty_opt else { return Some(None) };
                if let Some((rvid, rname, _)) = self.expr_root_var(recv_expr, env, ctx) {
                    args_ctx
                        .temp_frozen_roots
                        .push((rvid, rname, ViewKind::Slice));
                }
                (t, true)
            } else {
                // 独立临时右值调 `mut self`（如 `(100_i64).bump(1)`）：落入临时基底槽不回写原变量，无需精化不变性限制
                let recv_ctx = self.ctx_with_extra_exprs(ctx, env, rest_args);
                let Some((t, _)) = self.check_expr(recv_expr, env, &recv_ctx, None) else {
                    return Some(None);
                };
                (t.strip_refinement(), true)
            }
        } else {
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, rest_args);
            let Some((t, roots)) = self.check_expr_borrowed(recv_expr, env, &recv_ctx, None) else {
                return Some(None);
            };
            self.freeze_if_slice(&mut args_ctx, &t, &roots);
            (t, false)
        };

        let Some(cand) = self.resolve_single_trait_impl_method(&trait_key, &rty, method) else {
            self.emit_unknown_method(&rty.strip_refinement(), method, span);
            return Some(None);
        };
        Some(self.finish_trait_method_call(
            expr_id,
            Some((recv_expr, &rty, checked_mut)),
            cand,
            rest_args,
            span,
            env,
            &args_ctx,
        ))
    }

    /// 供 `Type::assoc_method(...)`（例如 `Point::make(...)` / `Header::from_bytes(...)`）查具体类型关联函数。
    /// 判断具体类型是否存在任一在作用域内的特征关联函数/方法（供 `Enum::assoc_fn()` 消歧）。
    pub(crate) fn has_concrete_assoc_method_candidate(&self, target_ty: &Ty, method: &str) -> bool {
        let base = target_ty.strip_refinement();
        let tkey = base.target_type_key();
        for tk in self.info.traits.keys() {
            if !self.is_trait_in_scope(tk) {
                continue;
            }
            if let Some(im) = self.info.impls.get(&(tk.clone(), tkey.clone())) {
                if im.methods.contains_key(method) {
                    return true;
                }
            }
            if self.builtin_type_auto_satisfies(tk, target_ty)
                && self
                    .info
                    .traits
                    .get(tk)
                    .is_some_and(|td| td.methods.contains_key(method))
            {
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_concrete_type_assoc_call(
        &mut self,
        expr_id: usize,
        target_ty: &Ty,
        method: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        let base = target_ty.strip_refinement();
        let tkey = base.target_type_key();
        let mut cands = Vec::new();
        let mut trait_keys: Vec<String> = self.info.traits.keys().cloned().collect();
        trait_keys.sort();
        for tk in trait_keys {
            if !self.is_trait_in_scope(&tk) {
                continue;
            }
            if let Some(im) = self.info.impls.get(&(tk.clone(), tkey.clone())) {
                if let Some(mi) = im.methods.get(method) {
                    if im.is_derived {
                        cands.push(TraitMethodCandidate::BuiltinAuto {
                            trait_key: tk.clone(),
                            method_name: method.to_string(),
                            receiver: mi.receiver,
                            target_ty: base.clone(),
                            params: mi.params.clone(),
                            ret_ty: mi.ret_ty.clone(),
                        });
                    } else {
                        cands.push(TraitMethodCandidate::UserOrDerivedImpl {
                            trait_key: tk.clone(),
                            fn_key: mi.fn_key.clone(),
                            receiver: mi.receiver,
                            target_ty: base.clone(),
                            params: mi.params.clone(),
                            ret_ty: mi.ret_ty.clone(),
                            reads: mi.reads.clone(),
                            effects: mi.effects.clone(),
                        });
                    }
                    continue;
                }
            }
            if self.builtin_type_auto_satisfies(&tk, target_ty) {
                if let Some(td) = self.info.traits.get(&tk) {
                    if let Some(msig) = td.methods.get(method) {
                        let empty_tp = HashMap::new();
                        let empty_ap = HashMap::new();
                        let mut assoc_map = BTreeMap::new();
                        if tk == "Bytes" {
                            if let Some(w) = self.static_wire_bytes_for_ty(&base) {
                                assoc_map.insert(
                                    "Encoded".to_string(),
                                    Ty::Array(
                                        Box::new(Ty::Int {
                                            width: IntWidth::U8,
                                            range: None,
                                        }),
                                        w.max(1),
                                    ),
                                );
                            }
                        }
                        let params = msig
                            .params
                            .iter()
                            .map(|p| {
                                subst_ty(p, Some(&base), Some(&assoc_map), &empty_tp, &empty_ap)
                            })
                            .collect();
                        let ret_ty = subst_ty(
                            &msig.ret_ty,
                            Some(&base),
                            Some(&assoc_map),
                            &empty_tp,
                            &empty_ap,
                        );
                        cands.push(TraitMethodCandidate::BuiltinAuto {
                            trait_key: tk.clone(),
                            method_name: method.to_string(),
                            receiver: msig.receiver,
                            target_ty: base.clone(),
                            params,
                            ret_ty,
                        });
                    }
                }
            }
        }
        if cands.is_empty() {
            self.emit_unknown_method(&base, method, span);
            return None;
        }
        if cands.len() > 1 {
            let names: Vec<String> = cands
                .iter()
                .map(|c| match c {
                    TraitMethodCandidate::UserOrDerivedImpl { trait_key, .. }
                    | TraitMethodCandidate::GenericParam { trait_key, .. }
                    | TraitMethodCandidate::BuiltinAuto { trait_key, .. } => {
                        self.display_key(trait_key)
                    }
                })
                .collect();
            self.diags.push(
                Diagnostic::error_key(
                    "E_METHOD_AMBIGUOUS",
                    "E_METHOD_AMBIGUOUS.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", self.fmt_ty(&base))
                .with_arg("method", method)
                .with_arg("candidates", names.join(", ")),
            );
            return None;
        }
        let cand = cands.into_iter().next().unwrap();
        self.check_ufcs_candidate(expr_id, cand, args, span, env, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_ufcs_candidate(
        &mut self,
        expr_id: usize,
        cand: TraitMethodCandidate,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        let receiver_kind = match &cand {
            TraitMethodCandidate::UserOrDerivedImpl { receiver, .. }
            | TraitMethodCandidate::GenericParam { receiver, .. }
            | TraitMethodCandidate::BuiltinAuto { receiver, .. } => *receiver,
        };
        if receiver_kind == ReceiverKind::None {
            return self.finish_trait_method_call(expr_id, None, cand, args, span, env, ctx);
        }
        if args.is_empty() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", "trait method")
                    .with_arg("expected", "1+")
                    .with_arg("found", "0"),
            );
            return None;
        }
        let recv_expr = &args[0];
        let rest_args = &args[1..];
        let mut args_ctx = ctx.clone();
        let (rty, checked_mut) = if receiver_kind == ReceiverKind::MutSelf {
            if Self::is_place_expr(recv_expr) {
                if let Some(orig) = self.peek_place_ty(recv_expr, env, ctx) {
                    if orig.contains_inline_refinement() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                recv_expr.span,
                            )
                            .with_arg("context", "mut self refinement invariance")
                            .with_arg("expected", self.fmt_ty(&orig.strip_refinement_deep()))
                            .with_arg("found", self.fmt_ty(&orig)),
                        );
                        return None;
                    }
                }
                let vis = Self::visible_var_ids(env);
                let mut cur_reads = ctx.future_reads.clone();
                for a in rest_args {
                    collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
                }
                let (ty_opt, _) =
                    self.check_lvalue_mutable(recv_expr, env, ctx, &cur_reads, false);
                let t = ty_opt?;
                if let Some((rvid, rname, _)) = self.expr_root_var(recv_expr, env, ctx) {
                    args_ctx
                        .temp_frozen_roots
                        .push((rvid, rname, ViewKind::Slice));
                }
                (t, true)
            } else {
                let recv_ctx = self.ctx_with_extra_exprs(ctx, env, rest_args);
                let (t, _) = self.check_expr(recv_expr, env, &recv_ctx, None)?;
                (t, true)
            }
        } else {
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, rest_args);
            let (t, roots) = self.check_expr_borrowed(recv_expr, env, &recv_ctx, None)?;
            self.freeze_if_slice(&mut args_ctx, &t, &roots);
            (t, false)
        };
        self.finish_trait_method_call(
            expr_id,
            Some((recv_expr, &rty, checked_mut)),
            cand,
            rest_args,
            span,
            env,
            &args_ctx,
        )
    }

    /// 针对明确给定的 `(trait_key, rty, method)` 解析唯一方法候选。
    fn resolve_single_trait_impl_method(
        &self,
        trait_key: &str,
        rty: &Ty,
        method: &str,
    ) -> Option<TraitMethodCandidate> {
        let base = rty.strip_refinement();
        let (eff_ty, via_state_view) = match &base {
            Ty::StateView(skey) => (Ty::StateBlock(skey.clone()), true),
            other => (other.clone(), false),
        };
        let eff_raw = match rty {
            Ty::StateView(skey) => Ty::StateBlock(skey.clone()),
            other => other.clone(),
        };
        if let Ty::TypeParam {
            name,
            bound_trait,
            assoc_eq,
        } = &eff_ty
        {
            if bound_trait == trait_key {
                let td = self.info.traits.get(trait_key)?;
                let msig = td.methods.get(method)?;
                let mut assoc_map = BTreeMap::new();
                if let Some((an, aty)) = assoc_eq {
                    assoc_map.insert(an.clone(), (**aty).clone());
                } else {
                    for an in &td.assoc_types {
                        assoc_map.insert(
                            an.clone(),
                            Ty::AssocProj {
                                param: name.clone(),
                                trait_key: bound_trait.clone(),
                                assoc: an.clone(),
                            },
                        );
                    }
                }
                let empty_tp = HashMap::new();
                let empty_ap = HashMap::new();
                let params = msig
                    .params
                    .iter()
                    .map(|p| subst_ty(p, Some(&eff_ty), Some(&assoc_map), &empty_tp, &empty_ap))
                    .collect();
                let ret_ty = subst_ty(
                    &msig.ret_ty,
                    Some(&eff_ty),
                    Some(&assoc_map),
                    &empty_tp,
                    &empty_ap,
                );
                return Some(TraitMethodCandidate::GenericParam {
                    param_name: name.clone(),
                    trait_key: bound_trait.clone(),
                    method_name: method.to_string(),
                    receiver: msig.receiver,
                    params,
                    ret_ty,
                    reads: msig.reads.clone(),
                    effects: msig.effects.clone(),
                });
            }
            return None;
        }
        let tkey = eff_ty.target_type_key();
        if let Some(im) = self.info.impls.get(&(trait_key.to_string(), tkey)) {
            if let Some(mi) = im.methods.get(method) {
                if via_state_view && mi.receiver != ReceiverKind::RefSelf {
                    return None;
                }
                if im.is_derived {
                    return Some(TraitMethodCandidate::BuiltinAuto {
                        trait_key: trait_key.to_string(),
                        method_name: method.to_string(),
                        receiver: mi.receiver,
                        target_ty: eff_ty,
                        params: mi.params.clone(),
                        ret_ty: mi.ret_ty.clone(),
                    });
                }
                return Some(TraitMethodCandidate::UserOrDerivedImpl {
                    trait_key: trait_key.to_string(),
                    fn_key: mi.fn_key.clone(),
                    receiver: mi.receiver,
                    target_ty: eff_ty,
                    params: mi.params.clone(),
                    ret_ty: mi.ret_ty.clone(),
                    reads: mi.reads.clone(),
                    effects: mi.effects.clone(),
                });
            }
        }
        // 反序列化静态构造 `from_bytes` / `from_json` 严禁在含内嵌精化类型上执行；只读序列化允许基于去精化基型调用
        let builtin_check_ty = if matches!(method, "from_bytes" | "from_json") {
            &eff_raw
        } else {
            &eff_ty
        };
        if self.builtin_type_auto_satisfies(trait_key, builtin_check_ty) {
            let td = self.info.traits.get(trait_key)?;
            let msig = td.methods.get(method)?;
            if via_state_view && msig.receiver != ReceiverKind::RefSelf {
                return None;
            }
            let mut assoc_map = BTreeMap::new();
            if trait_key == "Bytes" {
                if let Some(w) = self.static_wire_bytes_for_ty(&eff_ty) {
                    assoc_map.insert(
                        "Encoded".to_string(),
                        Ty::Array(
                            Box::new(Ty::Int {
                                width: IntWidth::U8,
                                range: None,
                            }),
                            w.max(1),
                        ),
                    );
                }
            }
            let empty_tp = HashMap::new();
            let empty_ap = HashMap::new();
            let params = msig
                .params
                .iter()
                .map(|p| subst_ty(p, Some(&eff_ty), Some(&assoc_map), &empty_tp, &empty_ap))
                .collect();
            let ret_ty = subst_ty(
                &msig.ret_ty,
                Some(&eff_ty),
                Some(&assoc_map),
                &empty_tp,
                &empty_ap,
            );
            return Some(TraitMethodCandidate::BuiltinAuto {
                trait_key: trait_key.to_string(),
                method_name: method.to_string(),
                receiver: msig.receiver,
                target_ty: eff_ty,
                params,
                ret_ty,
            });
        }
        None
    }

    /// 完成特征方法调用的参数、精化不变性、效应/reads 传播校验并落盘 `resolved_methods`。
    #[allow(clippy::too_many_arguments)]
    fn finish_trait_method_call(
        &mut self,
        expr_id: usize,
        recv: Option<(&Expr, &Ty, bool)>,
        cand: TraitMethodCandidate,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        let (
            trait_key,
            method_name,
            receiver_kind,
            params,
            ret_ty,
            reads,
            effects,
            resolved_target,
        ) = match cand {
            TraitMethodCandidate::UserOrDerivedImpl {
                trait_key,
                fn_key,
                receiver,
                target_ty,
                params,
                ret_ty,
                reads,
                effects,
            } => {
                let mname = fn_key.rsplit("__").next().unwrap_or("").to_string();
                let target = ResolvedMethodTarget::ImplMethod {
                    trait_key: trait_key.clone(),
                    fn_key,
                    receiver,
                    target_ty,
                };
                (
                    trait_key, mname, receiver, params, ret_ty, reads, effects, target,
                )
            }
            TraitMethodCandidate::GenericParam {
                param_name,
                trait_key,
                method_name,
                receiver,
                params,
                ret_ty,
                reads,
                effects,
            } => {
                let target = ResolvedMethodTarget::GenericTraitMethod {
                    param_name,
                    trait_key: trait_key.clone(),
                    method_name: method_name.clone(),
                    receiver,
                };
                (
                    trait_key,
                    method_name,
                    receiver,
                    params,
                    ret_ty,
                    reads,
                    effects,
                    target,
                )
            }
            TraitMethodCandidate::BuiltinAuto {
                trait_key,
                method_name,
                receiver,
                target_ty,
                params,
                ret_ty,
            } => {
                let target = ResolvedMethodTarget::BuiltinDeriveOp {
                    trait_key: trait_key.clone(),
                    method_name: method_name.clone(),
                    target_ty,
                };
                (
                    trait_key,
                    method_name,
                    receiver,
                    params,
                    ret_ty,
                    vec![],
                    vec![],
                    target,
                )
            }
        };

        // 0. 常量上下文禁止调用用户 `impl` 方法（仅允许内置 `@derive` / 纯内置操作）
        if ctx.in_const_ctx && matches!(resolved_target, ResolvedMethodTarget::ImplMethod { .. }) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_CALL_NON_CONST",
                    "E_CONST_CALL_NON_CONST.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", format!("{}::{method_name}", self.display_key(&trait_key))),
            );
        }

        // 1. 若方法要求 `mut self` 且调用前未按可变左值检查，强制核验左值可变性、别名冲突与精化不变性（闭环 Critical-04）
        if receiver_kind == ReceiverKind::MutSelf {
            if let Some((recv_expr, rty, already_checked_mut)) = recv {
                if Self::is_place_expr(recv_expr) && rty.contains_inline_refinement() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            recv_expr.span,
                        )
                        .with_arg(
                            "context",
                            format!("{method_name} (mut self refinement invariance)"),
                        )
                        .with_arg("expected", self.fmt_ty(&rty.strip_refinement_deep()))
                        .with_arg("found", self.fmt_ty(rty)),
                    );
                }
                if !already_checked_mut && Self::is_place_expr(recv_expr) {
                    let vis = Self::visible_var_ids(env);
                    let mut cur_reads = ctx.future_reads.clone();
                    for a in args {
                        collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
                    }
                    let _ = self.check_lvalue_mutable(recv_expr, env, ctx, &cur_reads, false);
                }
            }
        }

        // 2. 校验 `hotfix` 禁止对 `StateBlock` 调用 `from_bytes` / `from_json`
        if self.scope.module_kind == ModuleKind::Hotfix
            && matches!(method_name.as_str(), "from_bytes" | "from_json")
            && ret_ty.contains_state_or_sm(self.tables())
        {
            self.diags.push(
                Diagnostic::error_key(
                    "E_HOTFIX_STATEFUL",
                    "E_HOTFIX_STATEFUL.state_value.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(&ret_ty)),
            );
        }

        // 3. 校验传递效应与只读状态集合
        for ek in &effects {
            if !ctx.allowed_effects.contains(ek) {
                let eff_disp = self.display_key(ek);
                self.diags.push(
                    Diagnostic::error_key(
                        "E_EFFECT_VIOLATION",
                        "E_EFFECT_VIOLATION.transitive.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("caller", &ctx.fn_name)
                    .with_arg("callee", format!("{}::{method_name}", self.display_key(&trait_key)))
                    .with_arg("effect", &eff_disp)
                    .with_expected_found(format!("uses [..., {eff_disp}]"), eff_disp.clone())
                    .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
                );
            }
        }
        for rk in &reads {
            if !ctx.allowed_reads.contains(rk) {
                let rdisp = self.display_key(rk);
                self.diags.push(
                    Diagnostic::error_key(
                        "E_READS_VIOLATION",
                        "E_READS_VIOLATION.transitive.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("caller", &ctx.fn_name)
                    .with_arg("callee", format!("{}::{method_name}", self.display_key(&trait_key)))
                    .with_arg("state", &rdisp)
                    .with_hint_key("E_READS_VIOLATION.hint"),
                );
            }
        }

        // 4. 校验实参数量与类型（`Eq::eq` 的 `other` 实参为只读借用不消费 Move 值）
        if args.len() != params.len() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", format!("{}::{method_name}", self.display_key(&trait_key)))
                    .with_arg("expected", params.len().to_string())
                    .with_arg("found", args.len().to_string()),
            );
        }
        let is_eq_borrow = trait_key == "Eq" && method_name == "eq";
        let mut seq_ctx = ctx.clone();
        for (i, arg) in args.iter().enumerate() {
            let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
            let exp_p = params.get(i);
            let res = if is_eq_borrow {
                self.check_expr_borrowed(arg, env, &arg_ctx, exp_p)
            } else {
                self.check_expr(arg, env, &arg_ctx, exp_p)
            };
            if let Some((aty, aroots)) = res {
                if let Some(pty) = exp_p {
                    self.check_assignable(pty, &aty, arg, arg.span, &method_name);
                }
                self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
            }
        }

        self.info.resolved_methods.insert(expr_id, resolved_target);
        Some((ret_ty, vec![]))
    }

    pub(crate) fn is_place_expr(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(_) | ExprKind::SelfVal => true,
            ExprKind::FieldAccess { base, .. } | ExprKind::Index { base, .. } => {
                Self::is_place_expr(base)
            }
            _ => false,
        }
    }

    // ==================== 泛型函数调用检查、类型实参推导与工作表单态化 ====================

    /// 检查对泛型函数的调用（支持显式 Turbofish `foo::<T>(x)` 与实参双向推导 `foo(x)`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_generic_fn_call(
        &mut self,
        expr_id: usize,
        fn_key: &str,
        callee_disp: &str,
        explicit_type_args: &[TypeRef],
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        if ctx.in_const_ctx {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_CALL_NON_CONST",
                    "E_CONST_CALL_NON_CONST.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", callee_disp),
            );
            return None;
        }
        let gdef = self.info.generic_fns.get(fn_key)?.clone();
        if args.len() != gdef.param_tys.len() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", callee_disp)
                    .with_arg("expected", gdef.param_tys.len().to_string())
                    .with_arg("found", args.len().to_string()),
            );
        }

        // 1. 解析显式 Turbofish 类型实参（若有）
        let mut inferred: HashMap<String, Ty> = HashMap::new();
        if !explicit_type_args.is_empty() {
            if explicit_type_args.len() != gdef.type_params.len() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", callee_disp)
                    .with_arg("expected", format!("{} type arg(s)", gdef.type_params.len()))
                    .with_arg("found", format!("{} type arg(s)", explicit_type_args.len())),
                );
                return None;
            }
            for (tp, tr) in gdef.type_params.iter().zip(explicit_type_args.iter()) {
                let tsp = tr.span_opt().unwrap_or(span);
                let ty = self.resolve_type(tr, tsp, true)?;
                if ty.contains_inline_refinement() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            tsp,
                        )
                        .with_arg("context", format!("{callee_disp}::<{}>", tp.name))
                        .with_arg("expected", self.fmt_ty(&ty.strip_refinement_deep()))
                        .with_arg("found", self.fmt_ty(&ty)),
                    );
                    return None;
                }
                inferred.insert(tp.name.clone(), ty);
            }
        }

        // 2. 求值所有实参并反向统一推导未显式指定的类型参数
        let mut arg_tys: Vec<Option<Ty>> = Vec::with_capacity(args.len());
        let mut seq_ctx = ctx.clone();
        for (i, arg) in args.iter().enumerate() {
            let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
            let expected_param = gdef.param_tys.get(i).and_then(|pt| {
                let sub = subst_ty(pt, None, None, &inferred, &HashMap::new());
                if Self::ty_contains_type_param(&sub) {
                    None
                } else {
                    Some(sub)
                }
            });
            if let Some((aty, aroots)) =
                self.check_expr(arg, env, &arg_ctx, expected_param.as_ref())
            {
                // 借用型迭代器管道视图严禁传入泛型参数（闭环 Critical-01 / T2-06）
                if matches!(&aty, Ty::Iter(p) if p.is_borrowed()) || aty.contains_slice(self.tables()) {
                    let param_is_generic = gdef
                        .param_tys
                        .get(i)
                        .is_some_and(Self::ty_contains_type_param);
                    if param_is_generic {
                        self.emit_slice_escape(arg.span);
                        return None;
                    }
                }
                if let Some(pt) = gdef.param_tys.get(i) {
                    Self::unify_type_params(pt, &aty, &mut inferred);
                }
                self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
                arg_tys.push(Some(aty));
            } else {
                arg_tys.push(None);
            }
        }

        // 3. 确认全部类型参数已解析并检验特征约束与关联类型等式
        let mut concrete_args = Vec::with_capacity(gdef.type_params.len());
        let mut assoc_subst: HashMap<(String, String), Ty> = HashMap::new();
        for tp in &gdef.type_params {
            let Some(cty) = inferred.get(&tp.name).cloned() else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_ANNOTATION_NEEDED",
                        "E_TYPE_ANNOTATION_NEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("expr", format!("{callee_disp}::<{}>", tp.name)),
                );
                return None;
            };
            // 严禁任何非逃逸视图（Slice / StateView / 借用管道视图）实例化泛型参数
            if cty.contains_slice(self.tables()) || cty.contains_state_view(self.tables()) {
                self.emit_slice_escape(span);
                return None;
            }
            if !self.type_implements_trait(&tp.bound_trait, &cty) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", format!("trait bound `{}` for `{callee_disp}`", self.display_key(&tp.bound_trait)))
                    .with_arg("expected", format!("impl {}", self.display_key(&tp.bound_trait)))
                    .with_arg("found", self.fmt_ty(&cty)),
                );
                return None;
            }
            if let Some((ref aname, ref exp_assoc_ty)) = tp.assoc_eq {
                let got_assoc = self.lookup_trait_assoc_ty(&tp.bound_trait, &cty, aname);
                if got_assoc.as_ref() != Some(exp_assoc_ty) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("context", format!("associated type `{aname}`"))
                        .with_arg("expected", self.fmt_ty(exp_assoc_ty))
                        .with_arg(
                            "found",
                            got_assoc
                                .as_ref()
                                .map_or_else(|| "<missing>".to_string(), |t| self.fmt_ty(t)),
                        ),
                    );
                    return None;
                }
            }
            if let Some(td) = self.info.traits.get(&tp.bound_trait) {
                for aname in &td.assoc_types {
                    if let Some(aty) = self.lookup_trait_assoc_ty(&tp.bound_trait, &cty, aname) {
                        assoc_subst.insert((tp.name.clone(), aname.clone()), aty);
                    }
                }
            }
            // 若具体类型是拥有型惰性迭代器，立即登记以生成合成 `__iter_next_*`
            if let Ty::Iter(pipe) = &cty {
                self.register_owned_iter_recursive(pipe);
            }
            concrete_args.push(cty);
        }

        // 4. 用具象类型校验实参可赋值性、效应上限与 reads
        for (i, (arg, got_opt)) in args.iter().zip(arg_tys.iter()).enumerate() {
            if let (Some(pt), Some(got)) = (gdef.param_tys.get(i), got_opt) {
                let exp_concrete = subst_ty(pt, None, None, &inferred, &assoc_subst);
                self.check_assignable(&exp_concrete, got, arg, arg.span, callee_disp);
            }
        }
        let concrete_ret = subst_ty(&gdef.ret_ty, None, None, &inferred, &assoc_subst);
        for ek in &gdef.effects {
            if !ctx.allowed_effects.contains(ek) {
                let eff_disp = self.display_key(ek);
                self.diags.push(
                    Diagnostic::error_key(
                        "E_EFFECT_VIOLATION",
                        "E_EFFECT_VIOLATION.transitive.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("caller", &ctx.fn_name)
                    .with_arg("callee", callee_disp)
                    .with_arg("effect", &eff_disp)
                    .with_expected_found(format!("uses [..., {eff_disp}]"), eff_disp.clone())
                    .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
                );
            }
        }
        for rk in &gdef.reads {
            if !ctx.allowed_reads.contains(rk) {
                let rdisp = self.display_key(rk);
                self.diags.push(
                    Diagnostic::error_key(
                        "E_READS_VIOLATION",
                        "E_READS_VIOLATION.transitive.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("caller", &ctx.fn_name)
                    .with_arg("callee", callee_disp)
                    .with_arg("state", &rdisp)
                    .with_hint_key("E_READS_VIOLATION.hint"),
                );
            }
        }

        // 5. 若全部类型实参均为非泛型具体类型，入队单态化工作表并落盘 `MonoFnCall`
        if concrete_args.iter().all(|t| !Self::ty_contains_type_param(t)) {
            let suffix: Vec<String> = concrete_args.iter().map(Ty::target_type_key).collect();
            let mono_key = format!("{fn_key}$__m_{}", suffix.join("__"));
            let next_depth = self.current_mono_depth + 1;
            if next_depth > MAX_MONO_DEPTH {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_MONO_LIMIT_EXCEEDED",
                        "E_MONO_LIMIT_EXCEEDED.msg",
                        &self.file,
                        span,
                    )
                    .with_arg(
                        "detail",
                        format!("monomorphization depth exceeded {MAX_MONO_DEPTH} at `{callee_disp}`"),
                    ),
                );
                return None;
            }
            if self.enqueued_mono_keys.insert(mono_key.clone()) {
                if self.enqueued_mono_keys.len() > MAX_MONO_INSTANCES {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_MONO_LIMIT_EXCEEDED",
                            "E_MONO_LIMIT_EXCEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg(
                            "detail",
                            format!("total monomorphized instances exceeded {MAX_MONO_INSTANCES}"),
                        ),
                    );
                    return None;
                }
                self.mono_queue.push_back(PendingMonoTask {
                    mono_key: mono_key.clone(),
                    template_key: fn_key.to_string(),
                    type_args: concrete_args,
                    depth: next_depth,
                    call_span: span,
                    call_file: self.file.clone(),
                });
            }
            self.info
                .resolved_paths
                .insert(expr_id, ResolvedPathTarget::MonoFnCall(mono_key));
        }

        Some((concrete_ret, vec![]))
    }

    pub(crate) fn ty_contains_type_param(ty: &Ty) -> bool {
        match ty {
            Ty::TypeParam { .. } | Ty::AssocProj { .. } => true,
            Ty::Option(i)
            | Ty::Array(i, _)
            | Ty::Slice(i)
            | Ty::RingBuf(i, _)
            | Ty::HotList(i)
            | Ty::HotSet(i) => Self::ty_contains_type_param(i),
            Ty::Result(o, e) | Ty::HotMap(o, e) => {
                Self::ty_contains_type_param(o) || Self::ty_contains_type_param(e)
            }
            _ => false,
        }
    }

    fn unify_type_params(pattern: &Ty, actual: &Ty, map: &mut HashMap<String, Ty>) {
        match (pattern, actual) {
            (Ty::TypeParam { name, .. }, _) => {
                // 递归剥离容器内嵌标量精化，确保类型参数与单态化键 `target_type_key` 严格一致且杜绝伪造精化值
                map.entry(name.clone())
                    .or_insert_with(|| actual.strip_refinement_deep());
            }
            (Ty::Option(p), Ty::Option(a))
            | (Ty::Slice(p), Ty::Slice(a))
            | (Ty::Array(p, _), Ty::Array(a, _))
            | (Ty::RingBuf(p, _), Ty::RingBuf(a, _))
            | (Ty::HotList(p), Ty::HotList(a))
            | (Ty::HotSet(p), Ty::HotSet(a)) => Self::unify_type_params(p, a, map),
            (Ty::Result(po, pe), Ty::Result(ao, ae)) | (Ty::HotMap(po, pe), Ty::HotMap(ao, ae)) => {
                Self::unify_type_params(po, ao, map);
                Self::unify_type_params(pe, ae, map);
            }
            _ => {}
        }
    }

    /// 排空单态化工作表：对每个具象实例化深拷贝 `FnDecl` 并分配全局唯一新 `Expr.id`，复跑完整 `check_fn`。
    pub(crate) fn run_monomorphization(
        &mut self,
        mod_table: &[(usize, String, ModuleScope, &Program)],
        next_expr_id: &mut usize,
    ) {
        let mut by_mod: HashMap<usize, (&str, &ModuleScope, &Program)> = HashMap::new();
        for (mid, file, scope, prog) in mod_table {
            by_mod.insert(*mid, (file.as_str(), scope, *prog));
        }

        let mut queue = std::mem::take(&mut self.mono_queue);
        while let Some(task) = queue.pop_front() {
            let Some(gdef) = self.info.generic_fns.get(&task.template_key).cloned() else {
                continue;
            };
            let Some(&(mfile, mscope, mprog)) = by_mod.get(&gdef.mod_id) else {
                continue;
            };
            let Some(Item::Fn(orig_fn)) = mprog.items.get(gdef.item_idx) else {
                continue;
            };

            let mut tp_subst = HashMap::new();
            let mut assoc_subst = HashMap::new();
            for (tp, cty) in gdef.type_params.iter().zip(task.type_args.iter()) {
                tp_subst.insert(tp.name.clone(), cty.clone());
                if let Some(td) = self.info.traits.get(&tp.bound_trait) {
                    for aname in &td.assoc_types {
                        if let Some(aty) =
                            self.lookup_trait_assoc_ty(&tp.bound_trait, cty, aname)
                        {
                            assoc_subst.insert((tp.name.clone(), aname.clone()), aty);
                        }
                    }
                }
            }

            let concrete_params: Vec<Ty> = gdef
                .param_tys
                .iter()
                .map(|p| subst_ty(p, None, None, &tp_subst, &assoc_subst))
                .collect();
            let concrete_ret = subst_ty(&gdef.ret_ty, None, None, &tp_subst, &assoc_subst);

            let mut cloned_fn = orig_fn.clone();
            cloned_fn.name = task.mono_key.clone();
            cloned_fn.type_params.clear();
            let mut id_map = HashMap::new();
            renumber_fn_decl_ids(&mut cloned_fn, next_expr_id, &mut id_map);

            let mut pinned_traits = HashMap::new();
            for (old_id, new_id) in id_map {
                if let Some(ResolvedMethodTarget::GenericTraitMethod { trait_key, .. }) =
                    self.info.resolved_methods.get(&old_id)
                {
                    pinned_traits.insert(new_id, trait_key.clone());
                }
            }

            // 预写入具象签名以便递归检查自身和体检查直接查表
            self.info.fn_sigs.insert(
                task.mono_key.clone(),
                (
                    concrete_params.clone(),
                    concrete_ret.clone(),
                    gdef.effects.clone(),
                ),
            );
            self.info
                .fn_reads
                .insert(task.mono_key.clone(), gdef.reads.clone());

            self.switch_module(mfile, mscope.clone());
            self.current_type_subst = tp_subst;
            self.current_assoc_subst = assoc_subst;
            self.current_mono_pinned_traits = pinned_traits;
            self.current_mono_depth = task.depth;
            for (p, pt) in cloned_fn.params.iter().zip(concrete_params.iter()) {
                self.validate_hot_containers_in_ty(pt, p.span);
            }
            self.validate_hot_containers_in_ty(&concrete_ret, cloned_fn.span);
            self.check_fn_with_explicit_sig(
                &cloned_fn,
                &task.mono_key,
                &concrete_params,
                &concrete_ret,
                &gdef.reads,
                &gdef.effects,
            );
            self.current_type_subst.clear();
            self.current_assoc_subst.clear();
            self.current_mono_pinned_traits.clear();
            self.current_mono_depth = 0;

            self.info.mono_fn_decls.push(MonoFnDecl {
                mono_key: task.mono_key,
                template_key: task.template_key,
                mod_id: gdef.mod_id,
                key_prefix: gdef.key_prefix,
                file: gdef.file,
                module_kind: gdef.module_kind,
                decl: cloned_fn,
                param_tys: concrete_params,
                ret_ty: concrete_ret,
                reads: gdef.reads,
                effects: gdef.effects,
            });

            // 合并本轮单态化体内新发现的嵌套泛型调用
            while let Some(sub) = self.mono_queue.pop_front() {
                queue.push_back(sub);
            }
        }
    }

    // ==================== 双层惰性 `Iterator` 检查与 `W_UNUSED_ITERATOR` ====================

    /// 递归登记所有用到的拥有型迭代器以便 `mir_iter` 生成确定性 `__iter_next_*`。
    pub(crate) fn register_owned_iter_recursive(&mut self, pipe: &IterPipeKind) {
        if pipe.is_borrowed() {
            return;
        }
        match pipe {
            IterPipeKind::UserOwned { .. } => {}
            IterPipeKind::Range { .. } => {
                self.info
                    .owned_iter_types
                    .insert(pipe.canon_key(), pipe.clone());
            }
            IterPipeKind::Take { inner }
            | IterPipeKind::Skip { inner }
            | IterPipeKind::StepBy { inner }
            | IterPipeKind::Filter { inner, .. }
            | IterPipeKind::Map { inner, .. } => {
                self.register_owned_iter_recursive(inner);
                self.info
                    .owned_iter_types
                    .insert(pipe.canon_key(), pipe.clone());
            }
            IterPipeKind::Chain { first, second, .. } => {
                self.register_owned_iter_recursive(first);
                self.register_owned_iter_recursive(second);
                self.info
                    .owned_iter_types
                    .insert(pipe.canon_key(), pipe.clone());
            }
            IterPipeKind::ArrayRef { .. }
            | IterPipeKind::SliceRef { .. }
            | IterPipeKind::RingBufRef { .. }
            | IterPipeKind::HotListRef { .. } => {}
        }
    }

    /// 发射 `W_UNUSED_ITERATOR` 告警（对被丢弃的惰性迭代器表达式）。
    pub(crate) fn warn_if_unused_iterator(&mut self, ty: &Ty, span: Span) {
        let is_iter = matches!(ty, Ty::Iter(_)) || self.type_implements_trait("Iterator", ty);
        if is_iter {
            self.diags.push(
                Diagnostic::warning_key(
                    "W_UNUSED_ITERATOR",
                    "W_UNUSED_ITERATOR.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(ty))
                .with_hint_key("W_UNUSED_ITERATOR.hint"),
            );
        }
    }

    /// 检查 `(start..end).iter()` / `(start..=end).iter()`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_range_iter_entry(
        &mut self,
        expr_id: usize,
        start: &Expr,
        end: &Expr,
        inclusive: bool,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        if !args.is_empty() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", "Range.iter")
                    .with_arg("expected", "0")
                    .with_arg("found", args.len().to_string()),
            );
        }
        let sty_opt = if Self::is_contextual_int_expr(start) && !Self::is_contextual_int_expr(end)
        {
            let e_opt = self.check_expr(end, env, ctx, None).map(|(t, _)| t);
            let exp_s = e_opt.as_ref().map(Ty::strip_refinement);
            let s_opt = self
                .check_expr(start, env, ctx, exp_s.as_ref())
                .map(|(t, _)| t);
            (s_opt, e_opt)
        } else {
            let s_opt = self.check_expr(start, env, ctx, None).map(|(t, _)| t);
            let exp_e = s_opt.as_ref().map(Ty::strip_refinement);
            let e_opt = self
                .check_expr(end, env, ctx, exp_e.as_ref())
                .map(|(t, _)| t);
            (s_opt, e_opt)
        };
        let (Some(sty), Some(ety)) = sty_opt else {
            return None;
        };
        let sb = sty.strip_refinement();
        let eb = ety.strip_refinement();
        let Ty::Int { width, .. } = sb else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TYPE_MISMATCH",
                    "E_TYPE_MISMATCH.assign.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", "range iterator")
                .with_arg("expected", "integer bounds")
                .with_arg("found", self.fmt_ty(&sty)),
            );
            return None;
        };
        if sb != eb {
            self.diags.push(
                Diagnostic::error_key(
                    "E_TYPE_MISMATCH",
                    "E_TYPE_MISMATCH.assign.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", "range iterator")
                .with_arg("expected", self.fmt_ty(&sb))
                .with_arg("found", self.fmt_ty(&eb)),
            );
            return None;
        }
        let pipe = IterPipeKind::Range { width, inclusive };
        self.register_owned_iter_recursive(&pipe);
        self.info.resolved_methods.insert(
            expr_id,
            ResolvedMethodTarget::IterOp {
                op: IterMethodOp::EnterRange,
                pipe: pipe.clone(),
            },
        );
        Some((Ty::Iter(Box::new(pipe)), vec![]))
    }

    /// 将接收者类型提取为 `IterPipeKind`（支持内置 `Ty::Iter` 以及实现了 `Iterator` 的用户结构体）。
    pub(crate) fn extract_iter_pipe(&self, rty: &Ty) -> Option<IterPipeKind> {
        let base = rty.strip_refinement();
        if let Ty::Iter(p) = base {
            return Some(*p);
        }
        if self.type_implements_trait("Iterator", &base) {
            if let Some(item) = self.lookup_trait_assoc_ty("Iterator", &base, "Item") {
                return Some(IterPipeKind::UserOwned {
                    ty: Box::new(base),
                    item: Box::new(item),
                });
            }
        }
        None
    }

    /// 检查回调函数实参（必须是纯同步无泛型顶层函数名 `fn` 或 `alias::fn`，违者报 `E_ITER_CALLBACK_EFFECT`）。
    fn resolve_iter_callback_fn(
        &mut self,
        arg: &Expr,
        expected_params: &[Ty],
        method: &str,
        ctx: &CheckCtx<'_>,
    ) -> Option<(String, Ty)> {
        let segs: Vec<String> = match &arg.kind {
            ExprKind::Ident(n) => vec![n.clone()],
            ExprKind::PathValue { path, type_args } if type_args.is_empty() => path.clone(),
            _ => {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ITER_CALLBACK_EFFECT",
                        "E_ITER_CALLBACK_EFFECT.msg",
                        &self.file,
                        arg.span,
                    )
                    .with_arg("callee", format!("<expr in .{method}(...)>")),
                );
                return None;
            }
        };
        let disp = segs.join("::");
        let before = self.diags.len();
        let Some((fn_key, SymKind::Fn)) = self.resolve_symbol_head(&segs, arg.span) else {
            if self.diags.len() == before {
                self.diags.push(
                    Diagnostic::error_key("E_UNKNOWN_FN", "E_UNKNOWN_FN.msg", &self.file, arg.span)
                        .with_arg("name", &disp),
                );
            }
            return None;
        };
        if ctx.in_const_ctx && !self.info.const_fns.contains(&fn_key) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_CALL_NON_CONST",
                    "E_CONST_CALL_NON_CONST.msg",
                    &self.file,
                    arg.span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", &disp),
            );
            return None;
        }
        let is_async = self.info.fn_async.contains(&fn_key);
        let reads_non_empty = self
            .info
            .fn_reads
            .get(&fn_key)
            .is_some_and(|r| !r.is_empty());
        let (ptys, rty, effs) = self.info.fn_sigs.get(&fn_key).cloned()?;
        if is_async || !effs.is_empty() || reads_non_empty {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ITER_CALLBACK_EFFECT",
                    "E_ITER_CALLBACK_EFFECT.msg",
                    &self.file,
                    arg.span,
                )
                .with_arg("callee", &disp),
            );
            return None;
        }
        if ptys.len() != expected_params.len() {
            self.diags.push(
                Diagnostic::error_key("E_TYPE_MISMATCH", "E_TYPE_MISMATCH.assign.msg", &self.file, arg.span)
                    .with_arg("context", format!(".{method}(...) callback `{disp}`"))
                    .with_arg("expected", format!("{} param(s)", expected_params.len()))
                    .with_arg("found", format!("{} param(s)", ptys.len())),
            );
            return None;
        }
        for (idx, (got, exp)) in ptys.iter().zip(expected_params.iter()).enumerate() {
            // 允许回调接收基底类型（如 `I64` 接收 `I64<1..=10>` 元素）
            if got != exp && got != &exp.strip_refinement() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        arg.span,
                    )
                    .with_arg("context", format!(".{method}(...) callback param #{}", idx + 1))
                    .with_arg("expected", self.fmt_ty(exp))
                    .with_arg("found", self.fmt_ty(got)),
                );
                return None;
            }
        }
        self.info
            .resolved_paths
            .insert(arg.id, ResolvedPathTarget::FnCall(fn_key.clone()));
        Some((fn_key, rty))
    }

    /// 检查惰性迭代器 6 组合子与 8 终端消费者方法调用。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_iter_method_call(
        &mut self,
        expr_id: usize,
        rty: &Ty,
        r_roots: SliceRoots,
        method: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        args_ctx: &CheckCtx<'_>,
    ) -> Option<(Ty, SliceRoots)> {
        let pipe = self.extract_iter_pipe(rty)?;
        let item_ty = pipe.item_ty();
        let u64_ty = Ty::u64();

        match method {
            "take" | "skip" | "step_by" => {
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", format!("Iterator.{method}"))
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                if let Some((aty, _)) = self.check_expr(&args[0], env, args_ctx, Some(&u64_ty)) {
                    self.check_assignable(&u64_ty, &aty, &args[0], args[0].span, method);
                }
                if method == "step_by" {
                    if let ExprKind::IntLit { raw: 0, .. } = args[0].kind {
                        self.diags.push(Diagnostic::error_key(
                            "E_ITER_ZERO_STEP",
                            "E_ITER_ZERO_STEP.msg",
                            &self.file,
                            args[0].span,
                        ));
                    }
                }
                let new_pipe = match method {
                    "take" => IterPipeKind::Take {
                        inner: Box::new(pipe),
                    },
                    "skip" => IterPipeKind::Skip {
                        inner: Box::new(pipe),
                    },
                    _ => IterPipeKind::StepBy {
                        inner: Box::new(pipe),
                    },
                };
                if new_pipe.depth() > MAX_ITER_CHAIN_DEPTH {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ITER_CHAIN_TOO_DEEP",
                            "E_ITER_CHAIN_TOO_DEEP.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("max", MAX_ITER_CHAIN_DEPTH.to_string()),
                    );
                    return None;
                }
                self.register_owned_iter_recursive(&new_pipe);
                let op = match method {
                    "take" => IterMethodOp::Take,
                    "skip" => IterMethodOp::Skip,
                    _ => IterMethodOp::StepBy,
                };
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op,
                        pipe: new_pipe.clone(),
                    },
                );
                let out_roots = if new_pipe.is_borrowed() {
                    r_roots
                } else {
                    vec![]
                };
                Some((Ty::Iter(Box::new(new_pipe)), out_roots))
            }
            "filter" => {
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.filter")
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (pred_fn, pred_ret) =
                    self.resolve_iter_callback_fn(&args[0], std::slice::from_ref(&item_ty), "filter", args_ctx)?;
                if pred_ret != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[0].span,
                        )
                        .with_arg("context", ".filter(...) callback return")
                        .with_arg("expected", "Bool")
                        .with_arg("found", self.fmt_ty(&pred_ret)),
                    );
                    return None;
                }
                let new_pipe = IterPipeKind::Filter {
                    inner: Box::new(pipe),
                    pred_fn: pred_fn.clone(),
                };
                if new_pipe.depth() > MAX_ITER_CHAIN_DEPTH {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ITER_CHAIN_TOO_DEEP",
                            "E_ITER_CHAIN_TOO_DEEP.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("max", MAX_ITER_CHAIN_DEPTH.to_string()),
                    );
                    return None;
                }
                self.register_owned_iter_recursive(&new_pipe);
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Filter(pred_fn),
                        pipe: new_pipe.clone(),
                    },
                );
                let out_roots = if new_pipe.is_borrowed() {
                    r_roots
                } else {
                    vec![]
                };
                Some((Ty::Iter(Box::new(new_pipe)), out_roots))
            }
            "map" => {
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.map")
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (map_fn, out_ty) =
                    self.resolve_iter_callback_fn(&args[0], std::slice::from_ref(&item_ty), "map", args_ctx)?;
                self.check_no_view_escape(&out_ty, args[0].span);
                let new_pipe = IterPipeKind::Map {
                    inner: Box::new(pipe),
                    map_fn: map_fn.clone(),
                    out_ty: Box::new(out_ty),
                };
                if new_pipe.depth() > MAX_ITER_CHAIN_DEPTH {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ITER_CHAIN_TOO_DEEP",
                            "E_ITER_CHAIN_TOO_DEEP.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("max", MAX_ITER_CHAIN_DEPTH.to_string()),
                    );
                    return None;
                }
                self.register_owned_iter_recursive(&new_pipe);
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Map(map_fn),
                        pipe: new_pipe.clone(),
                    },
                );
                let out_roots = if new_pipe.is_borrowed() {
                    r_roots
                } else {
                    vec![]
                };
                Some((Ty::Iter(Box::new(new_pipe)), out_roots))
            }
            "chain" => {
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.chain")
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (other_ty, other_roots) = self.check_expr(&args[0], env, args_ctx, None)?;
                let Some(other_pipe) = self.extract_iter_pipe(&other_ty) else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[0].span,
                        )
                        .with_arg("context", ".chain(...)")
                        .with_arg("expected", "Iterator")
                        .with_arg("found", self.fmt_ty(&other_ty)),
                    );
                    return None;
                };
                let b1 = item_ty.strip_refinement();
                let b2 = other_pipe.item_ty().strip_refinement();
                if b1 != b2 {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[0].span,
                        )
                        .with_arg("context", ".chain(...) item type")
                        .with_arg("expected", self.fmt_ty(&b1))
                        .with_arg("found", self.fmt_ty(&b2)),
                    );
                    return None;
                }
                let new_pipe = IterPipeKind::Chain {
                    first: Box::new(pipe),
                    second: Box::new(other_pipe),
                    elem: Box::new(b1),
                };
                if new_pipe.depth() > MAX_ITER_CHAIN_DEPTH {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ITER_CHAIN_TOO_DEEP",
                            "E_ITER_CHAIN_TOO_DEEP.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("max", MAX_ITER_CHAIN_DEPTH.to_string()),
                    );
                    return None;
                }
                self.register_owned_iter_recursive(&new_pipe);
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Chain,
                        pipe: new_pipe.clone(),
                    },
                );
                let mut merged_roots = r_roots;
                merged_roots.extend(other_roots);
                let out_roots = if new_pipe.is_borrowed() {
                    merged_roots
                } else {
                    vec![]
                };
                Some((Ty::Iter(Box::new(new_pipe)), out_roots))
            }
            "next" => {
                if !args.is_empty() {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.next")
                            .with_arg("expected", "0")
                            .with_arg("found", args.len().to_string()),
                    );
                }
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Next,
                        pipe,
                    },
                );
                Some((Ty::Option(Box::new(item_ty)), vec![]))
            }
            "count" => {
                if !args.is_empty() {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.count")
                            .with_arg("expected", "0")
                            .with_arg("found", args.len().to_string()),
                    );
                }
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Count,
                        pipe,
                    },
                );
                Some((Ty::u64(), vec![]))
            }
            "sum" => {
                if !args.is_empty() {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.sum")
                            .with_arg("expected", "0")
                            .with_arg("found", args.len().to_string()),
                    );
                }
                let base_item = item_ty.strip_refinement();
                if !matches!(
                    base_item,
                    Ty::Int { .. } | Ty::Fixed { .. } | Ty::Bps { .. }
                ) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("context", "Iterator.sum")
                        .with_arg("expected", "integer / Fixed / Bps item type")
                        .with_arg("found", self.fmt_ty(&item_ty)),
                    );
                    return None;
                }
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Sum,
                        pipe,
                    },
                );
                Some((base_item, vec![]))
            }
            "any" | "all" | "find" => {
                if args.len() != 1 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", format!("Iterator.{method}"))
                            .with_arg("expected", "1")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (pred_fn, pred_ret) =
                    self.resolve_iter_callback_fn(&args[0], std::slice::from_ref(&item_ty), method, args_ctx)?;
                if pred_ret != Ty::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[0].span,
                        )
                        .with_arg("context", format!(".{method}(...) callback return"))
                        .with_arg("expected", "Bool")
                        .with_arg("found", self.fmt_ty(&pred_ret)),
                    );
                    return None;
                }
                let (op, ret_ty) = match method {
                    "any" => (IterMethodOp::Any(pred_fn), Ty::Bool),
                    "all" => (IterMethodOp::All(pred_fn), Ty::Bool),
                    _ => (IterMethodOp::Find(pred_fn), Ty::Option(Box::new(item_ty))),
                };
                self.info
                    .resolved_methods
                    .insert(expr_id, ResolvedMethodTarget::IterOp { op, pipe });
                Some((ret_ty, vec![]))
            }
            "fold" => {
                if args.len() != 2 {
                    self.diags.push(
                        Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                            .with_arg("callee", "Iterator.fold")
                            .with_arg("expected", "2")
                            .with_arg("found", args.len().to_string()),
                    );
                    return None;
                }
                let (init_ty, _) = self.check_expr(&args[0], env, args_ctx, None)?;
                let acc_ty = init_ty.strip_refinement();
                let (fold_fn, fold_ret) =
                    self.resolve_iter_callback_fn(&args[1], &[acc_ty.clone(), item_ty], "fold", args_ctx)?;
                if fold_ret.strip_refinement() != acc_ty {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.assign.msg",
                            &self.file,
                            args[1].span,
                        )
                        .with_arg("context", ".fold(...) callback return")
                        .with_arg("expected", self.fmt_ty(&acc_ty))
                        .with_arg("found", self.fmt_ty(&fold_ret)),
                    );
                    return None;
                }
                self.info.resolved_methods.insert(
                    expr_id,
                    ResolvedMethodTarget::IterOp {
                        op: IterMethodOp::Fold(fold_fn),
                        pipe,
                    },
                );
                Some((acc_ty, vec![]))
            }
            _ => None,
        }
    }
}

// ==================== 单态化 AST 重编号工具 ====================

/// 递归重编号克隆后的 `FnDecl` 内全部 `Expr.id` 与 `Stmt::Match.id`，并记录 `old_id -> new_id` 映射。
pub fn renumber_fn_decl_ids(
    f: &mut FnDecl,
    next_id: &mut usize,
    id_map: &mut HashMap<usize, usize>,
) {
    for r in &mut f.requires {
        renumber_expr_ids(r, next_id, id_map);
    }
    for e in &mut f.ensures {
        renumber_expr_ids(e, next_id, id_map);
    }
    for s in &mut f.body {
        renumber_stmt_ids(s, next_id, id_map);
    }
}

fn renumber_block_ids(b: &mut Block, next_id: &mut usize, id_map: &mut HashMap<usize, usize>) {
    for s in &mut b.stmts {
        renumber_stmt_ids(s, next_id, id_map);
    }
    if let Some(ref mut t) = b.tail {
        renumber_expr_ids(t, next_id, id_map);
    }
}

fn renumber_if_ids(node: &mut IfNode, next_id: &mut usize, id_map: &mut HashMap<usize, usize>) {
    renumber_expr_ids(&mut node.cond, next_id, id_map);
    renumber_block_ids(&mut node.then_block, next_id, id_map);
    if let Some(eb) = node.else_branch.as_deref_mut() {
        match eb {
            ElseBranch::Block(b) => renumber_block_ids(b, next_id, id_map),
            ElseBranch::ElseIf(inner) => renumber_if_ids(inner, next_id, id_map),
        }
    }
}

fn renumber_stmt_ids(s: &mut Stmt, next_id: &mut usize, id_map: &mut HashMap<usize, usize>) {
    match s {
        Stmt::Let { value, .. } | Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
            renumber_expr_ids(value, next_id, id_map);
        }
        Stmt::Assign { target, value, .. } => {
            renumber_expr_ids(target, next_id, id_map);
            renumber_expr_ids(value, next_id, id_map);
        }
        Stmt::If(node) => renumber_if_ids(node, next_id, id_map),
        Stmt::Match {
            id,
            scrutinee,
            arms,
            ..
        } => {
            let old = *id;
            *id = *next_id;
            *next_id += 1;
            id_map.insert(old, *id);
            renumber_expr_ids(scrutinee, next_id, id_map);
            for a in arms {
                renumber_expr_ids(&mut a.body, next_id, id_map);
            }
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            renumber_expr_ids(start, next_id, id_map);
            renumber_expr_ids(end, next_id, id_map);
            renumber_block_ids(body, next_id, id_map);
        }
        Stmt::ForIter { iter, body, .. } => {
            renumber_expr_ids(iter, next_id, id_map);
            renumber_block_ids(body, next_id, id_map);
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => {}
    }
}

fn renumber_expr_ids(e: &mut Expr, next_id: &mut usize, id_map: &mut HashMap<usize, usize>) {
    let old = e.id;
    e.id = *next_id;
    *next_id += 1;
    id_map.insert(old, e.id);
    match &mut e.kind {
        ExprKind::FieldAccess { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Try { expr: base } => renumber_expr_ids(base, next_id, id_map),
        ExprKind::MethodCall { receiver, args, .. } => {
            renumber_expr_ids(receiver, next_id, id_map);
            for a in args {
                renumber_expr_ids(a, next_id, id_map);
            }
        }
        ExprKind::Index { base, index } => {
            renumber_expr_ids(base, next_id, id_map);
            renumber_expr_ids(index, next_id, id_map);
        }
        ExprKind::FnCall { args, .. }
        | ExprKind::PathCall { args, .. }
        | ExprKind::EmbedBytes { args }
        | ExprKind::EmbedStr { args }
        | ExprKind::Format { args } => {
            for a in args {
                renumber_expr_ids(a, next_id, id_map);
            }
        }
        ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
            for (_, fe, _) in fields {
                renumber_expr_ids(fe, next_id, id_map);
            }
        }
        ExprKind::ArrayLit { elems } => {
            for el in elems {
                renumber_expr_ids(el, next_id, id_map);
            }
        }
        ExprKind::ArrayRepeat { init, .. } => renumber_expr_ids(init, next_id, id_map),
        ExprKind::Range { start, end, .. } => {
            renumber_expr_ids(start, next_id, id_map);
            renumber_expr_ids(end, next_id, id_map);
        }
        ExprKind::Binary { left, right, .. } => {
            renumber_expr_ids(left, next_id, id_map);
            renumber_expr_ids(right, next_id, id_map);
        }
        ExprKind::If(node) => renumber_if_ids(node, next_id, id_map),
        ExprKind::Match { scrutinee, arms } => {
            renumber_expr_ids(scrutinee, next_id, id_map);
            for a in arms {
                renumber_expr_ids(&mut a.body, next_id, id_map);
            }
        }
        ExprKind::Block(b) => renumber_block_ids(b, next_id, id_map),
        ExprKind::Await { call } => renumber_expr_ids(call, next_id, id_map),
        ExprKind::With(w) => {
            for m in &mut w.methods {
                for s in &mut m.body {
                    renumber_stmt_ids(s, next_id, id_map);
                }
            }
            renumber_block_ids(&mut w.body, next_id, id_map);
        }
        ExprKind::UnitLit
        | ExprKind::IntLit { .. }
        | ExprKind::DecLit { .. }
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::Ident(_)
        | ExprKind::SelfVal
        | ExprKind::StateField { .. }
        | ExprKind::EventField { .. }
        | ExprKind::PathValue { .. } => {}
    }
}

/// 扫描整个程序树中现存最大 `Expr.id` / `Match.id`，用于给单态化克隆节点分配安全起始基址。
pub fn max_ast_id_in_program(prog: &Program) -> usize {
    let mut max_id = 0usize;
    for item in &prog.items {
        match item {
            Item::Fn(f) => {
                for r in &f.requires {
                    scan_max_expr_id(r, &mut max_id);
                }
                for e in &f.ensures {
                    scan_max_expr_id(e, &mut max_id);
                }
                for s in &f.body {
                    scan_max_stmt_id(s, &mut max_id);
                }
            }
            Item::Impl(im) => {
                for m in &im.methods {
                    for r in &m.requires {
                        scan_max_expr_id(r, &mut max_id);
                    }
                    for e in &m.ensures {
                        scan_max_expr_id(e, &mut max_id);
                    }
                    for s in &m.body {
                        scan_max_stmt_id(s, &mut max_id);
                    }
                }
            }
            Item::Const(c) => scan_max_expr_id(&c.value, &mut max_id),
            Item::StateMachine(sm) => {
                for rule in &sm.rules {
                    if let TransitionRule::On {
                        guard, field_inits, ..
                    } = rule
                    {
                        if let Some(g) = guard {
                            scan_max_expr_id(g, &mut max_id);
                        }
                        for (_, e, _) in field_inits {
                            scan_max_expr_id(e, &mut max_id);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    max_id
}

fn scan_max_block_id(b: &Block, max_id: &mut usize) {
    for s in &b.stmts {
        scan_max_stmt_id(s, max_id);
    }
    if let Some(ref t) = b.tail {
        scan_max_expr_id(t, max_id);
    }
}

fn scan_max_if_id(node: &IfNode, max_id: &mut usize) {
    scan_max_expr_id(&node.cond, max_id);
    scan_max_block_id(&node.then_block, max_id);
    if let Some(eb) = node.else_branch.as_deref() {
        match eb {
            ElseBranch::Block(b) => scan_max_block_id(b, max_id),
            ElseBranch::ElseIf(inner) => scan_max_if_id(inner, max_id),
        }
    }
}

fn scan_max_stmt_id(s: &Stmt, max_id: &mut usize) {
    match s {
        Stmt::Let { value, .. } | Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
            scan_max_expr_id(value, max_id);
        }
        Stmt::Assign { target, value, .. } => {
            scan_max_expr_id(target, max_id);
            scan_max_expr_id(value, max_id);
        }
        Stmt::If(node) => scan_max_if_id(node, max_id),
        Stmt::Match {
            id,
            scrutinee,
            arms,
            ..
        } => {
            *max_id = (*max_id).max(*id);
            scan_max_expr_id(scrutinee, max_id);
            for a in arms {
                scan_max_expr_id(&a.body, max_id);
            }
        }
        Stmt::ForRange {
            start, end, body, ..
        } => {
            scan_max_expr_id(start, max_id);
            scan_max_expr_id(end, max_id);
            scan_max_block_id(body, max_id);
        }
        Stmt::ForIter { iter, body, .. } => {
            scan_max_expr_id(iter, max_id);
            scan_max_block_id(body, max_id);
        }
        Stmt::Break { .. } | Stmt::Continue { .. } => {}
    }
}

fn scan_max_expr_id(e: &Expr, max_id: &mut usize) {
    *max_id = (*max_id).max(e.id);
    match &e.kind {
        ExprKind::FieldAccess { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Try { expr: base } => scan_max_expr_id(base, max_id),
        ExprKind::MethodCall { receiver, args, .. } => {
            scan_max_expr_id(receiver, max_id);
            for a in args {
                scan_max_expr_id(a, max_id);
            }
        }
        ExprKind::Index { base, index } => {
            scan_max_expr_id(base, max_id);
            scan_max_expr_id(index, max_id);
        }
        ExprKind::FnCall { args, .. }
        | ExprKind::PathCall { args, .. }
        | ExprKind::EmbedBytes { args }
        | ExprKind::EmbedStr { args }
        | ExprKind::Format { args } => {
            for a in args {
                scan_max_expr_id(a, max_id);
            }
        }
        ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
            for (_, fe, _) in fields {
                scan_max_expr_id(fe, max_id);
            }
        }
        ExprKind::ArrayLit { elems } => {
            for el in elems {
                scan_max_expr_id(el, max_id);
            }
        }
        ExprKind::ArrayRepeat { init, .. } => scan_max_expr_id(init, max_id),
        ExprKind::Range { start, end, .. } => {
            scan_max_expr_id(start, max_id);
            scan_max_expr_id(end, max_id);
        }
        ExprKind::Binary { left, right, .. } => {
            scan_max_expr_id(left, max_id);
            scan_max_expr_id(right, max_id);
        }
        ExprKind::If(node) => scan_max_if_id(node, max_id),
        ExprKind::Match { scrutinee, arms } => {
            scan_max_expr_id(scrutinee, max_id);
            for a in arms {
                scan_max_expr_id(&a.body, max_id);
            }
        }
        ExprKind::Block(b) => scan_max_block_id(b, max_id),
        ExprKind::Await { call } => scan_max_expr_id(call, max_id),
        ExprKind::With(w) => {
            for m in &w.methods {
                for s in &m.body {
                    scan_max_stmt_id(s, max_id);
                }
            }
            scan_max_block_id(&w.body, max_id);
        }
        ExprKind::UnitLit
        | ExprKind::IntLit { .. }
        | ExprKind::DecLit { .. }
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::Ident(_)
        | ExprKind::SelfVal
        | ExprKind::StateField { .. }
        | ExprKind::EventField { .. }
        | ExprKind::PathValue { .. } => {}
    }
}
