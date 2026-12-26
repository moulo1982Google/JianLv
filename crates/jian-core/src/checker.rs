//! 简律 (Jian) Step 1B 静态类型、精化、定点量纲、冷热隔离、模式匹配、非逃逸视图与 Move 检查器。

use crate::ast::*;
use crate::checker_pat::{
    bindings_signature, collect_outer_slice_rebind_sources_in_block,
    collect_read_var_ids_in_assign_target_indices, collect_read_var_ids_in_block,
    collect_read_var_ids_in_expr, collect_read_var_ids_in_if_branches,
    collect_read_var_ids_in_match_arms, collect_read_var_ids_in_stmts_and_tail, is_useful,
    witness_missing, NormPat,
};
use crate::checker_scope::{
    is_forbidden_hotfix_effect_name, merge_move_maps, ItemMeta, ModuleScope, MoveState, SymKind,
    ViewKind,
};
use crate::checker_trait::{
    max_ast_id_in_program, register_builtin_trait_meta, register_builtin_traits, PendingMonoTask,
};
use crate::const_eval::{host_val_to_i128, DagModInput};
use crate::diag::{Diagnostic, Span};
use crate::embed;
use crate::types::{
    fold_signed_u128, parse_fixed_scaled_i64, EnumDef, EnumVariantDef, EnumVariantDefKind,
    FixedLitError, FoldedConst, GenericFnParamDef, IntWidth, IterMethodOp, IterPipeKind,
    OwnershipKind, ResolvedMethodTarget, ResolvedPathTarget, StateBlockDef, StateMachineDef,
    StructDef, Ty, TypeInfo, UnitDef, MAX_CONTAINER_CAP, MAX_ENUM_VARIANTS, MAX_FIELDS_PER_RECORD,
    MAX_FIXED_SCALE, MAX_FIXED_STR_CAP, MAX_STACK_TYPE_BYTES,
};
use jian_vm::vm::HostVal;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

pub fn check_program(file: &str, prog: &Program) -> Vec<Diagnostic> {
    check_program_with_info(file, prog).0
}

pub fn new_builtin_type_info() -> TypeInfo {
    let mut info = TypeInfo::default();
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
    let mut console_methods = HashMap::new();
    console_methods.insert("println".to_string(), (vec![Ty::Str], Ty::i64()));
    console_methods.insert("print".to_string(), (vec![Ty::Str], Ty::i64()));
    info.effect_sigs
        .insert("Console".to_string(), console_methods);
    register_builtin_traits(&mut info);
    info
}

pub fn check_program_with_info(file: &str, prog: &Program) -> (Vec<Diagnostic>, TypeInfo) {
    let base_dir = embed::infer_single_file_base_dir(file);
    check_program_with_info_and_base_dir(file, prog, base_dir.as_deref())
}

pub fn check_program_with_info_and_base_dir(
    file: &str,
    prog: &Program,
    base_dir: Option<&Path>,
) -> (Vec<Diagnostic>, TypeInfo) {
    let mut info = new_builtin_type_info();
    let mut scope = ModuleScope {
        is_multi_module: false,
        pkg_id: 0,
        mod_id: 0,
        module_kind: prog.module_kind,
        key_prefix: String::new(),
        ..ModuleScope::default()
    };
    for (suf, uname) in [("px", "Price"), ("qty", "Qty"), ("nt", "Notional")] {
        scope
            .active_unit_suffixes
            .insert(suf.to_string(), uname.to_string());
    }
    scope.item_meta.insert(
        "Console".to_string(),
        ItemMeta {
            canonical_key: "Console".to_string(),
            def_name: "Console".to_string(),
            kind: SymKind::Effect,
            pkg_id: 0,
            mod_id: 0,
            vis: Visibility::Pub,
            forbidden_in_hotfix: false,
            canonical_effect_id: Some("Console".to_string()),
        },
    );

    register_builtin_trait_meta(&mut scope.item_meta);

    let mut import_diags = Vec::new();
    for imp in &prog.imports {
        if crate::std_host::is_std_host_import(imp) {
            crate::std_host::apply_std_host_import(
                imp,
                &mut scope,
                &mut info,
                None,
                file,
                &mut import_diags,
            );
        } else if crate::std_hot::is_std_hot_import(imp) {
            crate::std_hot::apply_std_hot_import(
                imp,
                &mut scope,
                &mut info,
                None,
                file,
                &mut import_diags,
            );
        }
    }

    let mut c = Checker::new(file, info, scope);
    c.base_dir = base_dir.map(Path::to_path_buf);
    c.diags.extend(import_diags);
    c.collect_module_type_names(prog);
    let dag_scope = c.scope.clone();
    let dag_base = c.base_dir.clone();
    let dag_mods = [DagModInput {
        mod_id: 0,
        file: file.to_string(),
        scope: dag_scope,
        base_dir: dag_base,
        program: prog,
    }];
    c.run_unified_const_dag(&dag_mods);
    c.collect_module_trait_sigs(prog);
    c.collect_module_sigs(0, prog);
    c.collect_module_derives(0, prog);
    c.collect_module_impls(0, prog);
    c.validate_module_types_post_sigs(prog);
    c.check_module_bodies(prog);
    let mut next_expr_id = max_ast_id_in_program(prog) + 1;
    let scope_snap = c.scope.clone();
    let mod_table = [(0usize, file.to_string(), scope_snap, prog)];
    c.run_monomorphization(&mod_table, &mut next_expr_id);
    (c.diags, c.info)
}

/// 非逃逸视图底层根绑定：`var_id`（唯一绑定号，0 保留给临时值）、变量名、声明作用域深度。
pub(crate) type SliceRoot = (usize, String, usize);
pub(crate) type SliceRoots = Vec<SliceRoot>;
type ExprCheckRes = Option<(Ty, SliceRoots)>;
type PlaceInspectRes = Option<(Ty, Option<ViewKind>, Option<(usize, String)>)>;

#[derive(Clone, Debug)]
pub(crate) struct VarEntry {
    pub(crate) var_id: usize,
    pub(crate) ty: Ty,
    pub(crate) mutable: bool,
    pub(crate) is_borrowed_self: bool,
    pub(crate) scope_depth: usize,
    /// 若该变量携带 `Slice<T>`、`Option<Slice<T>>` 或 `StateView<S>`，记录其底层根变量及声明作用域深度。
    pub(crate) slice_roots: SliceRoots,
}

#[derive(Clone)]
pub(crate) struct CheckCtx<'a> {
    pub(crate) fn_name: String,
    pub(crate) ret_ty: Ty,
    pub(crate) allowed_effects: HashSet<String>,
    pub(crate) allowed_reads: HashSet<String>,
    pub(crate) in_pure_predicate: bool,
    pub(crate) in_contract: bool,
    pub(crate) in_sm_guard: bool,
    pub(crate) in_const_ctx: bool,
    pub(crate) is_async_fn: bool,
    pub(crate) in_slice_for_loop: bool,
    pub(crate) has_temp_view_in_expr: bool,
    pub(crate) direct_await_expr_id: Option<usize>,
    pub(crate) ensures_param_vids: Vec<(usize, String)>,
    pub(crate) loop_depth: usize,
    pub(crate) scope_depth: usize,
    /// 外层块、后续同级子表达式或包围 `for` 循环体内后续可能读取的变量 `VarId` 集合。
    pub(crate) future_reads: HashSet<usize>,
    /// 当前正在执行 `for item in coll` 迭代的容器根变量 `VarId` 集合。
    pub(crate) for_frozen_roots: HashSet<usize>,
    /// 所有当前处于词法存活期的非逃逸视图绑定映射：`view_var_id -> (展示名, ViewKind, 根绑定列表)`。
    pub(crate) active_slices: HashMap<usize, (String, ViewKind, SliceRoots)>,
    /// 同一复合表达式内先求值子表达式/只读 `match`/方法接收者产生的借用冻结根：`(root_var_id, 展示名, 视图种类)`。
    pub(crate) temp_frozen_roots: Vec<(usize, String, ViewKind)>,
    pub(crate) state_fields: Option<(&'a str, &'a HashMap<String, Ty>)>,
    pub(crate) event_fields: Option<(&'a str, &'a HashMap<String, Ty>)>,
    /// 状态机单条 `on` 转移内 `state.<f>` / `event.<f>` 对应的虚拟 `VarId` 映射（纳入统一 `move_states` 与冻结体系）。
    pub(crate) state_field_vids: Option<&'a HashMap<String, usize>>,
    pub(crate) event_field_vids: Option<&'a HashMap<String, usize>>,
}

pub(crate) struct Checker {
    pub(crate) file: String,
    pub(crate) info: TypeInfo,
    pub(crate) diags: Vec<Diagnostic>,
    pub(crate) scope: ModuleScope,
    pub(crate) type_names: HashSet<String>,
    pub(crate) cyclic_types: HashSet<String>,
    pub(crate) next_var_id: usize,
    /// 函数级可变非逃逸视图跨分支 / 值块 / 循环回边累积重绑根表：`view_var_id -> 累积根列表`。
    pub(crate) rebound_slice_roots: HashMap<usize, SliceRoots>,
    /// 当前函数或状态机转移执行流中的 Move 状态表：`var_id -> MoveState`。
    pub(crate) move_states: HashMap<usize, MoveState>,
    /// 循环嵌套栈：每层记录进入循环前存活的外层变量，供 `continue`/回边检查 `E_USE_AFTER_MOVE_IN_LOOP`。
    pub(crate) loop_outer_live_stack: Vec<Vec<(usize, String)>>,
    /// 循环嵌套栈：每层收集 `break` 路径离开循环时的 `move_states` 快照。
    pub(crate) loop_break_moves_stack: Vec<Vec<HashMap<usize, MoveState>>>,
    /// Step 3B：特征/实现/泛型与单态化上下文状态。
    pub(crate) current_trait_key: Option<String>,
    pub(crate) current_trait_assocs: HashSet<String>,
    pub(crate) current_self_ty: Option<Ty>,
    pub(crate) current_self_assocs: BTreeMap<String, Ty>,
    pub(crate) current_type_params: HashMap<String, GenericFnParamDef>,
    pub(crate) current_type_subst: HashMap<String, Ty>,
    pub(crate) current_assoc_subst: HashMap<(String, String), Ty>,
    pub(crate) current_mono_pinned_traits: HashMap<usize, String>,
    pub(crate) current_mono_depth: usize,
    pub(crate) mono_queue: VecDeque<PendingMonoTask>,
    pub(crate) enqueued_mono_keys: HashSet<String>,
    /// Step 3B Phase D：资产嵌入沙盒根目录、单模块累计字节数与统一拓扑 DAG 进度表。
    pub(crate) base_dir: Option<PathBuf>,
    pub(crate) mod_embed_bytes: HashMap<usize, usize>,
    pub(crate) resolved_type_defs: HashSet<String>,
    pub(crate) derived_type_defs: HashSet<String>,
    pub(crate) checked_const_fns: HashSet<String>,
    pub(crate) failed_const_nodes: HashSet<String>,
    pub(crate) known_fn_keys: HashSet<String>,
    /// 阶段 1b-0 预扫记录的全工程用户手写 `impl Debug` 目标类型规范键（供 `const` 阶段精准报 `E_CONST_CALL_NON_CONST`）。
    pub(crate) custom_debug_targets: HashSet<String>,
    /// 阶段 1c (`validate_module_types_post_sigs`) 是否已启动，供函数体中内联类型即时校验 `std::hot` 容器。
    pub(crate) post_sigs_done: bool,
}

pub(crate) fn is_reserved_type_name(name: &str) -> bool {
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
            | "StateView"
            | "Fixed"
            | "Never"
            | "Self"
            | "Iterator"
            | "Eq"
            | "Clone"
            | "Debug"
            | "Bytes"
            | "Json"
    )
}

impl Checker {
    pub(crate) fn new(file: &str, info: TypeInfo, scope: ModuleScope) -> Self {
        Self {
            file: file.to_string(),
            info,
            diags: Vec::new(),
            scope,
            type_names: HashSet::new(),
            cyclic_types: HashSet::new(),
            next_var_id: 1,
            rebound_slice_roots: HashMap::new(),
            move_states: HashMap::new(),
            loop_outer_live_stack: Vec::new(),
            loop_break_moves_stack: Vec::new(),
            current_trait_key: None,
            current_trait_assocs: HashSet::new(),
            current_self_ty: None,
            current_self_assocs: BTreeMap::new(),
            current_type_params: HashMap::new(),
            current_type_subst: HashMap::new(),
            current_assoc_subst: HashMap::new(),
            current_mono_pinned_traits: HashMap::new(),
            current_mono_depth: 0,
            mono_queue: VecDeque::new(),
            enqueued_mono_keys: HashSet::new(),
            base_dir: None,
            mod_embed_bytes: HashMap::new(),
            resolved_type_defs: HashSet::new(),
            derived_type_defs: HashSet::new(),
            checked_const_fns: HashSet::new(),
            failed_const_nodes: HashSet::new(),
            known_fn_keys: HashSet::new(),
            custom_debug_targets: HashSet::new(),
            post_sigs_done: false,
        }
    }

    pub(crate) fn switch_module(&mut self, file: &str, scope: ModuleScope) {
        self.file = file.to_string();
        self.scope = scope;
        self.type_names.clear();
    }

    pub(crate) fn switch_module_with_base(
        &mut self,
        file: &str,
        scope: ModuleScope,
        base_dir: Option<PathBuf>,
    ) {
        self.file = file.to_string();
        self.scope = scope;
        self.base_dir = base_dir;
        self.type_names.clear();
    }

    pub(crate) fn register_type_name(&mut self, name: &str, span: Span) -> bool {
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

    /// 阶段 1a：注册当前模块的全部类型名（`unit`/`struct`/`state`/`enum`/`state machine`），
    /// 并拦截 `hotfix` 声明冷态/状态机以及状态机保留名冲突。
    pub(crate) fn collect_module_type_names(&mut self, prog: &Program) {
        let mut sm_names = HashSet::new();
        for item in &prog.items {
            match item {
                Item::Unit(u) => {
                    if !self.register_type_name(&u.name, u.span) {
                        continue;
                    }
                    let key = self.scope.canonicalize_local(&u.name);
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
                            || self.scope.active_unit_suffixes.contains_key(tag)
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
                            self.scope
                                .active_unit_suffixes
                                .insert(tag.clone(), key.clone());
                            if !self.scope.is_multi_module {
                                self.info.unit_suffixes.insert(tag.clone(), key.clone());
                            }
                            final_suffix = Some(tag.clone());
                        }
                    }
                    self.info.units.insert(
                        key.clone(),
                        UnitDef {
                            name: key.clone(),
                            scale,
                            suffix: final_suffix,
                            builtin: false,
                        },
                    );
                    if !self.scope.is_multi_module {
                        self.register_item_meta(ItemMeta {
                            canonical_key: key,
                            def_name: u.name.clone(),
                            kind: SymKind::Unit,
                            pkg_id: self.scope.pkg_id,
                            mod_id: self.scope.mod_id,
                            vis: u.vis,
                            forbidden_in_hotfix: false,
                            canonical_effect_id: None,
                        });
                    }
                }
                Item::Struct(s) => {
                    if self.register_type_name(&s.name, s.span) {
                        let key = self.scope.canonicalize_local(&s.name);
                        self.info.structs.insert(
                            key.clone(),
                            StructDef {
                                name: key.clone(),
                                fields: Vec::new(),
                                field_vis: Vec::new(),
                            },
                        );
                        if !self.scope.is_multi_module {
                            self.register_item_meta(ItemMeta {
                                canonical_key: key,
                                def_name: s.name.clone(),
                                kind: SymKind::Struct,
                                pkg_id: self.scope.pkg_id,
                                mod_id: self.scope.mod_id,
                                vis: s.vis,
                                forbidden_in_hotfix: false,
                                canonical_effect_id: None,
                            });
                        }
                    }
                }
                Item::StateBlock(sb) => {
                    if self.scope.module_kind == ModuleKind::Hotfix {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_HOTFIX_STATEFUL",
                                "E_HOTFIX_STATEFUL.decl.msg",
                                &self.file,
                                sb.span,
                            )
                            .with_arg("name", &sb.name),
                        );
                    }
                    if self.register_type_name(&sb.name, sb.span) {
                        let key = self.scope.canonicalize_local(&sb.name);
                        self.info.state_blocks.insert(
                            key.clone(),
                            StateBlockDef {
                                name: key.clone(),
                                fields: Vec::new(),
                                field_vis: Vec::new(),
                            },
                        );
                        if !self.scope.is_multi_module {
                            self.register_item_meta(ItemMeta {
                                canonical_key: key,
                                def_name: sb.name.clone(),
                                kind: SymKind::StateBlock,
                                pkg_id: self.scope.pkg_id,
                                mod_id: self.scope.mod_id,
                                vis: sb.vis,
                                forbidden_in_hotfix: false,
                                canonical_effect_id: None,
                            });
                        }
                    }
                }
                Item::Enum(e) => {
                    if self.register_type_name(&e.name, e.span) {
                        let key = self.scope.canonicalize_local(&e.name);
                        self.info.enums.insert(
                            key.clone(),
                            EnumDef {
                                name: key.clone(),
                                variants: Vec::new(),
                            },
                        );
                        if !self.scope.is_multi_module {
                            self.register_item_meta(ItemMeta {
                                canonical_key: key,
                                def_name: e.name.clone(),
                                kind: SymKind::Enum,
                                pkg_id: self.scope.pkg_id,
                                mod_id: self.scope.mod_id,
                                vis: e.vis,
                                forbidden_in_hotfix: false,
                                canonical_effect_id: None,
                            });
                        }
                    }
                }
                Item::StateMachine(sm) => {
                    if self.scope.module_kind == ModuleKind::Hotfix {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_HOTFIX_STATEFUL",
                                "E_HOTFIX_STATEFUL.decl.msg",
                                &self.file,
                                sm.span,
                            )
                            .with_arg("name", &sm.name),
                        );
                    }
                    if !sm_names.insert(sm.name.clone()) {
                        self.diags.push(
                            Diagnostic::error_key("E_DUP_SM", "E_DUP_SM.msg", &self.file, sm.span)
                                .with_arg("name", &sm.name)
                                .with_symbol(&sm.name),
                        );
                        continue;
                    }
                    if !self.register_type_name(&sm.name, sm.span) {
                        continue;
                    }
                    for s in &sm.states {
                        if matches!(s.name.as_str(), "Event" | "Error") {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_RESERVED_NAME",
                                    "E_SM_RESERVED_NAME.msg",
                                    &self.file,
                                    s.span,
                                )
                                .with_arg("sm", &sm.name)
                                .with_arg("name", &s.name),
                            );
                        }
                    }
                    for ev in &sm.events {
                        if matches!(ev.name.as_str(), "Event" | "Error") {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_RESERVED_NAME",
                                    "E_SM_RESERVED_NAME.msg",
                                    &self.file,
                                    ev.span,
                                )
                                .with_arg("sm", &sm.name)
                                .with_arg("name", &ev.name),
                            );
                        }
                    }
                    let key = self.scope.canonicalize_local(&sm.name);
                    let init_state = sm
                        .states
                        .iter()
                        .find(|s| s.is_initial)
                        .map(|s| s.name.clone())
                        .unwrap_or_default();
                    self.info.state_machines.insert(
                        key.clone(),
                        StateMachineDef {
                            name: key.clone(),
                            initial_state: init_state,
                            states: Vec::new(),
                            events: Vec::new(),
                        },
                    );
                    if !self.scope.is_multi_module {
                        self.register_item_meta(ItemMeta {
                            canonical_key: key,
                            def_name: sm.name.clone(),
                            kind: SymKind::StateMachine,
                            pkg_id: self.scope.pkg_id,
                            mod_id: self.scope.mod_id,
                            vis: sm.vis,
                            forbidden_in_hotfix: false,
                            canonical_effect_id: None,
                        });
                    }
                }
                Item::Effect(e) => {
                    let key = self.scope.canonicalize_local(&e.name);
                    if e.name == "Console" || self.info.effect_sigs.contains_key(&key) {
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
                    self.info.effect_sigs.insert(key.clone(), HashMap::new());
                    if !self.scope.is_multi_module {
                        self.register_item_meta(ItemMeta {
                            canonical_key: key,
                            def_name: e.name.clone(),
                            kind: SymKind::Effect,
                            pkg_id: self.scope.pkg_id,
                            mod_id: self.scope.mod_id,
                            vis: e.vis,
                            forbidden_in_hotfix: is_forbidden_hotfix_effect_name(&e.name),
                            canonical_effect_id: Some(e.name.clone()),
                        });
                    }
                }
                _ => {}
            }
        }
        self.collect_module_trait_names(prog);
        self.collect_module_raw_derives(prog);
        let cur_mod_id = self.scope.mod_id;
        self.collect_module_const_names(cur_mod_id, prog);
    }

    /// 解析单个类型声明（`Struct`/`StateBlock`/`Enum`/`StateMachine`）的字段或变体（供拓扑 DAG 与常规阶段共享）。
    pub(crate) fn resolve_single_type_def(&mut self, item: &Item) {
        match item {
            Item::Struct(s) => {
                let key = self.scope.canonicalize_local(&s.name);
                if self.resolved_type_defs.contains(&key) || !self.info.structs.contains_key(&key) {
                    return;
                }
                let mut seen = HashSet::new();
                let mut fields = Vec::new();
                let mut field_vis = Vec::new();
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
                        field_vis.push(f.vis);
                    }
                }
                if let Some(sd) = self.info.structs.get_mut(&key) {
                    sd.fields = fields;
                    sd.field_vis = field_vis;
                }
            }
            Item::StateBlock(sb) => {
                let key = self.scope.canonicalize_local(&sb.name);
                if self.resolved_type_defs.contains(&key)
                    || !self.info.state_blocks.contains_key(&key)
                {
                    return;
                }
                let mut seen = HashSet::new();
                let mut fields = Vec::new();
                let mut field_vis = Vec::new();
                for f in &sb.fields {
                    if !seen.insert(f.name.clone()) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DUP_FIELD",
                                "E_DUP_FIELD.msg",
                                &self.file,
                                f.span,
                            )
                            .with_arg("owner", &sb.name)
                            .with_arg("field", &f.name),
                        );
                        continue;
                    }
                    if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
                        fields.push((f.name.clone(), ty));
                        field_vis.push(f.vis);
                    }
                }
                if let Some(def) = self.info.state_blocks.get_mut(&key) {
                    def.fields = fields;
                    def.field_vis = field_vis;
                }
            }
            Item::Enum(e) => {
                let key = self.scope.canonicalize_local(&e.name);
                if self.resolved_type_defs.contains(&key) || !self.info.enums.contains_key(&key) {
                    return;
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
                if let Some(ed) = self.info.enums.get_mut(&key) {
                    ed.variants = variants;
                }
            }
            Item::StateMachine(sm) => {
                let key = self.scope.canonicalize_local(&sm.name);
                if self.resolved_type_defs.contains(&key)
                    || !self.info.state_machines.contains_key(&key)
                {
                    return;
                }
                let mut st_defs = Vec::new();
                let mut seen_states = HashSet::new();
                for s in &sm.states {
                    if !seen_states.insert(s.name.clone()) {
                        continue;
                    }
                    let mut flds_vec = Vec::new();
                    let mut flds_map = HashMap::new();
                    let mut seen_f = HashSet::new();
                    for f in &s.fields {
                        if !seen_f.insert(f.name.clone()) {
                            continue;
                        }
                        if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
                            flds_map.insert(f.name.clone(), ty.clone());
                            flds_vec.push((f.name.clone(), ty));
                        }
                    }
                    self.info
                        .sm_state_fields
                        .insert((key.clone(), s.name.clone()), flds_map);
                    st_defs.push((s.name.clone(), flds_vec, s.is_terminal));
                }
                let mut ev_defs = Vec::new();
                let mut seen_evs = HashSet::new();
                for ev in &sm.events {
                    if !seen_evs.insert(ev.name.clone()) {
                        continue;
                    }
                    let mut flds_vec = Vec::new();
                    let mut flds_map = HashMap::new();
                    let mut seen_f = HashSet::new();
                    for f in &ev.fields {
                        if !seen_f.insert(f.name.clone()) {
                            continue;
                        }
                        if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
                            flds_map.insert(f.name.clone(), ty.clone());
                            flds_vec.push((f.name.clone(), ty));
                        }
                    }
                    self.info
                        .sm_event_fields
                        .insert((key.clone(), ev.name.clone()), flds_map);
                    ev_defs.push((ev.name.clone(), flds_vec));
                }
                if let Some(sm_def) = self.info.state_machines.get_mut(&key) {
                    sm_def.states = st_defs;
                    sm_def.events = ev_defs;
                }
            }
            _ => {}
        }
    }

    /// 阶段 1b：解析当前模块的 `struct`/`state`/`enum`/`state machine`/`effect`/`fn` 签名。
    pub(crate) fn collect_module_sigs(&mut self, mod_id: usize, prog: &Program) {
        // 1. 填充尚未经拓扑 DAG 解析的 struct / state / enum / state machine 字段类型
        for item in &prog.items {
            self.resolve_single_type_def(item);
        }

        // 2a. 填充全部 effect 方法签名（名称占位已在阶段 1a 预注册，确保 trait/fn 前向引用零顺序依赖）
        let mut seen_effects: HashSet<String> = HashSet::new();
        for item in &prog.items {
            if let Item::Effect(e) = item {
                let key = self.scope.canonicalize_local(&e.name);
                if e.name == "Console" || !seen_effects.insert(key.clone()) {
                    continue;
                }
                if self.scope.module_kind == ModuleKind::Hotfix
                    && is_forbidden_hotfix_effect_name(&e.name)
                {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_HOTFIX_FORBIDDEN_EFFECT",
                            "E_HOTFIX_FORBIDDEN_EFFECT.msg",
                            &self.file,
                            e.span,
                        )
                        .with_arg("effect", &e.name),
                    );
                }
                let mut methods = HashMap::new();
                for m in &e.methods {
                    let mut p_tys = Vec::new();
                    for p in &m.params {
                        if let Some(ty) = self.resolve_type(&p.ty, p.span, false) {
                            self.check_local_view_type(&ty, p.span);
                            p_tys.push(ty);
                        }
                    }
                    let ret_ty = self
                        .resolve_type(&m.ret_ty, m.span, false)
                        .unwrap_or(Ty::Unit);
                    self.check_no_view_escape(&ret_ty, m.span);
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
                        if m.is_async {
                            self.info
                                .effect_async_methods
                                .insert((key.clone(), m.name.clone()));
                        }
                        methods.insert(m.name.clone(), (p_tys, ret_ty));
                    }
                }
                self.info.effect_sigs.insert(key, methods);
            }
        }

        // 2b. 收集全部函数签名、`reads [...]` 与 `uses [...]`（含泛型函数、高危效应与重复校验；已由拓扑 DAG 注册的 `const fn` 跳过防误报重复）
        let mut seen_fn_names = HashSet::new();
        for (item_idx, item) in prog.items.iter().enumerate() {
            if let Item::Fn(f) = item {
                if !seen_fn_names.insert(f.name.clone()) {
                    self.diags.push(
                        Diagnostic::error_key("E_DUP_FN", "E_DUP_FN.msg", &self.file, f.span)
                            .with_arg("name", &f.name)
                            .with_symbol(&f.name),
                    );
                    continue;
                }
                let key = self.scope.canonicalize_local(&f.name);
                if f.is_const && f.type_params.is_empty() && self.info.fn_sigs.contains_key(&key) {
                    continue;
                }
                self.collect_single_fn_sig(mod_id, item_idx, f);
            }
        }
    }

    /// 收集单个函数的签名、`reads [...]` 与 `uses [...]`（供统一拓扑 DAG 与常规阶段共享）。
    pub(crate) fn collect_single_fn_sig(&mut self, mod_id: usize, item_idx: usize, f: &FnDecl) {
        let key = self.scope.canonicalize_local(&f.name);
        if self.info.fn_sigs.contains_key(&key) {
            return;
        }
        if !f.type_params.is_empty() {
            let _ = self.collect_generic_fn_sig(mod_id, item_idx, f, &key);
            return;
        }
        if f.is_async {
            self.info.fn_async.insert(key.clone());
            if self.scope.module_kind == ModuleKind::State {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_IN_STATE_MODULE",
                        "E_ASYNC_IN_STATE_MODULE.msg",
                        &self.file,
                        f.span,
                    )
                    .with_arg("context", &f.name),
                );
            }
            if f.name == "sleep" {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_FORBIDDEN_SLEEP",
                        "E_ASYNC_FORBIDDEN_SLEEP.msg",
                        &self.file,
                        f.span,
                    )
                    .with_arg("target", &f.name),
                );
            }
            for (rpath, rsp) in &f.reads {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_AWAIT_HOLDING_VIEW_OR_SLICE",
                        "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
                        &self.file,
                        *rsp,
                    )
                    .with_arg("name", rpath.join("::")),
                );
            }
        }
        // 先解析 `reads [...]`
        let mut reads_vec = Vec::new();
        let mut reads_set = HashSet::new();
        for (rpath, rsp) in &f.reads {
            if let Some(skey) = self.resolve_state_block_path(rpath, *rsp) {
                if !reads_set.insert(skey.clone()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_DUP_READS_STATE",
                            "E_DUP_READS_STATE.msg",
                            &self.file,
                            *rsp,
                        )
                        .with_arg("fn_name", &f.name)
                        .with_arg("state", self.display_key(&skey)),
                    );
                } else {
                    reads_vec.push(skey);
                }
            }
        }
        self.info.fn_reads.insert(key.clone(), reads_vec);

        let mut p_tys = Vec::new();
        for p in &f.params {
            let ty = self
                .resolve_type(&p.ty, p.span, false)
                .unwrap_or(Ty::i64());
            self.check_local_view_type(&ty, p.span);
            self.check_hotfix_no_direct_state_value(&ty, p.span);
            if let Ty::StateView(ref skey) = ty {
                if !reads_set.contains(skey) {
                    let dn = self.display_key(skey);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_READS_VIOLATION",
                            "E_READS_VIOLATION.direct.msg",
                            &self.file,
                            p.span,
                        )
                        .with_arg("context", &f.name)
                        .with_arg("state", &dn)
                        .with_hint_key("E_READS_VIOLATION.hint"),
                    );
                }
            }
            if f.is_async && self.type_contains_view(&ty) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_AWAIT_HOLDING_VIEW_OR_SLICE",
                        "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
                        &self.file,
                        p.span,
                    )
                    .with_arg("name", &p.name),
                );
            }
            p_tys.push(ty);
        }
        let ret_ty = self
            .resolve_type(&f.ret_ty, f.span, false)
            .unwrap_or(Ty::Unit);
        self.check_no_view_escape(&ret_ty, f.span);
        self.check_hotfix_no_direct_state_value(&ret_ty, f.span);

        let mut effs = Vec::new();
        let mut effs_seen = HashSet::new();
        for (epath, esp) in &f.effects {
            let before_diags = self.diags.len();
            let Some(ekey) = self.resolve_effect_path(epath, *esp) else {
                // 若解析阶段未产出更精确可见性/导入错误，则报未知效应
                if self.diags.len() == before_diags {
                    let raw = epath.join("::");
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_EFFECT",
                            "E_UNKNOWN_EFFECT.uses.msg",
                            &self.file,
                            *esp,
                        )
                        .with_arg("fn_name", &f.name)
                        .with_arg("effect", &raw)
                        .with_symbol(&raw)
                        .with_hint_key("E_UNKNOWN_EFFECT.uses.hint"),
                    );
                }
                continue;
            };
            self.check_hotfix_effect_allowed(&ekey, *esp);
            if !effs_seen.insert(ekey.clone()) {
                let raw = epath.join("::");
                self.diags.push(
                    Diagnostic::error_key(
                        "E_DUP_USES_EFFECT",
                        "E_DUP_USES_EFFECT.msg",
                        &self.file,
                        *esp,
                    )
                    .with_arg("fn_name", &f.name)
                    .with_arg("effect", &raw)
                    .with_symbol(&raw)
                    .with_hint_key("E_DUP_USES_EFFECT.hint"),
                );
            } else {
                effs.push(ekey);
            }
        }
        self.info.fn_sigs.insert(key, (p_tys, ret_ty, effs));
    }

    /// 阶段 1c：待所有类型签名填满后，统一校验非逃逸视图禁止入字段、冷态零堆穿透、复合 `MoveLinear` 禁进容器、递归环与 256KB 栈上限。
    pub(crate) fn validate_module_types_post_sigs(&mut self, prog: &Program) {
        self.post_sigs_done = true;
        self.detect_recursive_types(prog);

        for (item_idx, item) in prog.items.iter().enumerate() {
            match item {
                Item::Struct(s) => {
                    let key = self.scope.canonicalize_local(&s.name);
                    if let Some(sd) = self.info.structs.get(&key).cloned() {
                        if sd.fields.len() > MAX_FIELDS_PER_RECORD {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_TOO_LARGE",
                                    "E_TYPE_TOO_LARGE.msg",
                                    &self.file,
                                    s.span,
                                )
                                .with_arg("ty", &s.name)
                                .with_arg("size", sd.fields.len().to_string())
                                .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                            );
                        }
                        for (idx, (_, fty)) in sd.fields.iter().enumerate() {
                            let sp = s.fields.get(idx).map_or(s.span, |f| f.span);
                            self.check_no_view_escape(fty, sp);
                            self.check_hotfix_no_direct_state_value(fty, sp);
                            self.check_nested_containers_not_linear(fty, sp);
                            self.validate_hot_containers_in_ty(fty, sp);
                        }
                        if !self.cyclic_types.contains(&key) {
                            self.check_stack_size(&Ty::Struct(key), s.span);
                        }
                    }
                }
                Item::StateBlock(sb) => {
                    let key = self.scope.canonicalize_local(&sb.name);
                    if let Some(def) = self.info.state_blocks.get(&key).cloned() {
                        if def.fields.len() > MAX_FIELDS_PER_RECORD {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_TOO_LARGE",
                                    "E_TYPE_TOO_LARGE.msg",
                                    &self.file,
                                    sb.span,
                                )
                                .with_arg("ty", &sb.name)
                                .with_arg("size", def.fields.len().to_string())
                                .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                            );
                        }
                        for (idx, (fname, fty)) in def.fields.iter().enumerate() {
                            let sp = sb.fields.get(idx).map_or(sb.span, |f| f.span);
                            if fty.contains_hot_handle(self.tables()) {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_STD_HOT_FORBIDDEN_ELEM",
                                        "E_STD_HOT_FORBIDDEN_ELEM.msg",
                                        &self.file,
                                        sp,
                                    )
                                    .with_arg("ty", self.fmt_ty(fty))
                                    .with_arg("container", format!("state {}", sb.name)),
                                );
                            } else if fty.contains_non_cold_heap_or_view(self.tables()) {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_STATE_NON_COLD_FIELD",
                                        "E_STATE_NON_COLD_FIELD.msg",
                                        &self.file,
                                        sp,
                                    )
                                    .with_arg("state", &sb.name)
                                    .with_arg("field", fname)
                                    .with_arg("ty", self.fmt_ty(fty)),
                                );
                            }
                            self.check_nested_containers_not_linear(fty, sp);
                        }
                        if !self.cyclic_types.contains(&key) {
                            self.check_stack_size(&Ty::StateBlock(key), sb.span);
                        }
                    }
                }
                Item::Enum(e) => {
                    let key = self.scope.canonicalize_local(&e.name);
                    if let Some(ed) = self.info.enums.get(&key).cloned() {
                        if ed.variants.len() > MAX_ENUM_VARIANTS {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_TOO_LARGE",
                                    "E_TYPE_TOO_LARGE.msg",
                                    &self.file,
                                    e.span,
                                )
                                .with_arg("ty", &e.name)
                                .with_arg("size", ed.variants.len().to_string())
                                .with_arg("limit", MAX_ENUM_VARIANTS.to_string()),
                            );
                        }
                        for (vidx, v) in ed.variants.iter().enumerate() {
                            let vsp = e.variants.get(vidx).map_or(e.span, |vd| vd.span);
                            match &v.kind {
                                EnumVariantDefKind::Unit => {}
                                EnumVariantDefKind::Tuple(ts) => {
                                    if ts.len() > MAX_FIELDS_PER_RECORD {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_TYPE_TOO_LARGE",
                                                "E_TYPE_TOO_LARGE.msg",
                                                &self.file,
                                                vsp,
                                            )
                                            .with_arg("ty", format!("{}::{}", e.name, v.name))
                                            .with_arg("size", ts.len().to_string())
                                            .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                                        );
                                    }
                                    for t in ts {
                                        self.check_no_view_escape(t, vsp);
                                        self.check_hotfix_no_direct_state_value(t, vsp);
                                        self.check_nested_containers_not_linear(t, vsp);
                                        self.validate_hot_containers_in_ty(t, vsp);
                                    }
                                }
                                EnumVariantDefKind::Struct(fs) => {
                                    if fs.len() > MAX_FIELDS_PER_RECORD {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_TYPE_TOO_LARGE",
                                                "E_TYPE_TOO_LARGE.msg",
                                                &self.file,
                                                vsp,
                                            )
                                            .with_arg("ty", format!("{}::{}", e.name, v.name))
                                            .with_arg("size", fs.len().to_string())
                                            .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                                        );
                                    }
                                    for (_, t) in fs {
                                        self.check_no_view_escape(t, vsp);
                                        self.check_hotfix_no_direct_state_value(t, vsp);
                                        self.check_nested_containers_not_linear(t, vsp);
                                        self.validate_hot_containers_in_ty(t, vsp);
                                    }
                                }
                            }
                        }
                        if !self.cyclic_types.contains(&key) {
                            self.check_stack_size(&Ty::Enum(key), e.span);
                        }
                    }
                }
                Item::StateMachine(sm) => {
                    let key = self.scope.canonicalize_local(&sm.name);
                    if let Some(sm_def) = self.info.state_machines.get(&key).cloned() {
                        if sm_def.states.len() > MAX_ENUM_VARIANTS {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_TOO_LARGE",
                                    "E_TYPE_TOO_LARGE.msg",
                                    &self.file,
                                    sm.span,
                                )
                                .with_arg("ty", &sm.name)
                                .with_arg("size", sm_def.states.len().to_string())
                                .with_arg("limit", MAX_ENUM_VARIANTS.to_string()),
                            );
                        }
                        if sm_def.events.len() > MAX_ENUM_VARIANTS {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_TOO_LARGE",
                                    "E_TYPE_TOO_LARGE.msg",
                                    &self.file,
                                    sm.span,
                                )
                                .with_arg("ty", format!("{}::Event", sm.name))
                                .with_arg("size", sm_def.events.len().to_string())
                                .with_arg("limit", MAX_ENUM_VARIANTS.to_string()),
                            );
                        }
                        for (sn, fs, _) in &sm_def.states {
                            if fs.len() > MAX_FIELDS_PER_RECORD {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_TOO_LARGE",
                                        "E_TYPE_TOO_LARGE.msg",
                                        &self.file,
                                        sm.span,
                                    )
                                    .with_arg("ty", format!("{}::{sn}", sm.name))
                                    .with_arg("size", fs.len().to_string())
                                    .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                                );
                            }
                            for (_, t) in fs {
                                self.check_no_view_escape(t, sm.span);
                                self.check_nested_containers_not_linear(t, sm.span);
                                if t.contains_hot_handle(self.tables()) {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_STD_HOT_FORBIDDEN_ELEM",
                                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                                            &self.file,
                                            sm.span,
                                        )
                                        .with_arg("ty", self.fmt_ty(t))
                                        .with_arg("container", format!("state machine {}", sm.name)),
                                    );
                                }
                            }
                        }
                        for (en, fs) in &sm_def.events {
                            if fs.len() > MAX_FIELDS_PER_RECORD {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_TOO_LARGE",
                                        "E_TYPE_TOO_LARGE.msg",
                                        &self.file,
                                        sm.span,
                                    )
                                    .with_arg("ty", format!("{}::Event::{en}", sm.name))
                                    .with_arg("size", fs.len().to_string())
                                    .with_arg("limit", MAX_FIELDS_PER_RECORD.to_string()),
                                );
                            }
                            for (_, t) in fs {
                                self.check_no_view_escape(t, sm.span);
                                self.check_nested_containers_not_linear(t, sm.span);
                                if t.contains_hot_handle(self.tables()) {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_STD_HOT_FORBIDDEN_ELEM",
                                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                                            &self.file,
                                            sm.span,
                                        )
                                        .with_arg("ty", self.fmt_ty(t))
                                        .with_arg("container", format!("state machine {}", sm.name)),
                                    );
                                }
                            }
                        }
                        if !self.cyclic_types.contains(&key) {
                            self.check_stack_size(&Ty::StateMachine(key), sm.span);
                        }
                    }
                }
                Item::Fn(f) => {
                    let key = self.scope.canonicalize_local(&f.name);
                    if !f.type_params.is_empty() {
                        if let Some(gdef) = self.info.generic_fns.get(&key).cloned() {
                            for (p, pt) in f.params.iter().zip(gdef.param_tys.iter()) {
                                self.validate_hot_containers_in_ty(pt, p.span);
                            }
                            self.validate_hot_containers_in_ty(&gdef.ret_ty, f.span);
                        }
                    } else if let Some((ptys, rty, _)) = self.info.fn_sigs.get(&key).cloned() {
                        for (p, pt) in f.params.iter().zip(ptys.iter()) {
                            self.check_nested_containers_not_linear(pt, p.span);
                            self.check_stack_size(pt, p.span);
                            self.validate_hot_containers_in_ty(pt, p.span);
                        }
                        self.check_nested_containers_not_linear(&rty, f.span);
                        self.check_stack_size(&rty, f.span);
                        self.validate_hot_containers_in_ty(&rty, f.span);
                    }
                }
                Item::Trait(t) => {
                    let key = self.scope.canonicalize_local(&t.name);
                    if let Some(td) = self.info.traits.get(&key).cloned() {
                        for m in &t.methods {
                            if let Some(msig) = td.methods.get(&m.name) {
                                for (p, pt) in m.params.iter().zip(msig.params.iter()) {
                                    self.validate_hot_containers_in_ty(pt, p.span);
                                }
                                self.validate_hot_containers_in_ty(&msig.ret_ty, m.span);
                            }
                        }
                    }
                }
                Item::Impl(im) => {
                    if let Some(im_def) = self
                        .info
                        .impls
                        .values()
                        .find(|d| d.ast_loc == Some((self.scope.mod_id, item_idx)))
                        .cloned()
                    {
                        let target_sp = im.target_ty.span_opt().unwrap_or(im.span);
                        self.validate_hot_containers_in_ty(&im_def.target_ty, target_sp);
                        for ab in &im.assoc_types {
                            if let Some(aty) = im_def.assoc_types.get(&ab.name) {
                                self.validate_hot_containers_in_ty(aty, ab.span);
                            }
                        }
                        for m in &im.methods {
                            if let Some(minfo) = im_def.methods.get(&m.name) {
                                for (p, pt) in m.params.iter().zip(minfo.params.iter()) {
                                    self.validate_hot_containers_in_ty(pt, p.span);
                                }
                                self.validate_hot_containers_in_ty(&minfo.ret_ty, m.span);
                            }
                        }
                    }
                }
                Item::Effect(e) => {
                    let key = self.scope.canonicalize_local(&e.name);
                    if let Some(ms) = self.info.effect_sigs.get(&key).cloned() {
                        for m in &e.methods {
                            if let Some((ptys, rty)) = ms.get(&m.name) {
                                for (p, pt) in m.params.iter().zip(ptys.iter()) {
                                    self.check_nested_containers_not_linear(pt, p.span);
                                    self.check_stack_size(pt, p.span);
                                    if pt.contains_hot_handle(self.tables()) {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_STD_HOT_FORBIDDEN_ELEM",
                                                "E_STD_HOT_FORBIDDEN_ELEM.msg",
                                                &self.file,
                                                p.span,
                                            )
                                            .with_arg("ty", self.fmt_ty(pt))
                                            .with_arg("container", format!("effect {}", e.name)),
                                        );
                                    }
                                }
                                self.check_nested_containers_not_linear(rty, m.span);
                                self.check_stack_size(rty, m.span);
                                if rty.contains_hot_handle(self.tables()) {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_STD_HOT_FORBIDDEN_ELEM",
                                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                                            &self.file,
                                            m.span,
                                        )
                                        .with_arg("ty", self.fmt_ty(rty))
                                        .with_arg("container", format!("effect {}", e.name)),
                                    );
                                }
                            }
                        }
                    }
                }
                Item::Unit(_) | Item::Const(_) => {}
            }
        }
    }

    /// 递归校验类型树内出现的所有 `std::hot` 容器（`List`/`Map`/`Set`）的元素禁用与键可哈希约束。
    pub(crate) fn validate_hot_containers_in_ty(&mut self, ty: &Ty, span: Span) {
        match ty {
            Ty::Option(inner) | Ty::Array(inner, _) | Ty::Slice(inner) | Ty::RingBuf(inner, _) => {
                self.validate_hot_containers_in_ty(inner, span);
            }
            Ty::Result(ok, err) => {
                self.validate_hot_containers_in_ty(ok, span);
                self.validate_hot_containers_in_ty(err, span);
            }
            Ty::HotList(elem) => {
                if crate::std_hot::is_forbidden_hot_elem_ty(elem, self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_FORBIDDEN_ELEM",
                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(elem))
                        .with_arg("container", "List<T>"),
                    );
                }
                self.validate_hot_containers_in_ty(elem, span);
            }
            Ty::HotMap(k, v) => {
                if crate::std_hot::is_forbidden_hot_elem_ty(k, self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_FORBIDDEN_ELEM",
                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(k))
                        .with_arg("container", "Map<K, V>"),
                    );
                } else if !matches!(
                    k.strip_refinement(),
                    Ty::TypeParam { .. } | Ty::AssocProj { .. }
                ) && !crate::std_hot::is_valid_hot_key_ty(
                    k,
                    self.tables(),
                    &self.info.derived_traits,
                ) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_UNHASHABLE_KEY",
                            "E_STD_HOT_UNHASHABLE_KEY.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(k))
                        .with_arg("container", "Map<K, V>"),
                    );
                }
                if crate::std_hot::is_forbidden_hot_elem_ty(v, self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_FORBIDDEN_ELEM",
                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(v))
                        .with_arg("container", "Map<K, V>"),
                    );
                }
                self.validate_hot_containers_in_ty(k, span);
                self.validate_hot_containers_in_ty(v, span);
            }
            Ty::HotSet(elem) => {
                if crate::std_hot::is_forbidden_hot_elem_ty(elem, self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_FORBIDDEN_ELEM",
                            "E_STD_HOT_FORBIDDEN_ELEM.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(elem))
                        .with_arg("container", "Set<T>"),
                    );
                } else if !matches!(
                    elem.strip_refinement(),
                    Ty::TypeParam { .. } | Ty::AssocProj { .. }
                ) && !crate::std_hot::is_valid_hot_key_ty(
                    elem,
                    self.tables(),
                    &self.info.derived_traits,
                ) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STD_HOT_UNHASHABLE_KEY",
                            "E_STD_HOT_UNHASHABLE_KEY.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", self.fmt_ty(elem))
                        .with_arg("container", "Set<T>"),
                    );
                }
                self.validate_hot_containers_in_ty(elem, span);
            }
            _ => {}
        }
    }

    /// 递归检查类型树内部所有 `Array`/`Slice`/`RingBuf` 容器元素均非 `MoveLinear`（闭环 R2-M02）。
    pub(crate) fn check_nested_containers_not_linear(&mut self, ty: &Ty, span: Span) {
        match ty {
            Ty::Array(elem, _) | Ty::Slice(elem) | Ty::RingBuf(elem, _) => {
                self.check_container_elem_not_linear(elem, span);
                self.check_nested_containers_not_linear(elem, span);
            }
            Ty::Option(inner) => self.check_nested_containers_not_linear(inner, span),
            Ty::Result(ok, err) => {
                self.check_nested_containers_not_linear(ok, span);
                self.check_nested_containers_not_linear(err, span);
            }
            _ => {}
        }
    }

    pub(crate) fn check_module_bodies(&mut self, prog: &Program) {
        for item in &prog.items {
            match item {
                Item::Fn(f) => {
                    let key = self.scope.canonicalize_local(&f.name);
                    if self.checked_const_fns.contains(&key) {
                        continue;
                    }
                    self.check_fn(f);
                }
                Item::StateMachine(sm) => self.check_state_machine(sm),
                _ => {}
            }
        }
        self.check_module_impl_bodies(prog);
    }

    pub(crate) fn alloc_var_id(&mut self) -> usize {
        let id = self.next_var_id;
        self.next_var_id += 1;
        id
    }

    pub(crate) fn visible_var_ids(env: &HashMap<String, VarEntry>) -> HashMap<String, usize> {
        env.iter().map(|(k, v)| (k.clone(), v.var_id)).collect()
    }

    pub(crate) fn ctx_with_extra_exprs<'a>(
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

    pub(crate) fn freeze_if_slice(&self, ctx: &mut CheckCtx<'_>, ty: &Ty, roots: &SliceRoots) {
        if let Some(vk) = self.type_view_kind(ty) {
            ctx.has_temp_view_in_expr = true;
            for (rvid, rname, _) in roots {
                if *rvid != 0 {
                    ctx.temp_frozen_roots.push((*rvid, rname.clone(), vk));
                }
            }
        }
    }

    pub(crate) fn effective_slice_roots(&self, var_id: usize, base: &SliceRoots) -> SliceRoots {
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

    /// 预合入循环体内对外层可变非逃逸视图（`Slice` / `StateView`）的全部重绑源，确保循环回边前半段也能感知后半段新借用根。
    fn premerge_loop_slice_rebinds(
        &mut self,
        body: &Block,
        env: &HashMap<String, VarEntry>,
        loop_var: Option<&str>,
        active_slices: &mut HashMap<usize, (String, ViewKind, SliceRoots)>,
    ) {
        let outer_slice_vids: HashSet<usize> = env
            .values()
            .filter(|e| self.type_contains_view(&e.ty))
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

        for _ in 0..=outer_slice_vids.len() {
            let mut changed = false;
            for (&target_vid, src_vids) in &rebinds {
                let mut add_roots: SliceRoots = Vec::new();
                for &src_vid in src_vids {
                    if let Some(&(sname, sentry)) = outer_by_vid.get(&src_vid) {
                        if self.type_contains_view(&sentry.ty) {
                            let eff = self.effective_slice_roots(src_vid, &sentry.slice_roots);
                            add_roots.extend(eff);
                        } else if sentry.ty.contains_array_or_state(self.tables()) {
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
        active: &mut HashMap<usize, (String, ViewKind, SliceRoots)>,
    ) {
        for (&sv_id, (_, _, sv_roots)) in active.iter_mut() {
            if let Some(extra) = self.rebound_slice_roots.get(&sv_id) {
                for root in extra {
                    if !sv_roots.iter().any(|r| r.0 == root.0 && r.2 == root.2) {
                        sv_roots.push(root.clone());
                    }
                }
            }
        }
        for (vname, entry) in env {
            if let Some(vk) = self.type_view_kind(&entry.ty) {
                let eff = self.effective_slice_roots(entry.var_id, &entry.slice_roots);
                active.insert(entry.var_id, (vname.clone(), vk, eff));
            }
        }
    }

    fn merge_outer_slice_roots(
        &self,
        outer_env: &mut HashMap<String, VarEntry>,
        active: &mut HashMap<usize, (String, ViewKind, SliceRoots)>,
        branch_env: &HashMap<String, VarEntry>,
    ) {
        Self::merge_view_roots_after_branch(outer_env, active, branch_env, self.tables());
    }

    pub(crate) fn emit_invalid_path_type_args(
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

    pub(crate) fn emit_slice_escape(&mut self, span: Span) {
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
                    spans.insert(self.scope.canonicalize_local(&s.name), s.span);
                }
                Item::StateBlock(sb) => {
                    spans.insert(self.scope.canonicalize_local(&sb.name), sb.span);
                }
                Item::Enum(e) => {
                    spans.insert(self.scope.canonicalize_local(&e.name), e.span);
                }
                Item::StateMachine(sm) => {
                    spans.insert(self.scope.canonicalize_local(&sm.name), sm.span);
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
            Ty::Struct(n)
            | Ty::StateBlock(n)
            | Ty::Enum(n)
            | Ty::StateMachine(n)
            | Ty::StateMachineEvent(n) => deps.push(n.clone()),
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
        } else if let Some(sb) = self.info.state_blocks.get(node) {
            for (_, fty) in &sb.fields {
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
        } else if let Some(sm) = self.info.state_machines.get(node) {
            for (_, fs, _) in &sm.states {
                for (_, t) in fs {
                    Self::collect_type_deps(t, &mut deps);
                }
            }
            for (_, fs) in &sm.events {
                for (_, t) in fs {
                    Self::collect_type_deps(t, &mut deps);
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
                        let dn = self.display_key(node);
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_RECURSIVE_TYPE",
                                "E_RECURSIVE_TYPE.msg",
                                &self.file,
                                sp,
                            )
                            .with_arg("name", &dn)
                            .with_symbol(dn),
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
        if let Ty::Struct(n) | Ty::StateBlock(n) | Ty::Enum(n) | Ty::StateMachine(n) = ty {
            if self.cyclic_types.contains(n) {
                return;
            }
        }
        let sz = ty.static_size_bytes(self.tables());
        if sz > MAX_STACK_TYPE_BYTES {
            self.diags.push(
                Diagnostic::error_key("E_TYPE_TOO_LARGE", "E_TYPE_TOO_LARGE.msg", &self.file, span)
                    .with_arg("ty", self.fmt_ty(ty))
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
            ScalarBoundKind::ConstPath(segs) => {
                let before = self.diags.len();
                if let Some((const_key, SymKind::Const)) = self.resolve_symbol_head(segs, bound.span)
                {
                    if self.failed_const_nodes.contains(&const_key) {
                        return None;
                    }
                    if let Some(raw_val) = self.extract_const_int_i128(&const_key, width) {
                        let val = if bound.neg {
                            let Some(neg_v) = raw_val.checked_neg() else {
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
                            neg_v
                        } else {
                            raw_val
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
                        self.info.resolved_pattern_consts.insert(
                            (self.file.clone(), bound.span.line, bound.span.col, bound.span.end_col),
                            (
                                Ty::Int {
                                    width,
                                    range: None,
                                },
                                HostVal::I128(val),
                            ),
                        );
                        return Some(val);
                    }
                } else if self.diags.len() > before {
                    return None;
                }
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
                    if self.scope.active_unit_suffixes.get(suf).map(String::as_str)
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
                            .with_arg("expected", self.display_key(&unit.name))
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
            ScalarBoundKind::ConstPath(segs) => {
                let before = self.diags.len();
                if let Some((const_key, SymKind::Const)) = self.resolve_symbol_head(segs, bound.span)
                {
                    if self.failed_const_nodes.contains(&const_key) {
                        return None;
                    }
                    if let Some(raw_val) = self.extract_const_fixed_i64(&const_key, &unit.name) {
                        let val = if bound.neg {
                            let Some(neg_v) = raw_val.checked_neg() else {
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
                                return None;
                            };
                            neg_v
                        } else {
                            raw_val
                        };
                        self.info.resolved_pattern_consts.insert(
                            (self.file.clone(), bound.span.line, bound.span.col, bound.span.end_col),
                            (
                                Ty::Fixed {
                                    name: unit.name.clone(),
                                    scale: unit.scale,
                                    range: None,
                                },
                                HostVal::I64(val),
                            ),
                        );
                        return Some(val);
                    }
                } else if self.diags.len() > before {
                    return None;
                }
                self.diags.push(
                    Diagnostic::error_key(
                        "E_TYPE_MISMATCH",
                        "E_TYPE_MISMATCH.assign.msg",
                        &self.file,
                        bound.span,
                    )
                    .with_arg("context", "fixed bound")
                    .with_arg("expected", self.display_key(&unit.name))
                    .with_arg("found", bound.to_string()),
                );
                None
            }
            ScalarBoundKind::Dec {
                int_part,
                frac_part,
                suffix,
            } => {
                if self
                    .scope
                    .active_unit_suffixes
                    .get(suffix)
                    .map(String::as_str)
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
                        .with_arg("expected", self.display_key(&unit.name))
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

    pub(crate) fn resolve_named_or_qualified_type(
        &mut self,
        segments: &[String],
        range: Option<&(ScalarBound, ScalarBound)>,
        span: Span,
    ) -> Option<Ty> {
        self.resolve_named_or_qualified_type_with_args(segments, &[], range, span)
    }

    pub(crate) fn resolve_named_or_qualified_type_with_args(
        &mut self,
        segments: &[String],
        type_args: &[TypeRef],
        range: Option<&(ScalarBound, ScalarBound)>,
        span: Span,
    ) -> Option<Ty> {
        // 0. 优先解析 `Self` / `Self::Assoc`、单态化替换 `T`/`T::Assoc` 及泛型类型参数 `T`/`T::Assoc`
        if segments.len() == 1 {
            let name = &segments[0];
            if name == "Self" {
                if let Some(ref st) = self.current_self_ty {
                    if range.is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("min", "?")
                            .with_arg("max", "?")
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    return Some(st.clone());
                }
            }
            if let Some(sub) = self.current_type_subst.get(name).cloned() {
                return Some(sub);
            }
            if let Some(tp) = self.current_type_params.get(name).cloned() {
                if range.is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_RANGE",
                            "E_INVALID_RANGE.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("min", "?")
                        .with_arg("max", "?")
                        .with_hint_key("E_INVALID_RANGE.hint"),
                    );
                }
                return Some(Ty::TypeParam {
                    name: tp.name,
                    bound_trait: tp.bound_trait,
                    assoc_eq: tp.assoc_eq.map(|(k, t)| (k, Box::new(t))),
                });
            }
        } else if segments.len() == 2 {
            let head = &segments[0];
            let assoc = &segments[1];
            if head == "Self" {
                if let Some(aty) = self.current_self_assocs.get(assoc).cloned() {
                    return Some(aty);
                }
                if self.current_trait_assocs.contains(assoc) {
                    return Some(Ty::AssocProj {
                        param: "Self".to_string(),
                        trait_key: self.current_trait_key.clone().unwrap_or_default(),
                        assoc: assoc.clone(),
                    });
                }
            }
            if let Some(aty) = self
                .current_assoc_subst
                .get(&(head.clone(), assoc.clone()))
                .cloned()
            {
                return Some(aty);
            }
            if let Some(tp) = self.current_type_params.get(head).cloned() {
                if let Some((ref an, ref aty)) = tp.assoc_eq {
                    if an == assoc {
                        return Some(aty.clone());
                    }
                }
                let has_assoc = self
                    .info
                    .traits
                    .get(&tp.bound_trait)
                    .is_some_and(|td| td.assoc_types.contains(assoc));
                if has_assoc {
                    return Some(Ty::AssocProj {
                        param: tp.name,
                        trait_key: tp.bound_trait,
                        assoc: assoc.clone(),
                    });
                }
            }
        }

        // 1. 单段内置标量（Int/I8..U64/Bps/内置定点 Price/Qty/Notional）
        if segments.len() == 1 {
            let name = &segments[0];
            if let Some(w) = IntWidth::from_type_name(name) {
                let r = if let Some((lo_b, hi_b)) = range {
                    let lo = self.eval_int_bound(lo_b, w)?;
                    let hi = self.eval_int_bound(hi_b, w)?;
                    if lo > hi {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                span,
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
                return Some(Ty::Int { width: w, range: r });
            }
            if name == "Bps" {
                let Some((lo_b, hi_b)) = range else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_PARSE_UNKNOWN_TYPE",
                            "E_PARSE_UNKNOWN_TYPE.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", "Bps"),
                    );
                    return None;
                };
                let lo = self.eval_int_bound(lo_b, IntWidth::I64)? as i64;
                let hi = self.eval_int_bound(hi_b, IntWidth::I64)? as i64;
                if lo > hi {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_INVALID_RANGE",
                            "E_INVALID_RANGE.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("min", lo.to_string())
                        .with_arg("max", hi.to_string())
                        .with_hint_key("E_INVALID_RANGE.hint"),
                    );
                }
                return Some(Ty::Bps { min: lo, max: hi });
            }
            if matches!(name.as_str(), "Price" | "Qty" | "Notional") {
                if let Some(u) = self.info.units.get(name).cloned() {
                    return self.finish_fixed_type(u, range, span);
                }
            }
        }

        // 2. 状态机伴生类型：`Order::Event` / `Order::Error` 或 `alias::Order::Event` / `alias::Order::Error`
        if segments.len() == 2 || segments.len() == 3 {
            let last = segments.last().map(String::as_str);
            if matches!(last, Some("Event" | "Error")) {
                let head = &segments[..segments.len() - 1];
                if let Some((key, SymKind::StateMachine)) = self.resolve_symbol_head(head, span) {
                    if range.is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("min", "?")
                            .with_arg("max", "?")
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    return Some(if last == Some("Event") {
                        Ty::StateMachineEvent(key)
                    } else {
                        Ty::StateMachineError(key)
                    });
                }
            }
        }

        // 3. 普通 1~2 段用户类型（`T` / `alias::T`）及内置 3 段 `std::host::T` / `std::hot::T`
        if segments.len() <= 2
            || (segments.len() == 3
                && segments[0] == "std"
                && (segments[1] == "host" || segments[1] == "hot"))
        {
            if let Some((key, kind)) = self.resolve_symbol_head(segments, span) {
                if let Some(hk) = crate::std_hot::hot_type_kind_from_key(&key) {
                    if self.scope.module_kind != ModuleKind::Hotfix {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_STD_HOT_REQUIRES_HOTFIX",
                                "E_STD_HOT_REQUIRES_HOTFIX.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("path", segments.join("::")),
                        );
                    }
                    if range.is_some() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_INVALID_RANGE",
                                "E_INVALID_RANGE.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("min", "?")
                            .with_arg("max", "?")
                            .with_hint_key("E_INVALID_RANGE.hint"),
                        );
                    }
                    use crate::std_hot::HotTypeKind;
                    return match hk {
                        HotTypeKind::StrBuf => {
                            if !type_args.is_empty() {
                                self.emit_invalid_path_type_args(
                                    "StrBuf",
                                    "no type arguments",
                                    type_args.len(),
                                    span,
                                );
                                return None;
                            }
                            Some(Ty::HotStrBuf)
                        }
                        HotTypeKind::Json => {
                            if !type_args.is_empty() {
                                self.emit_invalid_path_type_args(
                                    "Json",
                                    "no type arguments",
                                    type_args.len(),
                                    span,
                                );
                                return None;
                            }
                            Some(Ty::HotJson)
                        }
                        HotTypeKind::List => {
                            if type_args.len() != 1 {
                                self.emit_invalid_path_type_args(
                                    "List",
                                    "List<T>",
                                    type_args.len(),
                                    span,
                                );
                                return None;
                            }
                            let elem = self.resolve_type(&type_args[0], span, false)?;
                            Some(Ty::HotList(Box::new(elem)))
                        }
                        HotTypeKind::Map => {
                            if type_args.len() != 2 {
                                self.emit_invalid_path_type_args(
                                    "Map",
                                    "Map<K, V>",
                                    type_args.len(),
                                    span,
                                );
                                return None;
                            }
                            let k = self.resolve_type(&type_args[0], span, false)?;
                            let v = self.resolve_type(&type_args[1], span, false)?;
                            Some(Ty::HotMap(Box::new(k), Box::new(v)))
                        }
                        HotTypeKind::Set => {
                            if type_args.len() != 1 {
                                self.emit_invalid_path_type_args(
                                    "Set",
                                    "Set<T>",
                                    type_args.len(),
                                    span,
                                );
                                return None;
                            }
                            let elem = self.resolve_type(&type_args[0], span, false)?;
                            Some(Ty::HotSet(Box::new(elem)))
                        }
                    };
                }
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        &segments.join("::"),
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return None;
                }
                match kind {
                    SymKind::Unit => {
                        if let Some(u) = self.info.units.get(&key).cloned() {
                            return self.finish_fixed_type(u, range, span);
                        }
                    }
                    SymKind::Struct | SymKind::StateBlock | SymKind::Enum | SymKind::StateMachine => {
                        if range.is_some() {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_INVALID_RANGE",
                                    "E_INVALID_RANGE.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("min", "?")
                                .with_arg("max", "?")
                                .with_hint_key("E_INVALID_RANGE.hint"),
                            );
                        }
                        return Some(match kind {
                            SymKind::Struct => Ty::Struct(key),
                            SymKind::StateBlock => Ty::StateBlock(key),
                            SymKind::Enum => Ty::Enum(key),
                            SymKind::StateMachine => Ty::StateMachine(key),
                            _ => unreachable!(),
                        });
                    }
                    _ => {}
                }
            }
        }

        self.diags.push(
            Diagnostic::error_key(
                "E_PARSE_UNKNOWN_TYPE",
                "E_PARSE_UNKNOWN_TYPE.msg",
                &self.file,
                span,
            )
            .with_arg("ty", segments.join("::")),
        );
        None
    }

    fn finish_fixed_type(
        &mut self,
        u: UnitDef,
        range: Option<&(ScalarBound, ScalarBound)>,
        span: Span,
    ) -> Option<Ty> {
        let r = if let Some((lo_b, hi_b)) = range {
            let lo = self.eval_fixed_bound(lo_b, &u)? as i128;
            let hi = self.eval_fixed_bound(hi_b, &u)? as i128;
            if lo > hi {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_INVALID_RANGE",
                        "E_INVALID_RANGE.msg",
                        &self.file,
                        span,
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
        Some(Ty::Fixed {
            name: u.name,
            scale: u.scale,
            range: r,
        })
    }

    pub(crate) fn resolve_type(&mut self, tr: &TypeRef, fallback_span: Span, check_size: bool) -> Option<Ty> {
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
            TypeRef::Array(elem, cap) => {
                let csp = cap.span();
                let cap_val = self.resolve_const_cap(cap, "Array", MAX_CONTAINER_CAP)?;
                let et = self.resolve_type(elem, csp, check_size)?;
                self.check_no_view_escape(&et, csp);
                if check_size {
                    self.check_container_elem_not_linear(&et, csp);
                }
                Ty::Array(Box::new(et), cap_val)
            }
            TypeRef::Slice(elem) => {
                let et = self.resolve_type(elem, fallback_span, check_size)?;
                self.check_no_view_escape(&et, fallback_span);
                if check_size {
                    self.check_container_elem_not_linear(&et, fallback_span);
                }
                Ty::Slice(Box::new(et))
            }
            TypeRef::FixedStr(cap) => {
                let cap_val = self.resolve_const_cap(cap, "FixedStr", MAX_FIXED_STR_CAP)?;
                Ty::FixedStr(cap_val)
            }
            TypeRef::RingBuf(elem, cap) => {
                let csp = cap.span();
                let cap_val = self.resolve_const_cap(cap, "RingBuf", MAX_CONTAINER_CAP)?;
                let et = self.resolve_type(elem, csp, check_size)?;
                self.check_no_view_escape(&et, csp);
                if check_size {
                    self.check_container_elem_not_linear(&et, csp);
                }
                Ty::RingBuf(Box::new(et), cap_val)
            }
            TypeRef::StateView(inner, sp) => {
                let it = self.resolve_type(inner, *sp, false)?;
                match it {
                    Ty::StateBlock(skey) => Ty::StateView(skey),
                    other => {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_STATE_VIEW_NON_STATE",
                                "E_STATE_VIEW_NON_STATE.msg",
                                &self.file,
                                *sp,
                            )
                            .with_arg("ty", self.fmt_ty(&other)),
                        );
                        return None;
                    }
                }
            }
            TypeRef::Named {
                name,
                type_args,
                range,
                span,
            } => self.resolve_named_or_qualified_type_with_args(
                std::slice::from_ref(name),
                type_args,
                range.as_deref(),
                *span,
            )?,
            TypeRef::Qualified {
                segments,
                type_args,
                range,
                span,
            } => self.resolve_named_or_qualified_type_with_args(
                segments,
                type_args,
                range.as_deref(),
                *span,
            )?,
        };
        let eff_span = tr.span_opt().unwrap_or(fallback_span);
        if check_size {
            if self.post_sigs_done {
                self.validate_hot_containers_in_ty(&ty, eff_span);
            }
            self.check_stack_size(&ty, eff_span);
        }
        Some(ty)
    }

    fn check_fn(&mut self, f: &FnDecl) {
        self.check_fn_with_const_mode(f, f.is_const);
    }

    pub(crate) fn check_fn_with_const_mode(&mut self, f: &FnDecl, in_const_ctx: bool) {
        let fn_key = self.scope.canonicalize_local(&f.name);
        let (param_tys, ret_ty, eff_list) = self
            .info
            .fn_sigs
            .get(&fn_key)
            .cloned()
            .unwrap_or_else(|| (vec![], Ty::Unit, vec![]));
        let reads_list = self.info.fn_reads.get(&fn_key).cloned().unwrap_or_default();

        let is_generic = !f.type_params.is_empty();
        if is_generic {
            if let Some(gdef) = self.info.generic_fns.get(&fn_key).cloned() {
                self.current_type_params = gdef
                    .type_params
                    .into_iter()
                    .map(|tp| (tp.name.clone(), tp))
                    .collect();
            }
        }
        self.check_fn_with_explicit_sig_const(
            f,
            &fn_key,
            &param_tys,
            &ret_ty,
            &reads_list,
            &eff_list,
            in_const_ctx,
        );
        if is_generic {
            self.current_type_params.clear();
        }
    }

    pub(crate) fn check_fn_with_explicit_sig(
        &mut self,
        f: &FnDecl,
        fn_key: &str,
        param_tys: &[Ty],
        ret_ty: &Ty,
        reads_list: &[String],
        eff_list: &[String],
    ) {
        self.check_fn_with_explicit_sig_const(
            f, fn_key, param_tys, ret_ty, reads_list, eff_list, f.is_const,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_fn_with_explicit_sig_const(
        &mut self,
        f: &FnDecl,
        _fn_key: &str,
        param_tys: &[Ty],
        ret_ty: &Ty,
        reads_list: &[String],
        eff_list: &[String],
        in_const_ctx: bool,
    ) {
        self.rebound_slice_roots.clear();
        self.move_states.clear();
        self.loop_outer_live_stack.clear();
        self.loop_break_moves_stack.clear();

        let allowed_effects: HashSet<String> = eff_list.iter().cloned().collect();
        let allowed_reads: HashSet<String> = reads_list.iter().cloned().collect();
        let ret_ty = ret_ty.clone();

        if f.is_async {
            for (p, pty) in f.params.iter().zip(param_tys.iter()) {
                if pty.contains_state_or_sm(self.tables()) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ASYNC_FORBIDDEN_STATE_OR_SM",
                            "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
                            &self.file,
                            p.span,
                        )
                        .with_arg("context", &f.name)
                        .with_arg("ty", self.fmt_ty(pty)),
                    );
                }
            }
            if ret_ty.contains_state_or_sm(self.tables()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_FORBIDDEN_STATE_OR_SM",
                        "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
                        &self.file,
                        f.span,
                    )
                    .with_arg("context", &f.name)
                    .with_arg("ty", self.fmt_ty(&ret_ty)),
                );
            }
        }

        let mut env: HashMap<String, VarEntry> = HashMap::new();
        let mut init_active_slices: HashMap<usize, (String, ViewKind, SliceRoots)> = HashMap::new();
        for (p, ty) in f.params.iter().zip(param_tys.iter().cloned()) {
            self.check_not_shadowing_const(&p.name, p.span);
            let vid = self.alloc_var_id();
            let roots = if let Some(vk) = self.type_view_kind(&ty) {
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
                        ty,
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
                        .with_arg("fn_name", &f.name)
                        .with_arg("param", &p.name),
                );
            }
        }

        // 收集 ensures 引用的全部 Move 形参 VarId（排除被返回值名 `result` 遮蔽的同名形参）
        let mut ensures_read_vids = HashSet::new();
        let mut param_vis = Self::visible_var_ids(&env);
        param_vis.remove("result");
        for ens in &f.ensures {
            collect_read_var_ids_in_expr(ens, &param_vis, &mut ensures_read_vids);
        }
        let ensures_param_vids: Vec<(usize, String)> = env
            .iter()
            .filter(|(_, e)| {
                ensures_read_vids.contains(&e.var_id) && e.ty.ownership_kind(self.tables()).is_move()
            })
            .map(|(n, e)| (e.var_id, n.clone()))
            .collect();

        // 前置契约 requires（纯谓词，禁副作用、禁 ? / return / break / continue、禁消费 Move 变量）
        let pure_ctx = CheckCtx {
            fn_name: f.name.clone(),
            ret_ty: ret_ty.clone(),
            allowed_effects: HashSet::new(),
            allowed_reads: allowed_reads.clone(),
            in_pure_predicate: true,
            in_contract: true,
            in_sm_guard: false,
            in_const_ctx,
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
                        .with_expected_found("Bool", self.fmt_ty(&ty)),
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

        // 后置契约 ensures（绑定 result: ret_ty，禁消费 Move 形参）
        let mut ensures_env = env.clone();
        let res_vid = self.alloc_var_id();
        self.move_states.insert(res_vid, MoveState::Live);
        ensures_env.insert(
            "result".to_string(),
            VarEntry {
                var_id: res_vid,
                ty: ret_ty.clone(),
                mutable: false,
                is_borrowed_self: false,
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
                        .with_expected_found("Bool", self.fmt_ty(&ty)),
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
            allowed_reads,
            in_pure_predicate: false,
            in_contract: false,
            in_sm_guard: false,
            in_const_ctx,
            is_async_fn: f.is_async,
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
                .with_arg("ret_ty", self.fmt_ty(&ret_ty))
                .with_symbol(&f.name)
                .with_hint_key("E_MISSING_RETURN.hint"),
            );
        }
    }

    /// 检查语句序列（可选含块尾表达式 `tail` 的读取集合），
    /// 返回 `(guaranteed_return, diverges_block)`：
    /// - `guaranteed_return`：全路径必以 `return` 退出函数（`break`/`continue` 不计入）；
    /// - `diverges_block`：全路径必跳转离开当前块（含 `return` / `break` / `continue` / `Never`，供 `ValueBlock` 定型为 `Ty::Never`）。
    pub(crate) fn check_stmts(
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
                        self.check_local_view_type(rty, *span);
                        self.check_hotfix_no_direct_state_value(rty, *span);
                        self.check_nested_containers_not_linear(rty, *span);
                        if stmt_ctx.is_async_fn && rty.contains_state_or_sm(self.tables()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_ASYNC_FORBIDDEN_STATE_OR_SM",
                                    "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("context", &stmt_ctx.fn_name)
                                .with_arg("ty", self.fmt_ty(rty)),
                            );
                        }
                    }
                    let mut val_roots = Vec::new();
                    let mut val_ty_opt = None;
                    if let Some((vty, roots)) =
                        self.check_expr(value, env, &stmt_ctx, resolved_ty.as_ref())
                    {
                        if let Some(ref expected) = resolved_ty {
                            self.check_assignable(expected, &vty, value, *span, &stmt_ctx.fn_name);
                            if let Some(vk) = self.type_view_kind(expected) {
                                // 词法作用域深度逃逸检查：`d_root <= scope_depth`
                                if roots.iter().any(|(_, _, d)| *d > stmt_ctx.scope_depth) {
                                    match vk {
                                        ViewKind::StateView => {
                                            let sk = self
                                                .extract_first_state_view_key(expected)
                                                .unwrap_or_default();
                                            self.emit_state_view_escape(&sk, *span);
                                        }
                                        ViewKind::Slice => self.emit_slice_escape(*span),
                                    }
                                }
                                val_roots = roots;
                            }
                        }
                        if vty == Ty::Never {
                            guaranteed_return = true;
                            diverges_block = true;
                        }
                        val_ty_opt = Some(vty);
                    }
                    if let Some(vname) = name {
                        self.check_not_shadowing_const(vname, *span);
                        if let Some(rty) = resolved_ty {
                            let vid = self.alloc_var_id();
                            self.move_states.insert(vid, MoveState::Live);
                            if let Some(vk) = self.type_view_kind(&rty) {
                                cur_active_slices.insert(vid, (vname.clone(), vk, val_roots.clone()));
                            }
                            env.insert(
                                vname.clone(),
                                VarEntry {
                                    var_id: vid,
                                    ty: rty,
                                    mutable: *mutable,
                                    is_borrowed_self: false,
                                    scope_depth: stmt_ctx.scope_depth,
                                    slice_roots: val_roots,
                                },
                            );
                        }
                    } else {
                        // `let _: MoveTy = expr;` 显式消费并销毁（`std::mem::drop::<T>(expr)`）
                        let drop_ty = resolved_ty.as_ref().or(val_ty_opt.as_ref());
                        if drop_ty
                            .is_some_and(|t| t.ownership_kind(self.tables()).is_move())
                        {
                            self.info.move_drop_exprs.insert(value.id);
                        }
                    }
                }
                Stmt::Assign {
                    target,
                    value,
                    span,
                } => {
                    // 按 Rust 真实求值顺序：先求值右侧 `value`，再求值左侧 `target`（含其下标）并写入。
                    let expected_target_ty = self.peek_place_ty(target, env, &stmt_ctx);
                    let mut val_ctx = stmt_ctx.clone();
                    collect_read_var_ids_in_assign_target_indices(
                        target,
                        &vis,
                        &mut val_ctx.future_reads,
                    );
                    let val_res =
                        self.check_expr(value, env, &val_ctx, expected_target_ty.as_ref());

                    // 右侧求值可能重绑外部 mut 视图，同步重绑表并冻结右侧产出的临时视图后再检验左值
                    let mut lhs_ctx = stmt_ctx.clone();
                    self.sync_env_active_slices(env, &mut lhs_ctx.active_slices);
                    if let Some((ref vty, ref roots)) = val_res {
                        self.freeze_if_slice(&mut lhs_ctx, vty, roots);
                    }
                    let mut lhs_reads = stmt_ctx.future_reads.clone();
                    collect_read_var_ids_in_assign_target_indices(target, &vis, &mut lhs_reads);
                    let (target_ty, _) =
                        self.check_lvalue_mutable(target, env, &lhs_ctx, &lhs_reads, true);

                    let mut val_roots = Vec::new();
                    if let Some((vty, roots)) = val_res {
                        if let Some(ref tty) = target_ty {
                            self.check_assignable(tty, &vty, value, *span, &stmt_ctx.fn_name);
                            if let Some(vk) = self.type_view_kind(tty) {
                                if let ExprKind::Ident(ref vname) = target.kind {
                                    if let Some(entry) = env.get(vname) {
                                        if roots.iter().any(|(_, _, d)| *d > entry.scope_depth) {
                                            match vk {
                                                ViewKind::StateView => {
                                                    let sk = self
                                                        .extract_first_state_view_key(tty)
                                                        .unwrap_or_default();
                                                    self.emit_state_view_escape(&sk, *span);
                                                }
                                                ViewKind::Slice => self.emit_slice_escape(*span),
                                            }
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
                    // 仅对裸变量整体重赋执行 Move 复活与非逃逸视图重绑更新（字段/下标投影不复活根变量）
                    if let ExprKind::Ident(ref vname) = target.kind {
                        if let Some((vid, decl_depth, vk_opt)) = env.get(vname).map(|e| {
                            (e.var_id, e.scope_depth, self.type_view_kind(&e.ty))
                        }) {
                            self.move_states.insert(vid, MoveState::Live);
                            if let Some(vk) = vk_opt {
                                if let Some(entry) = env.get_mut(vname) {
                                    if stmt_ctx.scope_depth == decl_depth {
                                        entry.slice_roots = val_roots.clone();
                                        self.rebound_slice_roots.remove(&vid);
                                        cur_active_slices.insert(vid, (vname.clone(), vk, val_roots));
                                    } else {
                                        let prev_roots = entry.slice_roots.clone();
                                        self.record_rebound_slice_roots(vid, &prev_roots);
                                        self.record_rebound_slice_roots(vid, &val_roots);
                                        let merged = self.effective_slice_roots(vid, &val_roots);
                                        entry.slice_roots = merged.clone();
                                        cur_active_slices.insert(vid, (vname.clone(), vk, merged));
                                    }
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
                        true,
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
                                .with_arg("found", format!("{}..{}", self.fmt_ty(&sty), self.fmt_ty(&ety))),
                            );
                        } else {
                            iter_ty = sb;
                        }
                    }
                    let pre_loop_moves = self.move_states.clone();
                    let outer_live: Vec<(usize, String)> = env
                        .iter()
                        .filter(|(_, e)| {
                            e.ty.ownership_kind(self.tables()).is_move()
                                && self
                                    .move_states
                                    .get(&e.var_id)
                                    .copied()
                                    .unwrap_or(MoveState::Live)
                                    == MoveState::Live
                        })
                        .map(|(n, e)| (e.var_id, n.clone()))
                        .collect();

                    let mut loop_ctx = stmt_ctx.clone();
                    loop_ctx.loop_depth += 1;
                    loop_ctx.scope_depth += 1;
                    self.premerge_loop_slice_rebinds(
                        body,
                        env,
                        var.as_deref(),
                        &mut loop_ctx.active_slices,
                    );
                    loop_ctx.future_reads.extend(loop_body_reads);
                    let mut loop_env = env.clone();
                    if let Some(vname) = var {
                        self.check_not_shadowing_const(vname, *span);
                        let vid = self.alloc_var_id();
                        self.move_states.insert(vid, MoveState::Live);
                        loop_env.insert(
                            vname.clone(),
                            VarEntry {
                                var_id: vid,
                                ty: iter_ty,
                                mutable: false,
                                is_borrowed_self: false,
                                scope_depth: loop_ctx.scope_depth,
                                slice_roots: vec![],
                            },
                        );
                    }
                    self.loop_outer_live_stack.push(outer_live.clone());
                    self.loop_break_moves_stack.push(Vec::new());
                    let (_, body_div) =
                        self.check_stmts(&body.stmts, None, &mut loop_env, &loop_ctx);
                    self.loop_outer_live_stack.pop();
                    let break_moves = self.loop_break_moves_stack.pop().unwrap_or_default();
                    if !body_div {
                        self.check_loop_backedge_moves(&outer_live, *span);
                    }
                    let mut merged_after = pre_loop_moves;
                    if !body_div {
                        merged_after = merge_move_maps(&merged_after, &self.move_states);
                    }
                    for bm in break_moves {
                        merged_after = merge_move_maps(&merged_after, &bm);
                    }
                    self.move_states = merged_after;
                    self.merge_outer_slice_roots(env, &mut cur_active_slices, &loop_env);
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

                    // 冻结迭代源根变量（若根变量为 StateView/Slice 则同时冻结其底层源根）
                    for (rvid, _, _) in self.derive_view_roots(iter, env, &stmt_ctx) {
                        if rvid != 0 {
                            loop_ctx.for_frozen_roots.insert(rvid);
                        }
                    }

                    let mut iter_ctx = stmt_ctx.clone();
                    iter_ctx.future_reads.extend(loop_body_reads);
                    let mut elem_ty = Ty::i64();
                    // 容器（Array/Slice/RingBuf）借用迭代不消费；拥有型一等值迭代器直接消费驱动
                    let is_owned_iter_place = self
                        .peek_place_ty(iter, env, &iter_ctx)
                        .is_some_and(|pt| match pt.strip_refinement() {
                            Ty::Iter(p) => !p.is_borrowed(),
                            other => self.type_implements_trait("Iterator", &other),
                        });
                    if let Some((ity, roots)) =
                        self.check_expr_mode(iter, env, &iter_ctx, None, is_owned_iter_place)
                    {
                        for (rvid, _, _) in &roots {
                            if *rvid != 0 {
                                loop_ctx.for_frozen_roots.insert(*rvid);
                            }
                        }
                        if matches!(ity, Ty::Slice(_))
                            || matches!(&ity, Ty::Iter(p) if p.is_borrowed())
                        {
                            loop_ctx.in_slice_for_loop = true;
                        }
                        match ity {
                            Ty::Array(et, _) | Ty::Slice(et) | Ty::RingBuf(et, _) => {
                                if var.is_some() && et.ownership_kind(self.tables()).is_move() {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_MOVE_OUT_OF_CONTAINER",
                                            "E_MOVE_OUT_OF_CONTAINER.msg",
                                            &self.file,
                                            *span,
                                        )
                                        .with_arg("ty", self.fmt_ty(&et)),
                                    );
                                }
                                elem_ty = *et;
                            }
                            Ty::HotList(et) => {
                                elem_ty = *et;
                            }
                            Ty::Iter(pipe) => {
                                if !pipe.is_borrowed() {
                                    self.register_owned_iter_recursive(&pipe);
                                }
                                elem_ty = pipe.item_ty();
                            }
                            other => {
                                if let Some(pipe) = self.extract_iter_pipe(&other) {
                                    elem_ty = pipe.item_ty();
                                } else {
                                    self.diags.push(
                                        Diagnostic::error_key(
                                            "E_TYPE_MISMATCH",
                                            "E_TYPE_MISMATCH.assign.msg",
                                            &self.file,
                                            *span,
                                        )
                                        .with_arg("context", "for iterator")
                                        .with_arg("expected", "Array | Slice | RingBuf | Iterator")
                                        .with_arg("found", self.fmt_ty(&other)),
                                    );
                                }
                            }
                        }
                    }
                    let pre_loop_moves = self.move_states.clone();
                    let outer_live: Vec<(usize, String)> = env
                        .iter()
                        .filter(|(_, e)| {
                            e.ty.ownership_kind(self.tables()).is_move()
                                && self
                                    .move_states
                                    .get(&e.var_id)
                                    .copied()
                                    .unwrap_or(MoveState::Live)
                                    == MoveState::Live
                        })
                        .map(|(n, e)| (e.var_id, n.clone()))
                        .collect();

                    let mut loop_env = env.clone();
                    if let Some(vname) = var {
                        self.check_not_shadowing_const(vname, *span);
                        let vid = self.alloc_var_id();
                        self.move_states.insert(vid, MoveState::Live);
                        loop_env.insert(
                            vname.clone(),
                            VarEntry {
                                var_id: vid,
                                ty: elem_ty,
                                mutable: false,
                                is_borrowed_self: false,
                                scope_depth: loop_ctx.scope_depth,
                                slice_roots: vec![],
                            },
                        );
                    }
                    self.loop_outer_live_stack.push(outer_live.clone());
                    self.loop_break_moves_stack.push(Vec::new());
                    let (_, body_div) =
                        self.check_stmts(&body.stmts, None, &mut loop_env, &loop_ctx);
                    self.loop_outer_live_stack.pop();
                    let break_moves = self.loop_break_moves_stack.pop().unwrap_or_default();
                    if !body_div {
                        self.check_loop_backedge_moves(&outer_live, *span);
                    }
                    let mut merged_after = pre_loop_moves;
                    if !body_div {
                        merged_after = merge_move_maps(&merged_after, &self.move_states);
                    }
                    for bm in break_moves {
                        merged_after = merge_move_maps(&merged_after, &bm);
                    }
                    self.move_states = merged_after;
                    self.merge_outer_slice_roots(env, &mut cur_active_slices, &loop_env);
                }
                Stmt::Break { span } => {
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
                    } else if let Some(breaks) = self.loop_break_moves_stack.last_mut() {
                        breaks.push(self.move_states.clone());
                    }
                    diverges_block = true;
                }
                Stmt::Continue { span } => {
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
                    } else if let Some(outer_live) = self.loop_outer_live_stack.last().cloned() {
                        self.check_loop_backedge_moves(&outer_live, *span);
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
                    self.check_ensures_params_still_live(&stmt_ctx, *span);
                    guaranteed_return = true;
                    diverges_block = true;
                }
                Stmt::Expr { value, span } => {
                    if let Some((vty, _)) = self.check_expr(value, env, &stmt_ctx, None) {
                        if vty == Ty::Never {
                            guaranteed_return = true;
                            diverges_block = true;
                        } else {
                            self.warn_if_unused_iterator(&vty, *span);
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
        active_slices: &mut HashMap<usize, (String, ViewKind, SliceRoots)>,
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
                    .with_expected_found("Bool", self.fmt_ty(&cty)),
                );
            }
        }
        let pre_moves = self.move_states.clone();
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
                    self.warn_if_unused_iterator(&tty, tail.span);
                    self.check_assignable(&Ty::Unit, &tty, tail, tail.span, "if stmt");
                }
            }
        }
        let then_moves = self.move_states.clone();
        self.move_states = pre_moves.clone();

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
                            self.warn_if_unused_iterator(&ety, tail.span);
                            self.check_assignable(&Ty::Unit, &ety, tail, tail.span, "if stmt");
                        }
                    }
                }
                self.merge_outer_slice_roots(env, active_slices, &else_env);
                (eret, ediv)
            }
            Some(ElseBranch::ElseIf(inner)) => {
                let mut else_env = env.clone();
                let mut else_active = active_slices.clone();
                let res = self.check_if_stmt(inner, &mut else_env, &mut else_active, ctx);
                self.merge_outer_slice_roots(env, active_slices, &else_env);
                res
            }
        };
        let else_moves = self.move_states.clone();
        self.move_states = match (then_div, else_div) {
            (false, false) => merge_move_maps(&then_moves, &else_moves),
            (false, true) => then_moves,
            (true, false) => else_moves,
            (true, true) => pre_moves,
        };
        self.merge_outer_slice_roots(env, active_slices, &then_env);
        (then_ret && else_ret, then_div && else_div)
    }

    /// 提取左值/路径表达式的根局部变量或状态机字段槽位 `(var_id, name, scope_depth)`（若有）。
    pub(crate) fn expr_root_var(
        &self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<SliceRoot> {
        match &expr.kind {
            ExprKind::Ident(name) => env
                .get(name)
                .map(|e| (e.var_id, name.clone(), e.scope_depth)),
            ExprKind::SelfVal => env
                .get("self")
                .map(|e| (e.var_id, "self".to_string(), e.scope_depth)),
            ExprKind::StateField { field } => ctx
                .state_field_vids
                .and_then(|m| m.get(field))
                .map(|&vid| (vid, format!("state.{field}"), 0)),
            ExprKind::EventField { field } => ctx
                .event_field_vids
                .and_then(|m| m.get(field))
                .map(|&vid| (vid, format!("event.{field}"), 0)),
            ExprKind::FieldAccess { base, .. } | ExprKind::Index { base, .. } => {
                self.expr_root_var(base, env, ctx)
            }
            _ => None,
        }
    }

    /// 只读前瞻左值路径的期望类型（不求值下标表达式、不产出诊断），用于赋值双向传播与 `match` 读写预判。
    pub(crate) fn peek_place_ty(
        &self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> Option<Ty> {
        match &expr.kind {
            ExprKind::Ident(name) => env.get(name).map(|e| e.ty.clone()),
            ExprKind::SelfVal => env.get("self").map(|e| e.ty.clone()),
            ExprKind::StateField { field } => {
                ctx.state_fields.and_then(|(_, fs)| fs.get(field).cloned())
            }
            ExprKind::EventField { field } => {
                ctx.event_fields.and_then(|(_, fs)| fs.get(field).cloned())
            }
            ExprKind::FieldAccess { base, field } => {
                let bty = self.peek_place_ty(base, env, ctx)?;
                match bty {
                    Ty::Struct(sname) => self
                        .info
                        .structs
                        .get(&sname)
                        .and_then(|sd| sd.fields.iter().find(|(n, _)| n == field))
                        .map(|(_, t)| t.clone()),
                    Ty::StateBlock(sname) | Ty::StateView(sname) => self
                        .info
                        .state_blocks
                        .get(&sname)
                        .and_then(|sb| sb.fields.iter().find(|(n, _)| n == field))
                        .map(|(_, t)| t.clone()),
                    _ => None,
                }
            }
            ExprKind::Index { base, .. } => match self.peek_place_ty(base, env, ctx)? {
                Ty::Array(et, _) | Ty::Slice(et) => Some(*et),
                _ => None,
            },
            _ => None,
        }
    }

    /// 校验赋值目标或可变方法接收者：必须为 `let mut` 为根、不穿越 `StateView`/`Slice`，且未被活跃视图、`for` 迭代或同表达式借用冻结。
    /// `allow_whole_var_revive` 为 `true` 时，裸变量整体赋值允许覆盖已 Move 变量（并由调用方复活）。
    pub(crate) fn check_lvalue_mutable(
        &mut self,
        target: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        live_reads: &HashSet<usize>,
        allow_whole_var_revive: bool,
    ) -> (Option<Ty>, bool) {
        let is_bare_ident = matches!(target.kind, ExprKind::Ident(_) | ExprKind::SelfVal);
        let Some((ty, crossed_view, root_info_opt)) = self.inspect_place(target, env, ctx) else {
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
        if let Some(vk) = crossed_view {
            match vk {
                ViewKind::StateView => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_STATE_VIEW_IMMUTABLE",
                            "E_STATE_VIEW_IMMUTABLE.msg",
                            &self.file,
                            target.span,
                        )
                        .with_arg("name", Self::format_place_label(target)),
                    );
                }
                ViewKind::Slice => {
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
                }
            }
            return (Some(ty), false);
        }
        let Some(entry) = env.get(&root_name) else {
            return (Some(ty), false);
        };
        // 若不是裸变量整体复活（例如 `s.f = v` 或 `rb.try_push(...)`），根变量此时必须仍处于 Live 态
        if !(is_bare_ident && allow_whole_var_revive)
            && entry.ty.ownership_kind(self.tables()).is_move()
        {
            if let Some(moved_sp) = self
                .move_states
                .get(&root_vid)
                .copied()
                .and_then(MoveState::moved_span)
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_USE_AFTER_MOVE",
                        "E_USE_AFTER_MOVE.msg",
                        &self.file,
                        target.span,
                    )
                    .with_arg("name", &root_name)
                    .with_arg("moved_line", moved_sp.line.to_string())
                    .with_hint_key("E_USE_AFTER_MOVE.hint"),
                );
            }
        }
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

        // 2. 按唯一 VarId 检查是否被 `for` 迭代冻结、被同表达式求值栈临时视图冻结，或被仍活跃的非逃逸视图冻结
        let is_rebinding_view_itself = is_bare_ident && self.type_contains_view(&entry.ty);
        let mut aliased = false;
        if !is_rebinding_view_itself {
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
            } else if let Some((_, view_lbl, _)) = ctx
                .temp_frozen_roots
                .iter()
                .find(|(vid, _, vk)| *vid == root_vid && *vk == ViewKind::StateView)
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_STATE_VIEW_ALIAS_MUTATION",
                        "E_STATE_VIEW_ALIAS_MUTATION.msg",
                        &self.file,
                        target.span,
                    )
                    .with_arg("name", &root_name)
                    .with_arg("view", view_lbl),
                );
                aliased = true;
            } else if let Some((_, slice_lbl, _)) = ctx
                .temp_frozen_roots
                .iter()
                .find(|(vid, _, _)| *vid == root_vid)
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
                aliased = self.check_active_view_conflict(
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

    /// 检验左值路径并返回 `(结果类型, 穿越的只读视图种类, Option<(根 VarId, 根变量名)>)`。
    fn inspect_place(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> PlaceInspectRes {
        match &expr.kind {
            ExprKind::SelfVal => {
                let Some(entry) = env.get("self") else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_IDENT",
                            "E_UNKNOWN_IDENT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", "self")
                        .with_symbol("self"),
                    );
                    return None;
                };
                self.info.expr_tys.insert(expr.id, entry.ty.clone());
                Some((entry.ty.clone(), None, Some((entry.var_id, "self".to_string()))))
            }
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
                Some((entry.ty.clone(), None, Some((entry.var_id, name.clone()))))
            }
            ExprKind::FieldAccess { base, field } => {
                let (bty, crossed, root) = self.inspect_place(base, env, ctx)?;
                let next_crossed = match (&bty, crossed) {
                    (Ty::StateView(_), _) => Some(ViewKind::StateView),
                    (_, other) => other,
                };
                let fty = self.resolve_field_access(&bty, field, expr.span)?;
                self.info.expr_tys.insert(expr.id, fty.clone());
                Some((fty, next_crossed, root))
            }
            ExprKind::Index { base, index } => {
                let base_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[index]);
                let (bty, crossed, root) = self.inspect_place(base, env, &base_ctx)?;
                let mut idx_ctx = ctx.clone();
                if let Some((rvid, ref rname)) = root {
                    idx_ctx
                        .temp_frozen_roots
                        .push((rvid, rname.clone(), ViewKind::Slice));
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
                        let next_crossed = crossed.or(Some(ViewKind::Slice));
                        Some((*et, next_crossed, root))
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
                            .with_arg("found", self.fmt_ty(&other)),
                        );
                        None
                    }
                }
            }
            _ => {
                let (ty, _) = self.check_expr(expr, env, ctx, None)?;
                Some((ty, None, None))
            }
        }
    }

    fn resolve_field_access(&mut self, base_ty: &Ty, field: &str, span: Span) -> Option<Ty> {
        match base_ty {
            Ty::Struct(sname) => {
                if let Some(sd) = self.info.structs.get(sname).cloned() {
                    if let Some((idx, (_, fty))) =
                        sd.fields.iter().enumerate().find(|(_, (fnm, _))| fnm == field)
                    {
                        let fvis = sd.field_vis.get(idx).copied().unwrap_or(Visibility::Pub);
                        self.check_field_visibility(sname, field, fvis, span);
                        return Some(fty.clone());
                    }
                    let dn = self.display_key(sname);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_FIELD",
                            "E_UNKNOWN_FIELD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", &dn)
                        .with_arg("field", field)
                        .with_symbol(format!("{dn}.{field}")),
                    );
                    return None;
                }
            }
            Ty::StateBlock(sname) | Ty::StateView(sname) => {
                if let Some(sb) = self.info.state_blocks.get(sname).cloned() {
                    if let Some((idx, (_, fty))) =
                        sb.fields.iter().enumerate().find(|(_, (fnm, _))| fnm == field)
                    {
                        let fvis = sb.field_vis.get(idx).copied().unwrap_or(Visibility::Pub);
                        self.check_field_visibility(sname, field, fvis, span);
                        return Some(fty.clone());
                    }
                    let dn = self.display_key(sname);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_FIELD",
                            "E_UNKNOWN_FIELD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", &dn)
                        .with_arg("field", field)
                        .with_symbol(format!("{dn}.{field}")),
                    );
                    return None;
                }
            }
            _ => {}
        }
        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_FIELD", "E_UNKNOWN_FIELD.msg", &self.file, span)
                .with_arg("ty", self.fmt_ty(base_ty))
                .with_arg("field", field),
        );
        None
    }

    /// 判断表达式是否为纯无后缀整数字面量或其纯算术/取负树（支撑双向整型上下文推导）。
    pub(crate) fn is_contextual_int_expr(expr: &Expr) -> bool {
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
                    } else if let Some(uname) = self.scope.active_unit_suffixes.get(suf).cloned() {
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
                                    .with_arg("unit", self.display_key(&u.name)),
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
                let Some(uname) = self.scope.active_unit_suffixes.get(suffix).cloned() else {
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
                            .with_arg("unit", self.display_key(&u.name)),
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

    pub(crate) fn check_assignable(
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
            .with_arg("expected", self.fmt_ty(expected))
            .with_arg("found", self.fmt_ty(found))
            .with_symbol(context)
            .with_expected_found(self.fmt_ty(expected), self.fmt_ty(found)),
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
                    .with_arg("expected", self.fmt_ty(a))
                    .with_arg("found", self.fmt_ty(b))
                    .with_expected_found(self.fmt_ty(a), self.fmt_ty(b)),
                );
                a.clone()
            }
        }
    }

    /// 对二元操作数对执行双向期望类型传播（强制剥离精化区间，避免 `x: I32<5..=10>; x + 1` 误报），
    /// 并维护同表达式左到右求值的视图读集与临时借用冻结；`consume_operands` 控制是否消费 Move 操作数。
    #[allow(clippy::too_many_arguments)]
    fn check_binary_pair_contextual(
        &mut self,
        left: &Expr,
        right: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        same_type_sides: bool,
        expected: Option<&Ty>,
        consume_operands: bool,
    ) -> (Option<Ty>, Option<Ty>) {
        if Self::is_contextual_int_expr(left) && Self::is_contextual_int_expr(right) {
            let exp_int = expected.and_then(|t| match t.strip_refinement() {
                Ty::Int { width, .. } => Some(Ty::Int { width, range: None }),
                _ => None,
            });
            let lty = self
                .check_expr_mode(left, env, ctx, exp_int.as_ref(), consume_operands)
                .map(|(t, _)| t);
            let rty = self
                .check_expr_mode(right, env, ctx, exp_int.as_ref(), consume_operands)
                .map(|(t, _)| t);
            return (lty, rty);
        }
        if Self::is_contextual_int_expr(left) && !Self::is_contextual_int_expr(right) {
            let rty = self
                .check_expr_mode(right, env, ctx, None, consume_operands)
                .map(|(t, _)| t);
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
                .check_expr_mode(left, env, ctx, l_exp.as_ref(), consume_operands)
                .map(|(t, _)| t);
            (lty, rty)
        } else {
            let left_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[right]);
            let left_res = self.check_expr_mode(left, env, &left_ctx, None, consume_operands);
            let mut right_ctx = ctx.clone();
            let lty = left_res.map(|(t, roots)| {
                self.freeze_if_slice(&mut right_ctx, &t, &roots);
                if !consume_operands && t.ownership_kind(self.tables()).is_move() {
                    for (rvid, rname, _) in self.derive_view_roots(left, env, ctx) {
                        if rvid != 0 {
                            right_ctx
                                .temp_frozen_roots
                                .push((rvid, rname, ViewKind::Slice));
                        }
                    }
                }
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
                .check_expr_mode(right, env, &right_ctx, r_exp.as_ref(), consume_operands)
                .map(|(t, _)| t);
            (lty, rty)
        }
    }

    pub(crate) fn check_expr(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        self.check_expr_mode(expr, env, ctx, expected, true)
    }

    pub(crate) fn check_expr_borrowed(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        self.check_expr_mode(expr, env, ctx, expected, false)
    }

    fn check_expr_mode(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
        consume: bool,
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
            ExprKind::Ident(name) => match env.get(name).cloned() {
                Some(entry) => {
                    self.check_var_use_or_move(expr.id, name, &entry, expr.span, ctx, consume);
                    let roots = if self.type_contains_view(&entry.ty) {
                        self.effective_slice_roots(entry.var_id, &entry.slice_roots)
                    } else {
                        vec![]
                    };
                    Some((entry.ty, roots))
                }
                None => {
                    if let Some(ty) =
                        self.try_resolve_const_value_ref(expr.id, std::slice::from_ref(name), expr.span)
                    {
                        Some((ty, vec![]))
                    } else {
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
                match fields.get(field).cloned() {
                    Some(ty) => {
                        let slot_key = format!("state.{field}");
                        let vid = ctx
                            .state_field_vids
                            .and_then(|m| m.get(field))
                            .copied()
                            .unwrap_or(0);
                        self.check_sm_slot_use_or_move(
                            expr.id, vid, &slot_key, &ty, expr.span, ctx, consume,
                        );
                        Some((ty, vec![]))
                    }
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
                match fields.get(field).cloned() {
                    Some(ty) => {
                        let slot_key = format!("event.{field}");
                        let vid = ctx
                            .event_field_vids
                            .and_then(|m| m.get(field))
                            .copied()
                            .unwrap_or(0);
                        self.check_sm_slot_use_or_move(
                            expr.id, vid, &slot_key, &ty, expr.span, ctx, consume,
                        );
                        Some((ty, vec![]))
                    }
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
                let (bty, _) = self.check_expr_borrowed(base, env, ctx, None)?;
                let fty = self.resolve_field_access(&bty, field, expr.span)?;
                let rooted_in_view =
                    matches!(bty, Ty::StateView(_)) || self.expr_is_rooted_in_state_view(base, env);
                let rooted_in_borrowed_self = self
                    .expr_root_var(base, env, ctx)
                    .and_then(|(_, rname, _)| env.get(&rname))
                    .is_some_and(|e| e.is_borrowed_self);
                if consume {
                    if fty.ownership_kind(self.tables()).is_move() {
                        if rooted_in_borrowed_self {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_MOVE_OUT_OF_BORROWED_SELF",
                                    "E_MOVE_OUT_OF_BORROWED_SELF.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg(
                                    "detail",
                                    format!("cannot move field `{}` out of read-only `self`", Self::format_place_label(expr)),
                                ),
                            );
                        } else if rooted_in_view {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_STATE_VIEW_IMMUTABLE",
                                    "E_STATE_VIEW_IMMUTABLE.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("name", Self::format_place_label(expr)),
                            );
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_PARTIAL_MOVE_FORBIDDEN",
                                    "E_PARTIAL_MOVE_FORBIDDEN.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("path", Self::format_place_label(expr))
                                .with_arg("ty", self.fmt_ty(&fty))
                                .with_hint_key("E_PARTIAL_MOVE_FORBIDDEN.hint"),
                            );
                        }
                    } else if !rooted_in_view {
                        self.check_hotfix_no_direct_state_value(&fty, expr.span);
                    }
                }
                Some((fty, vec![]))
            }
            ExprKind::Index { base, index } => {
                let base_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[index]);
                let (bty, broots) = self.check_expr_borrowed(base, env, &base_ctx, None)?;
                let mut idx_ctx = ctx.clone();
                self.freeze_if_slice(&mut idx_ctx, &bty, &broots);
                if matches!(bty, Ty::Array(_, _)) {
                    for (rvid, rname, _) in self.derive_view_roots(base, env, ctx) {
                        if rvid != 0 {
                            idx_ctx
                                .temp_frozen_roots
                                .push((rvid, rname, ViewKind::Slice));
                        }
                    }
                }
                if let Some((ity, _)) = self.check_expr(index, env, &idx_ctx, Some(&Ty::u64())) {
                    self.check_assignable(&Ty::u64(), &ity, index, index.span, "index");
                }
                match bty {
                    Ty::Array(et, _) | Ty::Slice(et) => {
                        if consume && et.ownership_kind(self.tables()).is_move() {
                            if self.expr_is_rooted_in_state_view(base, env) {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_STATE_VIEW_IMMUTABLE",
                                        "E_STATE_VIEW_IMMUTABLE.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("name", Self::format_place_label(expr)),
                                );
                            } else {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_MOVE_OUT_OF_CONTAINER",
                                        "E_MOVE_OUT_OF_CONTAINER.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("ty", self.fmt_ty(&et)),
                                );
                            }
                        }
                        Some((*et, vec![]))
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
                            .with_arg("found", self.fmt_ty(&other)),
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
                // `?` 早返回会直接跳出函数体并进入 `ensures` 断言校验，必须核验 `ensures` 引用的 Move 形参此时仍存活
                self.check_ensures_params_still_live(ctx, expr.span);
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
                                .with_arg("found", self.fmt_ty(&ctx.ret_ty)),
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
                                    .with_arg(
                                        "expected",
                                        format!("Result<..., {}>", self.fmt_ty(&err_ty)),
                                    )
                                    .with_arg("found", self.fmt_ty(&ctx.ret_ty)),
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
                            .with_arg("ty", self.fmt_ty(&other)),
                        );
                        None
                    }
                }
            }
            ExprKind::FnCall {
                callee,
                type_args,
                args,
            } => {
                let before_diags = self.diags.len();
                if let Some((fn_key, SymKind::Fn)) =
                    self.resolve_symbol_head(std::slice::from_ref(callee), expr.span)
                {
                    if self.info.generic_fns.contains_key(&fn_key) {
                        self.check_generic_fn_call(
                            expr.id, &fn_key, callee, type_args, args, expr.span, env, ctx,
                        )
                    } else {
                        if !type_args.is_empty() {
                            self.emit_invalid_path_type_args(
                                callee,
                                "no type arguments",
                                type_args.len(),
                                expr.span,
                            );
                        }
                        self.check_fn_call_resolved(
                            expr.id, &fn_key, callee, args, expr.span, env, ctx,
                        )
                    }
                } else {
                    if self.diags.len() == before_diags {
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
                    }
                    None
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.check_method_or_effect_call(expr.id, receiver, method, args, expr.span, env, ctx),
            ExprKind::PathValue { path, type_args } => {
                self.check_path_value(expr.id, path, type_args, expr.span, expected)
            }
            ExprKind::PathCall {
                path,
                type_args,
                turbofish,
                args,
            } => self.check_path_call(
                expr.id, path, type_args, turbofish, args, expr.span, env, ctx, expected,
            ),
            ExprKind::PathStruct {
                path,
                type_args,
                fields,
            } => self.check_path_struct(expr.id, path, type_args, fields, expr.span, env, ctx),
            ExprKind::StructLit { name, fields } => {
                self.check_struct_lit(expr.id, name, fields, expr.span, env, ctx)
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
                self.check_no_view_escape(&et, expr.span);
                self.check_container_elem_not_linear(&et, expr.span);
                self.check_hotfix_no_direct_state_value(&et, expr.span);
                let arr_ty = Ty::Array(Box::new(et), elems.len());
                self.check_stack_size(&arr_ty, expr.span);
                Some((arr_ty, vec![]))
            }
            ExprKind::ArrayRepeat { init, count } => {
                let count_val = self.resolve_const_cap(count, "Array", MAX_CONTAINER_CAP)?;
                self.info.resolved_const_caps.insert(expr.id, count_val);
                let exp_elem = match expected {
                    Some(Ty::Array(et, _)) => Some(et.as_ref()),
                    _ => None,
                };
                let (et, _) = self.check_expr(init, env, ctx, exp_elem)?;
                let final_et = exp_elem.cloned().unwrap_or_else(|| et.strip_refinement());
                if let Some(ex) = exp_elem {
                    self.check_assignable(ex, &et, init, init.span, "array repeat");
                }
                self.check_no_view_escape(&final_et, expr.span);
                self.check_container_elem_not_linear(&final_et, expr.span);
                self.check_hotfix_no_direct_state_value(&final_et, expr.span);
                if count_val >= 2 && final_et.ownership_kind(self.tables()).is_move() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_MOVE_IN_ARRAY_REPEAT",
                            "E_MOVE_IN_ARRAY_REPEAT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("ty", self.fmt_ty(&final_et)),
                    );
                }
                let arr_ty = Ty::Array(Box::new(final_et), count_val);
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
                                        .with_arg("ty", self.display_key(&name)),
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
                            let fs = self.fmt_ty(&other);
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.neg.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", &fs)
                                .with_expected_found("signed Int | Fixed | Bps", fs),
                            );
                            None
                        }
                    },
                    UnaryOp::Not => {
                        if ity == Ty::Bool {
                            Some((Ty::Bool, vec![]))
                        } else {
                            let fs = self.fmt_ty(&ity);
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.not.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", &fs)
                                .with_expected_found("Bool", fs),
                            );
                            None
                        }
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                self.check_binary(expr.id, *op, left, right, expr.span, env, ctx, expected)
            }
            ExprKind::If(node) => self.check_if_expr(node, env, ctx, expected),
            ExprKind::Match { scrutinee, arms } => {
                let (ty_opt, roots, _, _) =
                    self.check_match(expr.id, scrutinee, arms, expr.span, env, ctx, expected, true);
                ty_opt.map(|t| (t, roots))
            }
            ExprKind::Block(blk) => self.check_value_block(blk, env, ctx, expected),
            ExprKind::Await { call } => {
                if ctx.in_const_ctx {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONST_FN_ASYNC_FORBIDDEN",
                            "E_CONST_FN_ASYNC_FORBIDDEN.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", &ctx.fn_name),
                    );
                } else if ctx.state_fields.is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ASYNC_IN_STATE_MODULE",
                            "E_ASYNC_IN_STATE_MODULE.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("context", &ctx.fn_name),
                    );
                } else if !ctx.is_async_fn || ctx.in_pure_predicate {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_AWAIT_IN_SYNC_FN",
                            "E_AWAIT_IN_SYNC_FN.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("context", &ctx.fn_name),
                    );
                }
                if ctx.in_slice_for_loop {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE",
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", "for Slice"),
                    );
                }
                if ctx.has_temp_view_in_expr {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE",
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", "<expr>"),
                    );
                }
                let mut held: Vec<String> = ctx
                    .active_slices
                    .iter()
                    .filter(|(vid, _)| ctx.future_reads.contains(vid))
                    .map(|(_, (name, _, _))| name.clone())
                    .collect();
                held.sort();
                held.dedup();
                for vname in held {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE",
                            "E_AWAIT_HOLDING_VIEW_OR_SLICE.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", &vname),
                    );
                }
                let mut call_ctx = ctx.clone();
                call_ctx.direct_await_expr_id = Some(call.id);
                self.check_expr(call, env, &call_ctx, expected)
            }
            ExprKind::With(w) => self.check_with_expr(expr.id, w, expr.span, env, ctx, expected),
            ExprKind::Range { .. } => {
                self.diags.push(Diagnostic::error_key(
                    "E_RANGE_REQUIRES_ITER",
                    "E_RANGE_REQUIRES_ITER.msg",
                    &self.file,
                    expr.span,
                ));
                None
            }
            ExprKind::SelfVal => match env.get("self").cloned() {
                Some(entry) => {
                    self.check_var_use_or_move(expr.id, "self", &entry, expr.span, ctx, consume);
                    Some((entry.ty, vec![]))
                }
                None => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_IDENT",
                            "E_UNKNOWN_IDENT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", "self")
                        .with_symbol("self"),
                    );
                    None
                }
            },
            ExprKind::Format { args } => self.check_format_expr(expr.id, args, expr.span, env, ctx),
            ExprKind::EmbedBytes { args } => {
                self.check_embed_expr(expr.id, args, false, expr.span)
            }
            ExprKind::EmbedStr { args } => self.check_embed_expr(expr.id, args, true, expr.span),
        };

        if let Some((ref ty, _)) = res {
            if ctx.in_const_ctx
                && !matches!(expr.kind, ExprKind::Ident(_))
                && (ty.contains_state_or_sm(self.tables())
                    || matches!(ty.strip_refinement(), Ty::StateView(_)))
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                        &self.file,
                        expr.span,
                    )
                    .with_arg("context", &ctx.fn_name)
                    .with_arg("detail", format!("cold state / state machine value '{}'", self.fmt_ty(ty))),
                );
            }
            if ctx.is_async_fn
                && !matches!(expr.kind, ExprKind::Ident(_))
                && ty.contains_state_or_sm(self.tables())
            {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_FORBIDDEN_STATE_OR_SM",
                        "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
                        &self.file,
                        expr.span,
                    )
                    .with_arg("context", &ctx.fn_name)
                    .with_arg("ty", self.fmt_ty(ty)),
                );
            }
            if (ctx.in_pure_predicate || ctx.in_const_ctx)
                && matches!(
                    expr.kind,
                    ExprKind::Ident(_)
                        | ExprKind::SelfVal
                        | ExprKind::PathCall { .. }
                        | ExprKind::FnCall { .. }
                        | ExprKind::MethodCall { .. }
                        | ExprKind::FieldAccess { .. }
                        | ExprKind::Index { .. }
                        | ExprKind::Try { .. }
                        | ExprKind::StructLit { .. }
                        | ExprKind::PathStruct { .. }
                        | ExprKind::ArrayLit { .. }
                        | ExprKind::ArrayRepeat { .. }
                )
            {
                self.check_hot_handle_in_pure_expr(ty, expr.span, &ctx.fn_name);
            }
            self.info.expr_tys.insert(expr.id, ty.clone());
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn check_fn_call_resolved(
        &mut self,
        expr_id: usize,
        fn_key: &str,
        display_callee: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        // 00. 常量上下文仅允许调用 `const fn`（须先于 `fn_sigs` 查找，确保 DAG 阶段能精准识别尚未收集签名的普通函数）
        if ctx.in_const_ctx && !self.info.const_fns.contains(fn_key) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_CALL_NON_CONST",
                    "E_CONST_CALL_NON_CONST.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", display_callee),
            );
            return None;
        }
        let Some((param_tys, ret_ty, effs)) = self.info.fn_sigs.get(fn_key).cloned() else {
            self.diags.push(
                Diagnostic::error_key("E_UNKNOWN_FN", "E_UNKNOWN_FN.msg", &self.file, span)
                    .with_arg("name", display_callee)
                    .with_symbol(display_callee),
            );
            return None;
        };
        self.info
            .resolved_paths
            .insert(expr_id, ResolvedPathTarget::FnCall(fn_key.to_string()));

        // 0. 异步函数调用与 Direct-Await / 禁 sleep 校验
        let is_awaited = ctx.direct_await_expr_id == Some(expr_id);
        let is_async_target = self.info.fn_async.contains(fn_key);
        let short_name = display_callee.rsplit("::").next().unwrap_or(display_callee);
        if is_awaited && short_name == "sleep" {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ASYNC_FORBIDDEN_SLEEP",
                    "E_ASYNC_FORBIDDEN_SLEEP.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", display_callee),
            );
        } else if is_async_target && !is_awaited {
            self.diags.push(
                Diagnostic::error_key(
                    "E_ASYNC_CALL_MUST_AWAIT",
                    "E_ASYNC_CALL_MUST_AWAIT.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", display_callee),
            );
        } else if !is_async_target && is_awaited {
            self.diags.push(
                Diagnostic::error_key(
                    "E_AWAIT_NON_ASYNC",
                    "E_AWAIT_NON_ASYNC.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", display_callee),
            );
        }

        // 1. 传递效应检查（含热更禁区传递防护）
        let mut missing_effs: Vec<String> = Vec::new();
        for eff_key in effs {
            self.check_hotfix_effect_allowed(&eff_key, span);
            if !ctx.allowed_effects.contains(&eff_key) {
                missing_effs.push(eff_key);
            }
        }
        missing_effs.sort();
        missing_effs.dedup();
        for eff_key in missing_effs {
            let eff_disp = self.display_key(&eff_key);
            self.diags.push(
                Diagnostic::error_key(
                    "E_EFFECT_VIOLATION",
                    "E_EFFECT_VIOLATION.transitive.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", display_callee)
                .with_arg("effect", &eff_disp)
                .with_symbol(display_callee)
                .with_expected_found(format!("uses [..., {eff_disp}]"), eff_disp.clone())
                .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
            );
        }

        // 2. 传递 `reads [...]` 权限检查
        let callee_reads = self
            .info
            .fn_reads
            .get(fn_key)
            .cloned()
            .unwrap_or_default();
        let mut missing_reads: Vec<String> = callee_reads
            .into_iter()
            .filter(|s| !ctx.allowed_reads.contains(s))
            .collect();
        missing_reads.sort();
        missing_reads.dedup();
        for skey in missing_reads {
            let sdisp = self.display_key(&skey);
            self.diags.push(
                Diagnostic::error_key(
                    "E_READS_VIOLATION",
                    "E_READS_VIOLATION.transitive.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("callee", display_callee)
                .with_arg("state", &sdisp)
                .with_hint_key("E_READS_VIOLATION.hint"),
            );
        }

        // 3. 热更层返回值防火墙
        self.check_hotfix_no_direct_state_value(&ret_ty, span);

        if args.len() != param_tys.len() {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", display_callee)
                    .with_arg("expected", param_tys.len().to_string())
                    .with_arg("found", args.len().to_string())
                    .with_symbol(display_callee),
            );
        }
        let mut seq_ctx = ctx.clone();
        seq_ctx.direct_await_expr_id = None;
        for (i, arg) in args.iter().enumerate() {
            let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
            let exp_p = param_tys.get(i);
            if let Some((aty, aroots)) = self.check_expr(arg, env, &arg_ctx, exp_p) {
                if let Some(pty) = exp_p {
                    self.check_assignable(pty, &aty, arg, arg.span, display_callee);
                }
                self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
            }
        }
        Some((ret_ty, vec![]))
    }

    #[allow(clippy::too_many_arguments)]
    fn check_binary(
        &mut self,
        expr_id: usize,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        // 短路逻辑运算符：右侧可能被短路跳过，需在检查右侧前后合并 Move 状态为 MaybeMoved
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            let left_ctx = self.ctx_with_extra_expr_refs(ctx, env, &[right]);
            let lty = self
                .check_expr(left, env, &left_ctx, Some(&Ty::Bool))
                .map(|(t, _)| t);
            let after_left = self.move_states.clone();
            let rty = self
                .check_expr(right, env, ctx, Some(&Ty::Bool))
                .map(|(t, _)| t);
            self.move_states = merge_move_maps(&after_left, &self.move_states);
            let (lty, rty) = (lty?, rty?);
            if lty == Ty::Bool && rty == Ty::Bool {
                return Some((Ty::Bool, vec![]));
            }
            let ls = self.fmt_ty(&lty);
            let rs = self.fmt_ty(&rty);
            self.diags.push(
                Diagnostic::error_key(
                    "E_TYPE_MISMATCH",
                    "E_TYPE_MISMATCH.logic.msg",
                    &self.file,
                    span,
                )
                .with_arg("op", op.as_str())
                .with_arg("lty", &ls)
                .with_arg("rty", &rs)
                .with_expected_found("Bool", format!("{ls}, {rs}")),
            );
            return None;
        }

        let same_sides = !matches!(op, BinaryOp::Mul | BinaryOp::Div);
        let consume_operands = !matches!(op, BinaryOp::Eq | BinaryOp::Ne);
        let arith_exp = if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem
        ) {
            expected
        } else {
            None
        };
        let (lty, rty) = self.check_binary_pair_contextual(
            left,
            right,
            env,
            ctx,
            same_sides,
            arith_exp,
            consume_operands,
        );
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
                    let ls = self.fmt_ty(&lty);
                    let rs = self.fmt_ty(&rty);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.add_sub.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("op", op.as_str())
                        .with_arg("lty", &ls)
                        .with_arg("rty", &rs)
                        .with_expected_found(ls, rs)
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
                (Ty::Fixed { name: a, .. }, Ty::Fixed { name: b, .. })
                    if (a == "Price" && b == "Qty") || (a == "Qty" && b == "Price") =>
                {
                    Some(Ty::fixed_notional())
                }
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
                        .with_arg("lty", self.fmt_ty(&lty))
                        .with_arg("rty", self.fmt_ty(&rty)),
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
                            .with_arg("lty", self.fmt_ty(&lty))
                            .with_arg("rty", self.fmt_ty(&rty)),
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
                            .with_arg("lty", self.fmt_ty(&lty))
                            .with_arg("rty", self.fmt_ty(&rty)),
                        );
                        None
                    }
                }
            }
            BinaryOp::Eq | BinaryOp::Ne => {
                if lb == rb {
                    if lb.ownership_kind(self.tables()).is_move() {
                        self.info.move_eq_exprs.insert(expr_id);
                    }
                    Some(Ty::Bool)
                } else {
                    let ls = self.fmt_ty(&lty);
                    let rs = self.fmt_ty(&rty);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.cmp.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("lty", &ls)
                        .with_arg("rty", &rs)
                        .with_expected_found(ls, rs),
                    );
                    None
                }
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                if lb == rb && lb.is_ordered_scalar() {
                    Some(Ty::Bool)
                } else {
                    let ls = self.fmt_ty(&lty);
                    let rs = self.fmt_ty(&rty);
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_MISMATCH",
                            "E_TYPE_MISMATCH.cmp.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("lty", &ls)
                        .with_arg("rty", &rs)
                        .with_expected_found(ls, rs),
                    );
                    None
                }
            }
            BinaryOp::And | BinaryOp::Or => unreachable!(),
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
        // 1. 识别 `Effect.method(...)` 或 `alias::Effect.method(...)` 副作用调用
        if let Some(eff_key) = self.try_resolve_effect_receiver(receiver, env) {
            if ctx.in_const_ctx {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                        "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", &ctx.fn_name)
                    .with_arg("detail", format!("effect call '{}.{method}'", self.display_key(&eff_key))),
                );
            }
            self.info.effect_calls.insert(expr_id);
            self.info
                .resolved_effect_calls
                .insert(expr_id, eff_key.clone());
            self.check_hotfix_effect_allowed(&eff_key, span);
            let eff_disp = self.display_key(&eff_key);
            if !ctx.allowed_effects.contains(&eff_key) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_EFFECT_VIOLATION",
                        "E_EFFECT_VIOLATION.direct.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("context", &ctx.fn_name)
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", method)
                    .with_symbol(format!("{eff_disp}.{method}"))
                    .with_expected_found(format!("uses [..., {eff_disp}]"), eff_disp.clone())
                    .with_hint_key("E_EFFECT_VIOLATION.direct.hint"),
                );
            }
            let Some((params, ret_ty)) = self
                .info
                .effect_sigs
                .get(&eff_key)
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
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", method)
                    .with_symbol(format!("{eff_disp}.{method}")),
                );
                return None;
            };
            self.check_hotfix_no_direct_state_value(&ret_ty, span);
            let is_awaited = ctx.direct_await_expr_id == Some(expr_id);
            let is_async_meth = self
                .info
                .effect_async_methods
                .contains(&(eff_key.clone(), method.to_string()));
            let target_disp = format!("{eff_disp}.{method}");
            if is_awaited && method == "sleep" {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_FORBIDDEN_SLEEP",
                        "E_ASYNC_FORBIDDEN_SLEEP.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", &target_disp),
                );
            } else if is_async_meth && !is_awaited {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_CALL_MUST_AWAIT",
                        "E_ASYNC_CALL_MUST_AWAIT.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", &target_disp),
                );
            } else if !is_async_meth && is_awaited {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_AWAIT_NON_ASYNC",
                        "E_AWAIT_NON_ASYNC.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", &target_disp),
                );
            }
            if args.len() != params.len() {
                self.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.effect.msg", &self.file, span)
                        .with_arg("effect", &eff_disp)
                        .with_arg("method", method)
                        .with_arg("expected", params.len().to_string())
                        .with_arg("found", args.len().to_string())
                        .with_symbol(format!("{eff_disp}.{method}")),
                );
            }
            let mut seq_ctx = ctx.clone();
            seq_ctx.direct_await_expr_id = None;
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

        // 1b. 受控括号区间 `(a..b).iter()` / `(a..=b).iter()` 入口（禁止裸区间或非 `.iter()` 调用）
        if let ExprKind::Range {
            start,
            end,
            inclusive,
        } = &receiver.kind
        {
            if method == "iter" {
                return self.check_range_iter_entry(
                    expr_id, start, end, *inclusive, args, span, env, ctx,
                );
            }
            self.diags.push(Diagnostic::error_key(
                "E_RANGE_REQUIRES_ITER",
                "E_RANGE_REQUIRES_ITER.msg",
                &self.file,
                receiver.span,
            ));
            return None;
        }

        // 2. 普通值方法调用（按可变 / 消费 / 只读借用分类处理 Move 与视图冻结）
        if ctx.direct_await_expr_id == Some(expr_id) {
            if method == "sleep" {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_ASYNC_FORBIDDEN_SLEEP",
                        "E_ASYNC_FORBIDDEN_SLEEP.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", method),
                );
            } else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_AWAIT_NON_ASYNC",
                        "E_AWAIT_NON_ASYNC.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("target", method),
                );
            }
        }
        let is_builtin_mutating = matches!(
            method,
            "set" | "push_overwrite" | "try_push" | "pop_front" | "clear"
        ) || (matches!(
            method,
            "push_str"
                | "push_byte"
                | "push"
                | "pop"
                | "insert"
                | "remove"
                | "set_field"
                | "remove_field"
        ) && self.probe_method_receiver_mode(receiver, method, env, ctx)
            != Some(ReceiverKind::RefSelf));
        let probed_trait_mut = !is_builtin_mutating
            && self.probe_method_receiver_mode(receiver, method, env, ctx)
                == Some(ReceiverKind::MutSelf);
        let is_mutating_method = is_builtin_mutating || probed_trait_mut;
        let is_iter_consuming = matches!(
            method,
            "take"
                | "skip"
                | "step_by"
                | "filter"
                | "map"
                | "chain"
                | "count"
                | "sum"
                | "any"
                | "all"
                | "find"
                | "fold"
        ) && self.peek_place_ty(receiver, env, ctx).is_some_and(|pt| {
            match pt.strip_refinement() {
                Ty::Iter(p) => !p.is_borrowed(),
                other => self.type_implements_trait("Iterator", &other),
            }
        });
        let is_consuming_method = matches!(method, "step" | "unwrap_or") || is_iter_consuming;
        let mut args_ctx = ctx.clone();
        let mut already_aliased = false;
        let (rty, r_roots) = if is_mutating_method && Self::is_place_expr(receiver) {
            // 对特征 `mut self` 左值接收者执行精化不变性硬锁（闭环 Critical-04）
            if probed_trait_mut {
                if let Some(orig) = self.peek_place_ty(receiver, env, ctx) {
                    if orig.is_refined() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_TYPE_MISMATCH",
                                "E_TYPE_MISMATCH.assign.msg",
                                &self.file,
                                receiver.span,
                            )
                            .with_arg(
                                "context",
                                format!("{method} (mut self refinement invariance)"),
                            )
                            .with_arg("expected", self.fmt_ty(&orig.strip_refinement()))
                            .with_arg("found", self.fmt_ty(&orig)),
                        );
                        return None;
                    }
                }
            }
            let vis = Self::visible_var_ids(env);
            let mut cur_reads = ctx.future_reads.clone();
            for a in args {
                collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
            }
            let (ty_opt, aliased) =
                self.check_lvalue_mutable(receiver, env, ctx, &cur_reads, false);
            already_aliased = aliased;
            let ty = ty_opt?;
            if let Some((rvid, rname, _)) = self.expr_root_var(receiver, env, ctx) {
                args_ctx
                    .temp_frozen_roots
                    .push((rvid, rname, ViewKind::Slice));
            }
            (ty, vec![])
        } else if is_mutating_method && !is_builtin_mutating {
            // 独立临时右值上的特征 `mut self`（如 `Counter { n: 0 }.next()` / `(0..5).iter().next()`）
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, args);
            let (ty, roots) = self.check_expr(receiver, env, &recv_ctx, None)?;
            self.freeze_if_slice(&mut args_ctx, &ty, &roots);
            (ty, roots)
        } else if is_mutating_method {
            let vis = Self::visible_var_ids(env);
            let mut cur_reads = ctx.future_reads.clone();
            for a in args {
                collect_read_var_ids_in_expr(a, &vis, &mut cur_reads);
            }
            let (ty_opt, aliased) =
                self.check_lvalue_mutable(receiver, env, ctx, &cur_reads, false);
            already_aliased = aliased;
            let ty = ty_opt?;
            if let Some((rvid, rname, _)) = self.expr_root_var(receiver, env, ctx) {
                args_ctx
                    .temp_frozen_roots
                    .push((rvid, rname, ViewKind::Slice));
            }
            (ty, vec![])
        } else if is_consuming_method {
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, args);
            // hotfix 中调用 `.step()` 优先报精确 `E_HOTFIX_STATEFUL.sm_step`，不叠加无意义的 `StateView` 不可变错误
            let consume_recv = !(method == "step" && self.scope.module_kind == ModuleKind::Hotfix);
            let (ty, roots) =
                self.check_expr_mode(receiver, env, &recv_ctx, None, consume_recv)?;
            self.freeze_if_slice(&mut args_ctx, &ty, &roots);
            (ty, roots)
        } else {
            let recv_ctx = self.ctx_with_extra_exprs(ctx, env, args);
            let (ty, roots) = self.check_expr_borrowed(receiver, env, &recv_ctx, None)?;
            self.freeze_if_slice(&mut args_ctx, &ty, &roots);
            if !args.is_empty()
                && (matches!(
                    ty,
                    Ty::Array(_, _)
                        | Ty::RingBuf(_, _)
                        | Ty::FixedStr(_)
                        | Ty::StateBlock(_)
                        | Ty::StateMachine(_)
                ) || ty.ownership_kind(self.tables()).is_move())
            {
                for (rvid, rname, _) in self.derive_view_roots(receiver, env, ctx) {
                    if rvid != 0 {
                        args_ctx
                            .temp_frozen_roots
                            .push((rvid, rname, ViewKind::Slice));
                    }
                }
            }
            (ty, roots)
        };
        let base_rty = rty.strip_refinement();
        let base_disp = self.fmt_ty(&base_rty);

        let check_arity = |this: &mut Self, exp: usize| -> bool {
            if args.len() != exp {
                this.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &this.file, span)
                        .with_arg("callee", format!("{base_disp}.{method}"))
                        .with_arg("expected", exp.to_string())
                        .with_arg("found", args.len().to_string()),
                );
                false
            } else {
                true
            }
        };

        // 通用显式 `.clone()`：允许 ValueCopy / MoveCloneable 及受限泛型 `<T: Clone>`（禁止 StateView/Slice 与 MoveLinear）
        if method == "clone" {
            let _ = check_arity(self, 0);
            if let Ty::TypeParam { ref bound_trait, .. } = base_rty {
                if bound_trait == "Clone" {
                    return Some((rty, vec![]));
                }
                self.emit_unknown_method(&base_rty, method, span);
                return None;
            }
            if matches!(base_rty, Ty::StateView(_) | Ty::Slice(_) | Ty::Iter(_)) {
                self.emit_unknown_method(&base_rty, method, span);
                return None;
            }
            if base_rty.ownership_kind(self.tables()) == OwnershipKind::MoveLinear {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_NOT_CLONEABLE",
                        "E_SM_NOT_CLONEABLE.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("ty", &base_disp),
                );
                return None;
            }
            self.check_hotfix_no_direct_state_value(&base_rty, span);
            return Some((rty, vec![]));
        }

        // 先匹配内置固有方法（始终优先于点号 trait 方法）；未命中返回 `None` 后转入迭代器 / Trait 统一决议
        let inherent_opt: Option<ExprCheckRes> = match base_rty.clone() {
            Ty::StateBlock(skey) => match method {
                "as_view" => {
                    let _ = check_arity(self, 0);
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::StateView(skey), roots)))
                }
                _ => None,
            },
            Ty::StateView(_) => None,
            Ty::StateMachine(sm_key) => match method {
                "step" => {
                    if self.scope.module_kind == ModuleKind::Hotfix {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_HOTFIX_STATEFUL",
                                "E_HOTFIX_STATEFUL.sm_step.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", &base_disp),
                        );
                    }
                    let ev_ty = Ty::StateMachineEvent(sm_key.clone());
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&ev_ty))
                        {
                            self.check_assignable(&ev_ty, &aty, &args[0], args[0].span, "step");
                        }
                    }
                    Some(Some((
                        Ty::Result(
                            Box::new(Ty::StateMachine(sm_key.clone())),
                            Box::new(Ty::StateMachineError(sm_key)),
                        ),
                        vec![],
                    )))
                }
                "is_terminal" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                _ => None,
            },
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
                        Some(Some((Ty::Option(Box::new(int_ty)), vec![])))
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
                        Some(Some((int_ty, vec![])))
                    }
                    "abs" if width.is_signed() => {
                        let _ = check_arity(self, 0);
                        Some(Some((Ty::Option(Box::new(int_ty)), vec![])))
                    }
                    "saturating_abs" if width.is_signed() => {
                        let _ = check_arity(self, 0);
                        Some(Some((int_ty, vec![])))
                    }
                    _ => None,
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
                        Some(Some((Ty::i64(), vec![])))
                    }
                    "checked_add" | "checked_sub" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&u_ty))
                            {
                                self.check_assignable(&u_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some(Some((Ty::Option(Box::new(u_ty)), vec![])))
                    }
                    "saturating_add" | "saturating_sub" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, &args_ctx, Some(&u_ty))
                            {
                                self.check_assignable(&u_ty, &aty, &args[0], args[0].span, method);
                            }
                        }
                        Some(Some((u_ty, vec![])))
                    }
                    "abs" => {
                        let _ = check_arity(self, 0);
                        Some(Some((Ty::Option(Box::new(u_ty)), vec![])))
                    }
                    "saturating_abs" => {
                        let _ = check_arity(self, 0);
                        Some(Some((u_ty, vec![])))
                    }
                    _ => None,
                }
            }
            Ty::Option(inner) => match method {
                "is_some" | "is_none" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "unwrap_or" => {
                    let mut roots = r_roots.clone();
                    if check_arity(self, 1) {
                        if let Some((aty, aroots)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&inner))
                        {
                            self.check_assignable(&inner, &aty, &args[0], args[0].span, method);
                            roots.extend(aroots);
                        }
                    }
                    Some(Some((*inner, roots)))
                }
                _ => None,
            },
            Ty::Result(_ok, _err) => match method {
                "is_ok" | "is_err" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                _ => None,
            },
            Ty::Array(elem, cap) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "iter" => {
                    let _ = check_arity(self, 0);
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    let pipe = IterPipeKind::ArrayRef { elem, cap };
                    self.info.resolved_methods.insert(
                        expr_id,
                        ResolvedMethodTarget::IterOp {
                            op: IterMethodOp::EnterArray,
                            pipe: pipe.clone(),
                        },
                    );
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::Iter(Box::new(pipe)), roots)))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    Some(Some((Ty::Option(elem), vec![])))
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
                    Some(Some((Ty::Bool, vec![])))
                }
                "as_slice" => {
                    let _ = check_arity(self, 0);
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::Slice(elem), roots)))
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
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::Option(Box::new(Ty::Slice(elem))), roots)))
                }
                _ => None,
            },
            Ty::Slice(elem) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "iter" => {
                    let _ = check_arity(self, 0);
                    let pipe = IterPipeKind::SliceRef { elem };
                    self.info.resolved_methods.insert(
                        expr_id,
                        ResolvedMethodTarget::IterOp {
                            op: IterMethodOp::EnterSlice,
                            pipe: pipe.clone(),
                        },
                    );
                    Some(Some((Ty::Iter(Box::new(pipe)), r_roots.clone())))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    Some(Some((Ty::Option(elem), vec![])))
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
                    Some(Some((Ty::Option(Box::new(Ty::Slice(elem))), r_roots.clone())))
                }
                _ => None,
            },
            Ty::FixedStr(cap) => match method {
                "len" | "cap" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "byte_at" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((
                        Ty::Option(Box::new(Ty::Int {
                            width: IntWidth::U8,
                            range: None,
                        })),
                        vec![],
                    )))
                }
                "to_ascii_uppercase" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::FixedStr(cap), vec![])))
                }
                "eq_str" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                _ => None,
            },
            Ty::RingBuf(elem, cap) => match method {
                "len" | "cap" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" | "is_full" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "iter" => {
                    let _ = check_arity(self, 0);
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    let pipe = IterPipeKind::RingBufRef { elem, cap };
                    self.info.resolved_methods.insert(
                        expr_id,
                        ResolvedMethodTarget::IterOp {
                            op: IterMethodOp::EnterRingBuf,
                            pipe: pipe.clone(),
                        },
                    );
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::Iter(Box::new(pipe)), roots)))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "last" => {
                    let _ = check_arity(self, 0);
                    if elem.ownership_kind(self.tables()).is_move() {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_MOVE_OUT_OF_CONTAINER",
                                "E_MOVE_OUT_OF_CONTAINER.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("ty", self.fmt_ty(&elem)),
                        );
                    }
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "pop_front" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "push_overwrite" => {
                    if check_arity(self, 1) {
                        if let Some((vty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "try_push" => {
                    if check_arity(self, 1) {
                        if let Some((vty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Unit, vec![])))
                }
                _ => None,
            },
            Ty::Str => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "starts_with" | "ends_with" | "contains" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "strip_prefix" | "strip_suffix" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::Str)), vec![])))
                }
                "trim" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Str, vec![])))
                }
                "index_of" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::u64())), vec![])))
                }
                "byte_at" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::u8())), vec![])))
                }
                "slice_bytes" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(&args_ctx, env, &args[1..]);
                        if let Some((s_ty, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &s_ty, &args[0], args[0].span, method);
                        }
                        if let Some((e_ty, _)) =
                            self.check_expr(&args[1], env, &args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &e_ty, &args[1], args[1].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::Str)), vec![])))
                }
                "replace" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(&args_ctx, env, &args[1..]);
                        if let Some((f_ty, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &f_ty, &args[0], args[0].span, method);
                        }
                        if let Some((t_ty, _)) =
                            self.check_expr(&args[1], env, &args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &t_ty, &args[1], args[1].span, method);
                        }
                    }
                    Some(Some((Ty::Str, vec![])))
                }
                _ => None,
            },
            Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => self.check_std_hot_method_call(
                expr_id,
                receiver,
                &base_rty,
                &base_disp,
                method,
                args,
                span,
                env,
                ctx,
                &args_ctx,
            ),
            _ => None,
        };

        let res = if let Some(inherent_res) = inherent_opt {
            inherent_res
        } else if matches!(
            method,
            "take"
                | "skip"
                | "step_by"
                | "filter"
                | "map"
                | "chain"
                | "next"
                | "count"
                | "sum"
                | "any"
                | "all"
                | "find"
                | "fold"
        ) && (matches!(base_rty, Ty::Iter(_))
            || (method != "next" && self.type_implements_trait("Iterator", &base_rty)))
        {
            self.check_iter_method_call(expr_id, &rty, r_roots, method, args, span, env, &args_ctx)
        } else {
            self.check_trait_dot_call(
                expr_id,
                receiver,
                &rty,
                method,
                args,
                span,
                env,
                &args_ctx,
                is_mutating_method,
            )
        };
        // 可变方法实参求值期间可能重绑了外部 mut 视图指向接收者，实参检毕后须实时复核活跃别名冲突
        if is_mutating_method && !already_aliased {
            if let Some((root_vid, root_name, _)) = self.expr_root_var(receiver, env, ctx) {
                self.check_active_view_conflict(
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

    pub(crate) fn emit_unknown_method(&mut self, ty: &Ty, method: &str, span: Span) {
        let ts = self.fmt_ty(ty);
        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_METHOD", "E_UNKNOWN_METHOD.msg", &self.file, span)
                .with_arg("ty", &ts)
                .with_arg("method", method)
                .with_symbol(format!("{ts}.{method}")),
        );
    }

    fn check_path_value(
        &mut self,
        expr_id: usize,
        path: &[String],
        type_args: &[PathArg],
        span: Span,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        if let Some(res) = self.try_check_bytes_len_path_value(expr_id, path, type_args, span) {
            return res;
        }
        if type_args.is_empty() {
            let before = self.diags.len();
            if let Some(ty) = self.try_resolve_const_value_ref(expr_id, path, span) {
                return Some((ty, vec![]));
            }
            if self.diags.len() > before {
                return None;
            }
        }
        if path.len() == 2 && path[0] == "Option" && path[1] == "None" {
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
            self.check_local_view_type(&res_ty, span);
            self.check_hotfix_no_direct_state_value(&res_ty, span);
            return Some((res_ty, vec![]));
        }

        if path.len() == 2 || path.len() == 3 {
            let member = path.last().unwrap().as_str();
            let head = &path[..path.len() - 1];
            let head_raw = head.join("::");
            let before_diags = self.diags.len();
            if let Some((enum_key, SymKind::Enum)) = self.resolve_symbol_head(head, span) {
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        &head_raw,
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return None;
                }
                if let Some(ed) = self.info.enums.get(&enum_key).cloned() {
                    let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_UNKNOWN_VARIANT",
                                "E_UNKNOWN_VARIANT.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("enum_name", self.display_key(&enum_key))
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
                            .with_arg("context", format!("{}::{member}", self.display_key(&enum_key)))
                            .with_arg("expected", "variant payload")
                            .with_arg("found", "unit variant"),
                        );
                        return None;
                    }
                    let res_ty = Ty::Enum(enum_key.clone());
                    self.check_hotfix_no_direct_state_value(&res_ty, span);
                    self.info.resolved_paths.insert(
                        expr_id,
                        ResolvedPathTarget::EnumVariant(enum_key, member.to_string()),
                    );
                    return Some((res_ty, vec![]));
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        let member = path.last().map_or("", String::as_str);
        let head = if path.len() > 1 {
            path[..path.len() - 1].join("::")
        } else {
            String::new()
        };
        self.diags.push(
            Diagnostic::error_key(
                "E_UNKNOWN_VARIANT",
                "E_UNKNOWN_VARIANT.msg",
                &self.file,
                span,
            )
            .with_arg("enum_name", head)
            .with_arg("variant", member),
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn check_path_call(
        &mut self,
        expr_id: usize,
        path: &[String],
        type_args: &[PathArg],
        turbofish: &[TypeRef],
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        let member = path.last().map_or("", String::as_str);
        let head_str = if path.len() > 1 {
            path[..path.len() - 1].join("::")
        } else {
            String::new()
        };

        // 0. 2 段模块限定函数调用 `alias::fn_name(args...)` / `alias::fn_name::<T>(args...)`
        if path.len() == 2 && type_args.is_empty() && self.scope.imported_mods.contains_key(&path[0])
        {
            let before_diags = self.diags.len();
            if let Some((sym_key, kind)) = self.resolve_symbol_head(path, span) {
                if kind == SymKind::Fn {
                    if self.info.generic_fns.contains_key(&sym_key) {
                        return self.check_generic_fn_call(
                            expr_id,
                            &sym_key,
                            &path.join("::"),
                            turbofish,
                            args,
                            span,
                            env,
                            ctx,
                        );
                    }
                    if !turbofish.is_empty() {
                        self.emit_invalid_path_type_args(
                            &path.join("::"),
                            "no type arguments",
                            turbofish.len(),
                            span,
                        );
                    }
                    return self.check_fn_call_resolved(
                        expr_id,
                        &sym_key,
                        &path.join("::"),
                        args,
                        span,
                        env,
                        ctx,
                    );
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        // 0a.5 `std::hot` 托管容器静态构造器（优先于 `trait Json` 分派 `Json::null/parse/...`）
        if let Some(res) = self.try_check_std_hot_path_call(
            expr_id, path, type_args, turbofish, args, span, env, ctx, expected,
        ) {
            return res;
        }

        // 0b. 限定特征调用 `Trait::method(...)` / `alias::Trait::method(...)` / `T::method(...)`
        if type_args.is_empty() && turbofish.is_empty() {
            if let Some(res) =
                self.try_check_trait_path_call(expr_id, path, args, span, env, ctx, expected)
            {
                return res;
            }
        }

        if ctx.direct_await_expr_id == Some(expr_id) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_AWAIT_NON_ASYNC",
                    "E_AWAIT_NON_ASYNC.msg",
                    &self.file,
                    span,
                )
                .with_arg("target", path.join("::")),
            );
        }

        // 1. Option::Some(v)
        if path.len() == 2 && path[0] == "Option" && member == "Some" {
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
            self.check_local_view_type(&res_ty, span);
            self.check_hotfix_no_direct_state_value(&res_ty, span);
            return Some((res_ty, vroots));
        }

        // 2. Result::Ok(v) / Result::Err(e)
        if path.len() == 2 && path[0] == "Result" && (member == "Ok" || member == "Err") {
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
            self.check_no_view_escape(&res_ty, span);
            self.check_hotfix_no_direct_state_value(&res_ty, span);
            return Some((res_ty, vec![]));
        }

        // 3. 精确位宽整数转换 `Target::from(x)` / `Target::try_from(x)`
        if path.len() == 2 {
            if let Some(target_w) = IntWidth::from_type_name(&path[0]) {
                if member == "from" || member == "try_from" {
                    if !type_args.is_empty() {
                        self.emit_invalid_path_type_args(
                            &path[0],
                            "no type arguments",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                    if args.len() != 1 {
                        self.diags.push(
                            Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                .with_arg("callee", format!("{}::{member}", path[0]))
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
                            .with_arg("context", format!("{}::{member}", path[0]))
                            .with_arg("expected", "integer")
                            .with_arg("found", self.fmt_ty(&aty)),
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
        }

        // 4. 内置定点单位构造器 `Price::from_raw(i64)` 等
        if path.len() == 2 && matches!(path[0].as_str(), "Price" | "Qty" | "Notional") {
            if let Some(u) = self.info.units.get(&path[0]).cloned() {
                if member == "from_raw" || member == "from_int" {
                    if !type_args.is_empty() {
                        self.emit_invalid_path_type_args(
                            &path[0],
                            "no type arguments",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                    if args.len() != 1 {
                        self.diags.push(
                            Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                .with_arg("callee", format!("{}::{member}", path[0]))
                                .with_arg("expected", "1")
                                .with_arg("found", args.len().to_string()),
                        );
                        return None;
                    }
                    if let Some((aty, _)) = self.check_expr(&args[0], env, ctx, Some(&Ty::i64())) {
                        self.check_assignable(&Ty::i64(), &aty, &args[0], args[0].span, member);
                    }
                    self.info.resolved_paths.insert(
                        expr_id,
                        ResolvedPathTarget::BuiltinAssoc(u.name.clone(), member.to_string()),
                    );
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
        }

        // 5. FixedStr<N>::empty() / from_str(Str) / from_ascii(Slice<U8>)
        if path.len() == 2 && path[0] == "FixedStr" {
            let cap_opt = if !type_args.is_empty() {
                if let [arg0] = type_args {
                    if let Some(cap_node) = self.path_arg_as_const_cap(arg0) {
                        Some(self.resolve_const_cap(&cap_node, "FixedStr", MAX_FIXED_STR_CAP)?)
                    } else {
                        self.emit_invalid_path_type_args(
                            "FixedStr",
                            "FixedStr<N>",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                } else {
                    self.emit_invalid_path_type_args(
                        "FixedStr",
                        "FixedStr<N>",
                        type_args.len(),
                        span,
                    );
                    return None;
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
        if path.len() == 2 && path[0] == "RingBuf" && member == "new" {
            let (elem_ty, cap) = if !type_args.is_empty() {
                if let [PathArg::Type(tr), cap_arg] = type_args {
                    if let Some(cap_node) = self.path_arg_as_const_cap(cap_arg) {
                        let cap_val =
                            self.resolve_const_cap(&cap_node, "RingBuf", MAX_CONTAINER_CAP)?;
                        let et = self.resolve_type(tr, tr.span_opt().unwrap_or(span), true)?;
                        (et, cap_val)
                    } else {
                        self.emit_invalid_path_type_args(
                            "RingBuf",
                            "RingBuf<T, N>",
                            type_args.len(),
                            span,
                        );
                        return None;
                    }
                } else {
                    self.emit_invalid_path_type_args(
                        "RingBuf",
                        "RingBuf<T, N>",
                        type_args.len(),
                        span,
                    );
                    return None;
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
            self.check_no_view_escape(&elem_ty, span);
            self.check_container_elem_not_linear(&elem_ty, span);
            self.check_hotfix_no_direct_state_value(&elem_ty, span);
            let rb = Ty::RingBuf(Box::new(elem_ty), cap);
            self.check_stack_size(&rb, span);
            return Some((rb, vec![]));
        }

        // 7. 用户自定义 unit 构造器或枚举元组变体（支持 2 段 `T::m` 与 3 段 `alias::T::m`）
        if path.len() == 2 || path.len() == 3 {
            let head = &path[..path.len() - 1];
            let before_diags = self.diags.len();
            if let Some((sym_key, kind)) = self.resolve_symbol_head(head, span) {
                match kind {
                    SymKind::Unit if member == "from_raw" || member == "from_int" => {
                        if !type_args.is_empty() {
                            self.emit_invalid_path_type_args(
                                &head_str,
                                "no type arguments",
                                type_args.len(),
                                span,
                            );
                            return None;
                        }
                        if args.len() != 1 {
                            self.diags.push(
                                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                    .with_arg("callee", format!("{head_str}::{member}"))
                                    .with_arg("expected", "1")
                                    .with_arg("found", args.len().to_string()),
                            );
                            return None;
                        }
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, ctx, Some(&Ty::i64()))
                        {
                            self.check_assignable(&Ty::i64(), &aty, &args[0], args[0].span, member);
                        }
                        let u = self.info.units.get(&sym_key)?.clone();
                        self.info.resolved_paths.insert(
                            expr_id,
                            ResolvedPathTarget::BuiltinAssoc(u.name.clone(), member.to_string()),
                        );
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
                    SymKind::Enum => {
                        if !type_args.is_empty() {
                            self.emit_invalid_path_type_args(
                                &head_str,
                                "no type arguments",
                                type_args.len(),
                                span,
                            );
                            return None;
                        }
                        let ed = self.info.enums.get(&sym_key)?.clone();
                        let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
                            // 若非枚举变体，先尝试分派具体类型的特征关联函数（如 `Ticket::zero_out()` / `Ticket::from_json(...)`）
                            if turbofish.is_empty()
                                && self.has_concrete_assoc_method_candidate(
                                    &Ty::Enum(sym_key.clone()),
                                    member,
                                )
                            {
                                return self.check_concrete_type_assoc_call(
                                    expr_id,
                                    &Ty::Enum(sym_key),
                                    member,
                                    args,
                                    span,
                                    env,
                                    ctx,
                                );
                            }
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_UNKNOWN_VARIANT",
                                    "E_UNKNOWN_VARIANT.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("enum_name", self.display_key(&sym_key))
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
                                .with_arg(
                                    "context",
                                    format!("{}::{member}", self.display_key(&sym_key)),
                                )
                                .with_arg("expected", "tuple variant")
                                .with_arg("found", "non-tuple variant"),
                            );
                            return None;
                        };
                        if args.len() != field_tys.len() {
                            self.diags.push(
                                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                                    .with_arg(
                                        "callee",
                                        format!("{}::{member}", self.display_key(&sym_key)),
                                    )
                                    .with_arg("expected", field_tys.len().to_string())
                                    .with_arg("found", args.len().to_string()),
                            );
                        }
                        let mut seq_ctx = ctx.clone();
                        for (i, arg) in args.iter().enumerate() {
                            let arg_ctx = self.ctx_with_extra_exprs(&seq_ctx, env, &args[i + 1..]);
                            let exp_f = field_tys.get(i);
                            if let Some((aty, aroots)) = self.check_expr(arg, env, &arg_ctx, exp_f)
                            {
                                if let Some(fty) = exp_f {
                                    self.check_assignable(fty, &aty, arg, arg.span, member);
                                }
                                self.freeze_if_slice(&mut seq_ctx, &aty, &aroots);
                            }
                        }
                        let res_ty = Ty::Enum(sym_key.clone());
                        self.check_hotfix_no_direct_state_value(&res_ty, span);
                        self.info.resolved_paths.insert(
                            expr_id,
                            ResolvedPathTarget::EnumVariant(sym_key, member.to_string()),
                        );
                        return Some((res_ty, vec![]));
                    }
                    _ => {}
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        // 兜底：具体类型关联函数调用 `Struct::make(...)` / `Header::from_bytes(...)` / `I64::from_json(...)`
        if type_args.is_empty() && turbofish.is_empty() && path.len() >= 2 {
            let head = &path[..path.len() - 1];
            let saved = self.diags.len();
            let resolved_head = self.resolve_named_or_qualified_type(head, None, span);
            if let Some(target_ty) = resolved_head {
                return self.check_concrete_type_assoc_call(
                    expr_id, &target_ty, member, args, span, env, ctx,
                );
            }
            self.diags.truncate(saved);
        }

        self.diags.push(
            Diagnostic::error_key("E_UNKNOWN_METHOD", "E_UNKNOWN_METHOD.msg", &self.file, span)
                .with_arg("ty", head_str)
                .with_arg("method", member),
        );
        None
    }

    /// 独立冷路径检查纯谓词/常量上下文中禁止出现 `std::hot` 托管句柄（避免膨胀 `check_expr_mode` 栈帧）。
    #[inline(never)]
    fn check_hot_handle_in_pure_expr(&mut self, ty: &Ty, span: Span, fn_name: &str) {
        if ty.contains_hot_handle(self.tables()) {
            self.diags.push(
                Diagnostic::error_key(
                    "E_STD_HOT_FORBIDDEN_IN_PURE",
                    "E_STD_HOT_FORBIDDEN_IN_PURE.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", fn_name),
            );
        }
    }

    /// 独立检查 `std::hot` 5 大容器类型的固有方法调用（`#[inline(never)]` 防止深层迭代器链在调试模式下栈溢出）。
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn check_std_hot_method_call(
        &mut self,
        expr_id: usize,
        receiver: &Expr,
        base_rty: &Ty,
        base_disp: &str,
        method: &str,
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        args_ctx: &CheckCtx<'_>,
    ) -> Option<ExprCheckRes> {
        let check_arity = |this: &mut Self, exp: usize| -> bool {
            if args.len() != exp {
                this.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &this.file, span)
                        .with_arg("callee", format!("{base_disp}.{method}"))
                        .with_arg("expected", exp.to_string())
                        .with_arg("found", args.len().to_string()),
                );
                false
            } else {
                true
            }
        };

        match base_rty.clone() {
            Ty::HotStrBuf => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "push_str" => {
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Unit, vec![])))
                }
                "push_byte" => {
                    let u8_ty = Ty::u8();
                    if check_arity(self, 1) {
                        if let Some((aty, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&u8_ty))
                        {
                            self.check_assignable(&u8_ty, &aty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Unit, vec![])))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Unit, vec![])))
                }
                "as_str" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Str, vec![])))
                }
                _ => None,
            },
            Ty::HotList(elem) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "push" => {
                    if check_arity(self, 1) {
                        if let Some((vty, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Unit, vec![])))
                }
                "pop" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "get" => {
                    if check_arity(self, 1) {
                        if let Some((ity, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &ity, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(elem), vec![])))
                }
                "set" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(args_ctx, env, &args[1..]);
                        if let Some((ity, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &ity, &args[0], args[0].span, method);
                        }
                        if let Some((vty, _)) =
                            self.check_expr(&args[1], env, args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vty, &args[1], args[1].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Unit, vec![])))
                }
                "iter" => {
                    let _ = check_arity(self, 0);
                    let pipe = IterPipeKind::HotListRef { elem };
                    self.info.resolved_methods.insert(
                        expr_id,
                        ResolvedMethodTarget::IterOp {
                            op: IterMethodOp::EnterHotList,
                            pipe: pipe.clone(),
                        },
                    );
                    let roots = self.derive_view_roots(receiver, env, ctx);
                    Some(Some((Ty::Iter(Box::new(pipe)), roots)))
                }
                _ => None,
            },
            Ty::HotMap(k_ty, v_ty) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "insert" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(args_ctx, env, &args[1..]);
                        if let Some((kt, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&k_ty))
                        {
                            self.check_assignable(&k_ty, &kt, &args[0], args[0].span, method);
                        }
                        if let Some((vt, _)) =
                            self.check_expr(&args[1], env, args_ctx, Some(&v_ty))
                        {
                            self.check_assignable(&v_ty, &vt, &args[1], args[1].span, method);
                        }
                    }
                    Some(Some((Ty::Option(v_ty), vec![])))
                }
                "get" | "remove" => {
                    if check_arity(self, 1) {
                        if let Some((kt, _)) =
                            self.check_expr_borrowed(&args[0], env, args_ctx, Some(&k_ty))
                        {
                            self.check_assignable(&k_ty, &kt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(v_ty), vec![])))
                }
                "contains_key" => {
                    if check_arity(self, 1) {
                        if let Some((kt, _)) =
                            self.check_expr_borrowed(&args[0], env, args_ctx, Some(&k_ty))
                        {
                            self.check_assignable(&k_ty, &kt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Unit, vec![])))
                }
                "keys" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::HotList(k_ty), vec![])))
                }
                _ => None,
            },
            Ty::HotSet(elem) => match method {
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "is_empty" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "insert" => {
                    if check_arity(self, 1) {
                        if let Some((vt, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "contains" | "remove" => {
                    if check_arity(self, 1) {
                        if let Some((vt, _)) =
                            self.check_expr_borrowed(&args[0], env, args_ctx, Some(&elem))
                        {
                            self.check_assignable(&elem, &vt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "clear" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Unit, vec![])))
                }
                "to_list" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::HotList(elem), vec![])))
                }
                _ => None,
            },
            Ty::HotJson => match method {
                "stringify" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Str, vec![])))
                }
                "is_null" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Bool, vec![])))
                }
                "as_bool" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Option(Box::new(Ty::Bool)), vec![])))
                }
                "as_i64" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Option(Box::new(Ty::i64())), vec![])))
                }
                "as_decimal_str" | "as_str" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::Option(Box::new(Ty::Str)), vec![])))
                }
                "len" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::u64(), vec![])))
                }
                "get_index" => {
                    if check_arity(self, 1) {
                        if let Some((ity, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::u64()))
                        {
                            self.check_assignable(&Ty::u64(), &ity, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::HotJson)), vec![])))
                }
                "get_field" => {
                    if check_arity(self, 1) {
                        if let Some((kt, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &kt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Option(Box::new(Ty::HotJson)), vec![])))
                }
                "push" => {
                    if check_arity(self, 1) {
                        if let Some((vt, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::HotJson))
                        {
                            self.check_assignable(
                                &Ty::HotJson,
                                &vt,
                                &args[0],
                                args[0].span,
                                method,
                            );
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "set_field" => {
                    if check_arity(self, 2) {
                        let a0_ctx = self.ctx_with_extra_exprs(args_ctx, env, &args[1..]);
                        if let Some((kt, _)) =
                            self.check_expr(&args[0], env, &a0_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &kt, &args[0], args[0].span, method);
                        }
                        if let Some((vt, _)) =
                            self.check_expr(&args[1], env, args_ctx, Some(&Ty::HotJson))
                        {
                            self.check_assignable(
                                &Ty::HotJson,
                                &vt,
                                &args[1],
                                args[1].span,
                                method,
                            );
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "remove_field" => {
                    if check_arity(self, 1) {
                        if let Some((kt, _)) =
                            self.check_expr(&args[0], env, args_ctx, Some(&Ty::Str))
                        {
                            self.check_assignable(&Ty::Str, &kt, &args[0], args[0].span, method);
                        }
                    }
                    Some(Some((Ty::Bool, vec![])))
                }
                "keys" => {
                    let _ = check_arity(self, 0);
                    Some(Some((Ty::HotList(Box::new(Ty::Str)), vec![])))
                }
                _ => None,
            },
            _ => None,
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_check_std_hot_path_call(
        &mut self,
        expr_id: usize,
        path: &[String],
        type_args: &[PathArg],
        turbofish: &[TypeRef],
        args: &[Expr],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> Option<ExprCheckRes> {
        use crate::std_hot::{hot_type_kind_from_key, HotTypeKind};
        if path.len() < 2 {
            return None;
        }
        let head = &path[..path.len() - 1];
        let member = path.last().unwrap().as_str();
        let before = self.diags.len();
        let resolved = self.resolve_symbol_head(head, span);
        if self.diags.len() > before {
            return Some(None);
        }
        let (sym_key, SymKind::Struct) = resolved? else {
            return None;
        };
        let hk = hot_type_kind_from_key(&sym_key)?;
        if hk == HotTypeKind::Json && matches!(member, "to_json" | "from_json") {
            return None;
        }
        if !turbofish.is_empty() {
            self.emit_invalid_path_type_args(
                &head.join("::"),
                "no trailing turbofish arguments",
                turbofish.len(),
                span,
            );
            return Some(None);
        }
        if self.scope.module_kind != ModuleKind::Hotfix {
            self.diags.push(
                Diagnostic::error_key(
                    "E_STD_HOT_REQUIRES_HOTFIX",
                    "E_STD_HOT_REQUIRES_HOTFIX.msg",
                    &self.file,
                    span,
                )
                .with_arg("path", path.join("::")),
            );
        }

        let check_arity = |this: &mut Self, exp: usize| -> bool {
            if args.len() != exp {
                this.diags.push(
                    Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &this.file, span)
                        .with_arg("callee", format!("{}::{member}", head.join("::")))
                        .with_arg("expected", exp.to_string())
                        .with_arg("found", args.len().to_string()),
                );
                false
            } else {
                true
            }
        };

        let res_ty = match hk {
            HotTypeKind::StrBuf => {
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        "StrBuf",
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return Some(None);
                }
                match member {
                    "new" => {
                        let _ = check_arity(self, 0);
                        Ty::HotStrBuf
                    }
                    "with_cap" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::u64()))
                            {
                                self.check_assignable(
                                    &Ty::u64(),
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    "with_cap",
                                );
                            }
                        }
                        Ty::HotStrBuf
                    }
                    "from_str" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::Str))
                            {
                                self.check_assignable(
                                    &Ty::Str,
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    "from_str",
                                );
                            }
                        }
                        Ty::HotStrBuf
                    }
                    _ => {
                        self.emit_unknown_method(&Ty::HotStrBuf, member, span);
                        return Some(None);
                    }
                }
            }
            HotTypeKind::List => {
                if !matches!(member, "new" | "with_cap") {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_METHOD",
                            "E_UNKNOWN_METHOD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", "List")
                        .with_arg("method", member),
                    );
                    return Some(None);
                }
                let elem_ty = if !type_args.is_empty() {
                    let [PathArg::Type(tr)] = type_args else {
                        self.emit_invalid_path_type_args(
                            "List",
                            "List<T>",
                            type_args.len(),
                            span,
                        );
                        return Some(None);
                    };
                    let Some(et) = self.resolve_type(tr, tr.span_opt().unwrap_or(span), false)
                    else {
                        return Some(None);
                    };
                    et
                } else if let Some(Ty::HotList(et)) = expected {
                    (**et).clone()
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_ANNOTATION_NEEDED",
                            "E_TYPE_ANNOTATION_NEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("expr", format!("List::{member}")),
                    );
                    return Some(None);
                };
                if member == "new" {
                    let _ = check_arity(self, 0);
                } else if check_arity(self, 1) {
                    if let Some((aty, _)) =
                        self.check_expr(&args[0], env, ctx, Some(&Ty::u64()))
                    {
                        self.check_assignable(
                            &Ty::u64(),
                            &aty,
                            &args[0],
                            args[0].span,
                            "with_cap",
                        );
                    }
                }
                let lt = Ty::HotList(Box::new(elem_ty));
                self.validate_hot_containers_in_ty(&lt, span);
                lt
            }
            HotTypeKind::Map => {
                if member != "new" {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_METHOD",
                            "E_UNKNOWN_METHOD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", "Map")
                        .with_arg("method", member),
                    );
                    return Some(None);
                }
                let (k_ty, v_ty) = if !type_args.is_empty() {
                    let [PathArg::Type(ktr), PathArg::Type(vtr)] = type_args else {
                        self.emit_invalid_path_type_args(
                            "Map",
                            "Map<K, V>",
                            type_args.len(),
                            span,
                        );
                        return Some(None);
                    };
                    let Some(kt) = self.resolve_type(ktr, ktr.span_opt().unwrap_or(span), false)
                    else {
                        return Some(None);
                    };
                    let Some(vt) = self.resolve_type(vtr, vtr.span_opt().unwrap_or(span), false)
                    else {
                        return Some(None);
                    };
                    (kt, vt)
                } else if let Some(Ty::HotMap(kt, vt)) = expected {
                    ((**kt).clone(), (**vt).clone())
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_ANNOTATION_NEEDED",
                            "E_TYPE_ANNOTATION_NEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("expr", "Map::new"),
                    );
                    return Some(None);
                };
                let _ = check_arity(self, 0);
                let mt = Ty::HotMap(Box::new(k_ty), Box::new(v_ty));
                self.validate_hot_containers_in_ty(&mt, span);
                mt
            }
            HotTypeKind::Set => {
                if member != "new" {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_METHOD",
                            "E_UNKNOWN_METHOD.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("ty", "Set")
                        .with_arg("method", member),
                    );
                    return Some(None);
                }
                let elem_ty = if !type_args.is_empty() {
                    let [PathArg::Type(tr)] = type_args else {
                        self.emit_invalid_path_type_args("Set", "Set<T>", type_args.len(), span);
                        return Some(None);
                    };
                    let Some(et) = self.resolve_type(tr, tr.span_opt().unwrap_or(span), false)
                    else {
                        return Some(None);
                    };
                    et
                } else if let Some(Ty::HotSet(et)) = expected {
                    (**et).clone()
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_TYPE_ANNOTATION_NEEDED",
                            "E_TYPE_ANNOTATION_NEEDED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("expr", "Set::new"),
                    );
                    return Some(None);
                };
                let _ = check_arity(self, 0);
                let st = Ty::HotSet(Box::new(elem_ty));
                self.validate_hot_containers_in_ty(&st, span);
                st
            }
            HotTypeKind::Json => {
                if !type_args.is_empty() {
                    self.emit_invalid_path_type_args(
                        "Json",
                        "no type arguments",
                        type_args.len(),
                        span,
                    );
                    return Some(None);
                }
                match member {
                    "null" | "array" | "object" => {
                        let _ = check_arity(self, 0);
                        Ty::HotJson
                    }
                    "bool" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::Bool))
                            {
                                self.check_assignable(
                                    &Ty::Bool,
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    "bool",
                                );
                            }
                        }
                        Ty::HotJson
                    }
                    "int" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::i64()))
                            {
                                self.check_assignable(
                                    &Ty::i64(),
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    "int",
                                );
                            }
                        }
                        Ty::HotJson
                    }
                    "str" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::Str))
                            {
                                self.check_assignable(
                                    &Ty::Str,
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    "str",
                                );
                            }
                        }
                        Ty::HotJson
                    }
                    "decimal_str" | "parse" => {
                        if check_arity(self, 1) {
                            if let Some((aty, _)) =
                                self.check_expr(&args[0], env, ctx, Some(&Ty::Str))
                            {
                                self.check_assignable(
                                    &Ty::Str,
                                    &aty,
                                    &args[0],
                                    args[0].span,
                                    member,
                                );
                            }
                        }
                        Ty::Result(Box::new(Ty::HotJson), Box::new(Ty::Str))
                    }
                    _ => {
                        self.emit_unknown_method(&Ty::HotJson, member, span);
                        return Some(None);
                    }
                }
            }
        };

        self.info.resolved_paths.insert(
            expr_id,
            ResolvedPathTarget::StdHotCtor(hk, member.to_string()),
        );
        Some(Some((res_ty, vec![])))
    }

    #[allow(clippy::too_many_arguments)]
    fn check_path_struct(
        &mut self,
        expr_id: usize,
        path: &[String],
        type_args: &[PathArg],
        fields: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        if !type_args.is_empty() {
            self.emit_invalid_path_type_args(
                &path.join("::"),
                "no type arguments",
                type_args.len(),
                span,
            );
            return None;
        }

        // Case 1: 2 段 `alias::Struct { ... }` / `alias::StateBlock { ... }` 或 3 段 `std::host::HttpReq { ... }`
        if (path.len() == 2 && self.scope.imported_mods.contains_key(&path[0]))
            || (path.len() == 3 && path[0] == "std" && path[1] == "host")
        {
            let before_diags = self.diags.len();
            if let Some((sym_key, kind)) = self.resolve_symbol_head(path, span) {
                match kind {
                    SymKind::Struct => {
                        return self.check_struct_or_state_ctor(
                            expr_id, &sym_key, false, fields, span, env, ctx,
                        );
                    }
                    SymKind::StateBlock => {
                        return self.check_struct_or_state_ctor(
                            expr_id, &sym_key, true, fields, span, env, ctx,
                        );
                    }
                    _ => {}
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        // Case 2: 3~4 段 `Order::Event::Ev { ... }` / `Order::Error::Err { ... }`（含 `alias::` 前缀）
        if (path.len() == 3 && matches!(path[1].as_str(), "Event" | "Error"))
            || (path.len() == 4 && matches!(path[2].as_str(), "Event" | "Error"))
        {
            let head = &path[..path.len() - 2];
            let sub_ns = path[path.len() - 2].as_str();
            let variant_name = path[path.len() - 1].as_str();
            let before_diags = self.diags.len();
            if let Some((sm_key, SymKind::StateMachine)) = self.resolve_symbol_head(head, span) {
                let sm = self.info.state_machines.get(&sm_key)?.clone();
                if sub_ns == "Event" {
                    let Some((_, ev_fields)) = sm.events.iter().find(|(n, _)| n == variant_name)
                    else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_EVENT",
                                "E_SM_UNKNOWN_EVENT.on.msg",
                                &self.file,
                                span,
                            )
                            .with_arg("sm", self.display_key(&sm_key))
                            .with_arg("event", variant_name),
                        );
                        return None;
                    };
                    let owner = format!("{}::Event::{variant_name}", self.display_key(&sm_key));
                    self.check_named_field_inits(&owner, ev_fields, None, fields, span, env, ctx);
                    self.info.resolved_paths.insert(
                        expr_id,
                        ResolvedPathTarget::StateMachineEventCtor(
                            sm_key.clone(),
                            variant_name.to_string(),
                        ),
                    );
                    return Some((Ty::StateMachineEvent(sm_key), vec![]));
                } else {
                    let err_fields: Vec<(String, Ty)> = match variant_name {
                        "Denied" | "NoMatchingGuard" => vec![
                            ("state".to_string(), Ty::Str),
                            ("event".to_string(), Ty::Str),
                        ],
                        "TerminalState" => vec![("state".to_string(), Ty::Str)],
                        _ => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_UNKNOWN_VARIANT",
                                    "E_UNKNOWN_VARIANT.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("enum_name", format!("{}::Error", self.display_key(&sm_key)))
                                .with_arg("variant", variant_name),
                            );
                            return None;
                        }
                    };
                    let owner = format!("{}::Error::{variant_name}", self.display_key(&sm_key));
                    self.check_named_field_inits(&owner, &err_fields, None, fields, span, env, ctx);
                    self.info.resolved_paths.insert(
                        expr_id,
                        ResolvedPathTarget::StateMachineErrorCtor(
                            sm_key.clone(),
                            variant_name.to_string(),
                        ),
                    );
                    return Some((Ty::StateMachineError(sm_key), vec![]));
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        // Case 3: 2~3 段 `Enum::Var { ... }` 或 `Order::InitState { ... }`（含 `alias::` 前缀）
        if path.len() == 2 || path.len() == 3 {
            let member = path.last().unwrap().as_str();
            let head = &path[..path.len() - 1];
            let before_diags = self.diags.len();
            if let Some((sym_key, kind)) = self.resolve_symbol_head(head, span) {
                match kind {
                    SymKind::Enum => {
                        let ed = self.info.enums.get(&sym_key)?.clone();
                        let Some(v) = ed.variants.iter().find(|v| v.name == member) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_UNKNOWN_VARIANT",
                                    "E_UNKNOWN_VARIANT.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("enum_name", self.display_key(&sym_key))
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
                                .with_arg(
                                    "context",
                                    format!("{}::{member}", self.display_key(&sym_key)),
                                )
                                .with_arg("expected", "struct variant")
                                .with_arg("found", "non-struct variant"),
                            );
                            return None;
                        };
                        let owner = format!("{}::{member}", self.display_key(&sym_key));
                        self.check_named_field_inits(
                            &owner,
                            expected_fields,
                            None,
                            fields,
                            span,
                            env,
                            ctx,
                        );
                        let res_ty = Ty::Enum(sym_key.clone());
                        self.check_hotfix_no_direct_state_value(&res_ty, span);
                        self.info.resolved_paths.insert(
                            expr_id,
                            ResolvedPathTarget::EnumVariant(sym_key, member.to_string()),
                        );
                        return Some((res_ty, vec![]));
                    }
                    SymKind::StateMachine => {
                        let sm = self.info.state_machines.get(&sym_key)?.clone();
                        let dn = self.display_key(&sym_key);
                        if self.scope.module_kind == ModuleKind::Hotfix {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_HOTFIX_STATEFUL",
                                    "E_HOTFIX_STATEFUL.construct.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("name", format!("{dn}::{member}")),
                            );
                        }
                        let Some((_, st_fields, _)) = sm.states.iter().find(|(n, _, _)| n == member)
                        else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_UNKNOWN_STATE",
                                    "E_SM_UNKNOWN_STATE.from.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("sm", &dn)
                                .with_arg("state", member),
                            );
                            return None;
                        };
                        if member != sm.initial_state {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_NON_INITIAL_CONSTRUCT",
                                    "E_SM_NON_INITIAL_CONSTRUCT.msg",
                                    &self.file,
                                    span,
                                )
                                .with_arg("sm", &dn)
                                .with_arg("state", member),
                            );
                        }
                        let owner = format!("{dn}::{member}");
                        self.check_named_field_inits(&owner, st_fields, None, fields, span, env, ctx);
                        self.info.resolved_paths.insert(
                            expr_id,
                            ResolvedPathTarget::StateMachineInit(
                                sym_key.clone(),
                                member.to_string(),
                            ),
                        );
                        return Some((Ty::StateMachine(sym_key), vec![]));
                    }
                    _ => {}
                }
            } else if self.diags.len() > before_diags {
                return None;
            }
        }

        let member = path.last().map_or("", String::as_str);
        let head = if path.len() > 1 {
            path[..path.len() - 1].join("::")
        } else {
            String::new()
        };
        self.diags.push(
            Diagnostic::error_key(
                "E_UNKNOWN_VARIANT",
                "E_UNKNOWN_VARIANT.msg",
                &self.file,
                span,
            )
            .with_arg("enum_name", head)
            .with_arg("variant", member),
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn check_struct_lit(
        &mut self,
        expr_id: usize,
        name: &str,
        fields: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        let before_diags = self.diags.len();
        if let Some((sym_key, kind)) =
            self.resolve_symbol_head(std::slice::from_ref(&name.to_string()), span)
        {
            match kind {
                SymKind::Struct => {
                    return self.check_struct_or_state_ctor(
                        expr_id, &sym_key, false, fields, span, env, ctx,
                    );
                }
                SymKind::StateBlock => {
                    return self.check_struct_or_state_ctor(
                        expr_id, &sym_key, true, fields, span, env, ctx,
                    );
                }
                _ => {}
            }
        } else if self.diags.len() > before_diags {
            return None;
        }
        self.diags.push(
            Diagnostic::error_key(
                "E_PARSE_UNKNOWN_TYPE",
                "E_PARSE_UNKNOWN_TYPE.msg",
                &self.file,
                span,
            )
            .with_arg("ty", name),
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn check_struct_or_state_ctor(
        &mut self,
        expr_id: usize,
        key: &str,
        is_state_block: bool,
        fields: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) -> ExprCheckRes {
        let dn = self.display_key(key);
        if is_state_block {
            if self.scope.module_kind == ModuleKind::Hotfix {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_HOTFIX_STATEFUL",
                        "E_HOTFIX_STATEFUL.construct.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("name", &dn),
                );
            }
            let sb = self.info.state_blocks.get(key)?.clone();
            self.check_named_field_inits(
                &dn,
                &sb.fields,
                Some((key, &sb.field_vis)),
                fields,
                span,
                env,
                ctx,
            );
            self.info
                .resolved_paths
                .insert(expr_id, ResolvedPathTarget::StateBlockCtor(key.to_string()));
            Some((Ty::StateBlock(key.to_string()), vec![]))
        } else {
            let sd = self.info.structs.get(key)?.clone();
            let res_ty = Ty::Struct(key.to_string());
            self.check_hotfix_no_direct_state_value(&res_ty, span);
            self.check_named_field_inits(
                &dn,
                &sd.fields,
                Some((key, &sd.field_vis)),
                fields,
                span,
                env,
                ctx,
            );
            self.info
                .resolved_paths
                .insert(expr_id, ResolvedPathTarget::StructCtor(key.to_string()));
            Some((res_ty, vec![]))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_named_field_inits(
        &mut self,
        owner: &str,
        expected_fields: &[(String, Ty)],
        field_vis_owner: Option<(&str, &[Visibility])>,
        inits: &[(String, Expr, Span)],
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
    ) {
        let exp_map: HashMap<&str, (usize, &Ty)> = expected_fields
            .iter()
            .enumerate()
            .map(|(idx, (n, t))| (n.as_str(), (idx, t)))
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
            let Some(&(idx, ety)) = exp_map.get(fname.as_str()) else {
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
            if let Some((owner_key, vis_slice)) = field_vis_owner {
                let fvis = vis_slice.get(idx).copied().unwrap_or(Visibility::Pub);
                self.check_field_visibility(owner_key, fname, fvis, *fspan);
            }
            let rest: Vec<&Expr> = inits[i + 1..].iter().map(|(_, e, _)| e).collect();
            let f_ctx = self.ctx_with_extra_expr_refs(&seq_ctx, env, &rest);
            if let Some((vty, vroots)) = self.check_expr(fexpr, env, &f_ctx, Some(ety)) {
                self.check_assignable(ety, &vty, fexpr, *fspan, owner);
                self.freeze_if_slice(&mut seq_ctx, &vty, &vroots);
            }
        }
        for (idx, (req_name, _)) in expected_fields.iter().enumerate() {
            if !seen.contains(req_name.as_str()) {
                if let Some((owner_key, vis_slice)) = field_vis_owner {
                    let fvis = vis_slice.get(idx).copied().unwrap_or(Visibility::Pub);
                    self.check_field_visibility(owner_key, req_name, fvis, span);
                }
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
            let (ty, mut roots) = self.check_expr(tail, &inner_env, &tail_ctx, expected)?;
            // 任何借用块内局部变量或块内临时右值的 Slice / StateView 均不得作为值块结果逃逸到外层作用域，报错后立即剥离深层根防重复诊断
            if let Some(vk) = self.type_view_kind(&ty) {
                if roots.iter().any(|(_, _, d)| *d > ctx.scope_depth) {
                    match vk {
                        ViewKind::StateView => {
                            let sk = self.extract_first_state_view_key(&ty).unwrap_or_default();
                            self.emit_state_view_escape(&sk, blk.span);
                        }
                        ViewKind::Slice => self.emit_slice_escape(blk.span),
                    }
                    roots.retain(|(_, _, d)| *d <= ctx.scope_depth);
                }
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
                    .with_expected_found("Bool", self.fmt_ty(&cty)),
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

        let pre_moves = self.move_states.clone();
        let then_res = self.check_value_block(&node.then_block, env, ctx, expected);
        let then_moves = self.move_states.clone();
        self.move_states = pre_moves.clone();

        let else_res = match eb.as_ref() {
            ElseBranch::Block(b) => self.check_value_block(b, env, ctx, expected),
            ElseBranch::ElseIf(inner) => self.check_if_expr(inner, env, ctx, expected),
        };
        let else_moves = self.move_states.clone();

        let ((tty, mut troots), (ety, eroots)) = (then_res?, else_res?);
        let then_div = tty == Ty::Never;
        let else_div = ety == Ty::Never;
        self.move_states = match (then_div, else_div) {
            (false, false) => merge_move_maps(&then_moves, &else_moves),
            (false, true) => then_moves,
            (true, false) => else_moves,
            (true, true) => pre_moves,
        };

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

        // 预判被匹配位置表达式是否为“全只读 Move 匹配”（若是则借用不消费，支持热更只读解构 `StateView` 下状态机）
        let consume_scrut = match self.peek_place_ty(scrutinee, env, ctx) {
            Some(pt) if pt.ownership_kind(self.tables()).is_move() => {
                let binds_move = self.match_arms_bind_any_move(&pt, arms);
                // 拦截只读 `self` 方法内的消费型 `match self`（闭环 Major-03 / T1-09）
                if binds_move
                    && self
                        .expr_root_var(scrutinee, env, ctx)
                        .and_then(|(_, rname, _)| env.get(&rname))
                        .is_some_and(|e| e.is_borrowed_self)
                {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_MOVE_OUT_OF_BORROWED_SELF",
                            "E_MOVE_OUT_OF_BORROWED_SELF.msg",
                            &self.file,
                            scrutinee.span,
                        )
                        .with_arg(
                            "detail",
                            "cannot destructure Move bindings out of read-only `self` in `match`",
                        ),
                    );
                    false
                } else {
                    binds_move
                }
            }
            _ => true,
        };
        let Some((scrut_ty, scrut_roots)) =
            self.check_expr_mode(scrutinee, env, &scrut_ctx, None, consume_scrut)
        else {
            return (None, vec![], false, false);
        };
        let is_readonly_move = scrut_ty.ownership_kind(self.tables()).is_move()
            && !self.match_arms_bind_any_move(&scrut_ty, arms);
        if is_readonly_move {
            self.info.readonly_matches.insert(match_id);
        }
        let readonly_freeze_roots = if is_readonly_move {
            self.derive_view_roots(scrutinee, env, ctx)
        } else {
            vec![]
        };

        let mut matrix: Vec<Vec<NormPat>> = Vec::new();
        let mut has_top_wildcard = false;
        let mut arm_ty_acc: Option<Ty> = None;
        let mut all_roots: SliceRoots = Vec::new();
        let mut all_arms_return = true;
        let mut all_arms_diverge = true;
        let pre_arm_moves = self.move_states.clone();
        let mut surviving_arm_moves: Vec<HashMap<usize, MoveState>> = Vec::new();

        for (arm_idx, arm) in arms.iter().enumerate() {
            let mut first_binds: Option<BTreeMap<String, Ty>> = None;
            let mut norm_alts = Vec::new();
            for pat in &arm.patterns {
                if matches!(pat.kind, PatternKind::Wildcard | PatternKind::Binding(_)) {
                    has_top_wildcard = true;
                }
                let mut binds = BTreeMap::new();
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
                self.tables(),
            ) {
                self.diags.push(Diagnostic::warning_key(
                    "W_MATCH_UNREACHABLE_ARM",
                    "W_MATCH_UNREACHABLE_ARM.msg",
                    &self.file,
                    arm.span,
                ));
            }
            matrix.push(vec![arm_pat]);

            self.move_states = pre_arm_moves.clone();
            let mut arm_env = env.clone();
            let mut arm_ctx = ctx.clone();
            arm_ctx.scope_depth += 1;
            if is_readonly_move {
                for (rvid, rname, _) in &readonly_freeze_roots {
                    if *rvid != 0 {
                        arm_ctx
                            .temp_frozen_roots
                            .push((*rvid, rname.clone(), ViewKind::Slice));
                    }
                }
            }
            if let Some(binds) = first_binds {
                if is_readonly_move {
                    let rebinds: Vec<(String, Ty)> =
                        binds.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    if !rebinds.is_empty() {
                        self.info
                            .readonly_match_arm_rebinds
                            .insert((match_id, arm_idx), rebinds);
                    }
                }
                for (bname, bty) in binds {
                    if arm_ctx.is_async_fn && bty.contains_state_or_sm(self.tables()) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_ASYNC_FORBIDDEN_STATE_OR_SM",
                                "E_ASYNC_FORBIDDEN_STATE_OR_SM.msg",
                                &self.file,
                                arm.span,
                            )
                            .with_arg("context", &arm_ctx.fn_name)
                            .with_arg("ty", self.fmt_ty(&bty)),
                        );
                    }
                    let vid = self.alloc_var_id();
                    self.move_states.insert(vid, MoveState::Live);
                    let broots = if let Some(vk) = self.type_view_kind(&bty) {
                        arm_ctx
                            .active_slices
                            .insert(vid, (bname.clone(), vk, scrut_roots.clone()));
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
                            is_borrowed_self: false,
                            scope_depth: arm_ctx.scope_depth,
                            slice_roots: broots,
                        },
                    );
                }
            }

            let mut arm_diverges = false;
            if is_expr {
                if let Some((bty, broots)) =
                    self.check_expr(&arm.body, &arm_env, &arm_ctx, expected)
                {
                    if let Some(vk) = self.type_view_kind(&bty) {
                        if broots.iter().any(|(_, _, d)| *d > ctx.scope_depth) {
                            match vk {
                                ViewKind::StateView => {
                                    let sk = self
                                        .extract_first_state_view_key(&bty)
                                        .unwrap_or_default();
                                    self.emit_state_view_escape(&sk, arm.body.span);
                                }
                                ViewKind::Slice => self.emit_slice_escape(arm.body.span),
                            }
                        }
                    }
                    if bty != Ty::Never {
                        all_arms_return = false;
                        all_arms_diverge = false;
                        if let Some(ex) = expected {
                            self.check_assignable(ex, &bty, &arm.body, arm.span, "match arm");
                        }
                    } else {
                        arm_diverges = true;
                    }
                    all_roots.extend(
                        broots
                            .into_iter()
                            .filter(|(_, _, d)| *d <= ctx.scope_depth),
                    );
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
                                    if let Some(vk) = self.type_view_kind(&ty) {
                                        if roots.iter().any(|(_, _, d)| *d > ctx.scope_depth) {
                                            match vk {
                                                ViewKind::StateView => {
                                                    let sk = self
                                                        .extract_first_state_view_key(&ty)
                                                        .unwrap_or_default();
                                                    self.emit_state_view_escape(&sk, blk.span);
                                                }
                                                ViewKind::Slice => self.emit_slice_escape(blk.span),
                                            }
                                        }
                                    }
                                    let is_n = ty == Ty::Never;
                                    if !is_n {
                                        self.warn_if_unused_iterator(&ty, t.span);
                                    }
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
                        } else {
                            arm_diverges = true;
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
                                self.warn_if_unused_iterator(&ty, arm.body.span);
                                all_arms_return = false;
                                all_arms_diverge = false;
                            } else {
                                arm_diverges = true;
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
            if !arm_diverges {
                surviving_arm_moves.push(self.move_states.clone());
            }
        }

        if let Some(first) = surviving_arm_moves.into_iter().reduce(|acc, m| merge_move_maps(&acc, &m))
        {
            self.move_states = first;
        } else {
            self.move_states = pre_arm_moves;
        }

        // 穷尽性检验
        let still_missing = is_useful(
            &matrix,
            &[NormPat::Wild],
            std::slice::from_ref(&scrut_ty),
            self.tables(),
        );
        if still_missing {
            let missing = witness_missing(&matrix, &scrut_ty, self.tables());
            self.diags.push(
                Diagnostic::error_key(
                    "E_MATCH_NON_EXHAUSTIVE",
                    "E_MATCH_NON_EXHAUSTIVE.msg",
                    &self.file,
                    span,
                )
                .with_arg("ty", self.fmt_ty(&scrut_ty))
                .with_arg("missing", &missing)
                .with_hint_key("E_MATCH_NON_EXHAUSTIVE.hint"),
            );
            all_arms_return = false;
        } else if scrut_ty.contains_refinement(self.tables()) && !has_top_wildcard {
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

    fn is_with_capturable_ty(ty: &Ty) -> bool {
        matches!(
            ty.strip_refinement(),
            Ty::Unit | Ty::Bool | Ty::Int { .. } | Ty::Fixed { .. } | Ty::Bps { .. } | Ty::Str
        )
    }

    /// 收集语句序列中所有引用（读或赋值目标根）到的外层变量 `VarId`。
    fn collect_with_outer_refs_in_stmts(
        stmts: &[Stmt],
        outer_visible: &HashMap<String, usize>,
        out: &mut HashSet<usize>,
    ) {
        crate::checker_pat::collect_outer_var_refs_incl_assigns_in_stmts(stmts, outer_visible, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn check_with_expr(
        &mut self,
        expr_id: usize,
        w: &WithExpr,
        span: Span,
        env: &HashMap<String, VarEntry>,
        ctx: &CheckCtx<'_>,
        expected: Option<&Ty>,
    ) -> ExprCheckRes {
        if ctx.in_const_ctx {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_FN_FORBIDDEN_CONSTRUCT",
                    "E_CONST_FN_FORBIDDEN_CONSTRUCT.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("detail", "with expression"),
            );
        } else if ctx.in_pure_predicate {
            self.diags.push(
                Diagnostic::error_key(
                    "E_EFFECT_VIOLATION",
                    "E_EFFECT_VIOLATION.direct.msg",
                    &self.file,
                    span,
                )
                .with_arg("context", &ctx.fn_name)
                .with_arg("effect", w.effect_path.join("::"))
                .with_arg("method", "with"),
            );
        }

        let before_diags = self.diags.len();
        let Some(eff_key) = self.resolve_effect_path(&w.effect_path, w.effect_span) else {
            if self.diags.len() == before_diags {
                let raw = w.effect_path.join("::");
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_EFFECT",
                        "E_UNKNOWN_EFFECT.uses.msg",
                        &self.file,
                        w.effect_span,
                    )
                    .with_arg("fn_name", &ctx.fn_name)
                    .with_arg("effect", &raw)
                    .with_symbol(&raw)
                    .with_hint_key("E_UNKNOWN_EFFECT.uses.hint"),
                );
            }
            return self.check_value_block(&w.body, env, ctx, expected);
        };

        self.check_hotfix_effect_allowed(&eff_key, w.effect_span);
        let eff_disp = self.display_key(&eff_key);
        let eff_methods = self
            .info
            .effect_sigs
            .get(&eff_key)
            .cloned()
            .unwrap_or_default();

        // 1. 校验方法集合 1:1 匹配、签名一致与不可变标量/Str 捕获约束
        let mut seen_methods = HashSet::new();
        let mut valid_captures: BTreeMap<String, Ty> = BTreeMap::new();
        let outer_vis = Self::visible_var_ids(env);

        for m in &w.methods {
            if !seen_methods.insert(m.name.clone()) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_WITH_UNKNOWN_METHOD",
                        "E_WITH_UNKNOWN_METHOD.msg",
                        &self.file,
                        m.span,
                    )
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", &m.name),
                );
                continue;
            }
            let Some((exp_params, exp_ret)) = eff_methods.get(&m.name).cloned() else {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_WITH_UNKNOWN_METHOD",
                        "E_WITH_UNKNOWN_METHOD.msg",
                        &self.file,
                        m.span,
                    )
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", &m.name),
                );
                continue;
            };
            let exp_async = self
                .info
                .effect_async_methods
                .contains(&(eff_key.clone(), m.name.clone()));

            let mut actual_params = Vec::with_capacity(m.params.len());
            for p in &m.params {
                if let Some(ty) = self.resolve_type(&p.ty, p.span, false) {
                    actual_params.push(ty);
                }
            }
            let actual_ret = self
                .resolve_type(&m.ret_ty, m.span, false)
                .unwrap_or(Ty::Unit);

            let sig_ok = m.is_async == exp_async
                && actual_params.len() == exp_params.len()
                && actual_params
                    .iter()
                    .zip(exp_params.iter())
                    .all(|(a, b)| a == b)
                && actual_ret == exp_ret;
            if !sig_ok {
                let detail = format!(
                    "expected {}fn({}) -> {}, found {}fn({}) -> {}",
                    if exp_async { "async " } else { "" },
                    exp_params
                        .iter()
                        .map(|t| self.fmt_ty(t))
                        .collect::<Vec<_>>()
                        .join(", "),
                    self.fmt_ty(&exp_ret),
                    if m.is_async { "async " } else { "" },
                    actual_params
                        .iter()
                        .map(|t| self.fmt_ty(t))
                        .collect::<Vec<_>>()
                        .join(", "),
                    self.fmt_ty(&actual_ret),
                );
                self.diags.push(
                    Diagnostic::error_key(
                        "E_WITH_SIG_MISMATCH",
                        "E_WITH_SIG_MISMATCH.msg",
                        &self.file,
                        m.span,
                    )
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", &m.name)
                    .with_arg("detail", detail),
                );
            }

            // 收集该方法体引用的所有外层变量，严格核验不可变标量原语或 Str 捕获铁律
            let mut m_outer_vis = outer_vis.clone();
            for p in &m.params {
                m_outer_vis.remove(&p.name);
            }
            let mut ref_vids = HashSet::new();
            Self::collect_with_outer_refs_in_stmts(&m.body, &m_outer_vis, &mut ref_vids);

            let mut m_env: HashMap<String, VarEntry> = HashMap::new();
            let mut ref_outer_names: Vec<(&String, &VarEntry)> = env
                .iter()
                .filter(|(n, e)| m_outer_vis.contains_key(*n) && ref_vids.contains(&e.var_id))
                .collect();
            ref_outer_names.sort_by(|a, b| a.0.cmp(b.0));

            let saved_moves = self.move_states.clone();
            let saved_rebinds = self.rebound_slice_roots.clone();
            let saved_loop_live = std::mem::take(&mut self.loop_outer_live_stack);
            let saved_loop_break = std::mem::take(&mut self.loop_break_moves_stack);
            self.move_states.clear();
            self.rebound_slice_roots.clear();

            for (vname, entry) in ref_outer_names {
                if entry.mutable {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_WITH_CAPTURE_FORBIDDEN",
                            "E_WITH_CAPTURE_FORBIDDEN.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("name", vname)
                        .with_arg("detail", "mutable binding"),
                    );
                } else if !Self::is_with_capturable_ty(&entry.ty) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_WITH_CAPTURE_FORBIDDEN",
                            "E_WITH_CAPTURE_FORBIDDEN.msg",
                            &self.file,
                            m.span,
                        )
                        .with_arg("name", vname)
                        .with_arg("detail", self.fmt_ty(&entry.ty)),
                    );
                } else {
                    valid_captures.insert(vname.clone(), entry.ty.clone());
                }
                let vid = self.alloc_var_id();
                self.move_states.insert(vid, MoveState::Live);
                m_env.insert(
                    vname.clone(),
                    VarEntry {
                        var_id: vid,
                        ty: entry.ty.clone(),
                        mutable: false,
                        is_borrowed_self: false,
                        scope_depth: 0,
                        slice_roots: vec![],
                    },
                );
            }

            let mut init_active_slices = HashMap::new();
            for (p, pty) in m.params.iter().zip(exp_params.iter()) {
                self.check_not_shadowing_const(&p.name, p.span);
                let vid = self.alloc_var_id();
                self.move_states.insert(vid, MoveState::Live);
                let roots = if let Some(vk) = self.type_view_kind(pty) {
                    let r = vec![(vid, p.name.clone(), 0)];
                    init_active_slices.insert(vid, (p.name.clone(), vk, r.clone()));
                    r
                } else {
                    vec![]
                };
                if m_env
                    .insert(
                        p.name.clone(),
                        VarEntry {
                            var_id: vid,
                            ty: pty.clone(),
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

            // 处理器方法体内效应权限严格等于外层 `ctx.allowed_effects`（不含本次新压入的 eff_key！）
            let m_ctx = CheckCtx {
                fn_name: format!("{}::with_{}::{}", ctx.fn_name, eff_disp, m.name),
                ret_ty: exp_ret.clone(),
                allowed_effects: ctx.allowed_effects.clone(),
                allowed_reads: if m.is_async {
                    HashSet::new()
                } else {
                    ctx.allowed_reads.clone()
                },
                in_pure_predicate: false,
                in_contract: false,
                in_sm_guard: false,
                in_const_ctx: false,
                is_async_fn: m.is_async,
                in_slice_for_loop: false,
                has_temp_view_in_expr: false,
                direct_await_expr_id: None,
                ensures_param_vids: Vec::new(),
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
            let (returns, _) = self.check_stmts(&m.body, None, &mut m_env, &m_ctx);
            if !returns {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_MISSING_RETURN",
                        "E_MISSING_RETURN.msg",
                        &self.file,
                        m.span,
                    )
                    .with_arg("fn_name", &m.name)
                    .with_arg("ret_ty", self.fmt_ty(&exp_ret))
                    .with_symbol(&m.name)
                    .with_hint_key("E_MISSING_RETURN.hint"),
                );
            }

            self.move_states = saved_moves;
            self.rebound_slice_roots = saved_rebinds;
            self.loop_outer_live_stack = saved_loop_live;
            self.loop_break_moves_stack = saved_loop_break;
        }

        let mut expected_names: Vec<&String> = eff_methods.keys().collect();
        expected_names.sort();
        for req_name in expected_names {
            if !seen_methods.contains(req_name) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_WITH_MISSING_METHOD",
                        "E_WITH_MISSING_METHOD.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("effect", &eff_disp)
                    .with_arg("method", req_name),
                );
            }
        }

        self.info
            .resolved_with_effects
            .insert(expr_id, eff_key.clone());
        self.info
            .with_captures
            .insert(expr_id, valid_captures.into_iter().collect());

        // 2. 效应消除律：在 `in { body }` 内允许使用 `eff_key`
        let mut body_ctx = ctx.clone();
        body_ctx.allowed_effects.insert(eff_key);
        self.check_value_block(&w.body, env, &body_ctx, expected)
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
                    .with_arg("expected", self.fmt_ty(&base_ty))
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
                // 若名称命中当前作用域内可见的顶层常量：标量常量按常量模式处理，非标量报遮蔽错误
                if let Some((const_key, SymKind::Const)) =
                    self.resolve_symbol_head(std::slice::from_ref(name), pat.span)
                {
                    return self.check_const_pattern(
                        &const_key, name, base_ty, pat.span, true,
                    );
                }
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
                        .with_arg("expected", self.fmt_ty(base_ty))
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
            PatternKind::VariantUnit { path } => {
                if path.len() == 2 && path[0] == "Option" && path[1] == "None" {
                    if !matches!(base_ty, Ty::Option(_)) {
                        self.emit_pat_mismatch(base_ty, "Option::None", pat.span);
                        return NormPat::Wild;
                    }
                    return NormPat::Ctor("Option::None".to_string(), vec![]);
                }
                {
                    let before_c = self.diags.len();
                    if let Some((const_key, SymKind::Const)) = self.resolve_symbol_head(path, pat.span)
                    {
                        return self.check_const_pattern(
                            &const_key,
                            &path.join("::"),
                            base_ty,
                            pat.span,
                            false,
                        );
                    }
                    if self.diags.len() > before_c {
                        return NormPat::Wild;
                    }
                }
                if (path.len() == 2 || path.len() == 3) && matches!(base_ty, Ty::Enum(_)) {
                    let Ty::Enum(ename) = base_ty else {
                        unreachable!();
                    };
                    let head = &path[..path.len() - 1];
                    let variant = path.last().unwrap().as_str();
                    let before = self.diags.len();
                    if let Some((key, SymKind::Enum)) = self.resolve_symbol_head(head, pat.span) {
                        if &key == ename {
                            if let Some(ed) = self.info.enums.get(ename) {
                                if let Some(v) = ed.variants.iter().find(|v| v.name == variant) {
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
                                        .with_arg("enum_name", self.display_key(ename))
                                        .with_arg("variant", variant),
                                    );
                                    return NormPat::Wild;
                                }
                            }
                        }
                    } else if self.diags.len() > before {
                        return NormPat::Wild;
                    }
                }
                self.emit_pat_mismatch(base_ty, &path.join("::"), pat.span);
                NormPat::Wild
            }
            PatternKind::VariantTuple { path, pats } => {
                if path.len() == 2 && path[0] == "Option" && path[1] == "Some" {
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
                if path.len() == 2 && path[0] == "Result" && (path[1] == "Ok" || path[1] == "Err") {
                    let variant = path[1].as_str();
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
                if (path.len() == 2 || path.len() == 3) && matches!(base_ty, Ty::Enum(_)) {
                    let Ty::Enum(ename) = base_ty else {
                        unreachable!();
                    };
                    let head = &path[..path.len() - 1];
                    let variant = path.last().unwrap().as_str();
                    let before = self.diags.len();
                    if let Some((key, SymKind::Enum)) = self.resolve_symbol_head(head, pat.span) {
                        if &key == ename {
                            if let Some(ed) = self.info.enums.get(ename).cloned() {
                                if let Some(v) = ed.variants.iter().find(|v| v.name == variant) {
                                    if let EnumVariantDefKind::Tuple(ref ftys) = v.kind {
                                        if pats.len() != ftys.len() {
                                            self.diags.push(
                                                Diagnostic::error_key(
                                                    "E_ARG_COUNT",
                                                    "E_ARG_COUNT.fn.msg",
                                                    &self.file,
                                                    pat.span,
                                                )
                                                .with_arg(
                                                    "callee",
                                                    format!("{}::{variant}", self.display_key(ename)),
                                                )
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
                                        .with_arg("enum_name", self.display_key(ename))
                                        .with_arg("variant", variant),
                                    );
                                    return NormPat::Wild;
                                }
                            }
                        }
                    } else if self.diags.len() > before {
                        return NormPat::Wild;
                    }
                }
                self.emit_pat_mismatch(base_ty, &format!("{}(...)", path.join("::")), pat.span);
                NormPat::Wild
            }
            PatternKind::VariantStruct {
                path,
                fields,
                has_rest,
            } => {
                // 1. 2 段模块限定结构体 / 冷态块模式：`alias::Point { ... }` / `alias::Book { ... }`
                if path.len() == 2 && self.scope.imported_mods.contains_key(&path[0]) {
                    let before = self.diags.len();
                    if let Some((key, kind)) = self.resolve_symbol_head(path, pat.span) {
                        match (kind, base_ty) {
                            (SymKind::Struct, Ty::Struct(sname)) if &key == sname => {
                                if let Some(sd) = self.info.structs.get(sname).cloned() {
                                    let dn = self.display_key(sname);
                                    let subs = self.check_struct_pat_fields(
                                        &dn,
                                        &sd.fields,
                                        Some((sname.as_str(), &sd.field_vis)),
                                        fields,
                                        *has_rest,
                                        pat.span,
                                        binds,
                                    );
                                    return NormPat::Ctor(sname.clone(), subs);
                                }
                            }
                            (SymKind::StateBlock, Ty::StateBlock(sname)) if &key == sname => {
                                if let Some(sb) = self.info.state_blocks.get(sname).cloned() {
                                    let dn = self.display_key(sname);
                                    let subs = self.check_struct_pat_fields(
                                        &dn,
                                        &sb.fields,
                                        Some((sname.as_str(), &sb.field_vis)),
                                        fields,
                                        *has_rest,
                                        pat.span,
                                        binds,
                                    );
                                    return NormPat::Ctor(sname.clone(), subs);
                                }
                            }
                            _ => {}
                        }
                    } else if self.diags.len() > before {
                        return NormPat::Wild;
                    }
                }

                // 2. 枚举结构体变体模式（2~3 段）
                if let Ty::Enum(ename) = base_ty {
                    if path.len() == 2 || path.len() == 3 {
                        let head = &path[..path.len() - 1];
                        let variant = path.last().unwrap().as_str();
                        let before = self.diags.len();
                        if let Some((key, SymKind::Enum)) = self.resolve_symbol_head(head, pat.span)
                        {
                            if &key == ename {
                                if let Some(ed) = self.info.enums.get(ename).cloned() {
                                    if let Some(v) = ed.variants.iter().find(|v| v.name == variant)
                                    {
                                        if let EnumVariantDefKind::Struct(ref decl_fields) = v.kind
                                        {
                                            let owner =
                                                format!("{}::{variant}", self.display_key(ename));
                                            let subs = self.check_struct_pat_fields(
                                                &owner,
                                                decl_fields,
                                                None,
                                                fields,
                                                *has_rest,
                                                pat.span,
                                                binds,
                                            );
                                            return NormPat::Ctor(
                                                format!("{ename}::{variant}"),
                                                subs,
                                            );
                                        }
                                    } else {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_UNKNOWN_VARIANT",
                                                "E_UNKNOWN_VARIANT.msg",
                                                &self.file,
                                                pat.span,
                                            )
                                            .with_arg("enum_name", self.display_key(ename))
                                            .with_arg("variant", variant),
                                        );
                                        return NormPat::Wild;
                                    }
                                }
                            }
                        } else if self.diags.len() > before {
                            return NormPat::Wild;
                        }
                    }
                }

                // 3. 一等状态机状态模式（2~3 段 `Order::Pending { ... }` / `alias::Order::Pending { ... }`）
                if let Ty::StateMachine(sm_key) = base_ty {
                    if path.len() == 2 || path.len() == 3 {
                        let head = &path[..path.len() - 1];
                        let st_name = path.last().unwrap().as_str();
                        let before = self.diags.len();
                        if let Some((key, SymKind::StateMachine)) =
                            self.resolve_symbol_head(head, pat.span)
                        {
                            if &key == sm_key {
                                if let Some(sm) = self.info.state_machines.get(sm_key).cloned() {
                                    if let Some((_, decl_fields, _)) =
                                        sm.states.iter().find(|(n, _, _)| n == st_name)
                                    {
                                        let owner =
                                            format!("{}::{st_name}", self.display_key(sm_key));
                                        let subs = self.check_struct_pat_fields(
                                            &owner,
                                            decl_fields,
                                            None,
                                            fields,
                                            *has_rest,
                                            pat.span,
                                            binds,
                                        );
                                        return NormPat::Ctor(format!("{sm_key}::{st_name}"), subs);
                                    } else {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_SM_UNKNOWN_STATE",
                                                "E_SM_UNKNOWN_STATE.from.msg",
                                                &self.file,
                                                pat.span,
                                            )
                                            .with_arg("sm", self.display_key(sm_key))
                                            .with_arg("state", st_name),
                                        );
                                        return NormPat::Wild;
                                    }
                                }
                            }
                        } else if self.diags.len() > before {
                            return NormPat::Wild;
                        }
                    }
                }

                // 4. 一等状态机事件模式（3~4 段 `Order::Event::Fill { ... }`）
                if let Ty::StateMachineEvent(sm_key) = base_ty {
                    if (path.len() == 3 && path[1] == "Event")
                        || (path.len() == 4 && path[2] == "Event")
                    {
                        let head = &path[..path.len() - 2];
                        let ev_name = path.last().unwrap().as_str();
                        let before = self.diags.len();
                        if let Some((key, SymKind::StateMachine)) =
                            self.resolve_symbol_head(head, pat.span)
                        {
                            if &key == sm_key {
                                if let Some(sm) = self.info.state_machines.get(sm_key).cloned() {
                                    if let Some((_, decl_fields)) =
                                        sm.events.iter().find(|(n, _)| n == ev_name)
                                    {
                                        let owner = format!(
                                            "{}::Event::{ev_name}",
                                            self.display_key(sm_key)
                                        );
                                        let subs = self.check_struct_pat_fields(
                                            &owner,
                                            decl_fields,
                                            None,
                                            fields,
                                            *has_rest,
                                            pat.span,
                                            binds,
                                        );
                                        return NormPat::Ctor(
                                            format!("{sm_key}::Event::{ev_name}"),
                                            subs,
                                        );
                                    } else {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_SM_UNKNOWN_EVENT",
                                                "E_SM_UNKNOWN_EVENT.on.msg",
                                                &self.file,
                                                pat.span,
                                            )
                                            .with_arg("sm", self.display_key(sm_key))
                                            .with_arg("event", ev_name),
                                        );
                                        return NormPat::Wild;
                                    }
                                }
                            }
                        } else if self.diags.len() > before {
                            return NormPat::Wild;
                        }
                    }
                }

                // 5. 一等状态机错误模式（3~4 段 `Order::Error::Denied { ... }`）
                if let Ty::StateMachineError(sm_key) = base_ty {
                    if (path.len() == 3 && path[1] == "Error")
                        || (path.len() == 4 && path[2] == "Error")
                    {
                        let head = &path[..path.len() - 2];
                        let err_name = path.last().unwrap().as_str();
                        let before = self.diags.len();
                        if let Some((key, SymKind::StateMachine)) =
                            self.resolve_symbol_head(head, pat.span)
                        {
                            if &key == sm_key {
                                let decl_fields: Vec<(String, Ty)> = match err_name {
                                    "Denied" | "NoMatchingGuard" => vec![
                                        ("state".to_string(), Ty::Str),
                                        ("event".to_string(), Ty::Str),
                                    ],
                                    "TerminalState" => vec![("state".to_string(), Ty::Str)],
                                    _ => {
                                        self.diags.push(
                                            Diagnostic::error_key(
                                                "E_UNKNOWN_VARIANT",
                                                "E_UNKNOWN_VARIANT.msg",
                                                &self.file,
                                                pat.span,
                                            )
                                            .with_arg(
                                                "enum_name",
                                                format!("{}::Error", self.display_key(sm_key)),
                                            )
                                            .with_arg("variant", err_name),
                                        );
                                        return NormPat::Wild;
                                    }
                                };
                                let owner =
                                    format!("{}::Error::{err_name}", self.display_key(sm_key));
                                let subs = self.check_struct_pat_fields(
                                    &owner,
                                    &decl_fields,
                                    None,
                                    fields,
                                    *has_rest,
                                    pat.span,
                                    binds,
                                );
                                return NormPat::Ctor(
                                    format!("{sm_key}::Error::{err_name}"),
                                    subs,
                                );
                            }
                        } else if self.diags.len() > before {
                            return NormPat::Wild;
                        }
                    }
                }

                self.emit_pat_mismatch(
                    base_ty,
                    &format!("{} {{ ... }}", path.join("::")),
                    pat.span,
                );
                NormPat::Wild
            }
            PatternKind::Struct {
                struct_name,
                fields,
                has_rest,
            } => {
                let before = self.diags.len();
                if let Some((key, kind)) =
                    self.resolve_symbol_head(std::slice::from_ref(struct_name), pat.span)
                {
                    match (kind, base_ty) {
                        (SymKind::Struct, Ty::Struct(sname)) if &key == sname => {
                            if let Some(sd) = self.info.structs.get(sname).cloned() {
                                let dn = self.display_key(sname);
                                let subs = self.check_struct_pat_fields(
                                    &dn,
                                    &sd.fields,
                                    Some((sname.as_str(), &sd.field_vis)),
                                    fields,
                                    *has_rest,
                                    pat.span,
                                    binds,
                                );
                                return NormPat::Ctor(sname.clone(), subs);
                            }
                        }
                        (SymKind::StateBlock, Ty::StateBlock(sname)) if &key == sname => {
                            if let Some(sb) = self.info.state_blocks.get(sname).cloned() {
                                let dn = self.display_key(sname);
                                let subs = self.check_struct_pat_fields(
                                    &dn,
                                    &sb.fields,
                                    Some((sname.as_str(), &sb.field_vis)),
                                    fields,
                                    *has_rest,
                                    pat.span,
                                    binds,
                                );
                                return NormPat::Ctor(sname.clone(), subs);
                            }
                        }
                        _ => {}
                    }
                } else if self.diags.len() > before {
                    return NormPat::Wild;
                }
                self.emit_pat_mismatch(base_ty, &format!("{struct_name} {{ ... }}"), pat.span);
                NormPat::Wild
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_struct_pat_fields(
        &mut self,
        owner: &str,
        decl_fields: &[(String, Ty)],
        field_vis_owner: Option<(&str, &[Visibility])>,
        pat_fields: &[(String, Pattern, Span)],
        has_rest: bool,
        span: Span,
        binds: &mut BTreeMap<String, Ty>,
    ) -> Vec<NormPat> {
        let mut by_name: HashMap<&str, (&Pattern, Span)> = HashMap::new();
        for (fname, fpat, fspan) in pat_fields {
            if let Some((idx, _)) = decl_fields
                .iter()
                .enumerate()
                .find(|(_, (dn, _))| dn == fname)
            {
                if let Some((owner_key, vis_slice)) = field_vis_owner {
                    let fvis = vis_slice.get(idx).copied().unwrap_or(Visibility::Pub);
                    self.check_field_visibility(owner_key, fname, fvis, *fspan);
                }
            } else {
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
            if by_name.insert(fname.as_str(), (fpat, *fspan)).is_some() {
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
            if let Some(&(fpat, _)) = by_name.get(dname.as_str()) {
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
            .with_arg("expected", self.fmt_ty(expected))
            .with_arg("found", found),
        );
    }

    fn check_state_machine(&mut self, sm: &StateMachineDecl) {
        let sm_key = self.scope.canonicalize_local(&sm.name);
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
                if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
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
                .insert((sm_key.clone(), s.name.clone()), flds.clone());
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
                if let Some(ty) = self.resolve_type(&f.ty, f.span, false) {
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
                .insert((sm_key.clone(), ev.name.clone()), flds.clone());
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

                    let prev_moves = std::mem::take(&mut self.move_states);
                    let mut state_field_vids = HashMap::new();
                    for fnm in from_fields.keys() {
                        let vid = self.alloc_var_id();
                        self.move_states.insert(vid, MoveState::Live);
                        state_field_vids.insert(fnm.clone(), vid);
                    }
                    let mut event_field_vids = HashMap::new();
                    for fnm in ev_fields.keys() {
                        let vid = self.alloc_var_id();
                        self.move_states.insert(vid, MoveState::Live);
                        event_field_vids.insert(fnm.clone(), vid);
                    }

                    let mut sm_ctx = CheckCtx {
                        fn_name: format!("{}.{from_state}+{event}", sm.name),
                        ret_ty: Ty::Unit,
                        allowed_effects: HashSet::new(),
                        allowed_reads: HashSet::new(),
                        in_pure_predicate: true,
                        in_contract: false,
                        in_sm_guard: true,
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
                        active_slices: HashMap::new(),
                        temp_frozen_roots: Vec::new(),
                        state_fields: Some((from_state.as_str(), from_fields)),
                        event_fields: Some((event.as_str(), ev_fields)),
                        state_field_vids: Some(&state_field_vids),
                        event_field_vids: Some(&event_field_vids),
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
                                    .with_expected_found("Bool", self.fmt_ty(&gty)),
                                );
                            }
                        }
                    }

                    // 守卫求值结束，进入目标状态字段构造（允许单次 Move 消耗 state/event 字段）
                    sm_ctx.in_sm_guard = false;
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
                    self.move_states = prev_moves;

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

    /// 将路径泛型参数（整数容量字面量、已登记 `const` 路径或 `T::BYTES_LEN`）统一归一化为 `ConstCap`；
    /// 若实参明显是类型名（如 `FixedStr<I32>`），返回 `None` 以便调用点精准报 `E_TYPE_MISMATCH`。
    pub(crate) fn path_arg_as_const_cap(&mut self, arg: &PathArg) -> Option<ConstCap> {
        match arg {
            PathArg::ConstCap(c) => Some(c.clone()),
            PathArg::Type(TypeRef::Named {
                name,
                type_args,
                range: None,
                span,
            }) if type_args.is_empty() => {
                if is_reserved_type_name(name) {
                    return None;
                }
                let segs = vec![name.clone()];
                if matches!(self.resolve_symbol_head(&segs, *span), Some((_, SymKind::Const))) {
                    Some(ConstCap::Path(segs, *span))
                } else {
                    None
                }
            }
            PathArg::Type(TypeRef::Qualified {
                segments,
                type_args,
                range: None,
                span,
            }) if type_args.is_empty() => {
                let is_bytes_len =
                    segments.len() >= 2 && segments.last().map(String::as_str) == Some("BYTES_LEN");
                if is_bytes_len
                    || matches!(self.resolve_symbol_head(segments, *span), Some((_, SymKind::Const)))
                {
                    Some(ConstCap::Path(segments.clone(), *span))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 校验局部变量、函数参数与循环变量不得遮蔽当前作用域可见的顶层常量（`E_CONST_SHADOWED`）。
    pub(crate) fn check_not_shadowing_const(&mut self, name: &str, span: Span) {
        if let Some((_, SymKind::Const)) =
            self.resolve_symbol_head(std::slice::from_ref(&name.to_string()), span)
        {
            self.diags.push(
                Diagnostic::error_key(
                    "E_CONST_SHADOWED",
                    "E_CONST_SHADOWED.msg",
                    &self.file,
                    span,
                )
                .with_arg("name", name)
                .with_symbol(name),
            );
        }
    }

    /// 解析值表达式中的顶层常量引用（`CONST` 或 `alias::CONST`），登记 `ConstRef` 并对标量常量同步注入 `FoldedConst`。
    fn try_resolve_const_value_ref(
        &mut self,
        expr_id: usize,
        segs: &[String],
        span: Span,
    ) -> Option<Ty> {
        let (const_key, SymKind::Const) = self.resolve_symbol_head(segs, span)? else {
            return None;
        };
        let cd = self.info.const_defs.get(&const_key)?.clone();
        self.info
            .resolved_paths
            .insert(expr_id, ResolvedPathTarget::ConstRef(const_key));
        if let Some(ref val) = cd.evaluated {
            match (cd.ty.strip_refinement(), val) {
                (Ty::Int { width, .. }, _) => {
                    if let Some(iv) = host_val_to_i128(val) {
                        self.info
                            .folded_consts
                            .insert(expr_id, FoldedConst::Int(width, iv));
                    }
                }
                (Ty::Fixed { name, .. }, HostVal::I64(raw)) => {
                    self.info
                        .folded_consts
                        .insert(expr_id, FoldedConst::Fixed(name, *raw));
                }
                (Ty::Bps { .. }, HostVal::I64(raw)) => {
                    self.info
                        .folded_consts
                        .insert(expr_id, FoldedConst::Bps(*raw));
                }
                _ => {}
            }
        }
        Some(cd.ty)
    }

    /// 检查 `match` 分支中的常量模式（支持 `CONST` 与 `alias::CONST`，产精确区间或布尔 `NormPat`）。
    fn check_const_pattern(
        &mut self,
        const_key: &str,
        disp: &str,
        base_ty: &Ty,
        span: Span,
        is_single_ident: bool,
    ) -> NormPat {
        if self.failed_const_nodes.contains(const_key) {
            return NormPat::Wild;
        }
        let Some(cd) = self.info.const_defs.get(const_key).cloned() else {
            return NormPat::Wild;
        };
        let Some(val) = cd.evaluated else {
            return NormPat::Wild;
        };
        let cbase = cd.ty.strip_refinement();
        let tbase = base_ty.strip_refinement();
        match (&cbase, &val) {
            (Ty::Bool, HostVal::Bool(b)) => {
                if tbase != Ty::Bool {
                    self.emit_pat_mismatch(base_ty, disp, span);
                    return NormPat::Wild;
                }
                self.info.resolved_pattern_consts.insert(
                    (self.file.clone(), span.line, span.col, span.end_col),
                    (Ty::Bool, HostVal::Bool(*b)),
                );
                NormPat::Bool(*b)
            }
            (Ty::Int { width, .. }, _) => {
                if !matches!(tbase, Ty::Int { width: tw, .. } if tw == *width) {
                    self.emit_pat_mismatch(base_ty, disp, span);
                    return NormPat::Wild;
                }
                if let Some(iv) = host_val_to_i128(&val) {
                    self.info.resolved_pattern_consts.insert(
                        (self.file.clone(), span.line, span.col, span.end_col),
                        (cbase, HostVal::I128(iv)),
                    );
                    NormPat::Range(iv, iv)
                } else {
                    NormPat::Wild
                }
            }
            (Ty::Fixed { name, .. }, HostVal::I64(raw)) => {
                if !matches!(tbase, Ty::Fixed { name: ref tn, .. } if tn == name) {
                    self.emit_pat_mismatch(base_ty, disp, span);
                    return NormPat::Wild;
                }
                self.info.resolved_pattern_consts.insert(
                    (self.file.clone(), span.line, span.col, span.end_col),
                    (cbase, HostVal::I64(*raw)),
                );
                NormPat::Range(*raw as i128, *raw as i128)
            }
            (Ty::Bps { .. }, HostVal::I64(raw)) => {
                if !matches!(tbase, Ty::Bps { .. }) {
                    self.emit_pat_mismatch(base_ty, disp, span);
                    return NormPat::Wild;
                }
                self.info.resolved_pattern_consts.insert(
                    (self.file.clone(), span.line, span.col, span.end_col),
                    (cbase, HostVal::I64(*raw)),
                );
                NormPat::Range(*raw as i128, *raw as i128)
            }
            _ => {
                if is_single_ident {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONST_SHADOWED",
                            "E_CONST_SHADOWED.msg",
                            &self.file,
                            span,
                        )
                        .with_arg("name", disp)
                        .with_symbol(disp),
                    );
                } else {
                    self.emit_pat_mismatch(base_ty, disp, span);
                }
                NormPat::Wild
            }
        }
    }

    /// 检查编译期资源嵌入 `embed_bytes("rel/path")` / `embed_str("rel/path")` 并经 5 层沙盒加载原始字节。
    fn check_embed_expr(
        &mut self,
        expr_id: usize,
        args: &[Expr],
        is_str: bool,
        span: Span,
    ) -> ExprCheckRes {
        let callee = if is_str { "embed_str" } else { "embed_bytes" };
        if args.len() != 1 {
            self.diags.push(
                Diagnostic::error_key("E_ARG_COUNT", "E_ARG_COUNT.fn.msg", &self.file, span)
                    .with_arg("callee", callee)
                    .with_arg("expected", "1")
                    .with_arg("found", args.len().to_string()),
            );
            return None;
        }
        let ExprKind::StrLit(ref rel_path) = args[0].kind else {
            self.diags.push(
                Diagnostic::error_key(
                    "E_EMBED_PATH_NOT_LITERAL",
                    "E_EMBED_PATH_NOT_LITERAL.msg",
                    &self.file,
                    args[0].span,
                )
                .with_arg("callee", callee),
            );
            return None;
        };
        let mod_id = self.scope.mod_id;
        let mut total = self.mod_embed_bytes.get(&mod_id).copied().unwrap_or(0);
        let res = embed::resolve_and_read_embed(
            self.base_dir.as_deref(),
            callee,
            rel_path,
            is_str,
            &mut total,
            &self.file,
            span,
        );
        self.mod_embed_bytes.insert(mod_id, total);
        match res {
            Ok((_, _, bytes)) => {
                if is_str {
                    let s = String::from_utf8(bytes).expect("embed_str validated UTF-8");
                    self.info.embedded_strs.insert(expr_id, s);
                    Some((Ty::Str, vec![]))
                } else {
                    let n = bytes.len();
                    self.info.embedded_bytes.insert(expr_id, bytes);
                    Some((Ty::Array(Box::new(Ty::u8()), n), vec![]))
                }
            }
            Err(d) => {
                self.diags.push(d);
                None
            }
        }
    }
}
