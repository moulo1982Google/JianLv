//! 简律 (Jian) Step 2A 类型化寄存器中端 `Jian-MIR` 降级器（`AST + TypeInfo -> JbcModule`）。
//!
//! 严格遵循 `docs/design/step-2a-mir-jbc-and-tier0-vm.md`（Rev.4 终审定稿）§3：
//! - 支持单文件与多包工程确定性降级（按规范 `(pkg_name, bucket, mod_path)` 与函数规范名排序，零路径/哈希表随机漂移）；
//! - 严格遵守 DPS 非别名返值（`sret`）、显式指针协变（`AsConstPtr`/`AsStateView`）与连续实参寄存器窗口；
//! - 完整实现合成状态机 `__sm_step_<id>`、统一 `ensures` 尾声（含 `?` 与 `result` 遮蔽、发散函数零死块）、
//!   `EffectCall` 精化返值守卫、满界无溢出 `ForRange`、`ForIter`、短路逻辑、单次求值 `[init; N]`、
//!   全 19 类等值比较与原子受检和类型 `match`（含 `P1 | P2` 与 `Hotfix` 只读冷态嵌套投影）；
//! - 局部窥孔优化将 `Cmp* + BrIf*` 融合为 `JmpIf*`，所有产物 100% 通过 `jbc_verify`。

use crate::ast::{
    BinaryOp, Block, ConstCap, ElseBranch, Expr, ExprKind, FnDecl, IfNode, ImplMethodDef, Item,
    MatchArm, ModuleKind, Pattern, PatternKind, Program, ReceiverKind, ScalarBound,
    ScalarBoundKind, StateMachineDecl, Stmt, TransitionRule, UnaryOp,
};
use crate::jbc::{
    dec_br, dec_call, dec_op_raw, dec_ptr_off, dec_ptr_var, dec_ri, dec_rrr, enc_br, enc_call,
    enc_ptr_off, enc_ptr_var, enc_ri, enc_rrr, fn_flags, int_width_to_code, jbc_flags, ArithOp,
    CmpCond, EffectCallSite, EffectDesc, EffectHandlerDesc, EffectMethodDesc, FrameSlotDesc,
    HotJsonOp, HotListOp, HotMapOp, HotNewKind, HotSetOp, HotStrBufOp, IntMethodOp, JbcFunc,
    JbcModule, Opcode, RegTy, StrOpKind, TrapKind, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use crate::layout::{align_up_u32, LayoutBuilder, LayoutId, LayoutKind};
use crate::mir_iter::owned_iter_next_fn_key;
use crate::pkg::ResolvedGraph;
use crate::project_check::ParsedModule;
use crate::std_hot::HotTypeKind;
use crate::types::{
    fold_signed_u128, parse_fixed_scaled_i64, EnumVariantDefKind, FoldedConst, ImplMethodInfo,
    IntWidth, IterMethodOp, IterPipeKind, MonoFnDecl, ResolvedMethodTarget, ResolvedPathTarget, Ty,
    TypeInfo,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

// ==================== 公开入口 API ====================

/// 将经 `check_program` 校验通过的单文件程序降级为规范 `.jbc` 模块。
pub fn lower_program_to_jbc(
    file: &str,
    prog: &Program,
    info: &TypeInfo,
) -> Result<JbcModule, String> {
    let mut mb = MirModuleBuilder::new(info, LayoutBuilder::for_single_file(info));
    let (cold_schemas, cold_hash, export_hash) = mb.lb.build_single_file_metadata(prog)?;

    let tasks = vec![ModuleTask {
        pkg_id: 0,
        mod_id: 0,
        file: file.to_string(),
        key_prefix: String::new(),
        module_kind: prog.module_kind,
        program: prog,
    }];
    let entry_main_key = find_valid_main_key(&tasks, info, None);
    let is_hotfix_pack = prog.module_kind == ModuleKind::Hotfix
        && cold_schemas
            .iter()
            .all(|c| c.role == crate::layout::ColdSchemaRole::RequiredByHotfix);
    mb.is_hotfix_pack = is_hotfix_pack;
    mb.lower_all(
        &tasks,
        cold_schemas,
        cold_hash,
        export_hash,
        entry_main_key,
        is_hotfix_pack,
        None,
    )
}

/// 将经 `check_project_graph` 校验通过的多包工程降级为规范 `.jbc` 模块。
///
/// - `entry_pkg_id`：指定二进制入口包（用于定位 `main` 设 `HAS_MAIN`）；
/// - `hotfix_only_pkg_id`：若为 `Some(pid)`，仅导出该热更包函数并按条件置位 `HOTFIX_PACK`。
pub fn lower_project_to_jbc(
    graph: &ResolvedGraph,
    modules: &[ParsedModule],
    info: &TypeInfo,
    entry_pkg_id: Option<usize>,
    hotfix_only_pkg_id: Option<usize>,
) -> Result<JbcModule, String> {
    let mut mb = MirModuleBuilder::new(info, LayoutBuilder::for_project(graph, modules, info));
    let (cold_schemas, cold_hash, export_hash) =
        mb.lb.build_project_metadata(modules, hotfix_only_pkg_id)?;

    let hotfix_closure = if let Some(pid) = hotfix_only_pkg_id {
        let cl = compute_hotfix_reachable_closure(modules, info, pid);
        if !cl.errors.is_empty() {
            return Err(cl.errors.join("; "));
        }
        Some((cl, pid))
    } else {
        None
    };

    // 按规范 `(pkg_name, bucket, mod_path)` 确定性排序，彻底消除路径/遍历顺序漂移（闭环 T1-12）
    // 热更包构建须保留全仓模块候选池，供 `lower_all` 依据静态 BFS 闭包拉取跨包纯算助函数
    let mut sorted_mods: Vec<&ParsedModule> = modules.iter().collect();
    sorted_mods.sort_by(|a, b| {
        let pa = &graph.packages[a.pkg_id];
        let pb = &graph.packages[b.pkg_id];
        (
            pa.name.as_str(),
            pa.bucket.to_string(),
            a.mod_path.as_slice(),
        )
            .cmp(&(
                pb.name.as_str(),
                pb.bucket.to_string(),
                b.mod_path.as_slice(),
            ))
    });

    let tasks: Vec<ModuleTask<'_>> = sorted_mods
        .iter()
        .map(|pm| ModuleTask {
            pkg_id: pm.pkg_id,
            mod_id: pm.mod_id,
            file: pm.display_path.clone(),
            key_prefix: pm.key_prefix.clone(),
            module_kind: pm.effective_kind,
            program: &pm.program,
        })
        .collect();

    let target_entry_prefix = entry_pkg_id.and_then(|pid| {
        sorted_mods
            .iter()
            .find(|pm| pm.pkg_id == pid && pm.is_entry_main)
            .map(|pm| pm.key_prefix.clone())
    });
    let entry_main_key = if let Some(pid) = hotfix_only_pkg_id {
        if entry_pkg_id == Some(pid) {
            let hotfix_tasks: Vec<ModuleTask<'_>> = tasks
                .iter()
                .filter(|t| t.pkg_id == pid)
                .map(|t| ModuleTask {
                    pkg_id: t.pkg_id,
                    mod_id: t.mod_id,
                    file: t.file.clone(),
                    key_prefix: t.key_prefix.clone(),
                    module_kind: t.module_kind,
                    program: t.program,
                })
                .collect();
            find_valid_main_key(&hotfix_tasks, info, target_entry_prefix.as_deref())
        } else {
            None
        }
    } else {
        find_valid_main_key(&tasks, info, target_entry_prefix.as_deref())
    };
    let is_hotfix_pack = hotfix_only_pkg_id.is_some_and(|pid| {
        tasks
            .iter()
            .filter(|t| t.pkg_id == pid)
            .all(|t| t.module_kind == ModuleKind::Hotfix)
    }) && cold_schemas
        .iter()
        .all(|c| c.role == crate::layout::ColdSchemaRole::RequiredByHotfix);
    mb.is_hotfix_pack = is_hotfix_pack;
    mb.lower_all(
        &tasks,
        cold_schemas,
        cold_hash,
        export_hash,
        entry_main_key,
        is_hotfix_pack,
        hotfix_closure,
    )
}

/// 编译期常量求值沙盒专用轻量模块描述（仅纳入已通过静态校验的 `const fn` 与当前合成求值入口）。
pub(crate) struct ConstEvalModule<'a> {
    pub(crate) file: String,
    pub(crate) key_prefix: String,
    pub(crate) module_kind: ModuleKind,
    pub(crate) const_fns: Vec<&'a FnDecl>,
    pub(crate) extra_eval_fn: Option<&'a FnDecl>,
}

/// 将编译期常量求值子集（全部可达 `const fn` + 当前合成 `__jian_const_eval_*` 入口）降级为独立 `.jbc` 模块。
pub(crate) fn lower_const_eval_to_jbc(
    eval_mods: &[ConstEvalModule<'_>],
    info: &TypeInfo,
) -> Result<JbcModule, String> {
    let mut mb = MirModuleBuilder::new(info, LayoutBuilder::for_single_file(info));
    mb.lower_const_eval_all(eval_mods)
}

struct ModuleTask<'a> {
    pkg_id: usize,
    mod_id: usize,
    file: String,
    key_prefix: String,
    module_kind: ModuleKind,
    program: &'a Program,
}

fn find_valid_main_key(
    tasks: &[ModuleTask<'_>],
    info: &TypeInfo,
    prefer_prefix: Option<&str>,
) -> Option<String> {
    for t in tasks {
        if let Some(pref) = prefer_prefix {
            if t.key_prefix != pref {
                continue;
            }
        }
        for item in &t.program.items {
            if let Item::Fn(f) = item {
                if f.name == "main" {
                    let key = format!("{}{}", t.key_prefix, f.name);
                    if let Some((params, ret, _)) = info.fn_sigs.get(&key) {
                        if params.is_empty()
                            && matches!(
                                ret.strip_refinement(),
                                Ty::Int {
                                    width: IntWidth::I64,
                                    ..
                                }
                            )
                        {
                            return Some(key);
                        }
                    }
                }
            }
        }
    }
    None
}

// ==================== 模块级降级构建器 ====================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValKind {
    Unit,
    Scalar(RegTy),
    I128,
    Agg(LayoutId),
}

#[derive(Clone, Debug)]
pub(crate) struct LoweredFnSig {
    pub(crate) fn_id: u32,
    pub(crate) canonical_name: String,
    pub(crate) has_sret: bool,
    pub(crate) sret_layout_id: LayoutId,
    pub(crate) param_reg_tys: Vec<RegTy>,
    pub(crate) ret_reg_ty: RegTy,
    pub(crate) required_effects: Vec<u16>,
    pub(crate) reads_states: Vec<LayoutId>,
    pub(crate) fn_flags: u32,
}

struct PendingHandlerMethod {
    fn_id: u32,
    canonical_name: String,
    file: String,
    key_prefix: String,
    module_kind: ModuleKind,
    is_async: bool,
    has_sret: bool,
    sret_layout_id: LayoutId,
    param_reg_tys: Vec<RegTy>,
    ret_reg_ty: RegTy,
    ret_ty: Ty,
    captures: Vec<(String, Ty)>,
    params: Vec<(String, Ty)>,
    required_effects: Vec<u16>,
    reads_states: Vec<LayoutId>,
    body: Vec<Stmt>,
    span_line: u32,
}

enum PendingDynamicFn {
    Handler(Box<PendingHandlerMethod>),
    EmbedBlob {
        fn_id: u32,
        arr_lid: LayoutId,
        bytes: Vec<u8>,
    },
}

pub(crate) struct MirModuleBuilder<'a> {
    pub(crate) info: &'a TypeInfo,
    pub(crate) lb: LayoutBuilder<'a>,
    string_pool: Vec<String>,
    str_map: HashMap<String, u32>,
    const64: Vec<u64>,
    const64_map: HashMap<u64, u32>,
    const128: Vec<i128>,
    const128_map: HashMap<i128, u32>,
    jump_tables: Vec<Vec<u32>>,
    effects: Vec<EffectDesc>,
    effect_id_by_key: HashMap<String, u16>,
    effect_method_idx: HashMap<(u16, String), u16>,
    effect_call_sites: Vec<EffectCallSite>,
    effect_call_site_map: HashMap<(u16, u16), u32>,
    effect_handlers: Vec<EffectHandlerDesc>,
    pending_dynamic_fns: std::collections::VecDeque<PendingDynamicFn>,
    embed_blob_fn_ids: HashMap<(LayoutId, [u8; 32]), u32>,
    next_fn_id: u32,
    pub(crate) fn_sigs: HashMap<String, LoweredFnSig>,
    sm_step_fn_ids: HashMap<String, u32>,
    pub(crate) is_hotfix_pack: bool,
}

impl<'a> MirModuleBuilder<'a> {
    fn new(info: &'a TypeInfo, lb: LayoutBuilder<'a>) -> Self {
        let mut str_map = HashMap::new();
        str_map.insert(String::new(), 0);
        Self {
            info,
            lb,
            string_pool: vec![String::new()],
            str_map,
            const64: Vec::new(),
            const64_map: HashMap::new(),
            const128: Vec::new(),
            const128_map: HashMap::new(),
            jump_tables: Vec::new(),
            effects: Vec::new(),
            effect_id_by_key: HashMap::new(),
            effect_method_idx: HashMap::new(),
            effect_call_sites: Vec::new(),
            effect_call_site_map: HashMap::new(),
            effect_handlers: Vec::new(),
            pending_dynamic_fns: std::collections::VecDeque::new(),
            embed_blob_fn_ids: HashMap::new(),
            next_fn_id: 0,
            fn_sigs: HashMap::new(),
            sm_step_fn_ids: HashMap::new(),
            is_hotfix_pack: false,
        }
    }

    fn get_or_register_embed_blob_fn(&mut self, arr_lid: LayoutId, bytes: &[u8]) -> u32 {
        let hash = jian_vm::sha256::sha256_bytes(bytes);
        if let Some(&fid) = self.embed_blob_fn_ids.get(&(arr_lid, hash)) {
            return fid;
        }
        let fn_id = self.next_fn_id;
        self.next_fn_id += 1;
        self.embed_blob_fn_ids.insert((arr_lid, hash), fn_id);
        self.pending_dynamic_fns
            .push_back(PendingDynamicFn::EmbedBlob {
                fn_id,
                arr_lid,
                bytes: bytes.to_vec(),
            });
        fn_id
    }

    fn lower_embed_blob_fn(&mut self, fn_id: u32, arr_lid: LayoutId, bytes: &[u8]) -> Result<JbcFunc, String> {
        let u8_lid = self.lb.intern_ty(&Ty::u8())?;
        let reg_types = vec![
            RegTy::MutPtr(arr_lid),
            RegTy::U64,
            RegTy::U8,
            RegTy::MutPtr(u8_lid),
        ];
        let mut code = Vec::new();
        code.push(enc_ri(Opcode::ZeroMem, 0, 0, bytes.len() as u32));
        let mut last_b: Option<u8> = None;
        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 {
                continue;
            }
            code.push(enc_ri(Opcode::ConstU32Zero, 0, 1, i as u32));
            if last_b != Some(b) {
                code.push(enc_ri(Opcode::ConstU32Zero, 0, 2, b as u32));
                last_b = Some(b);
            }
            code.push(enc_rrr(Opcode::ElemMutPtr, 0, 3, 0, 1));
            code.push(enc_rrr(Opcode::StoreVal, 0, 3, 2, 0));
        }
        code.push(enc_ri(Opcode::RetVoid, 0, 0, 0));
        let (name, module_kind, fn_flags) = if self.is_hotfix_pack {
            (
                format!("__hotfix_priv$__jian_embed_blob_{fn_id}"),
                ModuleKind::Hotfix,
                fn_flags::IS_HOTFIX,
            )
        } else {
            (
                format!("__jian_embed_blob_{fn_id}"),
                ModuleKind::Normal,
                0,
            )
        };
        Ok(JbcFunc {
            name,
            file: "<embed>".to_string(),
            module_kind,
            fn_flags,
            param_reg_slots: 1,
            has_sret: true,
            ret_reg_ty: RegTy::Void,
            sret_layout_id: arr_lid,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            reg_types,
            code,
            line_table: Vec::new(),
        })
    }

    fn lower_const_eval_all(&mut self, eval_mods: &[ConstEvalModule<'_>]) -> Result<JbcModule, String> {
        let mut pending: Vec<(String, String, String, String, ModuleKind, &FnDecl)> = Vec::new();
        for em in eval_mods {
            for &f in &em.const_fns {
                let key = format!("{}{}", em.key_prefix, f.name);
                let canon = key.clone();
                pending.push((
                    key,
                    canon,
                    em.file.clone(),
                    em.key_prefix.clone(),
                    em.module_kind,
                    f,
                ));
            }
            if let Some(ef) = em.extra_eval_fn {
                let key = format!("{}{}", em.key_prefix, ef.name);
                let canon = key.clone();
                pending.push((
                    key,
                    canon,
                    em.file.clone(),
                    em.key_prefix.clone(),
                    em.module_kind,
                    ef,
                ));
            }
        }
        pending.sort_by(|a, b| a.1.cmp(&b.1));

        let mut iter_pending: Vec<(String, IterPipeKind)> = self
            .info
            .owned_iter_types
            .iter()
            .map(|(k, p)| (owned_iter_next_fn_key(k), p.clone()))
            .collect();
        iter_pending.sort_by(|a, b| a.0.cmp(&b.0));

        for (idx, (key, canon, _, _, module_kind, decl)) in pending.iter().enumerate() {
            let fn_id = idx as u32;
            let (ptys, rty, _) = self
                .info
                .fn_sigs
                .get(key)
                .cloned()
                .ok_or_else(|| format!("missing const eval fn signature '{key}'"))?;
            let mut param_reg_tys = Vec::new();
            let (has_sret, sret_layout_id, ret_reg_ty) = match self.val_kind_of(&rty)? {
                ValKind::Unit => (false, 0, RegTy::Void),
                ValKind::Scalar(rt) => (false, 0, rt),
                ValKind::I128 => (false, 0, RegTy::I128Lo),
                ValKind::Agg(lid) => {
                    param_reg_tys.push(RegTy::MutPtr(lid));
                    (true, lid, RegTy::Void)
                }
            };
            for pt in &ptys {
                self.push_param_reg_tys(&mut param_reg_tys, pt)?;
            }
            let mut fflags = 0u32;
            if *module_kind == ModuleKind::State {
                fflags |= fn_flags::IS_COLD_STATE;
            } else if *module_kind == ModuleKind::Hotfix {
                fflags |= fn_flags::IS_HOTFIX;
            }
            if !decl.ensures.is_empty() {
                fflags |= fn_flags::HAS_ENSURES;
            }
            self.fn_sigs.insert(
                key.clone(),
                LoweredFnSig {
                    fn_id,
                    canonical_name: canon.clone(),
                    has_sret,
                    sret_layout_id,
                    param_reg_tys,
                    ret_reg_ty,
                    required_effects: Vec::new(),
                    reads_states: Vec::new(),
                    fn_flags: fflags,
                },
            );
        }

        let base_iter_id = pending.len() as u32;
        for (off, (key, pipe)) in iter_pending.iter().enumerate() {
            let fn_id = base_iter_id + off as u32;
            let self_lid = self.lb.intern_ty(&Ty::Iter(Box::new(pipe.clone())))?;
            let ret_ty = Ty::Option(Box::new(pipe.item_ty()));
            let ret_lid = self.lb.intern_ty(&ret_ty)?;
            self.fn_sigs.insert(
                key.clone(),
                LoweredFnSig {
                    fn_id,
                    canonical_name: key.clone(),
                    has_sret: true,
                    sret_layout_id: ret_lid,
                    param_reg_tys: vec![RegTy::MutPtr(ret_lid), RegTy::MutPtr(self_lid)],
                    ret_reg_ty: RegTy::Void,
                    required_effects: Vec::new(),
                    reads_states: Vec::new(),
                    fn_flags: 0,
                },
            );
        }

        self.next_fn_id = (pending.len() + iter_pending.len()) as u32;
        let mut functions = Vec::with_capacity(self.next_fn_id as usize);
        for (key, _, file, key_prefix, module_kind, decl) in &pending {
            let func = self.lower_user_fn(key, file, key_prefix, *module_kind, decl)?;
            functions.push(func);
        }
        for (key, pipe) in &iter_pending {
            let func = self.lower_owned_iter_next_fn(key, pipe)?;
            functions.push(func);
        }
        while let Some(job) = self.pending_dynamic_fns.pop_front() {
            let func = match job {
                PendingDynamicFn::Handler(h) => {
                    debug_assert_eq!(functions.len() as u32, h.fn_id);
                    self.lower_handler_method_fn(&h)?
                }
                PendingDynamicFn::EmbedBlob {
                    fn_id,
                    arr_lid,
                    bytes,
                } => {
                    debug_assert_eq!(functions.len() as u32, fn_id);
                    self.lower_embed_blob_fn(fn_id, arr_lid, &bytes)?
                }
            };
            functions.push(func);
        }

        Ok(JbcModule {
            format_major: jian_vm::jbc::JBC_FORMAT_MAJOR,
            format_minor: jian_vm::jbc::JBC_FORMAT_MINOR,
            flags: 0,
            entry_fn_id: u32::MAX,
            cold_schema_hash: crate::layout::compute_cold_table_hash(&[]),
            export_abi_hash: [0u8; 32],
            string_pool: std::mem::take(&mut self.string_pool),
            const64: std::mem::take(&mut self.const64),
            const128: std::mem::take(&mut self.const128),
            jump_tables: std::mem::take(&mut self.jump_tables),
            layouts: std::mem::take(&mut self.lb.layouts),
            cold_schemas: Vec::new(),
            effects: Vec::new(),
            effect_call_sites: Vec::new(),
            effect_handlers: Vec::new(),
            functions,
        })
    }

    pub(crate) fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_map.get(s) {
            return id;
        }
        let id = self.string_pool.len() as u32;
        self.string_pool.push(s.to_string());
        self.str_map.insert(s.to_string(), id);
        id
    }

    pub(crate) fn intern_const64(&mut self, v: u64) -> u32 {
        if let Some(&id) = self.const64_map.get(&v) {
            return id;
        }
        let id = self.const64.len() as u32;
        self.const64.push(v);
        self.const64_map.insert(v, id);
        id
    }

    pub(crate) fn intern_const128(&mut self, v: i128) -> u32 {
        if let Some(&id) = self.const128_map.get(&v) {
            return id;
        }
        let id = self.const128.len() as u32;
        self.const128.push(v);
        self.const128_map.insert(v, id);
        id
    }

    fn intern_effect_call_site(&mut self, eff_id: u16, method_idx: u16) -> u32 {
        if let Some(&sid) = self.effect_call_site_map.get(&(eff_id, method_idx)) {
            return sid;
        }
        let sid = self.effect_call_sites.len() as u32;
        self.effect_call_sites
            .push(EffectCallSite { eff_id, method_idx });
        self.effect_call_site_map.insert((eff_id, method_idx), sid);
        sid
    }

    pub(crate) fn val_kind_of(&mut self, ty: &Ty) -> Result<ValKind, String> {
        let base = ty.strip_refinement();
        match &base {
            Ty::Unit | Ty::Never => Ok(ValKind::Unit),
            Ty::Bool => Ok(ValKind::Scalar(RegTy::Bool)),
            Ty::Str => Ok(ValKind::Scalar(RegTy::Str)),
            Ty::Int {
                width: IntWidth::I128,
                ..
            } => Ok(ValKind::I128),
            Ty::Int { width, .. } => Ok(ValKind::Scalar(RegTy::from_int_width(*width))),
            Ty::Fixed { .. } | Ty::Bps { .. } => Ok(ValKind::Scalar(RegTy::I64)),
            Ty::StateView(key) => {
                let lid = self.lb.intern_ty(&Ty::StateBlock(key.clone()))?;
                Ok(ValKind::Scalar(RegTy::StateView(lid)))
            }
            Ty::Slice(elem) => {
                let elid = self.lb.intern_ty(elem)?;
                Ok(ValKind::Scalar(RegTy::Slice(elid)))
            }
            Ty::Option(inner) => {
                if let Ty::Slice(elem) = inner.as_ref() {
                    let elid = self.lb.intern_ty(elem)?;
                    Ok(ValKind::Scalar(RegTy::OptSlice(elid)))
                } else {
                    let lid = self.lb.intern_ty(&base)?;
                    Ok(ValKind::Agg(lid))
                }
            }
            Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => {
                let lid = self.lb.intern_ty(&base)?;
                Ok(ValKind::Scalar(RegTy::HotHandle(lid)))
            }
            _ => {
                let lid = self.lb.intern_ty(&base)?;
                Ok(ValKind::Agg(lid))
            }
        }
    }

    pub(crate) fn push_param_reg_tys(&mut self, out: &mut Vec<RegTy>, ty: &Ty) -> Result<(), String> {
        match self.val_kind_of(ty)? {
            ValKind::Unit => out.push(RegTy::Void),
            ValKind::Scalar(rt) => out.push(rt),
            ValKind::I128 => {
                out.push(RegTy::I128Lo);
                out.push(RegTy::I128Hi);
            }
            ValKind::Agg(lid) => out.push(RegTy::ConstPtr(lid)),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_all(
        &mut self,
        tasks: &[ModuleTask<'_>],
        cold_schemas: Vec<crate::layout::ColdSchemaEntry>,
        cold_schema_hash: [u8; 32],
        export_abi_hash: [u8; 32],
        entry_main_key: Option<String>,
        is_hotfix_pack: bool,
        hotfix_closure: Option<(HotfixReachableSet, usize)>,
    ) -> Result<JbcModule, String> {
        // 1. 确定性注册所有用到的 Effect 与方法 ABI（按规范 canonical_id 排序）
        let mut eff_keys_sorted: Vec<(String, String)> = self
            .info
            .effect_sigs
            .keys()
            .map(|k| (self.lb.canonical_name_for(k), k.clone()))
            .collect();
        eff_keys_sorted.sort();
        for (canon, key) in eff_keys_sorted {
            let eff_id = self.effects.len() as u16;
            self.effect_id_by_key.insert(key.clone(), eff_id);
            let mut methods_sorted: BTreeMap<String, (Vec<Ty>, Ty)> = BTreeMap::new();
            if let Some(map) = self.info.effect_sigs.get(&key) {
                for (mname, sig) in map {
                    methods_sorted.insert(mname.clone(), sig.clone());
                }
            }
            let mut mdescs = Vec::with_capacity(methods_sorted.len());
            for (mname, (ptys, rty)) in methods_sorted {
                let midx = mdescs.len() as u16;
                self.effect_method_idx.insert((eff_id, mname.clone()), midx);
                let mut param_reg_tys = Vec::new();
                let (has_sret, sret_layout_id, ret_reg_ty) = match self.val_kind_of(&rty)? {
                    ValKind::Unit => (false, 0, RegTy::Void),
                    ValKind::Scalar(rt) => (false, 0, rt),
                    ValKind::I128 => (false, 0, RegTy::I128Lo),
                    ValKind::Agg(lid) => {
                        param_reg_tys.push(RegTy::MutPtr(lid));
                        (true, lid, RegTy::Void)
                    }
                };
                for pt in &ptys {
                    self.push_param_reg_tys(&mut param_reg_tys, pt)?;
                }
                let is_async = self
                    .info
                    .effect_async_methods
                    .contains(&(key.clone(), mname.clone()));
                mdescs.push(EffectMethodDesc {
                    name: mname,
                    is_async,
                    has_sret,
                    sret_layout_id,
                    param_reg_tys,
                    ret_reg_ty,
                });
            }
            let short = canon.rsplit("::").next().unwrap_or(&canon);
            let is_forbidden = matches!(
                short,
                "Fs" | "Process" | "Net" | "RawSocket" | "UnsafeHost"
            );
            self.effects.push(EffectDesc {
                canonical_id: canon,
                is_forbidden_hotfix: is_forbidden,
                methods: mdescs,
            });
        }

        // 2. 确定性收集全部普通函数、单态化实例、`impl` 方法、状态机与拥有型迭代器 `next`，按规范名排序分配连续 FnId
        enum PendingFn<'b> {
            User {
                key: String,
                canon: String,
                file: String,
                key_prefix: String,
                module_kind: ModuleKind,
                decl: &'b FnDecl,
            },
            Mono {
                canon: String,
                module_kind: ModuleKind,
                mono: &'b MonoFnDecl,
            },
            ImplMethod {
                fn_key: String,
                canon: String,
                target_ty: Box<Ty>,
                file: String,
                key_prefix: String,
                module_kind: ModuleKind,
                decl: &'b ImplMethodDef,
                minfo: Box<ImplMethodInfo>,
            },
            OwnedIterNext {
                key: String,
                canon: String,
                pipe: IterPipeKind,
            },
            SmStep {
                sm_key: String,
                canon: String,
                file: String,
                key_prefix: String,
                module_kind: ModuleKind,
                decl: &'b StateMachineDecl,
            },
        }
        let mut pending: Vec<PendingFn<'_>> = Vec::new();
        let task_mod_ids: HashSet<usize> = tasks.iter().map(|t| t.mod_id).collect();
        let task_pkg_by_mod_id: HashMap<usize, usize> =
            tasks.iter().map(|t| (t.mod_id, t.pkg_id)).collect();
        for t in tasks {
            for (item_idx, item) in t.program.items.iter().enumerate() {
                match item {
                    Item::Fn(f) => {
                        // 泛型函数模板仅作单态化源，不直接落盘为具体 JbcFunc
                        if !f.type_params.is_empty() {
                            continue;
                        }
                        let key = format!("{}{}", t.key_prefix, f.name);
                        let mut canon = self.lb.canonical_name_for(&key);
                        let mut module_kind = t.module_kind;
                        if let Some((ref cl, pid)) = hotfix_closure {
                            if !cl.user_fns.contains(&key) {
                                continue;
                            }
                            if t.pkg_id != pid || t.module_kind != ModuleKind::Hotfix {
                                canon = format!("__hotfix_priv${canon}");
                                module_kind = ModuleKind::Hotfix;
                            }
                        }
                        pending.push(PendingFn::User {
                            key,
                            canon,
                            file: t.file.clone(),
                            key_prefix: t.key_prefix.clone(),
                            module_kind,
                            decl: f,
                        });
                    }
                    Item::Impl(im) => {
                        if let Some(im_def) = self
                            .info
                            .impls
                            .values()
                            .find(|d| d.ast_loc == Some((t.mod_id, item_idx)))
                        {
                            for mdecl in &im.methods {
                                if let Some(minfo) = im_def.methods.get(&mdecl.name) {
                                    let mut canon = self.lb.canonical_name_for(&minfo.fn_key);
                                    let mut module_kind = t.module_kind;
                                    if let Some((ref cl, pid)) = hotfix_closure {
                                        if !cl.impl_methods.contains(&minfo.fn_key) {
                                            continue;
                                        }
                                        if t.pkg_id != pid || t.module_kind != ModuleKind::Hotfix {
                                            canon = format!("__hotfix_priv${canon}");
                                            module_kind = ModuleKind::Hotfix;
                                        }
                                    }
                                    pending.push(PendingFn::ImplMethod {
                                        fn_key: minfo.fn_key.clone(),
                                        canon,
                                        target_ty: Box::new(im_def.target_ty.clone()),
                                        file: t.file.clone(),
                                        key_prefix: t.key_prefix.clone(),
                                        module_kind,
                                        decl: mdecl,
                                        minfo: Box::new(minfo.clone()),
                                    });
                                }
                            }
                        }
                    }
                    Item::StateMachine(sm) => {
                        if hotfix_closure.is_some() {
                            continue;
                        }
                        let sm_key = format!("{}{}", t.key_prefix, sm.name);
                        let canon = format!("__sm_step_{}", self.lb.canonical_name_for(&sm_key));
                        pending.push(PendingFn::SmStep {
                            sm_key,
                            canon,
                            file: t.file.clone(),
                            key_prefix: t.key_prefix.clone(),
                            module_kind: t.module_kind,
                            decl: sm,
                        });
                    }
                    _ => {}
                }
            }
        }
        for m in &self.info.mono_fn_decls {
            if let Some((ref cl, pid)) = hotfix_closure {
                if !cl.mono_fns.contains(&m.mono_key) {
                    continue;
                }
                let mono_pkg_id = task_pkg_by_mod_id.get(&m.mod_id).copied();
                let mut canon = self.lb.canonical_name_for(&m.mono_key);
                let mut module_kind = m.module_kind;
                if mono_pkg_id != Some(pid) || m.module_kind != ModuleKind::Hotfix {
                    canon = format!("__hotfix_priv${canon}");
                    module_kind = ModuleKind::Hotfix;
                }
                pending.push(PendingFn::Mono {
                    canon,
                    module_kind,
                    mono: m,
                });
            } else if task_mod_ids.contains(&m.mod_id) {
                let canon = self.lb.canonical_name_for(&m.mono_key);
                pending.push(PendingFn::Mono {
                    canon,
                    module_kind: m.module_kind,
                    mono: m,
                });
            }
        }
        for (canon_key, pipe) in &self.info.owned_iter_types {
            if let Some((ref cl, _)) = hotfix_closure {
                if !cl.owned_iters.contains(canon_key) {
                    continue;
                }
            }
            let key = owned_iter_next_fn_key(canon_key);
            let canon = if is_hotfix_pack {
                format!("__hotfix_priv${key}")
            } else {
                key.clone()
            };
            pending.push(PendingFn::OwnedIterNext {
                canon,
                key,
                pipe: pipe.clone(),
            });
        }
        pending.sort_by(|a, b| {
            let ca = match a {
                PendingFn::User { canon, .. }
                | PendingFn::Mono { canon, .. }
                | PendingFn::ImplMethod { canon, .. }
                | PendingFn::OwnedIterNext { canon, .. }
                | PendingFn::SmStep { canon, .. } => canon.as_str(),
            };
            let cb = match b {
                PendingFn::User { canon, .. }
                | PendingFn::Mono { canon, .. }
                | PendingFn::ImplMethod { canon, .. }
                | PendingFn::OwnedIterNext { canon, .. }
                | PendingFn::SmStep { canon, .. } => canon.as_str(),
            };
            ca.cmp(cb)
        });

        // 3. 预注册全部函数签名并回填 StateMachine 布局的 step_fn_id
        for (idx, p) in pending.iter().enumerate() {
            let fn_id = idx as u32;
            match p {
                PendingFn::User {
                    key,
                    canon,
                    module_kind,
                    decl,
                    ..
                } => {
                    let (ptys, rty, effs) = self
                        .info
                        .fn_sigs
                        .get(key)
                        .cloned()
                        .ok_or_else(|| format!("missing fn signature '{key}'"))?;
                    let reads_keys = self.info.fn_reads.get(key).cloned().unwrap_or_default();
                    let mut param_reg_tys = Vec::new();
                    let (has_sret, sret_layout_id, ret_reg_ty) = match self.val_kind_of(&rty)? {
                        ValKind::Unit => (false, 0, RegTy::Void),
                        ValKind::Scalar(rt) => (false, 0, rt),
                        ValKind::I128 => (false, 0, RegTy::I128Lo),
                        ValKind::Agg(lid) => {
                            param_reg_tys.push(RegTy::MutPtr(lid));
                            (true, lid, RegTy::Void)
                        }
                    };
                    for pt in &ptys {
                        self.push_param_reg_tys(&mut param_reg_tys, pt)?;
                    }
                    let mut req_effs = BTreeSet::new();
                    for ek in &effs {
                        if let Some(&eid) = self.effect_id_by_key.get(ek) {
                            req_effs.insert(eid);
                        }
                    }
                    let mut reads_lids = BTreeSet::new();
                    for rk in &reads_keys {
                        let lid = self.lb.intern_ty(&Ty::StateBlock(rk.clone()))?;
                        reads_lids.insert(lid);
                    }
                    let mut fflags = 0u32;
                    if *module_kind == ModuleKind::State {
                        fflags |= fn_flags::IS_COLD_STATE;
                    } else if *module_kind == ModuleKind::Hotfix {
                        fflags |= fn_flags::IS_HOTFIX;
                    }
                    if !decl.ensures.is_empty() {
                        fflags |= fn_flags::HAS_ENSURES;
                    }
                    if decl.is_async {
                        fflags |= fn_flags::IS_ASYNC;
                    }
                    self.fn_sigs.insert(
                        key.clone(),
                        LoweredFnSig {
                            fn_id,
                            canonical_name: canon.clone(),
                            has_sret,
                            sret_layout_id,
                            param_reg_tys,
                            ret_reg_ty,
                            required_effects: req_effs.into_iter().collect(),
                            reads_states: reads_lids.into_iter().collect(),
                            fn_flags: fflags,
                        },
                    );
                }
                PendingFn::Mono {
                    canon,
                    module_kind,
                    mono,
                } => {
                    let mut param_reg_tys = Vec::new();
                    let (has_sret, sret_layout_id, ret_reg_ty) =
                        match self.val_kind_of(&mono.ret_ty)? {
                            ValKind::Unit => (false, 0, RegTy::Void),
                            ValKind::Scalar(rt) => (false, 0, rt),
                            ValKind::I128 => (false, 0, RegTy::I128Lo),
                            ValKind::Agg(lid) => {
                                param_reg_tys.push(RegTy::MutPtr(lid));
                                (true, lid, RegTy::Void)
                            }
                        };
                    for pt in &mono.param_tys {
                        self.push_param_reg_tys(&mut param_reg_tys, pt)?;
                    }
                    let mut req_effs = BTreeSet::new();
                    for ek in &mono.effects {
                        if let Some(&eid) = self.effect_id_by_key.get(ek) {
                            req_effs.insert(eid);
                        }
                    }
                    let mut reads_lids = BTreeSet::new();
                    for rk in &mono.reads {
                        let lid = self.lb.intern_ty(&Ty::StateBlock(rk.clone()))?;
                        reads_lids.insert(lid);
                    }
                    let mut fflags = 0u32;
                    if *module_kind == ModuleKind::State {
                        fflags |= fn_flags::IS_COLD_STATE;
                    } else if *module_kind == ModuleKind::Hotfix {
                        fflags |= fn_flags::IS_HOTFIX;
                    }
                    if !mono.decl.ensures.is_empty() {
                        fflags |= fn_flags::HAS_ENSURES;
                    }
                    if mono.decl.is_async {
                        fflags |= fn_flags::IS_ASYNC;
                    }
                    self.fn_sigs.insert(
                        mono.mono_key.clone(),
                        LoweredFnSig {
                            fn_id,
                            canonical_name: canon.clone(),
                            has_sret,
                            sret_layout_id,
                            param_reg_tys,
                            ret_reg_ty,
                            required_effects: req_effs.into_iter().collect(),
                            reads_states: reads_lids.into_iter().collect(),
                            fn_flags: fflags,
                        },
                    );
                }
                PendingFn::ImplMethod {
                    fn_key,
                    canon,
                    target_ty,
                    module_kind,
                    decl,
                    minfo,
                    ..
                } => {
                    let mut param_reg_tys = Vec::new();
                    let (has_sret, sret_layout_id, ret_reg_ty) =
                        match self.val_kind_of(&minfo.ret_ty)? {
                            ValKind::Unit => (false, 0, RegTy::Void),
                            ValKind::Scalar(rt) => (false, 0, rt),
                            ValKind::I128 => (false, 0, RegTy::I128Lo),
                            ValKind::Agg(lid) => {
                                param_reg_tys.push(RegTy::MutPtr(lid));
                                (true, lid, RegTy::Void)
                            }
                        };
                    match minfo.receiver {
                        ReceiverKind::None => {}
                        ReceiverKind::RefSelf => {
                            self.push_param_reg_tys(&mut param_reg_tys, target_ty)?;
                        }
                        ReceiverKind::MutSelf => {
                            if matches!(self.val_kind_of(target_ty)?, ValKind::Unit) {
                                param_reg_tys.push(RegTy::Void);
                            } else {
                                let tlid = self.lb.intern_ty(target_ty)?;
                                param_reg_tys.push(RegTy::MutPtr(tlid));
                            }
                        }
                    }
                    for pt in &minfo.params {
                        self.push_param_reg_tys(&mut param_reg_tys, pt)?;
                    }
                    let mut req_effs = BTreeSet::new();
                    for ek in &minfo.effects {
                        if let Some(&eid) = self.effect_id_by_key.get(ek) {
                            req_effs.insert(eid);
                        }
                    }
                    let mut reads_lids = BTreeSet::new();
                    for rk in &minfo.reads {
                        let lid = self.lb.intern_ty(&Ty::StateBlock(rk.clone()))?;
                        reads_lids.insert(lid);
                    }
                    let mut fflags = 0u32;
                    if *module_kind == ModuleKind::State {
                        fflags |= fn_flags::IS_COLD_STATE;
                    } else if *module_kind == ModuleKind::Hotfix {
                        fflags |= fn_flags::IS_HOTFIX;
                    }
                    if !decl.ensures.is_empty() {
                        fflags |= fn_flags::HAS_ENSURES;
                    }
                    self.fn_sigs.insert(
                        fn_key.clone(),
                        LoweredFnSig {
                            fn_id,
                            canonical_name: canon.clone(),
                            has_sret,
                            sret_layout_id,
                            param_reg_tys,
                            ret_reg_ty,
                            required_effects: req_effs.into_iter().collect(),
                            reads_states: reads_lids.into_iter().collect(),
                            fn_flags: fflags,
                        },
                    );
                }
                PendingFn::OwnedIterNext { key, canon, pipe } => {
                    let item_ty = pipe.item_ty();
                    let opt_ty = Ty::Option(Box::new(item_ty));
                    let iter_ty = Ty::Iter(Box::new(pipe.clone()));
                    let iter_lid = self.lb.intern_ty(&iter_ty)?;
                    let opt_lid = self.lb.intern_ty(&opt_ty)?;
                    let fflags = if is_hotfix_pack { fn_flags::IS_HOTFIX } else { 0 };
                    self.fn_sigs.insert(
                        key.clone(),
                        LoweredFnSig {
                            fn_id,
                            canonical_name: canon.clone(),
                            has_sret: true,
                            sret_layout_id: opt_lid,
                            param_reg_tys: vec![RegTy::MutPtr(opt_lid), RegTy::MutPtr(iter_lid)],
                            ret_reg_ty: RegTy::Void,
                            required_effects: Vec::new(),
                            reads_states: Vec::new(),
                            fn_flags: fflags,
                        },
                    );
                }
                PendingFn::SmStep {
                    sm_key,
                    canon,
                    module_kind,
                    ..
                } => {
                    let sm_lid = self.lb.intern_ty(&Ty::StateMachine(sm_key.clone()))?;
                    let ev_lid = self.lb.intern_ty(&Ty::StateMachineEvent(sm_key.clone()))?;
                    let res_ty = Ty::Result(
                        Box::new(Ty::StateMachine(sm_key.clone())),
                        Box::new(Ty::StateMachineError(sm_key.clone())),
                    );
                    let res_lid = self.lb.intern_ty(&res_ty)?;
                    // 回填 StateMachine 布局中的专属 step_fn_id
                    if let LayoutKind::StateMachine { step_fn_id, .. } =
                        &mut self.lb.layouts[sm_lid as usize].kind
                    {
                        *step_fn_id = fn_id;
                    }
                    self.sm_step_fn_ids.insert(sm_key.clone(), fn_id);
                    let mut fflags = fn_flags::IS_SM_STEP;
                    if *module_kind == ModuleKind::State {
                        fflags |= fn_flags::IS_COLD_STATE;
                    }
                    self.fn_sigs.insert(
                        format!("__sm_step::{sm_key}"),
                        LoweredFnSig {
                            fn_id,
                            canonical_name: canon.clone(),
                            has_sret: true,
                            sret_layout_id: res_lid,
                            param_reg_tys: vec![
                                RegTy::MutPtr(res_lid),
                                RegTy::ConstPtr(sm_lid),
                                RegTy::ConstPtr(ev_lid),
                            ],
                            ret_reg_ty: RegTy::Void,
                            required_effects: Vec::new(),
                            reads_states: Vec::new(),
                            fn_flags: fflags,
                        },
                    );
                }
            }
        }

        // 4. 逐函数降级为 JbcFunc 并执行局部窥孔优化（同时按 FIFO 队列降级任意嵌套 with 处理器方法）
        self.next_fn_id = pending.len() as u32;
        let mut functions = Vec::with_capacity(pending.len());
        for p in &pending {
            let func = match p {
                PendingFn::User {
                    key,
                    file,
                    key_prefix,
                    module_kind,
                    decl,
                    ..
                } => self.lower_user_fn(key, file, key_prefix, *module_kind, decl)?,
                PendingFn::Mono {
                    module_kind, mono, ..
                } => self.lower_user_fn(
                    &mono.mono_key,
                    &mono.file,
                    &mono.key_prefix,
                    *module_kind,
                    &mono.decl,
                )?,
                PendingFn::ImplMethod {
                    fn_key,
                    target_ty,
                    file,
                    key_prefix,
                    module_kind,
                    decl,
                    minfo,
                    ..
                } => self.lower_impl_method_fn(
                    fn_key,
                    target_ty,
                    file,
                    key_prefix,
                    *module_kind,
                    decl,
                    minfo,
                )?,
                PendingFn::OwnedIterNext { key, pipe, .. } => {
                    self.lower_owned_iter_next_fn(key, pipe)?
                }
                PendingFn::SmStep {
                    sm_key,
                    file,
                    key_prefix,
                    module_kind,
                    decl,
                    ..
                } => self.lower_sm_step_fn(sm_key, file, key_prefix, *module_kind, decl)?,
            };
            functions.push(func);
        }
        while let Some(job) = self.pending_dynamic_fns.pop_front() {
            let func = match job {
                PendingDynamicFn::Handler(h) => {
                    debug_assert_eq!(functions.len() as u32, h.fn_id);
                    self.lower_handler_method_fn(&h)?
                }
                PendingDynamicFn::EmbedBlob {
                    fn_id,
                    arr_lid,
                    bytes,
                } => {
                    debug_assert_eq!(functions.len() as u32, fn_id);
                    self.lower_embed_blob_fn(fn_id, arr_lid, &bytes)?
                }
            };
            functions.push(func);
        }

        // 5. 组装最终 JbcModule
        let (flags, entry_fn_id) = match entry_main_key
            .as_deref()
            .and_then(|k| self.fn_sigs.get(k).map(|s| s.fn_id))
        {
            Some(eid) => {
                let mut f = jbc_flags::HAS_MAIN | jbc_flags::HAS_SOURCE_MAP;
                if is_hotfix_pack {
                    f |= jbc_flags::HOTFIX_PACK;
                }
                (f, eid)
            }
            None => {
                let mut f = jbc_flags::HAS_SOURCE_MAP;
                if is_hotfix_pack {
                    f |= jbc_flags::HOTFIX_PACK;
                }
                (f, u32::MAX)
            }
        };

        Ok(JbcModule {
            format_major: JBC_FORMAT_MAJOR,
            format_minor: JBC_FORMAT_MINOR,
            flags,
            entry_fn_id,
            cold_schema_hash,
            export_abi_hash,
            string_pool: std::mem::take(&mut self.string_pool),
            const64: std::mem::take(&mut self.const64),
            const128: std::mem::take(&mut self.const128),
            jump_tables: std::mem::take(&mut self.jump_tables),
            layouts: std::mem::take(&mut self.lb.layouts),
            cold_schemas,
            effects: std::mem::take(&mut self.effects),
            effect_call_sites: std::mem::take(&mut self.effect_call_sites),
            effect_handlers: std::mem::take(&mut self.effect_handlers),
            functions,
        })
    }

    fn lower_user_fn(
        &mut self,
        fn_key: &str,
        file: &str,
        key_prefix: &str,
        module_kind: ModuleKind,
        decl: &FnDecl,
    ) -> Result<JbcFunc, String> {
        let sig = self.fn_sigs[fn_key].clone();
        let (param_tys, ret_ty, _) = self.info.fn_sigs[fn_key].clone();
        let mut fb = FnBuilder::new(self, file, key_prefix, module_kind, &sig, &ret_ty, !decl.ensures.is_empty())?;

        // 绑定所有形参到入口作用域
        let mut slot_cursor = if sig.has_sret { 1usize } else { 0usize };
        let mut param_bindings: Vec<(String, Ty, LocalVar)> = Vec::with_capacity(decl.params.len());
        for (p, pty) in decl.params.iter().zip(param_tys.iter()) {
            let vk = fb.mb.val_kind_of(pty)?;
            let lv = match vk {
                ValKind::Unit => {
                    slot_cursor += 1;
                    LocalVar::Unit
                }
                ValKind::Scalar(_) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    LocalVar::Reg(r)
                }
                ValKind::I128 => {
                    let r = slot_cursor as u16;
                    slot_cursor += 2;
                    LocalVar::I128(r)
                }
                ValKind::Agg(lid) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    if decl.is_async || p.mutable {
                        // IS_ASYNC 或 `mut p: T` 可变聚合形参：立即将 ConstPtr 拷入独立本地帧槽
                        let sidx = fb.alloc_frame_slot(lid);
                        let dp = fb.alloc_reg(RegTy::MutPtr(lid));
                        fb.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, decl.span.line as u32);
                        let sz = fb.mb.lb.layouts[lid as usize].size;
                        fb.emit_ptr_off(Opcode::CopyBytes, dp, r, sz, decl.span.line as u32);
                        LocalVar::Slot { slot_idx: sidx, lid }
                    } else {
                        LocalVar::ConstPtr { reg: r, lid }
                    }
                }
            };
            fb.define_var(&p.name, lv.clone());
            param_bindings.push((p.name.clone(), pty.clone(), lv));
        }

        // 1. 入口精化参数区间运行期断言守卫（覆盖顶层精化标量与 Option/Result 嵌套精化载荷）
        for (_, pty, lv) in &param_bindings {
            if !FnBuilder::needs_refinement_guard(pty) {
                continue;
            }
            let val = match lv {
                LocalVar::Reg(r) => MirVal::Reg(*r),
                LocalVar::I128(r) => MirVal::I128(*r),
                LocalVar::Slot { slot_idx, lid } => {
                    let r = fb.alloc_reg(RegTy::MutPtr(*lid));
                    fb.emit_ri(Opcode::FrameSlotPtr, 0, r, *slot_idx, decl.span.line as u32);
                    MirVal::Ptr {
                        reg: r,
                        lid: *lid,
                        is_mut: true,
                    }
                }
                LocalVar::ConstPtr { reg, lid } => MirVal::Ptr {
                    reg: *reg,
                    lid: *lid,
                    is_mut: false,
                },
                LocalVar::MutPtr { reg, lid } => MirVal::Ptr {
                    reg: *reg,
                    lid: *lid,
                    is_mut: true,
                },
                LocalVar::Unit => continue,
            };
            fb.emit_refinement_guard(pty, val, decl.span.line as u32)?;
        }

        // 2. 前置条件 `requires` 断言（此时形参名 `result` 尚未被尾声遮蔽）
        for req in &decl.requires {
            let cond = fb.lower_expr_val(req)?;
            let r = fb.expect_reg(cond)?;
            fb.emit_ri(
                Opcode::AssertTrue,
                0,
                r,
                TrapKind::RequiresViolation as u32,
                req.span.line as u32,
            );
        }

        // 3. 降级函数体语句
        for stmt in &decl.body {
            if fb.terminated {
                break;
            }
            fb.lower_stmt(stmt)?;
        }

        // 4. 若函数有 `ensures` 且存在至少一条可达返回路径，发射唯一 `epilogue_bb`（闭环 M-03 / T3-23 / T3-29）
        if !decl.ensures.is_empty() && !fb.epilogue_patches.is_empty() {
            let ep_pc = fb.cur_pc();
            let patches = std::mem::take(&mut fb.epilogue_patches);
            for p_pc in patches {
                fb.patch_jmp(p_pc, ep_pc);
            }
            fb.terminated = false;
            fb.push_scope();
            // 在 `ensures` 作用域将 `result` 遮蔽绑定到返回载体
            let res_var = match fb.ret_carrier {
                RetCarrier::Unit => LocalVar::Unit,
                RetCarrier::Reg(r) => LocalVar::Reg(r),
                RetCarrier::I128(r) => LocalVar::I128(r),
                RetCarrier::Sret(lid) => {
                    let cr = fb.alloc_reg(RegTy::ConstPtr(lid));
                    fb.emit_rrr(Opcode::AsConstPtr, 0, cr, 0, 0, decl.span.line as u32);
                    LocalVar::ConstPtr { reg: cr, lid }
                }
            };
            fb.define_var("result", res_var);
            for ens in &decl.ensures {
                let cond = fb.lower_expr_val(ens)?;
                let r = fb.expect_reg(cond)?;
                fb.emit_ri(
                    Opcode::AssertTrue,
                    0,
                    r,
                    TrapKind::EnsuresViolation as u32,
                    ens.span.line as u32,
                );
            }
            fb.pop_scope();
            fb.emit_real_ret(decl.span.line as u32);
        } else if !fb.terminated {
            // 理论上由 checker 保证所有路径返回；防御性收尾保证末指令为终结符
            if fb.ret_ty == Ty::Unit {
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, decl.span.line as u32);
            } else {
                fb.emit_ri(
                    Opcode::Trap,
                    0,
                    0,
                    TrapKind::Unreachable as u32,
                    decl.span.line as u32,
                );
            }
            fb.terminated = true;
        }

        fb.finish()
    }

    fn lower_handler_method_fn(&mut self, job: &PendingHandlerMethod) -> Result<JbcFunc, String> {
        let mut module_kind = job.module_kind;
        let mut canonical_name = job.canonical_name.clone();
        let mut fflags = 0u32;
        if self.is_hotfix_pack {
            module_kind = ModuleKind::Hotfix;
            fflags |= fn_flags::IS_HOTFIX;
            if !canonical_name.starts_with("__hotfix_priv$") {
                canonical_name = format!("__hotfix_priv${canonical_name}");
            }
        } else if module_kind == ModuleKind::State {
            fflags |= fn_flags::IS_COLD_STATE;
        } else if module_kind == ModuleKind::Hotfix {
            fflags |= fn_flags::IS_HOTFIX;
        }
        if job.is_async {
            fflags |= fn_flags::IS_ASYNC;
        }
        let sig = LoweredFnSig {
            fn_id: job.fn_id,
            canonical_name,
            has_sret: job.has_sret,
            sret_layout_id: job.sret_layout_id,
            param_reg_tys: job.param_reg_tys.clone(),
            ret_reg_ty: job.ret_reg_ty,
            required_effects: job.required_effects.clone(),
            reads_states: job.reads_states.clone(),
            fn_flags: fflags,
        };
        let mut fb = FnBuilder::new(
            self,
            &job.file,
            &job.key_prefix,
            module_kind,
            &sig,
            &job.ret_ty,
            false,
        )?;

        let mut slot_cursor = if sig.has_sret { 1usize } else { 0usize };
        // 先绑定按值捕获的外层标量/Str 变量
        for (cname, cty) in &job.captures {
            let lv = match fb.mb.val_kind_of(cty)? {
                ValKind::Unit => LocalVar::Unit,
                ValKind::Scalar(_) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    LocalVar::Reg(r)
                }
                ValKind::I128 => {
                    let r = slot_cursor as u16;
                    slot_cursor += 2;
                    LocalVar::I128(r)
                }
                ValKind::Agg(_) => {
                    return Err(format!("with capture '{cname}' must be scalar or Str"));
                }
            };
            fb.define_var(cname, lv);
        }

        // 再绑定处理器方法形参（若为 IS_ASYNC 且有聚合形参，同样拷入独立帧槽消除跨 await 指针）
        for (pname, pty) in &job.params {
            let lv = match fb.mb.val_kind_of(pty)? {
                ValKind::Unit => {
                    slot_cursor += 1;
                    LocalVar::Unit
                }
                ValKind::Scalar(_) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    LocalVar::Reg(r)
                }
                ValKind::I128 => {
                    let r = slot_cursor as u16;
                    slot_cursor += 2;
                    LocalVar::I128(r)
                }
                ValKind::Agg(lid) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    if job.is_async {
                        let sidx = fb.alloc_frame_slot(lid);
                        let dp = fb.alloc_reg(RegTy::MutPtr(lid));
                        fb.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, job.span_line);
                        let sz = fb.mb.lb.layouts[lid as usize].size;
                        fb.emit_ptr_off(Opcode::CopyBytes, dp, r, sz, job.span_line);
                        LocalVar::Slot { slot_idx: sidx, lid }
                    } else {
                        LocalVar::ConstPtr { reg: r, lid }
                    }
                }
            };
            fb.define_var(pname, lv);
        }

        for stmt in &job.body {
            if fb.terminated {
                break;
            }
            fb.lower_stmt(stmt)?;
        }
        if !fb.terminated {
            if fb.ret_ty == Ty::Unit {
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, job.span_line);
            } else {
                fb.emit_ri(
                    Opcode::Trap,
                    0,
                    0,
                    TrapKind::Unreachable as u32,
                    job.span_line,
                );
            }
            fb.terminated = true;
        }
        fb.finish()
    }

    fn lower_sm_step_fn(
        &mut self,
        sm_key: &str,
        file: &str,
        key_prefix: &str,
        module_kind: ModuleKind,
        decl: &StateMachineDecl,
    ) -> Result<JbcFunc, String> {
        let step_key = format!("__sm_step::{sm_key}");
        let sig = self.fn_sigs[&step_key].clone();
        let res_ty = Ty::Result(
            Box::new(Ty::StateMachine(sm_key.to_string())),
            Box::new(Ty::StateMachineError(sm_key.to_string())),
        );
        let sm_lid = self.lb.intern_ty(&Ty::StateMachine(sm_key.to_string()))?;
        let ev_lid = self.lb.intern_ty(&Ty::StateMachineEvent(sm_key.to_string()))?;
        let err_lid = self.lb.intern_ty(&Ty::StateMachineError(sm_key.to_string()))?;
        let sm_variants = match &self.lb.layouts[sm_lid as usize].kind {
            LayoutKind::StateMachine { variants, .. } => variants.clone(),
            _ => return Err("invalid StateMachine layout".to_string()),
        };
        let ev_variants = match &self.lb.layouts[ev_lid as usize].kind {
            LayoutKind::StateMachineEvent { variants, .. } => variants.clone(),
            _ => return Err("invalid StateMachineEvent layout".to_string()),
        };
        let sm_def = self
            .info
            .state_machines
            .get(sm_key)
            .cloned()
            .ok_or_else(|| format!("missing StateMachine def '{sm_key}'"))?;

        let mut fb = FnBuilder::new(self, file, key_prefix, module_kind, &sig, &res_ty, false)?;
        let line = decl.span.line as u32;
        // r0 = sret: MutPtr(Result<SM, SM::Error>), r1 = ConstPtr(SM), r2 = ConstPtr(SM::Event)
        let sm_tmp_slot = fb.alloc_frame_slot(sm_lid);
        let err_tmp_slot = fb.alloc_frame_slot(err_lid);

        // 在入口预建共享草稿指针与错误串寄存器，避免各状态×事件分支重复膨胀寄存器数与帧清零开销
        let shared_sm_ptr = fb.alloc_reg(RegTy::MutPtr(sm_lid));
        fb.emit_ri(Opcode::FrameSlotPtr, 0, shared_sm_ptr, sm_tmp_slot, line);
        let shared_err_ptr = fb.alloc_reg(RegTy::MutPtr(err_lid));
        fb.emit_ri(Opcode::FrameSlotPtr, 0, shared_err_ptr, err_tmp_slot, line);
        let shared_ev_tag = fb.alloc_reg(RegTy::U64);
        let shared_err_s = fb.alloc_reg(RegTy::Str);
        let shared_err_e = fb.alloc_reg(RegTy::Str);

        let st_tag = fb.alloc_reg(RegTy::U64);
        fb.emit_rrr(Opcode::ReadTag, 0, st_tag, 1, 0, line);
        let st_jt_idx = fb.mb.jump_tables.len() as u32;
        fb.mb.jump_tables.push(vec![0u32; sm_variants.len()]);
        fb.emit_ri(Opcode::JumpTable, 0, st_tag, st_jt_idx, line);

        // 按 sm_variants 布局顺序（variants[0] 恒为唯一初态）逐状态生成分发目标
        for (sv_idx, sv) in sm_variants.iter().enumerate() {
            let state_pc = fb.cur_pc() as u32;
            fb.mb.jump_tables[st_jt_idx as usize][sv_idx] = state_pc;

            if sv.is_terminal {
                // 终态直接写 Err(TerminalState { state })
                let sid = fb.mb.intern_str(&sv.name);
                fb.emit_ri(Opcode::ConstStr, 0, shared_err_s, sid, line);
                fb.emit_ri(Opcode::InitVariant, 0, shared_err_ptr, 1, line); // 1 = TerminalState
                fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_s, shared_err_ptr, 1, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, 0, 1, line); // Result::Err
                fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_ptr, 0, 1, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                continue;
            }

            // 非终态再按事件变体 O(1) JumpTable 分发
            fb.emit_rrr(Opcode::ReadTag, 0, shared_ev_tag, 2, 0, line);
            let ev_jt_idx = fb.mb.jump_tables.len() as u32;
            fb.mb.jump_tables.push(vec![0u32; ev_variants.len()]);
            fb.emit_ri(Opcode::JumpTable, 0, shared_ev_tag, ev_jt_idx, line);

            let state_fields_tys: Vec<(String, Ty)> = sm_def
                .states
                .iter()
                .find(|(n, _, _)| n == &sv.name)
                .map(|(_, fs, _)| fs.clone())
                .unwrap_or_default();

            for (ev_idx, evv) in ev_variants.iter().enumerate() {
                let ev_pc = fb.cur_pc() as u32;
                fb.mb.jump_tables[ev_jt_idx as usize][ev_idx] = ev_pc;

                let matching: Vec<&TransitionRule> = decl
                    .rules
                    .iter()
                    .filter(|r| match r {
                        TransitionRule::On {
                            from_state, event, ..
                        }
                        | TransitionRule::Deny {
                            from_state, event, ..
                        } => from_state == &sv.name && event == &evv.name,
                    })
                    .collect();

                if matching
                    .iter()
                    .any(|r| matches!(r, TransitionRule::Deny { .. }))
                {
                    let ssid = fb.mb.intern_str(&sv.name);
                    let esid = fb.mb.intern_str(&evv.name);
                    fb.emit_ri(Opcode::ConstStr, 0, shared_err_s, ssid, line);
                    fb.emit_ri(Opcode::ConstStr, 0, shared_err_e, esid, line);
                    fb.emit_ri(Opcode::InitVariant, 0, shared_err_ptr, 0, line); // 0 = Denied
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_s, shared_err_ptr, 0, 0, line);
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_e, shared_err_ptr, 0, 1, line);
                    fb.emit_ri(Opcode::InitVariant, 0, 0, 1, line); // Result::Err
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_ptr, 0, 1, 0, line);
                    fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                    continue;
                }

                // 按需绑定当前状态字段与事件字段（叶值直读寄存器，聚合按需拷出独立槽）
                let event_fields_tys: Vec<(String, Ty)> = sm_def
                    .events
                    .iter()
                    .find(|(n, _)| n == &evv.name)
                    .map(|(_, fs)| fs.clone())
                    .unwrap_or_default();

                let mut st_field_vars: HashMap<String, LocalVar> = HashMap::new();
                for (fi, (fnm, fty)) in state_fields_tys.iter().enumerate() {
                    let lv = fb.extract_variant_field_as_local(
                        1,
                        sv_idx as u16,
                        fi as u16,
                        fty,
                        line,
                    )?;
                    st_field_vars.insert(fnm.clone(), lv);
                }
                let mut ev_field_vars: HashMap<String, LocalVar> = HashMap::new();
                for (fi, (fnm, fty)) in event_fields_tys.iter().enumerate() {
                    let lv = fb.extract_variant_field_as_local(
                        2,
                        ev_idx as u16,
                        fi as u16,
                        fty,
                        line,
                    )?;
                    ev_field_vars.insert(fnm.clone(), lv);
                }
                fb.sm_state_vars = st_field_vars;
                fb.sm_event_vars = ev_field_vars;

                let mut has_unguarded = false;
                for r in &matching {
                    if let TransitionRule::On {
                        guard,
                        to_state,
                        field_inits,
                        span,
                        ..
                    } = r
                    {
                        let rline = span.line as u32;
                        let skip_patch = if let Some(g) = guard {
                            let cv = fb.lower_expr_val(g)?;
                            let cr = fb.expect_reg(cv)?;
                            let p = fb.cur_pc();
                            fb.emit_br(Opcode::BrIfFalse, 0, cr, 0, rline);
                            Some(p)
                        } else {
                            has_unguarded = true;
                            None
                        };

                        let to_vidx = sm_variants
                            .iter()
                            .position(|v| v.name == *to_state)
                            .ok_or_else(|| format!("unknown target state '{to_state}'"))?;
                        let to_vfields = sm_variants[to_vidx].fields.clone();
                        fb.emit_ri(Opcode::InitVariant, 0, shared_sm_ptr, to_vidx as u32, rline);

                        let init_map: HashMap<&str, &Expr> = field_inits
                            .iter()
                            .map(|(n, e, _)| (n.as_str(), e))
                            .collect();
                        for (fi, fd) in to_vfields.iter().enumerate() {
                            if let Some(expr) = init_map.get(fd.name.as_str()) {
                                let v = fb.lower_expr_val(expr)?;
                                fb.store_val_into_variant_field(
                                    shared_sm_ptr,
                                    to_vidx as u16,
                                    fi as u16,
                                    fd.layout_id,
                                    v,
                                    rline,
                                )?;
                            }
                        }
                        fb.emit_ri(Opcode::InitVariant, 0, 0, 0, rline); // Result::Ok
                        fb.emit_ptr_var(Opcode::VariantStoreField, shared_sm_ptr, 0, 0, 0, rline);
                        fb.emit_ri(Opcode::RetVoid, 0, 0, 0, rline);

                        if let Some(sp_pc) = skip_patch {
                            let next_pc = fb.cur_pc();
                            fb.patch_br(sp_pc, next_pc);
                        }
                    }
                }

                fb.sm_state_vars.clear();
                fb.sm_event_vars.clear();

                if !has_unguarded {
                    // 所有守卫均未命中 -> Err(NoMatchingGuard { state, event })
                    let ssid = fb.mb.intern_str(&sv.name);
                    let esid = fb.mb.intern_str(&evv.name);
                    fb.emit_ri(Opcode::ConstStr, 0, shared_err_s, ssid, line);
                    fb.emit_ri(Opcode::ConstStr, 0, shared_err_e, esid, line);
                    fb.emit_ri(Opcode::InitVariant, 0, shared_err_ptr, 2, line); // 2 = NoMatchingGuard
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_s, shared_err_ptr, 2, 0, line);
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_e, shared_err_ptr, 2, 1, line);
                    fb.emit_ri(Opcode::InitVariant, 0, 0, 1, line); // Result::Err
                    fb.emit_ptr_var(Opcode::VariantStoreField, shared_err_ptr, 0, 1, 0, line);
                    fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                }
            }
        }

        fb.terminated = true;
        fb.finish()
    }
}

// ==================== 函数级 MIR 降级器 ====================

#[derive(Clone, Debug)]
pub(crate) enum LocalVar {
    Unit,
    Reg(u16),
    I128(u16),
    Slot { slot_idx: u32, lid: LayoutId },
    ConstPtr { reg: u16, lid: LayoutId },
    MutPtr { reg: u16, lid: LayoutId },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SlotTarget {
    /// 局部帧槽索引（写入前即时通过 FrameSlotPtr 物化短命 MutPtr，绝不跨 await 存活）。
    Local { slot_idx: u32, lid: LayoutId },
    /// 当前函数 sret 隐式参数 r0。
    Sret { lid: LayoutId },
}

impl SlotTarget {
    pub(crate) fn as_mir_val(self) -> MirVal {
        match self {
            SlotTarget::Local { slot_idx, lid } => MirVal::Slot { slot_idx, lid },
            SlotTarget::Sret { lid } => MirVal::Ptr {
                reg: 0,
                lid,
                is_mut: true,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MirVal {
    Unit,
    Reg(u16),
    I128(u16),
    /// 纯帧槽索引承载聚合值（零预物化指针，消除跨 await 指针存活）。
    Slot {
        slot_idx: u32,
        lid: LayoutId,
    },
    Ptr {
        reg: u16,
        lid: LayoutId,
        is_mut: bool,
    },
}

enum DeferredStep {
    Field { offset: u32, field_lid: LayoutId },
    Index { idx_reg: u16, elem_lid: LayoutId },
}

enum DeferredBase {
    Slot { slot_idx: u32, lid: LayoutId },
    RegPtr { ptr: u16, lid: LayoutId, is_mut: bool },
    SliceReg { slice_reg: u16, elem_lid: LayoutId },
}

struct DeferredPlace {
    base: DeferredBase,
    steps: Vec<DeferredStep>,
    final_lid: LayoutId,
    can_mut: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RetCarrier {
    Unit,
    Reg(u16),
    I128(u16),
    Sret(LayoutId),
}

pub(crate) struct LoopCtx {
    pub(crate) continue_patches: Vec<usize>,
    pub(crate) break_patches: Vec<usize>,
    pub(crate) entry_handler_depth: usize,
}

pub(crate) enum PlaceLoc {
    VarReg { reg: u16, is_i128: bool },
    VarUnit,
    VarSlot { slot_idx: u32, lid: LayoutId },
    MemPtr { ptr: u16, lid: LayoutId, is_mut: bool },
    ProductField { base_ptr: u16, off: u32, field_lid: LayoutId, is_mut: bool },
}

pub(crate) struct FnBuilder<'a, 'b> {
    pub(crate) mb: &'b mut MirModuleBuilder<'a>,
    name: String,
    file: String,
    key_prefix: String,
    module_kind: ModuleKind,
    fn_flags: u32,
    param_reg_slots: u16,
    has_sret: bool,
    ret_reg_ty: RegTy,
    sret_layout_id: LayoutId,
    pub(crate) ret_ty: Ty,
    has_ensures: bool,
    pub(crate) ret_carrier: RetCarrier,
    pub(crate) epilogue_patches: Vec<usize>,
    required_effects: Vec<u16>,
    reads_states: Vec<LayoutId>,
    frame_mem_bytes: u32,
    frame_slots: Vec<FrameSlotDesc>,
    pub(crate) reg_types: Vec<RegTy>,
    code: Vec<u64>,
    line_table: Vec<(u32, u32)>,
    last_line: u32,
    scopes: Vec<HashMap<String, LocalVar>>,
    sm_state_vars: HashMap<String, LocalVar>,
    sm_event_vars: HashMap<String, LocalVar>,
    pub(crate) loop_stack: Vec<LoopCtx>,
    /// 当前活跃的词法 `with` 处理器效应 ID 栈（确保 return / ? / break / continue 精确配平 PopHandler）。
    pub(crate) active_handler_effects: Vec<u16>,
    /// 记录降级期寄存器/分支偏移超限错误，杜绝 `as u16` 或 24 位相对跳转静默回绕（闭环 M-03）。
    overflow_error: Option<String>,
    pub(crate) terminated: bool,
}

impl<'a, 'b> FnBuilder<'a, 'b> {
    pub(crate) fn new(
        mb: &'b mut MirModuleBuilder<'a>,
        file: &str,
        key_prefix: &str,
        module_kind: ModuleKind,
        sig: &LoweredFnSig,
        ret_ty: &Ty,
        has_ensures: bool,
    ) -> Result<Self, String> {
        let mut reg_types = sig.param_reg_tys.clone();
        let ret_carrier = if has_ensures {
            if sig.has_sret {
                RetCarrier::Sret(sig.sret_layout_id)
            } else {
                match sig.ret_reg_ty {
                    RegTy::Void => RetCarrier::Unit,
                    RegTy::I128Lo => {
                        let r = reg_types.len() as u16;
                        reg_types.push(RegTy::I128Lo);
                        reg_types.push(RegTy::I128Hi);
                        RetCarrier::I128(r)
                    }
                    rt => {
                        let r = reg_types.len() as u16;
                        reg_types.push(rt);
                        RetCarrier::Reg(r)
                    }
                }
            }
        } else if sig.has_sret {
            RetCarrier::Sret(sig.sret_layout_id)
        } else {
            RetCarrier::Unit
        };

        if reg_types.len() > crate::jbc::jbc_limits::MAX_REGS_PER_FN {
            return Err(format!(
                "{}: reg_count={} > {}",
                sig.canonical_name,
                reg_types.len(),
                crate::jbc::jbc_limits::MAX_REGS_PER_FN
            ));
        }

        Ok(Self {
            mb,
            name: sig.canonical_name.clone(),
            file: file.to_string(),
            key_prefix: key_prefix.to_string(),
            module_kind,
            fn_flags: sig.fn_flags,
            param_reg_slots: sig.param_reg_tys.len() as u16,
            has_sret: sig.has_sret,
            ret_reg_ty: sig.ret_reg_ty,
            sret_layout_id: sig.sret_layout_id,
            ret_ty: ret_ty.clone(),
            has_ensures,
            ret_carrier,
            epilogue_patches: Vec::new(),
            required_effects: sig.required_effects.clone(),
            reads_states: sig.reads_states.clone(),
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types,
            code: Vec::new(),
            line_table: Vec::new(),
            last_line: 0,
            scopes: vec![HashMap::new()],
            sm_state_vars: HashMap::new(),
            sm_event_vars: HashMap::new(),
            loop_stack: Vec::new(),
            active_handler_effects: Vec::new(),
            overflow_error: None,
            terminated: false,
        })
    }

    pub(crate) fn alloc_reg(&mut self, rt: RegTy) -> u16 {
        if self.reg_types.len() >= crate::jbc::jbc_limits::MAX_REGS_PER_FN {
            if self.overflow_error.is_none() {
                self.overflow_error = Some(format!(
                    "{}: reg_count > {}",
                    self.name,
                    crate::jbc::jbc_limits::MAX_REGS_PER_FN
                ));
            }
            return self.reg_types.len().saturating_sub(1) as u16;
        }
        let r = self.reg_types.len() as u16;
        self.reg_types.push(rt);
        r
    }

    pub(crate) fn alloc_i128_pair(&mut self) -> u16 {
        if self.reg_types.len() + 2 > crate::jbc::jbc_limits::MAX_REGS_PER_FN {
            if self.overflow_error.is_none() {
                self.overflow_error = Some(format!(
                    "{}: reg_count > {}",
                    self.name,
                    crate::jbc::jbc_limits::MAX_REGS_PER_FN
                ));
            }
            return self.reg_types.len().saturating_sub(2) as u16;
        }
        let r = self.reg_types.len() as u16;
        self.reg_types.push(RegTy::I128Lo);
        self.reg_types.push(RegTy::I128Hi);
        r
    }

    pub(crate) fn alloc_frame_slot(&mut self, lid: LayoutId) -> u32 {
        let lay = &self.mb.lb.layouts[lid as usize];
        let align = lay.align.max(1);
        let max_bytes = crate::jbc::jbc_limits::MAX_FRAME_MEM_BYTES as u32;
        let Some(off) = align_up_u32(self.frame_mem_bytes, align) else {
            if self.overflow_error.is_none() {
                self.overflow_error = Some(format!("{}: frame_mem_bytes align overflow", self.name));
            }
            return 0;
        };
        let Some(end) = off.checked_add(lay.size) else {
            if self.overflow_error.is_none() {
                self.overflow_error = Some(format!("{}: frame_mem_bytes size overflow", self.name));
            }
            return 0;
        };
        if end > max_bytes || self.frame_slots.len() >= crate::jbc::jbc_limits::MAX_FRAME_SLOTS_PER_FN {
            if self.overflow_error.is_none() {
                self.overflow_error = Some(format!(
                    "{}: frame_mem_bytes={end} or frame_slots={} exceeds limit",
                    self.name,
                    self.frame_slots.len()
                ));
            }
            return 0;
        }
        self.frame_mem_bytes = end;
        let idx = self.frame_slots.len() as u32;
        self.frame_slots.push(FrameSlotDesc {
            offset: off,
            layout_id: lid,
        });
        idx
    }

    pub(crate) fn is_async(&self) -> bool {
        (self.fn_flags & fn_flags::IS_ASYNC) != 0
    }

    /// 物化写入目标槽位（若无则分配新本地帧槽），返回 `(短命 MutPtr 寄存器, 对应的无指针结果载体 MirVal)`。
    pub(crate) fn resolve_target_ptr(
        &mut self,
        dst_slot: Option<SlotTarget>,
        lid: LayoutId,
        line: u32,
    ) -> (u16, MirVal) {
        match dst_slot {
            Some(SlotTarget::Local {
                slot_idx,
                lid: dlid,
            }) => {
                let r = self.alloc_reg(RegTy::MutPtr(dlid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, r, slot_idx, line);
                (r, MirVal::Slot { slot_idx, lid: dlid })
            }
            Some(SlotTarget::Sret { lid: dlid }) => (
                0,
                MirVal::Ptr {
                    reg: 0,
                    lid: dlid,
                    is_mut: true,
                },
            ),
            None => {
                let slot_idx = self.alloc_frame_slot(lid);
                let r = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, r, slot_idx, line);
                (r, MirVal::Slot { slot_idx, lid })
            }
        }
    }

    pub(crate) fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    pub(crate) fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    pub(crate) fn define_var(&mut self, name: &str, v: LocalVar) {
        if let Some(sc) = self.scopes.last_mut() {
            sc.insert(name.to_string(), v);
        }
    }

    fn lookup_var(&self, name: &str) -> Option<LocalVar> {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    pub(crate) fn cur_pc(&self) -> usize {
        self.code.len()
    }

    fn push_ins(&mut self, ins: u64, line: u32) {
        let pc = self.code.len() as u32;
        if line > 0 && line != self.last_line {
            self.line_table.push((pc, line));
            self.last_line = line;
        }
        self.code.push(ins);
    }

    pub(crate) fn emit_rrr(&mut self, op: Opcode, aux: u8, dst: u16, a: u16, b: u16, line: u32) {
        self.push_ins(enc_rrr(op, aux, dst, a, b), line);
    }

    pub(crate) fn emit_ri(&mut self, op: Opcode, aux: u8, dst: u16, imm32: u32, line: u32) {
        self.push_ins(enc_ri(op, aux, dst, imm32), line);
    }

    pub(crate) fn emit_br(&mut self, op: Opcode, rel24: i32, a: u16, b: u16, line: u32) {
        self.push_ins(enc_br(op, rel24, a, b), line);
    }

    fn emit_call(&mut self, op: Opcode, dst: u16, arg_base: u16, id24: u32, line: u32) {
        self.push_ins(enc_call(op, dst, arg_base, id24), line);
    }

    pub(crate) fn emit_ptr_off(&mut self, op: Opcode, dst_or_val: u16, base: u16, off24: u32, line: u32) {
        self.push_ins(enc_ptr_off(op, dst_or_val, base, off24), line);
    }

    pub(crate) fn emit_ptr_var(
        &mut self,
        op: Opcode,
        dst: u16,
        base: u16,
        var12: u16,
        fld12: u16,
        line: u32,
    ) {
        self.push_ins(enc_ptr_var(op, dst, base, var12, fld12), line);
    }

    pub(crate) fn patch_jmp(&mut self, jmp_pc: usize, target_pc: usize) {
        let rel = (target_pc as i64 - (jmp_pc as i64 + 1)) as i32;
        self.code[jmp_pc] = enc_ri(Opcode::Jmp, 0, 0, rel as u32);
    }

    pub(crate) fn patch_br(&mut self, br_pc: usize, target_pc: usize) {
        let ins = self.code[br_pc];
        let op = Opcode::from_u8(dec_op_raw(ins)).unwrap();
        let (_, a, b) = dec_br(ins);
        let rel = target_pc as i64 - (br_pc as i64 + 1);
        if !(-(1 << 23)..=(1 << 23) - 1).contains(&rel) && self.overflow_error.is_none() {
            self.overflow_error = Some(format!("{}: rel24 overflow ({rel})", self.name));
        }
        self.code[br_pc] = enc_br(op, rel as i32, a, b);
    }

    pub(crate) fn expect_reg(&self, v: MirVal) -> Result<u16, String> {
        match v {
            MirVal::Reg(r) => Ok(r),
            other => Err(format!("expected scalar reg val, got {other:?}")),
        }
    }

    pub(crate) fn expect_i128(&self, v: MirVal) -> Result<u16, String> {
        match v {
            MirVal::I128(r) => Ok(r),
            other => Err(format!("expected I128 reg pair, got {other:?}")),
        }
    }

    pub(crate) fn expect_ptr(&mut self, v: MirVal, line: u32) -> Result<(u16, LayoutId, bool), String> {
        match v {
            MirVal::Slot { slot_idx, lid } => {
                let r = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, r, slot_idx, line);
                Ok((r, lid, true))
            }
            MirVal::Ptr { reg, lid, is_mut } => Ok((reg, lid, is_mut)),
            other => Err(format!("expected agg ptr, got {other:?}")),
        }
    }

    pub(crate) fn ensure_const_ptr(&mut self, reg: u16, lid: LayoutId, is_mut: bool, line: u32) -> u16 {
        if !is_mut && self.reg_types[reg as usize] == RegTy::ConstPtr(lid) {
            return reg;
        }
        let cr = self.alloc_reg(RegTy::ConstPtr(lid));
        self.emit_rrr(Opcode::AsConstPtr, 0, cr, reg, 0, line);
        cr
    }

    pub(crate) fn emit_int_const(&mut self, w: IntWidth, val: i128, line: u32) -> MirVal {
        match w {
            IntWidth::I8 | IntWidth::I16 | IntWidth::I32 => {
                let r = self.alloc_reg(RegTy::from_int_width(w));
                self.emit_ri(Opcode::ConstI32Sign, 0, r, (val as i32) as u32, line);
                MirVal::Reg(r)
            }
            IntWidth::I64 => {
                let r = self.alloc_reg(RegTy::I64);
                let v64 = val as i64;
                if v64 >= i32::MIN as i64 && v64 <= i32::MAX as i64 {
                    self.emit_ri(Opcode::ConstI32Sign, 0, r, (v64 as i32) as u32, line);
                } else {
                    let cid = self.mb.intern_const64(v64 as u64);
                    self.emit_ri(Opcode::Const64, 0, r, cid, line);
                }
                MirVal::Reg(r)
            }
            IntWidth::U8 | IntWidth::U16 | IntWidth::U32 => {
                let r = self.alloc_reg(RegTy::from_int_width(w));
                self.emit_ri(Opcode::ConstU32Zero, 0, r, val as u32, line);
                MirVal::Reg(r)
            }
            IntWidth::U64 => {
                let r = self.alloc_reg(RegTy::U64);
                let v64 = val as u64;
                if v64 <= u32::MAX as u64 {
                    self.emit_ri(Opcode::ConstU32Zero, 0, r, v64 as u32, line);
                } else {
                    let cid = self.mb.intern_const64(v64);
                    self.emit_ri(Opcode::Const64, 0, r, cid, line);
                }
                MirVal::Reg(r)
            }
            IntWidth::I128 => {
                let r = self.alloc_i128_pair();
                let cid = self.mb.intern_const128(val);
                self.emit_ri(Opcode::ConstI128, 0, r, cid, line);
                MirVal::I128(r)
            }
        }
    }

    fn scalar_refinement_bounds(ty: &Ty) -> Option<(IntWidth, i128, i128)> {
        match ty {
            Ty::Int {
                width,
                range: Some((lo, hi)),
            } => Some((*width, *lo, *hi)),
            Ty::Fixed {
                range: Some((lo, hi)),
                ..
            } => Some((IntWidth::I64, *lo, *hi)),
            Ty::Bps { min, max } if *min != i64::MIN || *max != i64::MAX => {
                Some((IntWidth::I64, *min as i128, *max as i128))
            }
            _ => None,
        }
    }

    pub(crate) fn needs_refinement_guard(ty: &Ty) -> bool {
        if Self::scalar_refinement_bounds(ty).is_some() {
            return true;
        }
        match ty {
            Ty::Option(inner) => Self::scalar_refinement_bounds(inner).is_some(),
            Ty::Result(ok, err) => {
                Self::scalar_refinement_bounds(ok).is_some()
                    || Self::scalar_refinement_bounds(err).is_some()
            }
            _ => false,
        }
    }

    pub(crate) fn emit_refinement_guard(&mut self, ty: &Ty, val: MirVal, line: u32) -> Result<(), String> {
        // 覆盖顶层精化标量，以及 EffectCall 返回的 Option<精化标量> / Result<精化标量, 精化标量>（闭环 M-05）
        if let Some((w, lo, hi)) = Self::scalar_refinement_bounds(ty) {
            let lo_v = self.emit_int_const(w, lo, line);
            let hi_v = self.emit_int_const(w, hi, line);
            let c1 = self.emit_int_cmp(w, CmpCond::Ge, val, lo_v, line)?;
            self.emit_ri(
                Opcode::AssertTrue,
                0,
                c1,
                TrapKind::RefinementViolation as u32,
                line,
            );
            let c2 = self.emit_int_cmp(w, CmpCond::Le, val, hi_v, line)?;
            self.emit_ri(
                Opcode::AssertTrue,
                0,
                c2,
                TrapKind::RefinementViolation as u32,
                line,
            );
            return Ok(());
        }
        match ty {
            Ty::Option(inner) if Self::scalar_refinement_bounds(inner).is_some() => {
                let (ptr, _, _) = self.expect_ptr(val, line)?;
                let tag = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::ReadTag, 0, tag, ptr, 0, line);
                let one = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, one, 1, line);
                let skip = self.cur_pc();
                self.emit_br(Opcode::JmpIfNeU64, 0, tag, one, line);
                let inner_val = match self.mb.val_kind_of(inner)? {
                    ValKind::I128 => {
                        let r = self.alloc_i128_pair();
                        self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 1, 0, line);
                        MirVal::I128(r)
                    }
                    ValKind::Scalar(rt) => {
                        let r = self.alloc_reg(rt);
                        self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 1, 0, line);
                        MirVal::Reg(r)
                    }
                    _ => MirVal::Unit,
                };
                self.emit_refinement_guard(inner, inner_val, line)?;
                let end_pc = self.cur_pc();
                self.patch_br(skip, end_pc);
            }
            Ty::Result(ok_ty, err_ty)
                if Self::scalar_refinement_bounds(ok_ty).is_some()
                    || Self::scalar_refinement_bounds(err_ty).is_some() =>
            {
                let (ptr, _, _) = self.expect_ptr(val, line)?;
                let tag = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::ReadTag, 0, tag, ptr, 0, line);
                if Self::scalar_refinement_bounds(ok_ty).is_some() {
                    let zero = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, zero, 0, line);
                    let skip = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, zero, line);
                    let ok_val = match self.mb.val_kind_of(ok_ty)? {
                        ValKind::I128 => {
                            let r = self.alloc_i128_pair();
                            self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 0, 0, line);
                            MirVal::I128(r)
                        }
                        ValKind::Scalar(rt) => {
                            let r = self.alloc_reg(rt);
                            self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 0, 0, line);
                            MirVal::Reg(r)
                        }
                        _ => MirVal::Unit,
                    };
                    self.emit_refinement_guard(ok_ty, ok_val, line)?;
                    let end_pc = self.cur_pc();
                    self.patch_br(skip, end_pc);
                }
                if Self::scalar_refinement_bounds(err_ty).is_some() {
                    let one = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, one, 1, line);
                    let skip = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, one, line);
                    let err_val = match self.mb.val_kind_of(err_ty)? {
                        ValKind::I128 => {
                            let r = self.alloc_i128_pair();
                            self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 1, 0, line);
                            MirVal::I128(r)
                        }
                        ValKind::Scalar(rt) => {
                            let r = self.alloc_reg(rt);
                            self.emit_ptr_var(Opcode::VariantLoadField, r, ptr, 1, 0, line);
                            MirVal::Reg(r)
                        }
                        _ => MirVal::Unit,
                    };
                    self.emit_refinement_guard(err_ty, err_val, line)?;
                    let end_pc = self.cur_pc();
                    self.patch_br(skip, end_pc);
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn emit_int_cmp(
        &mut self,
        w: IntWidth,
        cond: CmpCond,
        lhs: MirVal,
        rhs: MirVal,
        line: u32,
    ) -> Result<u16, String> {
        let dst = self.alloc_reg(RegTy::Bool);
        match w {
            IntWidth::I64 => {
                let a = self.expect_reg(lhs)?;
                let b = self.expect_reg(rhs)?;
                self.emit_rrr(Opcode::CmpI64, cond as u8, dst, a, b, line);
            }
            IntWidth::U64 => {
                let a = self.expect_reg(lhs)?;
                let b = self.expect_reg(rhs)?;
                self.emit_rrr(Opcode::CmpU64, cond as u8, dst, a, b, line);
            }
            IntWidth::I128 => {
                let a = self.expect_i128(lhs)?;
                let b = self.expect_i128(rhs)?;
                self.emit_rrr(Opcode::I128Cmp, cond as u8, dst, a, b, line);
            }
            narrow => {
                let a = self.expect_reg(lhs)?;
                let b = self.expect_reg(rhs)?;
                let aux = ((cond as u8) << 4) | int_width_to_code(narrow);
                self.emit_rrr(Opcode::CmpNarrow, aux, dst, a, b, line);
            }
        }
        Ok(dst)
    }

    pub(crate) fn copy_val_to_mem(
        &mut self,
        dst_ptr: u16,
        lid: LayoutId,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        let lay = &self.mb.lb.layouts[lid as usize];
        let sz = lay.size;
        if lay.is_leaf() {
            match val {
                MirVal::Unit => {
                    let zr = self.alloc_reg(RegTy::Void);
                    self.emit_rrr(Opcode::StoreVal, 0, dst_ptr, zr, 0, line);
                }
                MirVal::Reg(r) | MirVal::I128(r) => {
                    self.emit_rrr(Opcode::StoreVal, 0, dst_ptr, r, 0, line);
                }
                MirVal::Ptr { reg, .. } => {
                    self.emit_ptr_off(Opcode::CopyBytes, dst_ptr, reg, sz, line);
                }
                MirVal::Slot { slot_idx, lid: slid } => {
                    let sr = self.alloc_reg(RegTy::MutPtr(slid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, sr, slot_idx, line);
                    self.emit_ptr_off(Opcode::CopyBytes, dst_ptr, sr, sz, line);
                }
            }
        } else {
            let (src_reg, _, _) = self.expect_ptr(val, line)?;
            if src_reg != dst_ptr {
                self.emit_ptr_off(Opcode::CopyBytes, dst_ptr, src_reg, sz, line);
            }
        }
        Ok(())
    }

    pub(crate) fn store_val_into_variant_field(
        &mut self,
        sum_ptr: u16,
        var_idx: u16,
        fld_idx: u16,
        fld_lid: LayoutId,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        let is_leaf = self.mb.lb.layouts[fld_lid as usize].is_leaf();
        if is_leaf {
            let r = match val {
                MirVal::Unit => self.alloc_reg(RegTy::Void),
                MirVal::Reg(r) | MirVal::I128(r) => r,
                MirVal::Ptr { reg, .. } => {
                    // 从叶指针读入寄存器
                    self.load_leaf_from_ptr(reg, fld_lid, line)?
                }
                MirVal::Slot { slot_idx, lid: slid } => {
                    let sr = self.alloc_reg(RegTy::MutPtr(slid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, sr, slot_idx, line);
                    self.load_leaf_from_ptr(sr, fld_lid, line)?
                }
            };
            self.emit_ptr_var(Opcode::VariantStoreField, r, sum_ptr, var_idx, fld_idx, line);
        } else {
            let (src_ptr, _, _) = self.expect_ptr(val, line)?;
            self.emit_ptr_var(
                Opcode::VariantStoreField,
                src_ptr,
                sum_ptr,
                var_idx,
                fld_idx,
                line,
            );
        }
        Ok(())
    }

    pub(crate) fn load_leaf_from_ptr(&mut self, ptr: u16, lid: LayoutId, line: u32) -> Result<u16, String> {
        let rt = RegTy::from_leaf_layout(lid, &self.mb.lb.layouts[lid as usize].kind)
            .ok_or_else(|| format!("layout L{lid} is not a leaf type"))?;
        if rt == RegTy::I128Lo {
            let r = self.alloc_i128_pair();
            self.emit_rrr(Opcode::LoadVal, 0, r, ptr, 0, line);
            Ok(r)
        } else {
            let r = self.alloc_reg(rt);
            self.emit_rrr(Opcode::LoadVal, 0, r, ptr, 0, line);
            Ok(r)
        }
    }

    fn extract_variant_field_as_local(
        &mut self,
        sum_ptr: u16,
        var_idx: u16,
        fld_idx: u16,
        fty: &Ty,
        line: u32,
    ) -> Result<LocalVar, String> {
        match self.mb.val_kind_of(fty)? {
            ValKind::Unit => Ok(LocalVar::Unit),
            ValKind::Scalar(rt) => {
                let r = self.alloc_reg(rt);
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(LocalVar::Reg(r))
            }
            ValKind::I128 => {
                let r = self.alloc_i128_pair();
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(LocalVar::I128(r))
            }
            ValKind::Agg(fld_lid) => {
                // R3-M01：在 Hotfix 中对含冷态/状态机嵌套字段走只读 ConstPtr 投影，绝不分配冷态槽
                let fld_has_state = self.mb.lb.layouts[fld_lid as usize].contains_state_or_sm();
                if self.module_kind == ModuleKind::Hotfix && fld_has_state {
                    let sum_lid = self.reg_types[sum_ptr as usize]
                        .ptr_layout()
                        .ok_or_else(|| "sum base is not a ptr".to_string())?;
                    let csum = self.ensure_const_ptr(sum_ptr, sum_lid, false, line);
                    let dst = self.alloc_reg(RegTy::ConstPtr(fld_lid));
                    self.emit_ptr_var(Opcode::VariantLoadField, dst, csum, var_idx, fld_idx, line);
                    Ok(LocalVar::ConstPtr {
                        reg: dst,
                        lid: fld_lid,
                    })
                } else {
                    let slot_idx = self.alloc_frame_slot(fld_lid);
                    let dst = self.alloc_reg(RegTy::MutPtr(fld_lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, dst, slot_idx, line);
                    self.emit_ptr_var(Opcode::VariantLoadField, dst, sum_ptr, var_idx, fld_idx, line);
                    Ok(LocalVar::Slot {
                        slot_idx,
                        lid: fld_lid,
                    })
                }
            }
        }
    }

    fn emit_return_val(&mut self, val: MirVal, line: u32) -> Result<(), String> {
        let h_depth = self.active_handler_effects.len();
        if self.has_ensures {
            match (self.ret_carrier, val) {
                (RetCarrier::Unit, _) => {}
                (RetCarrier::Reg(dst), MirVal::Reg(src)) => {
                    if dst != src {
                        self.emit_rrr(Opcode::Mov, 0, dst, src, 0, line);
                    }
                }
                (RetCarrier::I128(dst), MirVal::I128(src)) => {
                    if dst != src {
                        self.emit_rrr(Opcode::MovI128, 0, dst, src, 0, line);
                    }
                }
                (RetCarrier::Sret(lid), v) => {
                    self.copy_val_to_mem(0, lid, v, line)?;
                }
                _ => return Err("return carrier type mismatch".to_string()),
            }
            for _ in 0..h_depth {
                self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
            }
            let jmp_pc = self.cur_pc();
            self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
            self.epilogue_patches.push(jmp_pc);
            self.terminated = true;
            return Ok(());
        }

        if self.has_sret {
            self.copy_val_to_mem(0, self.sret_layout_id, val, line)?;
            for _ in 0..h_depth {
                self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
            }
            self.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
        } else {
            for _ in 0..h_depth {
                self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
            }
            match self.ret_reg_ty {
                RegTy::Void => self.emit_ri(Opcode::RetVoid, 0, 0, 0, line),
                RegTy::I128Lo => {
                    let r = self.expect_i128(val)?;
                    self.emit_rrr(Opcode::RetI128, 0, 0, r, 0, line);
                }
                _ => {
                    let r = self.expect_reg(val)?;
                    self.emit_rrr(Opcode::Ret, 0, 0, r, 0, line);
                }
            }
        }
        self.terminated = true;
        Ok(())
    }

    pub(crate) fn emit_real_ret(&mut self, line: u32) {
        match self.ret_carrier {
            RetCarrier::Unit | RetCarrier::Sret(_) => {
                self.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            RetCarrier::Reg(r) => {
                self.emit_rrr(Opcode::Ret, 0, 0, r, 0, line);
            }
            RetCarrier::I128(r) => {
                self.emit_rrr(Opcode::RetI128, 0, 0, r, 0, line);
            }
        }
        self.terminated = true;
    }

    // ==================== 语句降级 ====================

    pub(crate) fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Let {
                name, value, span, ..
            } => {
                let line = span.line as u32;
                let vty = self
                    .mb
                    .info
                    .expr_tys
                    .get(&value.id)
                    .cloned()
                    .unwrap_or(Ty::Unit);
                if vty == Ty::Never {
                    let _ = self.lower_expr_val(value)?;
                    return Ok(());
                }
                match self.mb.val_kind_of(&vty)? {
                    ValKind::Unit => {
                        let _ = self.lower_expr_val(value)?;
                        if let Some(n) = name {
                            self.define_var(n, LocalVar::Unit);
                        }
                    }
                    ValKind::Scalar(rt) => {
                        let v = self.lower_expr_val(value)?;
                        if self.terminated {
                            return Ok(());
                        }
                        if let Some(n) = name {
                            let src = self.expect_reg(v)?;
                            let dst = self.alloc_reg(rt);
                            self.emit_rrr(Opcode::Mov, 0, dst, src, 0, line);
                            self.define_var(n, LocalVar::Reg(dst));
                        }
                    }
                    ValKind::I128 => {
                        let v = self.lower_expr_val(value)?;
                        if self.terminated {
                            return Ok(());
                        }
                        if let Some(n) = name {
                            let src = self.expect_i128(v)?;
                            let dst = self.alloc_i128_pair();
                            self.emit_rrr(Opcode::MovI128, 0, dst, src, 0, line);
                            self.define_var(n, LocalVar::I128(dst));
                        }
                    }
                    ValKind::Agg(lid) => {
                        if let Some(n) = name {
                            let sidx = self.alloc_frame_slot(lid);
                            let _ = self.lower_expr_into(
                                value,
                                Some(SlotTarget::Local { slot_idx: sidx, lid }),
                            )?;
                            if !self.terminated {
                                self.define_var(n, LocalVar::Slot { slot_idx: sidx, lid });
                            }
                        } else {
                            let _ = self.lower_expr_val(value)?;
                        }
                    }
                }
                Ok(())
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => {
                let line = span.line as u32;
                if self.is_async() {
                    // 异步函数延迟左值指针物化：先求值路径中的数组下标与右值，待全部 await 完成后再物化目标地址写入（闭环 Critical-02）。
                    if let ExprKind::Ident(ref n) = target.kind {
                        let lv = self
                            .lookup_var(n)
                            .ok_or_else(|| format!("unbound local var '{n}'"))?;
                        let rhs = self.lower_expr_val(value)?;
                        if self.terminated {
                            return Ok(());
                        }
                        match lv {
                            LocalVar::Unit => {}
                            LocalVar::Reg(reg) => {
                                let sr = self.expect_reg(rhs)?;
                                self.emit_rrr(Opcode::Mov, 0, reg, sr, 0, line);
                            }
                            LocalVar::I128(reg) => {
                                let sr = self.expect_i128(rhs)?;
                                self.emit_rrr(Opcode::MovI128, 0, reg, sr, 0, line);
                            }
                            LocalVar::Slot { slot_idx, lid } => {
                                let dp = self.alloc_reg(RegTy::MutPtr(lid));
                                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, slot_idx, line);
                                self.copy_val_to_mem(dp, lid, rhs, line)?;
                            }
                            LocalVar::ConstPtr { .. } => {
                                return Err("cannot assign to immutable ConstPtr".to_string());
                            }
                            LocalVar::MutPtr { reg, lid } => {
                                self.copy_val_to_mem(reg, lid, rhs, line)?;
                            }
                        }
                        return Ok(());
                    }
                    let dplace = self.lower_deferred_place(target)?;
                    if self.terminated {
                        return Ok(());
                    }
                    let rhs = self.lower_expr_val(value)?;
                    if self.terminated {
                        return Ok(());
                    }
                    let (ptr, lid, _) = self.materialize_deferred_place(&dplace, true, line)?;
                    self.copy_val_to_mem(ptr, lid, rhs, line)?;
                    return Ok(());
                }
                // 同步函数路径：先定位左值地址（包括数组下标），再独立求值右值到临时载体，最后安全写入
                let loc = self.lower_place(target, true)?;
                if self.terminated {
                    return Ok(());
                }
                let rhs = self.lower_expr_val(value)?;
                if self.terminated {
                    return Ok(());
                }
                match loc {
                    PlaceLoc::VarUnit => {}
                    PlaceLoc::VarReg { reg, is_i128 } => {
                        if is_i128 {
                            let sr = self.expect_i128(rhs)?;
                            self.emit_rrr(Opcode::MovI128, 0, reg, sr, 0, line);
                        } else {
                            let sr = self.expect_reg(rhs)?;
                            self.emit_rrr(Opcode::Mov, 0, reg, sr, 0, line);
                        }
                    }
                    PlaceLoc::VarSlot { slot_idx, lid } => {
                        let dp = self.alloc_reg(RegTy::MutPtr(lid));
                        self.emit_ri(Opcode::FrameSlotPtr, 0, dp, slot_idx, line);
                        self.copy_val_to_mem(dp, lid, rhs, line)?;
                    }
                    PlaceLoc::MemPtr { ptr, lid, .. } => {
                        self.copy_val_to_mem(ptr, lid, rhs, line)?;
                    }
                    PlaceLoc::ProductField {
                        base_ptr,
                        off,
                        field_lid,
                        ..
                    } => {
                        self.store_product_field(base_ptr, off, field_lid, rhs, line)?;
                    }
                }
                Ok(())
            }
            Stmt::If(node) => {
                let _ = self.lower_if(node, None, None)?;
                Ok(())
            }
            Stmt::Match {
                id,
                scrutinee,
                arms,
                ..
            } => {
                let _ = self.lower_match(*id, scrutinee, arms, None, None)?;
                Ok(())
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                span,
            } => self.lower_for_range(var.as_deref(), start, end, *inclusive, body, span.line as u32),
            Stmt::ForIter {
                var,
                iter,
                body,
                span,
            } => self.lower_for_iter(var.as_deref(), iter, body, span.line as u32),
            Stmt::Break { span } => {
                let line = span.line as u32;
                let pops = self
                    .loop_stack
                    .last()
                    .map(|lp| self.active_handler_effects.len().saturating_sub(lp.entry_handler_depth))
                    .unwrap_or(0);
                for _ in 0..pops {
                    self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
                }
                let jmp_pc = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                if let Some(lp) = self.loop_stack.last_mut() {
                    lp.break_patches.push(jmp_pc);
                }
                self.terminated = true;
                Ok(())
            }
            Stmt::Continue { span } => {
                let line = span.line as u32;
                let pops = self
                    .loop_stack
                    .last()
                    .map(|lp| self.active_handler_effects.len().saturating_sub(lp.entry_handler_depth))
                    .unwrap_or(0);
                for _ in 0..pops {
                    self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
                }
                let jmp_pc = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                if let Some(lp) = self.loop_stack.last_mut() {
                    lp.continue_patches.push(jmp_pc);
                }
                self.terminated = true;
                Ok(())
            }
            Stmt::Return { value, span } => {
                let line = span.line as u32;
                if self.has_sret && !self.has_ensures {
                    // 无 ensures 时聚合返回直接求值入独立临时槽再写入 r0（防 sret 别名参数），若无别名也可直接写
                    let v = self.lower_expr_val(value)?;
                    if !self.terminated {
                        self.emit_return_val(v, line)?;
                    }
                } else {
                    let v = self.lower_expr_val(value)?;
                    if !self.terminated {
                        self.emit_return_val(v, line)?;
                    }
                }
                Ok(())
            }
            Stmt::Expr { value, .. } => {
                let _ = self.lower_expr_val(value)?;
                Ok(())
            }
        }
    }

    // ==================== 循环降级（满界零溢出 + 超指令融合） ====================

    fn lower_for_range(
        &mut self,
        var: Option<&str>,
        start: &Expr,
        end: &Expr,
        inclusive: bool,
        body: &Block,
        line: u32,
    ) -> Result<(), String> {
        let idx_ty = self
            .mb
            .info
            .expr_tys
            .get(&start.id)
            .cloned()
            .unwrap_or_else(Ty::i64);
        let w = match idx_ty.strip_refinement() {
            Ty::Int { width, .. } => width,
            _ => IntWidth::I64,
        };
        let sv = self.lower_expr_val(start)?;
        if self.terminated {
            return Ok(());
        }
        let ev = self.lower_expr_val(end)?;
        if self.terminated {
            return Ok(());
        }

        // 将 start 和 end 拷贝到专属循环寄存器（确保只求值一次且不篡改外层变量）
        let (idx_val, end_val) = if w == IntWidth::I128 {
            let ir = self.alloc_i128_pair();
            let er = self.alloc_i128_pair();
            let s0 = self.expect_i128(sv)?;
            let e0 = self.expect_i128(ev)?;
            self.emit_rrr(Opcode::MovI128, 0, ir, s0, 0, line);
            self.emit_rrr(Opcode::MovI128, 0, er, e0, 0, line);
            (MirVal::I128(ir), MirVal::I128(er))
        } else {
            let rt = RegTy::from_int_width(w);
            let ir = self.alloc_reg(rt);
            let er = self.alloc_reg(rt);
            let s0 = self.expect_reg(sv)?;
            let e0 = self.expect_reg(ev)?;
            self.emit_rrr(Opcode::Mov, 0, ir, s0, 0, line);
            self.emit_rrr(Opcode::Mov, 0, er, e0, 0, line);
            (MirVal::Reg(ir), MirVal::Reg(er))
        };

        // 入口空区间判断：排他 `start >= end` 跳出；包含 `start > end` 跳出
        let entry_exit_patch = match (w, inclusive) {
            (IntWidth::I64, false) => {
                let p = self.cur_pc();
                self.emit_br(
                    Opcode::JmpIfGeI64,
                    0,
                    self.expect_reg(idx_val)?,
                    self.expect_reg(end_val)?,
                    line,
                );
                p
            }
            (IntWidth::I64, true) => {
                let p = self.cur_pc();
                self.emit_br(
                    Opcode::JmpIfGtI64,
                    0,
                    self.expect_reg(idx_val)?,
                    self.expect_reg(end_val)?,
                    line,
                );
                p
            }
            (IntWidth::U64, false) => {
                let p = self.cur_pc();
                self.emit_br(
                    Opcode::JmpIfGeU64,
                    0,
                    self.expect_reg(idx_val)?,
                    self.expect_reg(end_val)?,
                    line,
                );
                p
            }
            (IntWidth::U64, true) => {
                let p = self.cur_pc();
                self.emit_br(
                    Opcode::JmpIfGtU64,
                    0,
                    self.expect_reg(idx_val)?,
                    self.expect_reg(end_val)?,
                    line,
                );
                p
            }
            _ => {
                let cond_op = if inclusive { CmpCond::Gt } else { CmpCond::Ge };
                let c = self.emit_int_cmp(w, cond_op, idx_val, end_val, line)?;
                let p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, c, 0, line);
                p
            }
        };

        let body_pc = self.cur_pc();
        self.loop_stack.push(LoopCtx {
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            entry_handler_depth: self.active_handler_effects.len(),
        });
        self.push_scope();
        if let Some(vn) = var {
            let lv = match idx_val {
                MirVal::I128(r) => LocalVar::I128(r),
                MirVal::Reg(r) => LocalVar::Reg(r),
                _ => LocalVar::Unit,
            };
            self.define_var(vn, lv);
        }
        for s in &body.stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(s)?;
        }
        self.pop_scope();
        let lctx = self.loop_stack.pop().unwrap();

        let latch_pc = self.cur_pc();
        let has_continues = !lctx.continue_patches.is_empty();
        for cp in lctx.continue_patches {
            self.patch_jmp(cp, latch_pc);
        }
        let body_reaches_latch = !self.terminated || has_continues;
        if body_reaches_latch {
            self.terminated = false;
            if !inclusive && w == IntWidth::I64 {
                // 超指令融合：LoopIncLtI64 直接 +1 并回跳 body_pc
                let ir = self.expect_reg(idx_val)?;
                let er = self.expect_reg(end_val)?;
                let lpc = self.cur_pc();
                self.emit_br(Opcode::LoopIncLtI64, 0, ir, er, line);
                self.patch_br(lpc, body_pc);
            } else if !inclusive && w == IntWidth::U64 {
                let ir = self.expect_reg(idx_val)?;
                let er = self.expect_reg(end_val)?;
                let lpc = self.cur_pc();
                self.emit_br(Opcode::LoopIncLtU64, 0, ir, er, line);
                self.patch_br(lpc, body_pc);
            } else if inclusive {
                // 包含区间满界安全：`if i == end goto exit; i += 1; goto body`
                let eq_c = self.emit_int_cmp(w, CmpCond::Eq, idx_val, end_val, line)?;
                let exit_p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, eq_c, 0, line);
                let one = self.emit_int_const(w, 1, line);
                self.emit_int_add_in_place(w, idx_val, one, line)?;
                let back_p = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back_p, body_pc);
                let after = self.cur_pc();
                self.patch_br(exit_p, after);
            } else {
                // 窄整数与 I128 排他区间：`if i < end { i += 1; if i < end goto body }`
                let one = self.emit_int_const(w, 1, line);
                self.emit_int_add_in_place(w, idx_val, one, line)?;
                let lt_c = self.emit_int_cmp(w, CmpCond::Lt, idx_val, end_val, line)?;
                let back_p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, lt_c, 0, line);
                self.patch_br(back_p, body_pc);
            }
        }

        let exit_pc = self.cur_pc();
        self.patch_br(entry_exit_patch, exit_pc);
        for bp in lctx.break_patches {
            self.patch_jmp(bp, exit_pc);
        }
        self.terminated = false;
        Ok(())
    }

    pub(crate) fn emit_int_add_in_place(
        &mut self,
        w: IntWidth,
        acc: MirVal,
        rhs: MirVal,
        line: u32,
    ) -> Result<(), String> {
        match w {
            IntWidth::I64 => {
                let a = self.expect_reg(acc)?;
                let b = self.expect_reg(rhs)?;
                self.emit_rrr(Opcode::AddI64, 0, a, a, b, line);
            }
            IntWidth::U64 => {
                let a = self.expect_reg(acc)?;
                let b = self.expect_reg(rhs)?;
                self.emit_rrr(Opcode::AddU64, 0, a, a, b, line);
            }
            IntWidth::I128 => {
                let a = self.expect_i128(acc)?;
                let b = self.expect_i128(rhs)?;
                self.emit_rrr(Opcode::I128Bin, ArithOp::Add as u8, a, a, b, line);
            }
            narrow => {
                let a = self.expect_reg(acc)?;
                let b = self.expect_reg(rhs)?;
                let aux = ((ArithOp::Add as u8) << 4) | int_width_to_code(narrow);
                self.emit_rrr(Opcode::IntBinNarrow, aux, a, a, b, line);
            }
        }
        Ok(())
    }

    fn lower_for_iter(
        &mut self,
        var: Option<&str>,
        iter: &Expr,
        body: &Block,
        line: u32,
    ) -> Result<(), String> {
        let ity = self
            .mb
            .info
            .expr_tys
            .get(&iter.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();

        // Step 3B：借用型/拥有型惰性迭代器管道或用户 `impl Iterator` 结构体统一走 `lower_for_iter_pipe`
        if let Ty::Iter(pipe) = &ity {
            return self.lower_for_iter_pipe(var, iter, pipe, body, line);
        }
        let tkey = ity.target_type_key();
        if let Some(im) = self.mb.info.impls.get(&("Iterator".to_string(), tkey)) {
            if let Some(item_ty) = im.assoc_types.get("Item").cloned() {
                let pipe = IterPipeKind::UserOwned {
                    ty: Box::new(ity.clone()),
                    item: Box::new(item_ty),
                };
                return self.lower_for_iter_pipe(var, iter, &pipe, body, line);
            }
        }

        enum IterSource {
            PtrReg(u16),
            FrameSlot { slot_idx: u32, lid: LayoutId },
            HotListHandle { handle_reg: u16, opt_lid: LayoutId },
        }

        let (iter_src, len_reg, elem_ty, is_ringbuf) = match &ity {
            Ty::Array(elem, cap) => {
                let src = if self.is_async() {
                    let v = self.lower_expr_val(iter)?;
                    if self.terminated {
                        return Ok(());
                    }
                    match v {
                        MirVal::Slot { slot_idx, lid } => IterSource::FrameSlot { slot_idx, lid },
                        other => {
                            let (p, lid, _) = self.expect_ptr(other, line)?;
                            let sidx = self.alloc_frame_slot(lid);
                            let dp = self.alloc_reg(RegTy::MutPtr(lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                            let sz = self.mb.lb.layouts[lid as usize].size;
                            self.emit_ptr_off(Opcode::CopyBytes, dp, p, sz, line);
                            IterSource::FrameSlot { slot_idx: sidx, lid }
                        }
                    }
                } else {
                    let ptr = self.lower_expr_as_const_ptr(iter)?;
                    if self.terminated {
                        return Ok(());
                    }
                    IterSource::PtrReg(ptr)
                };
                let lr = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, lr, *cap as u32, line);
                (src, lr, (**elem).clone(), false)
            }
            Ty::Slice(elem) => {
                let sv = self.lower_expr_val(iter)?;
                if self.terminated {
                    return Ok(());
                }
                let sr = self.expect_reg(sv)?;
                let lr = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SliceLen, 0, lr, sr, 0, line);
                (IterSource::PtrReg(sr), lr, (**elem).clone(), false)
            }
            Ty::RingBuf(elem, _) => {
                if self.is_async() {
                    let v = self.lower_expr_val(iter)?;
                    if self.terminated {
                        return Ok(());
                    }
                    let (slot_idx, lid) = match v {
                        MirVal::Slot { slot_idx, lid } => (slot_idx, lid),
                        other => {
                            let (p, lid, _) = self.expect_ptr(other, line)?;
                            let sidx = self.alloc_frame_slot(lid);
                            let dp = self.alloc_reg(RegTy::MutPtr(lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                            let sz = self.mb.lb.layouts[lid as usize].size;
                            self.emit_ptr_off(Opcode::CopyBytes, dp, p, sz, line);
                            (sidx, lid)
                        }
                    };
                    let tmp_p = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, tmp_p, slot_idx, line);
                    let cp = self.ensure_const_ptr(tmp_p, lid, true, line);
                    let lr = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::RingBufLen, 0, lr, cp, 0, line);
                    (
                        IterSource::FrameSlot { slot_idx, lid },
                        lr,
                        (**elem).clone(),
                        true,
                    )
                } else {
                    let ptr = self.lower_expr_as_const_ptr(iter)?;
                    if self.terminated {
                        return Ok(());
                    }
                    let lr = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::RingBufLen, 0, lr, ptr, 0, line);
                    (IterSource::PtrReg(ptr), lr, (**elem).clone(), true)
                }
            }
            Ty::HotList(elem) => {
                let hv = self.lower_expr_val(iter)?;
                if self.terminated {
                    return Ok(());
                }
                let hr = self.expect_reg(hv)?;
                let lr = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, lr, hr, 0, line);
                let opt_ty = Ty::Option(Box::new((**elem).clone()));
                let opt_lid = self.mb.lb.intern_ty(&opt_ty)?;
                (
                    IterSource::HotListHandle {
                        handle_reg: hr,
                        opt_lid,
                    },
                    lr,
                    (**elem).clone(),
                    false,
                )
            }
            other => return Err(format!("unsupported ForIter iterable type {other}")),
        };

        let idx_r = self.alloc_reg(RegTy::U64);
        self.emit_ri(Opcode::ConstU32Zero, 0, idx_r, 0, line);
        let entry_exit = self.cur_pc();
        self.emit_br(Opcode::JmpIfGeU64, 0, idx_r, len_r_fix(len_reg), line);

        let body_pc = self.cur_pc();
        self.loop_stack.push(LoopCtx {
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            entry_handler_depth: self.active_handler_effects.len(),
        });
        self.push_scope();
        if let Some(vn) = var {
            let lv = match iter_src {
                IterSource::HotListHandle {
                    handle_reg,
                    opt_lid,
                } => {
                    let sidx = self.alloc_frame_slot(opt_lid);
                    let opt_p = self.alloc_reg(RegTy::MutPtr(opt_lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, opt_p, sidx, line);
                    self.emit_rrr(
                        Opcode::HotListOp,
                        HotListOp::Get as u8,
                        opt_p,
                        handle_reg,
                        idx_r,
                        line,
                    );
                    let tag = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::ReadTag, 0, tag, opt_p, 0, line);
                    let zero = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, zero, 0, line);
                    let some_br = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, zero, line);
                    let none_jmp = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                    self.loop_stack
                        .last_mut()
                        .unwrap()
                        .break_patches
                        .push(none_jmp);
                    let some_pc = self.cur_pc();
                    self.patch_br(some_br, some_pc);
                    self.extract_variant_field_as_local(opt_p, 1, 0, &elem_ty, line)?
                }
                IterSource::PtrReg(r) => {
                    let elid = self.mb.lb.intern_ty(&elem_ty)?;
                    let ep = self.alloc_reg(RegTy::ConstPtr(elid));
                    if is_ringbuf {
                        self.emit_rrr(Opcode::RingBufElemConstPtr, 0, ep, r, idx_r, line);
                    } else {
                        self.emit_rrr(Opcode::ElemConstPtr, 0, ep, r, idx_r, line);
                    }
                    match self.mb.val_kind_of(&elem_ty)? {
                        ValKind::Unit => LocalVar::Unit,
                        ValKind::Scalar(_) => {
                            LocalVar::Reg(self.load_leaf_from_ptr(ep, elid, line)?)
                        }
                        ValKind::I128 => {
                            LocalVar::I128(self.load_leaf_from_ptr(ep, elid, line)?)
                        }
                        ValKind::Agg(lid) => {
                            if matches!(ity, Ty::Slice(_)) {
                                // Slice<T> 在简律中严格只读且循环变量不可变，直接零拷贝绑定只读元素指针
                                LocalVar::ConstPtr { reg: ep, lid }
                            } else {
                                let sidx = self.alloc_frame_slot(lid);
                                let dp = self.alloc_reg(RegTy::MutPtr(lid));
                                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                                let sz = self.mb.lb.layouts[lid as usize].size;
                                self.emit_ptr_off(Opcode::CopyBytes, dp, ep, sz, line);
                                LocalVar::Slot { slot_idx: sidx, lid }
                            }
                        }
                    }
                }
                IterSource::FrameSlot { slot_idx, lid } => {
                    let mp = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, mp, slot_idx, line);
                    let container_reg = self.ensure_const_ptr(mp, lid, true, line);
                    let elid = self.mb.lb.intern_ty(&elem_ty)?;
                    let ep = self.alloc_reg(RegTy::ConstPtr(elid));
                    if is_ringbuf {
                        self.emit_rrr(
                            Opcode::RingBufElemConstPtr,
                            0,
                            ep,
                            container_reg,
                            idx_r,
                            line,
                        );
                    } else {
                        self.emit_rrr(Opcode::ElemConstPtr, 0, ep, container_reg, idx_r, line);
                    }
                    match self.mb.val_kind_of(&elem_ty)? {
                        ValKind::Unit => LocalVar::Unit,
                        ValKind::Scalar(_) => {
                            LocalVar::Reg(self.load_leaf_from_ptr(ep, elid, line)?)
                        }
                        ValKind::I128 => {
                            LocalVar::I128(self.load_leaf_from_ptr(ep, elid, line)?)
                        }
                        ValKind::Agg(lid) => {
                            let sidx = self.alloc_frame_slot(lid);
                            let dp = self.alloc_reg(RegTy::MutPtr(lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                            let sz = self.mb.lb.layouts[lid as usize].size;
                            self.emit_ptr_off(Opcode::CopyBytes, dp, ep, sz, line);
                            LocalVar::Slot { slot_idx: sidx, lid }
                        }
                    }
                }
            };
            self.define_var(vn, lv);
        }

        for s in &body.stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(s)?;
        }
        self.pop_scope();
        let lctx = self.loop_stack.pop().unwrap();

        let latch_pc = self.cur_pc();
        let has_continues = !lctx.continue_patches.is_empty();
        for cp in lctx.continue_patches {
            self.patch_jmp(cp, latch_pc);
        }
        if !self.terminated || has_continues {
            self.terminated = false;
            let lpc = self.cur_pc();
            self.emit_br(Opcode::LoopIncLtU64, 0, idx_r, len_reg, line);
            self.patch_br(lpc, body_pc);
        }

        let exit_pc = self.cur_pc();
        self.patch_br(entry_exit, exit_pc);
        for bp in lctx.break_patches {
            self.patch_jmp(bp, exit_pc);
        }
        self.terminated = false;
        Ok(())
    }

    // ==================== Place（左值与借用地址）降级 ====================

    fn mir_val_to_temp_place(
        &mut self,
        mv: MirVal,
        ety: &Ty,
        line: u32,
    ) -> Result<PlaceLoc, String> {
        match mv {
            MirVal::Unit => Ok(PlaceLoc::VarUnit),
            MirVal::Reg(r) => Ok(PlaceLoc::VarReg {
                reg: r,
                is_i128: false,
            }),
            MirVal::I128(r) => Ok(PlaceLoc::VarReg {
                reg: r,
                is_i128: true,
            }),
            MirVal::Ptr { reg, lid, is_mut } => Ok(PlaceLoc::MemPtr {
                ptr: reg,
                lid,
                is_mut,
            }),
            other => {
                let lid = self.mb.lb.intern_ty(ety)?;
                let slot_idx = self.alloc_frame_slot(lid);
                let ptr = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, ptr, slot_idx, line);
                self.copy_val_to_mem(ptr, lid, other, line)?;
                Ok(PlaceLoc::VarSlot { slot_idx, lid })
            }
        }
    }

    pub(crate) fn lower_place(&mut self, expr: &Expr, require_mut: bool) -> Result<PlaceLoc, String> {
        let line = expr.span.line as u32;
        if let Some(ResolvedPathTarget::ConstRef(const_key)) =
            self.mb.info.resolved_paths.get(&expr.id).cloned()
        {
            let ety = self
                .mb
                .info
                .expr_tys
                .get(&expr.id)
                .cloned()
                .unwrap_or(Ty::Unit);
            let mv = self.lower_const_ref(&const_key, &ety, None, line)?;
            return self.mir_val_to_temp_place(mv, &ety, line);
        }
        match &expr.kind {
            ExprKind::Ident(n) => {
                let lv = self
                    .lookup_var(n)
                    .ok_or_else(|| format!("unbound local var '{n}'"))?;
                match lv {
                    LocalVar::Unit => Ok(PlaceLoc::VarUnit),
                    LocalVar::Reg(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: false,
                    }),
                    LocalVar::I128(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: true,
                    }),
                    LocalVar::Slot { slot_idx, lid } => Ok(PlaceLoc::VarSlot { slot_idx, lid }),
                    LocalVar::ConstPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: true,
                    }),
                }
            }
            ExprKind::SelfVal => {
                let lv = self
                    .lookup_var("self")
                    .ok_or_else(|| "unbound receiver 'self'".to_string())?;
                match lv {
                    LocalVar::Unit => Ok(PlaceLoc::VarUnit),
                    LocalVar::Reg(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: false,
                    }),
                    LocalVar::I128(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: true,
                    }),
                    LocalVar::Slot { slot_idx, lid } => Ok(PlaceLoc::VarSlot { slot_idx, lid }),
                    LocalVar::ConstPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: true,
                    }),
                }
            }
            ExprKind::StateField { field } => {
                let lv = self
                    .sm_state_vars
                    .get(field)
                    .cloned()
                    .ok_or_else(|| format!("unbound state field 'state.{field}'"))?;
                match lv {
                    LocalVar::Unit => Ok(PlaceLoc::VarUnit),
                    LocalVar::Reg(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: false,
                    }),
                    LocalVar::I128(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: true,
                    }),
                    LocalVar::Slot { slot_idx, lid } => Ok(PlaceLoc::VarSlot { slot_idx, lid }),
                    LocalVar::ConstPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: true,
                    }),
                }
            }
            ExprKind::EventField { field } => {
                let lv = self
                    .sm_event_vars
                    .get(field)
                    .cloned()
                    .ok_or_else(|| format!("unbound event field 'event.{field}'"))?;
                match lv {
                    LocalVar::Unit => Ok(PlaceLoc::VarUnit),
                    LocalVar::Reg(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: false,
                    }),
                    LocalVar::I128(r) => Ok(PlaceLoc::VarReg {
                        reg: r,
                        is_i128: true,
                    }),
                    LocalVar::Slot { slot_idx, lid } => Ok(PlaceLoc::VarSlot { slot_idx, lid }),
                    LocalVar::ConstPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(PlaceLoc::MemPtr {
                        ptr: reg,
                        lid,
                        is_mut: true,
                    }),
                }
            }
            ExprKind::FieldAccess { base, field } => {
                let (base_ptr, base_lid, base_mut) = self.lower_base_ptr(base, require_mut)?;
                if self.terminated {
                    return Ok(PlaceLoc::VarUnit);
                }
                let (foff, flid) = self.mb.lb.layouts[base_lid as usize]
                    .product_fields()
                    .and_then(|fs| fs.iter().find(|f| f.name == *field))
                    .map(|f| (f.offset, f.layout_id))
                    .ok_or_else(|| format!("layout L{base_lid} missing field '{field}'"))?;
                Ok(PlaceLoc::ProductField {
                    base_ptr,
                    off: foff,
                    field_lid: flid,
                    is_mut: base_mut && require_mut,
                })
            }
            ExprKind::Index { base, index } => {
                let base_ty = self
                    .mb
                    .info
                    .expr_tys
                    .get(&base.id)
                    .cloned()
                    .unwrap_or(Ty::Unit)
                    .strip_refinement();
                if self.is_async() {
                    if let Ty::Array(elem, _) = &base_ty {
                        let dbase = self.lower_deferred_place(base)?;
                        if self.terminated {
                            return Ok(PlaceLoc::VarUnit);
                        }
                        let iv = self.lower_expr_val(index)?;
                        if self.terminated {
                            return Ok(PlaceLoc::VarUnit);
                        }
                        let ir = self.expect_reg(iv)?;
                        let (base_reg, _, can_mut) =
                            self.materialize_deferred_place(&dbase, require_mut, line)?;
                        let elid = self.mb.lb.intern_ty(elem)?;
                        let want_mut = require_mut && can_mut;
                        let ep = if want_mut {
                            let r = self.alloc_reg(RegTy::MutPtr(elid));
                            self.emit_rrr(Opcode::ElemMutPtr, 0, r, base_reg, ir, line);
                            r
                        } else {
                            let r = self.alloc_reg(RegTy::ConstPtr(elid));
                            self.emit_rrr(Opcode::ElemConstPtr, 0, r, base_reg, ir, line);
                            r
                        };
                        return Ok(PlaceLoc::MemPtr {
                            ptr: ep,
                            lid: elid,
                            is_mut: want_mut,
                        });
                    }
                }
                let (base_reg, elem_lid, can_mut) = match &base_ty {
                    Ty::Slice(elem) => {
                        let sv = self.lower_expr_val(base)?;
                        if self.terminated {
                            return Ok(PlaceLoc::VarUnit);
                        }
                        let elid = self.mb.lb.intern_ty(elem)?;
                        (self.expect_reg(sv)?, elid, false)
                    }
                    Ty::Array(elem, _) => {
                        let (bp, _, bmut) = self.lower_base_ptr(base, require_mut)?;
                        if self.terminated {
                            return Ok(PlaceLoc::VarUnit);
                        }
                        let elid = self.mb.lb.intern_ty(elem)?;
                        (bp, elid, bmut)
                    }
                    other => return Err(format!("non-indexable type {other}")),
                };
                let iv = self.lower_expr_val(index)?;
                if self.terminated {
                    return Ok(PlaceLoc::VarUnit);
                }
                let ir = self.expect_reg(iv)?;
                let want_mut = require_mut && can_mut;
                let ep = if want_mut {
                    let r = self.alloc_reg(RegTy::MutPtr(elem_lid));
                    self.emit_rrr(Opcode::ElemMutPtr, 0, r, base_reg, ir, line);
                    r
                } else {
                    let r = self.alloc_reg(RegTy::ConstPtr(elem_lid));
                    self.emit_rrr(Opcode::ElemConstPtr, 0, r, base_reg, ir, line);
                    r
                };
                Ok(PlaceLoc::MemPtr {
                    ptr: ep,
                    lid: elem_lid,
                    is_mut: want_mut,
                })
            }
            _ => {
                // 非左值聚合表达式：先求值到临时槽再提供地址
                let v = self.lower_expr_val(expr)?;
                if self.terminated {
                    return Ok(PlaceLoc::VarUnit);
                }
                let (ptr, lid, is_mut) = self.expect_ptr(v, line)?;
                Ok(PlaceLoc::MemPtr { ptr, lid, is_mut })
            }
        }
    }

    /// 延迟左值/接收者地址降级：仅预先求值路径上的数组下标（允许含 `await`）或右值到纯 `Slot`，绝不发射任何指针寄存器。
    fn lower_deferred_place(&mut self, expr: &Expr) -> Result<DeferredPlace, String> {
        let line = expr.span.line as u32;
        let ety = self
            .mb
            .info
            .expr_tys
            .get(&expr.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        if let Ty::StateView(skey) = &ety {
            let v = self.lower_expr_val(expr)?;
            if self.terminated {
                return Ok(DeferredPlace {
                    base: DeferredBase::Slot { slot_idx: 0, lid: 0 },
                    steps: Vec::new(),
                    final_lid: 0,
                    can_mut: false,
                });
            }
            let r = self.expect_reg(v)?;
            let lid = self.mb.lb.intern_ty(&Ty::StateBlock(skey.clone()))?;
            return Ok(DeferredPlace {
                base: DeferredBase::RegPtr {
                    ptr: r,
                    lid,
                    is_mut: false,
                },
                steps: Vec::new(),
                final_lid: lid,
                can_mut: false,
            });
        }
        if let Some(ResolvedPathTarget::ConstRef(const_key)) =
            self.mb.info.resolved_paths.get(&expr.id).cloned()
        {
            let mv = self.lower_const_ref(&const_key, &ety, None, line)?;
            let (ptr, lid, is_mut) = self.expect_ptr(mv, line)?;
            return Ok(DeferredPlace {
                base: DeferredBase::RegPtr { ptr, lid, is_mut },
                steps: Vec::new(),
                final_lid: lid,
                can_mut: false,
            });
        }
        match &expr.kind {
            ExprKind::Ident(n) => {
                let lv = self
                    .lookup_var(n)
                    .ok_or_else(|| format!("unbound local var '{n}'"))?;
                match lv {
                    LocalVar::Slot { slot_idx, lid } => Ok(DeferredPlace {
                        base: DeferredBase::Slot { slot_idx, lid },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: true,
                    }),
                    LocalVar::ConstPtr { reg, lid } => Ok(DeferredPlace {
                        base: DeferredBase::RegPtr {
                            ptr: reg,
                            lid,
                            is_mut: false,
                        },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(DeferredPlace {
                        base: DeferredBase::RegPtr {
                            ptr: reg,
                            lid,
                            is_mut: true,
                        },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: true,
                    }),
                    LocalVar::Reg(r) => {
                        if let Ty::Slice(elem) = ety {
                            let elid = self.mb.lb.intern_ty(&elem)?;
                            Ok(DeferredPlace {
                                base: DeferredBase::SliceReg {
                                    slice_reg: r,
                                    elem_lid: elid,
                                },
                                steps: Vec::new(),
                                final_lid: elid,
                                can_mut: false,
                            })
                        } else {
                            Err("target is not an aggregate memory location".to_string())
                        }
                    }
                    _ => Err("target is not an aggregate memory location".to_string()),
                }
            }
            ExprKind::SelfVal => {
                let lv = self
                    .lookup_var("self")
                    .ok_or_else(|| "unbound receiver 'self'".to_string())?;
                match lv {
                    LocalVar::Slot { slot_idx, lid } => Ok(DeferredPlace {
                        base: DeferredBase::Slot { slot_idx, lid },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: true,
                    }),
                    LocalVar::ConstPtr { reg, lid } => Ok(DeferredPlace {
                        base: DeferredBase::RegPtr {
                            ptr: reg,
                            lid,
                            is_mut: false,
                        },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: false,
                    }),
                    LocalVar::MutPtr { reg, lid } => Ok(DeferredPlace {
                        base: DeferredBase::RegPtr {
                            ptr: reg,
                            lid,
                            is_mut: true,
                        },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: true,
                    }),
                    _ => Err("self is not an aggregate memory location".to_string()),
                }
            }
            ExprKind::FieldAccess { base, field } => {
                let mut dp = self.lower_deferred_place(base)?;
                if self.terminated {
                    return Ok(dp);
                }
                let (foff, flid) = self.mb.lb.layouts[dp.final_lid as usize]
                    .product_fields()
                    .and_then(|fs| fs.iter().find(|f| f.name == *field))
                    .map(|f| (f.offset, f.layout_id))
                    .ok_or_else(|| format!("layout L{} missing field '{field}'", dp.final_lid))?;
                dp.steps.push(DeferredStep::Field {
                    offset: foff,
                    field_lid: flid,
                });
                dp.final_lid = flid;
                Ok(dp)
            }
            ExprKind::Index { base, index } => {
                let base_ty = self
                    .mb
                    .info
                    .expr_tys
                    .get(&base.id)
                    .cloned()
                    .unwrap_or(Ty::Unit)
                    .strip_refinement();
                match &base_ty {
                    Ty::Array(elem, _) => {
                        let mut dp = self.lower_deferred_place(base)?;
                        if self.terminated {
                            return Ok(dp);
                        }
                        let iv = self.lower_expr_val(index)?;
                        if self.terminated {
                            return Ok(dp);
                        }
                        let ir = self.expect_reg(iv)?;
                        let elid = self.mb.lb.intern_ty(elem)?;
                        dp.steps.push(DeferredStep::Index {
                            idx_reg: ir,
                            elem_lid: elid,
                        });
                        dp.final_lid = elid;
                        Ok(dp)
                    }
                    Ty::Slice(elem) => {
                        let sv = self.lower_expr_val(base)?;
                        if self.terminated {
                            return Ok(DeferredPlace {
                                base: DeferredBase::Slot { slot_idx: 0, lid: 0 },
                                steps: Vec::new(),
                                final_lid: 0,
                                can_mut: false,
                            });
                        }
                        let sr = self.expect_reg(sv)?;
                        let iv = self.lower_expr_val(index)?;
                        if self.terminated {
                            return Ok(DeferredPlace {
                                base: DeferredBase::Slot { slot_idx: 0, lid: 0 },
                                steps: Vec::new(),
                                final_lid: 0,
                                can_mut: false,
                            });
                        }
                        let ir = self.expect_reg(iv)?;
                        let elid = self.mb.lb.intern_ty(elem)?;
                        Ok(DeferredPlace {
                            base: DeferredBase::SliceReg {
                                slice_reg: sr,
                                elem_lid: elid,
                            },
                            steps: vec![DeferredStep::Index {
                                idx_reg: ir,
                                elem_lid: elid,
                            }],
                            final_lid: elid,
                            can_mut: false,
                        })
                    }
                    other => Err(format!("non-indexable type {other}")),
                }
            }
            _ => {
                let v = self.lower_expr_val(expr)?;
                if self.terminated {
                    return Ok(DeferredPlace {
                        base: DeferredBase::Slot { slot_idx: 0, lid: 0 },
                        steps: Vec::new(),
                        final_lid: 0,
                        can_mut: false,
                    });
                }
                match v {
                    MirVal::Slot { slot_idx, lid } => Ok(DeferredPlace {
                        base: DeferredBase::Slot { slot_idx, lid },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: true,
                    }),
                    MirVal::Ptr { reg, lid, is_mut } => Ok(DeferredPlace {
                        base: DeferredBase::RegPtr {
                            ptr: reg,
                            lid,
                            is_mut,
                        },
                        steps: Vec::new(),
                        final_lid: lid,
                        can_mut: is_mut,
                    }),
                    other => {
                        let (ptr, lid, is_mut) = self.expect_ptr(other, line)?;
                        Ok(DeferredPlace {
                            base: DeferredBase::RegPtr { ptr, lid, is_mut },
                            steps: Vec::new(),
                            final_lid: lid,
                            can_mut: is_mut,
                        })
                    }
                }
            }
        }
    }

    /// 紧邻读/写指令前原子物化 `DeferredPlace` 为短命指针寄存器（中间零 `await`）。
    fn materialize_deferred_place(
        &mut self,
        dp: &DeferredPlace,
        require_mut: bool,
        line: u32,
    ) -> Result<(u16, LayoutId, bool), String> {
        let want_mut = require_mut && dp.can_mut;
        let (mut cur_ptr, mut cur_lid, mut cur_mut) = match dp.base {
            DeferredBase::Slot { slot_idx, lid } => {
                let r = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, r, slot_idx, line);
                (r, lid, true)
            }
            DeferredBase::RegPtr { ptr, lid, is_mut } => (ptr, lid, is_mut),
            DeferredBase::SliceReg {
                slice_reg,
                elem_lid,
            } => (slice_reg, elem_lid, false),
        };
        for step in &dp.steps {
            match *step {
                DeferredStep::Field { offset, field_lid } => {
                    if want_mut && cur_mut {
                        let r = self.alloc_reg(RegTy::MutPtr(field_lid));
                        self.emit_ptr_off(Opcode::FieldMutPtr, r, cur_ptr, offset, line);
                        cur_ptr = r;
                        cur_lid = field_lid;
                    } else {
                        let r = self.alloc_reg(RegTy::ConstPtr(field_lid));
                        self.emit_ptr_off(Opcode::FieldConstPtr, r, cur_ptr, offset, line);
                        cur_ptr = r;
                        cur_lid = field_lid;
                        cur_mut = false;
                    }
                }
                DeferredStep::Index { idx_reg, elem_lid } => {
                    if want_mut && cur_mut {
                        let r = self.alloc_reg(RegTy::MutPtr(elem_lid));
                        self.emit_rrr(Opcode::ElemMutPtr, 0, r, cur_ptr, idx_reg, line);
                        cur_ptr = r;
                        cur_lid = elem_lid;
                    } else {
                        let r = self.alloc_reg(RegTy::ConstPtr(elem_lid));
                        self.emit_rrr(Opcode::ElemConstPtr, 0, r, cur_ptr, idx_reg, line);
                        cur_ptr = r;
                        cur_lid = elem_lid;
                        cur_mut = false;
                    }
                }
            }
        }
        Ok((cur_ptr, cur_lid, cur_mut))
    }

    fn lower_base_ptr(
        &mut self,
        expr: &Expr,
        require_mut: bool,
    ) -> Result<(u16, LayoutId, bool), String> {
        let line = expr.span.line as u32;
        let ety = self
            .mb
            .info
            .expr_tys
            .get(&expr.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        // StateView<S> 本身即指向 StateBlock 的只读指针寄存器
        if let Ty::StateView(skey) = &ety {
            let v = self.lower_expr_val(expr)?;
            if self.terminated {
                return Ok((0, 0, false));
            }
            let r = self.expect_reg(v)?;
            let lid = self.mb.lb.intern_ty(&Ty::StateBlock(skey.clone()))?;
            return Ok((r, lid, false));
        }
        let loc = self.lower_place(expr, require_mut)?;
        if self.terminated {
            return Ok((0, 0, false));
        }
        self.place_to_ptr(loc, require_mut, line)
    }

    fn place_to_ptr(
        &mut self,
        loc: PlaceLoc,
        require_mut: bool,
        line: u32,
    ) -> Result<(u16, LayoutId, bool), String> {
        match loc {
            PlaceLoc::VarSlot { slot_idx, lid } => {
                let r = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, r, slot_idx, line);
                Ok((r, lid, true))
            }
            PlaceLoc::MemPtr { ptr, lid, is_mut } => Ok((ptr, lid, is_mut)),
            PlaceLoc::ProductField {
                base_ptr,
                off,
                field_lid,
                is_mut,
            } => {
                if require_mut && is_mut {
                    let r = self.alloc_reg(RegTy::MutPtr(field_lid));
                    self.emit_ptr_off(Opcode::FieldMutPtr, r, base_ptr, off, line);
                    Ok((r, field_lid, true))
                } else {
                    let r = self.alloc_reg(RegTy::ConstPtr(field_lid));
                    self.emit_ptr_off(Opcode::FieldConstPtr, r, base_ptr, off, line);
                    Ok((r, field_lid, false))
                }
            }
            _ => Err("target is not an aggregate memory location".to_string()),
        }
    }

    pub(crate) fn lower_expr_as_const_ptr(&mut self, expr: &Expr) -> Result<u16, String> {
        let line = expr.span.line as u32;
        let (ptr, lid, is_mut) = self.lower_base_ptr(expr, false)?;
        if self.terminated {
            return Ok(0);
        }
        Ok(self.ensure_const_ptr(ptr, lid, is_mut, line))
    }

    fn load_product_field(
        &mut self,
        base_ptr: u16,
        off: u32,
        field_lid: LayoutId,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let kind = self.mb.lb.layouts[field_lid as usize].kind.clone();
        if let Some(op) = load_off_opcode_for_kind(&kind) {
            if op == Opcode::LoadI128Off {
                let r = self.alloc_i128_pair();
                self.emit_ptr_off(op, r, base_ptr, off, line);
                return Ok(MirVal::I128(r));
            }
            let rt = RegTy::from_leaf_layout_kind(&kind).unwrap();
            let r = self.alloc_reg(rt);
            self.emit_ptr_off(op, r, base_ptr, off, line);
            return Ok(MirVal::Reg(r));
        }
        if matches!(kind, LayoutKind::Unit) {
            return Ok(MirVal::Unit);
        }
        if matches!(
            kind,
            LayoutKind::HotStrBuf
                | LayoutKind::HotList { .. }
                | LayoutKind::HotMap { .. }
                | LayoutKind::HotSet { .. }
                | LayoutKind::HotJson
        ) {
            let fp = self.alloc_reg(RegTy::ConstPtr(field_lid));
            self.emit_ptr_off(Opcode::FieldConstPtr, fp, base_ptr, off, line);
            let r = self.load_leaf_from_ptr(fp, field_lid, line)?;
            return Ok(MirVal::Reg(r));
        }
        // 聚合字段：若无指定目标槽且在同步函数，派生只读 FieldConstPtr（支撑 Hotfix 零拷贝嵌套状态机）；
        // 在异步函数中统一落入独立局部帧槽返回 MirVal::Slot，杜绝 ConstPtr 跨 await 存活！
        let fp = self.alloc_reg(RegTy::ConstPtr(field_lid));
        self.emit_ptr_off(Opcode::FieldConstPtr, fp, base_ptr, off, line);
        if dst_slot.is_some() || self.is_async() {
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, field_lid, line);
            let sz = self.mb.lb.layouts[field_lid as usize].size;
            self.emit_ptr_off(Opcode::CopyBytes, dp, fp, sz, line);
            Ok(out_val)
        } else {
            Ok(MirVal::Ptr {
                reg: fp,
                lid: field_lid,
                is_mut: false,
            })
        }
    }

    fn store_product_field(
        &mut self,
        base_ptr: u16,
        off: u32,
        field_lid: LayoutId,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        let kind = self.mb.lb.layouts[field_lid as usize].kind.clone();
        if let Some(op) = store_off_opcode_for_kind(&kind) {
            let r = match val {
                MirVal::Reg(r) | MirVal::I128(r) => r,
                _ => return Err("writing product leaf field requires scalar/I128 reg".to_string()),
            };
            self.emit_ptr_off(op, r, base_ptr, off, line);
            return Ok(());
        }
        if matches!(kind, LayoutKind::Unit) {
            return Ok(());
        }
        let fp = self.alloc_reg(RegTy::MutPtr(field_lid));
        self.emit_ptr_off(Opcode::FieldMutPtr, fp, base_ptr, off, line);
        self.copy_val_to_mem(fp, field_lid, val, line)
    }

    // ==================== 表达式降级 ====================

    pub(crate) fn lower_expr_val(&mut self, expr: &Expr) -> Result<MirVal, String> {
        self.lower_expr_into(expr, None)
    }

    /// 降级表达式；当目标为聚合类型且调用方提供无别名 `dst_slot` 时直写目标槽，避免冗余拷贝与预物化指针。
    pub(crate) fn lower_expr_into(
        &mut self,
        expr: &Expr,
        dst_slot: Option<SlotTarget>,
    ) -> Result<MirVal, String> {
        let line = expr.span.line as u32;

        // 1. 优先处理 checker 折叠后的原子常量（完美覆盖 I8::MIN / I64::MIN / I128::MIN / Fixed / Bps）
        if let Some(fc) = self.mb.info.folded_consts.get(&expr.id).cloned() {
            return Ok(match fc {
                FoldedConst::Int(w, v) => self.emit_int_const(w, v, line),
                FoldedConst::Fixed(_, raw) | FoldedConst::Bps(raw) => {
                    self.emit_int_const(IntWidth::I64, raw as i128, line)
                }
            });
        }

        let expr_ty = self
            .mb
            .info
            .expr_tys
            .get(&expr.id)
            .cloned()
            .unwrap_or(Ty::Unit);

        match &expr.kind {
            ExprKind::UnitLit => Ok(MirVal::Unit),
            ExprKind::BoolLit(b) => {
                let r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, r, u32::from(*b), line);
                Ok(MirVal::Reg(r))
            }
            ExprKind::StrLit(s) => {
                let sid = self.mb.intern_str(s);
                let r = self.alloc_reg(RegTy::Str);
                self.emit_ri(Opcode::ConstStr, 0, r, sid, line);
                Ok(MirVal::Reg(r))
            }
            ExprKind::IntLit { raw, .. } => match expr_ty.strip_refinement() {
                Ty::Int { width, .. } => Ok(self.emit_int_const(width, *raw as i128, line)),
                Ty::Fixed { .. } | Ty::Bps { .. } => {
                    Ok(self.emit_int_const(IntWidth::I64, *raw as i128, line))
                }
                _ => Ok(self.emit_int_const(IntWidth::I64, *raw as i128, line)),
            },
            ExprKind::DecLit {
                int_part,
                frac_part,
                ..
            } => {
                let scale = match expr_ty.strip_refinement() {
                    Ty::Fixed { scale, .. } => scale,
                    _ => 8,
                };
                let raw = parse_fixed_scaled_i64(false, int_part, frac_part, scale)
                    .map_err(|_| "failed to parse fixed-point literal".to_string())?;
                Ok(self.emit_int_const(IntWidth::I64, raw as i128, line))
            }
            ExprKind::Ident(_) => {
                if let Some(ResolvedPathTarget::ConstRef(const_key)) =
                    self.mb.info.resolved_paths.get(&expr.id).cloned()
                {
                    return self.lower_const_ref(&const_key, &expr_ty, dst_slot, line);
                }
                let loc = self.lower_place(expr, false)?;
                self.load_from_place(loc, dst_slot, line)
            }
            ExprKind::SelfVal
            | ExprKind::StateField { .. }
            | ExprKind::EventField { .. } => {
                let loc = self.lower_place(expr, false)?;
                self.load_from_place(loc, dst_slot, line)
            }
            ExprKind::FieldAccess { base, field } => {
                let (bp, blid, _) = self.lower_base_ptr(base, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (foff, flid) = self.mb.lb.layouts[blid as usize]
                    .product_fields()
                    .and_then(|fs| fs.iter().find(|f| f.name == *field))
                    .map(|f| (f.offset, f.layout_id))
                    .ok_or_else(|| format!("field '{field}' not found in L{blid}"))?;
                self.load_product_field(bp, foff, flid, dst_slot, line)
            }
            ExprKind::Index { .. } => {
                let loc = self.lower_place(expr, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                self.load_from_place(loc, dst_slot, line)
            }
            ExprKind::Try { expr: inner } => self.lower_try(inner, &expr_ty, dst_slot, line),
            ExprKind::Unary { op, expr: inner } => self.lower_unary(*op, inner, line),
            ExprKind::Binary { op, left, right } => self.lower_binary(*op, left, right, line),
            ExprKind::FnCall { callee, args, .. } => {
                let fn_key = match self.mb.info.resolved_paths.get(&expr.id) {
                    Some(ResolvedPathTarget::FnCall(k) | ResolvedPathTarget::MonoFnCall(k)) => {
                        k.clone()
                    }
                    _ => format!("{}{callee}", self.key_prefix),
                };
                let resolved_key = if self.mb.fn_sigs.contains_key(&fn_key) {
                    fn_key
                } else {
                    callee.clone()
                };
                self.lower_fn_call_by_key(&resolved_key, args, false, dst_slot, line)
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.lower_method_call(expr.id, receiver, method, args, &expr_ty, false, dst_slot, line),
            ExprKind::PathValue { path, .. } => self.lower_path_value(expr.id, path, &expr_ty, dst_slot, line),
            ExprKind::PathCall { path, args, .. } => {
                self.lower_path_call(expr.id, path, args, &expr_ty, false, dst_slot, line)
            }
            ExprKind::PathStruct { path, fields, .. } => {
                self.lower_path_struct(expr.id, path, fields, &expr_ty, dst_slot, line)
            }
            ExprKind::StructLit { name, fields } => {
                self.lower_struct_lit(expr.id, name, fields, &expr_ty, dst_slot, line)
            }
            ExprKind::ArrayLit { elems } => self.lower_array_lit(elems, &expr_ty, dst_slot, line),
            ExprKind::ArrayRepeat { init, count } => {
                let n = match count {
                    ConstCap::Lit(n, _) => *n as u32,
                    ConstCap::Path(..) => *self
                        .mb
                        .info
                        .resolved_const_caps
                        .get(&expr.id)
                        .ok_or_else(|| "unresolved const capacity in array repeat".to_string())?
                        as u32,
                };
                self.lower_array_repeat(init, n, &expr_ty, dst_slot, line)
            }
            ExprKind::If(node) => self.lower_if(node, Some(&expr_ty), dst_slot),
            ExprKind::Match { scrutinee, arms } => {
                self.lower_match(expr.id, scrutinee, arms, Some(&expr_ty), dst_slot)
            }
            ExprKind::Block(blk) => self.lower_block(blk, dst_slot),
            ExprKind::Await { call } => self.lower_await(call, &expr_ty, dst_slot, line),
            ExprKind::With(w) => self.lower_with(expr.id, w, dst_slot, line),
            ExprKind::Format { args } => self.lower_format_expr(expr.id, args, line),
            ExprKind::EmbedBytes { .. } => {
                let bytes = self
                    .mb
                    .info
                    .embedded_bytes
                    .get(&expr.id)
                    .cloned()
                    .ok_or_else(|| format!("missing embedded_bytes payload for expr #{}", expr.id))?;
                self.lower_raw_u8_array(&bytes, &expr_ty, dst_slot, line)
            }
            ExprKind::EmbedStr { .. } => {
                let s = self
                    .mb
                    .info
                    .embedded_strs
                    .get(&expr.id)
                    .cloned()
                    .ok_or_else(|| format!("missing embedded_str payload for expr #{}", expr.id))?;
                let sid = self.mb.intern_str(&s);
                let r = self.alloc_reg(RegTy::Str);
                self.emit_ri(Opcode::ConstStr, 0, r, sid, line);
                Ok(MirVal::Reg(r))
            }
            ExprKind::Range { .. } => {
                Err("bare range expression must be consumed by .iter()".to_string())
            }
        }
    }

    fn lower_with(
        &mut self,
        expr_id: usize,
        w: &crate::ast::WithExpr,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let eff_key = self
            .mb
            .info
            .resolved_with_effects
            .get(&expr_id)
            .cloned()
            .ok_or_else(|| format!("unresolved with effect for expr #{expr_id}"))?;
        let eff_id = *self
            .mb
            .effect_id_by_key
            .get(&eff_key)
            .ok_or_else(|| format!("unregistered with effect '{eff_key}'"))?;
        let captures = self
            .mb
            .info
            .with_captures
            .get(&expr_id)
            .cloned()
            .unwrap_or_default();

        // 1. 构建捕获寄存器类型与源值（Unit 不占运行时寄存器槽）
        let mut capture_reg_tys = Vec::new();
        let mut capture_srcs: Vec<(ValKind, LocalVar)> = Vec::new();
        for (cname, cty) in &captures {
            let vk = self.mb.val_kind_of(cty)?;
            match vk {
                ValKind::Unit => {}
                ValKind::Scalar(rt) => {
                    capture_reg_tys.push(rt);
                    let lv = self
                        .lookup_var(cname)
                        .ok_or_else(|| format!("unbound with capture '{cname}'"))?;
                    capture_srcs.push((vk, lv));
                }
                ValKind::I128 => {
                    capture_reg_tys.push(RegTy::I128Lo);
                    capture_reg_tys.push(RegTy::I128Hi);
                    let lv = self
                        .lookup_var(cname)
                        .ok_or_else(|| format!("unbound with capture '{cname}'"))?;
                    capture_srcs.push((vk, lv));
                }
                ValKind::Agg(_) => {
                    return Err(format!("invalid aggregate capture '{cname}' in with"));
                }
            }
        }

        // 2. 处理器方法体的允许效应集合 = 当前函数外层允许效应（严禁包含本次新压入的 eff_id）
        let mut outer_eff_set: BTreeSet<u16> = self.required_effects.iter().copied().collect();
        for &ae in &self.active_handler_effects {
            outer_eff_set.insert(ae);
        }
        let outer_required_effects: Vec<u16> = outer_eff_set.into_iter().collect();

        // 3. 按 EffectDesc.methods 顺序为每个处理器方法预留 FnId 并入队降级任务
        let eff_methods_desc = self.mb.effects[eff_id as usize].methods.clone();
        let eff_sig_map = self
            .mb
            .info
            .effect_sigs
            .get(&eff_key)
            .cloned()
            .unwrap_or_default();
        let mut method_fn_ids = Vec::with_capacity(eff_methods_desc.len());
        let hid = self.mb.effect_handlers.len() as u32;
        for mdesc in &eff_methods_desc {
            let wm = w
                .methods
                .iter()
                .find(|m| m.name == mdesc.name)
                .ok_or_else(|| format!("with handler missing method '{}'", mdesc.name))?;
            let (param_tys, ret_ty) = eff_sig_map
                .get(&mdesc.name)
                .cloned()
                .ok_or_else(|| format!("effect '{}' missing sig '{}'", eff_key, mdesc.name))?;
            let fn_id = self.mb.next_fn_id;
            self.mb.next_fn_id += 1;
            method_fn_ids.push(fn_id);

            // 方法函数 ABI：[sret?, captures..., method_params...]
            let mut full_param_reg_tys = Vec::new();
            let method_non_sret_start = if mdesc.has_sret {
                full_param_reg_tys.push(RegTy::MutPtr(mdesc.sret_layout_id));
                1usize
            } else {
                0usize
            };
            full_param_reg_tys.extend_from_slice(&capture_reg_tys);
            full_param_reg_tys.extend_from_slice(&mdesc.param_reg_tys[method_non_sret_start..]);

            let named_params: Vec<(String, Ty)> = wm
                .params
                .iter()
                .zip(param_tys)
                .map(|(p, ty)| (p.name.clone(), ty))
                .collect();

            self.mb
                .pending_dynamic_fns
                .push_back(PendingDynamicFn::Handler(Box::new(PendingHandlerMethod {
                    fn_id,
                    canonical_name: format!("{}::__with_{hid}_{}", self.name, mdesc.name),
                    file: self.file.clone(),
                    key_prefix: self.key_prefix.clone(),
                    module_kind: self.module_kind,
                    is_async: mdesc.is_async,
                    has_sret: mdesc.has_sret,
                    sret_layout_id: mdesc.sret_layout_id,
                    param_reg_tys: full_param_reg_tys,
                    ret_reg_ty: mdesc.ret_reg_ty,
                    ret_ty,
                    captures: captures.clone(),
                    params: named_params,
                    required_effects: outer_required_effects.clone(),
                    reads_states: if mdesc.is_async {
                        Vec::new()
                    } else {
                        self.reads_states.clone()
                    },
                    body: wm.body.clone(),
                    span_line: wm.span.line as u32,
                })));
        }

        self.mb.effect_handlers.push(EffectHandlerDesc {
            eff_id,
            capture_reg_tys: capture_reg_tys.clone(),
            method_fn_ids,
        });

        // 4. 打包连续捕获窗口并发射 PushHandler
        let arg_base = if capture_reg_tys.is_empty() {
            0u16
        } else {
            if self.reg_types.len() + capture_reg_tys.len()
                > crate::jbc::jbc_limits::MAX_REGS_PER_FN
            {
                return Err(format!(
                    "{}: reg_count > {}",
                    self.name,
                    crate::jbc::jbc_limits::MAX_REGS_PER_FN
                ));
            }
            let base = self.reg_types.len() as u16;
            for &rt in &capture_reg_tys {
                self.reg_types.push(rt);
            }
            let mut slot = 0u16;
            for (vk, lv) in capture_srcs {
                match (vk, lv) {
                    (ValKind::Scalar(_), LocalVar::Reg(src)) => {
                        self.emit_rrr(Opcode::Mov, 0, base + slot, src, 0, line);
                        slot += 1;
                    }
                    (ValKind::I128, LocalVar::I128(src)) => {
                        self.emit_rrr(Opcode::MovI128, 0, base + slot, src, 0, line);
                        slot += 2;
                    }
                    _ => return Err("unexpected capture local var kind".to_string()),
                }
            }
            base
        };
        self.emit_call(Opcode::PushHandler, 0, arg_base, hid, line);

        // 5. 降级 `in { body }`，并在正常流出路径配平 PopHandler
        self.active_handler_effects.push(eff_id);
        let res = self.lower_block(&w.body, dst_slot)?;
        self.active_handler_effects.pop();
        if !self.terminated {
            self.emit_rrr(Opcode::PopHandler, 0, 0, 0, 0, line);
        }
        Ok(res)
    }

    fn lower_await(
        &mut self,
        call: &Expr,
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        match &call.kind {
            ExprKind::FnCall { callee, args, .. } => {
                let fn_key = match self.mb.info.resolved_paths.get(&call.id) {
                    Some(ResolvedPathTarget::FnCall(k) | ResolvedPathTarget::MonoFnCall(k)) => {
                        k.clone()
                    }
                    _ => format!("{}{callee}", self.key_prefix),
                };
                let resolved_key = if self.mb.fn_sigs.contains_key(&fn_key) {
                    fn_key
                } else {
                    callee.clone()
                };
                self.lower_fn_call_by_key(&resolved_key, args, true, dst_slot, line)
            }
            ExprKind::PathCall { path, args, .. } => {
                self.lower_path_call(call.id, path, args, expr_ty, true, dst_slot, line)
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => self.lower_method_call(call.id, receiver, method, args, expr_ty, true, dst_slot, line),
            _ => Err("await target must be a direct async fn or async effect call".to_string()),
        }
    }

    fn load_from_place(
        &mut self,
        loc: PlaceLoc,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        match loc {
            PlaceLoc::VarUnit => Ok(MirVal::Unit),
            PlaceLoc::VarReg { reg, is_i128 } => {
                if is_i128 {
                    Ok(MirVal::I128(reg))
                } else {
                    Ok(MirVal::Reg(reg))
                }
            }
            PlaceLoc::VarSlot { slot_idx, lid } => {
                if let Some(target) = dst_slot {
                    if let SlotTarget::Local {
                        slot_idx: ds,
                        lid: dlid,
                    } = target
                    {
                        if ds == slot_idx {
                            return Ok(MirVal::Slot {
                                slot_idx: ds,
                                lid: dlid,
                            });
                        }
                    }
                    let (dp, out_val) = self.resolve_target_ptr(Some(target), lid, line);
                    let p = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, p, slot_idx, line);
                    let sz = self.mb.lb.layouts[lid as usize].size;
                    self.emit_ptr_off(Opcode::CopyBytes, dp, p, sz, line);
                    Ok(out_val)
                } else {
                    // 纯帧槽携带，绝不提前发射 FrameSlotPtr
                    Ok(MirVal::Slot { slot_idx, lid })
                }
            }
            PlaceLoc::MemPtr { ptr, lid, is_mut } => {
                let lay = &self.mb.lb.layouts[lid as usize];
                if lay.is_leaf() {
                    if matches!(lay.kind, LayoutKind::Unit) {
                        Ok(MirVal::Unit)
                    } else if matches!(lay.kind, LayoutKind::Int(IntWidth::I128)) {
                        Ok(MirVal::I128(self.load_leaf_from_ptr(ptr, lid, line)?))
                    } else {
                        Ok(MirVal::Reg(self.load_leaf_from_ptr(ptr, lid, line)?))
                    }
                } else if dst_slot.is_some() || self.is_async() {
                    let sz = lay.size;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                    self.emit_ptr_off(Opcode::CopyBytes, dp, ptr, sz, line);
                    Ok(out_val)
                } else {
                    Ok(MirVal::Ptr {
                        reg: ptr,
                        lid,
                        is_mut,
                    })
                }
            }
            PlaceLoc::ProductField {
                base_ptr,
                off,
                field_lid,
                ..
            } => self.load_product_field(base_ptr, off, field_lid, dst_slot, line),
        }
    }

    fn lower_block(
        &mut self,
        blk: &Block,
        dst_slot: Option<SlotTarget>,
    ) -> Result<MirVal, String> {
        self.push_scope();
        for s in &blk.stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(s)?;
        }
        let out = if self.terminated {
            MirVal::Unit
        } else if let Some(ref tail) = blk.tail {
            self.lower_expr_into(tail, dst_slot)?
        } else {
            MirVal::Unit
        };
        self.pop_scope();
        Ok(out)
    }

    // ==================== 算术、比较、短路与等值 ====================

    fn lower_unary(&mut self, op: UnaryOp, inner: &Expr, line: u32) -> Result<MirVal, String> {
        let iv = self.lower_expr_val(inner)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let ity = self
            .mb
            .info
            .expr_tys
            .get(&inner.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        match op {
            UnaryOp::Not => {
                let a = self.expect_reg(iv)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::NotBool, 0, dst, a, 0, line);
                Ok(MirVal::Reg(dst))
            }
            UnaryOp::Neg => match ity {
                Ty::Int {
                    width: IntWidth::I64,
                    ..
                } => {
                    let a = self.expect_reg(iv)?;
                    let dst = self.alloc_reg(RegTy::I64);
                    self.emit_rrr(Opcode::NegI64, 0, dst, a, 0, line);
                    Ok(MirVal::Reg(dst))
                }
                Ty::Fixed { .. } | Ty::Bps { .. } => {
                    let a = self.expect_reg(iv)?;
                    let dst = self.alloc_reg(RegTy::I64);
                    self.emit_rrr(Opcode::NegI64, 1, dst, a, 0, line);
                    Ok(MirVal::Reg(dst))
                }
                Ty::Int {
                    width: IntWidth::I128,
                    ..
                } => {
                    let a = self.expect_i128(iv)?;
                    let dst = self.alloc_i128_pair();
                    self.emit_rrr(Opcode::I128Neg, 0, dst, a, 0, line);
                    Ok(MirVal::I128(dst))
                }
                Ty::Int { width, .. } => {
                    let a = self.expect_reg(iv)?;
                    let dst = self.alloc_reg(RegTy::from_int_width(width));
                    self.emit_rrr(Opcode::IntNegNarrow, int_width_to_code(width), dst, a, 0, line);
                    Ok(MirVal::Reg(dst))
                }
                other => Err(format!("non-negatable type {other}")),
            },
        }
    }

    fn lower_binary(
        &mut self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        line: u32,
    ) -> Result<MirVal, String> {
        // 1. 严格短路 && / ||
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            let res = self.alloc_reg(RegTy::Bool);
            let lv = self.lower_expr_val(left)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let lr = self.expect_reg(lv)?;
            self.emit_rrr(Opcode::Mov, 0, res, lr, 0, line);
            let sc_patch = self.cur_pc();
            if op == BinaryOp::And {
                self.emit_br(Opcode::BrIfFalse, 0, lr, 0, line);
            } else {
                self.emit_br(Opcode::BrIfTrue, 0, lr, 0, line);
            }
            let rv = self.lower_expr_val(right)?;
            if !self.terminated {
                let rr = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::Mov, 0, res, rr, 0, line);
            }
            let end_pc = self.cur_pc();
            self.patch_br(sc_patch, end_pc);
            self.terminated = false;
            return Ok(MirVal::Reg(res));
        }

        let lt = self
            .mb
            .info
            .expr_tys
            .get(&left.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        let rt = self
            .mb
            .info
            .expr_tys
            .get(&right.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();

        let lv = self.lower_expr_val(left)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let rv = self.lower_expr_val(right)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }

        // 2. 同类型 == / != 全覆盖（全部 19 类类型，闭环 M-01.1）
        if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
            let ne_aux = u8::from(op == BinaryOp::Ne);
            let dst = self.alloc_reg(RegTy::Bool);
            match self.mb.val_kind_of(&lt)? {
                ValKind::Unit => {
                    self.emit_ri(Opcode::ConstBool, 0, dst, u32::from(op == BinaryOp::Eq), line);
                }
                ValKind::Scalar(RegTy::Bool) => {
                    let a = self.expect_reg(lv)?;
                    let b = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::CmpBool, ne_aux, dst, a, b, line);
                }
                ValKind::Scalar(RegTy::Str) => {
                    let a = self.expect_reg(lv)?;
                    let b = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::StrEq, ne_aux, dst, a, b, line);
                }
                ValKind::Scalar(RegTy::Slice(_)) => {
                    let a = self.expect_reg(lv)?;
                    let b = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::SliceEq, ne_aux, dst, a, b, line);
                }
                ValKind::Scalar(RegTy::OptSlice(_)) => {
                    let a = self.expect_reg(lv)?;
                    let b = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::OptSliceEq, ne_aux, dst, a, b, line);
                }
                ValKind::Scalar(RegTy::HotHandle(_)) => {
                    let a = self.expect_reg(lv)?;
                    let b = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::HotEq, ne_aux, dst, a, b, line);
                }
                ValKind::Scalar(_) => {
                    let w = match lt {
                        Ty::Int { width, .. } => width,
                        Ty::Fixed { .. } | Ty::Bps { .. } => IntWidth::I64,
                        _ => return Err(format!("non-equatable scalar type {lt}")),
                    };
                    let cond = if op == BinaryOp::Eq {
                        CmpCond::Eq
                    } else {
                        CmpCond::Ne
                    };
                    let cr = self.emit_int_cmp(w, cond, lv, rv, line)?;
                    return Ok(MirVal::Reg(cr));
                }
                ValKind::I128 => {
                    let cond = if op == BinaryOp::Eq {
                        CmpCond::Eq
                    } else {
                        CmpCond::Ne
                    };
                    let cr = self.emit_int_cmp(IntWidth::I128, cond, lv, rv, line)?;
                    return Ok(MirVal::Reg(cr));
                }
                ValKind::Agg(_) => {
                    let (pa, _, _) = self.expect_ptr(lv, line)?;
                    let (pb, _, _) = self.expect_ptr(rv, line)?;
                    self.emit_rrr(Opcode::AggEq, ne_aux, dst, pa, pb, line);
                }
            }
            return Ok(MirVal::Reg(dst));
        }

        // 3. 有序比较 < <= > >=
        if matches!(
            op,
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ) {
            let cond = match op {
                BinaryOp::Lt => CmpCond::Lt,
                BinaryOp::Le => CmpCond::Le,
                BinaryOp::Gt => CmpCond::Gt,
                BinaryOp::Ge => CmpCond::Ge,
                _ => unreachable!(),
            };
            let w = match lt {
                Ty::Int { width, .. } => width,
                Ty::Fixed { .. } | Ty::Bps { .. } => IntWidth::I64,
                _ => return Err(format!("non-orderable scalar type {lt}")),
            };
            let cr = self.emit_int_cmp(w, cond, lv, rv, line)?;
            return Ok(MirVal::Reg(cr));
        }

        // 4. 算术 + - * / %（区分 Int aux=0 与 Fixed aux=1，含 Price*Qty 与 Fixed*Bps）
        match (&lt, &rt) {
            (Ty::Fixed { name: a, .. }, Ty::Fixed { name: b, .. })
                if op == BinaryOp::Mul
                    && ((a == "Price" && b == "Qty") || (a == "Qty" && b == "Price")) =>
            {
                let ra = self.expect_reg(lv)?;
                let rb = self.expect_reg(rv)?;
                let dst = self.alloc_reg(RegTy::I64);
                self.emit_rrr(Opcode::MulPriceQty, 0, dst, ra, rb, line);
                Ok(MirVal::Reg(dst))
            }
            (Ty::Fixed { .. }, Ty::Bps { .. }) | (Ty::Bps { .. }, Ty::Fixed { .. })
                if op == BinaryOp::Mul =>
            {
                let ra = self.expect_reg(lv)?;
                let rb = self.expect_reg(rv)?;
                let dst = self.alloc_reg(RegTy::I64);
                self.emit_rrr(Opcode::MulFixedBps, 0, dst, ra, rb, line);
                Ok(MirVal::Reg(dst))
            }
            (Ty::Fixed { .. }, _) | (_, Ty::Fixed { .. }) => {
                let ra = self.expect_reg(lv)?;
                let rb = self.expect_reg(rv)?;
                let dst = self.alloc_reg(RegTy::I64);
                let opc = match op {
                    BinaryOp::Add => Opcode::AddI64,
                    BinaryOp::Sub => Opcode::SubI64,
                    BinaryOp::Mul => Opcode::MulI64,
                    BinaryOp::Div => Opcode::DivI64,
                    BinaryOp::Rem => Opcode::RemI64,
                    _ => return Err(format!("invalid fixed binary op {op:?}")),
                };
                self.emit_rrr(opc, 1, dst, ra, rb, line);
                Ok(MirVal::Reg(dst))
            }
            (Ty::Int { width, .. }, _) => match *width {
                IntWidth::I64 => {
                    let ra = self.expect_reg(lv)?;
                    let rb = self.expect_reg(rv)?;
                    let dst = self.alloc_reg(RegTy::I64);
                    let opc = match op {
                        BinaryOp::Add => Opcode::AddI64,
                        BinaryOp::Sub => Opcode::SubI64,
                        BinaryOp::Mul => Opcode::MulI64,
                        BinaryOp::Div => Opcode::DivI64,
                        BinaryOp::Rem => Opcode::RemI64,
                        _ => return Err(format!("invalid I64 binary op {op:?}")),
                    };
                    self.emit_rrr(opc, 0, dst, ra, rb, line);
                    Ok(MirVal::Reg(dst))
                }
                IntWidth::U64 => {
                    let ra = self.expect_reg(lv)?;
                    let rb = self.expect_reg(rv)?;
                    let dst = self.alloc_reg(RegTy::U64);
                    let opc = match op {
                        BinaryOp::Add => Opcode::AddU64,
                        BinaryOp::Sub => Opcode::SubU64,
                        BinaryOp::Mul => Opcode::MulU64,
                        BinaryOp::Div => Opcode::DivU64,
                        BinaryOp::Rem => Opcode::RemU64,
                        _ => return Err(format!("invalid U64 binary op {op:?}")),
                    };
                    self.emit_rrr(opc, 0, dst, ra, rb, line);
                    Ok(MirVal::Reg(dst))
                }
                IntWidth::I128 => {
                    let ra = self.expect_i128(lv)?;
                    let rb = self.expect_i128(rv)?;
                    let dst = self.alloc_i128_pair();
                    let aop = binary_to_arith(op)?;
                    self.emit_rrr(Opcode::I128Bin, aop as u8, dst, ra, rb, line);
                    Ok(MirVal::I128(dst))
                }
                narrow => {
                    let ra = self.expect_reg(lv)?;
                    let rb = self.expect_reg(rv)?;
                    let dst = self.alloc_reg(RegTy::from_int_width(narrow));
                    let aop = binary_to_arith(op)?;
                    let aux = ((aop as u8) << 4) | int_width_to_code(narrow);
                    self.emit_rrr(Opcode::IntBinNarrow, aux, dst, ra, rb, line);
                    Ok(MirVal::Reg(dst))
                }
            },
            _ => Err(format!("unsupported binary op {lt} {op:?} {rt}")),
        }
    }

    // ==================== 函数调用、方法调用与效应调用 ====================

    fn lower_fn_call_by_key(
        &mut self,
        fn_key: &str,
        args: &[Expr],
        is_await: bool,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let sig = self
            .mb
            .fn_sigs
            .get(fn_key)
            .cloned()
            .ok_or_else(|| format!("registered fn '{fn_key}' not found"))?;

        // 先依次求值所有用户实参（防寄存器窗口分配与子表达式混叠）
        let mut arg_vals = Vec::with_capacity(args.len());
        for a in args {
            let v = self.lower_expr_val(a)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            arg_vals.push(v);
        }

        // 聚合返值严格遵守 DPS 非别名铁律：emit_call_with_window 始终分配独立临时槽作 sret
        let op = if is_await {
            Opcode::AwaitCall
        } else {
            Opcode::Call
        };
        let out = self.emit_call_with_window(
            op,
            sig.fn_id,
            &sig.param_reg_tys,
            sig.has_sret,
            sig.sret_layout_id,
            None,
            sig.ret_reg_ty,
            &arg_vals,
            line,
        )?;
        if sig.has_sret {
            if let Some(target) = dst_slot {
                let (dp, out_val) = self.resolve_target_ptr(Some(target), sig.sret_layout_id, line);
                self.copy_val_to_mem(dp, sig.sret_layout_id, out, line)?;
                return Ok(out_val);
            }
        }
        Ok(out)
    }

    /// 构造连续实参寄存器窗口（严格遵守 ISA 规则：`Mov` 仅搬运标量/`Str`/`Slice`/`OptSlice`，
    /// 聚合指针用 `AsConstPtr`、`StateView` 用 `AsStateView`、`sret` 用 `FrameSlotPtr` 直接就位于 `arg_base`！）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_call_with_window(
        &mut self,
        op: Opcode,
        id24: u32,
        param_reg_tys: &[RegTy],
        has_sret: bool,
        sret_layout_id: LayoutId,
        direct_sret_slot: Option<u32>,
        ret_reg_ty: RegTy,
        arg_vals: &[MirVal],
        line: u32,
    ) -> Result<MirVal, String> {
        let sret_slot_idx = if has_sret {
            Some(match direct_sret_slot {
                Some(sidx) => sidx,
                None => self.alloc_frame_slot(sret_layout_id),
            })
        } else {
            None
        };

        let arg_base = if param_reg_tys.is_empty() {
            0u16
        } else {
            if self.reg_types.len() + param_reg_tys.len() > crate::jbc::jbc_limits::MAX_REGS_PER_FN
            {
                return Err(format!(
                    "{}: reg_count > {}",
                    self.name,
                    crate::jbc::jbc_limits::MAX_REGS_PER_FN
                ));
            }
            let b = self.reg_types.len() as u16;
            for &rt in param_reg_tys {
                self.reg_types.push(rt);
            }
            b
        };

        let mut slot = 0usize;
        if let Some(sidx) = sret_slot_idx {
            self.emit_ri(Opcode::FrameSlotPtr, 0, arg_base, sidx, line);
            slot = 1;
        }

        for av in arg_vals {
            let dst_r = arg_base + slot as u16;
            let pt = param_reg_tys[slot];
            match pt {
                RegTy::Void => {
                    slot += 1;
                }
                RegTy::I128Lo => {
                    let sr = self.expect_i128(*av)?;
                    self.emit_rrr(Opcode::MovI128, 0, dst_r, sr, 0, line);
                    slot += 2;
                }
                RegTy::ConstPtr(lid) => {
                    if let MirVal::Reg(sr) = *av {
                        if self.reg_types.get(sr as usize) == Some(&RegTy::StateView(lid)) {
                            self.emit_rrr(Opcode::AsConstPtr, 0, dst_r, sr, 0, line);
                            slot += 1;
                            continue;
                        }
                    }
                    let (sr, _, _) = self.expect_ptr(*av, line)?;
                    self.emit_rrr(Opcode::AsConstPtr, 0, dst_r, sr, 0, line);
                    slot += 1;
                }
                RegTy::MutPtr(_) => {
                    match *av {
                        MirVal::Slot { slot_idx, .. } => {
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dst_r, slot_idx, line);
                        }
                        MirVal::Ptr {
                            reg,
                            is_mut: true,
                            ..
                        } => {
                            self.emit_rrr(Opcode::Mov, 0, dst_r, reg, 0, line);
                        }
                        other => {
                            return Err(format!(
                                "expected mutable pointer or slot for MutPtr arg, got {other:?}"
                            ));
                        }
                    }
                    slot += 1;
                }
                RegTy::StateView(_) => {
                    let sr = self.expect_reg(*av)?;
                    self.emit_rrr(Opcode::AsStateView, 0, dst_r, sr, 0, line);
                    slot += 1;
                }
                _ => {
                    let sr = self.expect_reg(*av)?;
                    self.emit_rrr(Opcode::Mov, 0, dst_r, sr, 0, line);
                    slot += 1;
                }
            }
        }

        let ret_dst = match ret_reg_ty {
            RegTy::Void => 0u16,
            RegTy::I128Lo => self.alloc_i128_pair(),
            rt => self.alloc_reg(rt),
        };
        self.emit_call(op, ret_dst, arg_base, id24, line);

        if let Some(sidx) = sret_slot_idx {
            Ok(MirVal::Slot {
                slot_idx: sidx,
                lid: sret_layout_id,
            })
        } else {
            match ret_reg_ty {
                RegTy::Void => Ok(MirVal::Unit),
                RegTy::I128Lo => Ok(MirVal::I128(ret_dst)),
                _ => Ok(MirVal::Reg(ret_dst)),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_method_call(
        &mut self,
        expr_id: usize,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        is_await: bool,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        // 1. Effect.method(...) 宿主效应调用 + 精化返值守卫（闭环 M-01.4 / T2-27）
        if self.mb.info.effect_calls.contains(&expr_id) {
            let eff_key = self
                .mb
                .info
                .resolved_effect_calls
                .get(&expr_id)
                .cloned()
                .or_else(|| match &receiver.kind {
                    ExprKind::Ident(n) => Some(n.clone()),
                    _ => None,
                })
                .ok_or_else(|| "unable to resolve effect call target".to_string())?;
            let eff_id = *self
                .mb
                .effect_id_by_key
                .get(&eff_key)
                .ok_or_else(|| format!("unregistered effect '{eff_key}'"))?;
            let midx = *self
                .mb
                .effect_method_idx
                .get(&(eff_id, method.to_string()))
                .ok_or_else(|| format!("effect '{eff_key}' missing method '{method}'"))?;
            let site_id = self.mb.intern_effect_call_site(eff_id, midx);
            let mdesc = self.mb.effects[eff_id as usize].methods[midx as usize].clone();

            let mut arg_vals = Vec::with_capacity(args.len());
            for a in args {
                let v = self.lower_expr_val(a)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                arg_vals.push(v);
            }
            let op = if is_await {
                Opcode::AwaitEffect
            } else {
                Opcode::EffectCall
            };
            let out = self.emit_call_with_window(
                op,
                site_id,
                &mdesc.param_reg_tys,
                mdesc.has_sret,
                mdesc.sret_layout_id,
                None,
                mdesc.ret_reg_ty,
                &arg_vals,
                line,
            )?;

            // 若效应返回类型为精化标量或含精化载荷的 Option/Result，强制发射区间守卫（闭环 T2-27 / M-05）
            let eff_ret_ty = self
                .mb
                .info
                .effect_sigs
                .get(&eff_key)
                .and_then(|m| m.get(method))
                .map(|(_, r)| r.clone())
                .unwrap_or_else(|| expr_ty.clone());
            self.emit_refinement_guard(&eff_ret_ty, out, line)?;

            if mdesc.has_sret {
                if let Some(target) = dst_slot {
                    let (dp, out_val) =
                        self.resolve_target_ptr(Some(target), mdesc.sret_layout_id, line);
                    self.copy_val_to_mem(dp, mdesc.sret_layout_id, out, line)?;
                    return Ok(out_val);
                }
            }
            return Ok(out);
        }

        // 1.5 Step 3B：特征方法 / 派生方法 / 惰性迭代器操作（优先于泛化 `.clone()` 以保持单源分派）
        if let Some(target) = self.mb.info.resolved_methods.get(&expr_id).cloned() {
            return self.lower_resolved_method_target(
                &target,
                Some(receiver),
                args,
                expr_ty,
                dst_slot,
                line,
            );
        }

        // 2. 普通值方法
        let rty = self
            .mb
            .info
            .expr_tys
            .get(&receiver.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();

        // 通用 `.clone()`
        if method == "clone" {
            let v = self.lower_expr_val(receiver)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            return match v {
                MirVal::Ptr { .. } | MirVal::Slot { .. } => {
                    let (src_reg, lid, _) = self.expect_ptr(v, line)?;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                    if self.mb.lb.layouts[lid as usize].contains_hot_handle() {
                        self.emit_rrr(Opcode::HotCloneAgg, 0, dp, src_reg, 0, line);
                    } else {
                        let sz = self.mb.lb.layouts[lid as usize].size;
                        self.emit_ptr_off(Opcode::CopyBytes, dp, src_reg, sz, line);
                    }
                    Ok(out_val)
                }
                MirVal::Reg(src_reg)
                    if matches!(
                        self.reg_types.get(src_reg as usize),
                        Some(RegTy::HotHandle(_))
                    ) =>
                {
                    let rt = self.reg_types[src_reg as usize];
                    let dst = self.alloc_reg(rt);
                    self.emit_rrr(Opcode::HotClone, 0, dst, src_reg, 0, line);
                    Ok(MirVal::Reg(dst))
                }
                other => Ok(other),
            };
        }

        match rty {
            Ty::StateBlock(skey) if method == "as_view" => {
                let (bp, lid, _) = self.lower_base_ptr(receiver, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let _ = skey;
                let dst = self.alloc_reg(RegTy::StateView(lid));
                self.emit_rrr(Opcode::AsStateView, 0, dst, bp, 0, line);
                Ok(MirVal::Reg(dst))
            }
            Ty::StateMachine(sm_key) => match method {
                "is_terminal" => {
                    let (bp, sm_lid, _) = self.lower_base_ptr(receiver, false)?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let tag = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
                    let terminals: Vec<u32> = match &self.mb.lb.layouts[sm_lid as usize].kind {
                        LayoutKind::StateMachine { variants, .. } => variants
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| v.is_terminal)
                            .map(|(i, _)| i as u32)
                            .collect(),
                        _ => Vec::new(),
                    };
                    let res = self.alloc_reg(RegTy::Bool);
                    self.emit_ri(Opcode::ConstBool, 0, res, 0, line);
                    if !terminals.is_empty() {
                        let mut hit_patches = Vec::new();
                        for tv in terminals {
                            let tc = self.alloc_reg(RegTy::U64);
                            self.emit_ri(Opcode::ConstU32Zero, 0, tc, tv, line);
                            let p = self.cur_pc();
                            self.emit_br(Opcode::JmpIfEqU64, 0, tag, tc, line);
                            hit_patches.push(p);
                        }
                        let skip_p = self.cur_pc();
                        self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                        let true_pc = self.cur_pc();
                        for hp in hit_patches {
                            self.patch_br(hp, true_pc);
                        }
                        self.emit_ri(Opcode::ConstBool, 0, res, 1, line);
                        let end_pc = self.cur_pc();
                        self.patch_jmp(skip_p, end_pc);
                    }
                    Ok(MirVal::Reg(res))
                }
                "step" => {
                    let sm_val = self.lower_expr_val(receiver)?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let ev_val = self.lower_expr_val(&args[0])?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let step_key = format!("__sm_step::{sm_key}");
                    let sig = self.mb.fn_sigs[&step_key].clone();
                    // 状态机与事件布局与 Result<SM, SM::Error> 类型不交，目标槽若为独立本地帧槽可直接作为 sret 零拷贝写入
                    let direct_sidx = match dst_slot {
                        Some(SlotTarget::Local { slot_idx, lid })
                            if lid == sig.sret_layout_id =>
                        {
                            Some(slot_idx)
                        }
                        _ => None,
                    };
                    let out = self.emit_call_with_window(
                        Opcode::Call,
                        sig.fn_id,
                        &sig.param_reg_tys,
                        sig.has_sret,
                        sig.sret_layout_id,
                        direct_sidx,
                        sig.ret_reg_ty,
                        &[sm_val, ev_val],
                        line,
                    )?;
                    if let Some(target) = dst_slot {
                        if direct_sidx.is_none() {
                            let (dp, out_val) =
                                self.resolve_target_ptr(Some(target), sig.sret_layout_id, line);
                            self.copy_val_to_mem(dp, sig.sret_layout_id, out, line)?;
                            Ok(out_val)
                        } else {
                            Ok(target.as_mir_val())
                        }
                    } else {
                        Ok(out)
                    }
                }
                _ => Err(format!("unknown StateMachine method '{method}'")),
            },
            Ty::Int { width, .. } => self.lower_int_method(width, receiver, method, args, dst_slot, line),
            Ty::Fixed { .. } => self.lower_fixed_method(receiver, method, args, expr_ty, dst_slot, line),
            Ty::Bps { .. } if method == "raw" => self.lower_expr_val(receiver),
            Ty::Option(inner) => self.lower_option_method(&inner, receiver, method, args, dst_slot, line),
            Ty::Result(_, _) => {
                let (bp, _, _) = self.lower_base_ptr(receiver, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let tag = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
                let zero = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, zero, 0, line);
                let dst = self.alloc_reg(RegTy::Bool);
                let cond = if method == "is_ok" {
                    CmpCond::Eq
                } else {
                    CmpCond::Ne
                };
                self.emit_rrr(Opcode::CmpU64, cond as u8, dst, tag, zero, line);
                Ok(MirVal::Reg(dst))
            }
            Ty::Array(elem, cap) => {
                self.lower_array_method(&elem, cap, receiver, method, args, expr_ty, dst_slot, line)
            }
            Ty::Slice(elem) => {
                self.lower_slice_method(&elem, receiver, method, args, expr_ty, dst_slot, line)
            }
            Ty::FixedStr(cap) => {
                self.lower_fixed_str_method(cap, receiver, method, args, expr_ty, dst_slot, line)
            }
            Ty::RingBuf(elem, cap) => {
                self.lower_ringbuf_method(&elem, cap, receiver, method, args, expr_ty, dst_slot, line)
            }
            Ty::Str => self.lower_str_method(receiver, method, args, expr_ty, dst_slot, line),
            Ty::HotStrBuf => self.lower_hot_strbuf_method(receiver, method, args, line),
            Ty::HotList(elem) => {
                self.lower_hot_list_method(&elem, receiver, method, args, expr_ty, dst_slot, line)
            }
            Ty::HotMap(k_ty, v_ty) => self.lower_hot_map_method(
                &k_ty, &v_ty, receiver, method, args, expr_ty, dst_slot, line,
            ),
            Ty::HotSet(elem) => self.lower_hot_set_method(&elem, receiver, method, args, line),
            Ty::HotJson => {
                self.lower_hot_json_method(receiver, method, args, expr_ty, dst_slot, line)
            }
            other => Err(format!("unsupported method call {other}.{method}")),
        }
    }

    /// 将 `Str` 12 个内置只读方法降级为 `.jbc` v0.5 `Opcode::StrOp (0xAF)`。
    fn lower_str_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let sr = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::StrOp, StrOpKind::Len as u8, dst, sr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::StrOp, StrOpKind::IsEmpty as u8, dst, sr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "trim" => {
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::StrOp, StrOpKind::Trim as u8, dst, sr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "starts_with" | "ends_with" | "contains" => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ar = self.expect_reg(av)?;
                let kind = match method {
                    "starts_with" => StrOpKind::StartsWith,
                    "ends_with" => StrOpKind::EndsWith,
                    _ => StrOpKind::Contains,
                };
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::StrOp, kind as u8, dst, sr, ar, line);
                Ok(MirVal::Reg(dst))
            }
            "strip_prefix" | "strip_suffix" | "index_of" | "byte_at" => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ar = self.expect_reg(av)?;
                let kind = match method {
                    "strip_prefix" => StrOpKind::StripPrefix,
                    "strip_suffix" => StrOpKind::StripSuffix,
                    "index_of" => StrOpKind::IndexOf,
                    _ => StrOpKind::ByteAt,
                };
                let ValKind::Agg(opt_lid) = self.mb.val_kind_of(expr_ty)? else {
                    return Err(format!("Str.{method} expects Option aggregate layout"));
                };
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, opt_lid, line);
                self.emit_rrr(Opcode::StrOp, kind as u8, dp, sr, ar, line);
                Ok(out_val)
            }
            "slice_bytes" => {
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ev = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let pair_base = self
                    .emit_hot_arg_into_next_reg(sv, &Ty::u64(), line)?
                    .ok_or("Str.slice_bytes start reg missing")?;
                let _ = self.emit_hot_arg_into_next_reg(ev, &Ty::u64(), line)?;
                let ValKind::Agg(opt_lid) = self.mb.val_kind_of(expr_ty)? else {
                    return Err("Str.slice_bytes expects Option<Str> aggregate layout".to_string());
                };
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, opt_lid, line);
                self.emit_rrr(Opcode::StrOp, StrOpKind::SliceBytes as u8, dp, sr, pair_base, line);
                Ok(out_val)
            }
            "replace" => {
                let fv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let tv = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let pair_base = self
                    .emit_hot_arg_into_next_reg(fv, &Ty::Str, line)?
                    .ok_or("Str.replace from reg missing")?;
                let _ = self.emit_hot_arg_into_next_reg(tv, &Ty::Str, line)?;
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::StrOp, StrOpKind::Replace as u8, dst, sr, pair_base, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unsupported Str method '{method}'")),
        }
    }

    fn lower_int_method(
        &mut self,
        w: IntWidth,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let av = if let Some(a0) = args.first() {
            let v = self.lower_expr_val(a0)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            Some(v)
        } else {
            None
        };

        let opt_ty = Ty::Option(Box::new(Ty::Int {
            width: w,
            range: None,
        }));
        match method {
            "checked_add" | "checked_sub" | "checked_mul" | "checked_div" => {
                let aop = match method {
                    "checked_add" => ArithOp::Add,
                    "checked_sub" => ArithOp::Sub,
                    "checked_mul" => ArithOp::Mul,
                    "checked_div" => ArithOp::Div,
                    _ => unreachable!(),
                };
                let olid = self.mb.lb.intern_ty(&opt_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                if w == IntWidth::I128 {
                    let a = self.expect_i128(rv)?;
                    let b = self.expect_i128(av.unwrap())?;
                    self.emit_rrr(Opcode::I128CheckedBin, aop as u8, dp, a, b, line);
                } else {
                    let a = self.expect_reg(rv)?;
                    let b = self.expect_reg(av.unwrap())?;
                    let aux = ((aop as u8) << 4) | int_width_to_code(w);
                    self.emit_rrr(Opcode::IntCheckedBin, aux, dp, a, b, line);
                }
                Ok(out_val)
            }
            "abs" => {
                let olid = self.mb.lb.intern_ty(&opt_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                if w == IntWidth::I128 {
                    let a = self.expect_i128(rv)?;
                    self.emit_rrr(Opcode::I128CheckedAbs, 0, dp, a, 0, line);
                } else {
                    let a = self.expect_reg(rv)?;
                    self.emit_rrr(Opcode::IntCheckedAbs, int_width_to_code(w), dp, a, 0, line);
                }
                Ok(out_val)
            }
            "saturating_add" | "saturating_sub" | "saturating_mul" | "min" | "max"
            | "rem_euclid" | "saturating_abs" => {
                let mop = match method {
                    "saturating_add" => IntMethodOp::SatAdd,
                    "saturating_sub" => IntMethodOp::SatSub,
                    "saturating_mul" => IntMethodOp::SatMul,
                    "min" => IntMethodOp::Min,
                    "max" => IntMethodOp::Max,
                    "rem_euclid" => IntMethodOp::RemEuclid,
                    "saturating_abs" => IntMethodOp::SatAbs,
                    _ => unreachable!(),
                };
                if w == IntWidth::I128 {
                    let a = self.expect_i128(rv)?;
                    let b = if mop == IntMethodOp::SatAbs {
                        0
                    } else {
                        self.expect_i128(av.unwrap())?
                    };
                    let dst = self.alloc_i128_pair();
                    self.emit_rrr(Opcode::I128Method, mop as u8, dst, a, b, line);
                    Ok(MirVal::I128(dst))
                } else {
                    let a = self.expect_reg(rv)?;
                    let b = if mop == IntMethodOp::SatAbs {
                        0
                    } else {
                        self.expect_reg(av.unwrap())?
                    };
                    let dst = self.alloc_reg(RegTy::from_int_width(w));
                    let aux = ((mop as u8) << 4) | int_width_to_code(w);
                    self.emit_rrr(Opcode::IntMethod, aux, dst, a, b, line);
                    Ok(MirVal::Reg(dst))
                }
            }
            _ => Err(format!("unknown integer method '{method}'")),
        }
    }

    fn lower_fixed_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        if method == "raw" {
            return Ok(rv);
        }
        let av = if let Some(a0) = args.first() {
            let v = self.lower_expr_val(a0)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            Some(v)
        } else {
            None
        };
        let a = self.expect_reg(rv)?;
        match method {
            "checked_add" | "checked_sub" => {
                let aop = if method == "checked_add" {
                    ArithOp::Add
                } else {
                    ArithOp::Sub
                };
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                let b = self.expect_reg(av.unwrap())?;
                let aux = ((aop as u8) << 4) | int_width_to_code(IntWidth::I64);
                self.emit_rrr(Opcode::IntCheckedBin, aux, dp, a, b, line);
                Ok(out_val)
            }
            "abs" => {
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(
                    Opcode::IntCheckedAbs,
                    int_width_to_code(IntWidth::I64),
                    dp,
                    a,
                    0,
                    line,
                );
                Ok(out_val)
            }
            "saturating_add" | "saturating_sub" | "saturating_abs" => {
                let mop = match method {
                    "saturating_add" => IntMethodOp::SatAdd,
                    "saturating_sub" => IntMethodOp::SatSub,
                    _ => IntMethodOp::SatAbs,
                };
                let b = if mop == IntMethodOp::SatAbs {
                    0
                } else {
                    self.expect_reg(av.unwrap())?
                };
                let dst = self.alloc_reg(RegTy::I64);
                let aux = ((mop as u8) << 4) | int_width_to_code(IntWidth::I64);
                self.emit_rrr(Opcode::IntMethod, aux, dst, a, b, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown fixed-point method '{method}'")),
        }
    }

    fn lower_option_method(
        &mut self,
        inner: &Ty,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let is_opt_slice = matches!(inner.strip_refinement(), Ty::Slice(_));
        if is_opt_slice {
            let rv = self.lower_expr_val(receiver)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let r = self.expect_reg(rv)?;
            match method {
                "is_some" => {
                    let dst = self.alloc_reg(RegTy::Bool);
                    self.emit_rrr(Opcode::OptSliceIsSome, 0, dst, r, 0, line);
                    return Ok(MirVal::Reg(dst));
                }
                "is_none" => {
                    let s = self.alloc_reg(RegTy::Bool);
                    self.emit_rrr(Opcode::OptSliceIsSome, 0, s, r, 0, line);
                    let dst = self.alloc_reg(RegTy::Bool);
                    self.emit_rrr(Opcode::NotBool, 0, dst, s, 0, line);
                    return Ok(MirVal::Reg(dst));
                }
                "unwrap_or" => {
                    let dv = self.lower_expr_val(&args[0])?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let dr = self.expect_reg(dv)?;
                    let ValKind::Scalar(srt) = self.mb.val_kind_of(inner)? else {
                        return Err("Option<Slice> inner type is not Slice".to_string());
                    };
                    let out = self.alloc_reg(srt);
                    self.emit_rrr(Opcode::Mov, 0, out, dr, 0, line);
                    let is_s = self.alloc_reg(RegTy::Bool);
                    self.emit_rrr(Opcode::OptSliceIsSome, 0, is_s, r, 0, line);
                    let skip = self.cur_pc();
                    self.emit_br(Opcode::BrIfFalse, 0, is_s, 0, line);
                    self.emit_rrr(Opcode::OptSliceUnwrap, 0, out, r, 0, line);
                    let end_pc = self.cur_pc();
                    self.patch_br(skip, end_pc);
                    return Ok(MirVal::Reg(out));
                }
                _ => return Err(format!("unknown Option<Slice> method '{method}'")),
            }
        }

        // 常规内存 Option<T>
        match method {
            "is_some" | "is_none" => {
                let (bp, _, _) = self.lower_base_ptr(receiver, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let tag = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
                let one = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, one, 1, line);
                let dst = self.alloc_reg(RegTy::Bool);
                let cond = if method == "is_some" {
                    CmpCond::Eq
                } else {
                    CmpCond::Ne
                };
                self.emit_rrr(Opcode::CmpU64, cond as u8, dst, tag, one, line);
                Ok(MirVal::Reg(dst))
            }
            "unwrap_or" => {
                let rv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let dv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.expect_ptr(rv, line)?;
                let tag = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
                let one = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, one, 1, line);

                match self.mb.val_kind_of(inner)? {
                    ValKind::Unit => Ok(MirVal::Unit),
                    ValKind::Scalar(rt) => {
                        let out = self.alloc_reg(rt);
                        let dr = self.expect_reg(dv)?;
                        self.emit_rrr(Opcode::Mov, 0, out, dr, 0, line);
                        let skip = self.cur_pc();
                        self.emit_br(Opcode::JmpIfNeU64, 0, tag, one, line);
                        self.emit_ptr_var(Opcode::VariantLoadField, out, bp, 1, 0, line);
                        let end = self.cur_pc();
                        self.patch_br(skip, end);
                        Ok(MirVal::Reg(out))
                    }
                    ValKind::I128 => {
                        let out = self.alloc_i128_pair();
                        let dr = self.expect_i128(dv)?;
                        self.emit_rrr(Opcode::MovI128, 0, out, dr, 0, line);
                        let skip = self.cur_pc();
                        self.emit_br(Opcode::JmpIfNeU64, 0, tag, one, line);
                        self.emit_ptr_var(Opcode::VariantLoadField, out, bp, 1, 0, line);
                        let end = self.cur_pc();
                        self.patch_br(skip, end);
                        Ok(MirVal::I128(out))
                    }
                    ValKind::Agg(lid) => {
                        let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                        self.copy_val_to_mem(dp, lid, dv, line)?;
                        let skip = self.cur_pc();
                        self.emit_br(Opcode::JmpIfNeU64, 0, tag, one, line);
                        self.emit_ptr_var(Opcode::VariantLoadField, dp, bp, 1, 0, line);
                        let end = self.cur_pc();
                        self.patch_br(skip, end);
                        Ok(out_val)
                    }
                }
            }
            _ => Err(format!("unknown Option method '{method}'")),
        }
    }

    /// 将参数值物化到紧邻新分配的寄存器窗口中（Unit 不分配寄存器返回 `None`，I128 占连续两槽）。
    fn emit_hot_arg_into_next_reg(
        &mut self,
        val: MirVal,
        ty: &Ty,
        line: u32,
    ) -> Result<Option<u16>, String> {
        match self.mb.val_kind_of(ty)? {
            ValKind::Unit => Ok(None),
            ValKind::Scalar(rt) => {
                let sr = self.expect_reg(val)?;
                let dr = self.alloc_reg(rt);
                self.emit_rrr(Opcode::Mov, 0, dr, sr, 0, line);
                Ok(Some(dr))
            }
            ValKind::I128 => {
                let sr = self.expect_i128(val)?;
                let dr = self.alloc_i128_pair();
                self.emit_rrr(Opcode::MovI128, 0, dr, sr, 0, line);
                Ok(Some(dr))
            }
            ValKind::Agg(lid) => match val {
                MirVal::Slot { slot_idx, .. } => {
                    let dr = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, dr, slot_idx, line);
                    Ok(Some(dr))
                }
                MirVal::Ptr { reg, is_mut, .. } => {
                    let dr = self.alloc_reg(if is_mut {
                        RegTy::MutPtr(lid)
                    } else {
                        RegTy::ConstPtr(lid)
                    });
                    self.emit_rrr(Opcode::Mov, 0, dr, reg, 0, line);
                    Ok(Some(dr))
                }
                _ => Err("expected aggregate value for std::hot operand".to_string()),
            },
        }
    }

    fn lower_std_hot_ctor(
        &mut self,
        hk: HotTypeKind,
        member: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        if hk == HotTypeKind::Json && matches!(member, "parse" | "decimal_str") {
            let av = self.lower_expr_val(&args[0])?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let sr = self.expect_reg(av)?;
            let rlid = self.mb.lb.intern_ty(expr_ty)?;
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, rlid, line);
            let op = if member == "parse" {
                HotJsonOp::Parse
            } else {
                HotJsonOp::DecimalStr
            };
            self.emit_rrr(Opcode::HotJsonOp, op as u8, dp, sr, 0, line);
            return Ok(out_val);
        }

        let (kind, arg_reg) = match (hk, member) {
            (HotTypeKind::StrBuf, "new") => (HotNewKind::StrBufNew, 0u16),
            (HotTypeKind::StrBuf, "with_cap") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::StrBufWithCap, self.expect_reg(av)?)
            }
            (HotTypeKind::StrBuf, "from_str") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::StrBufFromStr, self.expect_reg(av)?)
            }
            (HotTypeKind::List, "new") => (HotNewKind::ListNew, 0u16),
            (HotTypeKind::List, "with_cap") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::ListWithCap, self.expect_reg(av)?)
            }
            (HotTypeKind::Map, "new") => (HotNewKind::MapNew, 0u16),
            (HotTypeKind::Set, "new") => (HotNewKind::SetNew, 0u16),
            (HotTypeKind::Json, "null") => (HotNewKind::JsonNull, 0u16),
            (HotTypeKind::Json, "array") => (HotNewKind::JsonArray, 0u16),
            (HotTypeKind::Json, "object") => (HotNewKind::JsonObject, 0u16),
            (HotTypeKind::Json, "bool") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::JsonBool, self.expect_reg(av)?)
            }
            (HotTypeKind::Json, "int") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::JsonInt, self.expect_reg(av)?)
            }
            (HotTypeKind::Json, "str") => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                (HotNewKind::JsonStr, self.expect_reg(av)?)
            }
            _ => return Err(format!("unknown std::hot constructor '{hk:?}::{member}'")),
        };

        let hlid = self.mb.lb.intern_ty(expr_ty)?;
        let dst = self.alloc_reg(RegTy::HotHandle(hlid));
        self.emit_rrr(Opcode::HotNew, kind as u8, dst, arg_reg, 0, line);
        Ok(MirVal::Reg(dst))
    }

    fn lower_hot_strbuf_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let hr = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotLen, 1, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "push_str" | "push_byte" => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ar = self.expect_reg(av)?;
                let op = if method == "push_str" {
                    HotStrBufOp::PushStr
                } else {
                    HotStrBufOp::PushByte
                };
                self.emit_rrr(Opcode::HotStrBufOp, op as u8, 0, hr, ar, line);
                Ok(MirVal::Unit)
            }
            "clear" => {
                self.emit_rrr(Opcode::HotClear, 0, 0, hr, 0, line);
                Ok(MirVal::Unit)
            }
            "as_str" => {
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::HotStrBufOp, HotStrBufOp::AsStr as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown std::hot::StrBuf method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_hot_list_method(
        &mut self,
        elem: &Ty,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let hr = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotLen, 1, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "push" => {
                let av = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ar = self.emit_hot_arg_into_next_reg(av, elem, line)?.unwrap_or(0);
                self.emit_rrr(Opcode::HotListOp, HotListOp::Push as u8, 0, hr, ar, line);
                Ok(MirVal::Unit)
            }
            "pop" => {
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::HotListOp, HotListOp::Pop as u8, dp, hr, 0, line);
                Ok(out_val)
            }
            "get" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ir = self.expect_reg(iv)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::HotListOp, HotListOp::Get as u8, dp, hr, ir, line);
                Ok(out_val)
            }
            "set" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let vv = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                // `HotListOp::Set` 要求 `pair_base` 为 U64 下标，若元素非 Unit 则紧随 `pair_base + 1`
                let pair_base = self.alloc_reg(RegTy::U64);
                let idx_src = self.expect_reg(iv)?;
                self.emit_rrr(Opcode::Mov, 0, pair_base, idx_src, 0, line);
                let _ = self.emit_hot_arg_into_next_reg(vv, elem, line)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotListOp, HotListOp::Set as u8, dst, hr, pair_base, line);
                Ok(MirVal::Reg(dst))
            }
            "clear" => {
                self.emit_rrr(Opcode::HotClear, 0, 0, hr, 0, line);
                Ok(MirVal::Unit)
            }
            _ => Err(format!("unknown std::hot::List method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_hot_map_method(
        &mut self,
        k_ty: &Ty,
        v_ty: &Ty,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let hr = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotLen, 1, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "insert" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let vv = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                let kr = self.emit_hot_arg_into_next_reg(kv, k_ty, line)?;
                let vr = self.emit_hot_arg_into_next_reg(vv, v_ty, line)?;
                let kv_base = kr.or(vr).unwrap_or(0);
                self.emit_rrr(Opcode::HotMapOp, HotMapOp::Insert as u8, dp, hr, kv_base, line);
                Ok(out_val)
            }
            "get" | "remove" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let kr = self.emit_hot_arg_into_next_reg(kv, k_ty, line)?.unwrap_or(0);
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                let op = if method == "get" {
                    HotMapOp::Get
                } else {
                    HotMapOp::Remove
                };
                self.emit_rrr(Opcode::HotMapOp, op as u8, dp, hr, kr, line);
                Ok(out_val)
            }
            "contains_key" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let kr = self.emit_hot_arg_into_next_reg(kv, k_ty, line)?.unwrap_or(0);
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(
                    Opcode::HotMapOp,
                    HotMapOp::ContainsKey as u8,
                    dst,
                    hr,
                    kr,
                    line,
                );
                Ok(MirVal::Reg(dst))
            }
            "clear" => {
                self.emit_rrr(Opcode::HotClear, 0, 0, hr, 0, line);
                Ok(MirVal::Unit)
            }
            "keys" => {
                let list_lid = self.mb.lb.intern_ty(&Ty::HotList(Box::new(k_ty.clone())))?;
                let dst = self.alloc_reg(RegTy::HotHandle(list_lid));
                self.emit_rrr(Opcode::HotMapOp, HotMapOp::Keys as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown std::hot::Map method '{method}'")),
        }
    }

    fn lower_hot_set_method(
        &mut self,
        elem: &Ty,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let hr = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotLen, 1, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "insert" | "contains" | "remove" => {
                let ev = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let er = self.emit_hot_arg_into_next_reg(ev, elem, line)?.unwrap_or(0);
                let op = match method {
                    "insert" => HotSetOp::Insert,
                    "contains" => HotSetOp::Contains,
                    _ => HotSetOp::Remove,
                };
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotSetOp, op as u8, dst, hr, er, line);
                Ok(MirVal::Reg(dst))
            }
            "clear" => {
                self.emit_rrr(Opcode::HotClear, 0, 0, hr, 0, line);
                Ok(MirVal::Unit)
            }
            "to_list" => {
                let list_lid = self.mb.lb.intern_ty(&Ty::HotList(Box::new(elem.clone())))?;
                let dst = self.alloc_reg(RegTy::HotHandle(list_lid));
                self.emit_rrr(Opcode::HotSetOp, HotSetOp::ToList as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown std::hot::Set method '{method}'")),
        }
    }

    fn lower_hot_json_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let hr = self.expect_reg(rv)?;
        match method {
            "stringify" => {
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::Stringify as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_null" => {
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::IsNull as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "as_bool" | "as_i64" | "as_decimal_str" | "as_str" => {
                let jop = match method {
                    "as_bool" => HotJsonOp::AsBool,
                    "as_i64" => HotJsonOp::AsI64,
                    "as_decimal_str" => HotJsonOp::AsDecimalStr,
                    _ => HotJsonOp::AsStr,
                };
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::HotJsonOp, jop as u8, dp, hr, 0, line);
                Ok(out_val)
            }
            "get_index" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ir = self.expect_reg(iv)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::GetIndex as u8, dp, hr, ir, line);
                Ok(out_val)
            }
            "get_field" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let kr = self.expect_reg(kv)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::GetField as u8, dp, hr, kr, line);
                Ok(out_val)
            }
            "push" => {
                let vv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let vr = self.expect_reg(vv)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::Push as u8, dst, hr, vr, line);
                Ok(MirVal::Reg(dst))
            }
            "set_field" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let vv = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let kv_base = self.emit_hot_arg_into_next_reg(kv, &Ty::Str, line)?.unwrap();
                let _ = self.emit_hot_arg_into_next_reg(vv, &Ty::HotJson, line)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(
                    Opcode::HotJsonOp,
                    HotJsonOp::SetField as u8,
                    dst,
                    hr,
                    kv_base,
                    line,
                );
                Ok(MirVal::Reg(dst))
            }
            "remove_field" => {
                let kv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let kr = self.expect_reg(kv)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(
                    Opcode::HotJsonOp,
                    HotJsonOp::RemoveField as u8,
                    dst,
                    hr,
                    kr,
                    line,
                );
                Ok(MirVal::Reg(dst))
            }
            "keys" => {
                let list_lid = self.mb.lb.intern_ty(&Ty::HotList(Box::new(Ty::Str)))?;
                let dst = self.alloc_reg(RegTy::HotHandle(list_lid));
                self.emit_rrr(Opcode::HotJsonOp, HotJsonOp::Keys as u8, dst, hr, 0, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown std::hot::Json method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_array_method(
        &mut self,
        elem: &Ty,
        cap: usize,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        match method {
            "len" => {
                // 保持副作用（若 receiver 为函数调用等）
                let _ = self.lower_base_ptr(receiver, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let r = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, r, cap as u32, line);
                Ok(MirVal::Reg(r))
            }
            "as_slice" => {
                let (bp, _, _) = self.lower_base_ptr(receiver, false)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let elid = self.mb.lb.intern_ty(elem)?;
                let dst = self.alloc_reg(RegTy::Slice(elid));
                self.emit_ptr_off(Opcode::ArrayAsSlice, dst, bp, cap as u32, line);
                Ok(MirVal::Reg(dst))
            }
            "slice" => {
                let drecv = self.lower_deferred_place(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ev = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let elid = self.mb.lb.intern_ty(elem)?;
                let sl = self.alloc_reg(RegTy::Slice(elid));
                self.emit_ptr_off(Opcode::ArrayAsSlice, sl, bp, cap as u32, line);
                let pair_base = self.alloc_reg(RegTy::U64);
                let pair_hi = self.alloc_reg(RegTy::U64);
                let sr = self.expect_reg(sv)?;
                let er = self.expect_reg(ev)?;
                self.emit_rrr(Opcode::Mov, 0, pair_base, sr, 0, line);
                self.emit_rrr(Opcode::Mov, 0, pair_hi, er, 0, line);
                let dst = self.alloc_reg(RegTy::OptSlice(elid));
                self.emit_rrr(Opcode::SliceSub, 0, dst, sl, pair_base, line);
                Ok(MirVal::Reg(dst))
            }
            "get" => {
                let drecv = self.lower_deferred_place(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let ir = self.expect_reg(iv)?;
                let cap_r = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, cap_r, cap as u32, line);
                self.emit_checked_elem_get(bp, cap_r, ir, elem, expr_ty, dst_slot, line)
            }
            "set" => {
                let drecv = self.lower_deferred_place(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let vv = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, true, line)?;
                let ir = self.expect_reg(iv)?;
                let cap_r = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, cap_r, cap as u32, line);
                let ok_r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, ok_r, 0, line);
                let oob_p = self.cur_pc();
                self.emit_br(Opcode::JmpIfGeU64, 0, ir, cap_r, line);
                let elid = self.mb.lb.intern_ty(elem)?;
                let ep = self.alloc_reg(RegTy::MutPtr(elid));
                self.emit_rrr(Opcode::ElemMutPtr, 0, ep, bp, ir, line);
                self.copy_val_to_mem(ep, elid, vv, line)?;
                self.emit_ri(Opcode::ConstBool, 0, ok_r, 1, line);
                let end_pc = self.cur_pc();
                self.patch_br(oob_p, end_pc);
                Ok(MirVal::Reg(ok_r))
            }
            _ => Err(format!("unknown Array method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_slice_method(
        &mut self,
        elem: &Ty,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let rv = self.lower_expr_val(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let sl = self.expect_reg(rv)?;
        match method {
            "len" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SliceLen, 0, dst, sl, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let len = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SliceLen, 0, len, sl, 0, line);
                let z = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, z, 0, line);
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::CmpU64, CmpCond::Eq as u8, dst, len, z, line);
                Ok(MirVal::Reg(dst))
            }
            "slice" => {
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ev = self.lower_expr_val(&args[1])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let elid = self.mb.lb.intern_ty(elem)?;
                let p0 = self.alloc_reg(RegTy::U64);
                let p1 = self.alloc_reg(RegTy::U64);
                let sr = self.expect_reg(sv)?;
                let er = self.expect_reg(ev)?;
                self.emit_rrr(Opcode::Mov, 0, p0, sr, 0, line);
                self.emit_rrr(Opcode::Mov, 0, p1, er, 0, line);
                let dst = self.alloc_reg(RegTy::OptSlice(elid));
                self.emit_rrr(Opcode::SliceSub, 0, dst, sl, p0, line);
                Ok(MirVal::Reg(dst))
            }
            "get" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ir = self.expect_reg(iv)?;
                let len_r = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SliceLen, 0, len_r, sl, 0, line);
                self.emit_checked_elem_get(sl, len_r, ir, elem, expr_ty, dst_slot, line)
            }
            _ => Err(format!("unknown Slice method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_checked_elem_get(
        &mut self,
        base_reg: u16,
        len_reg: u16,
        idx_reg: u16,
        elem: &Ty,
        opt_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let olid = self.mb.lb.intern_ty(opt_ty)?;
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, 0, line); // 默认 None
        let oob_p = self.cur_pc();
        self.emit_br(Opcode::JmpIfGeU64, 0, idx_reg, len_reg, line);
        let elid = self.mb.lb.intern_ty(elem)?;
        let ep = self.alloc_reg(RegTy::ConstPtr(elid));
        self.emit_rrr(Opcode::ElemConstPtr, 0, ep, base_reg, idx_reg, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, 1, line);
        if self.mb.lb.layouts[elid as usize].is_leaf() {
            let v = self.load_leaf_from_ptr(ep, elid, line)?;
            self.emit_ptr_var(Opcode::VariantStoreField, v, dp, 1, 0, line);
        } else {
            self.emit_ptr_var(Opcode::VariantStoreField, ep, dp, 1, 0, line);
        }
        let end_pc = self.cur_pc();
        self.patch_br(oob_p, end_pc);
        Ok(out_val)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fixed_str_method(
        &mut self,
        cap: usize,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let drecv = self.lower_deferred_place(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        match method {
            "len" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::FixedStrLen, 0, dst, bp, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "cap" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, dst, cap as u32, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let len = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::FixedStrLen, 0, len, bp, 0, line);
                let z = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, z, 0, line);
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::CmpU64, CmpCond::Eq as u8, dst, len, z, line);
                Ok(MirVal::Reg(dst))
            }
            "byte_at" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let ir = self.expect_reg(iv)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::FixedStrByteAt, 0, dp, bp, ir, line);
                Ok(out_val)
            }
            "to_ascii_uppercase" => {
                let (bp, lid, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                self.emit_rrr(Opcode::FixedStrToUpper, 0, dp, bp, 0, line);
                Ok(out_val)
            }
            "eq_str" => {
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let sr = self.expect_reg(sv)?;
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::FixedStrEqStr, 0, dst, bp, sr, line);
                Ok(MirVal::Reg(dst))
            }
            _ => Err(format!("unknown FixedStr method '{method}'")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_ringbuf_method(
        &mut self,
        elem: &Ty,
        cap: usize,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let drecv = self.lower_deferred_place(receiver)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        match method {
            "len" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::RingBufLen, 0, dst, bp, 0, line);
                Ok(MirVal::Reg(dst))
            }
            "cap" => {
                let dst = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, dst, cap as u32, line);
                Ok(MirVal::Reg(dst))
            }
            "is_empty" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let len = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::RingBufLen, 0, len, bp, 0, line);
                let z = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, z, 0, line);
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::CmpU64, CmpCond::Eq as u8, dst, len, z, line);
                Ok(MirVal::Reg(dst))
            }
            "is_full" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let len = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::RingBufLen, 0, len, bp, 0, line);
                let c = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, c, cap as u32, line);
                let dst = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::CmpU64, CmpCond::Eq as u8, dst, len, c, line);
                Ok(MirVal::Reg(dst))
            }
            "get" => {
                let iv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let ir = self.expect_reg(iv)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::RingBufGet, 0, dp, bp, ir, line);
                Ok(out_val)
            }
            "last" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, false, line)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::RingBufLast, 0, dp, bp, 0, line);
                Ok(out_val)
            }
            "pop_front" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, true, line)?;
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::RingBufPopFront, 0, dp, bp, 0, line);
                Ok(out_val)
            }
            "clear" => {
                let (bp, _, _) = self.materialize_deferred_place(&drecv, true, line)?;
                self.emit_rrr(Opcode::RingBufClear, 0, 0, bp, 0, line);
                Ok(MirVal::Unit)
            }
            "push_overwrite" | "try_push" => {
                let vv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let (bp, _, _) = self.materialize_deferred_place(&drecv, true, line)?;
                let elid = self.mb.lb.intern_ty(elem)?;
                let vr = self.val_as_ringbuf_arg(vv, elid, line)?;
                if method == "push_overwrite" {
                    let olid = self.mb.lb.intern_ty(expr_ty)?;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                    self.emit_rrr(Opcode::RingBufPushOverwrite, 0, dp, bp, vr, line);
                    Ok(out_val)
                } else {
                    let dst = self.alloc_reg(RegTy::Bool);
                    self.emit_rrr(Opcode::RingBufTryPush, 0, dst, bp, vr, line);
                    Ok(MirVal::Reg(dst))
                }
            }
            _ => Err(format!("unknown RingBuf method '{method}'")),
        }
    }

    fn val_as_ringbuf_arg(&mut self, v: MirVal, elid: LayoutId, line: u32) -> Result<u16, String> {
        if self.mb.lb.layouts[elid as usize].is_leaf() {
            match v {
                MirVal::Unit => Ok(self.alloc_reg(RegTy::Void)),
                MirVal::Reg(r) | MirVal::I128(r) => Ok(r),
                _ => Err("RingBuf leaf element arg is not scalar".to_string()),
            }
        } else {
            Ok(self.expect_ptr(v, line)?.0)
        }
    }

    fn emit_const_pattern_cmp(
        &mut self,
        cty: &Ty,
        hv: &jian_vm::vm::HostVal,
        val: MirVal,
        fail_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<(), String> {
        match (cty.strip_refinement(), hv) {
            (Ty::Bool, jian_vm::vm::HostVal::Bool(expected)) => {
                let r = self.expect_reg(val)?;
                let p = self.cur_pc();
                if *expected {
                    self.emit_br(Opcode::BrIfFalse, 0, r, 0, line);
                } else {
                    self.emit_br(Opcode::BrIfTrue, 0, r, 0, line);
                }
                fail_patches.push(p);
                Ok(())
            }
            (Ty::Int { width, .. }, _) => {
                let cval = match hv {
                    jian_vm::vm::HostVal::I128(v) => *v,
                    other => crate::const_eval::host_val_to_i128(other).unwrap_or(0),
                };
                let cv = self.emit_int_const(width, cval, line);
                let ne = self.emit_int_cmp(width, CmpCond::Ne, val, cv, line)?;
                let p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, ne, 0, line);
                fail_patches.push(p);
                Ok(())
            }
            (Ty::Fixed { .. } | Ty::Bps { .. }, jian_vm::vm::HostVal::I64(cval)) => {
                let cv = self.emit_int_const(IntWidth::I64, *cval as i128, line);
                let ne = self.emit_int_cmp(IntWidth::I64, CmpCond::Ne, val, cv, line)?;
                let p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, ne, 0, line);
                fail_patches.push(p);
                Ok(())
            }
            _ => Err(format!("unsupported const pattern type '{cty}'")),
        }
    }

    fn lower_const_ref(
        &mut self,
        const_key: &str,
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let cd = self
            .mb
            .info
            .const_defs
            .get(const_key)
            .ok_or_else(|| format!("missing const definition '{const_key}'"))?;
        let val = cd
            .evaluated
            .clone()
            .ok_or_else(|| format!("const '{const_key}' has no evaluated value"))?;
        self.emit_const_host_val(&val, expr_ty, dst_slot, line)
    }

    fn lower_raw_u8_array(
        &mut self,
        bytes: &[u8],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let arr_lid = self.mb.lb.intern_ty(expr_ty)?;
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, arr_lid, line);
        if bytes.len() > 64 {
            let blob_fn_id = self.mb.get_or_register_embed_blob_fn(arr_lid, bytes);
            let arg_base = self.alloc_reg(RegTy::MutPtr(arr_lid));
            self.emit_rrr(Opcode::Mov, 0, arg_base, dp, 0, line);
            self.emit_call(Opcode::Call, 0, arg_base, blob_fn_id, line);
            return Ok(out_val);
        }
        let u8_lid = self.mb.lb.intern_ty(&Ty::u8())?;
        self.emit_ri(Opcode::ZeroMem, 0, dp, bytes.len() as u32, line);
        let idx_r = self.alloc_reg(RegTy::U64);
        let val_r = self.alloc_reg(RegTy::U8);
        let ep_r = self.alloc_reg(RegTy::MutPtr(u8_lid));
        let mut last_b: Option<u8> = None;
        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 {
                continue;
            }
            self.emit_ri(Opcode::ConstU32Zero, 0, idx_r, i as u32, line);
            if last_b != Some(b) {
                self.emit_ri(Opcode::ConstU32Zero, 0, val_r, b as u32, line);
                last_b = Some(b);
            }
            self.emit_rrr(Opcode::ElemMutPtr, 0, ep_r, dp, idx_r, line);
            self.emit_rrr(Opcode::StoreVal, 0, ep_r, val_r, 0, line);
        }
        Ok(out_val)
    }

    fn emit_const_host_val(
        &mut self,
        val: &jian_vm::vm::HostVal,
        ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        use jian_vm::vm::HostVal;
        let base = ty.strip_refinement();
        match (&base, val) {
            (Ty::Unit, HostVal::Unit) => Ok(MirVal::Unit),
            (Ty::Bool, HostVal::Bool(b)) => {
                let r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, r, u32::from(*b), line);
                Ok(MirVal::Reg(r))
            }
            (Ty::Int { width, .. }, _) => {
                let iv = crate::const_eval::host_val_to_i128(val)
                    .ok_or_else(|| format!("const int value mismatch for {base}"))?;
                Ok(self.emit_int_const(*width, iv, line))
            }
            (Ty::Fixed { .. } | Ty::Bps { .. }, HostVal::I64(raw)) => {
                Ok(self.emit_int_const(IntWidth::I64, *raw as i128, line))
            }
            (Ty::Str, HostVal::Str(s)) => {
                let sid = self.mb.intern_str(s);
                let r = self.alloc_reg(RegTy::Str);
                self.emit_ri(Opcode::ConstStr, 0, r, sid, line);
                Ok(MirVal::Reg(r))
            }
            (Ty::FixedStr(_), HostVal::FixedStr(s)) => {
                let opt_ty = Ty::Option(Box::new(base.clone()));
                let opt_lid = self.mb.lb.intern_ty(&opt_ty)?;
                let opt_slot = self.alloc_frame_slot(opt_lid);
                let opt_ptr = self.alloc_reg(RegTy::MutPtr(opt_lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, opt_ptr, opt_slot, line);
                let sid = self.mb.intern_str(s);
                let sr = self.alloc_reg(RegTy::Str);
                self.emit_ri(Opcode::ConstStr, 0, sr, sid, line);
                self.emit_rrr(Opcode::FixedStrFromStr, 0, opt_ptr, sr, 0, line);
                self.load_variant_field_as_val(opt_ptr, 1, 0, &base, dst_slot, line)
            }
            (Ty::Array(elem_ty, _), HostVal::Array(elems)) => {
                if matches!(elem_ty.strip_refinement(), Ty::Int { width: IntWidth::U8, .. }) {
                    let mut raw_bytes = Vec::with_capacity(elems.len());
                    for e in elems {
                        let HostVal::U8(b) = e else {
                            return Err("expected U8 element in Array<U8, N> const".to_string());
                        };
                        raw_bytes.push(*b);
                    }
                    return self.lower_raw_u8_array(&raw_bytes, &base, dst_slot, line);
                }
                let arr_lid = self.mb.lb.intern_ty(&base)?;
                let elem_lid = self.mb.lb.intern_ty(elem_ty)?;
                let arr_sz = self.mb.lb.layouts[arr_lid as usize].size;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, arr_lid, line);
                self.emit_ri(Opcode::ZeroMem, 0, dp, arr_sz, line);
                for (i, e) in elems.iter().enumerate() {
                    let ev = self.emit_const_host_val(e, elem_ty, None, line)?;
                    let idx_r = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, idx_r, i as u32, line);
                    let ep = self.alloc_reg(RegTy::MutPtr(elem_lid));
                    self.emit_rrr(Opcode::ElemMutPtr, 0, ep, dp, idx_r, line);
                    self.copy_val_to_mem(ep, elem_lid, ev, line)?;
                }
                Ok(out_val)
            }
            (Ty::Struct(sk), HostVal::Record(fvals)) => {
                let slid = self.mb.lb.intern_ty(&base)?;
                let sz = self.mb.lb.layouts[slid as usize].size;
                let field_tys: Vec<Ty> = self
                    .mb
                    .info
                    .structs
                    .get(sk)
                    .map(|sd| sd.fields.iter().map(|(_, t)| t.clone()).collect())
                    .ok_or_else(|| format!("missing struct def '{sk}' for const"))?;
                let field_descs = self.mb.lb.layouts[slid as usize]
                    .product_fields()
                    .ok_or_else(|| format!("struct layout L{slid} missing fields"))?
                    .to_vec();
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, slid, line);
                self.emit_ri(Opcode::ZeroMem, 0, dp, sz, line);
                for ((fd, fty), fv) in field_descs.iter().zip(field_tys.iter()).zip(fvals.iter()) {
                    let mv = self.emit_const_host_val(fv, fty, None, line)?;
                    self.store_product_field(dp, fd.offset, fd.layout_id, mv, line)?;
                }
                Ok(out_val)
            }
            (Ty::Option(inner), HostVal::Sum { tag, fields }) => {
                let olid = self.mb.lb.intern_ty(&base)?;
                let some_lid = match self.mb.lb.layouts[olid as usize].kind {
                    LayoutKind::Option { some_layout, .. } => some_layout,
                    _ => return Err("invalid Option layout for const".to_string()),
                };
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_ri(Opcode::InitVariant, 0, dp, u32::from(*tag), line);
                if *tag == 1 {
                    let fv = fields
                        .first()
                        .ok_or_else(|| "Option::Some const missing payload".to_string())?;
                    let mv = self.emit_const_host_val(fv, inner, None, line)?;
                    self.store_val_into_variant_field(dp, 1, 0, some_lid, mv, line)?;
                }
                Ok(out_val)
            }
            (Ty::Result(ok_ty, err_ty), HostVal::Sum { tag, fields }) => {
                let rlid = self.mb.lb.intern_ty(&base)?;
                let (ok_lid, err_lid) = match self.mb.lb.layouts[rlid as usize].kind {
                    LayoutKind::Result {
                        ok_layout,
                        err_layout,
                        ..
                    } => (ok_layout, err_layout),
                    _ => return Err("invalid Result layout for const".to_string()),
                };
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, rlid, line);
                self.emit_ri(Opcode::InitVariant, 0, dp, u32::from(*tag), line);
                let (fty, flid) = if *tag == 0 {
                    (ok_ty.as_ref(), ok_lid)
                } else {
                    (err_ty.as_ref(), err_lid)
                };
                let fv = fields
                    .first()
                    .ok_or_else(|| "Result const missing payload".to_string())?;
                let mv = self.emit_const_host_val(fv, fty, None, line)?;
                self.store_val_into_variant_field(dp, *tag, 0, flid, mv, line)?;
                Ok(out_val)
            }
            (Ty::Enum(ek), HostVal::Sum { tag, fields }) => {
                let elid = self.mb.lb.intern_ty(&base)?;
                let vfield_tys: Vec<Ty> = self
                    .mb
                    .info
                    .enums
                    .get(ek)
                    .and_then(|ed| ed.variants.get(*tag as usize))
                    .map(|v| match &v.kind {
                        EnumVariantDefKind::Unit => Vec::new(),
                        EnumVariantDefKind::Tuple(ts) => ts.clone(),
                        EnumVariantDefKind::Struct(fs) => fs.iter().map(|(_, t)| t.clone()).collect(),
                    })
                    .ok_or_else(|| format!("enum '{ek}' missing variant #{tag} for const"))?;
                let vfield_descs = match &self.mb.lb.layouts[elid as usize].kind {
                    LayoutKind::Enum { variants, .. } => variants
                        .get(*tag as usize)
                        .ok_or_else(|| format!("enum layout L{elid} missing variant #{tag}"))?
                        .fields
                        .clone(),
                    _ => return Err("invalid Enum layout for const".to_string()),
                };
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, elid, line);
                self.emit_ri(Opcode::InitVariant, 0, dp, u32::from(*tag), line);
                for (fi, ((fd, fty), fv)) in vfield_descs
                    .iter()
                    .zip(vfield_tys.iter())
                    .zip(fields.iter())
                    .enumerate()
                {
                    let mv = self.emit_const_host_val(fv, fty, None, line)?;
                    self.store_val_into_variant_field(dp, *tag, fi as u16, fd.layout_id, mv, line)?;
                }
                Ok(out_val)
            }
            _ => Err(format!("cannot lower const HostVal {val:?} as type '{base}'")),
        }
    }

    // ==================== 构造器、PathCall、数组与 Try (?) ====================

    fn lower_path_value(
        &mut self,
        expr_id: usize,
        path: &[String],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        if path.len() == 2 && path[0] == "Option" && path[1] == "None" {
            if let ValKind::Scalar(RegTy::OptSlice(elid)) = self.mb.val_kind_of(expr_ty)? {
                let dst = self.alloc_reg(RegTy::OptSlice(elid));
                self.emit_ri(Opcode::OptSliceNone, 0, dst, 0, line);
                return Ok(MirVal::Reg(dst));
            }
            let olid = self.mb.lb.intern_ty(expr_ty)?;
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
            self.emit_ri(Opcode::InitVariant, 0, dp, 0, line);
            return Ok(out_val);
        }

        if let Some(ResolvedPathTarget::ConstRef(const_key)) =
            self.mb.info.resolved_paths.get(&expr_id).cloned()
        {
            return self.lower_const_ref(&const_key, expr_ty, dst_slot, line);
        }

        if let Some(ResolvedPathTarget::TypeBytesLen(target_ty)) =
            self.mb.info.resolved_paths.get(&expr_id).cloned()
        {
            let lid = self.mb.lb.intern_ty(&target_ty)?;
            let wire = crate::layout::compute_wire_bytes(&self.mb.lb.layouts, lid)
                .ok_or_else(|| format!("unable to compute wire bytes for {target_ty}"))?
                .max(1);
            return Ok(self.emit_int_const(IntWidth::U64, wire as i128, line));
        }

        let (ekey, vname) = match self.mb.info.resolved_paths.get(&expr_id) {
            Some(ResolvedPathTarget::EnumVariant(ek, vn)) => (ek.clone(), vn.clone()),
            _ => match expr_ty.strip_refinement() {
                Ty::Enum(ek) => (ek, path.last().cloned().unwrap_or_default()),
                _ => return Err(format!("unable to resolve path value '{}'", path.join("::"))),
            },
        };
        let elid = self.mb.lb.intern_ty(&Ty::Enum(ekey))?;
        let vidx = match &self.mb.lb.layouts[elid as usize].kind {
            LayoutKind::Enum { variants, .. } => variants
                .iter()
                .position(|v| v.name == vname)
                .ok_or_else(|| format!("enum missing variant '{vname}'"))?,
            _ => return Err("not an Enum layout".to_string()),
        };
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, elid, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, vidx as u32, line);
        Ok(out_val)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_path_call(
        &mut self,
        expr_id: usize,
        path: &[String],
        args: &[Expr],
        expr_ty: &Ty,
        is_await: bool,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        if let Some(target) = self.mb.info.resolved_methods.get(&expr_id).cloned() {
            let takes_recv = match &target {
                ResolvedMethodTarget::ImplMethod { receiver, .. } => {
                    *receiver != ReceiverKind::None
                }
                ResolvedMethodTarget::BuiltinDeriveOp { method_name, .. } => {
                    !matches!(method_name.as_str(), "from_json" | "from_bytes")
                }
                ResolvedMethodTarget::IterOp { .. } => true,
                ResolvedMethodTarget::GenericTraitMethod { receiver, .. } => {
                    *receiver != ReceiverKind::None
                }
            };
            let (recv_opt, rest_args) = if takes_recv {
                (args.first(), args.get(1..).unwrap_or(&[]))
            } else {
                (None, args)
            };
            return self.lower_resolved_method_target(
                &target, recv_opt, rest_args, expr_ty, dst_slot, line,
            );
        }

        if let Some(target) = self.mb.info.resolved_paths.get(&expr_id).cloned() {
            match target {
                ResolvedPathTarget::FnCall(fn_key) | ResolvedPathTarget::MonoFnCall(fn_key) => {
                    return self.lower_fn_call_by_key(&fn_key, args, is_await, dst_slot, line);
                }
                ResolvedPathTarget::StdHotCtor(hk, member) => {
                    return self.lower_std_hot_ctor(hk, &member, args, expr_ty, dst_slot, line);
                }
                ResolvedPathTarget::BuiltinAssoc(ukey, mem) => {
                    let av = self.lower_expr_val(&args[0])?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    if mem == "from_raw" || mem == "new" {
                        return Ok(av);
                    }
                    if mem == "from_int" {
                        let scale = self.mb.info.units.get(&ukey).map_or(8, |u| u.scale);
                        let olid = self.mb.lb.intern_ty(expr_ty)?;
                        let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                        let r = self.expect_reg(av)?;
                        self.emit_rrr(Opcode::FixedFromInt, scale, dp, r, 0, line);
                        return Ok(out_val);
                    }
                }
                ResolvedPathTarget::EnumVariant(ekey, vname) => {
                    let elid = self.mb.lb.intern_ty(&Ty::Enum(ekey))?;
                    let (vidx, vfields) = match &self.mb.lb.layouts[elid as usize].kind {
                        LayoutKind::Enum { variants, .. } => {
                            let idx = variants
                                .iter()
                                .position(|v| v.name == vname)
                                .ok_or_else(|| format!("enum missing variant '{vname}'"))?;
                            (idx, variants[idx].fields.clone())
                        }
                        _ => return Err("not an Enum layout".to_string()),
                    };
                    let mut vals = Vec::with_capacity(args.len());
                    for a in args {
                        let v = self.lower_expr_val(a)?;
                        if self.terminated {
                            return Ok(MirVal::Unit);
                        }
                        vals.push(v);
                    }
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, elid, line);
                    self.emit_ri(Opcode::InitVariant, 0, dp, vidx as u32, line);
                    for (fi, (fd, v)) in vfields.iter().zip(vals).enumerate() {
                        self.store_val_into_variant_field(
                            dp,
                            vidx as u16,
                            fi as u16,
                            fd.layout_id,
                            v,
                            line,
                        )?;
                    }
                    return Ok(out_val);
                }
                _ => {}
            }
        }

        let head = path.first().map_or("", String::as_str);
        let member = path.last().map_or("", String::as_str);

        // Option::Some(v)
        if head == "Option" && member == "Some" {
            let v = self.lower_expr_val(&args[0])?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            if let ValKind::Scalar(RegTy::OptSlice(elid)) = self.mb.val_kind_of(expr_ty)? {
                let sr = self.expect_reg(v)?;
                let dst = self.alloc_reg(RegTy::OptSlice(elid));
                self.emit_rrr(Opcode::OptSliceSome, 0, dst, sr, 0, line);
                return Ok(MirVal::Reg(dst));
            }
            let olid = self.mb.lb.intern_ty(expr_ty)?;
            let some_lid = match self.mb.lb.layouts[olid as usize].kind {
                LayoutKind::Option { some_layout, .. } => some_layout,
                _ => return Err("invalid Option layout".to_string()),
            };
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
            self.emit_ri(Opcode::InitVariant, 0, dp, 1, line);
            self.store_val_into_variant_field(dp, 1, 0, some_lid, v, line)?;
            return Ok(out_val);
        }

        // Result::Ok(v) / Result::Err(e)
        if head == "Result" && (member == "Ok" || member == "Err") {
            let v = self.lower_expr_val(&args[0])?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let rlid = self.mb.lb.intern_ty(expr_ty)?;
            let (ok_lid, err_lid) = match self.mb.lb.layouts[rlid as usize].kind {
                LayoutKind::Result {
                    ok_layout,
                    err_layout,
                    ..
                } => (ok_layout, err_layout),
                _ => return Err("invalid Result layout".to_string()),
            };
            let (vidx, flid) = if member == "Ok" {
                (0u16, ok_lid)
            } else {
                (1u16, err_lid)
            };
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, rlid, line);
            self.emit_ri(Opcode::InitVariant, 0, dp, vidx as u32, line);
            self.store_val_into_variant_field(dp, vidx, 0, flid, v, line)?;
            return Ok(out_val);
        }

        // 整数无损扩宽 / 安全收窄：T::from / T::try_from
        if let Some(dst_w) = IntWidth::from_type_name(head) {
            let src_ty = self
                .mb
                .info
                .expr_tys
                .get(&args[0].id)
                .cloned()
                .unwrap_or_else(Ty::i64);
            let src_w = match src_ty.strip_refinement() {
                Ty::Int { width, .. } => width,
                _ => IntWidth::I64,
            };
            let v = self.lower_expr_val(&args[0])?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let sr = if src_w == IntWidth::I128 {
                self.expect_i128(v)?
            } else {
                self.expect_reg(v)?
            };
            let aux = (int_width_to_code(src_w) << 4) | int_width_to_code(dst_w);
            if member == "from" {
                if dst_w == IntWidth::I128 {
                    let dst = self.alloc_i128_pair();
                    self.emit_rrr(Opcode::IntWiden, aux, dst, sr, 0, line);
                    return Ok(MirVal::I128(dst));
                } else {
                    let dst = self.alloc_reg(RegTy::from_int_width(dst_w));
                    self.emit_rrr(Opcode::IntWiden, aux, dst, sr, 0, line);
                    return Ok(MirVal::Reg(dst));
                }
            }
            if member == "try_from" {
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                self.emit_rrr(Opcode::IntTryNarrow, aux, dp, sr, 0, line);
                return Ok(out_val);
            }
        }

        // FixedStr::<N>::empty / from_str / from_ascii
        if head == "FixedStr" {
            match member {
                "empty" => {
                    let lid = self.mb.lb.intern_ty(expr_ty)?;
                    let sz = self.mb.lb.layouts[lid as usize].size;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                    self.emit_ri(Opcode::ZeroMem, 0, dp, sz, line);
                    return Ok(out_val);
                }
                "from_str" => {
                    let sv = self.lower_expr_val(&args[0])?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let sr = self.expect_reg(sv)?;
                    let olid = self.mb.lb.intern_ty(expr_ty)?;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                    self.emit_rrr(Opcode::FixedStrFromStr, 0, dp, sr, 0, line);
                    return Ok(out_val);
                }
                "from_ascii" => {
                    let sv = self.lower_expr_val(&args[0])?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    let sr = self.expect_reg(sv)?;
                    let olid = self.mb.lb.intern_ty(expr_ty)?;
                    let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                    self.emit_rrr(Opcode::FixedStrFromAscii, 0, dp, sr, 0, line);
                    return Ok(out_val);
                }
                _ => {}
            }
        }

        // RingBuf::<T, N>::new()
        if head == "RingBuf" && member == "new" {
            let lid = self.mb.lb.intern_ty(expr_ty)?;
            let sz = self.mb.lb.layouts[lid as usize].size;
            let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
            self.emit_ri(Opcode::ZeroMem, 0, dp, sz, line);
            return Ok(out_val);
        }

        // 内置定点 Price/Qty/Notional::from_raw / from_int（未写入 resolved_paths 时的回退）
        if matches!(head, "Price" | "Qty" | "Notional") {
            let av = self.lower_expr_val(&args[0])?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            if member == "from_raw" || member == "new" {
                return Ok(av);
            }
            if member == "from_int" {
                let olid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, olid, line);
                let r = self.expect_reg(av)?;
                self.emit_rrr(Opcode::FixedFromInt, 8, dp, r, 0, line);
                return Ok(out_val);
            }
        }

        Err(format!("unable to lower qualified call '{}'", path.join("::")))
    }

    fn lower_struct_lit(
        &mut self,
        expr_id: usize,
        _name: &str,
        fields: &[(String, Expr, crate::diag::Span)],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let lid = match self.mb.info.resolved_paths.get(&expr_id).cloned() {
            Some(ResolvedPathTarget::StructCtor(k)) => self.mb.lb.intern_ty(&Ty::Struct(k))?,
            Some(ResolvedPathTarget::StateBlockCtor(k)) => {
                self.mb.lb.intern_ty(&Ty::StateBlock(k))?
            }
            _ => self.mb.lb.intern_ty(expr_ty)?,
        };
        // 按源码声明顺序先求值所有字段表达式，再物化目标槽写入（满足左到右求值且零指针跨 await）
        let mut evaluated = Vec::with_capacity(fields.len());
        for (fnm, fexpr, _) in fields {
            let v = self.lower_expr_val(fexpr)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            evaluated.push((fnm.as_str(), v));
        }
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
        let sz = self.mb.lb.layouts[lid as usize].size;
        self.emit_ri(Opcode::ZeroMem, 0, dp, sz, line);
        let pfields = self.mb.lb.layouts[lid as usize]
            .product_fields()
            .ok_or_else(|| format!("L{lid} is not a product type"))?
            .to_vec();
        for (fnm, v) in evaluated {
            if let Some(fd) = pfields.iter().find(|f| f.name == fnm) {
                self.store_product_field(dp, fd.offset, fd.layout_id, v, line)?;
            }
        }
        Ok(out_val)
    }

    fn lower_path_struct(
        &mut self,
        expr_id: usize,
        path: &[String],
        fields: &[(String, Expr, crate::diag::Span)],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        if let Some(target) = self.mb.info.resolved_paths.get(&expr_id).cloned() {
            match target {
                ResolvedPathTarget::StructCtor(_) | ResolvedPathTarget::StateBlockCtor(_) => {
                    return self.lower_struct_lit(expr_id, "", fields, expr_ty, dst_slot, line);
                }
                ResolvedPathTarget::EnumVariant(k, vname) => {
                    let lid = self.mb.lb.intern_ty(&Ty::Enum(k))?;
                    return self.lower_sum_struct_ctor(lid, &vname, fields, dst_slot, line);
                }
                ResolvedPathTarget::StateMachineInit(k, sname) => {
                    let lid = self.mb.lb.intern_ty(&Ty::StateMachine(k))?;
                    return self.lower_sum_struct_ctor(lid, &sname, fields, dst_slot, line);
                }
                ResolvedPathTarget::StateMachineEventCtor(k, ename) => {
                    let lid = self.mb.lb.intern_ty(&Ty::StateMachineEvent(k))?;
                    return self.lower_sum_struct_ctor(lid, &ename, fields, dst_slot, line);
                }
                ResolvedPathTarget::StateMachineErrorCtor(k, err_name) => {
                    let lid = self.mb.lb.intern_ty(&Ty::StateMachineError(k))?;
                    return self.lower_sm_error_ctor(lid, &err_name, fields, dst_slot, line);
                }
                _ => {}
            }
        }
        let tail = path.last().map_or("", String::as_str);
        let lid = self.mb.lb.intern_ty(expr_ty)?;
        match &self.mb.lb.layouts[lid as usize].kind {
            LayoutKind::Struct { .. } | LayoutKind::StateBlock { .. } => {
                self.lower_struct_lit(expr_id, tail, fields, expr_ty, dst_slot, line)
            }
            LayoutKind::StateMachineError { .. } => {
                self.lower_sm_error_ctor(lid, tail, fields, dst_slot, line)
            }
            _ => self.lower_sum_struct_ctor(lid, tail, fields, dst_slot, line),
        }
    }

    fn lower_sum_struct_ctor(
        &mut self,
        sum_lid: LayoutId,
        var_name: &str,
        fields: &[(String, Expr, crate::diag::Span)],
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let (vidx, vfields) = match &self.mb.lb.layouts[sum_lid as usize].kind {
            LayoutKind::Enum { variants, .. }
            | LayoutKind::StateMachine { variants, .. }
            | LayoutKind::StateMachineEvent { variants, .. } => {
                let idx = variants
                    .iter()
                    .position(|v| v.name == var_name)
                    .ok_or_else(|| format!("sum L{sum_lid} missing variant '{var_name}'"))?;
                (idx, variants[idx].fields.clone())
            }
            _ => return Err(format!("L{sum_lid} is not a named-variant sum type")),
        };
        let mut evaluated = Vec::with_capacity(fields.len());
        for (fnm, fexpr, _) in fields {
            let v = self.lower_expr_val(fexpr)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            evaluated.push((fnm.as_str(), v));
        }
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, sum_lid, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, vidx as u32, line);
        for (fnm, v) in evaluated {
            if let Some((fi, fd)) = vfields.iter().enumerate().find(|(_, f)| f.name == fnm) {
                self.store_val_into_variant_field(
                    dp,
                    vidx as u16,
                    fi as u16,
                    fd.layout_id,
                    v,
                    line,
                )?;
            }
        }
        Ok(out_val)
    }

    fn lower_sm_error_ctor(
        &mut self,
        err_lid: LayoutId,
        var_name: &str,
        fields: &[(String, Expr, crate::diag::Span)],
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let vidx: u16 = match var_name {
            "Denied" => 0,
            "TerminalState" => 1,
            "NoMatchingGuard" => 2,
            _ => return Err(format!("unknown StateMachineError variant '{var_name}'")),
        };
        let str_lid = match self.mb.lb.layouts[err_lid as usize].kind {
            LayoutKind::StateMachineError { str_layout } => str_layout,
            _ => return Err("not a StateMachineError layout".to_string()),
        };
        let mut evaluated = Vec::with_capacity(fields.len());
        for (fnm, fexpr, _) in fields {
            let v = self.lower_expr_val(fexpr)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            evaluated.push((fnm.as_str(), v));
        }
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, err_lid, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, vidx as u32, line);
        for (fnm, v) in evaluated {
            let fi: u16 = match fnm {
                "state" => 0,
                "event" => 1,
                _ => continue,
            };
            self.store_val_into_variant_field(dp, vidx, fi, str_lid, v, line)?;
        }
        Ok(out_val)
    }

    fn lower_array_lit(
        &mut self,
        elems: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let alid = self.mb.lb.intern_ty(expr_ty)?;
        let elid = match self.mb.lb.layouts[alid as usize].kind {
            LayoutKind::Array { elem_layout, .. } => elem_layout,
            _ => return Err("not an Array layout".to_string()),
        };
        let mut vals = Vec::with_capacity(elems.len());
        for e in elems {
            let v = self.lower_expr_val(e)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            vals.push(v);
        }
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, alid, line);
        let idx_r = self.alloc_reg(RegTy::U64);
        for (i, v) in vals.into_iter().enumerate() {
            self.emit_ri(Opcode::ConstU32Zero, 0, idx_r, i as u32, line);
            let ep = self.alloc_reg(RegTy::MutPtr(elid));
            self.emit_rrr(Opcode::ElemMutPtr, 0, ep, dp, idx_r, line);
            self.copy_val_to_mem(ep, elid, v, line)?;
        }
        Ok(out_val)
    }

    fn lower_array_repeat(
        &mut self,
        init: &Expr,
        count: u32,
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let alid = self.mb.lb.intern_ty(expr_ty)?;
        let elid = match self.mb.lb.layouts[alid as usize].kind {
            LayoutKind::Array { elem_layout, .. } => elem_layout,
            _ => return Err("not an Array layout".to_string()),
        };
        // 严格保证 `init` 仅求值 1 次（闭环 T3-07）
        let init_v = self.lower_expr_val(init)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, alid, line);
        if count == 0 {
            return Ok(out_val);
        }
        let idx_r = self.alloc_reg(RegTy::U64);
        let lim_r = self.alloc_reg(RegTy::U64);
        self.emit_ri(Opcode::ConstU32Zero, 0, idx_r, 0, line);
        self.emit_ri(Opcode::ConstU32Zero, 0, lim_r, count, line);
        let body_pc = self.cur_pc();
        let ep = self.alloc_reg(RegTy::MutPtr(elid));
        self.emit_rrr(Opcode::ElemMutPtr, 0, ep, dp, idx_r, line);
        self.copy_val_to_mem(ep, elid, init_v, line)?;
        let lpc = self.cur_pc();
        self.emit_br(Opcode::LoopIncLtU64, 0, idx_r, lim_r, line);
        self.patch_br(lpc, body_pc);
        Ok(out_val)
    }

    fn lower_try(
        &mut self,
        inner: &Expr,
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let ity = self
            .mb
            .info
            .expr_tys
            .get(&inner.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        let iv = self.lower_expr_val(inner)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }

        // 1. `Option<Slice<T>>?`（闭环 T3-26：`arr.slice(a, b)?` 越界走统一 `ensures` 尾声！）
        if let Ty::Option(ref inner_opt) = ity {
            if matches!(inner_opt.as_ref().strip_refinement(), Ty::Slice(_)) {
                let r = self.expect_reg(iv)?;
                let is_s = self.alloc_reg(RegTy::Bool);
                self.emit_rrr(Opcode::OptSliceIsSome, 0, is_s, r, 0, line);
                let ok_patch = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, is_s, 0, line);
                // None 早返回（写入当前函数 Option::None 返回槽并经由 emit_return_val 走 ensures！）
                let none_val = self.make_none_for_current_fn_ret(line)?;
                self.emit_return_val(none_val, line)?;
                let ok_pc = self.cur_pc();
                self.patch_br(ok_patch, ok_pc);
                self.terminated = false;
                let ValKind::Scalar(srt) = self.mb.val_kind_of(expr_ty)? else {
                    return Err("Option<Slice>? unwrapped type is not Slice".to_string());
                };
                let dst = self.alloc_reg(srt);
                self.emit_rrr(Opcode::OptSliceUnwrap, 0, dst, r, 0, line);
                return Ok(MirVal::Reg(dst));
            }
        }

        // 2. 常规 `Option<T>?`
        if let Ty::Option(_) = ity {
            let (bp, _, _) = self.expect_ptr(iv, line)?;
            let tag = self.alloc_reg(RegTy::U64);
            self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
            let one = self.alloc_reg(RegTy::U64);
            self.emit_ri(Opcode::ConstU32Zero, 0, one, 1, line);
            let ok_patch = self.cur_pc();
            self.emit_br(Opcode::JmpIfEqU64, 0, tag, one, line);
            let none_val = self.make_none_for_current_fn_ret(line)?;
            self.emit_return_val(none_val, line)?;
            let ok_pc = self.cur_pc();
            self.patch_br(ok_patch, ok_pc);
            self.terminated = false;
            return self.load_variant_field_as_val(bp, 1, 0, expr_ty, dst_slot, line);
        }

        // 3. `Result<T, E>?`
        if let Ty::Result(_, err_ty) = ity {
            let (bp, _, _) = self.expect_ptr(iv, line)?;
            let tag = self.alloc_reg(RegTy::U64);
            self.emit_rrr(Opcode::ReadTag, 0, tag, bp, 0, line);
            let zero = self.alloc_reg(RegTy::U64);
            self.emit_ri(Opcode::ConstU32Zero, 0, zero, 0, line);
            let ok_patch = self.cur_pc();
            self.emit_br(Opcode::JmpIfEqU64, 0, tag, zero, line);
            // Err 早返回：提取 Err 值，构造当前函数返回 Result::Err(e)，走 emit_return_val
            let err_val = self.load_variant_field_as_val(bp, 1, 0, &err_ty, None, line)?;
            let ret_rlid = self.mb.lb.intern_ty(&self.ret_ty.clone())?;
            let ret_err_lid = match self.mb.lb.layouts[ret_rlid as usize].kind {
                LayoutKind::Result { err_layout, .. } => err_layout,
                _ => return Err("fn using Result? has non-Result return type".to_string()),
            };
            let (ep, err_out) = self.resolve_target_ptr(None, ret_rlid, line);
            self.emit_ri(Opcode::InitVariant, 0, ep, 1, line);
            self.store_val_into_variant_field(ep, 1, 0, ret_err_lid, err_val, line)?;
            self.emit_return_val(err_out, line)?;
            let ok_pc = self.cur_pc();
            self.patch_br(ok_patch, ok_pc);
            self.terminated = false;
            return self.load_variant_field_as_val(bp, 0, 0, expr_ty, dst_slot, line);
        }

        Err(format!("unsupported `?` on type {ity}"))
    }

    fn make_none_for_current_fn_ret(&mut self, line: u32) -> Result<MirVal, String> {
        let rt = self.ret_ty.clone();
        if let ValKind::Scalar(RegTy::OptSlice(elid)) = self.mb.val_kind_of(&rt)? {
            let dst = self.alloc_reg(RegTy::OptSlice(elid));
            self.emit_ri(Opcode::OptSliceNone, 0, dst, 0, line);
            return Ok(MirVal::Reg(dst));
        }
        let olid = self.mb.lb.intern_ty(&rt)?;
        let (dp, out_val) = self.resolve_target_ptr(None, olid, line);
        self.emit_ri(Opcode::InitVariant, 0, dp, 0, line);
        Ok(out_val)
    }

    pub(crate) fn load_variant_field_as_val(
        &mut self,
        sum_ptr: u16,
        var_idx: u16,
        fld_idx: u16,
        fty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        match self.mb.val_kind_of(fty)? {
            ValKind::Unit => Ok(MirVal::Unit),
            ValKind::Scalar(rt) => {
                let r = self.alloc_reg(rt);
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(MirVal::Reg(r))
            }
            ValKind::I128 => {
                let r = self.alloc_i128_pair();
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(MirVal::I128(r))
            }
            ValKind::Agg(lid) => {
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                self.emit_ptr_var(Opcode::VariantLoadField, dp, sum_ptr, var_idx, fld_idx, line);
                Ok(out_val)
            }
        }
    }

    // ==================== If / Else 表达式与语句 ====================

    fn lower_branch_if_false(
        &mut self,
        cond: &Expr,
        false_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<(), String> {
        if let ExprKind::Binary {
            op: BinaryOp::And,
            left,
            right,
        } = &cond.kind
        {
            self.lower_branch_if_false(left, false_patches, left.span.line as u32)?;
            if self.terminated {
                return Ok(());
            }
            return self.lower_branch_if_false(right, false_patches, right.span.line as u32);
        }
        let cond_v = self.lower_expr_val(cond)?;
        if self.terminated {
            return Ok(());
        }
        let cr = self.expect_reg(cond_v)?;
        let p = self.cur_pc();
        self.emit_br(Opcode::BrIfFalse, 0, cr, 0, line);
        false_patches.push(p);
        Ok(())
    }

    fn lower_if(
        &mut self,
        node: &IfNode,
        expr_ty: Option<&Ty>,
        dst_slot: Option<SlotTarget>,
    ) -> Result<MirVal, String> {
        let line = node.span.line as u32;
        let result_val = self.alloc_merge_carrier(expr_ty, dst_slot)?;

        let mut else_patches = Vec::new();
        self.lower_branch_if_false(&node.cond, &mut else_patches, line)?;
        if self.terminated {
            return Ok(MirVal::Unit);
        }

        // then 分支
        let then_dst = match result_val {
            MirVal::Slot { slot_idx, lid } => Some(SlotTarget::Local { slot_idx, lid }),
            MirVal::Ptr { reg: 0, lid, .. } => Some(SlotTarget::Sret { lid }),
            _ => None,
        };
        let tv = self.lower_block(&node.then_block, then_dst)?;
        let then_term = self.terminated;
        let mut end_patches = Vec::new();
        if !then_term {
            self.write_merge_carrier(result_val, tv, line)?;
            let ep = self.cur_pc();
            self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
            end_patches.push(ep);
        }

        // else 分支
        let else_pc = self.cur_pc();
        for ep in else_patches {
            self.patch_br(ep, else_pc);
        }
        self.terminated = false;
        let else_term = match node.else_branch.as_deref() {
            None => false,
            Some(ElseBranch::Block(b)) => {
                let ev = self.lower_block(b, then_dst)?;
                if !self.terminated {
                    self.write_merge_carrier(result_val, ev, line)?;
                }
                self.terminated
            }
            Some(ElseBranch::ElseIf(inner)) => {
                let ev = self.lower_if(inner, expr_ty, then_dst)?;
                if !self.terminated {
                    self.write_merge_carrier(result_val, ev, line)?;
                }
                self.terminated
            }
        };

        let end_pc = self.cur_pc();
        for ep in end_patches {
            self.patch_jmp(ep, end_pc);
        }
        self.terminated = then_term && else_term;
        Ok(result_val)
    }

    fn alloc_merge_carrier(
        &mut self,
        expr_ty: Option<&Ty>,
        dst_slot: Option<SlotTarget>,
    ) -> Result<MirVal, String> {
        let Some(ty) = expr_ty else {
            return Ok(MirVal::Unit);
        };
        if *ty == Ty::Never || *ty == Ty::Unit {
            return Ok(MirVal::Unit);
        }
        match self.mb.val_kind_of(ty)? {
            ValKind::Unit => Ok(MirVal::Unit),
            ValKind::Scalar(rt) => Ok(MirVal::Reg(self.alloc_reg(rt))),
            ValKind::I128 => Ok(MirVal::I128(self.alloc_i128_pair())),
            ValKind::Agg(lid) => {
                let target = match dst_slot {
                    Some(t) => t,
                    None => SlotTarget::Local {
                        slot_idx: self.alloc_frame_slot(lid),
                        lid,
                    },
                };
                Ok(target.as_mir_val())
            }
        }
    }

    fn write_merge_carrier(
        &mut self,
        carrier: MirVal,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        match (carrier, val) {
            (MirVal::Unit, _) => Ok(()),
            (MirVal::Reg(dst), MirVal::Reg(src)) => {
                if dst != src {
                    self.emit_rrr(Opcode::Mov, 0, dst, src, 0, line);
                }
                Ok(())
            }
            (MirVal::I128(dst), MirVal::I128(src)) => {
                if dst != src {
                    self.emit_rrr(Opcode::MovI128, 0, dst, src, 0, line);
                }
                Ok(())
            }
            (MirVal::Slot { slot_idx: dst_s, lid }, MirVal::Slot { slot_idx: src_s, .. }) => {
                if dst_s != src_s {
                    let dp = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, dp, dst_s, line);
                    self.copy_val_to_mem(dp, lid, val, line)?;
                }
                Ok(())
            }
            (MirVal::Slot { slot_idx: dst_s, lid }, v) => {
                let dp = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, dst_s, line);
                self.copy_val_to_mem(dp, lid, v, line)
            }
            (MirVal::Ptr { reg: dp, lid, .. }, v) => self.copy_val_to_mem(dp, lid, v, line),
            _ => Ok(()),
        }
    }

    // ==================== Match 降级（支持 JumpTable、或模式 P1|P2、Option<Slice> 与 Hotfix 只读嵌套） ====================

    fn lower_match(
        &mut self,
        match_id: usize,
        scrutinee: &Expr,
        arms: &[MatchArm],
        expr_ty: Option<&Ty>,
        dst_slot: Option<SlotTarget>,
    ) -> Result<MirVal, String> {
        let line = scrutinee.span.line as u32;
        let scrut_ty = self
            .mb
            .info
            .expr_tys
            .get(&scrutinee.id)
            .cloned()
            .unwrap_or(Ty::Unit)
            .strip_refinement();
        // 异步函数中禁用 readonly_matches ConstPtr 原地借用，一律走 MirVal::Slot 杜绝 ConstPtr 跨 await 存活！
        let is_readonly = !self.is_async() && self.mb.info.readonly_matches.contains(&match_id);

        // 只读 match 原地借用（绝不把冷态/状态机拷入 Hotfix 栈槽！）
        let scrut_val = if is_readonly && matches!(self.mb.val_kind_of(&scrut_ty)?, ValKind::Agg(_))
        {
            let (bp, lid, _) = self.lower_base_ptr(scrutinee, false)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            let cp = self.ensure_const_ptr(bp, lid, false, line);
            MirVal::Ptr {
                reg: cp,
                lid,
                is_mut: false,
            }
        } else {
            let v = self.lower_expr_val(scrutinee)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            v
        };

        let result_val = self.alloc_merge_carrier(expr_ty, dst_slot)?;
        let res_dst = match result_val {
            MirVal::Slot { slot_idx, lid } => Some(SlotTarget::Local { slot_idx, lid }),
            MirVal::Ptr { reg: 0, lid, .. } => Some(SlotTarget::Sret { lid }),
            _ => None,
        };

        let mut end_patches = Vec::new();
        let mut all_arms_terminated = true;

        // 对 >= 3 变体的纯顶层变体和类型 match 使用 JumpTable O(1) 快速分发！
        let can_use_jt = self.try_lower_match_jump_table(
            match_id,
            &scrut_ty,
            scrut_val,
            arms,
            result_val,
            res_dst,
            line,
            &mut end_patches,
            &mut all_arms_terminated,
        )?;
        if !can_use_jt {
            for arm in arms {
                let arm_line = arm.span.line as u32;
                // 为本臂预分配绑定变量（确保 `P1 | P2` 或模式共享同一套寄存器/槽且 P5 必初始化！）
                let mut bind_tys: Vec<(String, Ty)> = Vec::new();
                if let Some(first_pat) = arm.patterns.first() {
                    self.collect_pattern_bindings(first_pat, &scrut_ty, &mut bind_tys);
                }
                let arm_binds = self.alloc_arm_bindings(&bind_tys, line)?;

                let mut body_entry_patches = Vec::new();
                for pat in &arm.patterns {
                    let mut fail_patches = Vec::new();
                    self.emit_pattern_match(
                        pat,
                        &scrut_ty,
                        scrut_val,
                        &arm_binds,
                        &mut fail_patches,
                        arm_line,
                    )?;
                    let ok_p = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, arm_line);
                    body_entry_patches.push(ok_p);
                    let next_pat_pc = self.cur_pc();
                    for fp in fail_patches {
                        self.patch_fail(fp, next_pat_pc);
                    }
                }
                // 本臂全模式均失配 -> 跳至下一臂
                let next_arm_patch = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, arm_line);

                let body_pc = self.cur_pc();
                for bp in body_entry_patches {
                    self.patch_jmp(bp, body_pc);
                }
                self.terminated = false;
                self.push_scope();
                for (name, lv) in &arm_binds {
                    self.define_var(name, lv.clone());
                }
                let av = self.lower_expr_into(&arm.body, res_dst)?;
                self.pop_scope();
                if !self.terminated {
                    all_arms_terminated = false;
                    self.write_merge_carrier(result_val, av, arm_line)?;
                    let ep = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, arm_line);
                    end_patches.push(ep);
                }
                let after_arm_pc = self.cur_pc();
                self.patch_jmp(next_arm_patch, after_arm_pc);
                self.terminated = false;
            }

            // 穷尽兜底陷阱（精化类型未覆盖值报 RefinementViolation，其余报 Unreachable）
            let fallback_trap = if self.mb.info.refined_match_needs_fallback.contains(&match_id) {
                TrapKind::RefinementViolation
            } else {
                TrapKind::Unreachable
            };
            self.emit_ri(Opcode::Trap, 0, 0, fallback_trap as u32, line);
        }

        let end_pc = self.cur_pc();
        for ep in end_patches {
            self.patch_jmp(ep, end_pc);
        }
        self.terminated = all_arms_terminated;
        Ok(result_val)
    }

    /// 当 match 作用于变体数 >= 3 的和类型且每条模式要么是明确变体要么是通配/绑定时，
    /// 用 `ReadTag` + `JumpTable` 生成 O(1) 分发表，每个变体仅检测命中该变体的候选臂。
    #[allow(clippy::too_many_arguments)]
    fn try_lower_match_jump_table(
        &mut self,
        match_id: usize,
        scrut_ty: &Ty,
        scrut_val: MirVal,
        arms: &[MatchArm],
        result_val: MirVal,
        res_dst: Option<SlotTarget>,
        line: u32,
        end_patches: &mut Vec<usize>,
        all_arms_terminated: &mut bool,
    ) -> Result<bool, String> {
        let sum_lid = match scrut_val {
            MirVal::Ptr { lid, .. } | MirVal::Slot { lid, .. } => lid,
            _ => return Ok(false),
        };
        let Some(vcount) = self.mb.lb.layouts[sum_lid as usize].sum_variant_count() else {
            return Ok(false);
        };
        if vcount < 3 {
            return Ok(false);
        }
        // 为每个变体收集候选 `(arm_idx, pat_idx)`
        let mut per_var: Vec<Vec<(usize, usize)>> = vec![Vec::new(); vcount];
        for (ai, arm) in arms.iter().enumerate() {
            for (pi, pat) in arm.patterns.iter().enumerate() {
                match &pat.kind {
                    PatternKind::Wildcard | PatternKind::Binding(_) => {
                        for bucket in &mut per_var {
                            bucket.push((ai, pi));
                        }
                    }
                    PatternKind::VariantUnit { path }
                    | PatternKind::VariantTuple { path, .. }
                    | PatternKind::VariantStruct { path, .. } => {
                        let vname = path.last().map_or("", String::as_str);
                        let Some(vidx) = self.lookup_sum_variant_idx(sum_lid, vname) else {
                            return Ok(false);
                        };
                        per_var[vidx].push((ai, pi));
                    }
                    _ => return Ok(false),
                }
            }
        }

        // 为每条臂预分配绑定并记录入口补丁，保证每条臂体只生成一份代码（防代码膨胀）
        let mut arm_binds_list = Vec::with_capacity(arms.len());
        for arm in arms {
            let mut btys = Vec::new();
            if let Some(p0) = arm.patterns.first() {
                self.collect_pattern_bindings(p0, scrut_ty, &mut btys);
            }
            arm_binds_list.push(self.alloc_arm_bindings(&btys, arm.span.line as u32)?);
        }
        let mut arm_entry_patches: Vec<Vec<usize>> = vec![Vec::new(); arms.len()];

        let (sum_ptr, _, _) = self.expect_ptr(scrut_val, line)?;
        let tag_r = self.alloc_reg(RegTy::U64);
        self.emit_rrr(Opcode::ReadTag, 0, tag_r, sum_ptr, 0, line);
        let jt_idx = self.mb.jump_tables.len() as u32;
        self.mb.jump_tables.push(vec![0u32; vcount]);
        self.emit_ri(Opcode::JumpTable, 0, tag_r, jt_idx, line);

        let fallback_trap = if self.mb.info.refined_match_needs_fallback.contains(&match_id) {
            TrapKind::RefinementViolation
        } else {
            TrapKind::Unreachable
        };

        for (vidx, candidates) in per_var.iter().enumerate() {
            let vpc = self.cur_pc() as u32;
            self.mb.jump_tables[jt_idx as usize][vidx] = vpc;
            for &(ai, pi) in candidates {
                let pat = &arms[ai].patterns[pi];
                let pline = pat.span.line as u32;
                let mut fail_patches = Vec::new();
                self.emit_pattern_match_known_tag(
                    pat,
                    scrut_ty,
                    scrut_val,
                    Some(vidx as u16),
                    &arm_binds_list[ai],
                    &mut fail_patches,
                    pline,
                )?;
                let jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, pline);
                arm_entry_patches[ai].push(jmp);
                let next_pc = self.cur_pc();
                for fp in fail_patches {
                    self.patch_fail(fp, next_pc);
                }
            }
            self.emit_ri(Opcode::Trap, 0, 0, fallback_trap as u32, line);
        }

        for (ai, arm) in arms.iter().enumerate() {
            if arm_entry_patches[ai].is_empty() {
                continue;
            }
            let body_pc = self.cur_pc();
            for jp in &arm_entry_patches[ai] {
                self.patch_jmp(*jp, body_pc);
            }
            self.terminated = false;
            self.push_scope();
            for (name, lv) in &arm_binds_list[ai] {
                self.define_var(name, lv.clone());
            }
            let av = self.lower_expr_into(&arm.body, res_dst)?;
            self.pop_scope();
            if !self.terminated {
                *all_arms_terminated = false;
                self.write_merge_carrier(result_val, av, arm.span.line as u32)?;
                let ep = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, arm.span.line as u32);
                end_patches.push(ep);
            }
        }
        Ok(true)
    }

    fn alloc_arm_bindings(
        &mut self,
        bind_tys: &[(String, Ty)],
        _line: u32,
    ) -> Result<Vec<(String, LocalVar)>, String> {
        let mut out = Vec::with_capacity(bind_tys.len());
        for (name, ty) in bind_tys {
            let lv = match self.mb.val_kind_of(ty)? {
                ValKind::Unit => LocalVar::Unit,
                ValKind::Scalar(rt) => LocalVar::Reg(self.alloc_reg(rt)),
                ValKind::I128 => LocalVar::I128(self.alloc_i128_pair()),
                ValKind::Agg(lid) => {
                    let has_state = self.mb.lb.layouts[lid as usize].contains_state_or_sm();
                    if self.module_kind == ModuleKind::Hotfix && has_state {
                        LocalVar::ConstPtr {
                            reg: self.alloc_reg(RegTy::ConstPtr(lid)),
                            lid,
                        }
                    } else {
                        LocalVar::Slot {
                            slot_idx: self.alloc_frame_slot(lid),
                            lid,
                        }
                    }
                }
            };
            out.push((name.clone(), lv));
        }
        Ok(out)
    }

    fn collect_pattern_bindings(&self, pat: &Pattern, base_ty: &Ty, out: &mut Vec<(String, Ty)>) {
        let base = base_ty.strip_refinement();
        match &pat.kind {
            PatternKind::Wildcard
            | PatternKind::Bool(_)
            | PatternKind::Scalar(_)
            | PatternKind::ScalarRange { .. }
            | PatternKind::VariantUnit { .. } => {}
            PatternKind::Binding(n) => {
                let pat_key = (self.file.clone(), pat.span.line, pat.span.col, pat.span.end_col);
                if self.mb.info.resolved_pattern_consts.contains_key(&pat_key) {
                    return;
                }
                if !out.iter().any(|(x, _)| x == n) {
                    out.push((n.clone(), base));
                }
            }
            PatternKind::VariantTuple { path, pats } => {
                let vname = path.last().map_or("", String::as_str);
                let sub_tys = self.variant_tuple_field_tys(&base, vname);
                for (p, st) in pats.iter().zip(sub_tys.iter()) {
                    self.collect_pattern_bindings(p, st, out);
                }
            }
            PatternKind::VariantStruct { path, fields, .. } => {
                let vname = path.last().map_or("", String::as_str);
                let fmap = self.named_fields_ty_map(&base, vname);
                for (fnm, fp, _) in fields {
                    if let Some(fty) = fmap.get(fnm) {
                        self.collect_pattern_bindings(fp, fty, out);
                    }
                }
            }
            PatternKind::Struct { fields, .. } => {
                let fmap = self.named_fields_ty_map(&base, "");
                for (fnm, fp, _) in fields {
                    if let Some(fty) = fmap.get(fnm) {
                        self.collect_pattern_bindings(fp, fty, out);
                    }
                }
            }
        }
    }

    fn variant_tuple_field_tys(&self, base: &Ty, vname: &str) -> Vec<Ty> {
        match base {
            Ty::Option(inner) if vname == "Some" => vec![inner.strip_refinement()],
            Ty::Result(ok, _) if vname == "Ok" => vec![ok.strip_refinement()],
            Ty::Result(_, err) if vname == "Err" => vec![err.strip_refinement()],
            Ty::Enum(ek) => self
                .mb
                .info
                .enums
                .get(ek)
                .and_then(|ed| ed.variants.iter().find(|v| v.name == vname))
                .and_then(|v| match &v.kind {
                    EnumVariantDefKind::Tuple(ts) => {
                        Some(ts.iter().map(Ty::strip_refinement).collect())
                    }
                    _ => None,
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn named_fields_ty_map(&self, base: &Ty, vname: &str) -> HashMap<String, Ty> {
        match base {
            Ty::Struct(k) => self
                .mb
                .info
                .structs
                .get(k)
                .map(|sd| {
                    sd.fields
                        .iter()
                        .map(|(n, t)| (n.clone(), t.strip_refinement()))
                        .collect()
                })
                .unwrap_or_default(),
            Ty::StateBlock(k) => self
                .mb
                .info
                .state_blocks
                .get(k)
                .map(|sb| {
                    sb.fields
                        .iter()
                        .map(|(n, t)| (n.clone(), t.strip_refinement()))
                        .collect()
                })
                .unwrap_or_default(),
            Ty::Enum(k) => self
                .mb
                .info
                .enums
                .get(k)
                .and_then(|ed| ed.variants.iter().find(|v| v.name == vname))
                .and_then(|v| match &v.kind {
                    EnumVariantDefKind::Struct(fs) => Some(
                        fs.iter()
                            .map(|(n, t)| (n.clone(), t.strip_refinement()))
                            .collect(),
                    ),
                    _ => None,
                })
                .unwrap_or_default(),
            Ty::StateMachine(k) => self
                .mb
                .info
                .state_machines
                .get(k)
                .and_then(|sm| sm.states.iter().find(|(n, _, _)| n == vname))
                .map(|(_, fs, _)| {
                    fs.iter()
                        .map(|(n, t)| (n.clone(), t.strip_refinement()))
                        .collect()
                })
                .unwrap_or_default(),
            Ty::StateMachineEvent(k) => self
                .mb
                .info
                .state_machines
                .get(k)
                .and_then(|sm| sm.events.iter().find(|(n, _)| n == vname))
                .map(|(_, fs)| {
                    fs.iter()
                        .map(|(n, t)| (n.clone(), t.strip_refinement()))
                        .collect()
                })
                .unwrap_or_default(),
            Ty::StateMachineError(_) => {
                let mut m = HashMap::new();
                m.insert("state".to_string(), Ty::Str);
                if vname != "TerminalState" {
                    m.insert("event".to_string(), Ty::Str);
                }
                m
            }
            _ => HashMap::new(),
        }
    }

    fn lookup_sum_variant_idx(&self, sum_lid: LayoutId, vname: &str) -> Option<usize> {
        match &self.mb.lb.layouts[sum_lid as usize].kind {
            LayoutKind::Option { .. } => match vname {
                "None" => Some(0),
                "Some" => Some(1),
                _ => None,
            },
            LayoutKind::Result { .. } => match vname {
                "Ok" => Some(0),
                "Err" => Some(1),
                _ => None,
            },
            LayoutKind::Enum { variants, .. }
            | LayoutKind::StateMachine { variants, .. }
            | LayoutKind::StateMachineEvent { variants, .. } => {
                variants.iter().position(|v| v.name == vname)
            }
            LayoutKind::StateMachineError { .. } => match vname {
                "Denied" => Some(0),
                "TerminalState" => Some(1),
                "NoMatchingGuard" => Some(2),
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_pattern_scalar_i128(&self, sb: &ScalarBound, base_ty: &Ty) -> (IntWidth, i128) {
        if matches!(sb.kind, ScalarBoundKind::ConstPath(_)) {
            let key = (self.file.clone(), sb.span.line, sb.span.col, sb.span.end_col);
            if let Some((cty, hv)) = self.mb.info.resolved_pattern_consts.get(&key) {
                let w = match cty.strip_refinement() {
                    Ty::Int { width, .. } => width,
                    _ => IntWidth::I64,
                };
                let iv = match hv {
                    jian_vm::vm::HostVal::I128(v) => *v,
                    jian_vm::vm::HostVal::I64(v) => *v as i128,
                    other => crate::const_eval::host_val_to_i128(other).unwrap_or(0),
                };
                return (w, iv);
            }
        }
        match base_ty.strip_refinement() {
            Ty::Int { width, .. } => {
                if let ScalarBoundKind::Int { raw, .. } = sb.kind {
                    (width, fold_signed_u128(sb.neg, raw).unwrap_or(0))
                } else {
                    (width, 0)
                }
            }
            Ty::Bps { .. } => {
                if let ScalarBoundKind::Int { raw, .. } = sb.kind {
                    (IntWidth::I64, fold_signed_u128(sb.neg, raw).unwrap_or(0))
                } else {
                    (IntWidth::I64, 0)
                }
            }
            Ty::Fixed { name, .. } => {
                let scale = self.mb.info.units.get(&name).map_or(8, |u| u.scale);
                let raw_i64 = match &sb.kind {
                    ScalarBoundKind::Int { raw, suffix } => {
                        if suffix.is_none() && *raw == 0 {
                            0
                        } else {
                            parse_fixed_scaled_i64(sb.neg, &raw.to_string(), "", scale).unwrap_or(0)
                        }
                    }
                    ScalarBoundKind::Dec {
                        int_part,
                        frac_part,
                        ..
                    } => parse_fixed_scaled_i64(sb.neg, int_part, frac_part, scale).unwrap_or(0),
                    ScalarBoundKind::ConstPath(_) => 0,
                };
                (IntWidth::I64, raw_i64 as i128)
            }
            _ => (IntWidth::I64, 0),
        }
    }

    fn patch_fail(&mut self, fail_pc: usize, target_pc: usize) {
        let op = Opcode::from_u8(dec_op_raw(self.code[fail_pc])).unwrap();
        if op == Opcode::Jmp {
            self.patch_jmp(fail_pc, target_pc);
        } else {
            self.patch_br(fail_pc, target_pc);
        }
    }

    fn emit_pattern_match(
        &mut self,
        pat: &Pattern,
        base_ty: &Ty,
        val: MirVal,
        arm_binds: &[(String, LocalVar)],
        fail_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<(), String> {
        self.emit_pattern_match_known_tag(pat, base_ty, val, None, arm_binds, fail_patches, line)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_pattern_match_known_tag(
        &mut self,
        pat: &Pattern,
        base_ty: &Ty,
        val: MirVal,
        known_tag: Option<u16>,
        arm_binds: &[(String, LocalVar)],
        fail_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<(), String> {
        let base = base_ty.strip_refinement();
        match &pat.kind {
            PatternKind::Wildcard => Ok(()),
            PatternKind::Binding(name) => {
                let pat_key = (self.file.clone(), pat.span.line, pat.span.col, pat.span.end_col);
                if let Some((cty, hv)) = self.mb.info.resolved_pattern_consts.get(&pat_key).cloned()
                {
                    return self.emit_const_pattern_cmp(&cty, &hv, val, fail_patches, line);
                }
                if let Some((_, lv)) = arm_binds.iter().find(|(n, _)| n == name) {
                    self.write_val_to_local_var(lv, val, line)?;
                }
                Ok(())
            }
            PatternKind::Bool(expected) => {
                let r = self.expect_reg(val)?;
                let p = self.cur_pc();
                if *expected {
                    self.emit_br(Opcode::BrIfFalse, 0, r, 0, line);
                } else {
                    self.emit_br(Opcode::BrIfTrue, 0, r, 0, line);
                }
                fail_patches.push(p);
                Ok(())
            }
            PatternKind::Scalar(sb) => {
                let (w, cval) = self.eval_pattern_scalar_i128(sb, &base);
                let cv = self.emit_int_const(w, cval, line);
                let ne = self.emit_int_cmp(w, CmpCond::Ne, val, cv, line)?;
                let p = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, ne, 0, line);
                fail_patches.push(p);
                Ok(())
            }
            PatternKind::ScalarRange { start, end } => {
                let (w, lo) = self.eval_pattern_scalar_i128(start, &base);
                let (_, hi) = self.eval_pattern_scalar_i128(end, &base);
                let lov = self.emit_int_const(w, lo, line);
                let hiv = self.emit_int_const(w, hi, line);
                let lt = self.emit_int_cmp(w, CmpCond::Lt, val, lov, line)?;
                let p1 = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, lt, 0, line);
                fail_patches.push(p1);
                let gt = self.emit_int_cmp(w, CmpCond::Gt, val, hiv, line)?;
                let p2 = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, gt, 0, line);
                fail_patches.push(p2);
                Ok(())
            }
            PatternKind::VariantUnit { path } => {
                let pat_key = (self.file.clone(), pat.span.line, pat.span.col, pat.span.end_col);
                if let Some((cty, hv)) = self.mb.info.resolved_pattern_consts.get(&pat_key).cloned()
                {
                    return self.emit_const_pattern_cmp(&cty, &hv, val, fail_patches, line);
                }
                let vname = path.last().map_or("", String::as_str);
                // 特判 `Option<Slice<T>>::None`
                if let Ty::Option(ref inner) = base {
                    if matches!(inner.as_ref().strip_refinement(), Ty::Slice(_)) {
                        let r = self.expect_reg(val)?;
                        let is_s = self.alloc_reg(RegTy::Bool);
                        self.emit_rrr(Opcode::OptSliceIsSome, 0, is_s, r, 0, line);
                        let p = self.cur_pc();
                        self.emit_br(Opcode::BrIfTrue, 0, is_s, 0, line);
                        fail_patches.push(p);
                        return Ok(());
                    }
                }
                let (ptr, lid, _) = self.expect_ptr(val, line)?;
                let vidx = self
                    .lookup_sum_variant_idx(lid, vname)
                    .ok_or_else(|| format!("sum L{lid} missing unit variant '{vname}'"))? as u16;
                if known_tag != Some(vidx) {
                    let tag = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::ReadTag, 0, tag, ptr, 0, line);
                    let exp = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, exp, vidx as u32, line);
                    let p = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, exp, line);
                    fail_patches.push(p);
                }
                Ok(())
            }
            PatternKind::VariantTuple { path, pats } => {
                let vname = path.last().map_or("", String::as_str);
                // 特判 `Option<Slice<T>>::Some(p)`
                if let Ty::Option(ref inner) = base {
                    if matches!(inner.as_ref().strip_refinement(), Ty::Slice(_)) {
                        let r = self.expect_reg(val)?;
                        let is_s = self.alloc_reg(RegTy::Bool);
                        self.emit_rrr(Opcode::OptSliceIsSome, 0, is_s, r, 0, line);
                        let p = self.cur_pc();
                        self.emit_br(Opcode::BrIfFalse, 0, is_s, 0, line);
                        fail_patches.push(p);
                        let ValKind::Scalar(srt) = self.mb.val_kind_of(inner)? else {
                            return Err("Option<Slice> inner type is not Slice".to_string());
                        };
                        let unwrapped = self.alloc_reg(srt);
                        self.emit_rrr(Opcode::OptSliceUnwrap, 0, unwrapped, r, 0, line);
                        if let Some(sub_p) = pats.first() {
                            self.emit_pattern_match(
                                sub_p,
                                inner,
                                MirVal::Reg(unwrapped),
                                arm_binds,
                                fail_patches,
                                line,
                            )?;
                        }
                        return Ok(());
                    }
                }
                let (ptr, lid, _) = self.expect_ptr(val, line)?;
                let vidx = self
                    .lookup_sum_variant_idx(lid, vname)
                    .ok_or_else(|| format!("sum L{lid} missing tuple variant '{vname}'"))? as u16;
                if known_tag != Some(vidx) {
                    let tag = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::ReadTag, 0, tag, ptr, 0, line);
                    let exp = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, exp, vidx as u32, line);
                    let p = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, exp, line);
                    fail_patches.push(p);
                }
                let sub_tys = self.variant_tuple_field_tys(&base, vname);
                for (fi, (sub_p, st)) in pats.iter().zip(sub_tys.iter()).enumerate() {
                    if matches!(sub_p.kind, PatternKind::Wildcard) {
                        continue;
                    }
                    let fv = self.extract_variant_field_for_match(ptr, vidx, fi as u16, st, line)?;
                    self.emit_pattern_match(sub_p, st, fv, arm_binds, fail_patches, line)?;
                }
                Ok(())
            }
            PatternKind::VariantStruct { path, fields, .. } => {
                let vname = path.last().map_or("", String::as_str);
                let (ptr, lid, _) = self.expect_ptr(val, line)?;
                // 可能是限定路径的积类型 Struct / StateBlock 模式
                if self.mb.lb.layouts[lid as usize].is_product() {
                    return self.emit_product_pattern_fields(
                        ptr,
                        lid,
                        &base,
                        fields,
                        arm_binds,
                        fail_patches,
                        line,
                    );
                }
                let vidx = self
                    .lookup_sum_variant_idx(lid, vname)
                    .ok_or_else(|| format!("sum L{lid} missing struct variant '{vname}'"))? as u16;
                if known_tag != Some(vidx) {
                    let tag = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::ReadTag, 0, tag, ptr, 0, line);
                    let exp = self.alloc_reg(RegTy::U64);
                    self.emit_ri(Opcode::ConstU32Zero, 0, exp, vidx as u32, line);
                    let p = self.cur_pc();
                    self.emit_br(Opcode::JmpIfNeU64, 0, tag, exp, line);
                    fail_patches.push(p);
                }
                let fmap = self.named_fields_ty_map(&base, vname);
                let field_names: Vec<String> = match &self.mb.lb.layouts[lid as usize].kind {
                    LayoutKind::Enum { variants, .. }
                    | LayoutKind::StateMachine { variants, .. }
                    | LayoutKind::StateMachineEvent { variants, .. } => variants[vidx as usize]
                        .fields
                        .iter()
                        .map(|f| f.name.clone())
                        .collect(),
                    LayoutKind::StateMachineError { .. } => {
                        if vidx == 1 {
                            vec!["state".to_string()]
                        } else {
                            vec!["state".to_string(), "event".to_string()]
                        }
                    }
                    _ => Vec::new(),
                };
                for (fnm, fp, _) in fields {
                    if matches!(fp.kind, PatternKind::Wildcard) {
                        continue;
                    }
                    let Some(fi) = field_names.iter().position(|x| x == fnm) else {
                        continue;
                    };
                    let fty = fmap.get(fnm).cloned().unwrap_or(Ty::Unit);
                    let fv = self.extract_variant_field_for_match(ptr, vidx, fi as u16, &fty, line)?;
                    self.emit_pattern_match(fp, &fty, fv, arm_binds, fail_patches, line)?;
                }
                Ok(())
            }
            PatternKind::Struct { fields, .. } => {
                let (ptr, lid, _) = self.expect_ptr(val, line)?;
                self.emit_product_pattern_fields(
                    ptr,
                    lid,
                    &base,
                    fields,
                    arm_binds,
                    fail_patches,
                    line,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_product_pattern_fields(
        &mut self,
        ptr: u16,
        lid: LayoutId,
        base: &Ty,
        fields: &[(String, Pattern, crate::diag::Span)],
        arm_binds: &[(String, LocalVar)],
        fail_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<(), String> {
        let fmap = self.named_fields_ty_map(base, "");
        let pfields = self.mb.lb.layouts[lid as usize]
            .product_fields()
            .ok_or_else(|| format!("L{lid} is not a product type"))?
            .to_vec();
        for (fnm, fp, _) in fields {
            if matches!(fp.kind, PatternKind::Wildcard) {
                continue;
            }
            let Some(fd) = pfields.iter().find(|f| f.name == *fnm) else {
                continue;
            };
            let fty = fmap.get(fnm).cloned().unwrap_or(Ty::Unit);
            let fv = self.load_product_field(ptr, fd.offset, fd.layout_id, None, line)?;
            self.emit_pattern_match(fp, &fty, fv, arm_binds, fail_patches, line)?;
        }
        Ok(())
    }

    fn extract_variant_field_for_match(
        &mut self,
        sum_ptr: u16,
        var_idx: u16,
        fld_idx: u16,
        fty: &Ty,
        line: u32,
    ) -> Result<MirVal, String> {
        match self.mb.val_kind_of(fty)? {
            ValKind::Unit => Ok(MirVal::Unit),
            ValKind::Scalar(rt) => {
                let r = self.alloc_reg(rt);
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(MirVal::Reg(r))
            }
            ValKind::I128 => {
                let r = self.alloc_i128_pair();
                self.emit_ptr_var(Opcode::VariantLoadField, r, sum_ptr, var_idx, fld_idx, line);
                Ok(MirVal::I128(r))
            }
            ValKind::Agg(fld_lid) => {
                let has_state = self.mb.lb.layouts[fld_lid as usize].contains_state_or_sm();
                if self.module_kind == ModuleKind::Hotfix && has_state {
                    let sum_lid = self.reg_types[sum_ptr as usize]
                        .ptr_layout()
                        .ok_or_else(|| "sum base is not a ptr".to_string())?;
                    let csum = self.ensure_const_ptr(sum_ptr, sum_lid, false, line);
                    let dst = self.alloc_reg(RegTy::ConstPtr(fld_lid));
                    self.emit_ptr_var(Opcode::VariantLoadField, dst, csum, var_idx, fld_idx, line);
                    Ok(MirVal::Ptr {
                        reg: dst,
                        lid: fld_lid,
                        is_mut: false,
                    })
                } else {
                    let (dp, out_val) = self.resolve_target_ptr(None, fld_lid, line);
                    self.emit_ptr_var(Opcode::VariantLoadField, dp, sum_ptr, var_idx, fld_idx, line);
                    Ok(out_val)
                }
            }
        }
    }

    fn write_val_to_local_var(
        &mut self,
        lv: &LocalVar,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        match lv {
            LocalVar::Unit => Ok(()),
            LocalVar::Reg(dst) => {
                let sr = self.expect_reg(val)?;
                if *dst != sr {
                    self.emit_rrr(Opcode::Mov, 0, *dst, sr, 0, line);
                }
                Ok(())
            }
            LocalVar::I128(dst) => {
                let sr = self.expect_i128(val)?;
                if *dst != sr {
                    self.emit_rrr(Opcode::MovI128, 0, *dst, sr, 0, line);
                }
                Ok(())
            }
            LocalVar::Slot { slot_idx, lid } => {
                let dp = self.alloc_reg(RegTy::MutPtr(*lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, *slot_idx, line);
                self.copy_val_to_mem(dp, *lid, val, line)
            }
            LocalVar::ConstPtr { reg: dst, .. } => {
                let (sr, _, _) = self.expect_ptr(val, line)?;
                self.emit_rrr(Opcode::AsConstPtr, 0, *dst, sr, 0, line);
                Ok(())
            }
            LocalVar::MutPtr { reg, lid } => self.copy_val_to_mem(*reg, *lid, val, line),
        }
    }

    // ==================== 局部窥孔融合与函数收尾 ====================

    pub(crate) fn finish(mut self) -> Result<JbcFunc, String> {
        if let Some(err) = self.overflow_error {
            return Err(err);
        }
        // 1. 窥孔融合：`Cmp{I64,U64} + BrIf{True,False}` -> `JmpIf*`
        self.peephole_fuse_cmp_br();
        // 2. 单消费冗余 Mov 折叠（如 `AddI64 tmp, a, b; Mov dst, tmp` -> `AddI64 dst, a, b`）
        self.opt_fold_single_use_movs();
        // 3. 循环不变纯常量与 FrameSlotPtr 外提至函数序言并去重
        self.opt_hoist_loop_invariants();
        // 4. 穿针跳转与 Nop / Jmp +0 清理
        self.opt_thread_jumps_and_strip_nops();
        // 5. 死寄存器紧缩（完整保留参数槽、Call/EffectCall 连续实参窗与 I128/SliceSub 相邻寄存器对）
        self.opt_compact_dead_regs();
        if self.reg_types.len() > crate::jbc::jbc_limits::MAX_REGS_PER_FN {
            return Err(format!(
                "{}: reg_count > {}",
                self.name,
                crate::jbc::jbc_limits::MAX_REGS_PER_FN
            ));
        }
        Ok(JbcFunc {
            name: self.name,
            file: self.file,
            module_kind: self.module_kind,
            fn_flags: self.fn_flags,
            param_reg_slots: self.param_reg_slots,
            has_sret: self.has_sret,
            ret_reg_ty: self.ret_reg_ty,
            sret_layout_id: self.sret_layout_id,
            frame_mem_bytes: self.frame_mem_bytes,
            frame_slots: self.frame_slots,
            reg_types: self.reg_types,
            required_effects: self.required_effects,
            reads_states: self.reads_states,
            code: self.code,
            line_table: self.line_table,
        })
    }

    /// 精确分析指令的寄存器写集、读集与需保持连续的寄存器区间（用于安全 MIR 优化）。
    fn analyze_ins_regs(
        &self,
        ins: u64,
        fn_pslots: &[u16],
        eff_pslots: &[u16],
    ) -> (Vec<u16>, Vec<u16>, Option<(u16, u16)>) {
        let mut writes = Vec::new();
        let mut reads = Vec::new();
        let mut window: Option<(u16, u16)> = None;
        let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
            return (writes, reads, window);
        };
        let rt_is_i128 = |r: u16| {
            self.reg_types.get(r as usize) == Some(&RegTy::I128Lo)
        };
        let rt_is_void = |r: u16| {
            self.reg_types.get(r as usize) == Some(&RegTy::Void)
        };
        match op {
            Opcode::Nop | Opcode::Jmp | Opcode::RetVoid | Opcode::Trap => {}
            Opcode::Mov | Opcode::AsConstPtr | Opcode::AsStateView | Opcode::NotBool
            | Opcode::NegI64 | Opcode::IntNegNarrow | Opcode::IntWiden | Opcode::ReadTag
            | Opcode::SliceLen | Opcode::OptSliceSome | Opcode::OptSliceIsSome
            | Opcode::OptSliceUnwrap | Opcode::FixedStrLen | Opcode::RingBufLen => {
                let (_, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                if rt_is_i128(dst) {
                    writes.push(dst + 1);
                    window = Some((dst, 2));
                }
                reads.push(a);
                if rt_is_i128(a) {
                    reads.push(a + 1);
                }
            }
            Opcode::MovI128 | Opcode::I128Neg => {
                let (_, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                writes.push(dst + 1);
                reads.push(a);
                reads.push(a + 1);
                window = Some((dst, 2));
            }
            Opcode::ConstBool
            | Opcode::ConstI32Sign
            | Opcode::ConstU32Zero
            | Opcode::Const64
            | Opcode::ConstStr
            | Opcode::FrameSlotPtr
            | Opcode::OptSliceNone => {
                let (_, dst, _) = dec_ri(ins);
                writes.push(dst);
            }
            Opcode::ConstI128 => {
                let (_, dst, _) = dec_ri(ins);
                writes.push(dst);
                writes.push(dst + 1);
                window = Some((dst, 2));
            }
            Opcode::AddI64
            | Opcode::SubI64
            | Opcode::MulI64
            | Opcode::DivI64
            | Opcode::RemI64
            | Opcode::AddU64
            | Opcode::SubU64
            | Opcode::MulU64
            | Opcode::DivU64
            | Opcode::RemU64
            | Opcode::MulPriceQty
            | Opcode::MulFixedBps
            | Opcode::IntBinNarrow
            | Opcode::CmpBool
            | Opcode::CmpI64
            | Opcode::CmpU64
            | Opcode::CmpNarrow
            | Opcode::StrEq
            | Opcode::SliceEq
            | Opcode::OptSliceEq
            | Opcode::AggEq
            | Opcode::ElemMutPtr
            | Opcode::ElemConstPtr
            | Opcode::FixedStrEqStr
            | Opcode::RingBufElemConstPtr => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(b);
            }
            Opcode::IntMethod => {
                let (aux, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                if IntMethodOp::from_u8(aux >> 4) != Some(IntMethodOp::SatAbs) {
                    reads.push(b);
                }
            }
            Opcode::I128Bin => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                writes.push(dst + 1);
                reads.push(a);
                reads.push(a + 1);
                reads.push(b);
                reads.push(b + 1);
                window = Some((dst, 2));
            }
            Opcode::I128Cmp => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(a + 1);
                reads.push(b);
                reads.push(b + 1);
            }
            Opcode::I128Method => {
                let (aux, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                writes.push(dst + 1);
                reads.push(a);
                reads.push(a + 1);
                if IntMethodOp::from_u8(aux) != Some(IntMethodOp::SatAbs) {
                    reads.push(b);
                    reads.push(b + 1);
                }
                window = Some((dst, 2));
            }
            Opcode::FixedFromInt
            | Opcode::IntCheckedAbs
            | Opcode::IntTryNarrow
            | Opcode::FixedStrFromStr
            | Opcode::FixedStrFromAscii
            | Opcode::FixedStrToUpper
            | Opcode::RingBufLast
            | Opcode::RingBufPopFront
            | Opcode::StoreVal => {
                let (_, dst, a, _) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
                if rt_is_i128(a) {
                    reads.push(a + 1);
                }
            }
            Opcode::IntCheckedBin
            | Opcode::FixedStrByteAt
            | Opcode::RingBufGet
            | Opcode::RingBufPushOverwrite => {
                let (_, dst, a, b) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
                reads.push(b);
                if rt_is_i128(b) {
                    reads.push(b + 1);
                }
            }
            Opcode::I128CheckedBin => {
                let (_, dst, a, b) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
                reads.push(a + 1);
                reads.push(b);
                reads.push(b + 1);
            }
            Opcode::I128CheckedAbs => {
                let (_, dst, a, _) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
                reads.push(a + 1);
            }
            Opcode::RingBufTryPush => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(b);
                if rt_is_i128(b) {
                    reads.push(b + 1);
                }
            }
            Opcode::RingBufClear => {
                let (_, _, a, _) = dec_rrr(ins);
                reads.push(a);
            }
            Opcode::LoadVal => {
                let (_, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                if rt_is_i128(dst) {
                    writes.push(dst + 1);
                    window = Some((dst, 2));
                }
                reads.push(a);
            }
            Opcode::SliceSub => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(b);
                reads.push(b + 1);
                window = Some((b, 2));
            }
            Opcode::BrIfTrue | Opcode::BrIfFalse => {
                let (_, a, _) = dec_br(ins);
                reads.push(a);
            }
            Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64 => {
                let (_, a, b) = dec_br(ins);
                reads.push(a);
                reads.push(b);
            }
            Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                let (_, a, b) = dec_br(ins);
                writes.push(a);
                reads.push(a);
                reads.push(b);
            }
            Opcode::JumpTable | Opcode::ZeroMem | Opcode::InitVariant | Opcode::AssertTrue => {
                let (_, dst, _) = dec_ri(ins);
                reads.push(dst);
            }
            Opcode::FieldMutPtr
            | Opcode::FieldConstPtr
            | Opcode::ArrayAsSlice
            | Opcode::LoadBoolOff
            | Opcode::LoadI8Off
            | Opcode::LoadI16Off
            | Opcode::LoadI32Off
            | Opcode::LoadI64Off
            | Opcode::LoadU8Off
            | Opcode::LoadU16Off
            | Opcode::LoadU32Off
            | Opcode::LoadU64Off
            | Opcode::LoadStrOff => {
                let (dst, base, _) = dec_ptr_off(ins);
                writes.push(dst);
                reads.push(base);
            }
            Opcode::LoadI128Off => {
                let (dst, base, _) = dec_ptr_off(ins);
                writes.push(dst);
                writes.push(dst + 1);
                reads.push(base);
                window = Some((dst, 2));
            }
            Opcode::CopyBytes
            | Opcode::StoreBoolOff
            | Opcode::StoreI8Off
            | Opcode::StoreI16Off
            | Opcode::StoreI32Off
            | Opcode::StoreI64Off
            | Opcode::StoreU8Off
            | Opcode::StoreU16Off
            | Opcode::StoreU32Off
            | Opcode::StoreU64Off
            | Opcode::StoreStrOff => {
                let (v, base, _) = dec_ptr_off(ins);
                reads.push(v);
                reads.push(base);
            }
            Opcode::StoreI128Off => {
                let (v, base, _) = dec_ptr_off(ins);
                reads.push(v);
                reads.push(v + 1);
                reads.push(base);
                window = Some((v, 2));
            }
            Opcode::VariantStoreField => {
                let (src, base, _, _) = dec_ptr_var(ins);
                reads.push(src);
                if rt_is_i128(src) {
                    reads.push(src + 1);
                    window = Some((src, 2));
                }
                reads.push(base);
            }
            Opcode::VariantLoadField => {
                let (dst, base, _, _) = dec_ptr_var(ins);
                reads.push(base);
                match self.reg_types.get(dst as usize) {
                    Some(RegTy::MutPtr(_)) => reads.push(dst),
                    Some(RegTy::I128Lo) => {
                        writes.push(dst);
                        writes.push(dst + 1);
                        window = Some((dst, 2));
                    }
                    _ => writes.push(dst),
                }
            }
            Opcode::Call | Opcode::AwaitCall => {
                let (dst, arg_base, fn_id) = dec_call(ins);
                let pslots = fn_pslots.get(fn_id as usize).copied().unwrap_or(0);
                if pslots > 0 {
                    for k in 0..pslots {
                        reads.push(arg_base + k);
                    }
                    window = Some((arg_base, pslots));
                }
                if !rt_is_void(dst) {
                    // 注意：Void 返回函数在 enc_call 中 dst=0（可能撞到 r0 参数槽），需按签名精准判别
                    let callee_void = self
                        .mb
                        .fn_sigs
                        .values()
                        .find(|s| s.fn_id == fn_id)
                        .is_some_and(|s| s.ret_reg_ty == RegTy::Void);
                    if !callee_void {
                        writes.push(dst);
                        if rt_is_i128(dst) {
                            writes.push(dst + 1);
                        }
                    }
                }
            }
            Opcode::EffectCall | Opcode::AwaitEffect => {
                let (dst, arg_base, site_id) = dec_call(ins);
                let pslots = eff_pslots.get(site_id as usize).copied().unwrap_or(0);
                if pslots > 0 {
                    for k in 0..pslots {
                        reads.push(arg_base + k);
                    }
                    window = Some((arg_base, pslots));
                }
                let eff_void = self
                    .mb
                    .effect_call_sites
                    .get(site_id as usize)
                    .and_then(|s| {
                        self.mb
                            .effects
                            .get(s.eff_id as usize)?
                            .methods
                            .get(s.method_idx as usize)
                    })
                    .is_some_and(|m| m.ret_reg_ty == RegTy::Void);
                if !eff_void && !rt_is_void(dst) {
                    writes.push(dst);
                    if rt_is_i128(dst) {
                        writes.push(dst + 1);
                    }
                }
            }
            Opcode::Ret => {
                let (_, _, a, _) = dec_rrr(ins);
                reads.push(a);
            }
            Opcode::RetI128 => {
                let (_, _, a, _) = dec_rrr(ins);
                reads.push(a);
                reads.push(a + 1);
                window = Some((a, 2));
            }
            Opcode::PushHandler => {
                let (_, arg_base, hid) = dec_call(ins);
                let cslots = self
                    .mb
                    .effect_handlers
                    .get(hid as usize)
                    .map(|h| h.capture_reg_tys.len() as u16)
                    .unwrap_or(0);
                if cslots > 0 {
                    for k in 0..cslots {
                        reads.push(arg_base + k);
                    }
                    window = Some((arg_base, cslots));
                }
            }
            Opcode::PopHandler => {}
            Opcode::LayoutDebug | Opcode::LayoutToJson => {
                let (_, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                if rt_is_i128(a) {
                    reads.push(a + 1);
                    window = Some((a, 2));
                }
            }
            Opcode::LayoutToBytes => {
                let (_, dst, a, _) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
                if rt_is_i128(a) {
                    reads.push(a + 1);
                    window = Some((a, 2));
                }
            }
            Opcode::LayoutFromJson | Opcode::LayoutFromBytes => {
                let (_, dst, a, _) = dec_rrr(ins);
                reads.push(dst);
                reads.push(a);
            }
            Opcode::StrConcat => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(b);
            }
            Opcode::StrOp => {
                let (sub, dst, a, b) = dec_rrr(ins);
                reads.push(a);
                if let Some(kind) = StrOpKind::from_u8(sub) {
                    if kind.writes_option_ptr() {
                        reads.push(dst);
                    } else {
                        writes.push(dst);
                    }
                    if !matches!(kind, StrOpKind::Len | StrOpKind::IsEmpty | StrOpKind::Trim) {
                        reads.push(b);
                    }
                    if kind.uses_b_pair() {
                        reads.push(b + 1);
                        window = Some((b, 2));
                    }
                }
            }
            Opcode::HotNew => {
                let (sub, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                if matches!(
                    HotNewKind::from_u8(sub),
                    Some(
                        HotNewKind::StrBufWithCap
                            | HotNewKind::StrBufFromStr
                            | HotNewKind::ListWithCap
                            | HotNewKind::JsonBool
                            | HotNewKind::JsonInt
                            | HotNewKind::JsonStr
                    )
                ) {
                    reads.push(a);
                }
            }
            Opcode::HotClone | Opcode::HotLen => {
                let (_, dst, a, _) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
            }
            Opcode::HotCloneAgg => {
                let (_, dp, sp, _) = dec_rrr(ins);
                reads.push(dp);
                reads.push(sp);
            }
            Opcode::HotClear => {
                let (_, _, handle, _) = dec_rrr(ins);
                reads.push(handle);
            }
            Opcode::HotStrBufOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                reads.push(handle);
                match HotStrBufOp::from_u8(sub) {
                    Some(HotStrBufOp::AsStr) => writes.push(dst),
                    Some(HotStrBufOp::PushStr | HotStrBufOp::PushByte) => reads.push(arg),
                    None => {}
                }
            }
            Opcode::HotListOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                reads.push(handle);
                let e_slots = self.hot_list_elem_slots(handle);
                match HotListOp::from_u8(sub) {
                    Some(HotListOp::Push) => {
                        for k in 0..e_slots {
                            reads.push(arg + k);
                        }
                        if e_slots > 1 {
                            window = Some((arg, e_slots));
                        }
                    }
                    Some(HotListOp::Pop) => reads.push(dst),
                    Some(HotListOp::Get) => {
                        reads.push(dst);
                        reads.push(arg);
                    }
                    Some(HotListOp::Set) => {
                        writes.push(dst);
                        let total = 1 + e_slots;
                        for k in 0..total {
                            reads.push(arg + k);
                        }
                        window = Some((arg, total));
                    }
                    None => {}
                }
            }
            Opcode::HotMapOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                reads.push(handle);
                let (k_slots, v_slots) = self.hot_map_kv_slots(handle);
                match HotMapOp::from_u8(sub) {
                    Some(HotMapOp::Insert) => {
                        reads.push(dst);
                        let total = k_slots + v_slots;
                        for k in 0..total {
                            reads.push(arg + k);
                        }
                        if total > 1 {
                            window = Some((arg, total));
                        }
                    }
                    Some(HotMapOp::Get | HotMapOp::Remove) => {
                        reads.push(dst);
                        for k in 0..k_slots {
                            reads.push(arg + k);
                        }
                        if k_slots > 1 {
                            window = Some((arg, k_slots));
                        }
                    }
                    Some(HotMapOp::ContainsKey) => {
                        writes.push(dst);
                        for k in 0..k_slots {
                            reads.push(arg + k);
                        }
                        if k_slots > 1 {
                            window = Some((arg, k_slots));
                        }
                    }
                    Some(HotMapOp::Keys) => writes.push(dst),
                    None => {}
                }
            }
            Opcode::HotSetOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                reads.push(handle);
                let e_slots = self.hot_set_elem_slots(handle);
                match HotSetOp::from_u8(sub) {
                    Some(HotSetOp::Insert | HotSetOp::Contains | HotSetOp::Remove) => {
                        writes.push(dst);
                        for k in 0..e_slots {
                            reads.push(arg + k);
                        }
                        if e_slots > 1 {
                            window = Some((arg, e_slots));
                        }
                    }
                    Some(HotSetOp::ToList) => writes.push(dst),
                    None => {}
                }
            }
            Opcode::HotJsonOp => {
                let (sub, dst, a, b) = dec_rrr(ins);
                reads.push(a);
                match HotJsonOp::from_u8(sub) {
                    Some(
                        HotJsonOp::Parse
                        | HotJsonOp::DecimalStr
                        | HotJsonOp::AsBool
                        | HotJsonOp::AsI64
                        | HotJsonOp::AsDecimalStr
                        | HotJsonOp::AsStr,
                    ) => {
                        reads.push(dst);
                    }
                    Some(HotJsonOp::GetIndex | HotJsonOp::GetField) => {
                        reads.push(dst);
                        reads.push(b);
                    }
                    Some(HotJsonOp::Stringify | HotJsonOp::IsNull | HotJsonOp::Keys) => {
                        writes.push(dst);
                    }
                    Some(HotJsonOp::Push | HotJsonOp::RemoveField) => {
                        writes.push(dst);
                        reads.push(b);
                    }
                    Some(HotJsonOp::SetField) => {
                        writes.push(dst);
                        reads.push(b);
                        reads.push(b + 1);
                        window = Some((b, 2));
                    }
                    None => {}
                }
            }
            Opcode::HotEq => {
                let (_, dst, a, b) = dec_rrr(ins);
                writes.push(dst);
                reads.push(a);
                reads.push(b);
            }
            Opcode::HotGcSafepoint => {}
        }
        (writes, reads, window)
    }

    fn collect_call_slot_tables(&self) -> (Vec<u16>, Vec<u16>) {
        let max_fn = self
            .mb
            .fn_sigs
            .values()
            .map(|s| s.fn_id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut fn_pslots = vec![0u16; max_fn];
        for sig in self.mb.fn_sigs.values() {
            fn_pslots[sig.fn_id as usize] = sig.param_reg_tys.len() as u16;
        }
        let eff_pslots: Vec<u16> = self
            .mb
            .effect_call_sites
            .iter()
            .map(|s| {
                self.mb
                    .effects
                    .get(s.eff_id as usize)
                    .and_then(|e| e.methods.get(s.method_idx as usize))
                    .map_or(0, |m| m.param_reg_tys.len() as u16)
            })
            .collect();
        (fn_pslots, eff_pslots)
    }

    fn collect_branch_targets(&self) -> (Vec<bool>, Vec<usize>) {
        let n = self.code.len();
        let mut is_target = vec![false; n];
        let mut jt_ids = Vec::new();
        for (pc, &ins) in self.code.iter().enumerate() {
            let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
                continue;
            };
            match op {
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(ins);
                    let t = (pc as i64 + 1 + (imm as i32) as i64) as usize;
                    if t < n {
                        is_target[t] = true;
                    }
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (rel, _, _) = dec_br(ins);
                    let t = (pc as i64 + 1 + rel as i64) as usize;
                    if t < n {
                        is_target[t] = true;
                    }
                }
                Opcode::JumpTable => {
                    let (_, _, jti) = dec_ri(ins);
                    jt_ids.push(jti as usize);
                    if let Some(jt) = self.mb.jump_tables.get(jti as usize) {
                        for &t in jt {
                            if (t as usize) < n {
                                is_target[t as usize] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (is_target, jt_ids)
    }

    fn rewrite_ins_regs(&self, ins: u64, remap: &[u16], rewrite_writes: bool) -> u64 {
        let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
            return ins;
        };
        let mr = |r: u16| remap.get(r as usize).copied().unwrap_or(r);
        let mw = |r: u16| if rewrite_writes { mr(r) } else { r };
        match op {
            Opcode::Nop | Opcode::Jmp | Opcode::RetVoid | Opcode::Trap => ins,
            Opcode::Mov
            | Opcode::MovI128
            | Opcode::AsConstPtr
            | Opcode::AsStateView
            | Opcode::NotBool
            | Opcode::NegI64
            | Opcode::IntNegNarrow
            | Opcode::I128Neg
            | Opcode::IntWiden
            | Opcode::ReadTag
            | Opcode::SliceLen
            | Opcode::OptSliceSome
            | Opcode::OptSliceIsSome
            | Opcode::OptSliceUnwrap
            | Opcode::FixedStrLen
            | Opcode::RingBufLen
            | Opcode::LoadVal => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), b)
            }
            Opcode::AddI64
            | Opcode::SubI64
            | Opcode::MulI64
            | Opcode::DivI64
            | Opcode::RemI64
            | Opcode::AddU64
            | Opcode::SubU64
            | Opcode::MulU64
            | Opcode::DivU64
            | Opcode::RemU64
            | Opcode::MulPriceQty
            | Opcode::MulFixedBps
            | Opcode::IntBinNarrow
            | Opcode::I128Bin
            | Opcode::I128Cmp
            | Opcode::CmpBool
            | Opcode::CmpI64
            | Opcode::CmpU64
            | Opcode::CmpNarrow
            | Opcode::StrEq
            | Opcode::SliceEq
            | Opcode::OptSliceEq
            | Opcode::AggEq
            | Opcode::ElemMutPtr
            | Opcode::ElemConstPtr
            | Opcode::SliceSub
            | Opcode::FixedStrEqStr
            | Opcode::RingBufTryPush
            | Opcode::RingBufElemConstPtr => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), mr(b))
            }
            Opcode::IntMethod => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let nb = if IntMethodOp::from_u8(aux >> 4) == Some(IntMethodOp::SatAbs) {
                    b
                } else {
                    mr(b)
                };
                enc_rrr(op, aux, mw(dst), mr(a), nb)
            }
            Opcode::I128Method => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let nb = if IntMethodOp::from_u8(aux) == Some(IntMethodOp::SatAbs) {
                    b
                } else {
                    mr(b)
                };
                enc_rrr(op, aux, mw(dst), mr(a), nb)
            }
            Opcode::FixedFromInt
            | Opcode::IntCheckedAbs
            | Opcode::I128CheckedAbs
            | Opcode::IntTryNarrow
            | Opcode::FixedStrFromStr
            | Opcode::FixedStrFromAscii
            | Opcode::FixedStrToUpper
            | Opcode::RingBufLast
            | Opcode::RingBufPopFront
            | Opcode::StoreVal => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mr(dst), mr(a), b)
            }
            Opcode::IntCheckedBin
            | Opcode::I128CheckedBin
            | Opcode::FixedStrByteAt
            | Opcode::RingBufGet
            | Opcode::RingBufPushOverwrite => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mr(dst), mr(a), mr(b))
            }
            Opcode::RingBufClear => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, dst, mr(a), b)
            }
            Opcode::Ret | Opcode::RetI128 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, dst, mr(a), b)
            }
            Opcode::ConstBool
            | Opcode::ConstI32Sign
            | Opcode::ConstU32Zero
            | Opcode::Const64
            | Opcode::ConstI128
            | Opcode::ConstStr
            | Opcode::FrameSlotPtr
            | Opcode::OptSliceNone => {
                let (aux, dst, imm) = dec_ri(ins);
                enc_ri(op, aux, mw(dst), imm)
            }
            Opcode::JumpTable | Opcode::ZeroMem | Opcode::InitVariant | Opcode::AssertTrue => {
                let (aux, dst, imm) = dec_ri(ins);
                enc_ri(op, aux, mr(dst), imm)
            }
            Opcode::BrIfTrue | Opcode::BrIfFalse => {
                let (rel, a, b) = dec_br(ins);
                enc_br(op, rel, mr(a), b)
            }
            Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64 => {
                let (rel, a, b) = dec_br(ins);
                enc_br(op, rel, mr(a), mr(b))
            }
            Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                let (rel, a, b) = dec_br(ins);
                enc_br(op, rel, mw(a), mr(b))
            }
            Opcode::FieldMutPtr
            | Opcode::FieldConstPtr
            | Opcode::ArrayAsSlice
            | Opcode::LoadBoolOff
            | Opcode::LoadI8Off
            | Opcode::LoadI16Off
            | Opcode::LoadI32Off
            | Opcode::LoadI64Off
            | Opcode::LoadU8Off
            | Opcode::LoadU16Off
            | Opcode::LoadU32Off
            | Opcode::LoadU64Off
            | Opcode::LoadI128Off
            | Opcode::LoadStrOff => {
                let (dst, base, off24) = dec_ptr_off(ins);
                enc_ptr_off(op, mw(dst), mr(base), off24)
            }
            Opcode::CopyBytes
            | Opcode::StoreBoolOff
            | Opcode::StoreI8Off
            | Opcode::StoreI16Off
            | Opcode::StoreI32Off
            | Opcode::StoreI64Off
            | Opcode::StoreU8Off
            | Opcode::StoreU16Off
            | Opcode::StoreU32Off
            | Opcode::StoreU64Off
            | Opcode::StoreI128Off
            | Opcode::StoreStrOff => {
                let (v, base, off24) = dec_ptr_off(ins);
                enc_ptr_off(op, mr(v), mr(base), off24)
            }
            Opcode::VariantStoreField => {
                let (src, base, v12, f12) = dec_ptr_var(ins);
                enc_ptr_var(op, mr(src), mr(base), v12, f12)
            }
            Opcode::VariantLoadField => {
                let (dst, base, v12, f12) = dec_ptr_var(ins);
                let nd = if matches!(self.reg_types.get(dst as usize), Some(RegTy::MutPtr(_))) {
                    mr(dst)
                } else {
                    mw(dst)
                };
                enc_ptr_var(op, nd, mr(base), v12, f12)
            }
            Opcode::Call | Opcode::AwaitCall => {
                let (dst, arg_base, fn_id) = dec_call(ins);
                let callee_void = self
                    .mb
                    .fn_sigs
                    .values()
                    .find(|s| s.fn_id == fn_id)
                    .is_some_and(|s| s.ret_reg_ty == RegTy::Void);
                let nd = if callee_void { dst } else { mw(dst) };
                let nab = if rewrite_writes { mr(arg_base) } else { arg_base };
                enc_call(op, nd, nab, fn_id)
            }
            Opcode::EffectCall | Opcode::AwaitEffect => {
                let (dst, arg_base, site_id) = dec_call(ins);
                let eff_void = self
                    .mb
                    .effect_call_sites
                    .get(site_id as usize)
                    .and_then(|s| {
                        self.mb
                            .effects
                            .get(s.eff_id as usize)?
                            .methods
                            .get(s.method_idx as usize)
                    })
                    .is_some_and(|m| m.ret_reg_ty == RegTy::Void);
                let nd = if eff_void { dst } else { mw(dst) };
                let nab = if rewrite_writes { mr(arg_base) } else { arg_base };
                enc_call(op, nd, nab, site_id)
            }
            Opcode::PushHandler => {
                let (dst, arg_base, hid) = dec_call(ins);
                let nab = if rewrite_writes { mr(arg_base) } else { arg_base };
                enc_call(op, dst, nab, hid)
            }
            Opcode::PopHandler => ins,
            Opcode::LayoutDebug | Opcode::LayoutToJson => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), b)
            }
            Opcode::LayoutToBytes | Opcode::LayoutFromJson | Opcode::LayoutFromBytes => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mr(dst), mr(a), b)
            }
            Opcode::StrConcat => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), mr(b))
            }
            Opcode::StrOp => {
                let (aux, dst, a, b) = dec_rrr(ins);
                if let Some(kind) = StrOpKind::from_u8(aux) {
                    let ndst = if kind.writes_option_ptr() {
                        mr(dst)
                    } else {
                        mw(dst)
                    };
                    let nb = if matches!(kind, StrOpKind::Len | StrOpKind::IsEmpty | StrOpKind::Trim)
                    {
                        b
                    } else if kind.uses_b_pair() {
                        // 禁止拷贝传播拆散 `[b, b+1]` 连续寄存器窗口
                        if rewrite_writes { mr(b) } else { b }
                    } else {
                        mr(b)
                    };
                    enc_rrr(op, aux, ndst, mr(a), nb)
                } else {
                    ins
                }
            }
            Opcode::HotNew => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let na = if matches!(
                    HotNewKind::from_u8(aux),
                    Some(
                        HotNewKind::StrBufWithCap
                            | HotNewKind::StrBufFromStr
                            | HotNewKind::ListWithCap
                            | HotNewKind::JsonBool
                            | HotNewKind::JsonInt
                            | HotNewKind::JsonStr
                    )
                ) {
                    mr(a)
                } else {
                    a
                };
                enc_rrr(op, aux, mw(dst), na, b)
            }
            Opcode::HotClone | Opcode::HotLen => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), b)
            }
            Opcode::HotCloneAgg => {
                let (aux, dp, sp, b) = dec_rrr(ins);
                enc_rrr(op, aux, mr(dp), mr(sp), b)
            }
            Opcode::HotClear => {
                let (aux, dst, handle, b) = dec_rrr(ins);
                enc_rrr(op, aux, dst, mr(handle), b)
            }
            Opcode::HotStrBufOp => {
                let (aux, dst, handle, arg) = dec_rrr(ins);
                match HotStrBufOp::from_u8(aux) {
                    Some(HotStrBufOp::AsStr) => enc_rrr(op, aux, mw(dst), mr(handle), arg),
                    Some(HotStrBufOp::PushStr | HotStrBufOp::PushByte) => {
                        enc_rrr(op, aux, dst, mr(handle), mr(arg))
                    }
                    None => ins,
                }
            }
            Opcode::HotListOp => {
                let (aux, dst, handle, arg) = dec_rrr(ins);
                let e_slots = self.hot_list_elem_slots(handle);
                match HotListOp::from_u8(aux) {
                    Some(HotListOp::Push) => {
                        let na = if e_slots == 1 || (e_slots > 1 && rewrite_writes) {
                            mr(arg)
                        } else {
                            arg
                        };
                        enc_rrr(op, aux, dst, mr(handle), na)
                    }
                    Some(HotListOp::Pop) => enc_rrr(op, aux, mr(dst), mr(handle), arg),
                    Some(HotListOp::Get) => enc_rrr(op, aux, mr(dst), mr(handle), mr(arg)),
                    Some(HotListOp::Set) => {
                        let na = if rewrite_writes { mr(arg) } else { arg };
                        enc_rrr(op, aux, mw(dst), mr(handle), na)
                    }
                    None => ins,
                }
            }
            Opcode::HotMapOp => {
                let (aux, dst, handle, arg) = dec_rrr(ins);
                let (k_slots, v_slots) = self.hot_map_kv_slots(handle);
                match HotMapOp::from_u8(aux) {
                    Some(HotMapOp::Insert) => {
                        let total = k_slots + v_slots;
                        let na = if total == 1 || (total > 1 && rewrite_writes) {
                            mr(arg)
                        } else {
                            arg
                        };
                        enc_rrr(op, aux, mr(dst), mr(handle), na)
                    }
                    Some(HotMapOp::Get | HotMapOp::Remove) => {
                        let na = if k_slots == 1 || (k_slots > 1 && rewrite_writes) {
                            mr(arg)
                        } else {
                            arg
                        };
                        enc_rrr(op, aux, mr(dst), mr(handle), na)
                    }
                    Some(HotMapOp::ContainsKey) => {
                        let na = if k_slots == 1 || (k_slots > 1 && rewrite_writes) {
                            mr(arg)
                        } else {
                            arg
                        };
                        enc_rrr(op, aux, mw(dst), mr(handle), na)
                    }
                    Some(HotMapOp::Keys) => enc_rrr(op, aux, mw(dst), mr(handle), arg),
                    None => ins,
                }
            }
            Opcode::HotSetOp => {
                let (aux, dst, handle, arg) = dec_rrr(ins);
                let e_slots = self.hot_set_elem_slots(handle);
                match HotSetOp::from_u8(aux) {
                    Some(HotSetOp::Insert | HotSetOp::Contains | HotSetOp::Remove) => {
                        let na = if e_slots == 1 || (e_slots > 1 && rewrite_writes) {
                            mr(arg)
                        } else {
                            arg
                        };
                        enc_rrr(op, aux, mw(dst), mr(handle), na)
                    }
                    Some(HotSetOp::ToList) => enc_rrr(op, aux, mw(dst), mr(handle), arg),
                    None => ins,
                }
            }
            Opcode::HotJsonOp => {
                let (aux, dst, a, b) = dec_rrr(ins);
                match HotJsonOp::from_u8(aux) {
                    Some(
                        HotJsonOp::Parse
                        | HotJsonOp::DecimalStr
                        | HotJsonOp::AsBool
                        | HotJsonOp::AsI64
                        | HotJsonOp::AsDecimalStr
                        | HotJsonOp::AsStr,
                    ) => enc_rrr(op, aux, mr(dst), mr(a), b),
                    Some(HotJsonOp::GetIndex | HotJsonOp::GetField) => {
                        enc_rrr(op, aux, mr(dst), mr(a), mr(b))
                    }
                    Some(HotJsonOp::Stringify | HotJsonOp::IsNull | HotJsonOp::Keys) => {
                        enc_rrr(op, aux, mw(dst), mr(a), b)
                    }
                    Some(HotJsonOp::Push | HotJsonOp::RemoveField) => {
                        enc_rrr(op, aux, mw(dst), mr(a), mr(b))
                    }
                    Some(HotJsonOp::SetField) => {
                        let nb = if rewrite_writes { mr(b) } else { b };
                        enc_rrr(op, aux, mw(dst), mr(a), nb)
                    }
                    None => ins,
                }
            }
            Opcode::HotEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                enc_rrr(op, aux, mw(dst), mr(a), mr(b))
            }
            Opcode::HotGcSafepoint => ins,
        }
    }

    fn layout_reg_slots_for_mir(&self, lid: LayoutId) -> u16 {
        match self.mb.lb.layouts.get(lid as usize).map(|l| &l.kind) {
            Some(LayoutKind::Unit) | None => 0,
            Some(LayoutKind::Int(IntWidth::I128)) => 2,
            _ => 1,
        }
    }

    fn hot_list_elem_slots(&self, handle: u16) -> u16 {
        let Some(RegTy::HotHandle(hlid)) = self.reg_types.get(handle as usize) else {
            return 0;
        };
        let Some(LayoutKind::HotList { elem_layout }) =
            self.mb.lb.layouts.get(*hlid as usize).map(|l| &l.kind)
        else {
            return 0;
        };
        self.layout_reg_slots_for_mir(*elem_layout)
    }

    fn hot_set_elem_slots(&self, handle: u16) -> u16 {
        let Some(RegTy::HotHandle(hlid)) = self.reg_types.get(handle as usize) else {
            return 0;
        };
        let Some(LayoutKind::HotSet { elem_layout }) =
            self.mb.lb.layouts.get(*hlid as usize).map(|l| &l.kind)
        else {
            return 0;
        };
        self.layout_reg_slots_for_mir(*elem_layout)
    }

    fn hot_map_kv_slots(&self, handle: u16) -> (u16, u16) {
        let Some(RegTy::HotHandle(hlid)) = self.reg_types.get(handle as usize) else {
            return (0, 0);
        };
        let Some(LayoutKind::HotMap {
            key_layout,
            val_layout,
        }) = self.mb.lb.layouts.get(*hlid as usize).map(|l| &l.kind)
        else {
            return (0, 0);
        };
        (
            self.layout_reg_slots_for_mir(*key_layout),
            self.layout_reg_slots_for_mir(*val_layout),
        )
    }

    /// 折叠相邻单消费 `Op tmp, ...; Mov dst, tmp` 为 `Op dst, ...`（消除 `let x = expr` 与 `x = expr` 冗余搬运）。
    fn opt_fold_single_use_movs(&mut self) {
        let (fn_pslots, eff_pslots) = self.collect_call_slot_tables();
        for _ in 0..3 {
            let n = self.code.len();
            if n < 2 {
                return;
            }
            let (is_target, _) = self.collect_branch_targets();
            let rlen = self.reg_types.len();
            let mut def_cnt = vec![0u32; rlen];
            let mut use_cnt = vec![0u32; rlen];
            let mut pinned = vec![false; rlen];
            for p in pinned.iter_mut().take((self.param_reg_slots as usize).min(rlen)) {
                *p = true;
            }
            for &ins in &self.code {
                let (ws, rs, win) = self.analyze_ins_regs(ins, &fn_pslots, &eff_pslots);
                for w in ws {
                    if (w as usize) < rlen {
                        def_cnt[w as usize] += 1;
                    }
                }
                for r in rs {
                    if (r as usize) < rlen {
                        use_cnt[r as usize] += 1;
                    }
                }
                if let Some((base, len)) = win {
                    for k in 0..len {
                        let ri = (base + k) as usize;
                        if ri < rlen {
                            pinned[ri] = true;
                        }
                    }
                }
            }

            let mut changed = false;
            let mut i = 0usize;
            while i + 1 < n {
                if !is_target[i + 1] && Opcode::from_u8(dec_op_raw(self.code[i + 1])) == Some(Opcode::Mov)
                {
                    let (_, dst, src, _) = dec_rrr(self.code[i + 1]);
                    let si = src as usize;
                    let di = dst as usize;
                    if src != dst
                        && si < rlen
                        && di < rlen
                        && !pinned[si]
                        && def_cnt[si] == 1
                        && use_cnt[si] == 1
                        && self.reg_types[si] == self.reg_types[di]
                        && !matches!(self.reg_types[si], RegTy::I128Lo | RegTy::I128Hi)
                    {
                        if let Some(rewritten) =
                            try_retarget_single_dst(self.code[i], src, dst, &self.reg_types)
                        {
                            self.code[i] = rewritten;
                            self.code[i + 1] = enc_rrr(Opcode::Nop, 0, 0, 0, 0);
                            changed = true;
                            i += 2;
                            continue;
                        }
                    }
                }
                i += 1;
            }
            if !changed {
                break;
            }
        }
    }

    /// 将循环内单定义、未钉住的纯常量指令（`ConstI32Sign`/`ConstU32Zero`/`Const64`/`ConstBool`/`ConstStr`）
    /// 与 `FrameSlotPtr` 外提至函数序言并按 `(op, RegTy, imm)` 去重。
    fn opt_hoist_loop_invariants(&mut self) {
        let n = self.code.len();
        if n < 2 {
            return;
        }
        // 1. 标记所有后向边循环覆盖区间 `[target..=pc]`
        let mut in_loop = vec![false; n];
        let mut has_loop = false;
        for (pc, &ins) in self.code.iter().enumerate() {
            let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
                continue;
            };
            let target_opt: Option<usize> = match op {
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(ins);
                    Some((pc as i64 + 1 + (imm as i32) as i64) as usize)
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (rel, _, _) = dec_br(ins);
                    Some((pc as i64 + 1 + rel as i64) as usize)
                }
                _ => None,
            };
            if let Some(t) = target_opt {
                if t <= pc && t < n {
                    has_loop = true;
                    for slot in &mut in_loop[t..=pc] {
                        *slot = true;
                    }
                }
            }
        }
        if !has_loop {
            return;
        }

        let (fn_pslots, eff_pslots) = self.collect_call_slot_tables();
        let rlen = self.reg_types.len();
        let mut def_cnt = vec![0u32; rlen];
        let mut pinned = vec![false; rlen];
        for p in pinned.iter_mut().take((self.param_reg_slots as usize).min(rlen)) {
            *p = true;
        }
        for &ins in &self.code {
            let (ws, _, win) = self.analyze_ins_regs(ins, &fn_pslots, &eff_pslots);
            for w in ws {
                if (w as usize) < rlen {
                    def_cnt[w as usize] += 1;
                }
            }
            if let Some((base, len)) = win {
                for k in 0..len {
                    let ri = (base + k) as usize;
                    if ri < rlen {
                        pinned[ri] = true;
                    }
                }
            }
        }

        // 2. 收集可外提的循环不变纯常量与 FrameSlotPtr，并复用首个同键寄存器避免推高总寄存器数
        let mut hoist_map: HashMap<(u8, RegTy, u32), u16> = HashMap::new();
        let mut prologue: Vec<u64> = Vec::new();
        let mut remap: Vec<u16> = (0..rlen as u16).collect();
        let mut hoisted_any = false;

        for (pc, &looped) in in_loop.iter().enumerate().take(n) {
            if !looped {
                continue;
            }
            let ins = self.code[pc];
            let op_u8 = dec_op_raw(ins);
            let Some(op) = Opcode::from_u8(op_u8) else {
                continue;
            };
            if op == Opcode::FrameSlotPtr && self.is_async() {
                continue;
            }
            if !matches!(
                op,
                Opcode::ConstBool
                    | Opcode::ConstI32Sign
                    | Opcode::ConstU32Zero
                    | Opcode::Const64
                    | Opcode::ConstStr
                    | Opcode::FrameSlotPtr
            ) {
                continue;
            }
            let (aux, dst, imm) = dec_ri(ins);
            if aux != 0 {
                continue;
            }
            let di = dst as usize;
            if di >= rlen || pinned[di] || def_cnt[di] != 1 {
                continue;
            }
            let key = (op_u8, self.reg_types[di], imm);
            let target_reg = match hoist_map.get(&key) {
                Some(&existing) => existing,
                None => {
                    // 复用原寄存器号作为外提序言目标，不额外增加寄存器总数
                    hoist_map.insert(key, dst);
                    prologue.push(ins);
                    dst
                }
            };
            remap[di] = target_reg;
            self.code[pc] = enc_rrr(Opcode::Nop, 0, 0, 0, 0);
            hoisted_any = true;
        }
        if !hoisted_any {
            return;
        }

        // 3. 将原指令体中对被合并寄存器的读取重定向至外提序言寄存器
        for idx in 0..self.code.len() {
            let ins = self.code[idx];
            self.code[idx] = self.rewrite_ins_regs(ins, &remap, false);
        }

        // 4. 在 pc=0 之前插入序言并平移 JumpTable 与 line_table（相对跳转偏移不受整体平移影响）
        let shift = prologue.len() as u32;
        let (_, jt_ids) = self.collect_branch_targets();
        let mut seen_jt = std::collections::HashSet::new();
        for jti in jt_ids {
            if seen_jt.insert(jti) {
                if let Some(jt) = self.mb.jump_tables.get_mut(jti) {
                    for t in jt.iter_mut() {
                        *t += shift;
                    }
                }
            }
        }
        for (p, _) in &mut self.line_table {
            *p += shift;
        }
        prologue.append(&mut self.code);
        self.code = prologue;
    }

    /// 穿针化无条件跳转链、删除所有 `Nop` 与落穿 `Jmp +0`，并重映射全部跳转与行号表。
    fn opt_thread_jumps_and_strip_nops(&mut self) {
        let n = self.code.len();
        if n == 0 {
            return;
        }
        let resolve_final = |code: &[u64], start: usize| -> usize {
            let mut cur = start;
            for _ in 0..16 {
                if cur >= code.len() {
                    break;
                }
                let ins = code[cur];
                match Opcode::from_u8(dec_op_raw(ins)) {
                    Some(Opcode::Nop) => {
                        if cur + 1 < code.len() {
                            cur += 1;
                        } else {
                            break;
                        }
                    }
                    Some(Opcode::Jmp) => {
                        let (_, _, imm) = dec_ri(ins);
                        let next = (cur as i64 + 1 + (imm as i32) as i64) as usize;
                        // 仅穿针严格前向跳或目标不同的跳转，保留后向循环安全点与自旋语义
                        if next < code.len() && next != cur && next > cur {
                            cur = next;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            cur
        };

        let mut jt_ids = Vec::new();
        let mut new_code: Vec<u64> = Vec::with_capacity(n);
        let mut old_to_new: Vec<usize> = vec![0; n + 1];
        let mut changed = false;

        for (pc, &ins) in self.code.iter().enumerate() {
            old_to_new[pc] = new_code.len();
            let op = Opcode::from_u8(dec_op_raw(ins));
            match op {
                Some(Opcode::Nop) => {
                    changed = true;
                }
                Some(Opcode::Jmp) => {
                    let (_, _, imm) = dec_ri(ins);
                    let raw_t = (pc as i64 + 1 + (imm as i32) as i64) as usize;
                    let final_t = resolve_final(&self.code, raw_t);
                    if final_t == pc + 1 {
                        // 落穿空跳，直接移除
                        changed = true;
                    } else {
                        if final_t != raw_t {
                            changed = true;
                        }
                        new_code.push(enc_ri(Opcode::Jmp, 0, 0, final_t as u32));
                    }
                }
                Some(
                    o @ (Opcode::BrIfTrue
                    | Opcode::BrIfFalse
                    | Opcode::JmpIfEqI64
                    | Opcode::JmpIfNeI64
                    | Opcode::JmpIfLtI64
                    | Opcode::JmpIfLeI64
                    | Opcode::JmpIfGtI64
                    | Opcode::JmpIfGeI64
                    | Opcode::JmpIfEqU64
                    | Opcode::JmpIfNeU64
                    | Opcode::JmpIfLtU64
                    | Opcode::JmpIfLeU64
                    | Opcode::JmpIfGtU64
                    | Opcode::JmpIfGeU64
                    | Opcode::LoopIncLtI64
                    | Opcode::LoopIncLtU64),
                ) => {
                    let (rel, a, b) = dec_br(ins);
                    let raw_t = (pc as i64 + 1 + rel as i64) as usize;
                    let final_t = resolve_final(&self.code, raw_t);
                    if final_t != raw_t {
                        changed = true;
                    }
                    new_code.push(enc_br(o, final_t as i32, a, b));
                }
                Some(Opcode::JumpTable) => {
                    let (_, _, jti) = dec_ri(ins);
                    jt_ids.push(jti as usize);
                    new_code.push(ins);
                }
                _ => new_code.push(ins),
            }
        }
        old_to_new[n] = new_code.len();
        if !changed || new_code.is_empty() {
            return;
        }

        for (new_pc, ins) in new_code.iter_mut().enumerate() {
            let Some(op) = Opcode::from_u8(dec_op_raw(*ins)) else {
                continue;
            };
            match op {
                Opcode::Jmp => {
                    let (_, _, old_tgt) = dec_ri(*ins);
                    let new_tgt = old_to_new[old_tgt as usize];
                    let rel = (new_tgt as i64 - (new_pc as i64 + 1)) as i32;
                    *ins = enc_ri(Opcode::Jmp, 0, 0, rel as u32);
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (old_tgt, a, b) = dec_br(*ins);
                    let new_tgt = old_to_new[old_tgt as usize];
                    let rel = (new_tgt as i64 - (new_pc as i64 + 1)) as i32;
                    *ins = enc_br(op, rel, a, b);
                }
                _ => {}
            }
        }
        let mut seen_jt = std::collections::HashSet::new();
        for jti in jt_ids {
            if seen_jt.insert(jti) {
                if let Some(jt) = self.mb.jump_tables.get_mut(jti) {
                    for t in jt.iter_mut() {
                        let resolved = resolve_final(&self.code, *t as usize);
                        *t = old_to_new[resolved] as u32;
                    }
                }
            }
        }
        let mut new_lines: Vec<(u32, u32)> = Vec::with_capacity(self.line_table.len());
        for &(old_pc, line) in &self.line_table {
            let np = old_to_new[(old_pc as usize).min(n)] as u32;
            if new_lines.last().is_some_and(|&(p, _)| p == np) {
                new_lines.last_mut().unwrap().1 = line;
            } else {
                new_lines.push((np, line));
            }
        }
        self.code = new_code;
        self.line_table = new_lines;
    }

    /// 死寄存器紧缩：回收已被优化消去的空寄存器槽，压小帧寄存器清零开销。
    fn opt_compact_dead_regs(&mut self) {
        let rlen = self.reg_types.len();
        let pslots = self.param_reg_slots as usize;
        if rlen <= pslots {
            return;
        }
        let (fn_pslots, eff_pslots) = self.collect_call_slot_tables();
        let mut used = vec![false; rlen];
        for u in &mut used[..pslots.min(rlen)] {
            *u = true;
        }
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if pslots > 0 {
            ranges.push((0, pslots.min(rlen)));
        }
        for &ins in &self.code {
            let (ws, rs, win) = self.analyze_ins_regs(ins, &fn_pslots, &eff_pslots);
            for w in ws {
                if (w as usize) < rlen {
                    used[w as usize] = true;
                }
            }
            for r in rs {
                if (r as usize) < rlen {
                    used[r as usize] = true;
                }
            }
            if let Some((base, len)) = win {
                let s = base as usize;
                let e = (s + len as usize).min(rlen);
                if s < e {
                    for u in &mut used[s..e] {
                        *u = true;
                    }
                    ranges.push((s, e));
                }
            }
        }
        // 含 I128 对的寄存器保持相邻
        for i in 0..rlen {
            if used[i] && self.reg_types[i] == RegTy::I128Lo && i + 1 < rlen {
                used[i + 1] = true;
                ranges.push((i, i + 2));
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }

        // 将所有单槽活跃寄存器加入区间并排序合并重叠块
        for (i, &u) in used.iter().enumerate() {
            if u {
                ranges.push((i, i + 1));
            }
        }
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in ranges {
            if let Some(last) = merged.last_mut() {
                if s < last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }

        let mut remap = vec![0u16; rlen];
        let mut new_reg_types = Vec::with_capacity(rlen);
        for (s, e) in merged {
            for (r, slot) in remap.iter_mut().enumerate().take(e).skip(s) {
                let nid = new_reg_types.len() as u16;
                *slot = nid;
                new_reg_types.push(self.reg_types[r]);
            }
        }
        if new_reg_types.len() >= rlen {
            return;
        }
        for idx in 0..self.code.len() {
            let ins = self.code[idx];
            self.code[idx] = self.rewrite_ins_regs(ins, &remap, true);
        }
        self.reg_types = new_reg_types;
    }

    fn peephole_fuse_cmp_br(&mut self) {
        let n = self.code.len();
        if n < 2 {
            return;
        }
        // 1. 标记所有跳转目标（含本函数引用的 JumpTable 目标），保护块首指令不被吞并
        let mut is_target = vec![false; n];
        let mut jt_ids: Vec<usize> = Vec::new();
        for (pc, &ins) in self.code.iter().enumerate() {
            let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
                continue;
            };
            match op {
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(ins);
                    let t = (pc as i64 + 1 + (imm as i32) as i64) as usize;
                    if t < n {
                        is_target[t] = true;
                    }
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (rel, _, _) = dec_br(ins);
                    let t = (pc as i64 + 1 + rel as i64) as usize;
                    if t < n {
                        is_target[t] = true;
                    }
                }
                Opcode::JumpTable => {
                    let (_, _, jti) = dec_ri(ins);
                    jt_ids.push(jti as usize);
                    if let Some(jt) = self.mb.jump_tables.get(jti as usize) {
                        for &t in jt {
                            if (t as usize) < n {
                                is_target[t as usize] = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. 复用全操作码精确分析表 `analyze_ins_regs` 统计每个寄存器读次数（闭环 m-02）
        let (fn_pslots, eff_pslots) = self.collect_call_slot_tables();
        let mut read_cnt = vec![0u32; self.reg_types.len()];
        for &ins in &self.code {
            let (_, rs, _) = self.analyze_ins_regs(ins, &fn_pslots, &eff_pslots);
            for r in rs {
                if (r as usize) < read_cnt.len() {
                    read_cnt[r as usize] += 1;
                }
            }
        }

        // 3. 扫描并融合 `Cmp{I64,U64} + BrIf{True,False}`
        let mut new_code: Vec<u64> = Vec::with_capacity(n);
        let mut old_to_new: Vec<usize> = vec![0; n + 1];
        let mut fused_any = false;
        let mut i = 0usize;
        while i < n {
            old_to_new[i] = new_code.len();
            if i + 1 < n && !is_target[i + 1] {
                let op1 = Opcode::from_u8(dec_op_raw(self.code[i]));
                let op2 = Opcode::from_u8(dec_op_raw(self.code[i + 1]));
                if matches!(op1, Some(Opcode::CmpI64 | Opcode::CmpU64))
                    && matches!(op2, Some(Opcode::BrIfTrue | Opcode::BrIfFalse))
                {
                    let (cond_raw, cmp_dst, a, b) = dec_rrr(self.code[i]);
                    let (rel, br_cond, _) = dec_br(self.code[i + 1]);
                    if cmp_dst == br_cond && read_cnt[cmp_dst as usize] == 1 {
                        if let Some(cond) = CmpCond::from_u8(cond_raw) {
                            let effective = if op2 == Some(Opcode::BrIfTrue) {
                                cond
                            } else {
                                invert_cmp_cond(cond)
                            };
                            let fused_op =
                                fused_jmp_if_opcode(op1 == Some(Opcode::CmpI64), effective);
                            // 暂存原始绝对目标在 rel24 中，下一阶段统一重映射
                            let orig_target = (i as i64 + 2 + rel as i64) as i32;
                            new_code.push(enc_br(fused_op, orig_target, a, b));
                            old_to_new[i + 1] = new_code.len() - 1;
                            fused_any = true;
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            // 未融合指令若是相对跳转，先把原绝对目标临时记下
            let ins = self.code[i];
            let op = Opcode::from_u8(dec_op_raw(ins));
            match op {
                Some(Opcode::Jmp) => {
                    let (_, _, imm) = dec_ri(ins);
                    let orig_target = (i as i64 + 1 + (imm as i32) as i64) as u32;
                    new_code.push(enc_ri(Opcode::Jmp, 0, 0, orig_target));
                }
                Some(
                    o @ (Opcode::BrIfTrue
                    | Opcode::BrIfFalse
                    | Opcode::JmpIfEqI64
                    | Opcode::JmpIfNeI64
                    | Opcode::JmpIfLtI64
                    | Opcode::JmpIfLeI64
                    | Opcode::JmpIfGtI64
                    | Opcode::JmpIfGeI64
                    | Opcode::JmpIfEqU64
                    | Opcode::JmpIfNeU64
                    | Opcode::JmpIfLtU64
                    | Opcode::JmpIfLeU64
                    | Opcode::JmpIfGtU64
                    | Opcode::JmpIfGeU64
                    | Opcode::LoopIncLtI64
                    | Opcode::LoopIncLtU64),
                ) => {
                    let (rel, a, b) = dec_br(ins);
                    let orig_target = (i as i64 + 1 + rel as i64) as i32;
                    new_code.push(enc_br(o, orig_target, a, b));
                }
                _ => new_code.push(ins),
            }
            i += 1;
        }
        old_to_new[n] = new_code.len();
        if !fused_any {
            return;
        }

        // 4. 将所有临时绝对目标重映射为新相对偏移
        for (new_pc, ins) in new_code.iter_mut().enumerate() {
            let Some(op) = Opcode::from_u8(dec_op_raw(*ins)) else {
                continue;
            };
            match op {
                Opcode::Jmp => {
                    let (_, _, old_tgt) = dec_ri(*ins);
                    let new_tgt = old_to_new[old_tgt as usize];
                    let rel = (new_tgt as i64 - (new_pc as i64 + 1)) as i32;
                    *ins = enc_ri(Opcode::Jmp, 0, 0, rel as u32);
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (old_tgt, a, b) = dec_br(*ins);
                    let new_tgt = old_to_new[old_tgt as usize];
                    let rel = (new_tgt as i64 - (new_pc as i64 + 1)) as i32;
                    *ins = enc_br(op, rel, a, b);
                }
                _ => {}
            }
        }
        // 重映射本函数所属 JumpTable 与 line_table
        for jti in jt_ids {
            if let Some(jt) = self.mb.jump_tables.get_mut(jti) {
                for t in jt.iter_mut() {
                    *t = old_to_new[*t as usize] as u32;
                }
            }
        }
        let mut new_lines: Vec<(u32, u32)> = Vec::with_capacity(self.line_table.len());
        for &(old_pc, line) in &self.line_table {
            let np = old_to_new[old_pc as usize] as u32;
            if new_lines.last().is_some_and(|&(p, _)| p == np) {
                new_lines.last_mut().unwrap().1 = line;
            } else {
                new_lines.push((np, line));
            }
        }
        self.code = new_code;
        self.line_table = new_lines;
    }
}

// ==================== 纯辅助函数 ====================

#[inline]
const fn len_r_fix(r: u16) -> u16 {
    r
}

/// 若 `ins` 唯一写出单个标量/指针寄存器 `old_dst` 且所有操作数先读后写，则改写其目标为 `new_dst`。
fn try_retarget_single_dst(ins: u64, old_dst: u16, new_dst: u16, reg_types: &[RegTy]) -> Option<u64> {
    let op = Opcode::from_u8(dec_op_raw(ins))?;
    match op {
        Opcode::Mov
        | Opcode::AsConstPtr
        | Opcode::AsStateView
        | Opcode::AddI64
        | Opcode::SubI64
        | Opcode::MulI64
        | Opcode::DivI64
        | Opcode::RemI64
        | Opcode::NegI64
        | Opcode::AddU64
        | Opcode::SubU64
        | Opcode::MulU64
        | Opcode::DivU64
        | Opcode::RemU64
        | Opcode::MulPriceQty
        | Opcode::MulFixedBps
        | Opcode::IntBinNarrow
        | Opcode::IntNegNarrow
        | Opcode::IntMethod
        | Opcode::IntWiden
        | Opcode::NotBool
        | Opcode::CmpBool
        | Opcode::CmpI64
        | Opcode::CmpU64
        | Opcode::CmpNarrow
        | Opcode::StrEq
        | Opcode::SliceEq
        | Opcode::OptSliceEq
        | Opcode::AggEq
        | Opcode::LoadVal
        | Opcode::ReadTag
        | Opcode::ElemMutPtr
        | Opcode::ElemConstPtr
        | Opcode::SliceLen
        | Opcode::SliceSub
        | Opcode::OptSliceSome
        | Opcode::OptSliceIsSome
        | Opcode::OptSliceUnwrap
        | Opcode::FixedStrLen
        | Opcode::FixedStrEqStr
        | Opcode::RingBufLen
        | Opcode::RingBufTryPush
        | Opcode::RingBufElemConstPtr => {
            let (aux, dst, a, b) = dec_rrr(ins);
            if dst == old_dst {
                Some(enc_rrr(op, aux, new_dst, a, b))
            } else {
                None
            }
        }
        Opcode::StrOp => {
            let (aux, dst, a, b) = dec_rrr(ins);
            if StrOpKind::from_u8(aux).is_some_and(|k| !k.writes_option_ptr()) && dst == old_dst {
                Some(enc_rrr(op, aux, new_dst, a, b))
            } else {
                None
            }
        }
        Opcode::ConstBool
        | Opcode::ConstI32Sign
        | Opcode::ConstU32Zero
        | Opcode::Const64
        | Opcode::ConstStr
        | Opcode::FrameSlotPtr
        | Opcode::OptSliceNone => {
            let (aux, dst, imm) = dec_ri(ins);
            if dst == old_dst {
                Some(enc_ri(op, aux, new_dst, imm))
            } else {
                None
            }
        }
        Opcode::FieldMutPtr
        | Opcode::FieldConstPtr
        | Opcode::ArrayAsSlice
        | Opcode::LoadBoolOff
        | Opcode::LoadI8Off
        | Opcode::LoadI16Off
        | Opcode::LoadI32Off
        | Opcode::LoadI64Off
        | Opcode::LoadU8Off
        | Opcode::LoadU16Off
        | Opcode::LoadU32Off
        | Opcode::LoadU64Off
        | Opcode::LoadStrOff => {
            let (dst, base, off24) = dec_ptr_off(ins);
            if dst == old_dst {
                Some(enc_ptr_off(op, new_dst, base, off24))
            } else {
                None
            }
        }
        Opcode::VariantLoadField => {
            let (dst, base, v12, f12) = dec_ptr_var(ins);
            if dst == old_dst
                && !matches!(
                    reg_types.get(old_dst as usize),
                    Some(RegTy::MutPtr(_) | RegTy::I128Lo | RegTy::I128Hi)
                )
            {
                Some(enc_ptr_var(op, new_dst, base, v12, f12))
            } else {
                None
            }
        }
        _ => None,
    }
}

const fn binary_to_arith(op: BinaryOp) -> Result<ArithOp, String> {
    match op {
        BinaryOp::Add => Ok(ArithOp::Add),
        BinaryOp::Sub => Ok(ArithOp::Sub),
        BinaryOp::Mul => Ok(ArithOp::Mul),
        BinaryOp::Div => Ok(ArithOp::Div),
        BinaryOp::Rem => Ok(ArithOp::Rem),
        _ => Err(String::new()),
    }
}

const fn invert_cmp_cond(c: CmpCond) -> CmpCond {
    match c {
        CmpCond::Eq => CmpCond::Ne,
        CmpCond::Ne => CmpCond::Eq,
        CmpCond::Lt => CmpCond::Ge,
        CmpCond::Le => CmpCond::Gt,
        CmpCond::Gt => CmpCond::Le,
        CmpCond::Ge => CmpCond::Lt,
    }
}

const fn fused_jmp_if_opcode(is_i64: bool, c: CmpCond) -> Opcode {
    if is_i64 {
        match c {
            CmpCond::Eq => Opcode::JmpIfEqI64,
            CmpCond::Ne => Opcode::JmpIfNeI64,
            CmpCond::Lt => Opcode::JmpIfLtI64,
            CmpCond::Le => Opcode::JmpIfLeI64,
            CmpCond::Gt => Opcode::JmpIfGtI64,
            CmpCond::Ge => Opcode::JmpIfGeI64,
        }
    } else {
        match c {
            CmpCond::Eq => Opcode::JmpIfEqU64,
            CmpCond::Ne => Opcode::JmpIfNeU64,
            CmpCond::Lt => Opcode::JmpIfLtU64,
            CmpCond::Le => Opcode::JmpIfLeU64,
            CmpCond::Gt => Opcode::JmpIfGtU64,
            CmpCond::Ge => Opcode::JmpIfGeU64,
        }
    }
}

/// 跨包热更包编译静态调用图 BFS 闭包结果。
#[derive(Default)]
pub(crate) struct HotfixReachableSet {
    pub(crate) user_fns: HashSet<String>,
    pub(crate) mono_fns: HashSet<String>,
    pub(crate) impl_methods: HashSet<String>,
    pub(crate) owned_iters: HashSet<String>,
    pub(crate) required_states: BTreeSet<String>,
    pub(crate) errors: Vec<String>,
}

enum ClosureWork {
    User(String),
    Mono(String),
    ImplMethod(String),
}

struct ClosureCtx<'a> {
    info: &'a TypeInfo,
    hotfix_pkg_id: usize,
    user_decls: HashMap<String, (usize, ModuleKind, &'a FnDecl)>,
    mono_decls: HashMap<String, (usize, &'a MonoFnDecl)>,
    impl_decls: HashMap<String, (usize, ModuleKind, &'a ImplMethodDef, &'a ImplMethodInfo)>,
    cl: HotfixReachableSet,
    queue: VecDeque<ClosureWork>,
}

impl<'a> ClosureCtx<'a> {
    fn enqueue_fn_key(&mut self, key: &str) {
        if self.user_decls.contains_key(key) {
            if self.cl.user_fns.insert(key.to_string()) {
                self.queue.push_back(ClosureWork::User(key.to_string()));
            }
        } else if self.mono_decls.contains_key(key) {
            if self.cl.mono_fns.insert(key.to_string()) {
                self.queue.push_back(ClosureWork::Mono(key.to_string()));
            }
        } else if self.impl_decls.contains_key(key) && self.cl.impl_methods.insert(key.to_string()) {
            self.queue
                .push_back(ClosureWork::ImplMethod(key.to_string()));
        }
    }

    fn enqueue_impl_key(&mut self, key: &str) {
        if self.impl_decls.contains_key(key) && self.cl.impl_methods.insert(key.to_string()) {
            self.queue
                .push_back(ClosureWork::ImplMethod(key.to_string()));
        }
    }

    fn visit_pipe(&mut self, pipe: &IterPipeKind) {
        if !pipe.is_borrowed() {
            self.cl.owned_iters.insert(pipe.canon_key());
        }
        match pipe {
            IterPipeKind::Take { inner }
            | IterPipeKind::Skip { inner }
            | IterPipeKind::StepBy { inner } => self.visit_pipe(inner),
            IterPipeKind::Filter { inner, pred_fn } => {
                self.enqueue_fn_key(pred_fn);
                self.visit_pipe(inner);
            }
            IterPipeKind::Map { inner, map_fn, .. } => {
                self.enqueue_fn_key(map_fn);
                self.visit_pipe(inner);
            }
            IterPipeKind::Chain { first, second, .. } => {
                self.visit_pipe(first);
                self.visit_pipe(second);
            }
            IterPipeKind::UserOwned { ty, .. } => {
                let tkey = ty.strip_refinement().target_type_key();
                if let Some(m) = self
                    .info
                    .impls
                    .get(&("Iterator".to_string(), tkey))
                    .and_then(|im| im.methods.get("next"))
                {
                    self.enqueue_impl_key(&m.fn_key.clone());
                }
            }
            IterPipeKind::Range { .. }
            | IterPipeKind::ArrayRef { .. }
            | IterPipeKind::SliceRef { .. }
            | IterPipeKind::RingBufRef { .. }
            | IterPipeKind::HotListRef { .. } => {}
        }
    }

    fn visit_block(&mut self, blk: &Block, check_pulled_hotfix: bool) {
        for s in &blk.stmts {
            self.visit_stmt(s, check_pulled_hotfix);
        }
        if let Some(tail) = &blk.tail {
            self.visit_expr(tail, check_pulled_hotfix);
        }
    }

    fn visit_if(&mut self, node: &IfNode, check_pulled_hotfix: bool) {
        self.visit_expr(&node.cond, check_pulled_hotfix);
        self.visit_block(&node.then_block, check_pulled_hotfix);
        if let Some(eb) = &node.else_branch {
            match eb.as_ref() {
                ElseBranch::Block(b) => self.visit_block(b, check_pulled_hotfix),
                ElseBranch::ElseIf(ei) => self.visit_if(ei, check_pulled_hotfix),
            }
        }
    }

    fn visit_stmt(&mut self, stmt: &Stmt, check_pulled_hotfix: bool) {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
                self.visit_expr(value, check_pulled_hotfix);
            }
            Stmt::Assign { target, value, .. } => {
                self.visit_expr(target, check_pulled_hotfix);
                self.visit_expr(value, check_pulled_hotfix);
            }
            Stmt::If(node) => self.visit_if(node, check_pulled_hotfix),
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                self.visit_expr(scrutinee, check_pulled_hotfix);
                for a in arms {
                    self.visit_expr(&a.body, check_pulled_hotfix);
                }
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                self.visit_expr(start, check_pulled_hotfix);
                self.visit_expr(end, check_pulled_hotfix);
                self.visit_block(body, check_pulled_hotfix);
            }
            Stmt::ForIter { iter, body, .. } => {
                if let Some(ity) = self.info.expr_tys.get(&iter.id) {
                    let base = ity.strip_refinement();
                    if let Ty::Iter(pipe) = &base {
                        self.visit_pipe(pipe);
                    } else if let Some(im) = self
                        .info
                        .impls
                        .get(&("Iterator".to_string(), base.target_type_key()))
                    {
                        if let Some(m) = im.methods.get("next") {
                            self.enqueue_impl_key(&m.fn_key.clone());
                        }
                        if let Some(item_ty) = im.assoc_types.get("Item").cloned() {
                            let pipe = IterPipeKind::UserOwned {
                                ty: Box::new(base),
                                item: Box::new(item_ty),
                            };
                            self.cl.owned_iters.insert(pipe.canon_key());
                        }
                    }
                }
                self.visit_expr(iter, check_pulled_hotfix);
                self.visit_block(body, check_pulled_hotfix);
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }

    fn visit_expr(&mut self, expr: &Expr, check_pulled_hotfix: bool) {
        if let Some(target) = self.info.resolved_paths.get(&expr.id) {
            match target {
                ResolvedPathTarget::FnCall(k) => self.enqueue_fn_key(&k.clone()),
                ResolvedPathTarget::MonoFnCall(k) => {
                    if self.mono_decls.contains_key(k) && self.cl.mono_fns.insert(k.clone()) {
                        self.queue.push_back(ClosureWork::Mono(k.clone()));
                    }
                }
                ResolvedPathTarget::StateBlockCtor(s)
                | ResolvedPathTarget::StateMachineInit(s, _)
                    if check_pulled_hotfix =>
                {
                    self.cl.errors.push(format!(
                        "hotfix reachable helper cannot construct state/machine '{s}'"
                    ));
                }
                _ => {}
            }
        }
        match self.info.resolved_methods.get(&expr.id) {
            Some(ResolvedMethodTarget::ImplMethod { fn_key, .. }) => {
                self.enqueue_impl_key(&fn_key.clone());
            }
            Some(ResolvedMethodTarget::IterOp { op, pipe }) => {
                self.visit_pipe(pipe);
                match op {
                    IterMethodOp::Filter(k)
                    | IterMethodOp::Map(k)
                    | IterMethodOp::Any(k)
                    | IterMethodOp::All(k)
                    | IterMethodOp::Find(k)
                    | IterMethodOp::Fold(k) => self.enqueue_fn_key(&k.clone()),
                    _ => {}
                }
            }
            _ => {}
        }
        if let Some(fp) = self.info.format_plans.get(&expr.id) {
            for arg in &fp.args {
                if let crate::types::FormatArgMode::CustomDebugCall { fn_key, .. } = arg {
                    self.enqueue_impl_key(&fn_key.clone());
                }
            }
        }
        if let Some(Ty::Iter(pipe)) = self
            .info
            .expr_tys
            .get(&expr.id)
            .map(|ety| ety.strip_refinement())
        {
            self.visit_pipe(&pipe);
        }

        match &expr.kind {
            ExprKind::FieldAccess { base, .. } => self.visit_expr(base, check_pulled_hotfix),
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                if check_pulled_hotfix
                    && method == "step"
                    && self
                        .info
                        .expr_tys
                        .get(&receiver.id)
                        .is_some_and(|rty| matches!(rty.strip_refinement(), Ty::StateMachine(_)))
                {
                    self.cl.errors.push(
                        "hotfix reachable helper cannot call StateMachine::step".to_string(),
                    );
                }
                self.visit_expr(receiver, check_pulled_hotfix);
                for a in args {
                    self.visit_expr(a, check_pulled_hotfix);
                }
            }
            ExprKind::Index { base, index } => {
                self.visit_expr(base, check_pulled_hotfix);
                self.visit_expr(index, check_pulled_hotfix);
            }
            ExprKind::Try { expr: inner } | ExprKind::Unary { expr: inner, .. } => {
                self.visit_expr(inner, check_pulled_hotfix);
            }
            ExprKind::FnCall { args, .. }
            | ExprKind::PathCall { args, .. }
            | ExprKind::EmbedBytes { args }
            | ExprKind::EmbedStr { args }
            | ExprKind::Format { args } => {
                for a in args {
                    self.visit_expr(a, check_pulled_hotfix);
                }
            }
            ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
                if check_pulled_hotfix
                    && self
                        .info
                        .expr_tys
                        .get(&expr.id)
                        .is_some_and(|ty| ty.contains_state_or_sm(self.info.tables()))
                {
                    self.cl.errors.push(
                        "hotfix reachable helper cannot construct StateBlock or StateMachine"
                            .to_string(),
                    );
                }
                for (_, fe, _) in fields {
                    self.visit_expr(fe, check_pulled_hotfix);
                }
            }
            ExprKind::ArrayLit { elems } => {
                for e in elems {
                    self.visit_expr(e, check_pulled_hotfix);
                }
            }
            ExprKind::ArrayRepeat { init, .. } => self.visit_expr(init, check_pulled_hotfix),
            ExprKind::Range { start, end, .. } | ExprKind::Binary { left: start, right: end, .. } => {
                self.visit_expr(start, check_pulled_hotfix);
                self.visit_expr(end, check_pulled_hotfix);
            }
            ExprKind::If(node) => self.visit_if(node, check_pulled_hotfix),
            ExprKind::Match { scrutinee, arms } => {
                self.visit_expr(scrutinee, check_pulled_hotfix);
                for a in arms {
                    self.visit_expr(&a.body, check_pulled_hotfix);
                }
            }
            ExprKind::Block(b) => self.visit_block(b, check_pulled_hotfix),
            ExprKind::Await { call } => self.visit_expr(call, check_pulled_hotfix),
            ExprKind::With(w) => {
                for m in &w.methods {
                    for s in &m.body {
                        self.visit_stmt(s, check_pulled_hotfix);
                    }
                }
                self.visit_block(&w.body, check_pulled_hotfix);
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

    #[allow(clippy::too_many_arguments)]
    fn validate_pulled_fn(
        &mut self,
        pkg_id: usize,
        module_kind: ModuleKind,
        desc: &str,
        params: &[Ty],
        ret: &Ty,
        reads: &[String],
        effects: &[String],
    ) -> bool {
        if module_kind == ModuleKind::State {
            self.cl.errors.push(format!(
                "hotfix package cannot pull state-module function '{desc}'"
            ));
        }
        for rk in reads {
            self.cl.required_states.insert(rk.clone());
        }
        let is_pulled_non_hotfix =
            pkg_id != self.hotfix_pkg_id || module_kind != ModuleKind::Hotfix;
        if is_pulled_non_hotfix {
            for p in params {
                if p.contains_state_or_sm(self.info.tables()) {
                    self.cl.errors.push(format!(
                        "hotfix helper '{desc}' cannot take StateBlock/StateMachine parameter"
                    ));
                }
            }
            if ret.contains_state_or_sm(self.info.tables()) {
                self.cl.errors.push(format!(
                    "hotfix helper '{desc}' cannot return StateBlock/StateMachine"
                ));
            }
            for ek in effects {
                let short = ek.rsplit("::").next().unwrap_or(ek.as_str());
                if matches!(short, "Fs" | "Process" | "Net" | "RawSocket" | "UnsafeHost") {
                    self.cl.errors.push(format!(
                        "hotfix helper '{desc}' cannot use forbidden effect '{short}'"
                    ));
                }
            }
        }
        is_pulled_non_hotfix
    }
}

/// 从指定热更包根函数出发执行静态调用图 BFS，收集全部可达跨包助函数、拥有型迭代器与冷态依赖。
pub(crate) fn compute_hotfix_reachable_closure(
    modules: &[ParsedModule],
    info: &TypeInfo,
    hotfix_pkg_id: usize,
) -> HotfixReachableSet {
    let mut mod_pkg_map = HashMap::new();
    let mut user_decls = HashMap::new();
    let mut impl_decls = HashMap::new();
    let mut mono_decls = HashMap::new();

    for pm in modules {
        mod_pkg_map.insert(pm.mod_id, pm.pkg_id);
        for (item_idx, item) in pm.program.items.iter().enumerate() {
            match item {
                Item::Fn(f) if f.type_params.is_empty() => {
                    let key = format!("{}{}", pm.key_prefix, f.name);
                    user_decls.insert(key, (pm.pkg_id, pm.effective_kind, f));
                }
                Item::Impl(im) => {
                    if let Some(im_def) = info
                        .impls
                        .values()
                        .find(|d| d.ast_loc == Some((pm.mod_id, item_idx)))
                    {
                        for mdecl in &im.methods {
                            if let Some(minfo) = im_def.methods.get(&mdecl.name) {
                                impl_decls.insert(
                                    minfo.fn_key.clone(),
                                    (pm.pkg_id, pm.effective_kind, mdecl, minfo),
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for m in &info.mono_fn_decls {
        let pkg_id = mod_pkg_map.get(&m.mod_id).copied().unwrap_or(usize::MAX);
        mono_decls.insert(m.mono_key.clone(), (pkg_id, m));
    }

    let mut ctx = ClosureCtx {
        info,
        hotfix_pkg_id,
        user_decls,
        mono_decls,
        impl_decls,
        cl: HotfixReachableSet::default(),
        queue: VecDeque::new(),
    };

    // 1. 注册热更包自身的全部非泛型函数、impl 方法与本包单态化实例为 BFS 根集
    let hotfix_roots: Vec<ClosureWork> = {
        let mut roots = Vec::new();
        for (k, (pid, _, _)) in &ctx.user_decls {
            if *pid == hotfix_pkg_id {
                roots.push(ClosureWork::User(k.clone()));
            }
        }
        for (k, (pid, _, _, _)) in &ctx.impl_decls {
            if *pid == hotfix_pkg_id {
                roots.push(ClosureWork::ImplMethod(k.clone()));
            }
        }
        for (k, (pid, _)) in &ctx.mono_decls {
            if *pid == hotfix_pkg_id {
                roots.push(ClosureWork::Mono(k.clone()));
            }
        }
        roots
    };
    for r in hotfix_roots {
        match r {
            ClosureWork::User(k) => {
                if ctx.cl.user_fns.insert(k.clone()) {
                    ctx.queue.push_back(ClosureWork::User(k));
                }
            }
            ClosureWork::Mono(k) => {
                if ctx.cl.mono_fns.insert(k.clone()) {
                    ctx.queue.push_back(ClosureWork::Mono(k));
                }
            }
            ClosureWork::ImplMethod(k) => {
                if ctx.cl.impl_methods.insert(k.clone()) {
                    ctx.queue.push_back(ClosureWork::ImplMethod(k));
                }
            }
        }
    }

    // 2. 广度优先遍历可达调用图
    while let Some(item) = ctx.queue.pop_front() {
        match item {
            ClosureWork::User(key) => {
                let Some(&(pkg_id, mkind, decl)) = ctx.user_decls.get(&key) else {
                    continue;
                };
                let (params, ret, effects) = ctx
                    .info
                    .fn_sigs
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| (Vec::new(), Ty::Unit, Vec::new()));
                let reads = ctx.info.fn_reads.get(&key).cloned().unwrap_or_default();
                let check_pulled =
                    ctx.validate_pulled_fn(pkg_id, mkind, &key, &params, &ret, &reads, &effects);
                for req in &decl.requires {
                    ctx.visit_expr(req, check_pulled);
                }
                for ens in &decl.ensures {
                    ctx.visit_expr(ens, check_pulled);
                }
                for s in &decl.body {
                    ctx.visit_stmt(s, check_pulled);
                }
            }
            ClosureWork::Mono(mkey) => {
                let Some(&(pkg_id, mono)) = ctx.mono_decls.get(&mkey) else {
                    continue;
                };
                let check_pulled = ctx.validate_pulled_fn(
                    pkg_id,
                    mono.module_kind,
                    &mkey,
                    &mono.param_tys,
                    &mono.ret_ty,
                    &mono.reads,
                    &mono.effects,
                );
                for req in &mono.decl.requires {
                    ctx.visit_expr(req, check_pulled);
                }
                for ens in &mono.decl.ensures {
                    ctx.visit_expr(ens, check_pulled);
                }
                for s in &mono.decl.body {
                    ctx.visit_stmt(s, check_pulled);
                }
            }
            ClosureWork::ImplMethod(fkey) => {
                let Some(&(pkg_id, mkind, mdecl, minfo)) = ctx.impl_decls.get(&fkey) else {
                    continue;
                };
                let check_pulled = ctx.validate_pulled_fn(
                    pkg_id,
                    mkind,
                    &fkey,
                    &minfo.params,
                    &minfo.ret_ty,
                    &minfo.reads,
                    &minfo.effects,
                );
                for req in &mdecl.requires {
                    ctx.visit_expr(req, check_pulled);
                }
                for ens in &mdecl.ensures {
                    ctx.visit_expr(ens, check_pulled);
                }
                for s in &mdecl.body {
                    ctx.visit_stmt(s, check_pulled);
                }
            }
        }
    }

    ctx.cl
}

const fn load_off_opcode_for_kind(kind: &LayoutKind) -> Option<Opcode> {
    match kind {
        LayoutKind::Bool => Some(Opcode::LoadBoolOff),
        LayoutKind::Int(IntWidth::I8) => Some(Opcode::LoadI8Off),
        LayoutKind::Int(IntWidth::I16) => Some(Opcode::LoadI16Off),
        LayoutKind::Int(IntWidth::I32) => Some(Opcode::LoadI32Off),
        LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Some(Opcode::LoadI64Off)
        }
        LayoutKind::Int(IntWidth::U8) => Some(Opcode::LoadU8Off),
        LayoutKind::Int(IntWidth::U16) => Some(Opcode::LoadU16Off),
        LayoutKind::Int(IntWidth::U32) => Some(Opcode::LoadU32Off),
        LayoutKind::Int(IntWidth::U64) => Some(Opcode::LoadU64Off),
        LayoutKind::Int(IntWidth::I128) => Some(Opcode::LoadI128Off),
        LayoutKind::Str => Some(Opcode::LoadStrOff),
        _ => None,
    }
}

const fn store_off_opcode_for_kind(kind: &LayoutKind) -> Option<Opcode> {
    match kind {
        LayoutKind::Bool => Some(Opcode::StoreBoolOff),
        LayoutKind::Int(IntWidth::I8) => Some(Opcode::StoreI8Off),
        LayoutKind::Int(IntWidth::I16) => Some(Opcode::StoreI16Off),
        LayoutKind::Int(IntWidth::I32) => Some(Opcode::StoreI32Off),
        LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Some(Opcode::StoreI64Off)
        }
        LayoutKind::Int(IntWidth::U8) => Some(Opcode::StoreU8Off),
        LayoutKind::Int(IntWidth::U16) => Some(Opcode::StoreU16Off),
        LayoutKind::Int(IntWidth::U32) => Some(Opcode::StoreU32Off),
        LayoutKind::Int(IntWidth::U64) => Some(Opcode::StoreU64Off),
        LayoutKind::Int(IntWidth::I128) => Some(Opcode::StoreI128Off),
        LayoutKind::Str => Some(Opcode::StoreStrOff),
        _ => None,
    }
}
