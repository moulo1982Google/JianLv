//! 简律 (Jian) Step 2A 强制字节码校验器（Bytecode Verifier · 6 阶段 Fail-Closed）。
//!
//! 严格遵循 `docs/design/step-2a-mir-jbc-and-tier0-vm.md`（Rev.4 终审定稿）§5：
//! - 不可绕过类型令牌：`VerifiedModule` 字段全私有，仅可由 `verify_jbc_bytes` / `verify_module` 签发；
//! - P1：容器魔数/版本/保留标志/长度/SHA-256/配额/UTF-8/`StringPool[0] == ""`；
//! - P2：三色 DFS 布局无环、指标与四项传递标志重算、`StateMachine` `variants[0].is_initial`、全量 `StateBlock -> ColdSchemaTable` 覆盖与 `schema_hash` / `cold_schema_hash` 独立重算；
//! - P3：入口函数与签名校验、严格非重叠对齐 `frame_slots`、`reads_states`、字符串独立判定的高危效应核对、以及 100% 严禁 `CONTAINS_STATE_OR_SM` `MutPtr`/`frame_slots`/`sret` 的 `Hotfix` 防火墙；
//! - P4：全指令集穷尽校验（池索引上界、窄立即数与 `Bool` 值域、积/和/不透明容器隔离、原子零可变内部指针 `VariantStoreField`/`VariantLoadField` 与 `Hotfix` 只读冷态 `ConstPtr` 投影、粘滞只读污染、跳转与终结符）；
//! - P5：可达块 $\top = \text{ALL\_ONES}$ 单调不动点 CFG 必初始化数据流（覆盖全部非标量句柄）；
//! - P6：跨函数 `Call` / `EffectCall` 实参窗口、`dst`（`Void`/`I128`）、`required_effects`、`reads_states` 与 `Hotfix` 调有状态函数拦截。

use crate::abi::ModuleKind;
use crate::abi::is_forbidden_hotfix_effect_name;
use crate::diag::{Diagnostic, Span};
use crate::jbc::{
    code_to_int_width, dec_br, dec_call, dec_op_raw, dec_ptr_off, dec_ptr_var, dec_ri, dec_rrr,
    decode_jbc, fn_flags, jbc_flags, jbc_limits, ArithOp, CmpCond, HotJsonOp, HotListOp,
    HotMapOp, HotNewKind, HotSetOp, HotStrBufOp, IntMethodOp, JbcFunc, JbcModule, Opcode, RegTy,
    StrOpKind, TrapKind, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use crate::layout::{
    analyze_layout_derive_caps, compute_cold_schema_hash, compute_cold_table_hash,
    compute_wire_bytes, layout_flags, recompute_layout_metrics, ColdSchemaRole, LayoutDeriveCaps,
    LayoutId, LayoutKind,
};
use crate::abi::IntWidth;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_VERIFIED_MODULE_ID: AtomicU64 = AtomicU64::new(1);

/// 经 6 阶段 Fail-Closed 校验器签发的不可伪造字节码令牌（`Vm::new` 唯一合法入口）。
#[derive(Clone, Debug)]
pub struct VerifiedModule {
    module_id: u64,
    module: JbcModule,
}

impl VerifiedModule {
    /// 只读访问已通过全部校验的底层 `.jbc` 模块。
    pub fn module(&self) -> &JbcModule {
        &self.module
    }

    /// 返回本次校验签发的进程内单调唯一模块身份编号（供 `Tier1Engine` 防跨模块错配挂载）。
    #[inline]
    pub fn module_id(&self) -> u64 {
        self.module_id
    }
}

/// 从原始 `.jbc` 字节流执行完整 P1–P6 校验并签发 `VerifiedModule`。
pub fn verify_jbc_bytes(file: &str, bytes: &[u8]) -> Result<VerifiedModule, Vec<Diagnostic>> {
    let module = decode_jbc(file, bytes).map_err(|d| vec![*d])?;
    verify_module(file, module)
}

/// 对已解码或内存构造的 `JbcModule` 执行完整 P1–P6 校验并签发 `VerifiedModule`。
pub fn verify_module(file: &str, module: JbcModule) -> Result<VerifiedModule, Vec<Diagnostic>> {
    let mut v = Verifier {
        file,
        m: &module,
        diags: Vec::new(),
        cold_state_layout_ids: HashSet::new(),
        derive_caps: LayoutDeriveCaps::default(),
    };
    v.run_all();
    if v.diags.is_empty() {
        let module_id = NEXT_VERIFIED_MODULE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(VerifiedModule { module_id, module })
    } else {
        Err(v.diags)
    }
}

struct Verifier<'a> {
    file: &'a str,
    m: &'a JbcModule,
    diags: Vec<Diagnostic>,
    cold_state_layout_ids: HashSet<LayoutId>,
    derive_caps: LayoutDeriveCaps,
}

/// 单个指令为 P5 CFG 数据流导出的读/写句柄寄存器与后继 PC 列表。
struct InstFlow {
    read_handles: Vec<u16>,
    def_handles: Vec<u16>,
    succs: Vec<usize>,
}

impl<'a> Verifier<'a> {
    fn run_all(&mut self) {
        self.phase1_container_invariants();
        if !self.diags.is_empty() {
            return;
        }
        self.phase2_layouts_and_cold_schemas();
        if !self.diags.is_empty() {
            return;
        }
        self.derive_caps = analyze_layout_derive_caps(&self.m.layouts);
        self.phase3_effects_and_functions();
        if !self.diags.is_empty() {
            return;
        }
        for fi in 0..self.m.functions.len() {
            let flows = self.phase4_and_6_instructions(fi);
            if self.diags.is_empty() {
                self.phase5_definite_init(fi, &flows);
            }
        }
    }

    fn err(&mut self, code: &'static str, msg_key: &'static str, args: &[(&str, String)]) {
        let mut d = Diagnostic::error_key(code, msg_key, self.file, Span::new(1, 1, 1));
        for (k, v) in args {
            d = d.with_arg(*k, v.clone());
        }
        self.diags.push(d);
    }

    fn err_inst(&mut self, code: &'static str, func: &str, pc: usize, detail: impl Into<String>) {
        let msg_key: &'static str = match code {
            "E_JBC_INVALID_OPCODE" => "E_JBC_INVALID_OPCODE.msg",
            "E_JBC_REG_OOB" => "E_JBC_REG_OOB.msg",
            "E_JBC_TYPE_MISMATCH" => "E_JBC_TYPE_MISMATCH.msg",
            "E_JBC_WRITE_THROUGH_READONLY" => "E_JBC_WRITE_THROUGH_READONLY.msg",
            "E_JBC_OFFSET_OOB" => "E_JBC_OFFSET_OOB.msg",
            "E_JBC_BAD_JUMP" => "E_JBC_BAD_JUMP.msg",
            "E_JBC_CALL_MISMATCH" => "E_JBC_CALL_MISMATCH.msg",
            "E_JBC_EFFECT_VIOLATION" => "E_JBC_EFFECT_VIOLATION.msg",
            "E_JBC_HOTFIX_VIOLATION" => "E_JBC_HOTFIX_VIOLATION.msg",
            "E_JBC_HOT_HANDLE_FORBIDDEN" => "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
            "E_JBC_ASYNC_VIOLATION" => "E_JBC_ASYNC_VIOLATION.msg",
            "E_JBC_HANDLER_BALANCE" => "E_JBC_HANDLER_BALANCE.msg",
            _ => "E_JBC_INVALID_OPCODE.msg",
        };
        self.err(
            code,
            msg_key,
            &[
                ("func", func.to_string()),
                ("pc", pc.to_string()),
                ("detail", detail.into()),
            ],
        );
    }

    // ==================== P1：内存级容器与配额复核 ====================

    fn phase1_container_invariants(&mut self) {
        if self.m.format_major != JBC_FORMAT_MAJOR
            || self.m.format_minor == 0
            || self.m.format_minor > JBC_FORMAT_MINOR
        {
            self.err(
                "E_JBC_UNSUPPORTED_VERSION",
                "E_JBC_UNSUPPORTED_VERSION.msg",
                &[
                    ("major", self.m.format_major.to_string()),
                    ("minor", self.m.format_minor.to_string()),
                ],
            );
        }
        if self.m.format_minor == 1 && !self.m.effect_handlers.is_empty() {
            self.err(
                "E_JBC_ASYNC_VIOLATION",
                "E_JBC_ASYNC_VIOLATION.msg",
                &[
                    ("func", "<module>".to_string()),
                    ("pc", "0".to_string()),
                    ("detail", "v0.1 module forbids non-empty effect_handlers".to_string()),
                ],
            );
        }
        if (self.m.flags & !jbc_flags::ALL_KNOWN) != 0 {
            self.err(
                "E_JBC_TRUNCATED",
                "E_JBC_TRUNCATED.msg",
                &[("detail", format!("flags=0x{:08x}", self.m.flags))],
            );
        }
        if self.m.string_pool.is_empty() || !self.m.string_pool[0].is_empty() {
            self.err(
                "E_JBC_INVALID_UTF8",
                "E_JBC_INVALID_UTF8.msg",
                &[("detail", "string_pool[0] != \"\"".to_string())],
            );
        }
        let mut total_str_bytes: usize = 0;
        let mut str_overflow = false;
        for s in &self.m.string_pool {
            match total_str_bytes.checked_add(s.len()) {
                Some(v) if v <= jbc_limits::MAX_STRING_POOL_BYTES => total_str_bytes = v,
                _ => {
                    str_overflow = true;
                    break;
                }
            }
        }
        if str_overflow {
            self.err(
                "E_JBC_LIMIT_EXCEEDED",
                "E_JBC_LIMIT_EXCEEDED.msg",
                &[("detail", format!("string_pool_bytes > {}", jbc_limits::MAX_STRING_POOL_BYTES))],
            );
        }
        let mut total_jt_entries: usize = 0;
        let mut jt_overflow = self.m.jump_tables.len() > jbc_limits::MAX_JUMP_TABLES;
        if !jt_overflow {
            for jt in &self.m.jump_tables {
                match total_jt_entries.checked_add(jt.len()) {
                    Some(v) if v <= jbc_limits::MAX_JUMP_TABLE_ENTRIES => total_jt_entries = v,
                    _ => {
                        jt_overflow = true;
                        break;
                    }
                }
            }
        }
        let handler_cap_overflow = self.m.effect_handlers.len() > jbc_limits::MAX_EFFECT_HANDLERS
            || self
                .m
                .effect_handlers
                .iter()
                .any(|h| h.capture_reg_tys.len() > jbc_limits::MAX_HANDLER_CAPTURES);
        if jt_overflow
            || handler_cap_overflow
            || self.m.const64.len() > jbc_limits::MAX_CONST_COUNT
            || self.m.const128.len() > jbc_limits::MAX_CONST_COUNT
            || self.m.layouts.len() > jbc_limits::MAX_LAYOUT_COUNT
            || self.m.cold_schemas.len() > jbc_limits::MAX_COLD_SCHEMA_COUNT
            || self.m.effects.len() > jbc_limits::MAX_EFFECT_COUNT
            || self.m.effect_call_sites.len() > jbc_limits::MAX_EFFECT_CALL_SITES
            || self.m.functions.len() > jbc_limits::MAX_FN_COUNT
        {
            self.err(
                "E_JBC_LIMIT_EXCEEDED",
                "E_JBC_LIMIT_EXCEEDED.msg",
                &[("detail", "section_count_limit".to_string())],
            );
        }
    }

    // ==================== P2：布局无环、指标重算与冷态 Schema 闭环 ====================

    fn phase2_layouts_and_cold_schemas(&mut self) {
        let n = self.m.layouts.len();
        // 1. 三色 DFS 检测环与非法子布局引用（0=未访, 1=在栈, 2=已完成）
        let mut color = vec![0u8; n];
        let mut topo_order = Vec::with_capacity(n);
        for i in 0..n {
            if color[i] == 0 {
                self.dfs_layout(i, &mut color, &mut topo_order);
            }
        }
        if !self.diags.is_empty() {
            return;
        }

        // 2. 按拓扑序校验每个布局的 size/align/flags 与状态机 step_fn_id
        for lid in topo_order {
            let l = &self.m.layouts[lid];
            if (l.flags & !layout_flags::ALL_KNOWN) != 0 {
                self.err(
                    "E_JBC_INVALID_LAYOUT",
                    "E_JBC_INVALID_LAYOUT.msg",
                    &[("detail", format!("L{lid} has unknown flags 0x{:04x}", l.flags))],
                );
                continue;
            }
            match recompute_layout_metrics(&l.kind, &self.m.layouts) {
                Ok((exp_sz, exp_al, exp_fl)) => {
                    if l.size != exp_sz || l.align != exp_al || l.flags != exp_fl {
                        self.err(
                            "E_JBC_INVALID_LAYOUT",
                            "E_JBC_INVALID_LAYOUT.msg",
                            &[(
                                "detail",
                                format!(
                                    "L{lid}({}) declared ({},{},0x{:x}) != recomputed ({exp_sz},{exp_al},0x{exp_fl:x})",
                                    l.canonical_name, l.size, l.align, l.flags
                                ),
                            )],
                        );
                    }
                }
                Err(msg) => {
                    self.err(
                        "E_JBC_INVALID_LAYOUT",
                        "E_JBC_INVALID_LAYOUT.msg",
                        &[("detail", format!("L{lid}: {msg}"))],
                    );
                }
            }
            if l.contains_hot_handle() && l.is_pod_bitwise_eq() {
                self.err(
                    "E_JBC_INVALID_LAYOUT",
                    "E_JBC_INVALID_LAYOUT.msg",
                    &[(
                        "detail",
                        format!("L{lid}({}) cannot combine CONTAINS_HOT_HANDLE with POD_BITWISE_EQ", l.canonical_name),
                    )],
                );
            }
            match &l.kind {
                LayoutKind::StateBlock { .. }
                | LayoutKind::StateMachine { .. }
                | LayoutKind::StateMachineEvent { .. }
                    if l.contains_hot_handle() =>
                {
                    self.err(
                        "E_JBC_HOT_HANDLE_FORBIDDEN",
                        "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                        &[(
                            "detail",
                            format!("L{lid}({}) cold state/state machine forbids CONTAINS_HOT_HANDLE", l.canonical_name),
                        )],
                    );
                }
                LayoutKind::HotList { elem_layout } => {
                    if self.m.layouts[*elem_layout as usize].contains_state_or_sm() {
                        self.err(
                            "E_JBC_HOT_HANDLE_FORBIDDEN",
                            "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                            &[(
                                "detail",
                                format!("HotList L{lid} forbids CONTAINS_STATE_OR_SM element L{elem_layout}"),
                            )],
                        );
                    }
                }
                LayoutKind::HotSet { elem_layout } => {
                    let el = &self.m.layouts[*elem_layout as usize];
                    if el.contains_state_or_sm() || el.contains_hot_handle() {
                        self.err(
                            "E_JBC_HOT_HANDLE_FORBIDDEN",
                            "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                            &[(
                                "detail",
                                format!("HotSet L{lid} forbids State/HotHandle element L{elem_layout}"),
                            )],
                        );
                    }
                }
                LayoutKind::HotMap {
                    key_layout,
                    val_layout,
                } => {
                    let kl = &self.m.layouts[*key_layout as usize];
                    let vl = &self.m.layouts[*val_layout as usize];
                    if kl.contains_state_or_sm() || kl.contains_hot_handle() || vl.contains_state_or_sm() {
                        self.err(
                            "E_JBC_HOT_HANDLE_FORBIDDEN",
                            "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                            &[(
                                "detail",
                                format!("HotMap L{lid} forbids State/HotHandle key L{key_layout} or State val L{val_layout}"),
                            )],
                        );
                    }
                }
                _ => {}
            }
            if let LayoutKind::StateMachine { step_fn_id, .. } = l.kind {
                if step_fn_id != u32::MAX {
                    match self.m.functions.get(step_fn_id as usize) {
                        Some(f) if (f.fn_flags & fn_flags::IS_SM_STEP) != 0 => {}
                        _ => self.err(
                            "E_JBC_INVALID_LAYOUT",
                            "E_JBC_INVALID_LAYOUT.msg",
                            &[(
                                "detail",
                                format!("L{lid} step_fn_id={step_fn_id} invalid or missing IS_SM_STEP"),
                            )],
                        ),
                    }
                }
            }
        }
        if !self.diags.is_empty() {
            return;
        }

        // 3. 核验 ColdSchemaTable（含重算 schema_hash、冷态零堆与全覆盖）
        let is_hotfix_pack = (self.m.flags & jbc_flags::HOTFIX_PACK) != 0;
        let mut seen_key = HashSet::new();
        let mut covered_state_lids = HashSet::new();
        for cs in &self.m.cold_schemas {
            if !seen_key.insert((cs.canonical_name.clone(), cs.role)) {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("duplicate ColdSchemaTable entry '{}' ({:?})", cs.canonical_name, cs.role))],
                );
                continue;
            }
            if is_hotfix_pack && cs.role != ColdSchemaRole::RequiredByHotfix {
                self.err(
                    "E_JBC_HOTFIX_VIOLATION",
                    "E_JBC_HOTFIX_VIOLATION.msg",
                    &[("detail", format!("HOTFIX_PACK forbids DefinedColdState '{}'", cs.canonical_name))],
                );
            }
            let Some(l) = self.m.layouts.get(cs.layout_id as usize) else {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("cold entry '{}' references out-of-bounds layout L{}", cs.canonical_name, cs.layout_id))],
                );
                continue;
            };
            if !matches!(l.kind, LayoutKind::StateBlock { .. }) {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("cold entry '{}' targets non-StateBlock layout L{}", cs.canonical_name, cs.layout_id))],
                );
                continue;
            }
            if (l.flags & layout_flags::CONTAINS_STR) != 0 {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("cold state '{}' contains non-zero-heap Str", cs.canonical_name))],
                );
                continue;
            }
            if l.contains_hot_handle() {
                self.err(
                    "E_JBC_HOT_HANDLE_FORBIDDEN",
                    "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                    &[("detail", format!("cold state '{}' forbids CONTAINS_HOT_HANDLE", cs.canonical_name))],
                );
                continue;
            }
            if l.canonical_name != cs.canonical_name || l.size != cs.size || l.align != cs.align {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("cold entry '{}' size/align/name mismatch with LayoutTable", cs.canonical_name))],
                );
                continue;
            }
            match compute_cold_schema_hash(&self.m.layouts, cs.layout_id) {
                Ok(recomputed) if recomputed == cs.schema_hash => {
                    covered_state_lids.insert(cs.layout_id);
                }
                Ok(_) => self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("cold entry '{}' schema_hash mismatch", cs.canonical_name))],
                ),
                Err(e) => self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", e)],
                ),
            }
        }

        // 强制 LayoutTable 中每一个 StateBlock 都在 ColdSchemaTable 中登记（闭环 C-03 盲区 B）
        for (idx, l) in self.m.layouts.iter().enumerate() {
            if matches!(l.kind, LayoutKind::StateBlock { .. }) {
                if (l.flags & layout_flags::CONTAINS_STR) != 0 {
                    self.err(
                        "E_JBC_COLD_SCHEMA_INVALID",
                        "E_JBC_COLD_SCHEMA_INVALID.msg",
                        &[("detail", format!("cold layout L{idx}('{}') contains Str", l.canonical_name))],
                    );
                }
                if !covered_state_lids.contains(&(idx as LayoutId)) {
                    self.err(
                        "E_JBC_COLD_SCHEMA_INVALID",
                        "E_JBC_COLD_SCHEMA_INVALID.msg",
                        &[("detail", format!("StateBlock L{idx}('{}') not registered in ColdSchemaTable", l.canonical_name))],
                    );
                }
            }
        }

        let recomputed_table_hash = compute_cold_table_hash(&self.m.cold_schemas);
        if recomputed_table_hash != self.m.cold_schema_hash {
            self.err(
                "E_JBC_COLD_SCHEMA_INVALID",
                "E_JBC_COLD_SCHEMA_INVALID.msg",
                &[("detail", "header cold_schema_hash mismatch with ColdSchemaTable".to_string())],
            );
        }
        self.cold_state_layout_ids = covered_state_lids;
    }

    fn dfs_layout(&mut self, cur: usize, color: &mut [u8], topo: &mut Vec<usize>) {
        color[cur] = 1;
        let children = layout_children(&self.m.layouts[cur].kind);
        for child in children {
            let ci = child as usize;
            if ci >= self.m.layouts.len() {
                self.err(
                    "E_JBC_INVALID_LAYOUT",
                    "E_JBC_INVALID_LAYOUT.msg",
                    &[("detail", format!("L{cur} references out-of-bounds child layout L{child}"))],
                );
                continue;
            }
            match color[ci] {
                1 => self.err(
                    "E_JBC_RECURSIVE_LAYOUT",
                    "E_JBC_RECURSIVE_LAYOUT.msg",
                    &[("detail", format!("L{cur} -> L{ci}"))],
                ),
                0 => self.dfs_layout(ci, color, topo),
                _ => {}
            }
        }
        color[cur] = 2;
        topo.push(cur);
    }

    // ==================== P3：效应、函数签名、非重叠栈槽与 Hotfix 防火墙 ====================

    fn phase3_effects_and_functions(&mut self) {
        // 1. 独立按 canonical_id 末段核验高危效应标记（防篡改置 0）
        for (ei, eff) in self.m.effects.iter().enumerate() {
            let tail = eff
                .canonical_id
                .rsplit("::")
                .next()
                .unwrap_or(&eff.canonical_id);
            let expected_forbidden = is_forbidden_hotfix_effect_name(tail);
            if eff.is_forbidden_hotfix != expected_forbidden {
                self.err(
                    "E_JBC_HOTFIX_VIOLATION",
                    "E_JBC_HOTFIX_VIOLATION.msg",
                    &[(
                        "detail",
                        format!(
                            "effect E{ei}('{}') is_forbidden_hotfix mismatch (expected {expected_forbidden})",
                            eff.canonical_id
                        ),
                    )],
                );
            }
            for m in &eff.methods {
                if self.m.format_minor == 1 && m.is_async {
                    self.err_inst(
                        "E_JBC_ASYNC_VIOLATION",
                        &format!("{}.{}", eff.canonical_id, m.name),
                        0,
                        "v0.1 module forbids async effect method",
                    );
                }
                if !self.is_valid_reg_ty(m.ret_reg_ty) || !Self::is_valid_return_reg_ty(m.ret_reg_ty) {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("{}.{}: ret_reg_ty={:?}", eff.canonical_id, m.name, m.ret_reg_ty))],
                    );
                }
                if matches!(m.ret_reg_ty, RegTy::HotHandle(_))
                    || (m.has_sret
                        && self
                            .m
                            .layouts
                            .get(m.sret_layout_id as usize)
                            .is_some_and(|l| l.contains_hot_handle()))
                    || m.param_reg_tys.iter().any(|pt| self.reg_ty_contains_hot_handle(*pt))
                {
                    self.err(
                        "E_JBC_HOT_HANDLE_FORBIDDEN",
                        "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                        &[("detail", format!("effect method '{}.{}' forbids HotHandle", eff.canonical_id, m.name))],
                    );
                }
                if m.has_sret
                    && ((m.sret_layout_id as usize) >= self.m.layouts.len()
                        || m.ret_reg_ty != RegTy::Void
                        || m.param_reg_tys.first() != Some(&RegTy::MutPtr(m.sret_layout_id)))
                {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("effect method '{}.{}' invalid sret signature", eff.canonical_id, m.name))],
                    );
                }
                self.check_param_reg_ty_list(
                    &m.param_reg_tys,
                    &format!("{}.{}", eff.canonical_id, m.name),
                );
            }
        }
        for (si, cs) in self.m.effect_call_sites.iter().enumerate() {
            let valid = self
                .m
                .effects
                .get(cs.eff_id as usize)
                .is_some_and(|e| (cs.method_idx as usize) < e.methods.len());
            if !valid {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("EffectCallSite[{si}] references invalid effect/method"))],
                );
            }
        }

        // 2. 入口函数核验
        let has_main = (self.m.flags & jbc_flags::HAS_MAIN) != 0;
        if has_main {
            match self.m.functions.get(self.m.entry_fn_id as usize) {
                Some(f)
                    if !f.has_sret
                        && f.param_reg_slots == 0
                        && f.ret_reg_ty == RegTy::I64 => {}
                _ => self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[(
                        "detail",
                        format!("entry_fn_id={} invalid or signature != () -> I64", self.m.entry_fn_id),
                    )],
                ),
            }
        } else if self.m.entry_fn_id != u32::MAX {
            self.err(
                "E_JBC_INVALID_FN",
                "E_JBC_INVALID_FN.msg",
                &[("detail", "entry_fn_id must be u32::MAX when HAS_MAIN is unset".to_string())],
            );
        }

        // 3. 逐函数签名、frame_slots 非重叠校验、reads_states 与 Hotfix 防火墙
        let is_hotfix_pack = (self.m.flags & jbc_flags::HOTFIX_PACK) != 0;
        for (fi, f) in self.m.functions.iter().enumerate() {
            if (f.fn_flags & !fn_flags::ALL_KNOWN) != 0 {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}('{}') has unknown fn_flags", f.name))],
                );
            }
            if f.code.len() > jbc_limits::MAX_CODE_LEN_PER_FN {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}({}).code={} > {}", f.name, f.code.len(), jbc_limits::MAX_CODE_LEN_PER_FN))],
                );
                continue;
            }
            if f.frame_slots.len() > jbc_limits::MAX_FRAME_SLOTS_PER_FN {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}({}).frame_slots={} > {}", f.name, f.frame_slots.len(), jbc_limits::MAX_FRAME_SLOTS_PER_FN))],
                );
                continue;
            }
            if f.reg_types.len() > jbc_limits::MAX_REGS_PER_FN {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}({}).regs={} > {}", f.name, f.reg_types.len(), jbc_limits::MAX_REGS_PER_FN))],
                );
                continue;
            }
            if (f.frame_mem_bytes as usize) > jbc_limits::MAX_FRAME_MEM_BYTES {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}({}).frame_mem={} > {}", f.name, f.frame_mem_bytes, jbc_limits::MAX_FRAME_MEM_BYTES))],
                );
                continue;
            }
            if (f.param_reg_slots as usize) > f.reg_types.len() {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}({}).param_reg_slots={} > {}", f.name, f.param_reg_slots, f.reg_types.len()))],
                );
                continue;
            }
            if !self.is_valid_reg_ty(f.ret_reg_ty) || !Self::is_valid_return_reg_ty(f.ret_reg_ty) {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}({}).ret_reg_ty={:?}", f.name, f.ret_reg_ty))],
                );
            }
            for (ri, &rt) in f.reg_types.iter().enumerate() {
                if !self.is_valid_reg_ty(rt) {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("F{fi}('{}') r{ri} invalid RegTy", f.name))],
                    );
                }
            }
            self.check_param_reg_ty_list(&f.reg_types[..f.param_reg_slots as usize], &f.name);

            if f.has_sret
                && ((f.sret_layout_id as usize) >= self.m.layouts.len()
                    || f.ret_reg_ty != RegTy::Void
                    || f.param_reg_slots < 1
                    || f.reg_types.first() != Some(&RegTy::MutPtr(f.sret_layout_id)))
            {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}('{}') sret signature mismatch", f.name))],
                );
            }

            // frame_slots 升序、严格互不重叠、对齐且不越出 frame_mem_bytes（u64::checked_add 防回绕）
            let mut prev_end: u64 = 0;
            for (si, sl) in f.frame_slots.iter().enumerate() {
                let Some(l) = self.m.layouts.get(sl.layout_id as usize) else {
                    self.err_inst(
                        "E_JBC_OFFSET_OOB",
                        &f.name,
                        0,
                        format!("frame_slots[{si}] references invalid layout L{}", sl.layout_id),
                    );
                    continue;
                };
                let off = sl.offset as u64;
                let align = (l.align as u64).max(1);
                if off < prev_end || !off.is_multiple_of(align) {
                    self.err_inst(
                        "E_JBC_OFFSET_OOB",
                        &f.name,
                        0,
                        format!("frame_slots[{si}] offset {off} overlaps previous slot or misaligned to {align}"),
                    );
                    continue;
                }
                let Some(end) = off.checked_add(l.size as u64) else {
                    self.err_inst("E_JBC_OFFSET_OOB", &f.name, 0, "frame_slot offset addition overflow");
                    continue;
                };
                if end > f.frame_mem_bytes as u64 {
                    self.err_inst(
                        "E_JBC_OFFSET_OOB",
                        &f.name,
                        0,
                        format!("frame_slots[{si}] end {end} exceeds frame_mem_bytes={}", f.frame_mem_bytes),
                    );
                    continue;
                }
                prev_end = end;
            }

            // required_effects 与 reads_states 校验
            for &eid in &f.required_effects {
                if (eid as usize) >= self.m.effects.len() {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("F{fi}('{}') references invalid effect E{eid}", f.name))],
                    );
                }
            }
            let reads_set: HashSet<LayoutId> = f.reads_states.iter().copied().collect();
            for &rid in &f.reads_states {
                if !self.cold_state_layout_ids.contains(&rid) {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("F{fi}('{}') reads_states contains non-cold layout L{rid}", f.name))],
                    );
                }
            }
            for &rt in &f.reg_types[..f.param_reg_slots as usize] {
                if let RegTy::StateView(lid) = rt {
                    if !reads_set.contains(&lid) {
                        self.err(
                            "E_JBC_INVALID_FN",
                            "E_JBC_INVALID_FN.msg",
                            &[(
                                "detail",
                                format!("F{fi}('{}') param StateView(L{lid}) not declared in reads_states", f.name),
                            )],
                        );
                    }
                }
            }

            // 非 Hotfix 函数严禁使用 HotHandle / CONTAINS_HOT_HANDLE 栈槽 / sret
            if f.module_kind != ModuleKind::Hotfix {
                let bad_ret = self.reg_ty_contains_hot_handle(f.ret_reg_ty);
                let bad_sret = f.has_sret
                    && self
                        .m
                        .layouts
                        .get(f.sret_layout_id as usize)
                        .is_some_and(|l| l.contains_hot_handle());
                let bad_slot = f.frame_slots.iter().any(|sl| {
                    self.m
                        .layouts
                        .get(sl.layout_id as usize)
                        .is_some_and(|l| l.contains_hot_handle())
                });
                let bad_reg = f
                    .reg_types
                    .iter()
                    .any(|&rt| self.reg_ty_contains_hot_handle(rt));
                if bad_ret || bad_sret || bad_slot || bad_reg {
                    self.err(
                        "E_JBC_HOT_HANDLE_FORBIDDEN",
                        "E_JBC_HOT_HANDLE_FORBIDDEN.msg",
                        &[("detail", format!("non-hotfix fn '{}' forbids HotHandle", f.name))],
                    );
                }
            }

            // Hotfix 防火墙（闭环 C-03 & R3-M01：100% 严禁 CONTAINS_STATE_OR_SM MutPtr/frame_slots/sret）
            if is_hotfix_pack && f.module_kind != ModuleKind::Hotfix {
                self.err(
                    "E_JBC_HOTFIX_VIOLATION",
                    "E_JBC_HOTFIX_VIOLATION.msg",
                    &[("detail", format!("HOTFIX_PACK contains non-hotfix fn '{}'", f.name))],
                );
            }
            if f.module_kind == ModuleKind::Hotfix {
                if (f.fn_flags & fn_flags::IS_SM_STEP) != 0 {
                    self.err(
                        "E_JBC_HOTFIX_VIOLATION",
                        "E_JBC_HOTFIX_VIOLATION.msg",
                        &[("detail", format!("hotfix fn '{}' cannot be state machine step", f.name))],
                    );
                }
                for &eid in &f.required_effects {
                    if self
                        .m
                        .effects
                        .get(eid as usize)
                        .is_some_and(|e| e.is_forbidden_hotfix)
                    {
                        self.err(
                            "E_JBC_HOTFIX_VIOLATION",
                            "E_JBC_HOTFIX_VIOLATION.msg",
                            &[(
                                "detail",
                                format!("hotfix fn '{}' declares forbidden effect '{}'", f.name, self.m.effects[eid as usize].canonical_id),
                            )],
                        );
                    }
                }
                if f.has_sret
                    && self
                        .m
                        .layouts
                        .get(f.sret_layout_id as usize)
                        .is_some_and(|l| l.contains_state_or_sm())
                {
                    self.err(
                        "E_JBC_HOTFIX_VIOLATION",
                        "E_JBC_HOTFIX_VIOLATION.msg",
                        &[("detail", format!("hotfix fn '{}' sret contains cold state or state machine", f.name))],
                    );
                }
                for (si, sl) in f.frame_slots.iter().enumerate() {
                    if self
                        .m
                        .layouts
                        .get(sl.layout_id as usize)
                        .is_some_and(|l| l.contains_state_or_sm())
                    {
                        self.err(
                            "E_JBC_HOTFIX_VIOLATION",
                            "E_JBC_HOTFIX_VIOLATION.msg",
                            &[(
                                "detail",
                                format!("hotfix fn '{}' frame_slots[{si}] forbids cold state/state machine", f.name),
                            )],
                        );
                    }
                }
                for (ri, &rt) in f.reg_types.iter().enumerate() {
                    if let RegTy::MutPtr(lid) = rt {
                        if self
                            .m
                            .layouts
                            .get(lid as usize)
                            .is_some_and(|l| l.contains_state_or_sm())
                        {
                            self.err(
                                "E_JBC_HOTFIX_VIOLATION",
                                "E_JBC_HOTFIX_VIOLATION.msg",
                                &[(
                                    "detail",
                                    format!("hotfix fn '{}' r{ri} forbids MutPtr(L{lid}) to cold state/state machine", f.name),
                                )],
                            );
                        }
                    }
                }
            }

            // IS_ASYNC 无栈协程函数静态安全约束（Step 2B §3.4）
            let is_async_fn = (f.fn_flags & fn_flags::IS_ASYNC) != 0;
            if is_async_fn {
                if self.m.format_minor == 1 {
                    self.err_inst("E_JBC_ASYNC_VIOLATION", &f.name, 0, "v0.1 module forbids IS_ASYNC fn");
                }
                if f.module_kind == ModuleKind::State
                    || (f.fn_flags & (fn_flags::IS_COLD_STATE | fn_flags::IS_SM_STEP)) != 0
                {
                    self.err_inst(
                        "E_JBC_ASYNC_VIOLATION",
                        &f.name,
                        0,
                        "IS_ASYNC fn cannot be cold state or state machine step",
                    );
                }
                if !f.reads_states.is_empty() {
                    self.err_inst(
                        "E_JBC_ASYNC_VIOLATION",
                        &f.name,
                        0,
                        "IS_ASYNC fn forbids non-empty reads_states",
                    );
                }
                if f.has_sret
                    && self
                        .m
                        .layouts
                        .get(f.sret_layout_id as usize)
                        .is_some_and(|l| l.contains_state_or_sm())
                {
                    self.err_inst(
                        "E_JBC_ASYNC_VIOLATION",
                        &f.name,
                        0,
                        "IS_ASYNC fn sret layout forbids CONTAINS_STATE_OR_SM",
                    );
                }
                for (si, sl) in f.frame_slots.iter().enumerate() {
                    if self
                        .m
                        .layouts
                        .get(sl.layout_id as usize)
                        .is_some_and(|l| l.contains_state_or_sm())
                    {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &f.name,
                            0,
                            format!("IS_ASYNC fn frame_slots[{si}] forbids CONTAINS_STATE_OR_SM"),
                        );
                    }
                }
                for (pi, &rt) in f.reg_types[..f.param_reg_slots as usize].iter().enumerate() {
                    let ok = match rt {
                        RegTy::MutPtr(_) => f.has_sret && pi == 0,
                        RegTy::ConstPtr(lid) => !self
                            .m
                            .layouts
                            .get(lid as usize)
                            .is_some_and(|l| l.contains_state_or_sm()),
                        RegTy::StateView(_) | RegTy::Slice(_) | RegTy::OptSlice(_) => false,
                        _ => true,
                    };
                    if !ok {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &f.name,
                            0,
                            format!("IS_ASYNC fn param r{pi} has forbidden RegTy {rt:?}"),
                        );
                    }
                }
            }
        }

        // 4. EffectHandlerTable 签名与捕获类型校核（v0.2）
        for (hi, h) in self.m.effect_handlers.iter().enumerate() {
            let Some(eff) = self.m.effects.get(h.eff_id as usize) else {
                self.err_inst(
                    "E_JBC_HANDLER_BALANCE",
                    "<module>",
                    0,
                    format!("EffectHandler[{hi}] references invalid effect E{}", h.eff_id),
                );
                continue;
            };
            for (ci, &rt) in h.capture_reg_tys.iter().enumerate() {
                if !self.is_valid_reg_ty(rt) || !rt.is_capturable_pure_val() {
                    self.err_inst(
                        "E_JBC_HANDLER_BALANCE",
                        "<module>",
                        0,
                        format!("EffectHandler[{hi}] capture[{ci}] forbids non-scalar RegTy {rt:?}"),
                    );
                }
            }
            self.check_param_reg_ty_list(&h.capture_reg_tys, &format!("EffectHandler[{hi}]"));
            if h.method_fn_ids.len() != eff.methods.len() {
                self.err_inst(
                    "E_JBC_HANDLER_BALANCE",
                    "<module>",
                    0,
                    format!(
                        "EffectHandler[{hi}] method_fn_ids len {} != effect '{}' methods len {}",
                        h.method_fn_ids.len(),
                        eff.canonical_id,
                        eff.methods.len()
                    ),
                );
                continue;
            }
            for (mi, (&fid, method)) in h.method_fn_ids.iter().zip(&eff.methods).enumerate() {
                let Some(mf) = self.m.functions.get(fid as usize) else {
                    self.err_inst(
                        "E_JBC_HANDLER_BALANCE",
                        "<module>",
                        0,
                        format!("EffectHandler[{hi}].method[{mi}] references invalid F{fid}"),
                    );
                    continue;
                };
                let mf_async = (mf.fn_flags & fn_flags::IS_ASYNC) != 0;
                if mf_async != method.is_async
                    || mf.has_sret != method.has_sret
                    || mf.sret_layout_id != method.sret_layout_id
                    || mf.ret_reg_ty != method.ret_reg_ty
                {
                    self.err_inst(
                        "E_JBC_HANDLER_BALANCE",
                        &mf.name,
                        0,
                        format!("EffectHandler[{hi}].method[{mi}] signature/async mismatch"),
                    );
                    continue;
                }
                let mut expected_params: Vec<RegTy> = Vec::new();
                let method_rest = if method.has_sret {
                    expected_params.push(RegTy::MutPtr(method.sret_layout_id));
                    &method.param_reg_tys[1..]
                } else {
                    &method.param_reg_tys[..]
                };
                expected_params.extend_from_slice(&h.capture_reg_tys);
                expected_params.extend_from_slice(method_rest);
                let actual_params = &mf.reg_types[..(mf.param_reg_slots as usize).min(mf.reg_types.len())];
                if actual_params != expected_params.as_slice() {
                    self.err_inst(
                        "E_JBC_HANDLER_BALANCE",
                        &mf.name,
                        0,
                        format!(
                            "EffectHandler[{hi}].method[{mi}] param mismatch (expected {expected_params:?}, got {actual_params:?})"
                        ),
                    );
                }
            }
        }
    }

    /// 严禁任何指针、冷态视图、切片或孤立 `I128Hi` 作为函数或效应方法的直接返回寄存器类型（闭环 C-01 防退帧悬垂指针与异类型混叠）。
    const fn is_valid_return_reg_ty(rt: RegTy) -> bool {
        matches!(
            rt,
            RegTy::Void
                | RegTy::Bool
                | RegTy::I8
                | RegTy::I16
                | RegTy::I32
                | RegTy::I64
                | RegTy::U8
                | RegTy::U16
                | RegTy::U32
                | RegTy::U64
                | RegTy::I128Lo
                | RegTy::Str
                | RegTy::HotHandle(_)
        )
    }

    fn is_valid_reg_ty(&self, rt: RegTy) -> bool {
        match rt {
            RegTy::MutPtr(l) | RegTy::ConstPtr(l) | RegTy::Slice(l) | RegTy::OptSlice(l) => {
                (l as usize) < self.m.layouts.len()
            }
            RegTy::StateView(l) => self
                .m
                .layouts
                .get(l as usize)
                .is_some_and(|lay| matches!(lay.kind, LayoutKind::StateBlock { .. })),
            RegTy::HotHandle(l) => self.m.layouts.get(l as usize).is_some_and(|lay| {
                matches!(
                    lay.kind,
                    LayoutKind::HotStrBuf
                        | LayoutKind::HotList { .. }
                        | LayoutKind::HotMap { .. }
                        | LayoutKind::HotSet { .. }
                        | LayoutKind::HotJson
                )
            }),
            _ => true,
        }
    }

    fn reg_ty_contains_hot_handle(&self, rt: RegTy) -> bool {
        match rt {
            RegTy::HotHandle(_) => true,
            RegTy::MutPtr(l)
            | RegTy::ConstPtr(l)
            | RegTy::StateView(l)
            | RegTy::Slice(l)
            | RegTy::OptSlice(l) => self
                .m
                .layouts
                .get(l as usize)
                .is_some_and(|lay| lay.contains_hot_handle()),
            _ => false,
        }
    }

    fn check_param_reg_ty_list(&mut self, params: &[RegTy], owner: &str) {
        let mut i = 0;
        while i < params.len() {
            match params[i] {
                RegTy::I128Lo => {
                    if params.get(i + 1) != Some(&RegTy::I128Hi) {
                        self.err(
                            "E_JBC_INVALID_FN",
                            "E_JBC_INVALID_FN.msg",
                            &[("detail", format!("'{owner}' param[{i}] I128Lo missing adjacent I128Hi"))],
                        );
                    }
                    i += 2;
                }
                RegTy::I128Hi => {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("'{owner}' param[{i}] orphan I128Hi"))],
                    );
                    i += 1;
                }
                _ => i += 1,
            }
        }
    }

    // ==================== P4 + P6：逐指令静态校验、只读污染、跨调用与效应包含 ====================

    fn phase4_and_6_instructions(&mut self, fi: usize) -> Vec<InstFlow> {
        let f = &self.m.functions[fi];
        let fname = f.name.clone();
        let code_len = f.code.len();
        if code_len == 0 {
            self.err(
                "E_JBC_MISSING_TERMINATOR",
                "E_JBC_MISSING_TERMINATOR.msg",
                &[("func", fname)],
            );
            return Vec::new();
        }
        let last_op = Opcode::from_u8(dec_op_raw(f.code[code_len - 1]));
        if !last_op.is_some_and(Opcode::is_unconditional_terminator) {
            self.err(
                "E_JBC_MISSING_TERMINATOR",
                "E_JBC_MISSING_TERMINATOR.msg",
                &[("func", fname.clone())],
            );
        }

        let num_regs = f.reg_types.len();
        let caller_reads: HashSet<LayoutId> = f.reads_states.iter().copied().collect();
        let is_hotfix = f.module_kind == ModuleKind::Hotfix;

        let mut flows = Vec::with_capacity(code_len);

        for pc in 0..code_len {
            let ins = f.code[pc];
            let mut read_handles = Vec::new();
            let mut def_handles = Vec::new();
            let mut succs = Vec::new();

            let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
                self.err_inst(
                    "E_JBC_INVALID_OPCODE",
                    &fname,
                    pc,
                    format!("unknown opcode 0x{:02x}", dec_op_raw(ins)),
                );
                flows.push(InstFlow {
                    read_handles,
                    def_handles,
                    succs,
                });
                continue;
            };

            let fallthrough = if pc + 1 < code_len {
                Some(pc + 1)
            } else {
                None
            };

            // 辅助闭包式封装：因需要修改 self.diags，采用小方法调用
            match op {
                Opcode::Nop => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 || imm != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Nop unused fields must be 0");
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::Mov => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Mov unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (
                        self.reg_ty(f, dst, pc),
                        self.reg_ty(f, a, pc),
                    ) {
                        let allow_mut_ptr_mov =
                            self.m.format_minor >= 3 && matches!(dt, RegTy::MutPtr(_));
                        if dt != at
                            || matches!(dt, RegTy::I128Lo | RegTy::I128Hi)
                            || (dt.ptr_layout().is_some() && !allow_mut_ptr_mov)
                        {
                            self.err_inst(
                                "E_JBC_TYPE_MISMATCH",
                                &fname,
                                pc,
                                format!("Mov requires matching scalar/Str/Slice/OptSlice ({at:?} -> {dt:?})"),
                            );
                        } else if dt.is_handle() {
                            read_handles.push(a);
                            def_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::MovI128 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "MovI128 unused fields non-zero");
                    } else {
                        self.check_i128_pair(f, dst, pc);
                        self.check_i128_pair(f, a, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstBool => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || imm > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstBool imm={imm} not in 0..=1"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstI32Sign => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstI32Sign aux must be 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        let v = (imm as i32) as i128;
                        let ok = match dt {
                            RegTy::I8 => (i8::MIN as i128..=i8::MAX as i128).contains(&v),
                            RegTy::I16 => (i16::MIN as i128..=i16::MAX as i128).contains(&v),
                            RegTy::I32 | RegTy::I64 => true,
                            _ => {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ConstI32Sign dst not signed int: {dt:?}"));
                                true
                            }
                        };
                        if !ok {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstI32Sign value {v} out of range for {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstU32Zero => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstU32Zero aux must be 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        let ok = match dt {
                            RegTy::U8 => imm <= u8::MAX as u32,
                            RegTy::U16 => imm <= u16::MAX as u32,
                            RegTy::U32 | RegTy::U64 => true,
                            _ => {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ConstU32Zero dst not unsigned int: {dt:?}"));
                                true
                            }
                        };
                        if !ok {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstU32Zero value {imm} out of range for {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::Const64 => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Const64 aux must be 0");
                    } else {
                        if (imm as usize) >= self.m.const64.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("const64 index {imm} out of bounds"));
                        }
                        if let Some(dt) = self.reg_ty(f, dst, pc) {
                            if !matches!(dt, RegTy::I64 | RegTy::U64) {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("Const64 requires I64/U64 dst, got {dt:?}"));
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstI128 => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstI128 aux must be 0");
                    } else {
                        if (imm as usize) >= self.m.const128.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("const128 index {imm} out of bounds"));
                        }
                        self.check_i128_pair(f, dst, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstStr => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstStr aux must be 0");
                    } else {
                        if (imm as usize) >= self.m.string_pool.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("string_pool index {imm} out of bounds"));
                        }
                        if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                            def_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::AsConstPtr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AsConstPtr unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at.ptr_layout()) {
                            (RegTy::ConstPtr(dl), Some(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AsConstPtr type mismatch {at:?} -> {dt:?}")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::AsStateView => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AsStateView unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at.ptr_layout()) {
                            (RegTy::StateView(dl), Some(al))
                                if dl == al && self.cold_state_layout_ids.contains(&dl) =>
                            {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AsStateView requires registered StateBlock view {at:?} -> {dt:?}")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 64 位整数/定点算术
                Opcode::AddI64
                | Opcode::SubI64
                | Opcode::MulI64
                | Opcode::DivI64
                | Opcode::RemI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux={aux} must be 0/1"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::I64, pc);
                        self.expect_reg_ty(f, a, RegTy::I64, pc);
                        self.expect_reg_ty(f, b, RegTy::I64, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::NegI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "NegI64 invalid aux/b");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::I64, pc);
                        self.expect_reg_ty(f, a, RegTy::I64, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::AddU64
                | Opcode::SubU64
                | Opcode::MulU64
                | Opcode::DivU64
                | Opcode::RemU64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux must be 0"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        self.expect_reg_ty(f, a, RegTy::U64, pc);
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::MulPriceQty | Opcode::MulFixedBps => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux must be 0"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::I64, pc);
                        self.expect_reg_ty(f, a, RegTy::I64, pc);
                        self.expect_reg_ty(f, b, RegTy::I64, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedFromInt => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > crate::abi::MAX_FIXED_SCALE || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("FixedFromInt invalid scale={aux} or b"));
                    } else {
                        self.expect_reg_ty(f, a, RegTy::I64, pc);
                        if self.expect_mut_opt_fixed(f, dst, aux, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 窄位宽、方法族、I128 与转换
                Opcode::IntBinNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let aop = ArithOp::from_u8(aux >> 4);
                    let w = code_to_int_width(aux & 0x0F);
                    match (aop, w) {
                        (
                            Some(_),
                            Some(
                                w @ (IntWidth::I8
                                | IntWidth::I16
                                | IntWidth::I32
                                | IntWidth::U8
                                | IntWidth::U16
                                | IntWidth::U32),
                            ),
                        ) => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, dst, rt, pc);
                            self.expect_reg_ty(f, a, rt, pc);
                            self.expect_reg_ty(f, b, rt, pc);
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntBinNarrow invalid aux=0x{aux:02x}")),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntNegNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let w = code_to_int_width(aux);
                    match w {
                        Some(w @ (IntWidth::I8 | IntWidth::I16 | IntWidth::I32)) if b == 0 => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, dst, rt, pc);
                            self.expect_reg_ty(f, a, rt, pc);
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntNegNarrow invalid aux/b"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntMethod => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let mop = IntMethodOp::from_u8(aux >> 4);
                    let w = code_to_int_width(aux & 0x0F);
                    match (mop, w) {
                        (Some(IntMethodOp::SatAbs), Some(w)) if w.is_signed() && w != IntWidth::I128 && b == 0 => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, dst, rt, pc);
                            self.expect_reg_ty(f, a, rt, pc);
                        }
                        (Some(m), Some(w)) if m != IntMethodOp::SatAbs && w != IntWidth::I128 => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, dst, rt, pc);
                            self.expect_reg_ty(f, a, rt, pc);
                            self.expect_reg_ty(f, b, rt, pc);
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntMethod invalid aux=0x{aux:02x}")),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntCheckedBin => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let aop = ArithOp::from_u8(aux >> 4);
                    let w = code_to_int_width(aux & 0x0F);
                    match (aop, w) {
                        (Some(aop), Some(w)) if aop != ArithOp::Rem && w != IntWidth::I128 => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, a, rt, pc);
                            self.expect_reg_ty(f, b, rt, pc);
                            if self.expect_mut_opt_int_or_fixed(f, dst, w, pc) {
                                read_handles.push(dst);
                            }
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntCheckedBin invalid aux=0x{aux:02x}")),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntCheckedAbs => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    match code_to_int_width(aux) {
                        Some(w) if w.is_signed() && w != IntWidth::I128 && b == 0 => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, a, rt, pc);
                            if self.expect_mut_opt_int_or_fixed(f, dst, w, pc) {
                                read_handles.push(dst);
                            }
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntCheckedAbs invalid aux/b"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128Bin => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if ArithOp::from_u8(aux).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("I128Bin invalid aux={aux}"));
                    } else {
                        self.check_i128_pair(f, dst, pc);
                        self.check_i128_pair(f, a, pc);
                        self.check_i128_pair(f, b, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128Neg => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128Neg invalid aux/b");
                    } else {
                        self.check_i128_pair(f, dst, pc);
                        self.check_i128_pair(f, a, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128Cmp => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if CmpCond::from_u8(aux).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("I128Cmp invalid aux={aux}"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        self.check_i128_pair(f, a, pc);
                        self.check_i128_pair(f, b, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128Method => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    match IntMethodOp::from_u8(aux) {
                        Some(IntMethodOp::SatAbs) if b == 0 => {
                            self.check_i128_pair(f, dst, pc);
                            self.check_i128_pair(f, a, pc);
                        }
                        Some(m) if m != IntMethodOp::SatAbs => {
                            self.check_i128_pair(f, dst, pc);
                            self.check_i128_pair(f, a, pc);
                            self.check_i128_pair(f, b, pc);
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128Method invalid aux/b"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128CheckedBin => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if !matches!(ArithOp::from_u8(aux), Some(op) if op != ArithOp::Rem) {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128CheckedBin invalid aux");
                    } else {
                        self.check_i128_pair(f, a, pc);
                        self.check_i128_pair(f, b, pc);
                        if self.expect_mut_opt_int_or_fixed(f, dst, IntWidth::I128, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128CheckedAbs => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128CheckedAbs invalid aux/b");
                    } else {
                        self.check_i128_pair(f, a, pc);
                        if self.expect_mut_opt_int_or_fixed(f, dst, IntWidth::I128, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntWiden => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    match (code_to_int_width(aux >> 4), code_to_int_width(aux & 0x0F)) {
                        (Some(sw), Some(dw)) if b == 0 && dw.is_lossless_from(sw) => {
                            if sw == IntWidth::I128 {
                                self.check_i128_pair(f, a, pc);
                            } else {
                                self.expect_reg_ty(f, a, RegTy::from_int_width(sw), pc);
                            }
                            if dw == IntWidth::I128 {
                                self.check_i128_pair(f, dst, pc);
                            } else {
                                self.expect_reg_ty(f, dst, RegTy::from_int_width(dw), pc);
                            }
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntWiden aux=0x{aux:02x} not lossless or b!=0")),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::IntTryNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    match (code_to_int_width(aux >> 4), code_to_int_width(aux & 0x0F)) {
                        (Some(sw), Some(dw)) if b == 0 => {
                            if sw == IntWidth::I128 {
                                self.check_i128_pair(f, a, pc);
                            } else {
                                self.expect_reg_ty(f, a, RegTy::from_int_width(sw), pc);
                            }
                            if self.expect_mut_opt_int_or_fixed(f, dst, dw, pc) {
                                read_handles.push(dst);
                            }
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntTryNarrow invalid aux/b"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 布尔、比较与结构相等
                Opcode::NotBool => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "NotBool invalid aux/b");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        self.expect_reg_ty(f, a, RegTy::Bool, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::CmpBool => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "CmpBool aux must be 0/1");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        self.expect_reg_ty(f, a, RegTy::Bool, pc);
                        self.expect_reg_ty(f, b, RegTy::Bool, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::CmpI64 | Opcode::CmpU64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if CmpCond::from_u8(aux).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} invalid aux={aux}"));
                    } else {
                        let rt = if op == Opcode::CmpI64 { RegTy::I64 } else { RegTy::U64 };
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        self.expect_reg_ty(f, a, rt, pc);
                        self.expect_reg_ty(f, b, rt, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::CmpNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    match (CmpCond::from_u8(aux >> 4), code_to_int_width(aux & 0x0F)) {
                        (
                            Some(_),
                            Some(
                                w @ (IntWidth::I8
                                | IntWidth::I16
                                | IntWidth::I32
                                | IntWidth::U8
                                | IntWidth::U16
                                | IntWidth::U32),
                            ),
                        ) => {
                            let rt = RegTy::from_int_width(w);
                            self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                            self.expect_reg_ty(f, a, rt, pc);
                            self.expect_reg_ty(f, b, rt, pc);
                        }
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "CmpNarrow invalid aux"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StrEq => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrEq aux must be 0/1");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                            read_handles.push(b);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::SliceEq | Opcode::OptSliceEq => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux must be 0/1"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let (Some(at), Some(bt)) = (self.reg_ty(f, a, pc), self.reg_ty(f, b, pc)) {
                            let ok = match (op, at, bt) {
                                (Opcode::SliceEq, RegTy::Slice(l1), RegTy::Slice(l2)) => l1 == l2,
                                (Opcode::OptSliceEq, RegTy::OptSlice(l1), RegTy::OptSlice(l2)) => {
                                    l1 == l2
                                }
                                _ => false,
                            };
                            if ok {
                                read_handles.push(a);
                                read_handles.push(b);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} operand type mismatch: {at:?}, {bt:?}"));
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::AggEq => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AggEq aux must be 0/1");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let (Some(at), Some(bt)) = (self.reg_ty(f, a, pc), self.reg_ty(f, b, pc)) {
                            match (at.ptr_layout(), bt.ptr_layout()) {
                                (Some(l1), Some(l2)) if l1 == l2 => {
                                    read_handles.push(a);
                                    read_handles.push(b);
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AggEq requires matching layout ptrs: {at:?}, {bt:?}")),
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 控制流与融合超指令
                Opcode::Jmp => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Jmp aux/dst must be 0");
                    } else if let Some(tgt) = self.resolve_jump(pc, imm as i32, code_len, &fname) {
                        succs.push(tgt);
                    }
                }
                Opcode::BrIfTrue | Opcode::BrIfFalse => {
                    let (rel24, a, b) = dec_br(ins);
                    if b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} b must be 0"));
                    } else {
                        self.expect_reg_ty(f, a, RegTy::Bool, pc);
                        if let Some(tgt) = self.resolve_jump(pc, rel24, code_len, &fname) {
                            succs.push(tgt);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::LoopIncLtI64 => {
                    let (rel24, a, b) = dec_br(ins);
                    self.expect_reg_ty(f, a, RegTy::I64, pc);
                    self.expect_reg_ty(f, b, RegTy::I64, pc);
                    if let Some(tgt) = self.resolve_jump(pc, rel24, code_len, &fname) {
                        succs.push(tgt);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtU64 => {
                    let (rel24, a, b) = dec_br(ins);
                    self.expect_reg_ty(f, a, RegTy::U64, pc);
                    self.expect_reg_ty(f, b, RegTy::U64, pc);
                    if let Some(tgt) = self.resolve_jump(pc, rel24, code_len, &fname) {
                        succs.push(tgt);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::JumpTable => {
                    let (aux, dst, jt_idx) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "JumpTable aux must be 0");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        match self.m.jump_tables.get(jt_idx as usize) {
                            Some(jt) => {
                                for (ti, &tpc) in jt.iter().enumerate() {
                                    if (tpc as usize) >= code_len {
                                        self.err_inst(
                                            "E_JBC_BAD_JUMP",
                                            &fname,
                                            pc,
                                            format!("JumpTable[{jt_idx}][{ti}] target {tpc} out of bounds"),
                                        );
                                    } else {
                                        succs.push(tpc as usize);
                                    }
                                }
                            }
                            None => self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("JumpTable index {jt_idx} out of bounds")),
                        }
                    }
                }

                // 栈槽、积类型内存与叶值读写
                Opcode::FrameSlotPtr => {
                    let (aux, dst, slot_idx) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FrameSlotPtr aux must be 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        match (dt, f.frame_slots.get(slot_idx as usize)) {
                            (RegTy::MutPtr(dl), Some(sl)) if dl == sl.layout_id => {
                                def_handles.push(dst);
                            }
                            (_, None) => self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("frame_slots index {slot_idx} out of bounds")),
                            (dt, Some(sl)) => self.err_inst(
                                "E_JBC_TYPE_MISMATCH",
                                &fname,
                                pc,
                                format!("FrameSlotPtr dst {dt:?} != slot layout L{}", sl.layout_id),
                            ),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FieldMutPtr | Opcode::FieldConstPtr => {
                    let (dst, base, off24) = dec_ptr_off(ins);
                    if let (Some(dt), Some(bt)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, base, pc)) {
                        if op == Opcode::FieldMutPtr && bt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "FieldMutPtr forbids ConstPtr/StateView base");
                        } else {
                            let (base_lid_opt, dst_lid_opt) = match (op, bt, dt) {
                                (Opcode::FieldMutPtr, RegTy::MutPtr(bl), RegTy::MutPtr(dl)) => {
                                    (Some(bl), Some(dl))
                                }
                                (Opcode::FieldConstPtr, _, RegTy::ConstPtr(dl)) => {
                                    (bt.ptr_layout(), Some(dl))
                                }
                                _ => (None, None),
                            };
                            match (base_lid_opt, dst_lid_opt) {
                                (Some(bl), Some(dl)) => {
                                    let lay = &self.m.layouts[bl as usize];
                                    if let Some(fields) = lay.product_fields() {
                                        if let Some(fd) = fields.iter().find(|x| x.offset == off24 && x.layout_id == dl) {
                                            let _ = fd;
                                            read_handles.push(base);
                                            def_handles.push(dst);
                                        } else if fields.iter().any(|x| x.offset == off24) {
                                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} offset {off24} field layout != L{dl}"));
                                        } else {
                                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("{op:?} offset {off24} matches no field in '{}'", lay.canonical_name));
                                        }
                                    } else {
                                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} requires Struct/StateBlock, got '{}'", lay.canonical_name));
                                    }
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} ptr type mismatch {bt:?} -> {dt:?}")),
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LoadVal => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LoadVal invalid aux/b");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match at.ptr_layout().and_then(|lid| RegTy::from_leaf_layout(lid, &self.m.layouts[lid as usize].kind)) {
                            Some(RegTy::I128Lo) => {
                                self.check_i128_pair(f, dst, pc);
                                read_handles.push(a);
                            }
                            Some(exp) if exp == dt => {
                                read_handles.push(a);
                                if dt.is_handle() {
                                    def_handles.push(dst);
                                }
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LoadVal leaf type mismatch {at:?} -> {dt:?}")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StoreVal => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StoreVal invalid aux/b");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "StoreVal forbids ConstPtr/StateView dst");
                        } else if let RegTy::MutPtr(lid) = dt {
                            match RegTy::from_leaf_layout(lid, &self.m.layouts[lid as usize].kind) {
                                Some(RegTy::I128Lo) => {
                                    self.check_i128_pair(f, a, pc);
                                    read_handles.push(dst);
                                }
                                Some(exp) if exp == at => {
                                    read_handles.push(dst);
                                    if at.is_handle() {
                                        read_handles.push(a);
                                    }
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("StoreVal leaf type mismatch {at:?} -> {dt:?}")),
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("StoreVal dst must be MutPtr, got {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ZeroMem => {
                    let (aux, dst, size) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ZeroMem aux must be 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "ZeroMem forbids ConstPtr/StateView dst");
                        } else if let RegTy::MutPtr(lid) = dt {
                            let lay = &self.m.layouts[lid as usize];
                            if matches!(lay.kind, LayoutKind::StateMachine { .. }) {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "ZeroMem forbids zeroing StateMachine");
                            } else if size != lay.size {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("ZeroMem size={size} != layout L{lid} size {}", lay.size));
                            } else {
                                read_handles.push(dst);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ZeroMem dst must be MutPtr, got {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::CopyBytes => {
                    let (dst, src, len24) = dec_ptr_off(ins);
                    if let (Some(dt), Some(st)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, src, pc)) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "CopyBytes forbids ConstPtr/StateView dst");
                        } else if let (RegTy::MutPtr(dl), Some(sl)) = (dt, st.ptr_layout()) {
                            if dl != sl {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("CopyBytes layout mismatch L{sl} -> L{dl}"));
                            } else if len24 != self.m.layouts[dl as usize].size {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("CopyBytes len={len24} != layout size {}", self.m.layouts[dl as usize].size));
                            } else {
                                read_handles.push(dst);
                                read_handles.push(src);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("CopyBytes operands not ptrs: {st:?} -> {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 积类型直偏移 Load*Off / Store*Off
                Opcode::LoadBoolOff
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
                    let exp_rt = load_off_reg_ty(op);
                    if let Some(bt) = self.reg_ty(f, base, pc) {
                        if let Some(bl) = bt.ptr_layout() {
                            self.check_product_field_leaf(f, bl, off24, exp_rt, pc, op);
                            if exp_rt == RegTy::I128Lo {
                                self.check_i128_pair(f, dst, pc);
                            } else {
                                self.expect_reg_ty(f, dst, exp_rt, pc);
                            }
                            read_handles.push(base);
                            if exp_rt == RegTy::Str {
                                def_handles.push(dst);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} base not ptr: {bt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StoreBoolOff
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
                    let (val_reg, base, off24) = dec_ptr_off(ins);
                    let exp_rt = store_off_reg_ty(op);
                    if let Some(bt) = self.reg_ty(f, base, pc) {
                        if bt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, format!("{op:?} forbids ConstPtr/StateView dst"));
                        } else if let RegTy::MutPtr(bl) = bt {
                            self.check_product_field_leaf(f, bl, off24, exp_rt, pc, op);
                            if exp_rt == RegTy::I128Lo {
                                self.check_i128_pair(f, val_reg, pc);
                            } else {
                                self.expect_reg_ty(f, val_reg, exp_rt, pc);
                            }
                            read_handles.push(base);
                            if exp_rt == RegTy::Str {
                                read_handles.push(val_reg);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} base must be MutPtr, got {bt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 原子受检和类型指令（零可变内部指针，闭环 R2-C01 & R3-M01）
                Opcode::ReadTag => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ReadTag invalid aux/b");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if at.ptr_layout().is_some_and(|l| self.m.layouts[l as usize].is_sum()) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ReadTag requires sum ptr, got {at:?}"));
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::InitVariant => {
                    let (aux, dst, var_idx) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "InitVariant aux must be 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "InitVariant forbids ConstPtr/StateView dst");
                        } else if let RegTy::MutPtr(lid) = dt {
                            let lay = &self.m.layouts[lid as usize];
                            if is_hotfix && lay.contains_state_or_sm() {
                                self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, "hotfix forbids InitVariant on cold state/state machine");
                            } else if let Some(vcount) = lay.sum_variant_count() {
                                if (var_idx as usize) >= vcount {
                                    self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("InitVariant var_idx={var_idx} out of bounds (variants={vcount})"));
                                } else {
                                    // StateMachine 除专属 step_fn_id 外仅允许构造 variants[0] 初态（闭环 R2-m01）
                                    if let LayoutKind::StateMachine { step_fn_id, .. } = lay.kind {
                                        if (fi as u32) != step_fn_id && var_idx != 0 {
                                            self.err_inst(
                                                "E_JBC_TYPE_MISMATCH",
                                                &fname,
                                                pc,
                                                format!("non-step fn forbids constructing non-initial state var_idx={var_idx}"),
                                            );
                                        }
                                    }
                                    read_handles.push(dst);
                                }
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("InitVariant target L{lid} is not sum type"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("InitVariant dst must be MutPtr, got {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::VariantStoreField => {
                    let (src_reg, base, var12, fld12) = dec_ptr_var(ins);
                    if let (Some(st), Some(bt)) = (self.reg_ty(f, src_reg, pc), self.reg_ty(f, base, pc)) {
                        if bt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "VariantStoreField forbids ConstPtr/StateView base");
                        } else if let RegTy::MutPtr(sum_lid) = bt {
                            let sum_lay = &self.m.layouts[sum_lid as usize];
                            if is_hotfix && sum_lay.contains_state_or_sm() {
                                self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, "hotfix forbids VariantStoreField on cold state/state machine");
                            } else if let Some((_, fld_lid)) = sum_lay.sum_variant_field(var12 as usize, fld12 as usize) {
                                let fld_lay = &self.m.layouts[fld_lid as usize];
                                if let Some(leaf_rt) = RegTy::from_leaf_layout(fld_lid, &fld_lay.kind) {
                                    if leaf_rt == RegTy::I128Lo {
                                        self.check_i128_pair(f, src_reg, pc);
                                    } else {
                                        self.expect_reg_ty(f, src_reg, leaf_rt, pc);
                                    }
                                    read_handles.push(base);
                                    if leaf_rt.is_handle() {
                                        read_handles.push(src_reg);
                                    }
                                } else if st.ptr_layout() == Some(fld_lid) {
                                    read_handles.push(base);
                                    read_handles.push(src_reg);
                                } else {
                                    self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantStoreField agg src must be Ptr(L{fld_lid}), got {st:?}"));
                                }
                            } else {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("VariantStoreField (var={var12}, fld={fld12}) out of bounds"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantStoreField base must be MutPtr, got {bt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::VariantLoadField => {
                    let (dst, base, var12, fld12) = dec_ptr_var(ins);
                    if let (Some(dt), Some(bt)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, base, pc)) {
                        if let Some(sum_lid) = bt.ptr_layout() {
                            let sum_lay = &self.m.layouts[sum_lid as usize];
                            if let Some((_, fld_lid)) = sum_lay.sum_variant_field(var12 as usize, fld12 as usize) {
                                let fld_lay = &self.m.layouts[fld_lid as usize];
                                if let Some(leaf_rt) = RegTy::from_leaf_layout(fld_lid, &fld_lay.kind) {
                                    if leaf_rt == RegTy::I128Lo {
                                        self.check_i128_pair(f, dst, pc);
                                    } else {
                                        self.expect_reg_ty(f, dst, leaf_rt, pc);
                                    }
                                    read_handles.push(base);
                                    if leaf_rt.is_handle() {
                                        def_handles.push(dst);
                                    }
                                } else if dt == RegTy::MutPtr(fld_lid) {
                                    // 常规聚合拷出至独立非重叠本地槽（必须已由 FrameSlotPtr 初始化）
                                    read_handles.push(base);
                                    read_handles.push(dst);
                                } else if is_hotfix
                                    && fld_lay.contains_state_or_sm()
                                    && matches!(bt, RegTy::ConstPtr(_))
                                    && dt == RegTy::ConstPtr(fld_lid)
                                {
                                    // R3-M01 唯一合法只读冷态嵌套投影：Hotfix 内无任何可变冷态别名，零 TOCTOU
                                    read_handles.push(base);
                                    def_handles.push(dst);
                                } else {
                                    self.err_inst(
                                        "E_JBC_TYPE_MISMATCH",
                                        &fname,
                                        pc,
                                        format!("VariantLoadField invalid dst {dt:?} (field L{fld_lid})"),
                                    );
                                }
                            } else {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("VariantLoadField (var={var12}, fld={fld12}) out of bounds"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantLoadField base not ptr: {bt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 数组与 Slice
                Opcode::ArrayAsSlice => {
                    let (dst, base, len24) = dec_ptr_off(ins);
                    if let (Some(dt), Some(bt)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, base, pc)) {
                        match (dt, bt.ptr_layout().map(|l| &self.m.layouts[l as usize].kind)) {
                            (
                                RegTy::Slice(el),
                                Some(LayoutKind::Array {
                                    elem_layout, cap, ..
                                }),
                            ) if el == *elem_layout && len24 == *cap => {
                                read_handles.push(base);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ArrayAsSlice type/len mismatch {bt:?} -> {dt:?} (len={len24})")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ElemMutPtr | Opcode::ElemConstPtr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux must be 0"));
                    } else {
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                        if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                            if op == Opcode::ElemMutPtr && (at.is_readonly_ptr() || matches!(at, RegTy::Slice(_))) {
                                self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "ElemMutPtr forbids ConstPtr/StateView/Slice base");
                            } else {
                                let elem_opt = match at {
                                    RegTy::MutPtr(l) | RegTy::ConstPtr(l) | RegTy::StateView(l) => {
                                        match self.m.layouts[l as usize].kind {
                                            LayoutKind::Array { elem_layout, .. } => Some(elem_layout),
                                            _ => None,
                                        }
                                    }
                                    RegTy::Slice(el) if op == Opcode::ElemConstPtr => Some(el),
                                    _ => None,
                                };
                                let ok = match (op, dt, elem_opt) {
                                    (Opcode::ElemMutPtr, RegTy::MutPtr(dl), Some(el)) => dl == el,
                                    (Opcode::ElemConstPtr, RegTy::ConstPtr(dl), Some(el)) => dl == el,
                                    _ => false,
                                };
                                if ok {
                                    read_handles.push(a);
                                    def_handles.push(dst);
                                } else {
                                    self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} type mismatch {at:?} -> {dt:?}"));
                                }
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::SliceLen => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "SliceLen invalid aux/b");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if matches!(at, RegTy::Slice(_)) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("SliceLen requires Slice, got {at:?}"));
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::SliceSub => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "SliceSub aux must be 0");
                    } else {
                        // 验证相邻 (b, b+1) == (U64, U64)
                        if (b as usize) + 1 >= num_regs {
                            self.err_inst("E_JBC_REG_OOB", &fname, pc, format!("SliceSub range pair (r{b}, r{}) out of bounds", (b as usize) + 1));
                        } else {
                            self.expect_reg_ty(f, b, RegTy::U64, pc);
                            self.expect_reg_ty(f, b + 1, RegTy::U64, pc);
                        }
                        if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                            match (dt, at) {
                                (RegTy::OptSlice(dl), RegTy::Slice(al)) if dl == al => {
                                    read_handles.push(a);
                                    def_handles.push(dst);
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("SliceSub type mismatch {at:?} -> {dt:?}")),
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceNone => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || imm != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceNone unused fields non-zero");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if matches!(dt, RegTy::OptSlice(_)) {
                            def_handles.push(dst);
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("OptSliceNone dst not OptSlice: {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceSome => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceSome unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at) {
                            (RegTy::OptSlice(dl), RegTy::Slice(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceSome type mismatch"),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceIsSome => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceIsSome unused fields non-zero");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if matches!(at, RegTy::OptSlice(_)) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceIsSome requires OptSlice");
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceUnwrap => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceUnwrap unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at) {
                            (RegTy::Slice(dl), RegTy::OptSlice(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceUnwrap type mismatch"),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 不透明容器 FixedStr & RingBuf
                Opcode::FixedStrFromStr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrFromStr unused fields non-zero");
                    } else {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::FixedStr { .. })) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrFromAscii => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrFromAscii unused fields non-zero");
                    } else {
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            let ok = matches!(at, RegTy::Slice(el) if matches!(self.m.layouts[el as usize].kind, LayoutKind::Int(IntWidth::U8)));
                            if ok {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrFromAscii requires Slice<U8>");
                            }
                        }
                        if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::FixedStr { .. })) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrLen => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrLen unused fields non-zero");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if self.expect_ptr_matching(f, a, pc, |k| matches!(k, LayoutKind::FixedStr { .. })) {
                            read_handles.push(a);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrByteAt => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrByteAt aux must be 0");
                    } else {
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                        if self.expect_ptr_matching(f, a, pc, |k| matches!(k, LayoutKind::FixedStr { .. })) {
                            read_handles.push(a);
                        }
                        if self.expect_mut_opt_int_or_fixed(f, dst, IntWidth::U8, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrToUpper => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrToUpper unused fields non-zero");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "FixedStrToUpper forbids readonly dst");
                        } else if let (RegTy::MutPtr(dl), Some(al)) = (dt, at.ptr_layout()) {
                            if dl == al && matches!(self.m.layouts[dl as usize].kind, LayoutKind::FixedStr { .. }) {
                                read_handles.push(dst);
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrToUpper requires equal-cap FixedStr");
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrToUpper invalid ptr types");
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrEqStr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrEqStr aux must be 0");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if self.expect_ptr_matching(f, a, pc, |k| matches!(k, LayoutKind::FixedStr { .. })) {
                            read_handles.push(a);
                        }
                        if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                            read_handles.push(b);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufLen => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufLen unused fields non-zero");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if self.expect_ptr_matching(f, a, pc, |k| matches!(k, LayoutKind::RingBuf { .. })) {
                            read_handles.push(a);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufGet => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufGet aux must be 0");
                    } else {
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                        if let Some(el) = self.ringbuf_elem_layout(f, a, false, pc) {
                            read_handles.push(a);
                            if self.expect_mut_opt_of(f, dst, el, pc) {
                                read_handles.push(dst);
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufLast => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufLast unused fields non-zero");
                    } else if let Some(el) = self.ringbuf_elem_layout(f, a, false, pc) {
                        read_handles.push(a);
                        if self.expect_mut_opt_of(f, dst, el, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufPushOverwrite => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufPushOverwrite aux must be 0");
                    } else if let Some(el) = self.ringbuf_elem_layout(f, a, true, pc) {
                        read_handles.push(a);
                        if self.expect_mut_opt_of(f, dst, el, pc) {
                            read_handles.push(dst);
                        }
                        if self.check_val_or_ptr_for_layout(f, b, el, pc, op) {
                            read_handles.push(b);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufTryPush => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufTryPush aux must be 0");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let Some(el) = self.ringbuf_elem_layout(f, a, true, pc) {
                            read_handles.push(a);
                            if self.check_val_or_ptr_for_layout(f, b, el, pc, op) {
                                read_handles.push(b);
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufPopFront => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufPopFront unused fields non-zero");
                    } else if let Some(el) = self.ringbuf_elem_layout(f, a, true, pc) {
                        read_handles.push(a);
                        if self.expect_mut_opt_of(f, dst, el, pc) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufClear => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufClear unused fields non-zero");
                    } else if self.ringbuf_elem_layout(f, a, true, pc).is_some() {
                        read_handles.push(a);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::RingBufElemConstPtr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufElemConstPtr aux must be 0");
                    } else {
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                        if let Some(el) = self.ringbuf_elem_layout(f, a, false, pc) {
                            if self.expect_reg_ty(f, dst, RegTy::ConstPtr(el), pc) {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LayoutDebug => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutDebug requires JBC v0.3+");
                    } else if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutDebug aux must be 0 or 1");
                    } else if (b as usize) >= self.m.layouts.len() {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutDebug invalid layout L{b}"));
                    } else {
                        if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                            def_handles.push(dst);
                        }
                        if self.check_val_or_ptr_for_layout(f, a, b as LayoutId, pc, op) {
                            read_handles.push(a);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LayoutToJson => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let lid = b as LayoutId;
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutToJson requires JBC v0.3+");
                    } else if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutToJson aux must be 0");
                    } else if (lid as usize) >= self.m.layouts.len() {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutToJson invalid layout L{lid}"));
                    } else if self.derive_caps.contains_sm[lid as usize]
                        || self.derive_caps.contains_empty_enum[lid as usize]
                        || self.m.layouts[lid as usize].contains_hot_handle()
                    {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutToJson forbids StateMachine/empty enum/HotHandle L{lid}"));
                    } else {
                        if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                            def_handles.push(dst);
                        }
                        if self.check_val_or_ptr_for_layout(f, a, lid, pc, op) {
                            read_handles.push(a);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LayoutFromJson => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let target_lid = b as LayoutId;
                    let forbid_state = f.module_kind == ModuleKind::Hotfix
                        || (f.fn_flags & fn_flags::IS_ASYNC) != 0;
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutFromJson requires JBC v0.3+");
                    } else if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutFromJson aux must be 0");
                    } else if (target_lid as usize) >= self.m.layouts.len() {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutFromJson invalid layout L{target_lid}"));
                    } else if self.derive_caps.contains_sm[target_lid as usize]
                        || self.derive_caps.contains_empty_enum[target_lid as usize]
                        || self.m.layouts[target_lid as usize].contains_hot_handle()
                    {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutFromJson forbids StateMachine/empty enum/HotHandle L{target_lid}"));
                    } else if forbid_state
                        && (self.m.layouts[target_lid as usize].flags
                            & layout_flags::CONTAINS_STATE_OR_SM)
                            != 0
                    {
                        self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, format!("Hotfix/async forbids LayoutFromJson constructing state layout L{target_lid}"));
                    } else {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        if self.expect_mut_result_str_of(f, dst, target_lid, pc, op) {
                            // MutPtr 目标指向已分配栈槽：只入 read_handles，绝不入 def_handles
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LayoutToBytes => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let src_lid = b as LayoutId;
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutToBytes requires JBC v0.3+");
                    } else if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutToBytes aux must be 0");
                    } else if (src_lid as usize) >= self.m.layouts.len() {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutToBytes invalid layout L{src_lid}"));
                    } else if self.derive_caps.contains_sm[src_lid as usize]
                        || self.derive_caps.contains_empty_enum[src_lid as usize]
                        || (self.m.layouts[src_lid as usize].flags & layout_flags::CONTAINS_STR) != 0
                        || self.m.layouts[src_lid as usize].contains_hot_handle()
                    {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutToBytes forbids Str/StateMachine/empty enum/HotHandle L{src_lid}"));
                    } else if let Some(raw_wire) = compute_wire_bytes(&self.m.layouts, src_lid) {
                        let exp_len = raw_wire.max(1) as u32;
                        if self.expect_mut_u8_array_of_len(f, dst, exp_len, pc, op) {
                            read_handles.push(dst);
                        }
                        if self.check_val_or_ptr_for_layout(f, a, src_lid, pc, op) {
                            read_handles.push(a);
                        }
                    } else {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutToBytes unsupported wire layout L{src_lid}"));
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::LayoutFromBytes => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let target_lid = b as LayoutId;
                    let forbid_state = f.module_kind == ModuleKind::Hotfix
                        || (f.fn_flags & fn_flags::IS_ASYNC) != 0;
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutFromBytes requires JBC v0.3+");
                    } else if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LayoutFromBytes aux must be 0");
                    } else if (target_lid as usize) >= self.m.layouts.len() {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutFromBytes invalid layout L{target_lid}"));
                    } else if self.derive_caps.contains_sm[target_lid as usize]
                        || self.derive_caps.contains_empty_enum[target_lid as usize]
                        || (self.m.layouts[target_lid as usize].flags & layout_flags::CONTAINS_STR)
                            != 0
                        || self.m.layouts[target_lid as usize].contains_hot_handle()
                        || compute_wire_bytes(&self.m.layouts, target_lid).is_none()
                    {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutFromBytes forbids Str/StateMachine/empty enum/HotHandle L{target_lid}"));
                    } else if forbid_state
                        && (self.m.layouts[target_lid as usize].flags
                            & layout_flags::CONTAINS_STATE_OR_SM)
                            != 0
                    {
                        self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, format!("Hotfix/async forbids LayoutFromBytes constructing state layout L{target_lid}"));
                    } else {
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            let is_u8_slice = matches!(
                                at,
                                RegTy::Slice(el)
                                    if matches!(
                                        self.m.layouts.get(el as usize).map(|l| &l.kind),
                                        Some(LayoutKind::Int(crate::abi::IntWidth::U8))
                                    )
                            );
                            if is_u8_slice {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LayoutFromBytes src must be Slice(U8), got {at:?}"));
                            }
                        }
                        if self.expect_mut_result_str_of(f, dst, target_lid, pc, op) {
                            read_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StrConcat => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if self.m.format_minor < 3 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrConcat requires JBC v0.3+");
                    } else if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrConcat aux must be 0");
                    } else {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                            read_handles.push(b);
                        }
                        if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                            def_handles.push(dst);
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StrOp => {
                    let (sub, dst, a, b) = dec_rrr(ins);
                    if self.m.format_minor < 5 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrOp requires JBC v0.5+");
                    } else if let Some(kind) = StrOpKind::from_u8(sub) {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        match kind {
                            StrOpKind::Len => {
                                if b != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrOp::Len b must be 0");
                                }
                                self.expect_reg_ty(f, dst, RegTy::U64, pc);
                            }
                            StrOpKind::IsEmpty => {
                                if b != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrOp::IsEmpty b must be 0");
                                }
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                            }
                            StrOpKind::StartsWith | StrOpKind::EndsWith | StrOpKind::Contains => {
                                if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                                    read_handles.push(b);
                                }
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                            }
                            StrOpKind::StripPrefix | StrOpKind::StripSuffix => {
                                if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                                    read_handles.push(b);
                                }
                                // `MutPtr` 目标槽只读指针句柄，绝不加入 `def_handles`
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Str)) {
                                    read_handles.push(dst);
                                }
                            }
                            StrOpKind::Trim => {
                                if b != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrOp::Trim b must be 0");
                                }
                                if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                                    def_handles.push(dst);
                                }
                            }
                            StrOpKind::IndexOf => {
                                if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                                    read_handles.push(b);
                                }
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Int(IntWidth::U64))) {
                                    read_handles.push(dst);
                                }
                            }
                            StrOpKind::ByteAt => {
                                self.expect_reg_ty(f, b, RegTy::U64, pc);
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Int(IntWidth::U8))) {
                                    read_handles.push(dst);
                                }
                            }
                            StrOpKind::SliceBytes => {
                                self.expect_reg_ty(f, b, RegTy::U64, pc);
                                match b.checked_add(1) {
                                    Some(b1) if (b1 as usize) < f.reg_types.len() => {
                                        self.expect_reg_ty(f, b1, RegTy::U64, pc);
                                    }
                                    _ => {
                                        self.err_inst("E_JBC_REG_OOB", &fname, pc, "StrOp::SliceBytes b+1 out of bounds");
                                    }
                                }
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Str)) {
                                    read_handles.push(dst);
                                }
                            }
                            StrOpKind::Replace => {
                                if self.expect_reg_ty(f, b, RegTy::Str, pc) {
                                    read_handles.push(b);
                                }
                                match b.checked_add(1) {
                                    Some(b1) if (b1 as usize) < f.reg_types.len() => {
                                        if self.expect_reg_ty(f, b1, RegTy::Str, pc) {
                                            read_handles.push(b1);
                                        }
                                    }
                                    _ => {
                                        self.err_inst("E_JBC_REG_OOB", &fname, pc, "StrOp::Replace b+1 out of bounds");
                                    }
                                }
                                if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                                    def_handles.push(dst);
                                }
                            }
                        }
                    } else {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("StrOp invalid sub={sub}"));
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // P6：跨函数调用、效应、返回与陷阱
                Opcode::Call | Opcode::AwaitCall => {
                    let is_await_call = op == Opcode::AwaitCall;
                    let caller_is_async = (f.fn_flags & fn_flags::IS_ASYNC) != 0;
                    if is_await_call && self.m.format_minor == 1 {
                        self.err_inst("E_JBC_ASYNC_VIOLATION", &fname, pc, "v0.1 module forbids AwaitCall");
                    }
                    if is_await_call && !caller_is_async {
                        self.err_inst("E_JBC_ASYNC_VIOLATION", &fname, pc, "AwaitCall requires IS_ASYNC caller");
                    }
                    let (dst, arg_base, fn_id) = dec_call(ins);
                    let Some(callee) = self.m.functions.get(fn_id as usize) else {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, format!("Call target F{fn_id} out of bounds"));
                        flows.push(InstFlow {
                            read_handles,
                            def_handles,
                            succs,
                        });
                        continue;
                    };
                    let callee_is_async = (callee.fn_flags & fn_flags::IS_ASYNC) != 0;
                    if is_await_call && !callee_is_async {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &fname,
                            pc,
                            format!("AwaitCall target '{}' is not IS_ASYNC", callee.name),
                        );
                    } else if !is_await_call && callee_is_async {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &fname,
                            pc,
                            format!("sync Call cannot invoke IS_ASYNC fn '{}'", callee.name),
                        );
                    }
                    let pslots = callee.param_reg_slots as usize;
                    if (arg_base as usize) + pslots > num_regs {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, "Call arg window out of bounds");
                    } else {
                        for (k, &pt) in callee.reg_types.iter().enumerate().take(pslots) {
                            let caller_r = arg_base + k as u16;
                            let ct = f.reg_types[caller_r as usize];
                            if ct != pt {
                                self.err_inst(
                                    "E_JBC_CALL_MISMATCH",
                                    &fname,
                                    pc,
                                    format!("Call arg #{k} type mismatch (expected {pt:?}, got {ct:?})"),
                                );
                            } else if ct.is_handle() {
                                read_handles.push(caller_r);
                            }
                        }
                    }
                    // 返回值 dst 校验（效应包含校核移至 P5 精确效应栈数据流统一验证）
                    self.check_call_dst(f, dst, callee.ret_reg_ty, pc, &mut def_handles);
                    // reads_states 包含校验（闭环 C-03 盲区 B）
                    for &req_st in &callee.reads_states {
                        if !caller_reads.contains(&req_st) {
                            self.err_inst(
                                "E_JBC_CALL_MISMATCH",
                                &fname,
                                pc,
                                format!("call to '{}' requires undeclared reads L{req_st}", callee.name),
                            );
                        }
                    }
                    // Hotfix 调用防火墙（闭环 C-03 盲区 C：禁调 SM::step 或返回冷态/状态机函数，放行只读 StateView 查询）
                    if is_hotfix {
                        let returns_state = callee.has_sret
                            && self
                                .m
                                .layouts
                                .get(callee.sret_layout_id as usize)
                                .is_some_and(|l| l.contains_state_or_sm());
                        if (callee.fn_flags & fn_flags::IS_SM_STEP) != 0
                            || returns_state
                            || !Self::is_valid_return_reg_ty(callee.ret_reg_ty)
                        {
                            self.err_inst(
                                "E_JBC_HOTFIX_VIOLATION",
                                &fname,
                                pc,
                                format!("hotfix fn forbids calling stateful/step fn '{}'", callee.name),
                            );
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::EffectCall | Opcode::AwaitEffect => {
                    let is_await_eff = op == Opcode::AwaitEffect;
                    let caller_is_async = (f.fn_flags & fn_flags::IS_ASYNC) != 0;
                    if is_await_eff && self.m.format_minor == 1 {
                        self.err_inst("E_JBC_ASYNC_VIOLATION", &fname, pc, "v0.1 module forbids AwaitEffect");
                    }
                    if is_await_eff && !caller_is_async {
                        self.err_inst("E_JBC_ASYNC_VIOLATION", &fname, pc, "AwaitEffect requires IS_ASYNC caller");
                    }
                    let (dst, arg_base, site_id) = dec_call(ins);
                    let Some(cs) = self.m.effect_call_sites.get(site_id as usize) else {
                        self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("EffectCall site {site_id} out of bounds"));
                        flows.push(InstFlow {
                            read_handles,
                            def_handles,
                            succs,
                        });
                        continue;
                    };
                    let method = &self.m.effects[cs.eff_id as usize].methods[cs.method_idx as usize];
                    if is_await_eff && !method.is_async {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &fname,
                            pc,
                            format!(
                                "AwaitEffect target '{}.{}' is not async",
                                self.m.effects[cs.eff_id as usize].canonical_id, method.name
                            ),
                        );
                    } else if !is_await_eff && method.is_async {
                        self.err_inst(
                            "E_JBC_ASYNC_VIOLATION",
                            &fname,
                            pc,
                            format!(
                                "sync EffectCall cannot invoke async '{}.{}'",
                                self.m.effects[cs.eff_id as usize].canonical_id, method.name
                            ),
                        );
                    }
                    let pslots = method.param_reg_tys.len();
                    if (arg_base as usize) + pslots > num_regs {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, "EffectCall arg window out of bounds");
                    } else {
                        for (k, &pt) in method.param_reg_tys.iter().enumerate() {
                            let caller_r = arg_base + k as u16;
                            let ct = f.reg_types[caller_r as usize];
                            if ct != pt {
                                self.err_inst(
                                    "E_JBC_CALL_MISMATCH",
                                    &fname,
                                    pc,
                                    format!("EffectCall arg #{k} type mismatch (expected {pt:?}, got {ct:?})"),
                                );
                            } else if ct.is_handle() {
                                read_handles.push(caller_r);
                            }
                        }
                    }
                    self.check_call_dst(f, dst, method.ret_reg_ty, pc, &mut def_handles);
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::PushHandler => {
                    if self.m.format_minor == 1 {
                        self.err_inst("E_JBC_HANDLER_BALANCE", &fname, pc, "v0.1 module forbids PushHandler");
                    }
                    let (dst, arg_base, hid) = dec_call(ins);
                    if dst != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "PushHandler dst must be 0");
                    }
                    let Some(h) = self.m.effect_handlers.get(hid as usize) else {
                        self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("PushHandler id {hid} out of bounds"));
                        flows.push(InstFlow {
                            read_handles,
                            def_handles,
                            succs,
                        });
                        continue;
                    };
                    let cslots = h.capture_reg_tys.len();
                    if (arg_base as usize) + cslots > num_regs {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, "PushHandler capture window out of bounds");
                    } else {
                        for (k, &ct_exp) in h.capture_reg_tys.iter().enumerate() {
                            let caller_r = arg_base + k as u16;
                            let ct_got = f.reg_types[caller_r as usize];
                            if ct_got != ct_exp {
                                self.err_inst(
                                    "E_JBC_TYPE_MISMATCH",
                                    &fname,
                                    pc,
                                    format!("PushHandler capture #{k} mismatch (expected {ct_exp:?}, got {ct_got:?})"),
                                );
                            } else if ct_got.is_handle() {
                                read_handles.push(caller_r);
                            }
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::PopHandler => {
                    if self.m.format_minor == 1 {
                        self.err_inst("E_JBC_HANDLER_BALANCE", &fname, pc, "v0.1 module forbids PopHandler");
                    }
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || a != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "PopHandler unused fields non-zero");
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::Ret => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Ret unused fields non-zero");
                    } else if matches!(f.ret_reg_ty, RegTy::Void | RegTy::I128Lo | RegTy::I128Hi) {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("Ret mismatches fn ret_reg_ty {:?}", f.ret_reg_ty));
                    } else if self.expect_reg_ty(f, a, f.ret_reg_ty, pc) && f.ret_reg_ty.is_handle() {
                        read_handles.push(a);
                    }
                }
                Opcode::RetI128 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RetI128 unused fields non-zero");
                    } else if f.ret_reg_ty != RegTy::I128Lo {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "RetI128 on non-I128 returning fn");
                    } else {
                        self.check_i128_pair(f, a, pc);
                    }
                }
                Opcode::RetVoid => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 || imm != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RetVoid unused fields non-zero");
                    } else if f.ret_reg_ty != RegTy::Void {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("RetVoid mismatches non-Void ret_reg_ty {:?}", f.ret_reg_ty));
                    }
                }
                Opcode::Trap => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 || TrapKind::from_u32(imm).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("Trap invalid args aux={aux} dst={dst} kind={imm}"));
                    }
                }
                Opcode::AssertTrue => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || TrapKind::from_u32(imm).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("AssertTrue invalid aux={aux} kind={imm}"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // v0.4 `std::hot` 隔离托管堆指令
                Opcode::HotNew
                | Opcode::HotClone
                | Opcode::HotCloneAgg
                | Opcode::HotLen
                | Opcode::HotClear
                | Opcode::HotStrBufOp
                | Opcode::HotListOp
                | Opcode::HotMapOp
                | Opcode::HotSetOp
                | Opcode::HotJsonOp
                | Opcode::HotEq
                | Opcode::HotGcSafepoint => {
                    if self.m.format_minor < 4 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} requires JBC v0.4+"));
                    } else if !is_hotfix {
                        self.err_inst("E_JBC_HOT_HANDLE_FORBIDDEN", &fname, pc, format!("{op:?} forbidden outside hotfix module"));
                    } else {
                        self.verify_hot_op(f, op, ins, pc, &mut read_handles, &mut def_handles);
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
            }

            flows.push(InstFlow {
                read_handles,
                def_handles,
                succs,
            });
        }
        flows
    }

    // ==================== P5：可达块 Top=ALL_ONES 非标量句柄必初始化 CFG 数据流 ====================

    fn phase5_definite_init(&mut self, fi: usize, flows: &[InstFlow]) {
        let f = &self.m.functions[fi];
        let code_len = f.code.len();
        if code_len == 0 {
            return;
        }

        // 1. 切分基本块：pc=0、任意跳转目标及分支/终结指令的下一条为块首
        let mut is_leader = vec![false; code_len];
        is_leader[0] = true;
        for (pc, fl) in flows.iter().enumerate() {
            let op = Opcode::from_u8(dec_op_raw(f.code[pc])).unwrap();
            let is_ctrl = op.is_unconditional_terminator()
                || matches!(
                    op,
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
                        | Opcode::LoopIncLtU64
                );
            if is_ctrl {
                for &s in &fl.succs {
                    is_leader[s] = true;
                }
                if pc + 1 < code_len {
                    is_leader[pc + 1] = true;
                }
            }
        }

        let mut pc_to_bb = vec![0usize; code_len];
        let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
        let mut cur_start = 0usize;
        for (pc, &lead) in is_leader.iter().enumerate().skip(1) {
            if lead {
                bb_ranges.push((cur_start, pc));
                cur_start = pc;
            }
            pc_to_bb[pc] = bb_ranges.len();
        }
        bb_ranges.push((cur_start, code_len));
        let num_bb = bb_ranges.len();

        let mut bb_succs: Vec<Vec<usize>> = vec![Vec::new(); num_bb];
        let mut bb_preds: Vec<Vec<usize>> = vec![Vec::new(); num_bb];
        for (bi, &(_, end)) in bb_ranges.iter().enumerate() {
            for &spc in &flows[end - 1].succs {
                let sb = pc_to_bb[spc];
                if !bb_succs[bi].contains(&sb) {
                    bb_succs[bi].push(sb);
                    bb_preds[sb].push(bi);
                }
            }
        }

        // 2. 自入口块 0 标记可达块（过滤 0 前驱不可达块）
        let mut reachable = vec![false; num_bb];
        let mut q = VecDeque::new();
        reachable[0] = true;
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &bb_succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }

        // 2A. 精确活跃效应处理器栈（Vec<u16>）平衡性、Call/EffectCall 权限放行与 PushHandler 上界证明（闭环 Critical-04）
        self.phase5_handler_stack_and_effects(fi, &bb_ranges, &bb_succs, &reachable);

        // 2B. 异步函数跨 AwaitEffect/AwaitCall 反向指针活性证明（严禁 MutPtr/ConstPtr/StateView/Slice/OptSlice 跨挂起存活）
        if (f.fn_flags & fn_flags::IS_ASYNC) != 0 {
            self.phase5_async_suspension_liveness(fi, flows, &bb_ranges, &bb_succs, &bb_preds, &reachable);
        }

        // 3. 收集所有非标量句柄寄存器并压缩映射到紧凑位索引 0..handle_cnt
        let mut reg_to_bit: HashMap<u16, usize> = HashMap::new();
        let mut bit_to_reg: Vec<u16> = Vec::new();
        for (ri, &rt) in f.reg_types.iter().enumerate() {
            if rt.is_handle() {
                let b = bit_to_reg.len();
                reg_to_bit.insert(ri as u16, b);
                bit_to_reg.push(ri as u16);
            }
        }
        let handle_cnt = bit_to_reg.len();
        if handle_cnt == 0 {
            return;
        }

        // 4. 预计算每块静态 gen 集合（块内所有 def_handles）
        let words = handle_cnt.div_ceil(64);
        let all_ones = BitSet::all_ones(handle_cnt, words);
        let mut entry_init = BitSet::zeros(words);
        for r in 0..f.param_reg_slots {
            if let Some(&b) = reg_to_bit.get(&r) {
                entry_init.set(b);
            }
        }

        let mut bb_gen: Vec<BitSet> = vec![BitSet::zeros(words); num_bb];
        for (bi, &(start, end)) in bb_ranges.iter().enumerate() {
            for fl in &flows[start..end] {
                for &r in &fl.def_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        bb_gen[bi].set(b);
                    }
                }
            }
        }

        // 4. 非入口可达块初值 Top = ALL_ONES，工作表迭代求交集最大不动点
        let mut in_sets: Vec<BitSet> = vec![all_ones.clone(); num_bb];
        let mut out_sets: Vec<BitSet> = vec![all_ones; num_bb];
        in_sets[0] = entry_init;
        out_sets[0] = in_sets[0].union_with(&bb_gen[0]);

        let mut work = VecDeque::new();
        for (bi, &is_reach) in reachable.iter().enumerate().skip(1) {
            if is_reach {
                work.push_back(bi);
            }
        }
        while let Some(bi) = work.pop_front() {
            let mut new_in = BitSet::all_ones(handle_cnt, words);
            let mut any_pred = false;
            for &p in &bb_preds[bi] {
                if reachable[p] {
                    new_in.intersect_assign(&out_sets[p]);
                    any_pred = true;
                }
            }
            if !any_pred {
                continue;
            }
            let new_out = new_in.union_with(&bb_gen[bi]);
            if new_in != in_sets[bi] || new_out != out_sets[bi] {
                in_sets[bi] = new_in;
                out_sets[bi] = new_out;
                for &s in &bb_succs[bi] {
                    if reachable[s] && s != 0 {
                        work.push_back(s);
                    }
                }
            }
        }

        // 5. 逐可达块按指令序精确核验每次句柄读取均已 Init
        for (bi, &(start, end)) in bb_ranges.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let mut cur = in_sets[bi].clone();
            for (pc, fl) in flows[start..end].iter().enumerate() {
                let abs_pc = start + pc;
                for &r in &fl.read_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        if !cur.get(b) {
                            self.err(
                                "E_JBC_UNINIT_HANDLE",
                                "E_JBC_UNINIT_HANDLE.msg",
                                &[
                                    ("func", f.name.clone()),
                                    ("pc", abs_pc.to_string()),
                                    ("reg", r.to_string()),
                                ],
                            );
                        }
                    }
                }
                for &r in &fl.def_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        cur.set(b);
                    }
                }
            }
        }
    }

    /// P5A：精确追踪活跃 `with` 效应处理器栈 `Vec<u16>`，统一验证：
    /// 1. 汇合点逐层 `eff_id` 一致与返回点栈空（`E_JBC_HANDLER_BALANCE`）；
    /// 2. `Call`/`AwaitCall`/`EffectCall`/`AwaitEffect` 效应满足 `required_effects ∪ active_eff_stack`；
    /// 3. `PushHandler` 目标处理器函数权限不越界（严禁包含新压入的 `eff_id`）且服从 Hotfix 防火墙。
    fn phase5_handler_stack_and_effects(
        &mut self,
        fi: usize,
        bb_ranges: &[(usize, usize)],
        bb_succs: &[Vec<usize>],
        reachable: &[bool],
    ) {
        let f = &self.m.functions[fi];
        let fname = f.name.clone();
        let caller_effs: HashSet<u16> = f.required_effects.iter().copied().collect();
        let caller_reads: HashSet<LayoutId> = f.reads_states.iter().copied().collect();
        let is_hotfix = f.module_kind == ModuleKind::Hotfix;

        let num_bb = bb_ranges.len();
        let mut entry_stacks: Vec<Option<Vec<u16>>> = vec![None; num_bb];
        entry_stacks[0] = Some(Vec::new());
        let mut work = VecDeque::new();
        work.push_back(0usize);

        while let Some(bi) = work.pop_front() {
            if !reachable[bi] {
                continue;
            }
            let mut cur_stack = entry_stacks[bi].clone().unwrap_or_default();
            let (start, end) = bb_ranges[bi];
            let mut broke_balance = false;

            for (pc, &ins) in f.code.iter().enumerate().take(end).skip(start) {
                let Some(op) = Opcode::from_u8(dec_op_raw(ins)) else {
                    continue;
                };
                match op {
                    Opcode::PushHandler => {
                        let (_, _, hid) = dec_call(ins);
                        if cur_stack.len() >= jbc_limits::MAX_HANDLER_DEPTH {
                            self.err_inst(
                                "E_JBC_HANDLER_BALANCE",
                                &fname,
                                pc,
                                format!("handler stack depth exceeds {}", jbc_limits::MAX_HANDLER_DEPTH),
                            );
                            broke_balance = true;
                            break;
                        }
                        if let Some(h) = self.m.effect_handlers.get(hid as usize) {
                            if is_hotfix
                                && self
                                    .m
                                    .effects
                                    .get(h.eff_id as usize)
                                    .is_some_and(|e| e.is_forbidden_hotfix)
                            {
                                self.err_inst(
                                    "E_JBC_HOTFIX_VIOLATION",
                                    &fname,
                                    pc,
                                    format!("hotfix fn forbids PushHandler for forbidden effect E{}", h.eff_id),
                                );
                            }
                            for &mfid in &h.method_fn_ids {
                                if let Some(mf) = self.m.functions.get(mfid as usize) {
                                    // 权限上界：仅允许调用方自身 required_effects 与压入前外层活跃处理器栈（严禁包含新压入的 h.eff_id）
                                    for &req_eff in &mf.required_effects {
                                        if !caller_effs.contains(&req_eff) && !cur_stack.contains(&req_eff) {
                                            self.err_inst(
                                                "E_JBC_HANDLER_BALANCE",
                                                &fname,
                                                pc,
                                                format!(
                                                    "PushHandler method '{}' requires unauthorized effect E{req_eff}",
                                                    mf.name
                                                ),
                                            );
                                        }
                                    }
                                    for &req_st in &mf.reads_states {
                                        if !caller_reads.contains(&req_st) {
                                            self.err_inst(
                                                "E_JBC_HANDLER_BALANCE",
                                                &fname,
                                                pc,
                                                format!(
                                                    "PushHandler method '{}' requires undeclared reads L{req_st}",
                                                    mf.name
                                                ),
                                            );
                                        }
                                    }
                                    if is_hotfix {
                                        let returns_state = mf.has_sret
                                            && self
                                                .m
                                                .layouts
                                                .get(mf.sret_layout_id as usize)
                                                .is_some_and(|l| l.contains_state_or_sm());
                                        if (mf.fn_flags & fn_flags::IS_SM_STEP) != 0
                                            || returns_state
                                            || !Self::is_valid_return_reg_ty(mf.ret_reg_ty)
                                        {
                                            self.err_inst(
                                                "E_JBC_HOTFIX_VIOLATION",
                                                &fname,
                                                pc,
                                                format!(
                                                    "hotfix PushHandler forbids stateful/step handler method '{}'",
                                                    mf.name
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                            cur_stack.push(h.eff_id);
                        }
                    }
                    Opcode::PopHandler => {
                        if cur_stack.pop().is_none() {
                            self.err_inst(
                                "E_JBC_HANDLER_BALANCE",
                                &fname,
                                pc,
                                "PopHandler on empty handler stack",
                            );
                            broke_balance = true;
                            break;
                        }
                    }
                    Opcode::Call | Opcode::AwaitCall => {
                        let (_, _, fn_id) = dec_call(ins);
                        if let Some(callee) = self.m.functions.get(fn_id as usize) {
                            for &req_eff in &callee.required_effects {
                                if !caller_effs.contains(&req_eff) && !cur_stack.contains(&req_eff) {
                                    self.err_inst(
                                        "E_JBC_EFFECT_VIOLATION",
                                        &fname,
                                        pc,
                                        format!("call to '{}' requires undeclared effect E{req_eff}", callee.name),
                                    );
                                }
                            }
                        }
                    }
                    Opcode::EffectCall | Opcode::AwaitEffect => {
                        let (_, _, site_id) = dec_call(ins);
                        if let Some(cs) = self.m.effect_call_sites.get(site_id as usize) {
                            if !caller_effs.contains(&cs.eff_id) && !cur_stack.contains(&cs.eff_id) {
                                self.err_inst(
                                    "E_JBC_EFFECT_VIOLATION",
                                    &fname,
                                    pc,
                                    format!("fn missing required effect E{}", cs.eff_id),
                                );
                            }
                        }
                    }
                    Opcode::Ret | Opcode::RetI128 | Opcode::RetVoid if !cur_stack.is_empty() => {
                        self.err_inst(
                            "E_JBC_HANDLER_BALANCE",
                            &fname,
                            pc,
                            format!("return with non-empty handler stack depth {}", cur_stack.len()),
                        );
                    }
                    _ => {}
                }
            }

            if broke_balance {
                continue;
            }
            for &sb in &bb_succs[bi] {
                if !reachable[sb] {
                    continue;
                }
                match &entry_stacks[sb] {
                    None => {
                        entry_stacks[sb] = Some(cur_stack.clone());
                        work.push_back(sb);
                    }
                    Some(existing) => {
                        if existing != &cur_stack {
                            let target_pc = bb_ranges[sb].0;
                            self.err_inst(
                                "E_JBC_HANDLER_BALANCE",
                                &fname,
                                target_pc,
                                format!("handler stack mismatch at merge: {existing:?} vs {cur_stack:?}"),
                            );
                        }
                    }
                }
            }
        }
    }

    /// P5B：`IS_ASYNC` 函数反向指针活性分析，确保除 `has_sret` 的 `r0` 外零指针/视图/切片寄存器跨 `Await*` 存活。
    fn phase5_async_suspension_liveness(
        &mut self,
        fi: usize,
        flows: &[InstFlow],
        bb_ranges: &[(usize, usize)],
        bb_succs: &[Vec<usize>],
        bb_preds: &[Vec<usize>],
        reachable: &[bool],
    ) {
        let f = &self.m.functions[fi];
        let mut reg_to_bit: HashMap<u16, usize> = HashMap::new();
        let mut bit_to_reg: Vec<u16> = Vec::new();
        for (ri, &rt) in f.reg_types.iter().enumerate() {
            if rt.is_non_suspendable_ptr() && !(f.has_sret && ri == 0) {
                let b = bit_to_reg.len();
                reg_to_bit.insert(ri as u16, b);
                bit_to_reg.push(ri as u16);
            }
        }
        let ptr_cnt = bit_to_reg.len();
        if ptr_cnt == 0 {
            return;
        }
        let words = ptr_cnt.div_ceil(64);
        let num_bb = bb_ranges.len();
        let mut bb_in = vec![BitSet::zeros(words); num_bb];
        let mut bb_out = vec![BitSet::zeros(words); num_bb];

        let mut work = VecDeque::new();
        for (bi, &r) in reachable.iter().enumerate() {
            if r {
                work.push_back(bi);
            }
        }

        while let Some(bi) = work.pop_front() {
            let mut out = BitSet::zeros(words);
            for &sb in &bb_succs[bi] {
                if reachable[sb] {
                    out.union_assign(&bb_in[sb]);
                }
            }
            let (start, end) = bb_ranges[bi];
            let mut live = out.clone();
            for fl in flows[start..end].iter().rev() {
                for &r in &fl.def_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        live.clear(b);
                    }
                }
                for &r in &fl.read_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        live.set(b);
                    }
                }
            }
            if out != bb_out[bi] || live != bb_in[bi] {
                bb_out[bi] = out;
                bb_in[bi] = live;
                for &pb in &bb_preds[bi] {
                    if reachable[pb] {
                        work.push_back(pb);
                    }
                }
            }
        }

        // 复扫所有可达基本块，在每条 AwaitEffect / AwaitCall 出口处检验 live_out 为空
        for (bi, &(start, end)) in bb_ranges.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            let mut live = bb_out[bi].clone();
            for offset in (0..(end - start)).rev() {
                let pc = start + offset;
                let op = Opcode::from_u8(dec_op_raw(f.code[pc])).unwrap();
                if matches!(op, Opcode::AwaitEffect | Opcode::AwaitCall) {
                    for (b, &reg) in bit_to_reg.iter().enumerate() {
                        if live.get(b) {
                            self.err_inst(
                                "E_JBC_ASYNC_VIOLATION",
                                &f.name,
                                pc,
                                format!("non-suspendable ptr/view r{reg} ({:?}) live across {:?}", f.reg_types[reg as usize], op),
                            );
                        }
                    }
                }
                let fl = &flows[pc];
                for &r in &fl.def_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        live.clear(b);
                    }
                }
                for &r in &fl.read_handles {
                    if let Some(&b) = reg_to_bit.get(&r) {
                        live.set(b);
                    }
                }
            }
        }
    }

    // ==================== 辅助核验方法 ====================

    fn reg_ty(&mut self, f: &JbcFunc, r: u16, pc: usize) -> Option<RegTy> {
        match f.reg_types.get(r as usize) {
            Some(&rt) => Some(rt),
            None => {
                self.err_inst("E_JBC_REG_OOB", &f.name, pc, format!("reg r{r} out of bounds (count={})", f.reg_types.len()));
                None
            }
        }
    }

    fn expect_reg_ty(&mut self, f: &JbcFunc, r: u16, expected: RegTy, pc: usize) -> bool {
        match self.reg_ty(f, r, pc) {
            Some(actual) if actual == expected => true,
            Some(actual) => {
                self.err_inst(
                    "E_JBC_TYPE_MISMATCH",
                    &f.name,
                    pc,
                    format!("r{r} expected {expected:?}, got {actual:?}"),
                );
                false
            }
            None => false,
        }
    }

    fn check_i128_pair(&mut self, f: &JbcFunc, lo: u16, pc: usize) -> bool {
        let hi = (lo as usize) + 1;
        if hi >= f.reg_types.len() {
            self.err_inst("E_JBC_REG_OOB", &f.name, pc, format!("I128 reg pair (r{lo}, r{hi}) out of bounds"));
            return false;
        }
        if f.reg_types[lo as usize] != RegTy::I128Lo || f.reg_types[hi] != RegTy::I128Hi {
            self.err_inst(
                "E_JBC_TYPE_MISMATCH",
                &f.name,
                pc,
                format!(
                    "I128 reg pair (r{lo}, r{hi}) has types ({:?}, {:?})",
                    f.reg_types[lo as usize], f.reg_types[hi]
                ),
            );
            return false;
        }
        true
    }

    fn resolve_jump(&mut self, pc: usize, rel: i32, code_len: usize, fname: &str) -> Option<usize> {
        let tgt = (pc as i64) + 1 + (rel as i64);
        if tgt < 0 || tgt >= code_len as i64 {
            self.err_inst("E_JBC_BAD_JUMP", fname, pc, format!("branch target {tgt} outside 0..{code_len}"));
            None
        } else {
            Some(tgt as usize)
        }
    }

    fn check_product_field_leaf(
        &mut self,
        f: &JbcFunc,
        prod_lid: LayoutId,
        off24: u32,
        exp_rt: RegTy,
        pc: usize,
        op: Opcode,
    ) {
        let lay = &self.m.layouts[prod_lid as usize];
        let Some(fields) = lay.product_fields() else {
            self.err_inst(
                "E_JBC_TYPE_MISMATCH",
                &f.name,
                pc,
                format!("{op:?} requires Struct/StateBlock, got '{}'", lay.canonical_name),
            );
            return;
        };
        // 零大小字段（如 `Unit`）可能与紧邻非空字段共享同一偏移，优先按 `(offset, leaf_rt)` 精确匹配
        if fields.iter().any(|x| {
            x.offset == off24
                && RegTy::from_leaf_layout_kind(&self.m.layouts[x.layout_id as usize].kind)
                    == Some(exp_rt)
        }) {
            return;
        }
        let Some(fd) = fields.iter().find(|x| x.offset == off24) else {
            self.err_inst(
                "E_JBC_OFFSET_OOB",
                &f.name,
                pc,
                format!("{op:?} offset {off24} matches no field in '{}'", lay.canonical_name),
            );
            return;
        };
        let fl_rt = RegTy::from_leaf_layout_kind(&self.m.layouts[fd.layout_id as usize].kind);
        self.err_inst(
            "E_JBC_TYPE_MISMATCH",
            &f.name,
            pc,
            format!("{op:?} field '{}' type {fl_rt:?} != expected {exp_rt:?}", fd.name),
        );
    }

    fn expect_mut_opt_matching(
        &mut self,
        f: &JbcFunc,
        dst: u16,
        pc: usize,
        pred: impl FnOnce(&LayoutKind) -> bool,
    ) -> bool {
        let Some(dt) = self.reg_ty(f, dst, pc) else {
            return false;
        };
        if dt.is_readonly_ptr() {
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "Option output slot forbids readonly ptr");
            return false;
        }
        if let RegTy::MutPtr(lid) = dt {
            if let LayoutKind::Option { some_layout, .. } = self.m.layouts[lid as usize].kind {
                if pred(&self.m.layouts[some_layout as usize].kind) {
                    return true;
                }
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{dst} must be matching MutPtr(Option<T>), got {dt:?}"));
        false
    }

    fn expect_mut_opt_int_or_fixed(
        &mut self,
        f: &JbcFunc,
        dst: u16,
        w: IntWidth,
        pc: usize,
    ) -> bool {
        self.expect_mut_opt_matching(f, dst, pc, |k| match k {
            LayoutKind::Int(iw) => *iw == w,
            LayoutKind::Fixed { .. } | LayoutKind::Bps => w == IntWidth::I64,
            _ => false,
        })
    }

    fn expect_mut_opt_fixed(&mut self, f: &JbcFunc, dst: u16, scale: u8, pc: usize) -> bool {
        self.expect_mut_opt_matching(
            f,
            dst,
            pc,
            |k| matches!(k, LayoutKind::Fixed { scale: s, .. } if *s == scale),
        )
    }

    fn expect_mut_opt_of(&mut self, f: &JbcFunc, dst: u16, elem_lid: LayoutId, pc: usize) -> bool {
        let Some(dt) = self.reg_ty(f, dst, pc) else {
            return false;
        };
        if dt.is_readonly_ptr() {
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "Option output slot forbids readonly ptr");
            return false;
        }
        if let RegTy::MutPtr(lid) = dt {
            if let LayoutKind::Option { some_layout, .. } = self.m.layouts[lid as usize].kind {
                if some_layout == elem_lid {
                    return true;
                }
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{dst} must be MutPtr(Option<L{elem_lid}>), got {dt:?}"));
        false
    }

    fn expect_ptr_matching(
        &mut self,
        f: &JbcFunc,
        r: u16,
        pc: usize,
        pred: impl FnOnce(&LayoutKind) -> bool,
    ) -> bool {
        let Some(rt) = self.reg_ty(f, r, pc) else {
            return false;
        };
        if let Some(lid) = rt.ptr_layout() {
            if pred(&self.m.layouts[lid as usize].kind) {
                return true;
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{r} ptr layout mismatch: {rt:?}"));
        false
    }

    fn ringbuf_elem_layout(
        &mut self,
        f: &JbcFunc,
        r: u16,
        require_mut: bool,
        pc: usize,
    ) -> Option<LayoutId> {
        let rt = self.reg_ty(f, r, pc)?;
        if require_mut && rt.is_readonly_ptr() {
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "RingBuf mut op forbids ConstPtr/StateView");
            return None;
        }
        let lid = if require_mut {
            match rt {
                RegTy::MutPtr(l) => Some(l),
                _ => None,
            }
        } else {
            rt.ptr_layout()
        };
        if let Some(l) = lid {
            if let LayoutKind::RingBuf { elem_layout, .. } = self.m.layouts[l as usize].kind {
                return Some(elem_layout);
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{r} must point to RingBuf, got {rt:?}"));
        None
    }

    /// 核验传给 `RingBufPushOverwrite`/`RingBufTryPush` 的元素值或指针；若为句柄则返回 `true` 以便 P5 记录读取。
    fn check_val_or_ptr_for_layout(
        &mut self,
        f: &JbcFunc,
        val_r: u16,
        elem_lid: LayoutId,
        pc: usize,
        op: Opcode,
    ) -> bool {
        let el = &self.m.layouts[elem_lid as usize];
        if let Some(leaf_rt) = RegTy::from_leaf_layout(elem_lid, &el.kind) {
            if leaf_rt == RegTy::Void {
                // Unit 零大小类型无运行期寄存器承载，约定操作数固定为 0 占位，严禁要求 reg_types[0] == Void
                if val_r != 0 {
                    self.err_inst(
                        "E_JBC_TYPE_MISMATCH",
                        &f.name,
                        pc,
                        format!(
                            "{op:?} Unit layout L{elem_lid} expects placeholder r0, got r{val_r}"
                        ),
                    );
                }
                false
            } else if leaf_rt == RegTy::I128Lo {
                self.check_i128_pair(f, val_r, pc);
                false
            } else {
                self.expect_reg_ty(f, val_r, leaf_rt, pc) && leaf_rt.is_handle()
            }
        } else if let Some(vt) = self.reg_ty(f, val_r, pc) {
            if vt.ptr_layout() == Some(elem_lid) {
                true
            } else {
                self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("{op:?} agg elem must be Ptr(L{elem_lid}), got {vt:?}"));
                false
            }
        } else {
            false
        }
    }

    /// 核验 `dst` 为 `MutPtr(Result { ok_layout: target_lid, err_layout: Str })`。
    fn expect_mut_result_str_of(
        &mut self,
        f: &JbcFunc,
        dst: u16,
        target_lid: LayoutId,
        pc: usize,
        op: Opcode,
    ) -> bool {
        let Some(dt) = self.reg_ty(f, dst, pc) else {
            return false;
        };
        if dt.is_readonly_ptr() {
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, format!("{op:?} forbids readonly dst {dt:?}"));
            return false;
        }
        let RegTy::MutPtr(res_lid) = dt else {
            self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("{op:?} dst must be MutPtr(Result), got {dt:?}"));
            return false;
        };
        match self.m.layouts.get(res_lid as usize).map(|l| &l.kind) {
            Some(LayoutKind::Result {
                ok_layout,
                err_layout,
                ..
            }) if *ok_layout == target_lid
                && matches!(
                    self.m.layouts.get(*err_layout as usize).map(|l| &l.kind),
                    Some(LayoutKind::Str)
                ) =>
            {
                true
            }
            _ => {
                self.err_inst(
                    "E_JBC_TYPE_MISMATCH",
                    &f.name,
                    pc,
                    format!("{op:?} dst L{res_lid} is not Result<L{target_lid}, Str>"),
                );
                false
            }
        }
    }

    /// 核验 `dst` 为 `MutPtr(Array<U8, exp_len>)`。
    fn expect_mut_u8_array_of_len(
        &mut self,
        f: &JbcFunc,
        dst: u16,
        exp_len: u32,
        pc: usize,
        op: Opcode,
    ) -> bool {
        let Some(dt) = self.reg_ty(f, dst, pc) else {
            return false;
        };
        if dt.is_readonly_ptr() {
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, format!("{op:?} forbids readonly dst {dt:?}"));
            return false;
        }
        let RegTy::MutPtr(arr_lid) = dt else {
            self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("{op:?} dst must be MutPtr(Array<U8, {exp_len}>), got {dt:?}"));
            return false;
        };
        match self.m.layouts.get(arr_lid as usize).map(|l| &l.kind) {
            Some(LayoutKind::Array {
                elem_layout, cap, ..
            }) if *cap == exp_len
                && matches!(
                    self.m.layouts.get(*elem_layout as usize).map(|l| &l.kind),
                    Some(LayoutKind::Int(crate::abi::IntWidth::U8))
                ) =>
            {
                true
            }
            _ => {
                self.err_inst(
                    "E_JBC_TYPE_MISMATCH",
                    &f.name,
                    pc,
                    format!("{op:?} dst L{arr_lid} is not Array<U8, {exp_len}>"),
                );
                false
            }
        }
    }

    fn check_call_dst(
        &mut self,
        f: &JbcFunc,
        dst: u16,
        ret_ty: RegTy,
        pc: usize,
        def_handles: &mut Vec<u16>,
    ) {
        match ret_ty {
            RegTy::Void => {
                if dst != 0 {
                    self.err_inst("E_JBC_CALL_MISMATCH", &f.name, pc, format!("Void call requires dst==0, got dst={dst}"));
                }
            }
            RegTy::I128Lo => {
                let hi = (dst as usize) + 1;
                if hi >= f.reg_types.len()
                    || f.reg_types[dst as usize] != RegTy::I128Lo
                    || f.reg_types[hi] != RegTy::I128Hi
                {
                    self.err_inst("E_JBC_CALL_MISMATCH", &f.name, pc, format!("I128 call dst pair (r{dst}, r{hi}) invalid"));
                }
            }
            other => {
                if f.reg_types.get(dst as usize) != Some(&other) {
                    self.err_inst(
                        "E_JBC_CALL_MISMATCH",
                        &f.name,
                        pc,
                        format!("call dst r{dst} mismatches return type {other:?}"),
                    );
                } else if other.is_handle() {
                    def_handles.push(dst);
                }
            }
        }
    }

    fn layout_reg_slots(&self, lid: LayoutId) -> u16 {
        match self.m.layouts.get(lid as usize).map(|l| &l.kind) {
            Some(LayoutKind::Unit) => 0,
            Some(LayoutKind::Int(IntWidth::I128)) => 2,
            _ => 1,
        }
    }

    fn expect_hot_handle_matching(
        &mut self,
        f: &JbcFunc,
        r: u16,
        pc: usize,
        pred: impl FnOnce(&LayoutKind) -> bool,
    ) -> Option<LayoutId> {
        let rt = self.reg_ty(f, r, pc)?;
        if let RegTy::HotHandle(lid) = rt {
            if let Some(lay) = self.m.layouts.get(lid as usize) {
                if pred(&lay.kind) {
                    return Some(lid);
                }
            }
        }
        self.err_inst(
            "E_JBC_TYPE_MISMATCH",
            &f.name,
            pc,
            format!("r{r} expected matching HotHandle, got {rt:?}"),
        );
        None
    }

    fn verify_hot_op(
        &mut self,
        f: &JbcFunc,
        op: Opcode,
        ins: u64,
        pc: usize,
        read_handles: &mut Vec<u16>,
        def_handles: &mut Vec<u16>,
    ) {
        let fname = f.name.clone();
        match op {
            Opcode::HotNew => {
                let (sub, dst, a, b) = dec_rrr(ins);
                if b != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew b must be 0");
                    return;
                }
                let Some(kind) = HotNewKind::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotNew invalid sub_kind={sub}"));
                    return;
                };
                let ok_dst = match kind {
                    HotNewKind::StrBufNew => {
                        if a != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew StrBufNew a must be 0");
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotStrBuf)).is_some()
                    }
                    HotNewKind::StrBufWithCap => {
                        self.expect_reg_ty(f, a, RegTy::U64, pc);
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotStrBuf)).is_some()
                    }
                    HotNewKind::StrBufFromStr => {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotStrBuf)).is_some()
                    }
                    HotNewKind::ListNew => {
                        if a != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew ListNew a must be 0");
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotList { .. })).is_some()
                    }
                    HotNewKind::ListWithCap => {
                        self.expect_reg_ty(f, a, RegTy::U64, pc);
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotList { .. })).is_some()
                    }
                    HotNewKind::MapNew => {
                        if a != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew MapNew a must be 0");
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotMap { .. })).is_some()
                    }
                    HotNewKind::SetNew => {
                        if a != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew SetNew a must be 0");
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotSet { .. })).is_some()
                    }
                    HotNewKind::JsonNull | HotNewKind::JsonArray | HotNewKind::JsonObject => {
                        if a != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotNew Json unit ctor a must be 0");
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)).is_some()
                    }
                    HotNewKind::JsonBool => {
                        self.expect_reg_ty(f, a, RegTy::Bool, pc);
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)).is_some()
                    }
                    HotNewKind::JsonInt => {
                        self.expect_reg_ty(f, a, RegTy::I64, pc);
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)).is_some()
                    }
                    HotNewKind::JsonStr => {
                        if self.expect_reg_ty(f, a, RegTy::Str, pc) {
                            read_handles.push(a);
                        }
                        self.expect_hot_handle_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)).is_some()
                    }
                };
                if ok_dst {
                    def_handles.push(dst);
                }
            }
            Opcode::HotClone => {
                let (aux, dst, src, b) = dec_rrr(ins);
                if aux != 0 || b != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotClone unused fields non-zero");
                    return;
                }
                if let (Some(dt), Some(st)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, src, pc)) {
                    match (dt, st) {
                        (RegTy::HotHandle(dl), RegTy::HotHandle(sl)) if dl == sl => {
                            read_handles.push(src);
                            def_handles.push(dst);
                        }
                        _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotClone requires matching HotHandle: {st:?} -> {dt:?}")),
                    }
                }
            }
            Opcode::HotCloneAgg => {
                let (aux, dst_ptr, src_ptr, b) = dec_rrr(ins);
                if aux != 0 || b != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotCloneAgg unused fields non-zero");
                    return;
                }
                if let (Some(dt), Some(st)) = (self.reg_ty(f, dst_ptr, pc), self.reg_ty(f, src_ptr, pc)) {
                    if dt.is_readonly_ptr() {
                        self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "HotCloneAgg forbids readonly dst");
                    } else if let (RegTy::MutPtr(dl), Some(sl)) = (dt, st.ptr_layout()) {
                        if dl == sl {
                            read_handles.push(dst_ptr);
                            read_handles.push(src_ptr);
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotCloneAgg layout mismatch L{sl} -> L{dl}"));
                        }
                    } else {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotCloneAgg requires ptr operands: {st:?} -> {dt:?}"));
                    }
                }
            }
            Opcode::HotLen => {
                let (aux, dst, handle, b) = dec_rrr(ins);
                if aux > 1 || b != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotLen invalid aux/b");
                    return;
                }
                let exp_dst = if aux == 0 { RegTy::U64 } else { RegTy::Bool };
                self.expect_reg_ty(f, dst, exp_dst, pc);
                if self.expect_hot_handle_matching(f, handle, pc, |_| true).is_some() {
                    read_handles.push(handle);
                }
            }
            Opcode::HotClear => {
                let (aux, dst, handle, b) = dec_rrr(ins);
                if aux != 0 || dst != 0 || b != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotClear unused fields non-zero");
                    return;
                }
                if self
                    .expect_hot_handle_matching(f, handle, pc, |k| {
                        matches!(
                            k,
                            LayoutKind::HotStrBuf
                                | LayoutKind::HotList { .. }
                                | LayoutKind::HotMap { .. }
                                | LayoutKind::HotSet { .. }
                        )
                    })
                    .is_some()
                {
                    read_handles.push(handle);
                }
            }
            Opcode::HotStrBufOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let Some(sop) = HotStrBufOp::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotStrBufOp invalid sub={sub}"));
                    return;
                };
                if self
                    .expect_hot_handle_matching(f, handle, pc, |k| matches!(k, LayoutKind::HotStrBuf))
                    .is_some()
                {
                    read_handles.push(handle);
                }
                match sop {
                    HotStrBufOp::PushStr => {
                        if dst != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotStrBufOp::PushStr dst must be 0");
                        }
                        if self.expect_reg_ty(f, arg, RegTy::Str, pc) {
                            read_handles.push(arg);
                        }
                    }
                    HotStrBufOp::PushByte => {
                        if dst != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotStrBufOp::PushByte dst must be 0");
                        }
                        self.expect_reg_ty(f, arg, RegTy::U8, pc);
                    }
                    HotStrBufOp::AsStr => {
                        if arg != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotStrBufOp::AsStr arg must be 0");
                        }
                        if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                            def_handles.push(dst);
                        }
                    }
                }
            }
            Opcode::HotListOp => {
                let (sub, dst_or_val, handle, arg) = dec_rrr(ins);
                let Some(lop) = HotListOp::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotListOp invalid sub={sub}"));
                    return;
                };
                let Some(hlid) = self.expect_hot_handle_matching(f, handle, pc, |k| {
                    matches!(k, LayoutKind::HotList { .. })
                }) else {
                    return;
                };
                read_handles.push(handle);
                let LayoutKind::HotList { elem_layout } = self.m.layouts[hlid as usize].kind else {
                    return;
                };
                match lop {
                    HotListOp::Push => {
                        if dst_or_val != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotListOp::Push dst must be 0");
                        }
                        if self.check_val_or_ptr_for_layout(f, arg, elem_layout, pc, op) {
                            read_handles.push(arg);
                        }
                    }
                    HotListOp::Pop => {
                        if arg != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotListOp::Pop arg must be 0");
                        }
                        if self.expect_mut_opt_of(f, dst_or_val, elem_layout, pc) {
                            read_handles.push(dst_or_val);
                        }
                    }
                    HotListOp::Get => {
                        self.expect_reg_ty(f, arg, RegTy::U64, pc);
                        if self.expect_mut_opt_of(f, dst_or_val, elem_layout, pc) {
                            read_handles.push(dst_or_val);
                        }
                    }
                    HotListOp::Set => {
                        self.expect_reg_ty(f, dst_or_val, RegTy::Bool, pc);
                        self.expect_reg_ty(f, arg, RegTy::U64, pc);
                        if self.layout_reg_slots(elem_layout) > 0 {
                            let Some(val_reg) = arg.checked_add(1) else {
                                self.err_inst("E_JBC_REG_OOB", &fname, pc, "HotListOp::Set pair_base overflow");
                                return;
                            };
                            if self.check_val_or_ptr_for_layout(f, val_reg, elem_layout, pc, op) {
                                read_handles.push(val_reg);
                            }
                        }
                    }
                }
            }
            Opcode::HotMapOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let Some(mop) = HotMapOp::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotMapOp invalid sub={sub}"));
                    return;
                };
                let Some(hlid) = self.expect_hot_handle_matching(f, handle, pc, |k| {
                    matches!(k, LayoutKind::HotMap { .. })
                }) else {
                    return;
                };
                read_handles.push(handle);
                let LayoutKind::HotMap {
                    key_layout,
                    val_layout,
                } = self.m.layouts[hlid as usize].kind
                else {
                    return;
                };
                let k_slots = self.layout_reg_slots(key_layout);
                let v_slots = self.layout_reg_slots(val_layout);
                match mop {
                    HotMapOp::Insert => {
                        if self.expect_mut_opt_of(f, dst, val_layout, pc) {
                            read_handles.push(dst);
                        }
                        if k_slots > 0 && self.check_val_or_ptr_for_layout(f, arg, key_layout, pc, op) {
                            read_handles.push(arg);
                        }
                        if v_slots > 0 {
                            let Some(val_reg) = arg.checked_add(k_slots) else {
                                self.err_inst("E_JBC_REG_OOB", &fname, pc, "HotMapOp::Insert kv_base overflow");
                                return;
                            };
                            if self.check_val_or_ptr_for_layout(f, val_reg, val_layout, pc, op) {
                                read_handles.push(val_reg);
                            }
                        }
                    }
                    HotMapOp::Get | HotMapOp::Remove => {
                        if self.expect_mut_opt_of(f, dst, val_layout, pc) {
                            read_handles.push(dst);
                        }
                        if k_slots > 0 {
                            if self.check_val_or_ptr_for_layout(f, arg, key_layout, pc, op) {
                                read_handles.push(arg);
                            }
                        } else if arg != 0 {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "HotMapOp Unit key expects placeholder r0");
                        }
                    }
                    HotMapOp::ContainsKey => {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if k_slots > 0 {
                            if self.check_val_or_ptr_for_layout(f, arg, key_layout, pc, op) {
                                read_handles.push(arg);
                            }
                        } else if arg != 0 {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "HotMapOp Unit key expects placeholder r0");
                        }
                    }
                    HotMapOp::Keys => {
                        if arg != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotMapOp::Keys arg must be 0");
                        }
                        if self
                            .expect_hot_handle_matching(f, dst, pc, |k| {
                                matches!(k, LayoutKind::HotList { elem_layout } if *elem_layout == key_layout)
                            })
                            .is_some()
                        {
                            def_handles.push(dst);
                        }
                    }
                }
            }
            Opcode::HotSetOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let Some(sop) = HotSetOp::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotSetOp invalid sub={sub}"));
                    return;
                };
                let Some(hlid) = self.expect_hot_handle_matching(f, handle, pc, |k| {
                    matches!(k, LayoutKind::HotSet { .. })
                }) else {
                    return;
                };
                read_handles.push(handle);
                let LayoutKind::HotSet { elem_layout } = self.m.layouts[hlid as usize].kind else {
                    return;
                };
                let e_slots = self.layout_reg_slots(elem_layout);
                match sop {
                    HotSetOp::Insert | HotSetOp::Contains | HotSetOp::Remove => {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if e_slots > 0 {
                            if self.check_val_or_ptr_for_layout(f, arg, elem_layout, pc, op) {
                                read_handles.push(arg);
                            }
                        } else if arg != 0 {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "HotSetOp Unit elem expects placeholder r0");
                        }
                    }
                    HotSetOp::ToList => {
                        if arg != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotSetOp::ToList arg must be 0");
                        }
                        if self
                            .expect_hot_handle_matching(f, dst, pc, |k| {
                                matches!(k, LayoutKind::HotList { elem_layout: el } if *el == elem_layout)
                            })
                            .is_some()
                        {
                            def_handles.push(dst);
                        }
                    }
                }
            }
            Opcode::HotJsonOp => {
                let (sub, dst, handle_or_str, arg) = dec_rrr(ins);
                let Some(jop) = HotJsonOp::from_u8(sub) else {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("HotJsonOp invalid sub={sub}"));
                    return;
                };
                match jop {
                    HotJsonOp::Parse | HotJsonOp::DecimalStr => {
                        if arg != 0 {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp Parse/DecimalStr arg must be 0");
                        }
                        if self.expect_reg_ty(f, handle_or_str, RegTy::Str, pc) {
                            read_handles.push(handle_or_str);
                        }
                        let Some(dt) = self.reg_ty(f, dst, pc) else {
                            return;
                        };
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "HotJsonOp forbids readonly dst");
                        } else if let RegTy::MutPtr(res_lid) = dt {
                            let ok = matches!(
                                self.m.layouts.get(res_lid as usize).map(|l| &l.kind),
                                Some(LayoutKind::Result { ok_layout, err_layout, .. })
                                if matches!(self.m.layouts.get(*ok_layout as usize).map(|l| &l.kind), Some(LayoutKind::HotJson))
                                    && matches!(self.m.layouts.get(*err_layout as usize).map(|l| &l.kind), Some(LayoutKind::Str))
                            );
                            if ok {
                                read_handles.push(dst);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotJsonOp dst L{res_lid} must be Result<Json, Str>"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotJsonOp dst must be MutPtr(Result<Json, Str>), got {dt:?}"));
                        }
                    }
                    _ => {
                        if self
                            .expect_hot_handle_matching(f, handle_or_str, pc, |k| {
                                matches!(k, LayoutKind::HotJson)
                            })
                            .is_some()
                        {
                            read_handles.push(handle_or_str);
                        }
                        match jop {
                            HotJsonOp::Stringify => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::Stringify arg must be 0");
                                }
                                if self.expect_reg_ty(f, dst, RegTy::Str, pc) {
                                    def_handles.push(dst);
                                }
                            }
                            HotJsonOp::IsNull => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::IsNull arg must be 0");
                                }
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                            }
                            HotJsonOp::AsBool => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::AsBool arg must be 0");
                                }
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Bool)) {
                                    read_handles.push(dst);
                                }
                            }
                            HotJsonOp::AsI64 => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::AsI64 arg must be 0");
                                }
                                if self.expect_mut_opt_int_or_fixed(f, dst, IntWidth::I64, pc) {
                                    read_handles.push(dst);
                                }
                            }
                            HotJsonOp::AsDecimalStr | HotJsonOp::AsStr => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::AsStr/DecimalStr arg must be 0");
                                }
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::Str)) {
                                    read_handles.push(dst);
                                }
                            }
                            HotJsonOp::GetIndex => {
                                self.expect_reg_ty(f, arg, RegTy::U64, pc);
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)) {
                                    read_handles.push(dst);
                                }
                            }
                            HotJsonOp::GetField => {
                                if self.expect_reg_ty(f, arg, RegTy::Str, pc) {
                                    read_handles.push(arg);
                                }
                                if self.expect_mut_opt_matching(f, dst, pc, |k| matches!(k, LayoutKind::HotJson)) {
                                    read_handles.push(dst);
                                }
                            }
                            HotJsonOp::Push => {
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                                if self.expect_hot_handle_matching(f, arg, pc, |k| matches!(k, LayoutKind::HotJson)).is_some() {
                                    read_handles.push(arg);
                                }
                            }
                            HotJsonOp::SetField => {
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                                if self.expect_reg_ty(f, arg, RegTy::Str, pc) {
                                    read_handles.push(arg);
                                }
                                if let Some(val_reg) = arg.checked_add(1) {
                                    if self.expect_hot_handle_matching(f, val_reg, pc, |k| matches!(k, LayoutKind::HotJson)).is_some() {
                                        read_handles.push(val_reg);
                                    }
                                } else {
                                    self.err_inst("E_JBC_REG_OOB", &fname, pc, "HotJsonOp::SetField kv_base overflow");
                                }
                            }
                            HotJsonOp::RemoveField => {
                                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                                if self.expect_reg_ty(f, arg, RegTy::Str, pc) {
                                    read_handles.push(arg);
                                }
                            }
                            HotJsonOp::Keys => {
                                if arg != 0 {
                                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotJsonOp::Keys arg must be 0");
                                }
                                let ok = self
                                    .expect_hot_handle_matching(f, dst, pc, |k| match k {
                                        LayoutKind::HotList { elem_layout } => matches!(
                                            self.m.layouts.get(*elem_layout as usize).map(|l| &l.kind),
                                            Some(LayoutKind::Str)
                                        ),
                                        _ => false,
                                    })
                                    .is_some();
                                if ok {
                                    def_handles.push(dst);
                                }
                            }
                            HotJsonOp::Parse | HotJsonOp::DecimalStr => unreachable!(),
                        }
                    }
                }
            }
            Opcode::HotEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                if aux > 1 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotEq aux must be 0/1");
                    return;
                }
                self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                if let (Some(at), Some(bt)) = (self.reg_ty(f, a, pc), self.reg_ty(f, b, pc)) {
                    match (at, bt) {
                        (RegTy::HotHandle(al), RegTy::HotHandle(bl)) if al == bl => {
                            read_handles.push(a);
                            read_handles.push(b);
                        }
                        _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("HotEq requires matching HotHandle: {at:?}, {bt:?}")),
                    }
                }
            }
            Opcode::HotGcSafepoint => {
                let (aux, dst, imm) = dec_ri(ins);
                if aux != 0 || dst != 0 || imm != 0 {
                    self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "HotGcSafepoint unused fields must be 0");
                }
            }
            _ => {}
        }
    }
}

fn layout_children(kind: &LayoutKind) -> Vec<LayoutId> {
    let mut out = Vec::new();
    match kind {
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                out.push(f.layout_id);
            }
        }
        LayoutKind::Enum { variants, .. }
        | LayoutKind::StateMachine { variants, .. }
        | LayoutKind::StateMachineEvent { variants, .. } => {
            for v in variants {
                for f in &v.fields {
                    out.push(f.layout_id);
                }
            }
        }
        LayoutKind::Option { some_layout, .. } => out.push(*some_layout),
        LayoutKind::Result {
            ok_layout,
            err_layout,
            ..
        } => {
            out.push(*ok_layout);
            out.push(*err_layout);
        }
        LayoutKind::Array { elem_layout, .. }
        | LayoutKind::RingBuf { elem_layout, .. }
        | LayoutKind::HotList { elem_layout }
        | LayoutKind::HotSet { elem_layout } => {
            out.push(*elem_layout);
        }
        LayoutKind::HotMap {
            key_layout,
            val_layout,
        } => {
            out.push(*key_layout);
            out.push(*val_layout);
        }
        LayoutKind::StateMachineError { str_layout } => out.push(*str_layout),
        _ => {}
    }
    out
}

const fn load_off_reg_ty(op: Opcode) -> RegTy {
    match op {
        Opcode::LoadBoolOff => RegTy::Bool,
        Opcode::LoadI8Off => RegTy::I8,
        Opcode::LoadI16Off => RegTy::I16,
        Opcode::LoadI32Off => RegTy::I32,
        Opcode::LoadI64Off => RegTy::I64,
        Opcode::LoadU8Off => RegTy::U8,
        Opcode::LoadU16Off => RegTy::U16,
        Opcode::LoadU32Off => RegTy::U32,
        Opcode::LoadU64Off => RegTy::U64,
        Opcode::LoadI128Off => RegTy::I128Lo,
        Opcode::LoadStrOff => RegTy::Str,
        _ => RegTy::Void,
    }
}

const fn store_off_reg_ty(op: Opcode) -> RegTy {
    match op {
        Opcode::StoreBoolOff => RegTy::Bool,
        Opcode::StoreI8Off => RegTy::I8,
        Opcode::StoreI16Off => RegTy::I16,
        Opcode::StoreI32Off => RegTy::I32,
        Opcode::StoreI64Off => RegTy::I64,
        Opcode::StoreU8Off => RegTy::U8,
        Opcode::StoreU16Off => RegTy::U16,
        Opcode::StoreU32Off => RegTy::U32,
        Opcode::StoreU64Off => RegTy::U64,
        Opcode::StoreI128Off => RegTy::I128Lo,
        Opcode::StoreStrOff => RegTy::Str,
        _ => RegTy::Void,
    }
}

#[derive(Clone, PartialEq, Eq)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn zeros(words: usize) -> Self {
        Self {
            words: vec![0u64; words],
        }
    }

    fn all_ones(bits: usize, words: usize) -> Self {
        let mut w = vec![u64::MAX; words];
        let rem = bits % 64;
        if rem != 0 && !w.is_empty() {
            let last = w.len() - 1;
            w[last] = (1u64 << rem) - 1;
        }
        Self { words: w }
    }

    fn get(&self, idx: usize) -> bool {
        (self.words[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    fn set(&mut self, idx: usize) {
        self.words[idx / 64] |= 1u64 << (idx % 64);
    }

    fn clear(&mut self, idx: usize) {
        self.words[idx / 64] &= !(1u64 << (idx % 64));
    }

    fn union_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a |= b;
        }
    }

    fn intersect_assign(&mut self, other: &Self) {
        for (a, &b) in self.words.iter_mut().zip(&other.words) {
            *a &= b;
        }
    }

    fn union_with(&self, other: &Self) -> Self {
        let words = self
            .words
            .iter()
            .zip(&other.words)
            .map(|(&a, &b)| a | b)
            .collect();
        Self { words }
    }
}
