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

use crate::ast::ModuleKind;
use crate::checker_scope::is_forbidden_hotfix_effect_name;
use crate::diag::{Diagnostic, Span};
use crate::jbc::{
    code_to_int_width, dec_br, dec_call, dec_op_raw, dec_ptr_off, dec_ptr_var, dec_ri, dec_rrr,
    decode_jbc, fn_flags, jbc_flags, jbc_limits, ArithOp, CmpCond, IntMethodOp, JbcFunc, JbcModule,
    Opcode, RegTy, TrapKind, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use crate::layout::{
    compute_cold_schema_hash, compute_cold_table_hash, layout_flags, recompute_layout_metrics,
    ColdSchemaRole, LayoutId, LayoutKind,
};
use crate::types::IntWidth;
use std::collections::{HashMap, HashSet, VecDeque};

/// 经 6 阶段 Fail-Closed 校验器签发的不可伪造字节码令牌（`Vm::new` 唯一合法入口）。
#[derive(Clone, Debug)]
pub struct VerifiedModule {
    module: JbcModule,
}

impl VerifiedModule {
    /// 只读访问已通过全部校验的底层 `.jbc` 模块。
    pub fn module(&self) -> &JbcModule {
        &self.module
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
    };
    v.run_all();
    if v.diags.is_empty() {
        Ok(VerifiedModule { module })
    } else {
        Err(v.diags)
    }
}

struct Verifier<'a> {
    file: &'a str,
    m: &'a JbcModule,
    diags: Vec<Diagnostic>,
    cold_state_layout_ids: HashSet<LayoutId>,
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
        if self.m.format_major != JBC_FORMAT_MAJOR || self.m.format_minor != JBC_FORMAT_MINOR {
            self.err(
                "E_JBC_UNSUPPORTED_VERSION",
                "E_JBC_UNSUPPORTED_VERSION.msg",
                &[
                    ("major", self.m.format_major.to_string()),
                    ("minor", self.m.format_minor.to_string()),
                ],
            );
        }
        if (self.m.flags & !jbc_flags::ALL_KNOWN) != 0 {
            self.err(
                "E_JBC_TRUNCATED",
                "E_JBC_TRUNCATED.msg",
                &[("detail", format!("保留标志位非零 0x{:08x}", self.m.flags))],
            );
        }
        if self.m.string_pool.is_empty() || !self.m.string_pool[0].is_empty() {
            self.err(
                "E_JBC_INVALID_UTF8",
                "E_JBC_INVALID_UTF8.msg",
                &[("detail", "StringPool 必须非空且 pool[0] == \"\"".to_string())],
            );
        }
        let total_str_bytes: usize = self.m.string_pool.iter().map(String::len).sum();
        if total_str_bytes > jbc_limits::MAX_STRING_POOL_BYTES {
            self.err(
                "E_JBC_LIMIT_EXCEEDED",
                "E_JBC_LIMIT_EXCEEDED.msg",
                &[("detail", format!("StringPool 字节 {total_str_bytes} 超限"))],
            );
        }
        if self.m.const64.len() > jbc_limits::MAX_CONST_COUNT
            || self.m.const128.len() > jbc_limits::MAX_CONST_COUNT
            || self.m.layouts.len() > jbc_limits::MAX_LAYOUT_COUNT
            || self.m.functions.len() > jbc_limits::MAX_FN_COUNT
            || self.m.effects.len() > jbc_limits::MAX_EFFECT_COUNT
        {
            self.err(
                "E_JBC_LIMIT_EXCEEDED",
                "E_JBC_LIMIT_EXCEEDED.msg",
                &[("detail", "段表条目数超出安全配额上限".to_string())],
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
                    &[("detail", format!("L{lid} 含未知标志位 0x{:04x}", l.flags))],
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
                                    "L{lid}({}) 声明 ({},{},0x{:x}) 与重算 ({exp_sz},{exp_al},0x{exp_fl:x}) 不符",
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
            if let LayoutKind::StateMachine { step_fn_id, .. } = l.kind {
                if step_fn_id != u32::MAX {
                    match self.m.functions.get(step_fn_id as usize) {
                        Some(f) if (f.fn_flags & fn_flags::IS_SM_STEP) != 0 => {}
                        _ => self.err(
                            "E_JBC_INVALID_LAYOUT",
                            "E_JBC_INVALID_LAYOUT.msg",
                            &[(
                                "detail",
                                format!("L{lid} step_fn_id={step_fn_id} 无效或未置位 IS_SM_STEP"),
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
                    &[("detail", format!("冷态表重复条目 '{}' ({:?})", cs.canonical_name, cs.role))],
                );
                continue;
            }
            if is_hotfix_pack && cs.role != ColdSchemaRole::RequiredByHotfix {
                self.err(
                    "E_JBC_HOTFIX_VIOLATION",
                    "E_JBC_HOTFIX_VIOLATION.msg",
                    &[("detail", format!("HOTFIX_PACK 不得声明 DefinedColdState '{}'", cs.canonical_name))],
                );
            }
            let Some(l) = self.m.layouts.get(cs.layout_id as usize) else {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("冷态条目 '{}' 引用越界布局 L{}", cs.canonical_name, cs.layout_id))],
                );
                continue;
            };
            if !matches!(l.kind, LayoutKind::StateBlock { .. }) {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("冷态条目 '{}' 指向非 StateBlock 布局 L{}", cs.canonical_name, cs.layout_id))],
                );
                continue;
            }
            if (l.flags & layout_flags::CONTAINS_STR) != 0 {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("冷态块 '{}' 含非零堆类型 Str", cs.canonical_name))],
                );
                continue;
            }
            if l.canonical_name != cs.canonical_name || l.size != cs.size || l.align != cs.align {
                self.err(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    &[("detail", format!("冷态条目 '{}' 尺寸/对齐/名称与布局表不符", cs.canonical_name))],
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
                    &[("detail", format!("冷态条目 '{}' 的 schema_hash 与重算值不符", cs.canonical_name))],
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
                        &[("detail", format!("冷态布局 L{idx}('{}') 包含 Str", l.canonical_name))],
                    );
                }
                if !covered_state_lids.contains(&(idx as LayoutId)) {
                    self.err(
                        "E_JBC_COLD_SCHEMA_INVALID",
                        "E_JBC_COLD_SCHEMA_INVALID.msg",
                        &[("detail", format!("StateBlock L{idx}('{}') 未登记至 ColdSchemaTable", l.canonical_name))],
                    );
                }
            }
        }

        let recomputed_table_hash = compute_cold_table_hash(&self.m.cold_schemas);
        if recomputed_table_hash != self.m.cold_schema_hash {
            self.err(
                "E_JBC_COLD_SCHEMA_INVALID",
                "E_JBC_COLD_SCHEMA_INVALID.msg",
                &[("detail", "文件头 cold_schema_hash 与 ColdSchemaTable 重算摘要不符".to_string())],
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
                    &[("detail", format!("L{cur} 引用越界子布局 L{child}"))],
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
                            "效应 E{ei}('{}') 的 is_forbidden_hotfix 标志被篡改（应为 {expected_forbidden}）",
                            eff.canonical_id
                        ),
                    )],
                );
            }
            for m in &eff.methods {
                if !self.is_valid_reg_ty(m.ret_reg_ty) || m.ret_reg_ty == RegTy::I128Hi {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("效应方法 '{}.{}' 返回类型非法", eff.canonical_id, m.name))],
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
                        &[("detail", format!("效应方法 '{}.{}' sret 签名非法", eff.canonical_id, m.name))],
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
                    &[("detail", format!("EffectCallSite[{si}] 引用无效效应/方法"))],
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
                        format!("entry_fn_id={} 无效或签名非 () -> I64", self.m.entry_fn_id),
                    )],
                ),
            }
        } else if self.m.entry_fn_id != u32::MAX {
            self.err(
                "E_JBC_INVALID_FN",
                "E_JBC_INVALID_FN.msg",
                &[("detail", "未置位 HAS_MAIN 时 entry_fn_id 必须为 u32::MAX".to_string())],
            );
        }

        // 3. 逐函数签名、frame_slots 非重叠校验、reads_states 与 Hotfix 防火墙
        let is_hotfix_pack = (self.m.flags & jbc_flags::HOTFIX_PACK) != 0;
        for (fi, f) in self.m.functions.iter().enumerate() {
            if (f.fn_flags & !fn_flags::ALL_KNOWN) != 0 {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}('{}') 含未知 fn_flags", f.name))],
                );
            }
            if f.reg_types.len() > jbc_limits::MAX_REGS_PER_FN {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}('{}') 寄存器数超限", f.name))],
                );
                continue;
            }
            if (f.frame_mem_bytes as usize) > jbc_limits::MAX_FRAME_MEM_BYTES {
                self.err(
                    "E_JBC_LIMIT_EXCEEDED",
                    "E_JBC_LIMIT_EXCEEDED.msg",
                    &[("detail", format!("F{fi}('{}') 帧内存超限", f.name))],
                );
                continue;
            }
            if (f.param_reg_slots as usize) > f.reg_types.len() {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}('{}') param_reg_slots 超出 reg_types", f.name))],
                );
                continue;
            }
            if !self.is_valid_reg_ty(f.ret_reg_ty) || f.ret_reg_ty == RegTy::I128Hi {
                self.err(
                    "E_JBC_INVALID_FN",
                    "E_JBC_INVALID_FN.msg",
                    &[("detail", format!("F{fi}('{}') 返回寄存器类型非法", f.name))],
                );
            }
            for (ri, &rt) in f.reg_types.iter().enumerate() {
                if !self.is_valid_reg_ty(rt) {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("F{fi}('{}') r{ri} 类型非法", f.name))],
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
                    &[("detail", format!("F{fi}('{}') sret 签名不一致", f.name))],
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
                        format!("frame_slots[{si}] 引用无效布局 L{}", sl.layout_id),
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
                        format!("frame_slots[{si}] 偏移 {off} 与前槽重叠加叠或未按 {align} 对齐"),
                    );
                    continue;
                }
                let Some(end) = off.checked_add(l.size as u64) else {
                    self.err_inst("E_JBC_OFFSET_OOB", &f.name, 0, "frame_slot 偏移加法溢出");
                    continue;
                };
                if end > f.frame_mem_bytes as u64 {
                    self.err_inst(
                        "E_JBC_OFFSET_OOB",
                        &f.name,
                        0,
                        format!("frame_slots[{si}] 末尾 {end} 越出 frame_mem_bytes={}", f.frame_mem_bytes),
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
                        &[("detail", format!("F{fi}('{}') 引用无效效应 E{eid}", f.name))],
                    );
                }
            }
            let reads_set: HashSet<LayoutId> = f.reads_states.iter().copied().collect();
            for &rid in &f.reads_states {
                if !self.cold_state_layout_ids.contains(&rid) {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("F{fi}('{}') reads_states 含非冷态表布局 L{rid}", f.name))],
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
                                format!("F{fi}('{}') 形参 StateView(L{lid}) 未登记在 reads_states 中", f.name),
                            )],
                        );
                    }
                }
            }

            // Hotfix 防火墙（闭环 C-03 & R3-M01：100% 严禁 CONTAINS_STATE_OR_SM MutPtr/frame_slots/sret）
            if is_hotfix_pack && f.module_kind != ModuleKind::Hotfix {
                self.err(
                    "E_JBC_HOTFIX_VIOLATION",
                    "E_JBC_HOTFIX_VIOLATION.msg",
                    &[("detail", format!("HOTFIX_PACK 含非热更函数 '{}'", f.name))],
                );
            }
            if f.module_kind == ModuleKind::Hotfix {
                if (f.fn_flags & fn_flags::IS_SM_STEP) != 0 {
                    self.err(
                        "E_JBC_HOTFIX_VIOLATION",
                        "E_JBC_HOTFIX_VIOLATION.msg",
                        &[("detail", format!("Hotfix 函数 '{}' 不可为状态机 step", f.name))],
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
                                format!("Hotfix 函数 '{}' 声明了高危效应 '{}'", f.name, self.m.effects[eid as usize].canonical_id),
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
                        &[("detail", format!("Hotfix 函数 '{}' sret 含冷态或状态机", f.name))],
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
                                format!("Hotfix 函数 '{}' frame_slots[{si}] 禁止声明含冷态/状态机槽", f.name),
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
                                    format!("Hotfix 函数 '{}' r{ri} 禁止持有冷态/状态机 MutPtr(L{lid})", f.name),
                                )],
                            );
                        }
                    }
                }
            }
        }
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
            _ => true,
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
                            &[("detail", format!("'{owner}' 形参位置 {i} 的 I128Lo 缺少相邻 I128Hi"))],
                        );
                    }
                    i += 2;
                }
                RegTy::I128Hi => {
                    self.err(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        &[("detail", format!("'{owner}' 形参位置 {i} 出现孤立 I128Hi"))],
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
        let caller_effs: HashSet<u16> = f.required_effects.iter().copied().collect();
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
                    format!("未知操作码 0x{:02x}", dec_op_raw(ins)),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Nop 未用位必须为 0");
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::Mov => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Mov 未用位非零");
                    } else if let (Some(dt), Some(at)) = (
                        self.reg_ty(f, dst, pc),
                        self.reg_ty(f, a, pc),
                    ) {
                        if dt != at || matches!(dt, RegTy::I128Lo | RegTy::I128Hi) || dt.ptr_layout().is_some() {
                            self.err_inst(
                                "E_JBC_TYPE_MISMATCH",
                                &fname,
                                pc,
                                format!("Mov 仅支持同类型标量/Str/Slice/OptSlice（实际 {at:?} -> {dt:?}）"),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "MovI128 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstBool 立即数 {imm} 超出 0/1"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstI32Sign aux 须为 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        let v = (imm as i32) as i128;
                        let ok = match dt {
                            RegTy::I8 => (i8::MIN as i128..=i8::MAX as i128).contains(&v),
                            RegTy::I16 => (i16::MIN as i128..=i16::MAX as i128).contains(&v),
                            RegTy::I32 | RegTy::I64 => true,
                            _ => {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ConstI32Sign 目标非有符号整数 {dt:?}"));
                                true
                            }
                        };
                        if !ok {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstI32Sign 值 {v} 超出 {dt:?} 值域"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ConstU32Zero => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstU32Zero aux 须为 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        let ok = match dt {
                            RegTy::U8 => imm <= u8::MAX as u32,
                            RegTy::U16 => imm <= u16::MAX as u32,
                            RegTy::U32 | RegTy::U64 => true,
                            _ => {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ConstU32Zero 目标非无符号整数 {dt:?}"));
                                true
                            }
                        };
                        if !ok {
                            self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("ConstU32Zero 值 {imm} 超出 {dt:?} 值域"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::Const64 => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Const64 aux 须为 0");
                    } else {
                        if (imm as usize) >= self.m.const64.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("const64 索引 {imm} 越界"));
                        }
                        if let Some(dt) = self.reg_ty(f, dst, pc) {
                            if !matches!(dt, RegTy::I64 | RegTy::U64) {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("Const64 仅允许写 I64/U64，实际 {dt:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstI128 aux 须为 0");
                    } else {
                        if (imm as usize) >= self.m.const128.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("const128 索引 {imm} 越界"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ConstStr aux 须为 0");
                    } else {
                        if (imm as usize) >= self.m.string_pool.len() {
                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("string_pool 索引 {imm} 越界"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AsConstPtr 未用位非零");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at.ptr_layout()) {
                            (RegTy::ConstPtr(dl), Some(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AsConstPtr 类型不匹配 {at:?} -> {dt:?}")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::AsStateView => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AsStateView 未用位非零");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at.ptr_layout()) {
                            (RegTy::StateView(dl), Some(al))
                                if dl == al && self.cold_state_layout_ids.contains(&dl) =>
                            {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AsStateView 目标须为已登记 StateBlock 视图 {at:?} -> {dt:?}")),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux={aux} 仅允许 0/1"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "NegI64 aux/b 非法");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux 须为 0"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux 须为 0"));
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
                    if aux > crate::types::MAX_FIXED_SCALE || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("FixedFromInt scale={aux} 或 b 非法"));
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntBinNarrow aux=0x{aux:02x} 非法")),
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntNegNarrow aux/b 非法"),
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntMethod aux=0x{aux:02x} 非法")),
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntCheckedBin aux=0x{aux:02x} 非法")),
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntCheckedAbs aux/b 非法"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128Bin => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if ArithOp::from_u8(aux).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("I128Bin aux={aux} 非法"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128Neg aux/b 非法");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("I128Cmp aux={aux} 非法"));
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128Method aux/b 非法"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::I128CheckedBin => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if !matches!(ArithOp::from_u8(aux), Some(op) if op != ArithOp::Rem) {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128CheckedBin aux 非法");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "I128CheckedAbs aux/b 非法");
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("IntWiden aux=0x{aux:02x} 非无损或 b!=0")),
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "IntTryNarrow aux/b 非法"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }

                // 布尔、比较与结构相等
                Opcode::NotBool => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "NotBool aux/b 非法");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "CmpBool aux 须为 0/1");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux={aux} 非法"));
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
                        _ => self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "CmpNarrow aux 非法"),
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StrEq => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux > 1 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StrEq aux 须为 0/1");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux 须为 0/1"));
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
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 操作数类型不匹配 {at:?}, {bt:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "AggEq aux 须为 0/1");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let (Some(at), Some(bt)) = (self.reg_ty(f, a, pc), self.reg_ty(f, b, pc)) {
                            match (at.ptr_layout(), bt.ptr_layout()) {
                                (Some(l1), Some(l2)) if l1 == l2 => {
                                    read_handles.push(a);
                                    read_handles.push(b);
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("AggEq 需同布局指针 {at:?}, {bt:?}")),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Jmp aux/dst 须为 0");
                    } else if let Some(tgt) = self.resolve_jump(pc, imm as i32, code_len, &fname) {
                        succs.push(tgt);
                    }
                }
                Opcode::BrIfTrue | Opcode::BrIfFalse => {
                    let (rel24, a, b) = dec_br(ins);
                    if b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} b 须为 0"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "JumpTable aux 须为 0");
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
                                            format!("JumpTable[{jt_idx}][{ti}] 目标 {tpc} 越界"),
                                        );
                                    } else {
                                        succs.push(tpc as usize);
                                    }
                                }
                            }
                            None => self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("JumpTable 索引 {jt_idx} 越界")),
                        }
                    }
                }

                // 栈槽、积类型内存与叶值读写
                Opcode::FrameSlotPtr => {
                    let (aux, dst, slot_idx) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FrameSlotPtr aux 须为 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        match (dt, f.frame_slots.get(slot_idx as usize)) {
                            (RegTy::MutPtr(dl), Some(sl)) if dl == sl.layout_id => {
                                def_handles.push(dst);
                            }
                            (_, None) => self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("frame_slots 索引 {slot_idx} 越界")),
                            (dt, Some(sl)) => self.err_inst(
                                "E_JBC_TYPE_MISMATCH",
                                &fname,
                                pc,
                                format!("FrameSlotPtr 目标 {dt:?} 与槽布局 L{} 不符", sl.layout_id),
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
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "FieldMutPtr 禁止以只读指针或 StateView 为基址");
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
                                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 偏移 {off24} 字段布局与 L{dl} 不符"));
                                        } else {
                                            self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("{op:?} 偏移 {off24} 未命中 '{}' 任何声明字段", lay.canonical_name));
                                        }
                                    } else {
                                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 仅限积类型 Struct/StateBlock（实际 '{}'）", lay.canonical_name));
                                    }
                                }
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 指针类型不匹配 {bt:?} -> {dt:?}")),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "LoadVal aux/b 非法");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match at.ptr_layout().and_then(|lid| RegTy::from_leaf_layout_kind(&self.m.layouts[lid as usize].kind)) {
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
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("LoadVal 需指向匹配叶类型 {at:?} -> {dt:?}")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::StoreVal => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "StoreVal aux/b 非法");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "StoreVal 禁止写入只读指针或 StateView");
                        } else if let RegTy::MutPtr(lid) = dt {
                            match RegTy::from_leaf_layout_kind(&self.m.layouts[lid as usize].kind) {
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
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("StoreVal 叶类型不匹配 {at:?} -> {dt:?}")),
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("StoreVal 目标须为 MutPtr，实际 {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ZeroMem => {
                    let (aux, dst, size) = dec_ri(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ZeroMem aux 须为 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "ZeroMem 禁止写入只读指针或 StateView");
                        } else if let RegTy::MutPtr(lid) = dt {
                            let lay = &self.m.layouts[lid as usize];
                            if matches!(lay.kind, LayoutKind::StateMachine { .. }) {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "ZeroMem 禁止直接清零 StateMachine");
                            } else if size != lay.size {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("ZeroMem size={size} 与布局 L{lid} 尺寸 {} 不符", lay.size));
                            } else {
                                read_handles.push(dst);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ZeroMem 目标须为 MutPtr，实际 {dt:?}"));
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
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "CopyBytes 目标禁止为只读指针或 StateView");
                        } else if let (RegTy::MutPtr(dl), Some(sl)) = (dt, st.ptr_layout()) {
                            if dl != sl {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("CopyBytes 布局不匹配 L{sl} -> L{dl}"));
                            } else if len24 != self.m.layouts[dl as usize].size {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("CopyBytes 长度 {len24} 与布局尺寸 {} 不符", self.m.layouts[dl as usize].size));
                            } else {
                                read_handles.push(dst);
                                read_handles.push(src);
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("CopyBytes 操作数非指针 {st:?} -> {dt:?}"));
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
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 基址非指针 {bt:?}"));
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
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, format!("{op:?} 禁止写入只读指针或 StateView"));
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
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 基址须为 MutPtr，实际 {bt:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "ReadTag aux/b 非法");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if at.ptr_layout().is_some_and(|l| self.m.layouts[l as usize].is_sum()) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ReadTag 需指向和类型，实际 {at:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "InitVariant aux 须为 0");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "InitVariant 禁止写入只读指针或 StateView");
                        } else if let RegTy::MutPtr(lid) = dt {
                            let lay = &self.m.layouts[lid as usize];
                            if is_hotfix && lay.contains_state_or_sm() {
                                self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, "Hotfix 禁止 InitVariant 冷态/状态机");
                            } else if let Some(vcount) = lay.sum_variant_count() {
                                if (var_idx as usize) >= vcount {
                                    self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("InitVariant var_idx={var_idx} 越界（共 {vcount} 变体）"));
                                } else {
                                    // StateMachine 除专属 step_fn_id 外仅允许构造 variants[0] 初态（闭环 R2-m01）
                                    if let LayoutKind::StateMachine { step_fn_id, .. } = lay.kind {
                                        if (fi as u32) != step_fn_id && var_idx != 0 {
                                            self.err_inst(
                                                "E_JBC_TYPE_MISMATCH",
                                                &fname,
                                                pc,
                                                format!("非 step 函数禁止构造状态机非初态 var_idx={var_idx}"),
                                            );
                                        }
                                    }
                                    read_handles.push(dst);
                                }
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("InitVariant 目标 L{lid} 非和类型"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("InitVariant 目标须为 MutPtr，实际 {dt:?}"));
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
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "VariantStoreField 禁止写入只读指针或 StateView");
                        } else if let RegTy::MutPtr(sum_lid) = bt {
                            let sum_lay = &self.m.layouts[sum_lid as usize];
                            if is_hotfix && sum_lay.contains_state_or_sm() {
                                self.err_inst("E_JBC_HOTFIX_VIOLATION", &fname, pc, "Hotfix 禁止 VariantStoreField 冷态/状态机");
                            } else if let Some((_, fld_lid)) = sum_lay.sum_variant_field(var12 as usize, fld12 as usize) {
                                let fld_lay = &self.m.layouts[fld_lid as usize];
                                if let Some(leaf_rt) = RegTy::from_leaf_layout_kind(&fld_lay.kind) {
                                    if leaf_rt == RegTy::I128Lo {
                                        self.check_i128_pair(f, src_reg, pc);
                                    } else {
                                        self.expect_reg_ty(f, src_reg, leaf_rt, pc);
                                    }
                                    read_handles.push(base);
                                    if leaf_rt == RegTy::Str {
                                        read_handles.push(src_reg);
                                    }
                                } else if st.ptr_layout() == Some(fld_lid) {
                                    read_handles.push(base);
                                    read_handles.push(src_reg);
                                } else {
                                    self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantStoreField 聚合源须为 Ptr(L{fld_lid})，实际 {st:?}"));
                                }
                            } else {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("VariantStoreField (var={var12}, fld={fld12}) 越界"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantStoreField 基址须为 MutPtr，实际 {bt:?}"));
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
                                if let Some(leaf_rt) = RegTy::from_leaf_layout_kind(&fld_lay.kind) {
                                    if leaf_rt == RegTy::I128Lo {
                                        self.check_i128_pair(f, dst, pc);
                                    } else {
                                        self.expect_reg_ty(f, dst, leaf_rt, pc);
                                    }
                                    read_handles.push(base);
                                    if leaf_rt == RegTy::Str {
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
                                        format!("VariantLoadField 目标不合法 {dt:?}（字段 L{fld_lid}）"),
                                    );
                                }
                            } else {
                                self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("VariantLoadField (var={var12}, fld={fld12}) 越界"));
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("VariantLoadField 基址非指针 {bt:?}"));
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
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("ArrayAsSlice 类型或长度不匹配 {bt:?} -> {dt:?} (len={len24})")),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::ElemMutPtr | Opcode::ElemConstPtr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("{op:?} aux 须为 0"));
                    } else {
                        self.expect_reg_ty(f, b, RegTy::U64, pc);
                        if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                            if op == Opcode::ElemMutPtr && (at.is_readonly_ptr() || matches!(at, RegTy::Slice(_))) {
                                self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "ElemMutPtr 禁止从只读指针/Slice 派生可变元素指针");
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
                                    self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("{op:?} 类型不匹配 {at:?} -> {dt:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "SliceLen aux/b 非法");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::U64, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if matches!(at, RegTy::Slice(_)) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("SliceLen 需 Slice，实际 {at:?}"));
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "SliceSub aux 须为 0");
                    } else {
                        // 验证相邻 (b, b+1) == (U64, U64)
                        if (b as usize) + 1 >= num_regs {
                            self.err_inst("E_JBC_REG_OOB", &fname, pc, format!("SliceSub 范围对 (r{b}, r{}) 越界", (b as usize) + 1));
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
                                _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("SliceSub 类型不匹配 {at:?} -> {dt:?}")),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceNone 未用位非零");
                    } else if let Some(dt) = self.reg_ty(f, dst, pc) {
                        if matches!(dt, RegTy::OptSlice(_)) {
                            def_handles.push(dst);
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("OptSliceNone 目标非 OptSlice {dt:?}"));
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceSome => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceSome 未用位非零");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at) {
                            (RegTy::OptSlice(dl), RegTy::Slice(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceSome 类型不匹配"),
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::OptSliceIsSome => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceIsSome 未用位非零");
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            if matches!(at, RegTy::OptSlice(_)) {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceIsSome 需 OptSlice");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "OptSliceUnwrap 未用位非零");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        match (dt, at) {
                            (RegTy::Slice(dl), RegTy::OptSlice(al)) if dl == al => {
                                read_handles.push(a);
                                def_handles.push(dst);
                            }
                            _ => self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "OptSliceUnwrap 类型不匹配"),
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrFromStr 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrFromAscii 未用位非零");
                    } else {
                        if let Some(at) = self.reg_ty(f, a, pc) {
                            let ok = matches!(at, RegTy::Slice(el) if matches!(self.m.layouts[el as usize].kind, LayoutKind::Int(IntWidth::U8)));
                            if ok {
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrFromAscii 需 Slice<U8>");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrLen 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrByteAt aux 须为 0");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrToUpper 未用位非零");
                    } else if let (Some(dt), Some(at)) = (self.reg_ty(f, dst, pc), self.reg_ty(f, a, pc)) {
                        if dt.is_readonly_ptr() {
                            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &fname, pc, "FixedStrToUpper 目标不可只读");
                        } else if let (RegTy::MutPtr(dl), Some(al)) = (dt, at.ptr_layout()) {
                            if dl == al && matches!(self.m.layouts[dl as usize].kind, LayoutKind::FixedStr { .. }) {
                                read_handles.push(dst);
                                read_handles.push(a);
                            } else {
                                self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrToUpper 需同容量 FixedStr");
                            }
                        } else {
                            self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "FixedStrToUpper 指针类型错误");
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::FixedStrEqStr => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "FixedStrEqStr aux 须为 0");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufLen 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufGet aux 须为 0");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufLast 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufPushOverwrite aux 须为 0");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufTryPush aux 须为 0");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufPopFront 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufClear 未用位非零");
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
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RingBufElemConstPtr aux 须为 0");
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

                // P6：跨函数调用、效应、返回与陷阱
                Opcode::Call => {
                    let (dst, arg_base, fn_id) = dec_call(ins);
                    let Some(callee) = self.m.functions.get(fn_id as usize) else {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, format!("Call 目标 F{fn_id} 越界"));
                        flows.push(InstFlow {
                            read_handles,
                            def_handles,
                            succs,
                        });
                        continue;
                    };
                    let pslots = callee.param_reg_slots as usize;
                    if (arg_base as usize) + pslots > num_regs {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, "Call 实参窗口越界");
                    } else {
                        for k in 0..pslots {
                            let caller_r = arg_base + k as u16;
                            let ct = f.reg_types[caller_r as usize];
                            let pt = callee.reg_types[k];
                            if ct != pt {
                                self.err_inst(
                                    "E_JBC_CALL_MISMATCH",
                                    &fname,
                                    pc,
                                    format!("Call 实参 #{k} 类型不符（期望 {pt:?}，实际 {ct:?}）"),
                                );
                            } else if ct.is_handle() {
                                read_handles.push(caller_r);
                            }
                        }
                    }
                    // 返回值 dst 校验（闭环 M-01.5）
                    self.check_call_dst(f, dst, callee.ret_reg_ty, pc, &mut def_handles);
                    // 效应包含校验
                    for &req_eff in &callee.required_effects {
                        if !caller_effs.contains(&req_eff) {
                            self.err_inst(
                                "E_JBC_EFFECT_VIOLATION",
                                &fname,
                                pc,
                                format!("调用 '{}' 需要效应 E{req_eff} 但当前函数未声明", callee.name),
                            );
                        }
                    }
                    // reads_states 包含校验（闭环 C-03 盲区 B）
                    for &req_st in &callee.reads_states {
                        if !caller_reads.contains(&req_st) {
                            self.err_inst(
                                "E_JBC_CALL_MISMATCH",
                                &fname,
                                pc,
                                format!("调用 '{}' 需要 reads L{req_st} 但当前函数未声明", callee.name),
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
                        if (callee.fn_flags & fn_flags::IS_SM_STEP) != 0 || returns_state {
                            self.err_inst(
                                "E_JBC_HOTFIX_VIOLATION",
                                &fname,
                                pc,
                                format!("Hotfix 函数禁止调用有状态或 step 函数 '{}'", callee.name),
                            );
                        }
                    }
                    if let Some(n) = fallthrough {
                        succs.push(n);
                    }
                }
                Opcode::EffectCall => {
                    let (dst, arg_base, site_id) = dec_call(ins);
                    let Some(cs) = self.m.effect_call_sites.get(site_id as usize) else {
                        self.err_inst("E_JBC_OFFSET_OOB", &fname, pc, format!("EffectCall 点 {site_id} 越界"));
                        flows.push(InstFlow {
                            read_handles,
                            def_handles,
                            succs,
                        });
                        continue;
                    };
                    if !caller_effs.contains(&cs.eff_id) {
                        self.err_inst(
                            "E_JBC_EFFECT_VIOLATION",
                            &fname,
                            pc,
                            format!("函数未声明效应 E{}", cs.eff_id),
                        );
                    }
                    let method = &self.m.effects[cs.eff_id as usize].methods[cs.method_idx as usize];
                    let pslots = method.param_reg_tys.len();
                    if (arg_base as usize) + pslots > num_regs {
                        self.err_inst("E_JBC_CALL_MISMATCH", &fname, pc, "EffectCall 实参窗口越界");
                    } else {
                        for (k, &pt) in method.param_reg_tys.iter().enumerate() {
                            let caller_r = arg_base + k as u16;
                            let ct = f.reg_types[caller_r as usize];
                            if ct != pt {
                                self.err_inst(
                                    "E_JBC_CALL_MISMATCH",
                                    &fname,
                                    pc,
                                    format!("EffectCall 实参 #{k} 类型不符（期望 {pt:?}，实际 {ct:?}）"),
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
                Opcode::Ret => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "Ret 未用位非零");
                    } else if matches!(f.ret_reg_ty, RegTy::Void | RegTy::I128Lo | RegTy::I128Hi) {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("Ret 与函数返回类型 {:?} 不匹配", f.ret_reg_ty));
                    } else if self.expect_reg_ty(f, a, f.ret_reg_ty, pc) && f.ret_reg_ty.is_handle() {
                        read_handles.push(a);
                    }
                }
                Opcode::RetI128 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    if aux != 0 || dst != 0 || b != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RetI128 未用位非零");
                    } else if f.ret_reg_ty != RegTy::I128Lo {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, "RetI128 与非 I128 返回函数不匹配");
                    } else {
                        self.check_i128_pair(f, a, pc);
                    }
                }
                Opcode::RetVoid => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 || imm != 0 {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, "RetVoid 未用位非零");
                    } else if f.ret_reg_ty != RegTy::Void {
                        self.err_inst("E_JBC_TYPE_MISMATCH", &fname, pc, format!("RetVoid 与非 Void 返回 {:?} 不匹配", f.ret_reg_ty));
                    }
                }
                Opcode::Trap => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || dst != 0 || TrapKind::from_u32(imm).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("Trap 非法参数 aux={aux} dst={dst} kind={imm}"));
                    }
                }
                Opcode::AssertTrue => {
                    let (aux, dst, imm) = dec_ri(ins);
                    if aux != 0 || TrapKind::from_u32(imm).is_none() {
                        self.err_inst("E_JBC_INVALID_OPCODE", &fname, pc, format!("AssertTrue 非法 aux={aux} kind={imm}"));
                    } else {
                        self.expect_reg_ty(f, dst, RegTy::Bool, pc);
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
        // 收集所有非标量句柄寄存器并压缩映射到紧凑位索引 0..handle_cnt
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

        // 2. 自入口块 0 标记可达块（闭环 M-03：过滤 0 前驱不可达块）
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

        // 3. 预计算每块静态 gen 集合（块内所有 def_handles）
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

    // ==================== 辅助核验方法 ====================

    fn reg_ty(&mut self, f: &JbcFunc, r: u16, pc: usize) -> Option<RegTy> {
        match f.reg_types.get(r as usize) {
            Some(&rt) => Some(rt),
            None => {
                self.err_inst("E_JBC_REG_OOB", &f.name, pc, format!("寄存器 r{r} 越界（共 {} 个）", f.reg_types.len()));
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
                    format!("r{r} 期望 {expected:?}，实际 {actual:?}"),
                );
                false
            }
            None => false,
        }
    }

    fn check_i128_pair(&mut self, f: &JbcFunc, lo: u16, pc: usize) -> bool {
        let hi = (lo as usize) + 1;
        if hi >= f.reg_types.len() {
            self.err_inst("E_JBC_REG_OOB", &f.name, pc, format!("I128 寄存器对 (r{lo}, r{hi}) 越界"));
            return false;
        }
        if f.reg_types[lo as usize] != RegTy::I128Lo || f.reg_types[hi] != RegTy::I128Hi {
            self.err_inst(
                "E_JBC_TYPE_MISMATCH",
                &f.name,
                pc,
                format!(
                    "I128 寄存器对 (r{lo}, r{hi}) 实际为 ({:?}, {:?})",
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
            self.err_inst("E_JBC_BAD_JUMP", fname, pc, format!("跳转目标 {tgt} 超出 0..{code_len}"));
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
                format!("{op:?} 仅限积类型 Struct/StateBlock（实际 '{}'）", lay.canonical_name),
            );
            return;
        };
        let Some(fd) = fields.iter().find(|x| x.offset == off24) else {
            self.err_inst(
                "E_JBC_OFFSET_OOB",
                &f.name,
                pc,
                format!("{op:?} 偏移 {off24} 未命中 '{}' 任何字段", lay.canonical_name),
            );
            return;
        };
        let fl_rt = RegTy::from_leaf_layout_kind(&self.m.layouts[fd.layout_id as usize].kind);
        if fl_rt != Some(exp_rt) {
            self.err_inst(
                "E_JBC_TYPE_MISMATCH",
                &f.name,
                pc,
                format!("{op:?} 字段 '{}' 类型为 {fl_rt:?}，与指令期望 {exp_rt:?} 不符", fd.name),
            );
        }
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
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "Option 输出槽禁止为只读指针");
            return false;
        }
        if let RegTy::MutPtr(lid) = dt {
            if let LayoutKind::Option { some_layout, .. } = self.m.layouts[lid as usize].kind {
                if pred(&self.m.layouts[some_layout as usize].kind) {
                    return true;
                }
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{dst} 须为匹配的 MutPtr(Option<T>)，实际 {dt:?}"));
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
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "Option 输出槽禁止为只读指针");
            return false;
        }
        if let RegTy::MutPtr(lid) = dt {
            if let LayoutKind::Option { some_layout, .. } = self.m.layouts[lid as usize].kind {
                if some_layout == elem_lid {
                    return true;
                }
            }
        }
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{dst} 须为 MutPtr(Option<L{elem_lid}>)，实际 {dt:?}"));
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
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{r} 指针布局不匹配，实际 {rt:?}"));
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
            self.err_inst("E_JBC_WRITE_THROUGH_READONLY", &f.name, pc, "RingBuf 可变操作禁止作用于只读指针或 StateView");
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
        self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("r{r} 须指向 RingBuf，实际 {rt:?}"));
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
        if let Some(leaf_rt) = RegTy::from_leaf_layout_kind(&el.kind) {
            if leaf_rt == RegTy::I128Lo {
                self.check_i128_pair(f, val_r, pc);
                false
            } else {
                self.expect_reg_ty(f, val_r, leaf_rt, pc) && leaf_rt.is_handle()
            }
        } else if let Some(vt) = self.reg_ty(f, val_r, pc) {
            if vt.ptr_layout() == Some(elem_lid) {
                true
            } else {
                self.err_inst("E_JBC_TYPE_MISMATCH", &f.name, pc, format!("{op:?} 聚合元素须为 Ptr(L{elem_lid})，实际 {vt:?}"));
                false
            }
        } else {
            false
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
                    self.err_inst("E_JBC_CALL_MISMATCH", &f.name, pc, format!("Void 返回调用要求 dst==0，实际 dst={dst}"));
                }
            }
            RegTy::I128Lo => {
                let hi = (dst as usize) + 1;
                if hi >= f.reg_types.len()
                    || f.reg_types[dst as usize] != RegTy::I128Lo
                    || f.reg_types[hi] != RegTy::I128Hi
                {
                    self.err_inst("E_JBC_CALL_MISMATCH", &f.name, pc, format!("I128 返回调用目标 (r{dst}, r{hi}) 非合法配对"));
                }
            }
            other => {
                if f.reg_types.get(dst as usize) != Some(&other) {
                    self.err_inst(
                        "E_JBC_CALL_MISMATCH",
                        &f.name,
                        pc,
                        format!("调用目标 r{dst} 类型与返回 {other:?} 不符"),
                    );
                } else if other.is_handle() {
                    def_handles.push(dst);
                }
            }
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
        LayoutKind::Array { elem_layout, .. } | LayoutKind::RingBuf { elem_layout, .. } => {
            out.push(*elem_layout);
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
