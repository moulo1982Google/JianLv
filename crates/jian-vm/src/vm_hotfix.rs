//! 简律 (`jian-vm`) Step 4 同源在线热更运行时：双槽原子换表、后台 JIT 预编、RCU 回收与单步 O(1) 回滚。
//!
//! 严格遵循 `docs/design/step-4-hotfix-engine-std-hot-and-l5.md`（Rev.3）§3：
//! - 零 `unsafe`、`#![forbid(unsafe_code)]`；
//! - 两阶段提交：`PreparedHotfix::prepare` 在工作线程完成解包、Ed25519 验签、冷态 Schema 兼容校核、
//!   导出遮蔽/ABI 检查与可选后台 Tier-1 编译，零阻塞业务主线程；
//! - 安全点换表：`Vm::commit_hotfix` 严格校验 `call_depth == 0 && in_flight_coros == 0 && external_inflight == 0`、
//!   单调防回放 `prepared.rev > highest_seen_rev` 与基线模块绑定，清空热堆 `HotHeap` 后原子切表并立即回收退役槽；
//! - 单步回滚：`Vm::rollback_hotfix` 支持单步退回上一健康槽或基线槽，绝不降低 `highest_seen_rev`；
//! - 严格 Tier-1 隔离：热更槽位执行期仅可使用 `hotfix_slot.tier1`，绝不误落入基线 `self.tier1`。

use crate::diag::{Diagnostic, Span};
pub use crate::hotfix_pack::{ExportSigSpec, HotfixAbiPolicy};
use crate::hotfix_pack::{
    check_hotfix_export_abi_and_shadowing, decode_and_verify_hotfix_pack, HotfixPackError,
    HotfixTrustPolicy, HOTFIX_PRIV_PREFIX,
};
use crate::jbc::{fn_flags, jbc_flags};
use crate::jbc_verify::VerifiedModule;
use crate::jit_hook::Tier1Engine;
use crate::layout::{verify_cold_schema_entries, ColdSchemaMismatch, LayoutId};
use crate::vm::{
    build_fast_fns, FastFuncMeta, HostHandler, HostVal, RawRet, Vm, VmArg, VmCore, VmTrap,
    VmTrapError,
};
use crate::vm_coro::{AsyncHost, CoroHandle, CoroSlotOrigin, CoroStep};
use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

/// 预备热更包在离线预检阶段被拒绝的原因。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotfixReject {
    Pack(HotfixPackError),
    ColdSchemaMismatch(ColdSchemaMismatch),
    ShadowsColdFn { fn_name: String },
    AbiIncompatible { detail: String },
    JitCompileFailed(String),
}

impl HotfixReject {
    /// 映射为对应规范双语诊断码。
    pub fn diag_code(&self) -> &'static str {
        match self {
            Self::Pack(e) => e.diag_code(),
            Self::ColdSchemaMismatch(_) => "E_VM_COLD_SCHEMA_MISMATCH",
            Self::ShadowsColdFn { .. } => "E_HOTFIX_SHADOWS_COLD_FN",
            Self::AbiIncompatible { .. } => "E_HOTFIX_ABI_INCOMPATIBLE",
            Self::JitCompileFailed(_) => "E_JIT_COMPILE_FAILED",
        }
    }

    /// 转换为标准结构化 `Diagnostic` 列表。
    pub fn to_diagnostics(&self, file: &str) -> Vec<Diagnostic> {
        let span = Span::new(1, 1, 1);
        match self {
            Self::Pack(e) => e.to_diagnostics(file),
            Self::ColdSchemaMismatch(mm) => vec![Diagnostic::error_key(
                "E_VM_COLD_SCHEMA_MISMATCH",
                "E_VM_COLD_SCHEMA_MISMATCH.msg",
                file,
                span,
            )
            .with_arg("state", mm.state_name.clone())
            .with_arg("expected", mm.expected_hex.clone())
            .with_arg("found", mm.found_hex.clone())],
            Self::ShadowsColdFn { fn_name } => vec![Diagnostic::error_key(
                "E_HOTFIX_SHADOWS_COLD_FN",
                "E_HOTFIX_SHADOWS_COLD_FN.msg",
                file,
                span,
            )
            .with_arg("name", fn_name.clone())],
            Self::AbiIncompatible { detail } => vec![Diagnostic::error_key(
                "E_HOTFIX_ABI_INCOMPATIBLE",
                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                file,
                span,
            )
            .with_arg("detail", detail.clone())],
            Self::JitCompileFailed(detail) => vec![Diagnostic::error_key(
                "E_JIT_COMPILE_FAILED",
                "E_JIT_COMPILE_FAILED.msg",
                file,
                span,
            )
            .with_arg("detail", detail.clone())],
        }
    }
}

impl fmt::Display for HotfixReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pack(e) => write!(f, "{e}"),
            Self::ColdSchemaMismatch(mm) => write!(
                f,
                "E_VM_COLD_SCHEMA_MISMATCH: '{}' expected {}, found {}",
                mm.state_name, mm.expected_hex, mm.found_hex
            ),
            Self::ShadowsColdFn { fn_name } => {
                write!(f, "E_HOTFIX_SHADOWS_COLD_FN: '{fn_name}'")
            }
            Self::AbiIncompatible { detail } => {
                write!(f, "E_HOTFIX_ABI_INCOMPATIBLE: {detail}")
            }
            Self::JitCompileFailed(detail) => {
                write!(f, "E_JIT_COMPILE_FAILED: {detail}")
            }
        }
    }
}

impl std::error::Error for HotfixReject {}

/// 安全点热更提交或回滚失败错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotfixCommitError {
    DrainPending {
        in_flight_coros: usize,
        external_inflight: usize,
    },
    VersionDowngrade {
        highest_seen: u64,
        found: u64,
    },
    BaseModuleMismatch,
    NoRollbackTarget,
}

impl HotfixCommitError {
    /// 映射为对应规范双语诊断码。
    pub fn diag_code(&self) -> &'static str {
        match self {
            Self::DrainPending { .. } => "E_HOTFIX_DRAIN_PENDING",
            Self::VersionDowngrade { .. } => "E_HOTFIX_VERSION_DOWNGRADE",
            Self::BaseModuleMismatch | Self::NoRollbackTarget => "E_HOTFIX_ABI_INCOMPATIBLE",
        }
    }

    /// 转换为标准结构化 `Diagnostic` 列表。
    pub fn to_diagnostics(&self, file: &str) -> Vec<Diagnostic> {
        let span = Span::new(1, 1, 1);
        match self {
            Self::DrainPending {
                in_flight_coros,
                external_inflight,
            } => vec![Diagnostic::error_key(
                "E_HOTFIX_DRAIN_PENDING",
                "E_HOTFIX_DRAIN_PENDING.msg",
                file,
                span,
            )
            .with_arg(
                "detail",
                format!(
                    "in_flight_coros={in_flight_coros}, external_inflight={external_inflight}"
                ),
            )],
            Self::VersionDowngrade {
                highest_seen,
                found,
            } => vec![Diagnostic::error_key(
                "E_HOTFIX_VERSION_DOWNGRADE",
                "E_HOTFIX_VERSION_DOWNGRADE.msg",
                file,
                span,
            )
            .with_arg("highest", highest_seen.to_string())
            .with_arg("found", found.to_string())],
            Self::BaseModuleMismatch => vec![Diagnostic::error_key(
                "E_HOTFIX_ABI_INCOMPATIBLE",
                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                file,
                span,
            )
            .with_arg("detail", "prepared hotfix base_module_id mismatch")],
            Self::NoRollbackTarget => vec![Diagnostic::error_key(
                "E_HOTFIX_ABI_INCOMPATIBLE",
                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                file,
                span,
            )
            .with_arg("detail", "no previous hotfix or baseline slot to rollback")],
        }
    }
}

impl fmt::Display for HotfixCommitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DrainPending {
                in_flight_coros,
                external_inflight,
            } => write!(
                f,
                "E_HOTFIX_DRAIN_PENDING: in_flight_coros={in_flight_coros}, external_inflight={external_inflight}"
            ),
            Self::VersionDowngrade {
                highest_seen,
                found,
            } => write!(
                f,
                "E_HOTFIX_VERSION_DOWNGRADE: rev {found} <= highest_seen {highest_seen}"
            ),
            Self::BaseModuleMismatch => {
                write!(f, "E_HOTFIX_ABI_INCOMPATIBLE: base_module_id mismatch")
            }
            Self::NoRollbackTarget => {
                write!(f, "E_HOTFIX_ABI_INCOMPATIBLE: no rollback target available")
            }
        }
    }
}

impl std::error::Error for HotfixCommitError {}

/// 热更安全点原子切表结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotfixCommitInfo {
    pub rev: u64,
    pub prev_rev: u64,
    pub epoch: u64,
    pub swap_time_us: u64,
    pub reclaimed_slots: usize,
}

/// 热更单步 O(1) 回滚结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotfixRollbackInfo {
    pub rolled_back_from_rev: u64,
    pub active_rev: u64,
    pub epoch: u64,
    pub rollback_time_us: u64,
    pub reclaimed_slots: usize,
}

/// 后台 Tier-1 预编译回调签名类型别名。
pub type Tier1PrecompileFn = fn(&VerifiedModule) -> Result<Box<dyn Tier1Engine>, String>;

/// 已通过后台预检与可选 Tier-1 编译、等待主线程安全点换表的热更制品。
pub struct PreparedHotfix {
    pub rev: u64,
    pub target_app_id: String,
    pub jbc_sha256: [u8; 32],
    pub base_module_id: u64,
    pub verified: VerifiedModule,
    pub tier1: Option<Box<dyn Tier1Engine>>,
}

impl PreparedHotfix {
    /// 在业务主线程外执行解包、验签、冷态 Schema 兼容校核、导出遮蔽/ABI 校核与可选 Tier-1 编译。
    pub fn prepare(
        jhf_bytes: &[u8],
        trust_policy: &HotfixTrustPolicy,
        expected_app_id: Option<&str>,
        base_module: &VerifiedModule,
        abi_policy: &HotfixAbiPolicy,
        precompile_tier1: Option<Tier1PrecompileFn>,
    ) -> Result<Self, HotfixReject> {
        let decoded =
            decode_and_verify_hotfix_pack("<hotfix.jhf>", jhf_bytes, trust_policy, expected_app_id)
                .map_err(HotfixReject::Pack)?;

        verify_cold_schema_entries(
            &base_module.module().cold_schemas,
            &decoded.verified.module().cold_schemas,
        )
        .map_err(HotfixReject::ColdSchemaMismatch)?;

        match check_hotfix_export_abi_and_shadowing(base_module, &decoded.verified, abi_policy) {
            Ok(()) => {}
            Err(HotfixPackError::ShadowsColdFn(fn_name)) => {
                return Err(HotfixReject::ShadowsColdFn { fn_name });
            }
            Err(HotfixPackError::AbiIncompatible(detail)) => {
                return Err(HotfixReject::AbiIncompatible { detail });
            }
            Err(other) => return Err(HotfixReject::Pack(other)),
        }

        let tier1 = match precompile_tier1 {
            Some(compile_fn) => {
                let engine = compile_fn(&decoded.verified).map_err(HotfixReject::JitCompileFailed)?;
                Some(engine)
            }
            None => None,
        };

        Ok(Self {
            rev: decoded.header.hotfix_rev,
            target_app_id: decoded.header.target_app_id,
            jbc_sha256: decoded.jbc_sha256,
            base_module_id: base_module.module_id(),
            verified: decoded.verified,
            tier1,
        })
    }
}

/// 当前挂载于 `Vm` 的激活热更执行槽。
pub struct ActiveHotfixSlot {
    pub rev: u64,
    pub target_app_id: String,
    pub jbc_sha256: [u8; 32],
    pub module: VerifiedModule,
    pub(crate) fast_fns: Vec<FastFuncMeta>,
    pub(crate) cold_schema_by_layout: HashMap<LayoutId, (String, [u8; 32])>,
    pub(crate) strings: Vec<String>,
    pub(crate) const_string_count: usize,
    pub(crate) dynamic_str_bytes: usize,
    pub tier1: Option<Box<dyn Tier1Engine>>,
    pub(crate) hot_counters: Vec<u64>,
    pub fn_name_index: HashMap<String, usize>,
}

impl ActiveHotfixSlot {
    fn from_prepared(prepared: PreparedHotfix) -> Self {
        let m = prepared.verified.module();
        let fast_fns = build_fast_fns(m);
        let mut cold_schema_by_layout = HashMap::with_capacity(m.cold_schemas.len());
        for cs in &m.cold_schemas {
            cold_schema_by_layout.insert(cs.layout_id, (cs.canonical_name.clone(), cs.schema_hash));
        }
        let strings = m.string_pool.clone();
        let const_string_count = strings.len();
        let fn_cnt = m.functions.len();
        let hot_counters = if fn_cnt > 0 {
            vec![0u64; fn_cnt]
        } else {
            Vec::new()
        };
        let mut fn_name_index = HashMap::new();
        for (idx, f) in m.functions.iter().enumerate() {
            if !f.name.starts_with(HOTFIX_PRIV_PREFIX) {
                fn_name_index.insert(f.name.clone(), idx);
            }
        }
        Self {
            rev: prepared.rev,
            target_app_id: prepared.target_app_id,
            jbc_sha256: prepared.jbc_sha256,
            module: prepared.verified,
            fast_fns,
            cold_schema_by_layout,
            strings,
            const_string_count,
            dynamic_str_bytes: 0,
            tier1: prepared.tier1,
            hot_counters,
            fn_name_index,
        }
    }

    #[inline]
    fn has_main(&self) -> bool {
        let m = self.module.module();
        (m.flags & jbc_flags::HAS_MAIN) != 0 && (m.entry_fn_id as usize) < m.functions.len()
    }
}

/// Epoch/RCU 待回收退役热更槽位。
pub struct RetiredHotfixSlot {
    pub epoch: u64,
    pub rev: u64,
    pub slot: ActiveHotfixSlot,
}

/// 挂接于 `Vm` 的双槽热更运行时状态。
#[derive(Default)]
pub(crate) struct VmHotfixState {
    pub(crate) hotfix_slot: Option<ActiveHotfixSlot>,
    pub(crate) prev_hotfix_slot: Option<ActiveHotfixSlot>,
    pub(crate) can_rollback_to_base: bool,
    pub(crate) highest_seen_rev: u64,
    pub(crate) hotfix_epoch: u64,
    pub(crate) retired_slots: Vec<RetiredHotfixSlot>,
}

/// 纯安全 RAII 守卫：在作用域内将 `ActiveHotfixSlot` 与 `VmCore` 上下文原子对调并在退出/展开时自动复原。
struct ActiveHotfixContextGuard<'a> {
    core: &'a mut VmCore,
    slot_dest: &'a mut Option<ActiveHotfixSlot>,
    slot: Option<ActiveHotfixSlot>,
    prev_in_hotfix_slot: bool,
    prev_epoch: u64,
}

impl<'a> ActiveHotfixContextGuard<'a> {
    fn enter(
        core: &'a mut VmCore,
        slot_dest: &'a mut Option<ActiveHotfixSlot>,
        epoch: u64,
    ) -> Self {
        let mut slot = slot_dest
            .take()
            .expect("ActiveHotfixContextGuard requires active hotfix_slot");
        Self::swap_parts(core, &mut slot);
        let prev_in_hotfix_slot = core.in_hotfix_slot;
        let prev_epoch = core.active_hotfix_epoch;
        core.in_hotfix_slot = true;
        core.active_hotfix_epoch = epoch;
        Self {
            core,
            slot_dest,
            slot: Some(slot),
            prev_in_hotfix_slot,
            prev_epoch,
        }
    }

    fn swap_parts(core: &mut VmCore, slot: &mut ActiveHotfixSlot) {
        std::mem::swap(&mut core.module, &mut slot.module);
        std::mem::swap(&mut core.fast_fns, &mut slot.fast_fns);
        std::mem::swap(
            &mut core.cold_schema_by_layout,
            &mut slot.cold_schema_by_layout,
        );
        std::mem::swap(&mut core.strings, &mut slot.strings);
        std::mem::swap(&mut core.const_string_count, &mut slot.const_string_count);
        std::mem::swap(&mut core.dynamic_str_bytes, &mut slot.dynamic_str_bytes);
        std::mem::swap(&mut core.hot_counters, &mut slot.hot_counters);
    }

    fn parts_mut(&mut self) -> (&mut VmCore, Option<&dyn Tier1Engine>) {
        let tier1 = self
            .slot
            .as_ref()
            .and_then(|s| s.tier1.as_deref());
        (self.core, tier1)
    }
}

impl Drop for ActiveHotfixContextGuard<'_> {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            Self::swap_parts(self.core, &mut slot);
            self.core.in_hotfix_slot = self.prev_in_hotfix_slot;
            self.core.active_hotfix_epoch = self.prev_epoch;
            *self.slot_dest = Some(slot);
        }
    }
}

impl Vm {
    /// 安全点提交已预检热更包：校核排空闸门、单调版本防重放与基线绑定，清空热堆并原子换表。
    pub fn commit_hotfix(
        &mut self,
        prepared: PreparedHotfix,
        external_inflight: usize,
    ) -> Result<HotfixCommitInfo, HotfixCommitError> {
        if self.core.call_depth != 0
            || self.core.in_flight_coros != 0
            || external_inflight != 0
        {
            return Err(HotfixCommitError::DrainPending {
                in_flight_coros: self.core.in_flight_coros,
                external_inflight,
            });
        }
        if prepared.rev <= self.hotfix.highest_seen_rev {
            return Err(HotfixCommitError::VersionDowngrade {
                highest_seen: self.hotfix.highest_seen_rev,
                found: prepared.rev,
            });
        }
        if prepared.base_module_id != self.core.module.module_id() {
            return Err(HotfixCommitError::BaseModuleMismatch);
        }

        let start = Instant::now();
        let new_slot = ActiveHotfixSlot::from_prepared(prepared);
        let new_rev = new_slot.rev;
        let prev_rev = self.hotfix.hotfix_slot.as_ref().map_or(0, |s| s.rev);

        // 切表前强制清空 `HotHeap`，杜绝跨版本 `LayoutId` 与常量串混淆
        self.core.hot_heap.clear_all_on_hotfix_swap();

        if let Some(old_prev) = self.hotfix.prev_hotfix_slot.take() {
            self.hotfix.retired_slots.push(RetiredHotfixSlot {
                epoch: self.hotfix.hotfix_epoch.saturating_sub(1),
                rev: old_prev.rev,
                slot: old_prev,
            });
        }
        if let Some(cur) = self.hotfix.hotfix_slot.take() {
            self.hotfix.prev_hotfix_slot = Some(cur);
            self.hotfix.can_rollback_to_base = false;
        } else {
            self.hotfix.prev_hotfix_slot = None;
            self.hotfix.can_rollback_to_base = true;
        }

        self.hotfix.hotfix_slot = Some(new_slot);
        self.hotfix.highest_seen_rev = self.hotfix.highest_seen_rev.max(new_rev);
        self.hotfix.hotfix_epoch = self.hotfix.hotfix_epoch.saturating_add(1);

        let reclaimed_slots = self.reclaim_retired_hotfix_slots();
        let swap_time_us = start.elapsed().as_micros() as u64;

        Ok(HotfixCommitInfo {
            rev: new_rev,
            prev_rev,
            epoch: self.hotfix.hotfix_epoch,
            swap_time_us,
            reclaimed_slots,
        })
    }

    /// 安全点单步 O(1) 回滚至上一健康热更槽或基线槽（绝不降低 `highest_seen_rev`）。
    pub fn rollback_hotfix(
        &mut self,
        external_inflight: usize,
    ) -> Result<HotfixRollbackInfo, HotfixCommitError> {
        if self.core.call_depth != 0
            || self.core.in_flight_coros != 0
            || external_inflight != 0
        {
            return Err(HotfixCommitError::DrainPending {
                in_flight_coros: self.core.in_flight_coros,
                external_inflight,
            });
        }
        if self.hotfix.hotfix_slot.is_none()
            || (self.hotfix.prev_hotfix_slot.is_none() && !self.hotfix.can_rollback_to_base)
        {
            return Err(HotfixCommitError::NoRollbackTarget);
        }

        let start = Instant::now();
        self.core.hot_heap.clear_all_on_hotfix_swap();

        let bad_slot = self.hotfix.hotfix_slot.take().expect("checked above");
        let rolled_back_from_rev = bad_slot.rev;
        let bad_epoch = self.hotfix.hotfix_epoch;
        self.hotfix.retired_slots.push(RetiredHotfixSlot {
            epoch: bad_epoch,
            rev: rolled_back_from_rev,
            slot: bad_slot,
        });

        if let Some(prev) = self.hotfix.prev_hotfix_slot.take() {
            self.hotfix.hotfix_slot = Some(prev);
            self.hotfix.can_rollback_to_base = false;
        } else {
            self.hotfix.hotfix_slot = None;
            self.hotfix.can_rollback_to_base = false;
        }
        self.hotfix.hotfix_epoch = self.hotfix.hotfix_epoch.saturating_add(1);

        let active_rev = self.active_hotfix_rev();
        let reclaimed_slots = self.reclaim_retired_hotfix_slots();
        let rollback_time_us = start.elapsed().as_micros() as u64;

        Ok(HotfixRollbackInfo {
            rolled_back_from_rev,
            active_rev,
            epoch: self.hotfix.hotfix_epoch,
            rollback_time_us,
            reclaimed_slots,
        })
    }

    /// 在静默安全点回收全部已退役热更槽及其关联 `Tier1Engine` 机器码页，返回回收个数。
    pub fn reclaim_retired_hotfix_slots(&mut self) -> usize {
        if self.core.call_depth == 0 && self.core.in_flight_coros == 0 {
            let count = self.hotfix.retired_slots.len();
            self.hotfix.retired_slots.clear();
            count
        } else {
            0
        }
    }

    /// 返回当前热更代数（每次提交与回滚递增）。
    pub fn hotfix_epoch(&self) -> u64 {
        self.hotfix.hotfix_epoch
    }

    /// 返回进程内已接收的最高单调版本号（回滚不降低）。
    pub fn highest_seen_rev(&self) -> u64 {
        self.hotfix.highest_seen_rev
    }

    /// 返回当前激活槽版本号（基线为 `0`）。
    pub fn active_hotfix_rev(&self) -> u64 {
        self.hotfix.hotfix_slot.as_ref().map_or(0, |s| s.rev)
    }

    /// 返回当前待回收退役热更槽数量（供 L5 零泄漏压测校验）。
    pub fn retired_hotfix_slot_count(&self) -> usize {
        self.hotfix.retired_slots.len()
    }

    /// 检查当前活跃入口 `main`（优先热更槽）是否为 `async fn`。
    pub fn main_is_async(&self) -> bool {
        let m = match self.hotfix.hotfix_slot.as_ref() {
            Some(slot) if slot.has_main() => slot.module.module(),
            _ => self.core.module.module(),
        };
        if (m.flags & jbc_flags::HAS_MAIN) == 0 {
            return false;
        }
        m.functions
            .get(m.entry_fn_id as usize)
            .is_some_and(|f| (f.fn_flags & fn_flags::IS_ASYNC) != 0)
    }

    /// 启动当前活跃入口 `async fn main` 协程（优先路由至含 `HAS_MAIN` 的热更槽）。
    pub fn spawn_main_coro(&mut self, host: &mut dyn AsyncHost) -> Result<CoroStep, VmTrapError> {
        let use_hotfix = self
            .hotfix
            .hotfix_slot
            .as_ref()
            .is_some_and(ActiveHotfixSlot::has_main);
        if use_hotfix {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, hf_tier1) = guard.parts_mut();
            let entry_id = core.module.module().entry_fn_id;
            core.spawn_coro_with_tier1(entry_id, &[], host, hf_tier1)
        } else {
            let entry_id = self.core.module.module().entry_fn_id;
            self.core
                .spawn_coro_with_tier1(entry_id, &[], host, self.tier1.as_deref())
        }
    }

    /// 若全部协程与调用帧均归零，顺便截断已失活的 `hotfix_slot` 动态字符串池防混合协程残余泄漏。
    #[inline]
    fn maybe_truncate_inactive_hotfix_strings(&mut self) {
        if self.core.call_depth == 0
            && self.core.in_flight_coros == 0
            && self.core.active_handler.is_none()
        {
            if let Some(ref mut slot) = self.hotfix.hotfix_slot {
                if slot.strings.len() > slot.const_string_count {
                    slot.strings.truncate(slot.const_string_count);
                    slot.dynamic_str_bytes = 0;
                }
            }
        }
    }

    pub(crate) fn step_hot_gc_hotfix_aware(&mut self, full: bool) {
        if self.hotfix.hotfix_slot.is_some() {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, _) = guard.parts_mut();
            core.step_hot_gc(full);
        } else {
            self.core.step_hot_gc(full);
        }
    }

    pub(crate) fn run_main_hotfix_aware(
        &mut self,
        host: &mut dyn HostHandler,
    ) -> Result<i64, VmTrapError> {
        let use_hotfix = self
            .hotfix
            .hotfix_slot
            .as_ref()
            .is_some_and(ActiveHotfixSlot::has_main);
        if use_hotfix {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, hf_tier1) = guard.parts_mut();
            core.run_main_with_tier1(host, hf_tier1)
        } else {
            self.core.run_main_with_tier1(host, self.tier1.as_deref())
        }
    }

    pub(crate) fn call_by_name_hotfix_aware(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
    ) -> Result<HostVal, VmTrapError> {
        let hf_fn_id = self
            .hotfix
            .hotfix_slot
            .as_ref()
            .and_then(|s| s.fn_name_index.get(fn_name).copied());
        if let Some(fn_id) = hf_fn_id {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, hf_tier1) = guard.parts_mut();
            core.call_with_tier1(fn_id as u32, args, host, hf_tier1)
        } else {
            self.core
                .call_by_name_with_tier1(fn_name, args, host, self.tier1.as_deref())
        }
    }

    pub(crate) fn call_by_name_raw_hotfix_aware(
        &mut self,
        fn_name: &str,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, VmTrapError> {
        let hf_fn_id = self
            .hotfix
            .hotfix_slot
            .as_ref()
            .and_then(|s| s.fn_name_index.get(fn_name).copied());
        if let Some(fn_id) = hf_fn_id {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, hf_tier1) = guard.parts_mut();
            core.call_raw_with_tier1(fn_id as u32, raw_args, host, hf_tier1)
        } else {
            self.core
                .call_by_name_raw_with_tier1(fn_name, raw_args, host, self.tier1.as_deref())
        }
    }

    pub(crate) fn spawn_coro_by_name_hotfix_aware(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn AsyncHost,
    ) -> Result<CoroStep, VmTrapError> {
        let hf_fn_id = self
            .hotfix
            .hotfix_slot
            .as_ref()
            .and_then(|s| s.fn_name_index.get(fn_name).copied());
        if let Some(fn_id) = hf_fn_id {
            let epoch = self.hotfix.hotfix_epoch;
            let mut guard =
                ActiveHotfixContextGuard::enter(&mut self.core, &mut self.hotfix.hotfix_slot, epoch);
            let (core, hf_tier1) = guard.parts_mut();
            core.spawn_coro_with_tier1(fn_id as u32, args, host, hf_tier1)
        } else {
            self.core
                .spawn_coro_by_name_with_tier1(fn_name, args, host, self.tier1.as_deref())
        }
    }

    pub(crate) fn resume_coro_hotfix_aware(
        &mut self,
        handle: CoroHandle,
        outcome: Result<HostVal, String>,
        host: &mut dyn AsyncHost,
    ) -> Result<CoroStep, VmTrapError> {
        let origin = self
            .core
            .coro_pool
            .get(handle.slot as usize)
            .filter(|s| s.gen == handle.gen)
            .and_then(|s| s.instance.as_ref())
            .map(|inst| inst.origin_slot);

        let res = match origin {
            Some(CoroSlotOrigin::Hotfix { epoch }) => {
                if self.hotfix.hotfix_slot.is_none() || epoch != self.hotfix.hotfix_epoch {
                    return Err(VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()));
                }
                let mut guard = ActiveHotfixContextGuard::enter(
                    &mut self.core,
                    &mut self.hotfix.hotfix_slot,
                    epoch,
                );
                let (core, hf_tier1) = guard.parts_mut();
                core.resume_coro_with_tier1(handle, outcome, host, hf_tier1)
            }
            _ => self
                .core
                .resume_coro_with_tier1(handle, outcome, host, self.tier1.as_deref()),
        };
        self.maybe_truncate_inactive_hotfix_strings();
        res
    }

    pub(crate) fn cancel_coro_hotfix_aware(&mut self, handle: CoroHandle) -> bool {
        let origin = self
            .core
            .coro_pool
            .get(handle.slot as usize)
            .filter(|s| s.gen == handle.gen)
            .and_then(|s| s.instance.as_ref())
            .map(|inst| inst.origin_slot);

        let cancelled = match origin {
            Some(CoroSlotOrigin::Hotfix { epoch }) => {
                if self.hotfix.hotfix_slot.is_none() || epoch != self.hotfix.hotfix_epoch {
                    false
                } else {
                    let mut guard = ActiveHotfixContextGuard::enter(
                        &mut self.core,
                        &mut self.hotfix.hotfix_slot,
                        epoch,
                    );
                    let (core, _) = guard.parts_mut();
                    core.cancel_coro(handle)
                }
            }
            _ => self.core.cancel_coro(handle),
        };
        self.maybe_truncate_inactive_hotfix_strings();
        cancelled
    }
}
