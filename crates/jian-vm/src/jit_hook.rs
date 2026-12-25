//! 简律 (`jian-vm`) 零 `unsafe` 跨 Crate Tier-1 JIT/AOT 桥接协议与硬件 `JitSourceMap` 契约（Step 3A §2.1）。
//!
//! 设计约束：
//! - 严格 `#![forbid(unsafe_code)]` 且零外部依赖，确保 `jian-vm` 在无 JIT（如移动端嵌入）下零开销编译；
//! - `Tier1Engine` 全部执行与按需编译方法均接收 `&self`，配合 `Vm { core: VmCore, tier1 }` 结构体字段拆分借用，
//!   彻底消除 `Option::take()` 重入丢失引擎与双 `&mut` Stacked/Tree Borrows 别名 UB。

use crate::jbc_verify::VerifiedModule;
use crate::vm::{HostHandler, RawRet, VmCore, VmTrapError};

/// 虚拟机分层执行策略（配置于 `VmConfig::exec_tier`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutionTier {
    /// 纯 Tier-0 解释器（0ms 启动，零 JIT 编译开销，默认用于 `--backend vm` 与无 `jit` 特性构建）。
    #[default]
    Tier0,
    /// 分层懒 JIT：以 Tier-0 0ms 启动，函数调用热度达 `hot_threshold` 时按需编译该单函数并原地升级。
    Tiered { hot_threshold: u64 },
    /// 预热急切模式：入口即全量编译或直接执行 AOT 原生码（`--backend jit` / `--aot` / 服务端冷核）。
    JitEager,
}

/// 单个编译函数内一段连续机器码区间到 `.jbc` PC 与源码行号的映射。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePcSpan {
    /// 相对于该函数机器码起始地址的字节偏移区间 `[native_start, native_end)`。
    pub native_start: u32,
    pub native_end: u32,
    /// 对应 `.jbc` 指令索引。
    pub jbc_pc: u32,
    /// 经 `JbcFunc::lookup_line(jbc_pc)` 解析后的 1-based 源码行号（无映射表为 0）。
    pub source_line: u32,
}

/// 单函数的硬件精确 JIT/AOT SourceMap（支持 `O(log N)` 二分查询与 AOT 持久化序列化）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitSourceMap {
    pub fn_id: u32,
    pub fn_name: String,
    pub file: String,
    /// 该函数编译后原生机器码总字节长度（Windows COFF 符号无尺寸，统一以此值为真源）。
    pub code_len: u32,
    /// 按 `native_start` 严格升序排列且互不重叠的映射区间。
    pub spans: Vec<NativePcSpan>,
}

impl JitSourceMap {
    /// 按函数内相对机器码偏移二分定位 `NativePcSpan`；落在序言/尾声空洞则返回 `None`。
    pub fn lookup_offset(&self, native_offset: u32) -> Option<NativePcSpan> {
        if native_offset >= self.code_len || self.spans.is_empty() {
            return None;
        }
        let idx = self
            .spans
            .partition_point(|s| s.native_start <= native_offset);
        if idx == 0 {
            return None;
        }
        let cand = self.spans[idx - 1];
        if native_offset >= cand.native_start && native_offset < cand.native_end {
            Some(cand)
        } else {
            None
        }
    }
}

/// 由运行时原生机器码绝对地址反查得到的完整源码定位。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedJitLocation {
    pub fn_id: u32,
    pub fn_name: String,
    pub file: String,
    pub native_offset: u32,
    pub jbc_pc: u32,
    pub source_line: u32,
}

/// 无栈协程分段 JIT 执行结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitCoroSegmentOutcome {
    /// 协程当前帧正常返回（`Ret`/`RetI128`/`RetVoid`），携带最新 `since_safepoint` 供父帧延续计费。
    Returned { ret: RawRet, since_safepoint: u64 },
    /// 推进至 `pc` 处的 `AwaitEffect` 或 `AwaitCall`，全部寄存器已回写 `reg_stack`，
    /// `since_safepoint` 已计入 `pc` 之前全部指令步数（不含 `pc` 本身）。
    SuspendAtAwait { pc: usize, since_safepoint: u64 },
}

/// 单个函数的编译状态三态（防超限函数反复重试编译）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FnCompileState {
    Uncompiled = 0,
    Compiled = 1,
    Ineligible = 2,
}

impl FnCompileState {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Compiled,
            2 => Self::Ineligible,
            _ => Self::Uncompiled,
        }
    }
}

/// Tier-1 引擎运行与编译观测计数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitEngineStats {
    pub compiled_functions: usize,
    pub lazy_compilations: u64,
    pub compile_time_us: u64,
    pub tier1_entries: u64,
    pub aot_loaded: bool,
}

/// 供 `jian-jit`（实时 JIT 与 `--aot` 引擎）实现的纯安全 Tier-1 后端接口。
///
/// 全部方法接收 `&self` 以支持任意深度 `Tier-1 <-> Tier-0 <-> with 处理器` 零别名 UB 重入。
pub trait Tier1Engine: Send {
    /// 查询 `fn_id` 当前编译状态（`Uncompiled` / `Compiled` / `Ineligible`）。
    fn fn_state(&self, fn_id: usize) -> FnCompileState;

    /// 按需编译指定函数（幂等）；不适合 JIT（如超限大函数）时标记为 `Ineligible` 并返回 `Ok(false)`。
    fn ensure_compiled(&self, verified: &VerifiedModule, fn_id: usize) -> Result<bool, String>;

    /// 编译模块内所有符合限额的函数（供 `JitEager` / 预热使用）。
    fn compile_all(&self, verified: &VerifiedModule) -> Result<usize, String>;

    /// 执行单个同步函数入口（入参由调用方切片提供，用于顶层 `Vm::call` / `call_raw`）。
    fn execute_sync(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        init_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>>;

    /// 执行单个同步函数子调用（直接从 `vm.reg_stack[arg_reg_start..arg_reg_start + pslots]` 零堆拷贝实参）。
    fn execute_sync_from_reg_window(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        arg_reg_start: usize,
        pslots: usize,
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>>;

    /// 执行无栈协程当前活跃帧的一段原生代码，从 `entry_pc` 与 `since_safepoint` 起跑，
    /// 直至返回、陷阱或命中 `AwaitEffect`/`AwaitCall`。
    #[allow(clippy::too_many_arguments)]
    fn resume_coro_segment(
        &self,
        vm: &mut VmCore,
        f_idx: usize,
        entry_pc: usize,
        reg_base: usize,
        frame_base: usize,
        since_safepoint: u64,
        host: &mut dyn HostHandler,
    ) -> Result<JitCoroSegmentOutcome, Box<VmTrapError>>;

    /// 查询指定函数的 SourceMap。
    fn source_map(&self, fn_id: usize) -> Option<JitSourceMap>;

    /// 按运行时原生机器码绝对地址反查源码位置（`O(log F + log S)`，覆盖序言/尾声空洞兜底）。
    fn lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation>;

    /// 返回当前编译与执行统计快照。
    fn stats(&self) -> JitEngineStats;
}
