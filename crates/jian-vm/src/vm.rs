//! 简律 (Jian) Step 2A 纯 Rust 零依赖 Tier-0 寄存器虚拟机 `jian-vm`。
//!
//! 严格遵循 `docs/design/step-2a-mir-jbc-and-tier0-vm.md`（Rev.4 终审定稿）§6：
//! - `#![forbid(unsafe_code)]`、零第三方依赖；
//! - 仅接受经 `jbc_verify` 签发的 `VerifiedModule`；
//! - 固定不重迁三区内存（`cold_mem` / `stack_mem` / `reg_stack`，上限 1 GiB），为未来 Tier-1 JIT 混调保留稳定基址；
//! - 函数入帧全量清零栈槽防残留伪造；`<= 256` 寄存器函数走 `&mut [u64; 256]` 零边界检查快速路径；
//! - 单态化 `<const CHECK_FUEL: bool, const TRACK_STATS: bool>` 擦除默认热路径 Fuel 与统计分支；
//! - 所有后向跳转（`target <= pc`）与 `Call` 在 `CHECK_FUEL` 模式下均触发安全点，杜绝恶意死循环。

use crate::abi::{
    decode_ptr_raw, decode_slice_raw, encode_ptr, encode_slice, IntWidth, OPT_SLICE_NONE,
    REGION_COLD, REGION_STACK,
};
use crate::diag::{Diagnostic, Span};
use crate::hot_heap::{ActiveHotFrame, HotGcRoots, HotHeap, HotHeapMode, HotHeapStats};
pub use crate::hot_heap::{HotHeapMode as VmHotHeapMode, HotHeapStats as VmHotHeapStats};
use crate::i18n::MessageCatalog;
use crate::jbc::{
    code_to_int_width, dec_br, dec_call, dec_ptr_off, dec_ptr_var, dec_ri, dec_rrr, ArithOp,
    CmpCond, HotJsonOp, HotListOp, HotMapOp, HotNewKind, HotSetOp, HotStrBufOp, IntMethodOp,
    JbcFunc, JbcModule, Opcode, RegTy, StrOpKind, TrapKind,
};
use crate::jbc_verify::VerifiedModule;
use crate::jit_hook::{
    ExecutionTier, FnCompileState, JitEngineStats, JitSourceMap, ResolvedJitLocation, Tier1Engine,
};
use crate::layout::{
    verify_cold_schema_entries, ColdSchemaEntry, LayoutId, LayoutKind, TypeLayout,
};
pub use crate::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroHandle, CoroSlotOrigin, CoroStep};
use crate::vm_coro::{CoroSlot, PendingAwaitTarget};
pub use crate::vm_jit_bridge::JitOpError;
pub use crate::vm_marshal::marshal_cold_host_val_for_layouts;
use std::collections::HashMap;
use std::io::Write;
use std::ops::Deref;

/// 固定内存区硬上限：1 GiB（严格小于 `u32::MAX`，确保 32 位偏移编码与未来 JIT 基址绝对安全）。
pub const MAX_VM_ARENA_BYTES: usize = 1024 * 1024 * 1024;
/// 单线程有界无栈协程池最大并发槽位硬上限（与规格书 §3.5 对齐）。
pub const MAX_COROUTINES_HARD_LIMIT: usize = 65_536;

/// 虚拟机资源与运行模式配置。
#[derive(Clone, Debug)]
pub struct VmConfig {
    pub max_call_depth: u32,
    pub max_stack_bytes: usize,
    pub max_cold_bytes: usize,
    pub max_regs_total: usize,
    pub fuel_limit: Option<u64>,
    pub enable_hot_counters: bool,
    pub track_stats: bool,
    /// 分层执行策略（默认 `ExecutionTier::Tier0`，不干扰 B4 冷启动与无 JIT 构建）。
    pub exec_tier: ExecutionTier,
    /// 单线程有界无栈协程池最大并发槽位数（默认 1024，硬上限 65_536）。
    pub max_coroutines: usize,
    /// 单个协程私有栈上限字节数（默认 64 KiB）。
    pub max_coro_stack_bytes: usize,
    /// 单个协程私有寄存器槽上限（默认 4096）。
    pub max_coro_regs: usize,
    /// 单个协程最大嵌套调用深度（默认 64）。
    pub max_coro_call_depth: u32,
    /// 协程帧池总内存上限（默认 16 MiB）。
    pub max_coro_pool_bytes: usize,
    /// `std::hot` 隔离热堆回收模式（默认 `HotHeapMode::CallArena`）。
    pub hot_heap_mode: HotHeapMode,
    /// `std::hot` 隔离热堆字节配额上限（默认 16 MiB）。
    pub max_hot_heap_bytes: usize,
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            max_call_depth: 1024,
            max_stack_bytes: 4 * 1024 * 1024,
            max_cold_bytes: 4 * 1024 * 1024,
            max_regs_total: 128 * 1024,
            fuel_limit: None,
            enable_hot_counters: false,
            track_stats: false,
            exec_tier: ExecutionTier::Tier0,
            max_coroutines: 1024,
            max_coro_stack_bytes: 64 * 1024,
            max_coro_regs: 4096,
            max_coro_call_depth: 64,
            max_coro_pool_bytes: 16 * 1024 * 1024,
            hot_heap_mode: HotHeapMode::CallArena,
            max_hot_heap_bytes: 64 * 1024 * 1024,
        }
    }
}

/// 可选运行时观测统计（`track_stats == false` 时热循环零开销）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmStats {
    pub instructions_executed: u64,
    pub calls_executed: u64,
    pub peak_stack_bytes: usize,
    pub peak_call_depth: u32,
    pub dynamic_str_allocs: u64,
}

/// 宿主与虚拟机之间的值交换载体（覆盖全部标量、`Str`、聚合字节与 `Slice` 视图）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVal {
    Unit,
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    Str(String),
    /// 聚合参数/返回值或只读视图投影（按 Canonical JBC `repr(C)` 字节传输）。
    Bytes(Vec<u8>),
    /// `Slice<T>` 只读视图字节与元素步长。
    SliceBytes {
        elem_stride: usize,
        len: usize,
        data: Vec<u8>,
    },
    /// 结构化积类型（`Struct` / `StateBlock` 按字段声明序排列，支持嵌套动态 `Str`）。
    Record(Vec<HostVal>),
    /// 结构化和类型（`Option`/`Result`/`Enum`/`StateMachine`/`StateMachineError`）。
    Sum { tag: u16, fields: Vec<HostVal> },
    /// 结构化定长数组或含 `Str` 切片。
    Array(Vec<HostVal>),
    /// 定长栈字符串 UTF-8 值。
    FixedStr(String),
    /// 逻辑 FIFO 顺序环形缓存元素列表。
    RingBuf(Vec<HostVal>),
    /// `std::hot` 隔离热堆不透明代际句柄。
    HotHandle(u64),
}

/// 宿主效应回调接口。
pub trait HostHandler {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String>;
}

impl<H: HostHandler + ?Sized> HostHandler for &mut H {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        (**self).call_effect(effect_id, method, args)
    }
}

/// 常量求值沙盒专用空宿主：禁止任何运行时宿主效应回调（触碰即返回宿主错误）。
#[derive(Default)]
pub struct ConstNoopHost;

impl HostHandler for ConstNoopHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        _args: &[HostVal],
    ) -> Result<HostVal, String> {
        Err(format!(
            "const evaluation sandbox forbids host effect '{effect_id}.{method}'"
        ))
    }
}

/// 默认标准输出控制台宿主（实现 `Console.println` / `Console.print`）。
#[derive(Default)]
pub struct StdConsoleHost;

impl HostHandler for StdConsoleHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        if effect_id == "Console" {
            let msg = match args.first() {
                Some(HostVal::Str(s)) if args.len() == 1 => s.as_str(),
                _ => return Err("Console requires (Str)".to_string()),
            };
            match method {
                "println" => {
                    println!("{msg}");
                    return Ok(HostVal::I64(0));
                }
                "print" => {
                    print!("{msg}");
                    let _ = std::io::stdout().flush();
                    return Ok(HostVal::I64(0));
                }
                _ => {}
            }
        }
        Err(format!("unknown effect method '{effect_id}.{method}'"))
    }
}

type EffectClosure = Box<dyn FnMut(&str, &[HostVal]) -> Result<HostVal, String>>;

/// 可捕获 stdout 且支持自定义测试效应回调的宿主实现。
#[derive(Default)]
pub struct CaptureHost {
    pub stdout: String,
    handlers: HashMap<String, EffectClosure>,
}

impl CaptureHost {
    pub fn new() -> Self {
        Self::default()
    }

    /// 注册自定义效应处理器（按完整 `canonical_id` 或末段短名匹配）。
    pub fn register<F>(&mut self, effect_name: impl Into<String>, handler: F)
    where
        F: FnMut(&str, &[HostVal]) -> Result<HostVal, String> + 'static,
    {
        self.handlers.insert(effect_name.into(), Box::new(handler));
    }
}

impl HostHandler for CaptureHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        if let Some(cb) = self.handlers.get_mut(effect_id) {
            return cb(method, args);
        }
        let short = effect_id.rsplit("::").next().unwrap_or(effect_id);
        if let Some(cb) = self.handlers.get_mut(short) {
            return cb(method, args);
        }
        if effect_id == "Console" {
            let msg = match args.first() {
                Some(HostVal::Str(s)) if args.len() == 1 => s.as_str(),
                _ => return Err("Console requires (Str)".to_string()),
            };
            match method {
                "println" => {
                    self.stdout.push_str(msg);
                    self.stdout.push('\n');
                    return Ok(HostVal::I64(0));
                }
                "print" => {
                    self.stdout.push_str(msg);
                    return Ok(HostVal::I64(0));
                }
                _ => {}
            }
        }
        Err(format!("unknown effect method '{effect_id}.{method}'"))
    }
}

/// 宿主冷状态区中的已分配冷态块句柄。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdHandle {
    pub canonical_name: String,
    pub schema_hash: [u8; 32],
    pub offset: usize,
    pub size: usize,
    pub align: usize,
}

/// 宿主调用 `.jbc` 函数时的实参封装。
#[derive(Clone, Debug)]
pub enum VmArg<'a> {
    Val(HostVal),
    ColdView(&'a ColdHandle),
}

/// 虚拟机运行时精确陷阱种类。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmTrap {
    IntOverflow,
    FixedOverflow,
    DivByZero,
    IndexOutOfBounds,
    RefinementViolation,
    RequiresViolation,
    EnsuresViolation,
    OutOfFuel,
    StackOverflow,
    CoroPoolExhausted,
    InvalidCoroHandle,
    ColdSchemaMismatch(String),
    HotHeapOom,
    HostError(String),
    Unreachable,
}

impl VmTrap {
    pub fn from_trap_kind(kind: TrapKind) -> Self {
        match kind {
            TrapKind::IntOverflow => Self::IntOverflow,
            TrapKind::FixedOverflow => Self::FixedOverflow,
            TrapKind::DivByZero => Self::DivByZero,
            TrapKind::IndexOutOfBounds => Self::IndexOutOfBounds,
            TrapKind::RefinementViolation => Self::RefinementViolation,
            TrapKind::RequiresViolation => Self::RequiresViolation,
            TrapKind::EnsuresViolation => Self::EnsuresViolation,
            TrapKind::OutOfFuel => Self::OutOfFuel,
            TrapKind::StackOverflow => Self::StackOverflow,
            TrapKind::HostError => Self::HostError("trap".to_string()),
            TrapKind::Unreachable => Self::Unreachable,
        }
    }

    pub const fn diag_code(&self) -> &'static str {
        match self {
            Self::IntOverflow => "E_VM_INT_OVERFLOW",
            Self::FixedOverflow => "E_VM_FIXED_OVERFLOW",
            Self::DivByZero => "E_VM_DIV_BY_ZERO",
            Self::IndexOutOfBounds => "E_VM_INDEX_OUT_OF_BOUNDS",
            Self::RefinementViolation => "E_VM_REFINEMENT_VIOLATION",
            Self::RequiresViolation => "E_VM_REQUIRES_VIOLATION",
            Self::EnsuresViolation => "E_VM_ENSURES_VIOLATION",
            Self::OutOfFuel => "E_VM_OUT_OF_FUEL",
            Self::StackOverflow => "E_VM_STACK_OVERFLOW",
            Self::CoroPoolExhausted => "E_VM_CORO_POOL_EXHAUSTED",
            Self::InvalidCoroHandle => "E_VM_INVALID_CORO_HANDLE",
            Self::ColdSchemaMismatch(_) => "E_VM_COLD_SCHEMA_MISMATCH",
            Self::HotHeapOom => "E_VM_HOT_HEAP_OOM",
            Self::HostError(_) => "E_VM_HOST_ERROR",
            Self::Unreachable => "E_VM_UNREACHABLE",
        }
    }

    pub const fn msg_key(&self) -> &'static str {
        match self {
            Self::IntOverflow => "E_VM_INT_OVERFLOW.msg",
            Self::FixedOverflow => "E_VM_FIXED_OVERFLOW.msg",
            Self::DivByZero => "E_VM_DIV_BY_ZERO.msg",
            Self::IndexOutOfBounds => "E_VM_INDEX_OUT_OF_BOUNDS.msg",
            Self::RefinementViolation => "E_VM_REFINEMENT_VIOLATION.msg",
            Self::RequiresViolation => "E_VM_REQUIRES_VIOLATION.msg",
            Self::EnsuresViolation => "E_VM_ENSURES_VIOLATION.msg",
            Self::OutOfFuel => "E_VM_OUT_OF_FUEL.msg",
            Self::StackOverflow => "E_VM_STACK_OVERFLOW.msg",
            Self::CoroPoolExhausted => "E_VM_CORO_POOL_EXHAUSTED.msg",
            Self::InvalidCoroHandle => "E_VM_INVALID_CORO_HANDLE.msg",
            Self::ColdSchemaMismatch(_) => "E_VM_COLD_SCHEMA_MISMATCH.msg",
            Self::HotHeapOom => "E_VM_HOT_HEAP_OOM.msg",
            Self::HostError(_) => "E_VM_HOST_ERROR.msg",
            Self::Unreachable => "E_VM_UNREACHABLE.msg",
        }
    }
}

/// 陷阱回溯栈帧信息（含 SourceMap 行号）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapFrame {
    pub fn_name: String,
    pub file: String,
    pub line: u32,
    pub pc: usize,
}

/// 带完整调用回溯的结构化运行时陷阱错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmTrapError {
    pub trap: VmTrap,
    pub backtrace: Vec<TrapFrame>,
    /// 容器越界陷阱的精确 `(index, len)` 元数据。
    pub index_oob: Option<(u64, u64)>,
    /// Fuel 耗尽陷阱的精确配额上限。
    pub fuel_limit: Option<u64>,
}

impl VmTrapError {
    pub(crate) fn new(trap: VmTrap, backtrace: Vec<TrapFrame>) -> Self {
        Self {
            trap,
            backtrace,
            index_oob: None,
            fuel_limit: None,
        }
    }

    /// 转换为统一双语 `Diagnostic`（供 `--format json` 与测试消费）。
    pub fn to_diagnostic(&self) -> Diagnostic {
        let (file, line, func) = self
            .backtrace
            .first()
            .map(|f| (f.file.as_str(), f.line.max(1) as usize, f.fn_name.as_str()))
            .unwrap_or(("<jbc>", 1, "<vm>"));
        let mut d = Diagnostic::error_key(
            self.trap.diag_code(),
            self.trap.msg_key(),
            file,
            Span::new(line, 1, 1),
        );
        match &self.trap {
            VmTrap::ColdSchemaMismatch(detail) => {
                d = d
                    .with_arg("state", func)
                    .with_arg("expected", "host_schema")
                    .with_arg("found", detail.clone());
            }
            VmTrap::IndexOutOfBounds => {
                let (idx_s, len_s) = self
                    .index_oob
                    .map(|(i, l)| (i.to_string(), l.to_string()))
                    .unwrap_or_else(|| ("?".to_string(), "?".to_string()));
                d = d.with_arg("index", idx_s).with_arg("len", len_s);
            }
            VmTrap::OutOfFuel => {
                let lim_s = self
                    .fuel_limit
                    .map(|l| l.to_string())
                    .unwrap_or_else(|| "0".to_string());
                d = d.with_arg("limit", lim_s);
            }
            VmTrap::HostError(detail) => {
                d = d.with_arg("detail", detail.clone());
            }
            _ => {
                d = d.with_arg("detail", format!("{func}:{line}"));
            }
        }
        d
    }

    /// 按指定语言配置表渲染陷阱摘要与源码回溯栈。
    pub fn format_text(&self, catalog: &MessageCatalog) -> String {
        let diag = self.to_diagnostic();
        let msg = diag.render_message(catalog);
        let mut out = catalog.render(
            "ui.vm_trap_header",
            &[("code", self.trap.diag_code()), ("msg", &msg)],
        );
        for fr in &self.backtrace {
            out.push('\n');
            let line_s = fr.line.to_string();
            out.push_str(&catalog.render(
                "ui.vm_trap_frame",
                &[
                    ("func", &fr.fn_name),
                    ("file", &fr.file),
                    ("line", &line_s),
                ],
            ));
        }
        out
    }
}

/// 校验冷态 Schema 兼容性（热更包加载闸门，不匹配即返回 `E_VM_COLD_SCHEMA_MISMATCH`）。
pub fn verify_cold_schema_compatibility(
    host_schemas: &[ColdSchemaEntry],
    hotfix_mod: &VerifiedModule,
) -> Result<(), Vec<Diagnostic>> {
    match verify_cold_schema_entries(host_schemas, &hotfix_mod.module().cold_schemas) {
        Ok(()) => Ok(()),
        Err(mm) => Err(vec![Diagnostic::error_key(
            "E_VM_COLD_SCHEMA_MISMATCH",
            "E_VM_COLD_SCHEMA_MISMATCH.msg",
            "<hotfix>",
            Span::new(1, 1, 1),
        )
        .with_arg("state", mm.state_name)
        .with_arg("expected", mm.expected_hex)
        .with_arg("found", mm.found_hex)]),
    }
}

/// 帧返回值内部表示（覆盖标量、`I128` 寄存器对与 `Void`）。
/// 内部原始寄存器返回值载体（跨 Tier-0 / Tier-1 / AOT 共用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawRet {
    Void,
    Val(u64),
    I128(u64, u64),
}

/// 词法 `with` 处理器链式节点（父指针树栈，支持非重入透传与异步处理器内再次嵌套 `with`）。
#[derive(Clone, Debug)]
pub(crate) struct HandlerNode {
    pub(crate) handler_id: u32,
    pub(crate) eff_id: u16,
    pub(crate) captures: Vec<u64>,
    pub(crate) parent: Option<usize>,
}

// ==================== 预解码每函数快速元数据（一次性由 VerifiedModule 派生） ====================

const META_LEAF_AGG_COPY: u8 = 0;
const META_LEAF_U64_8B: u8 = 1;
const META_LEAF_STR: u8 = 2;
const META_LEAF_BOOL: u8 = 3;
const META_LEAF_OTHER: u8 = 4;
const META_LEAF_AGG_CONST_PTR: u8 = 12;

/// 每个函数的预解码快速路径元数据（零 `.jbc` 格式改动，100% 源自已验证 `VerifiedModule`）。
pub(crate) struct FastFuncMeta {
    pub(crate) num_regs: usize,
    pub(crate) pslots: usize,
    pub(crate) frame_bytes: usize,
    /// `0 = Void`, `1 = 单槽标量/指针/Slice`, `2 = I128 双槽`
    pub(crate) ret_kind: u8,
    /// 函数寄存器/栈槽/sret 是否涉及 `HotHandle`，驱动 Shadow Hot Frame Stack 零冷开销入出栈。
    pub(crate) uses_hot_handles: bool,
    /// 与 `code` 等长的每指令预解码 64 位侧表，消除热循环中对 `reg_types` / `layouts` / `variants` 的多重索引。
    pub(crate) meta: Vec<u64>,
}

pub(crate) fn build_fast_fns(m: &JbcModule) -> Vec<FastFuncMeta> {
    m.functions
        .iter()
        .map(|f| {
            let ret_kind = match f.ret_reg_ty {
                RegTy::Void => 0,
                RegTy::I128Lo => 2,
                _ => 1,
            };
            let mut meta = vec![0u64; f.code.len()];
            for (pc, &ins) in f.code.iter().enumerate() {
                let op = (ins >> 56) as u8;
                match op {
                    0x58 => {
                        // FrameSlotPtr: 存 slot_offset
                        let (_, _, slot_idx) = dec_ri(ins);
                        if let Some(slot) = f.frame_slots.get(slot_idx as usize) {
                            meta[pc] = slot.offset as u64;
                        }
                    }
                    0x78 => {
                        // ReadTag: low 8 bits = tag_bytes, bits 8..64 = variant_count
                        let (_, _, a, _) = dec_rrr(ins);
                        if let Some(lid) = f.reg_types.get(a as usize).and_then(|rt| rt.ptr_layout())
                        {
                            if let Some(lay) = m.layouts.get(lid as usize) {
                                if let (Some(tb), Some(vcnt)) =
                                    (lay.sum_tag_bytes(), lay.sum_variant_count())
                                {
                                    meta[pc] = (tb as u64) | ((vcnt as u64) << 8);
                                }
                            }
                        }
                    }
                    0x79 => {
                        // InitVariant: low 32 bits = lay.size, high 32 bits = tag_bytes
                        let (_, dst, _) = dec_ri(ins);
                        if let Some(lid) =
                            f.reg_types.get(dst as usize).and_then(|rt| rt.ptr_layout())
                        {
                            if let Some(lay) = m.layouts.get(lid as usize) {
                                if let Some(tb) = lay.sum_tag_bytes() {
                                    meta[pc] = (lay.size as u64) | ((tb as u64) << 32);
                                }
                            }
                        }
                    }
                    0x7A | 0x7B => {
                        // VariantStoreField (0x7A) / VariantLoadField (0x7B):
                        // bits 0..24: rel_off
                        // bits 24..32: leaf_code
                        // bits 32..56: fld_size
                        // bit 56: tag_is_2_bytes
                        // bit 57: valid_fast
                        let (r0, base, var12, fld12) = dec_ptr_var(ins);
                        if let Some(sum_lid) = f
                            .reg_types
                            .get(base as usize)
                            .and_then(|rt| rt.ptr_layout())
                        {
                            if let Some(sum_lay) = m.layouts.get(sum_lid as usize) {
                                if let (Some(tb), Some((rel_off, fld_lid))) = (
                                    sum_lay.sum_tag_bytes(),
                                    sum_lay.sum_variant_field(var12 as usize, fld12 as usize),
                                ) {
                                    if (tb == 1 || tb == 2) && rel_off < (1 << 24) {
                                        if let Some(fld_lay) = m.layouts.get(fld_lid as usize) {
                                            let dst_is_const_ptr = op == 0x7B
                                                && matches!(
                                                    f.reg_types.get(r0 as usize),
                                                    Some(RegTy::ConstPtr(_))
                                                );
                                            let leaf_code = if fld_lay.is_leaf() {
                                                match fld_lay.kind {
                                                    LayoutKind::Int(IntWidth::I64)
                                                    | LayoutKind::Int(IntWidth::U64)
                                                    | LayoutKind::Fixed { .. }
                                                    | LayoutKind::Bps
                                                    | LayoutKind::HotStrBuf
                                                    | LayoutKind::HotList { .. }
                                                    | LayoutKind::HotMap { .. }
                                                    | LayoutKind::HotSet { .. }
                                                    | LayoutKind::HotJson => META_LEAF_U64_8B,
                                                    LayoutKind::Str => META_LEAF_STR,
                                                    LayoutKind::Bool => META_LEAF_BOOL,
                                                    _ => META_LEAF_OTHER,
                                                }
                                            } else if dst_is_const_ptr {
                                                META_LEAF_AGG_CONST_PTR
                                            } else {
                                                META_LEAF_AGG_COPY
                                            };
                                            let fsz = fld_lay.size as u64;
                                            if fsz < (1 << 24) {
                                                let tag2_bit = u64::from(tb == 2) << 56;
                                                let valid_bit = 1u64 << 57;
                                                meta[pc] = (rel_off as u64)
                                                    | ((leaf_code as u64) << 24)
                                                    | (fsz << 32)
                                                    | tag2_bit
                                                    | valid_bit;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    0x81 | 0x82 => {
                        // ElemMutPtr / ElemConstPtr:
                        // Slice: bits 0..32 = stride, bit 63 = 1
                        // Array: bits 0..32 = stride, bits 32..63 = cap, bit 63 = 0
                        let (_, _, a, _) = dec_rrr(ins);
                        if let Some(&at) = f.reg_types.get(a as usize) {
                            match at {
                                RegTy::Slice(elid) => {
                                    if let Some(el) = m.layouts.get(elid as usize) {
                                        if let Some(stride) = align_up_usize(
                                            el.size as usize,
                                            (el.align as usize).max(1),
                                        ) {
                                            meta[pc] = (stride as u64) | (1u64 << 63);
                                        }
                                    }
                                }
                                RegTy::MutPtr(lid)
                                | RegTy::ConstPtr(lid)
                                | RegTy::StateView(lid) => {
                                    if let Some(lay) = m.layouts.get(lid as usize) {
                                        if let LayoutKind::Array { cap, stride, .. } = lay.kind {
                                            meta[pc] = (stride as u64) | ((cap as u64) << 32);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            let uses_hot_handles = f.reg_types.iter().any(|rt| matches!(rt, RegTy::HotHandle(_)))
                || f.frame_slots.iter().any(|s| {
                    m.layouts
                        .get(s.layout_id as usize)
                        .is_some_and(|l| l.contains_hot_handle())
                })
                || (f.has_sret
                    && m.layouts
                        .get(f.sret_layout_id as usize)
                        .is_some_and(|l| l.contains_hot_handle()));
            FastFuncMeta {
                num_regs: f.reg_types.len(),
                pslots: f.param_reg_slots as usize,
                frame_bytes: f.frame_mem_bytes as usize,
                ret_kind,
                uses_hot_handles,
                meta,
            }
        })
        .collect()
}

#[inline(always)]
fn signed_from_abs(mag: u64, neg: bool) -> Option<i64> {
    if !neg {
        if mag <= i64::MAX as u64 {
            Some(mag as i64)
        } else {
            None
        }
    } else if mag == 0 {
        Some(0)
    } else if mag <= (i64::MAX as u64) + 1 {
        Some((0u64.wrapping_sub(mag)) as i64)
    } else {
        None
    }
}

/// 64 位定点乘法 `Price * Qty -> Notional` 零 `__divti3` 快速路径（数学上与 128 位实现 100% 位级等价）。
#[inline(always)]
pub fn fast_mul_price_qty(va: i64, vb: i64) -> Option<i64> {
    let ua = va.unsigned_abs();
    let ub = vb.unsigned_abs();
    if ub <= 184_467_440_736 {
        let qa = ua / 100_000_000;
        let ra = ua % 100_000_000;
        if let Some(hi_part) = qa.checked_mul(ub) {
            let lo_part = (ra * ub) / 100_000_000;
            if let Some(mag) = hi_part.checked_add(lo_part) {
                return signed_from_abs(mag, (va < 0) ^ (vb < 0));
            }
        }
    }
    let scaled = ((va as i128) * (vb as i128)) / 100_000_000_i128;
    i64::try_from(scaled).ok()
}

/// 64 位基点乘法 `Fixed * Bps` 零 `__divti3` 快速路径（无溢出时走单周期 64 位常量魔数除）。
#[inline(always)]
pub fn fast_mul_fixed_bps(va: i64, vb: i64) -> Option<i64> {
    if let Some(prod) = va.checked_mul(vb) {
        return Some(prod / 10_000);
    }
    let scaled = ((va as i128) * (vb as i128)) / 10_000_i128;
    i64::try_from(scaled).ok()
}

// ==================== 纯 Rust 虚拟机实例 ====================

/// `jian-vm` 虚拟机核心状态载体（与可选 `Tier1Engine` 拆分存储，支持零 `Option::take` 重入安全借用）。
pub struct VmCore {
    pub(crate) module: VerifiedModule,
    /// 每函数预解码静态元数据（零运行时查表热路径支撑）。
    pub(crate) fast_fns: Vec<FastFuncMeta>,
    pub(crate) config: VmConfig,
    /// 固定不重迁冷态内存区（宿主通过 `alloc_cold_state` 分配）。
    pub(crate) cold_mem: Vec<u8>,
    cold_top: usize,
    /// 固定不重迁本地调用栈内存区（每次入帧清零本帧范围，永不重分配）。
    pub(crate) stack_mem: Vec<u8>,
    pub(crate) stack_top: usize,
    /// 固定不重迁虚拟寄存器栈（尾部多留 256 护垫槽支撑快速窗口切片）。
    pub(crate) reg_stack: Vec<u64>,
    pub(crate) reg_top: usize,
    /// 字符串池（前段 `0..const_string_count` 为只读常量池，后段为运行期动态串）。
    pub(crate) strings: Vec<String>,
    /// 模块只读常量字符串池长度（顶层静默期 `O(1)` 截断回收基准水位）。
    pub(crate) const_string_count: usize,
    /// 当前运行期动态字符串累计字节数（防 7×24 或恶意循环 OOM）。
    pub(crate) dynamic_str_bytes: usize,
    /// 剩余步数配额（仅 `config.fuel_limit.is_some()` 时启用）。
    pub(crate) fuel_remaining: u64,
    /// 当前调用深度。
    pub(crate) call_depth: u32,
    /// 预建 `LayoutId -> ColdSchemaEntry` 哈希速查表（用于 `StateView` 句柄运行期校验）。
    pub(crate) cold_schema_by_layout: HashMap<LayoutId, (String, [u8; 32])>,
    /// 词法 `with` 活跃效应处理器链节点池与当前链头。
    pub(crate) handler_nodes: Vec<HandlerNode>,
    pub(crate) active_handler: Option<usize>,
    /// 单线程有界无栈协程槽位池与配额计数器。
    pub(crate) coro_pool: Vec<CoroSlot>,
    pub(crate) coro_pool_bytes_used: usize,
    pub(crate) in_flight_coros: usize,
    /// `std::hot` 隔离托管热堆（惰性初始化，冷路径零分配）。
    pub(crate) hot_heap: HotHeap,
    /// 活跃热句柄影子帧栈（仅追踪 `uses_hot_handles == true` 的帧）。
    pub(crate) active_hot_frames: Vec<ActiveHotFrame>,
    /// 当前执行是否位于双槽热更槽位（供 GC 根隔离与协程来源标记）。
    pub(crate) in_hotfix_slot: bool,
    /// 当前双槽热更代数。
    pub(crate) active_hotfix_epoch: u64,
    /// 顶层宿主调用期间暂存的含热句柄栈区域 `(stack_off, layout_id)`。
    pub(crate) root_hot_stack_slots: Vec<(usize, LayoutId)>,
    /// 函数热点执行计数（驱动 `ExecutionTier::Tiered` 懒 JIT 升级）。
    pub hot_counters: Vec<u64>,
    /// 可选执行统计。
    pub stats: VmStats,
}

/// `jian-vm` 寄存器虚拟机实例（持有 `core: VmCore`、可选 `Tier1Engine` 与热更双槽状态）。
pub struct Vm {
    pub(crate) core: VmCore,
    pub(crate) tier1: Option<Box<dyn Tier1Engine>>,
    pub(crate) hotfix: crate::vm_hotfix::VmHotfixState,
}

impl Deref for Vm {
    type Target = VmCore;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

impl Vm {
    /// 从已校验的 `VerifiedModule` 创建虚拟机（一次性固定分配三区内存，永不重迁）。
    pub fn new(module: VerifiedModule, config: VmConfig) -> Result<Self, Box<Diagnostic>> {
        Ok(Self {
            core: VmCore::new(module, config)?,
            tier1: None,
            hotfix: crate::vm_hotfix::VmHotfixState::default(),
        })
    }

    /// 挂载 Tier-1 引擎（实时 Cranelift JIT 或 `--aot` 加载器）并切换执行策略。
    pub fn attach_tier1(&mut self, engine: Box<dyn Tier1Engine>, tier: ExecutionTier) {
        self.core.config.exec_tier = tier;
        self.tier1 = Some(engine);
    }

    /// 卸载当前挂载的 Tier-1 引擎并将策略切回 `ExecutionTier::Tier0`。
    pub fn detach_tier1(&mut self) -> Option<Box<dyn Tier1Engine>> {
        self.core.config.exec_tier = ExecutionTier::Tier0;
        self.tier1.take()
    }

    /// 预编译当前模块全部合格函数至已挂载的 Tier-1 引擎（供冷核零延迟启动与零堆窗口预热）。
    pub fn precompile_tier1(&mut self) -> Result<usize, String> {
        let Some(eng) = self.tier1.as_deref() else {
            return Ok(0);
        };
        eng.compile_all(&self.core.module)
    }

    /// 获取已挂载 Tier-1 引擎的运行与编译统计。
    pub fn tier1_stats(&self) -> Option<JitEngineStats> {
        self.tier1.as_deref().map(Tier1Engine::stats)
    }

    /// 查询指定 `fn_id` 的硬件精确 `JitSourceMap`。
    pub fn tier1_source_map(&self, fn_id: usize) -> Option<JitSourceMap> {
        self.tier1.as_deref().and_then(|e| e.source_map(fn_id))
    }

    /// 按原生机器码绝对地址反查源码位置。
    pub fn lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation> {
        self.tier1
            .as_deref()
            .and_then(|e| e.lookup_native_addr(addr))
    }

    /// 借用底层可变 `VmCore`（高级嵌入场景）。
    pub fn core_mut(&mut self) -> &mut VmCore {
        &mut self.core
    }

    /// 重置剩余 Fuel 配额。
    pub fn reset_fuel(&mut self, fuel: Option<u64>) {
        self.core.reset_fuel(fuel);
    }

    /// 查询 `std::hot` 隔离热堆统计快照。
    pub fn hot_heap_stats(&self) -> HotHeapStats {
        self.core.hot_heap_stats()
    }

    /// 为宿主持有的跨调用热句柄增加 Pin 计数（强校验句柄代际）。
    pub fn pin_hot_root(&mut self, handle: u64) -> Result<(), VmTrap> {
        self.core.pin_hot_root(handle)
    }

    /// 解除热句柄 Pin 计数；无效或已归零返回 `false`。
    pub fn unpin_hot_root(&mut self, handle: u64) -> bool {
        self.core.unpin_hot_root(handle)
    }

    /// 显式推进一轮热堆 GC（`full == true` 触发全量停顿回收，支持双槽热更隔离）。
    pub fn step_hot_gc(&mut self, full: bool) {
        self.step_hot_gc_hotfix_aware(full);
    }

    /// 在冷态内存区分配一块受 `ColdSchema` 守卫保护的持久状态块并返回句柄。
    pub fn alloc_cold_state(
        &mut self,
        layout_id: LayoutId,
        init_bytes: Option<&[u8]>,
    ) -> Result<ColdHandle, Box<Diagnostic>> {
        self.core.alloc_cold_state(layout_id, init_bytes)
    }

    /// 将经全字段精化与布局校验的外部字节覆盖写入指定冷态块。
    pub fn write_cold_bytes(&mut self, handle: &ColdHandle, bytes: &[u8]) -> Result<(), String> {
        self.core.write_cold_bytes(handle, bytes)
    }

    /// 执行入口 `main() -> I64` 并返回退出码（支持双槽热更路由）。
    pub fn run_main(&mut self, host: &mut dyn HostHandler) -> Result<i64, VmTrapError> {
        self.run_main_hotfix_aware(host)
    }

    /// 按函数名查找并调用导出函数（支持双槽热更路由）。
    pub fn call_by_name(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
    ) -> Result<HostVal, VmTrapError> {
        self.call_by_name_hotfix_aware(fn_name, args, host)
    }

    /// 按 `FnId` 调用任意模块函数（标量与 `ColdView` 实参 `<= 16` 槽零堆分配）。
    pub fn call(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
    ) -> Result<HostVal, VmTrapError> {
        self.core
            .call_with_tier1(fn_id, args, host, self.tier1.as_deref())
    }

    /// 按 `FnId` 调用任意模块函数并始终以结构化 `HostVal` 形式解封聚合返回值（供编译期常量求值沙盒使用）。
    pub fn call_structured(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
    ) -> Result<HostVal, VmTrapError> {
        self.core
            .call_structured_with_tier1(fn_id, args, host, self.tier1.as_deref())
    }

    /// 冷路径受检零堆分配原始调用入口（严格校验非异步、无 `sret`、槽数与全形参 `RegTy` 安全不变量）。
    pub fn call_raw(
        &mut self,
        fn_id: u32,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, VmTrapError> {
        self.core
            .call_raw_with_tier1(fn_id, raw_args, host, self.tier1.as_deref())
    }

    /// 按函数名调用受检零堆分配原始入口（支持双槽热更路由）。
    pub fn call_by_name_raw(
        &mut self,
        fn_name: &str,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, VmTrapError> {
        self.call_by_name_raw_hotfix_aware(fn_name, raw_args, host)
    }

    /// 按函数名启动一个有界无栈协程（支持双槽热更路由）。
    pub fn spawn_coro_by_name(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn AsyncHost,
    ) -> Result<CoroStep, VmTrapError> {
        self.spawn_coro_by_name_hotfix_aware(fn_name, args, host)
    }

    /// 启动一个 `IS_ASYNC` 函数的有界无栈协程。
    pub fn spawn_coro(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn AsyncHost,
    ) -> Result<CoroStep, VmTrapError> {
        self.core
            .spawn_coro_with_tier1(fn_id, args, host, self.tier1.as_deref())
    }

    /// 用外部宿主回传结果唤醒挂起中的协程（支持双槽热更路由）。
    pub fn resume_coro(
        &mut self,
        handle: CoroHandle,
        outcome: Result<HostVal, String>,
        host: &mut dyn AsyncHost,
    ) -> Result<CoroStep, VmTrapError> {
        self.resume_coro_hotfix_aware(handle, outcome, host)
    }

    /// 取消挂起中的协程并立即释放其帧池槽位与内存配额（支持双槽热更路由）。
    pub fn cancel_coro(&mut self, handle: CoroHandle) -> bool {
        self.cancel_coro_hotfix_aware(handle)
    }
}

impl VmCore {
    /// 从已校验的 `VerifiedModule` 创建核心虚拟机状态（一次性固定分配三区内存，永不重迁）。
    pub fn new(module: VerifiedModule, config: VmConfig) -> Result<Self, Box<Diagnostic>> {
        if config.max_stack_bytes > MAX_VM_ARENA_BYTES
            || config.max_cold_bytes > MAX_VM_ARENA_BYTES
        {
            return Err(Box::new(
                Diagnostic::error_key(
                    "E_VM_HOST_ERROR",
                    "E_VM_HOST_ERROR.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg(
                    "detail",
                    format!(
                        "arena_limit_exceeded(stack={}, cold={}, max={MAX_VM_ARENA_BYTES})",
                        config.max_stack_bytes, config.max_cold_bytes
                    ),
                ),
            ));
        }
        if config.max_coroutines > MAX_COROUTINES_HARD_LIMIT {
            return Err(Box::new(
                Diagnostic::error_key(
                    "E_VM_CORO_POOL_EXHAUSTED",
                    "E_VM_CORO_POOL_EXHAUSTED.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg(
                    "detail",
                    format!(
                        "max_coroutines={} exceeds hard limit {MAX_COROUTINES_HARD_LIMIT}",
                        config.max_coroutines
                    ),
                ),
            ));
        }

        let m = module.module();
        let fast_fns = build_fast_fns(m);
        let strings = m.string_pool.clone();
        let const_string_count = strings.len();
        let fn_cnt = m.functions.len();
        let mut cold_schema_by_layout = HashMap::with_capacity(m.cold_schemas.len());
        for cs in &m.cold_schemas {
            cold_schema_by_layout.insert(
                cs.layout_id,
                (cs.canonical_name.clone(), cs.schema_hash),
            );
        }
        let fuel_remaining = config.fuel_limit.unwrap_or(0);
        let stack_mem = vec![0u8; config.max_stack_bytes];
        let cold_mem = vec![0u8; config.max_cold_bytes];
        let reg_stack = vec![0u64; config.max_regs_total.saturating_add(256)];

        let hot_heap = HotHeap::new(config.hot_heap_mode, config.max_hot_heap_bytes);

        Ok(Self {
            module,
            fast_fns,
            config,
            cold_mem,
            cold_top: 0,
            stack_mem,
            stack_top: 0,
            reg_stack,
            reg_top: 0,
            strings,
            const_string_count,
            dynamic_str_bytes: 0,
            fuel_remaining,
            call_depth: 0,
            cold_schema_by_layout,
            handler_nodes: Vec::new(),
            active_handler: None,
            coro_pool: Vec::new(),
            coro_pool_bytes_used: 0,
            in_flight_coros: 0,
            hot_heap,
            active_hot_frames: Vec::new(),
            in_hotfix_slot: false,
            active_hotfix_epoch: 0,
            root_hot_stack_slots: Vec::new(),
            hot_counters: if fn_cnt > 0 {
                vec![0u64; fn_cnt]
            } else {
                Vec::new()
            },
            stats: VmStats::default(),
        })
    }

    /// 借用底层已校验的 `.jbc` 模块。
    pub fn module(&self) -> &JbcModule {
        self.module.module()
    }

    /// 返回当前 `stack_mem` 固定缓冲起始地址（供测试验证运行期零重分配稳定性）。
    pub fn stack_mem_addr(&self) -> usize {
        self.stack_mem.as_ptr() as usize
    }

    /// 返回当前 `reg_stack` 固定缓冲起始地址（供测试验证运行期零重分配稳定性）。
    pub fn reg_stack_addr(&self) -> usize {
        self.reg_stack.as_ptr() as usize
    }

    /// 返回当前 `cold_mem` 固定缓冲起始地址。
    pub fn cold_mem_addr(&self) -> usize {
        self.cold_mem.as_ptr() as usize
    }

    /// 返回当前 `cold_mem` 固定缓冲只读字节视图（供 Tier-1 JIT 与宿主零拷贝只读加载）。
    pub fn cold_mem_slice(&self) -> &[u8] {
        &self.cold_mem
    }

    /// 返回当前运行期活跃 `with` 处理器链表节点数（用于监控与防泄漏回归断言）。
    pub fn active_handler_node_count(&self) -> usize {
        self.handler_nodes.len()
    }

    /// 检查布局 ID 是否登记了冷态 Schema（供 `call_raw` 校验使用）。
    #[inline]
    pub(crate) fn has_cold_schema(&self, lid: LayoutId) -> bool {
        self.cold_schema_by_layout.contains_key(&lid)
    }

    /// 全调用点统一分层决策与按需懒编译升级（闭环 M-04）。
    #[inline]
    pub(crate) fn maybe_promote_tier1<'t>(
        &mut self,
        f_idx: usize,
        tier1: Option<&'t dyn Tier1Engine>,
    ) -> Option<&'t dyn Tier1Engine> {
        let eng = tier1?;
        match self.config.exec_tier {
            ExecutionTier::Tier0 => None,
            ExecutionTier::JitEager => match eng.fn_state(f_idx) {
                FnCompileState::Compiled => Some(eng),
                FnCompileState::Ineligible => None,
                FnCompileState::Uncompiled => match eng.ensure_compiled(&self.module, f_idx) {
                    Ok(true) => Some(eng),
                    Ok(false) | Err(_) => None,
                },
            },
            ExecutionTier::Tiered { hot_threshold } => match eng.fn_state(f_idx) {
                FnCompileState::Compiled => Some(eng),
                FnCompileState::Ineligible => None,
                FnCompileState::Uncompiled => {
                    let count = if let Some(c) = self.hot_counters.get_mut(f_idx) {
                        *c = c.saturating_add(1);
                        *c
                    } else {
                        0
                    };
                    if count >= hot_threshold {
                        match eng.ensure_compiled(&self.module, f_idx) {
                            Ok(true) => Some(eng),
                            Ok(false) | Err(_) => None,
                        }
                    } else {
                        None
                    }
                }
            },
        }
    }

    /// 重置剩余 Fuel 配额。
    pub fn reset_fuel(&mut self, fuel: Option<u64>) {
        self.config.fuel_limit = fuel;
        self.fuel_remaining = fuel.unwrap_or(0);
    }

    /// 查询 `std::hot` 隔离热堆统计快照。
    pub fn hot_heap_stats(&self) -> HotHeapStats {
        self.hot_heap.stats()
    }

    /// 为宿主持有的跨调用热句柄增加 Pin 计数（强校验句柄代际）。
    pub fn pin_hot_root(&mut self, handle: u64) -> Result<(), VmTrap> {
        self.hot_heap.pin_root(handle)
    }

    /// 解除热句柄 Pin 计数；无效或已归零返回 `false`。
    pub fn unpin_hot_root(&mut self, handle: u64) -> bool {
        let ok = self.hot_heap.unpin_root(handle);
        self.maybe_reset_hot_arena_if_quiescent();
        ok
    }

    /// 显式推进一轮热堆 GC（`full == true` 触发全量停顿回收）。
    pub fn step_hot_gc(&mut self, full: bool) {
        let roots = HotGcRoots {
            module: self.module.module(),
            in_hotfix_slot: self.in_hotfix_slot,
            active_hot_frames: &self.active_hot_frames,
            reg_stack: &self.reg_stack,
            stack_mem: &self.stack_mem,
            root_hot_stack_slots: &self.root_hot_stack_slots,
            coro_pool: &self.coro_pool,
            temp_roots: &[],
        };
        if full {
            self.hot_heap.collect_full_with_roots(&roots);
        } else {
            self.hot_heap.step_gc_with_roots(&roots, true);
        }
    }

    #[inline]
    pub(crate) fn maybe_reset_hot_arena_if_quiescent(&mut self) {
        if self.call_depth == 0
            && self.in_flight_coros == 0
            && self.active_handler.is_none()
            && self.hot_heap.pinned_count() == 0
        {
            self.hot_heap.reset_arena();
        }
    }

    /// 递归校核外部传入字节切片的布局不变量与内嵌字段精化区间（闭环 M-05）。
    pub(crate) fn validate_external_bytes(&self, lid: LayoutId, bytes: &[u8]) -> Result<(), VmTrap> {
        let layouts = &self.module.module().layouts;
        validate_external_bytes_for_layouts(layouts, self.strings.len(), lid, bytes)?;
        if layouts.get(lid as usize).is_some_and(|l| l.contains_hot_handle()) {
            self.validate_external_hot_handles_at(lid, bytes, 0)?;
        }
        Ok(())
    }

    fn validate_external_hot_handles_at(
        &self,
        lid: LayoutId,
        buf: &[u8],
        base: usize,
    ) -> Result<(), VmTrap> {
        let lay = &self.module.module().layouts[lid as usize];
        if !lay.contains_hot_handle() {
            return Ok(());
        }
        match &lay.kind {
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let h = u64::from_le_bytes(buf[base..base + 8].try_into().unwrap());
                self.hot_heap.validate_handle(h, Some(lid))?;
                Ok(())
            }
            LayoutKind::Struct { fields } => {
                for f in fields {
                    self.validate_external_hot_handles_at(
                        f.layout_id,
                        buf,
                        base + f.offset as usize,
                    )?;
                }
                Ok(())
            }
            LayoutKind::Enum {
                tag_bytes,
                payload_off,
                variants,
            } => {
                let tag = match *tag_bytes {
                    0 => 0usize,
                    1 => buf[base] as usize,
                    2 => u16::from_le_bytes([buf[base], buf[base + 1]]) as usize,
                    _ => return Err(VmTrap::Unreachable),
                };
                if let Some(v) = variants.get(tag) {
                    let pbase = base + *payload_off as usize;
                    for f in &v.fields {
                        self.validate_external_hot_handles_at(
                            f.layout_id,
                            buf,
                            pbase + f.offset as usize,
                        )?;
                    }
                }
                Ok(())
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if buf[base] == 1 {
                    self.validate_external_hot_handles_at(
                        *some_layout,
                        buf,
                        base + *payload_off as usize,
                    )?;
                }
                Ok(())
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                let target = if buf[base] == 0 { *ok_layout } else { *err_layout };
                self.validate_external_hot_handles_at(
                    target,
                    buf,
                    base + *payload_off as usize,
                )
            }
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            } => {
                for i in 0..(*cap as usize) {
                    self.validate_external_hot_handles_at(
                        *elem_layout,
                        buf,
                        base + i * (*stride as usize),
                    )?;
                }
                Ok(())
            }
            LayoutKind::RingBuf {
                elem_layout,
                cap,
                stride,
                slots_off,
            } => {
                let head = u64::from_le_bytes(buf[base..base + 8].try_into().unwrap());
                let len = u64::from_le_bytes(buf[base + 8..base + 16].try_into().unwrap());
                let cap_u = *cap as u64;
                for i in 0..len {
                    let slot = (((head % cap_u) + i) % cap_u) as usize;
                    self.validate_external_hot_handles_at(
                        *elem_layout,
                        buf,
                        base + (*slots_off as usize) + slot * (*stride as usize),
                    )?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn read_scalar_i128_from_slice(kind: &LayoutKind, slice: &[u8]) -> Option<i128> {
        read_scalar_i128_from_slice_pub(kind, slice)
    }

    /// 在固定不重迁 `cold_mem` 中按对齐分配一个冷态块并返回受保护 `ColdHandle`。
    pub fn alloc_cold_state(
        &mut self,
        layout_id: LayoutId,
        initial_bytes: Option<&[u8]>,
    ) -> Result<ColdHandle, Box<Diagnostic>> {
        let m = self.module.module();
        let lay = m.layouts.get(layout_id as usize).ok_or_else(|| {
            Box::new(
                Diagnostic::error_key(
                    "E_VM_HOST_ERROR",
                    "E_VM_HOST_ERROR.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", format!("invalid layout L{layout_id}")),
            )
        })?;
        if !matches!(lay.kind, LayoutKind::StateBlock { .. }) {
            return Err(Box::new(
                Diagnostic::error_key(
                    "E_VM_HOST_ERROR",
                    "E_VM_HOST_ERROR.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg(
                    "detail",
                    format!("L{layout_id}('{}') != StateBlock", lay.canonical_name),
                ),
            ));
        }
        let (canonical_name, schema_hash) = self
            .cold_schema_by_layout
            .get(&layout_id)
            .cloned()
            .ok_or_else(|| {
                Box::new(
                    Diagnostic::error_key(
                        "E_VM_COLD_SCHEMA_MISMATCH",
                        "E_VM_COLD_SCHEMA_MISMATCH.msg",
                        "<vm>",
                        Span::new(1, 1, 1),
                    )
                    .with_arg("state", lay.canonical_name.clone())
                    .with_arg("expected", "ColdSchemaTable")
                    .with_arg("found", "missing"),
                )
            })?;

        let size = lay.size as usize;
        let align = (lay.align as usize).max(1);
        if let Some(init) = initial_bytes {
            if let Err(trap) = self.validate_external_bytes(layout_id, init) {
                return Err(Box::new(
                    Diagnostic::error_key(
                        trap.diag_code(),
                        trap.msg_key(),
                        "<vm>",
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", format!("alloc_cold_state(L{layout_id}): {trap:?}")),
                ));
            }
        }
        let aligned = align_up_usize(self.cold_top, align).ok_or_else(|| {
            Box::new(
                Diagnostic::error_key(
                    "E_VM_STACK_OVERFLOW",
                    "E_VM_STACK_OVERFLOW.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", "alloc_cold_state align overflow"),
            )
        })?;
        let end = aligned.checked_add(size).ok_or_else(|| {
            Box::new(
                Diagnostic::error_key(
                    "E_VM_STACK_OVERFLOW",
                    "E_VM_STACK_OVERFLOW.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", "alloc_cold_state size overflow"),
            )
        })?;
        if end > self.cold_mem.len() {
            return Err(Box::new(
                Diagnostic::error_key(
                    "E_VM_STACK_OVERFLOW",
                    "E_VM_STACK_OVERFLOW.msg",
                    "<vm>",
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", "cold_mem exhausted"),
            ));
        }
        if let Some(init) = initial_bytes {
            self.cold_mem[aligned..end].copy_from_slice(init);
        } else {
            self.cold_mem[aligned..end].fill(0);
            if let Err(trap) =
                self.validate_external_bytes(layout_id, &self.cold_mem[aligned..end])
            {
                return Err(Box::new(
                    Diagnostic::error_key(
                        trap.diag_code(),
                        trap.msg_key(),
                        "<vm>",
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", format!("alloc_cold_state(L{layout_id}): {trap:?}")),
                ));
            }
        }
        self.cold_top = end;
        Ok(ColdHandle {
            canonical_name,
            schema_hash,
            offset: aligned,
            size,
            align,
        })
    }

    /// 借用冷态区只读字节切片（供宿主持久化快照或测试断言）。
    pub fn read_cold_bytes(&self, handle: &ColdHandle) -> Option<&[u8]> {
        let end = handle.offset.checked_add(handle.size)?;
        self.cold_mem.get(handle.offset..end)
    }

    /// 覆写冷态区字节（供宿主更新冷态后再次触发热更观测，写入前强制校核布局与精化不变量）。
    pub fn write_cold_bytes(&mut self, handle: &ColdHandle, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() != handle.size {
            return Err(format!("bytes.len()={} != handle.size={}", bytes.len(), handle.size));
        }
        let lid = self
            .cold_schema_by_layout
            .iter()
            .find_map(|(&lid, (name, hash))| {
                if *name == handle.canonical_name && *hash == handle.schema_hash {
                    Some(lid)
                } else {
                    None
                }
            })
            .ok_or_else(|| format!("unknown ColdHandle '{}'", handle.canonical_name))?;
        self.validate_external_bytes(lid, bytes)
            .map_err(|t| format!("write_cold_bytes({}): {t:?}", handle.canonical_name))?;
        let end = handle
            .offset
            .checked_add(handle.size)
            .ok_or_else(|| "cold offset overflow".to_string())?;
        let slice = self
            .cold_mem
            .get_mut(handle.offset..end)
            .ok_or_else(|| "cold handle OOB".to_string())?;
        slice.copy_from_slice(bytes);
        Ok(())
    }

    /// 执行入口 `main() -> I64` 并返回退出码（支持分层 Tier-1 调度）。
    pub(crate) fn run_main_with_tier1(
        &mut self,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<i64, VmTrapError> {
        let entry_id = self.module.module().entry_fn_id;
        if (self.module.module().flags & crate::jbc::jbc_flags::HAS_MAIN) == 0
            || (entry_id as usize) >= self.module.module().functions.len()
        {
            return Err(VmTrapError {
                trap: VmTrap::HostError("module has no valid main entry function".to_string()),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        match self.call_with_tier1(entry_id, &[], host, tier1)? {
            HostVal::I64(v) => Ok(v),
            other => Err(VmTrapError {
                trap: VmTrap::HostError(format!("main returned non-I64 value: {other:?}")),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            }),
        }
    }

    /// 按函数名查找并调用导出函数（支持分层 Tier-1 调度）。
    pub(crate) fn call_by_name_with_tier1(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<HostVal, VmTrapError> {
        let fn_id = self
            .module
            .module()
            .functions
            .iter()
            .position(|f| f.name == fn_name)
            .ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("function '{fn_name}' not found")),
                    Vec::new(),
                )
            })? as u32;
        self.call_with_tier1(fn_id, args, host, tier1)
    }

    /// 按函数名调用受检零堆分配原始入口。
    pub(crate) fn call_by_name_raw_with_tier1(
        &mut self,
        fn_name: &str,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        let fn_id = self
            .module
            .module()
            .functions
            .iter()
            .position(|f| f.name == fn_name)
            .ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("function '{fn_name}' not found")),
                    Vec::new(),
                )
            })? as u32;
        self.call_raw_with_tier1(fn_id, raw_args, host, tier1)
    }

    /// 受检零堆分配原始入口（验证非异步、无 `sret`、槽数与全形参 `RegTy` 合法性）。
    pub(crate) fn call_raw_with_tier1(
        &mut self,
        fn_id: u32,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        let pslots = {
            let m = self.module.module();
            let f = m.functions.get(fn_id as usize).ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("invalid fn_id F{fn_id}")),
                    Vec::new(),
                )
            })?;
            if (f.fn_flags & crate::jbc::fn_flags::IS_ASYNC) != 0 {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "async function '{}' (F{fn_id}) cannot be invoked via sync call_raw",
                        f.name
                    )),
                    Vec::new(),
                ));
            }
            if f.has_sret {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "sret function '{}' (F{fn_id}) cannot be invoked via call_raw; use Vm::call",
                        f.name
                    )),
                    Vec::new(),
                ));
            }
            if f.ret_reg_ty == RegTy::Str {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "function '{}' (F{fn_id}) returning Str cannot be invoked via call_raw; use Vm::call",
                        f.name
                    )),
                    Vec::new(),
                ));
            }
            f.param_reg_slots as usize
        };
        if raw_args.len() != pslots {
            return Err(VmTrapError::new(
                VmTrap::HostError(format!(
                    "F{fn_id}: expected {pslots} raw arg slots, got {}",
                    raw_args.len()
                )),
                Vec::new(),
            ));
        }
        for (i, &val) in raw_args.iter().enumerate() {
            let rt = self.module.module().functions[fn_id as usize].reg_types[i];
            if let Err(t) = self.validate_raw_arg(rt, val) {
                return Err(VmTrapError::new(t, Vec::new()));
            }
        }
        if self.config.fuel_limit.is_some() {
            self.fuel_remaining = self.config.fuel_limit.unwrap_or(0);
        }
        let res = self.invoke_entry(fn_id, raw_args, host, tier1);
        self.reclaim_dynamic_strings_if_quiescent();
        self.maybe_reset_hot_arena_if_quiescent();
        res
    }

    /// 按 `FnId` 调用任意模块函数（自动处理参数封送、冷态句柄校验与 `sret` 回传；标量/`ColdView` 实参 `<= 16` 槽 0 堆分配）。
    pub(crate) fn call_with_tier1(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<HostVal, VmTrapError> {
        self.call_with_tier1_mode(fn_id, args, host, tier1, false)
    }

    /// 按 `FnId` 调用任意模块函数并始终以结构化 `HostVal` 形式解封 `sret` 聚合返回。
    pub(crate) fn call_structured_with_tier1(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<HostVal, VmTrapError> {
        self.call_with_tier1_mode(fn_id, args, host, tier1, true)
    }

    fn call_with_tier1_mode(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
        force_structured: bool,
    ) -> Result<HostVal, VmTrapError> {
        let (pslots, has_sret, sret_lid, ret_rt) = {
            let m = self.module.module();
            let f = m.functions.get(fn_id as usize).ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("invalid fn_id F{fn_id}")),
                    Vec::new(),
                )
            })?;
            if (f.fn_flags & crate::jbc::fn_flags::IS_ASYNC) != 0 {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "async function '{}' (F{fn_id}) cannot be invoked via sync Vm::call; use spawn_coro",
                        f.name
                    )),
                    Vec::new(),
                ));
            }
            (
                f.param_reg_slots as usize,
                f.has_sret,
                f.sret_layout_id,
                f.ret_reg_ty,
            )
        };

        // 统计宿主侧逻辑实参数量（不含隐藏 sret，且 I128 占 2 槽算 1 参）；<= 16 槽零堆分配
        let saved_stack_top = self.stack_top;
        let saved_root_hot_len = self.root_hot_stack_slots.len();
        let mut small_args = [0u64; 16];
        let mut small_len = 0usize;
        let mut heap_args: Vec<u64> = if pslots > 16 {
            Vec::with_capacity(pslots)
        } else {
            Vec::new()
        };
        macro_rules! push_marshaled {
            ($v:expr) => {{
                let val: u64 = $v;
                if pslots <= 16 {
                    small_args[small_len] = val;
                    small_len += 1;
                } else {
                    heap_args.push(val);
                }
            }};
        }
        let mut sret_stack_info: Option<(usize, usize)> = None;

        let marshal_res: Result<(), VmTrapError> = (|| {
            let mut slot_i = 0usize;
            if has_sret {
                let (sz, al, has_hot) = {
                    let sret_lay = &self.module.module().layouts[sret_lid as usize];
                    (
                        sret_lay.size as usize,
                        (sret_lay.align as usize).max(1),
                        sret_lay.contains_hot_handle(),
                    )
                };
                let off = self
                    .alloc_temp_stack(sz, al)
                    .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                sret_stack_info = Some((off, sz));
                if has_hot {
                    self.root_hot_stack_slots.push((off, sret_lid));
                }
                push_marshaled!(encode_ptr(REGION_STACK, off));
                slot_i = 1;
            }

            let mut arg_idx = 0usize;
            while slot_i < pslots {
                let rt = self.module.module().functions[fn_id as usize].reg_types[slot_i];
                let Some(arg) = args.get(arg_idx) else {
                    return Err(VmTrapError::new(
                        VmTrap::HostError(format!("F{fn_id}: missing arg #{arg_idx}")),
                        Vec::new(),
                    ));
                };
                arg_idx += 1;

                match (rt, arg) {
                    (RegTy::StateView(lid), VmArg::ColdView(ch)) => {
                        let expected = self.cold_schema_by_layout.get(&lid);
                        let ok = match expected {
                            Some((exp_name, exp_hash)) => {
                                ch.canonical_name == *exp_name
                                    && ch.schema_hash == *exp_hash
                                    && ch
                                        .offset
                                        .checked_add(ch.size)
                                        .is_some_and(|end| end <= self.cold_mem.len())
                            }
                            None => false,
                        };
                        if !ok {
                            return Err(VmTrapError::new(
                                VmTrap::ColdSchemaMismatch(format!(
                                    "ColdHandle('{}') != StateView(L{lid})",
                                    ch.canonical_name
                                )),
                                Vec::new(),
                            ));
                        }
                        push_marshaled!(encode_ptr(REGION_COLD, ch.offset));
                        slot_i += 1;
                    }
                    (RegTy::StateView(lid), VmArg::Val(hv)) => {
                        let b = self
                            .marshal_host_val_to_layout(lid, hv)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        let align =
                            (self.module.module().layouts[lid as usize].align as usize).max(1);
                        let off = self
                            .alloc_temp_stack(b.len(), align)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        self.stack_mem[off..off + b.len()].copy_from_slice(&b);
                        push_marshaled!(encode_ptr(REGION_STACK, off));
                        slot_i += 1;
                    }
                    (RegTy::I128Lo, VmArg::Val(HostVal::I128(v))) => {
                        let bits = *v as u128;
                        push_marshaled!(bits as u64);
                        push_marshaled!((bits >> 64) as u64);
                        slot_i += 2;
                    }
                    (RegTy::ConstPtr(lid) | RegTy::MutPtr(lid), VmArg::Val(hv)) => {
                        let b = self
                            .marshal_host_val_to_layout(lid, hv)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        let (align, has_hot) = {
                            let lay = &self.module.module().layouts[lid as usize];
                            ((lay.align as usize).max(1), lay.contains_hot_handle())
                        };
                        let off = self
                            .alloc_temp_stack(b.len(), align)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        self.stack_mem[off..off + b.len()].copy_from_slice(&b);
                        if has_hot {
                            self.root_hot_stack_slots.push((off, lid));
                        }
                        push_marshaled!(encode_ptr(REGION_STACK, off));
                        slot_i += 1;
                    }
                    (
                        RegTy::Slice(elid),
                        VmArg::Val(HostVal::SliceBytes {
                            elem_stride,
                            len,
                            data,
                        }),
                    ) => {
                        let (el_size, el_align, exp_stride, el_has_hot) = {
                            let el = &self.module.module().layouts[elid as usize];
                            let al = (el.align as usize).max(1);
                            let st = align_up_usize(el.size as usize, al).unwrap_or(0);
                            (el.size as usize, al, st, el.contains_hot_handle())
                        };
                        if *elem_stride != exp_stride || data.len() != len.saturating_mul(exp_stride)
                        {
                            return Err(VmTrapError::new(
                                VmTrap::HostError("SliceBytes stride/len mismatch".to_string()),
                                Vec::new(),
                            ));
                        }
                        for i in 0..*len {
                            let eslice = &data[i * exp_stride..i * exp_stride + el_size];
                            self.validate_external_bytes(elid, eslice)
                                .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        }
                        let off = self
                            .alloc_temp_stack(data.len(), el_align)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        self.stack_mem[off..off + data.len()].copy_from_slice(data);
                        if el_has_hot {
                            for i in 0..*len {
                                self.root_hot_stack_slots.push((off + i * exp_stride, elid));
                            }
                        }
                        push_marshaled!(encode_slice(REGION_STACK, *len, off));
                        slot_i += 1;
                    }
                    (rt, VmArg::Val(hv)) => {
                        let raw = self
                            .marshal_scalar_host_val(rt, hv)
                            .map_err(|msg| VmTrapError::new(VmTrap::HostError(msg), Vec::new()))?;
                        push_marshaled!(raw);
                        slot_i += 1;
                    }
                    _ => {
                        return Err(VmTrapError::new(
                            VmTrap::HostError(format!("arg #{arg_idx} incompatible with {rt:?}")),
                            Vec::new(),
                        ));
                    }
                }
            }
            if arg_idx != args.len() {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "F{fn_id}: too many args (expected {arg_idx}, found {})",
                        args.len()
                    )),
                    Vec::new(),
                ));
            }
            Ok(())
        })();

        if let Err(e) = marshal_res {
            self.root_hot_stack_slots.truncate(saved_root_hot_len);
            self.stack_top = saved_stack_top;
            self.reclaim_dynamic_strings_if_quiescent();
            self.maybe_reset_hot_arena_if_quiescent();
            return Err(e);
        }

        if self.config.fuel_limit.is_some() {
            self.fuel_remaining = self.config.fuel_limit.unwrap_or(0);
        }

        let init_slice: &[u64] = if pslots <= 16 {
            &small_args[..small_len]
        } else {
            &heap_args
        };
        let res = self.invoke_entry(fn_id, init_slice, host, tier1);
        let out = match res {
            Ok(raw_ret) => {
                if let Some((off, sz)) = sret_stack_info {
                    let bytes = self.stack_mem[off..off + sz].to_vec();
                    let unmarshaled = if force_structured {
                        self.unmarshal_layout_structured(sret_lid, &bytes)
                    } else {
                        self.unmarshal_layout_to_host_val(sret_lid, &bytes)
                    };
                    unmarshaled.map_err(|t| VmTrapError::new(t, Vec::new()))
                } else {
                    self.unmarshal_scalar_ret(ret_rt, raw_ret)
                        .map_err(|t| VmTrapError::new(t, Vec::new()))
                }
            }
            Err(e) => Err(e),
        };
        self.root_hot_stack_slots.truncate(saved_root_hot_len);
        self.stack_top = saved_stack_top;
        self.reclaim_dynamic_strings_if_quiescent();
        self.maybe_reset_hot_arena_if_quiescent();
        out
    }

    pub(crate) fn alloc_temp_stack(&mut self, size: usize, align: usize) -> Result<usize, VmTrap> {
        let aligned = align_up_usize(self.stack_top, align.max(1)).ok_or(VmTrap::StackOverflow)?;
        let end = aligned.checked_add(size).ok_or(VmTrap::StackOverflow)?;
        if end > self.stack_mem.len() {
            return Err(VmTrap::StackOverflow);
        }
        if size > 0 {
            self.stack_mem[aligned..end].fill(0);
        }
        self.stack_top = end;
        Ok(aligned)
    }

    pub(crate) fn marshal_scalar_host_val(&mut self, rt: RegTy, hv: &HostVal) -> Result<u64, String> {
        match (rt, hv) {
            (RegTy::Void, HostVal::Unit) => Ok(0),
            (RegTy::Bool, HostVal::Bool(b)) => Ok(u64::from(*b)),
            (RegTy::I8, HostVal::I8(v)) => Ok((*v as i64) as u64),
            (RegTy::I16, HostVal::I16(v)) => Ok((*v as i64) as u64),
            (RegTy::I32, HostVal::I32(v)) => Ok((*v as i64) as u64),
            (RegTy::I64, HostVal::I64(v)) => Ok(*v as u64),
            (RegTy::U8, HostVal::U8(v)) => Ok(*v as u64),
            (RegTy::U16, HostVal::U16(v)) => Ok(*v as u64),
            (RegTy::U32, HostVal::U32(v)) => Ok(*v as u64),
            (RegTy::U64, HostVal::U64(v)) => Ok(*v),
            (RegTy::Str, HostVal::Str(s)) => self
                .intern_dynamic_str_checked(s.clone())
                .map_err(|t| format!("{t:?}")),
            (RegTy::HotHandle(lid), HostVal::HotHandle(h)) => {
                self.hot_heap
                    .validate_handle(*h, Some(lid))
                    .map_err(|t| format!("{t:?}"))?;
                Ok(*h)
            }
            _ => Err(format!("scalar arg type mismatch (expected {rt:?}, got {hv:?})")),
        }
    }

    pub(crate) fn unmarshal_scalar_ret(&self, rt: RegTy, raw: RawRet) -> Result<HostVal, VmTrap> {
        match (rt, raw) {
            (RegTy::Void, RawRet::Void) => Ok(HostVal::Unit),
            (RegTy::Bool, RawRet::Val(v)) => Ok(HostVal::Bool(v != 0)),
            (RegTy::I8, RawRet::Val(v)) => Ok(HostVal::I8(v as i8)),
            (RegTy::I16, RawRet::Val(v)) => Ok(HostVal::I16(v as i16)),
            (RegTy::I32, RawRet::Val(v)) => Ok(HostVal::I32(v as i32)),
            (RegTy::I64, RawRet::Val(v)) => Ok(HostVal::I64(v as i64)),
            (RegTy::U8, RawRet::Val(v)) => Ok(HostVal::U8(v as u8)),
            (RegTy::U16, RawRet::Val(v)) => Ok(HostVal::U16(v as u16)),
            (RegTy::U32, RawRet::Val(v)) => Ok(HostVal::U32(v as u32)),
            (RegTy::U64, RawRet::Val(v)) => Ok(HostVal::U64(v)),
            (RegTy::I128Lo, RawRet::I128(lo, hi)) => Ok(HostVal::I128(combine_i128(lo, hi))),
            (RegTy::Str, RawRet::Val(h)) => {
                let s = self
                    .strings
                    .get(h as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .clone();
                Ok(HostVal::Str(s))
            }
            (RegTy::HotHandle(lid), RawRet::Val(h)) => {
                self.hot_heap.validate_handle(h, Some(lid))?;
                Ok(HostVal::HotHandle(h))
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    /// 受配额保护的运行期动态字符串驻留（防 `StrConcat`/`Debug`/`Json`/宿主封送循环 OOM）。
    pub(crate) fn intern_dynamic_str_checked(&mut self, s: String) -> Result<u64, VmTrap> {
        Self::intern_dynamic_str_checked_parts(
            &mut self.strings,
            self.const_string_count,
            &mut self.dynamic_str_bytes,
            &mut self.stats,
            s,
        )
    }

    /// 供分字段借用路径直接调用的受配额动态字符串驻留辅助。
    pub(crate) fn intern_dynamic_str_checked_parts(
        strings: &mut Vec<String>,
        const_string_count: usize,
        dynamic_str_bytes: &mut usize,
        stats: &mut VmStats,
        s: String,
    ) -> Result<u64, VmTrap> {
        const MAX_DYNAMIC_STRINGS: usize = 1_000_000;
        const MAX_DYNAMIC_STR_BYTES: usize = 256 * 1024 * 1024;
        if s.is_empty() {
            return Ok(0);
        }
        if s.len() > crate::derive_codec::MAX_SINGLE_STR_BYTES {
            return Err(VmTrap::HostError(format!(
                "string length {} exceeds single-string limit {}",
                s.len(),
                crate::derive_codec::MAX_SINGLE_STR_BYTES
            )));
        }
        let dyn_count = strings.len().saturating_sub(const_string_count);
        if dyn_count >= MAX_DYNAMIC_STRINGS
            || dynamic_str_bytes.saturating_add(s.len()) > MAX_DYNAMIC_STR_BYTES
        {
            return Err(VmTrap::HostError(
                "string arena limit exceeded".to_string(),
            ));
        }
        let h = strings.len() as u64;
        *dynamic_str_bytes = dynamic_str_bytes.saturating_add(s.len());
        strings.push(s);
        stats.dynamic_str_allocs = stats.dynamic_str_allocs.saturating_add(1);
        Ok(h)
    }

    /// 顶层静默期动态字符串回收：无同上下文挂起协程时 `O(1)` 截断；存在常驻挂起协程且达到阈值时执行精确 Mark-Compact 压缩。
    pub(crate) fn reclaim_dynamic_strings_if_quiescent(&mut self) {
        const COMPACT_TRIGGER_BYTES: usize = 4 * 1024 * 1024;
        const COMPACT_TRIGGER_COUNT: usize = 16_384;

        if self.call_depth != 0
            || self.active_handler.is_some()
            || self.strings.len() <= self.const_string_count
        {
            return;
        }

        let in_hotfix = self.in_hotfix_slot;
        let has_matching_coro = self.coro_pool.iter().any(|slot| {
            slot.instance.as_ref().is_some_and(|inst| {
                matches!(
                    (in_hotfix, inst.origin_slot),
                    (false, CoroSlotOrigin::Base) | (true, CoroSlotOrigin::Hotfix { .. })
                )
            })
        });

        if !has_matching_coro {
            self.strings.truncate(self.const_string_count);
            self.dynamic_str_bytes = 0;
            return;
        }

        let dyn_count = self.strings.len() - self.const_string_count;
        if self.dynamic_str_bytes < COMPACT_TRIGGER_BYTES && dyn_count < COMPACT_TRIGGER_COUNT {
            return;
        }

        // Mark：精确扫描归属当前上下文的全部存活挂起协程中的 `Str` 根句柄
        let base_idx = self.const_string_count;
        let total_len = self.strings.len();
        let mut live = vec![false; dyn_count];
        {
            let m = self.module.module();
            for slot in &self.coro_pool {
                let Some(ref inst) = slot.instance else {
                    continue;
                };
                let matches_ctx = matches!(
                    (in_hotfix, inst.origin_slot),
                    (false, CoroSlotOrigin::Base) | (true, CoroSlotOrigin::Hotfix { .. })
                );
                if !matches_ctx {
                    continue;
                }
                for fr in &inst.frames {
                    let Some(func) = m.functions.get(fr.f_idx) else {
                        continue;
                    };
                    for (r_idx, &rt) in func.reg_types.iter().enumerate() {
                        if rt == RegTy::Str {
                            if let Some(&h) = inst.reg_stack.get(fr.reg_base + r_idx) {
                                let hu = h as usize;
                                if hu >= base_idx && hu < total_len {
                                    live[hu - base_idx] = true;
                                }
                            }
                        }
                    }
                    for fslot in &func.frame_slots {
                        if m.layouts
                            .get(fslot.layout_id as usize)
                            .is_some_and(TypeLayout::contains_str)
                        {
                            if let Some(abs_off) = fr.frame_base.checked_add(fslot.offset as usize) {
                                mark_str_roots_in_mem(
                                    &m.layouts,
                                    fslot.layout_id,
                                    &inst.stack_mem,
                                    abs_off,
                                    0,
                                    base_idx,
                                    total_len,
                                    &mut live,
                                );
                            }
                        }
                    }
                }
                if let Some((off, _sz, lid)) = inst.root_sret {
                    if m.layouts.get(lid as usize).is_some_and(TypeLayout::contains_str) {
                        mark_str_roots_in_mem(
                            &m.layouts,
                            lid,
                            &inst.stack_mem,
                            off,
                            0,
                            base_idx,
                            total_len,
                            &mut live,
                        );
                    }
                }
                for node in &inst.handler_nodes {
                    if let Some(eh) = m.effect_handlers.get(node.handler_id as usize) {
                        for (k, &cty) in eh.capture_reg_tys.iter().enumerate() {
                            if cty == RegTy::Str {
                                if let Some(&h) = node.captures.get(k) {
                                    let hu = h as usize;
                                    if hu >= base_idx && hu < total_len {
                                        live[hu - base_idx] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 构建新旧句柄重映射表，若全数存活则跳过紧缩
        let mut remap = vec![0u64; dyn_count];
        let mut write_idx = base_idx;
        for i in 0..dyn_count {
            if live[i] {
                remap[i] = write_idx as u64;
                write_idx += 1;
            }
        }
        if write_idx == total_len {
            return;
        }

        // Remap：原地更新所有归属匹配挂起协程的 `Str` 根引用
        {
            let m = self.module.module();
            for slot in &mut self.coro_pool {
                let Some(ref mut inst) = slot.instance else {
                    continue;
                };
                let matches_ctx = matches!(
                    (in_hotfix, inst.origin_slot),
                    (false, CoroSlotOrigin::Base) | (true, CoroSlotOrigin::Hotfix { .. })
                );
                if !matches_ctx {
                    continue;
                }
                for fr in &inst.frames {
                    let Some(func) = m.functions.get(fr.f_idx) else {
                        continue;
                    };
                    for (r_idx, &rt) in func.reg_types.iter().enumerate() {
                        if rt == RegTy::Str {
                            if let Some(cell) = inst.reg_stack.get_mut(fr.reg_base + r_idx) {
                                let hu = *cell as usize;
                                if hu >= base_idx && hu < total_len {
                                    *cell = remap[hu - base_idx];
                                }
                            }
                        }
                    }
                    for fslot in &func.frame_slots {
                        if m.layouts
                            .get(fslot.layout_id as usize)
                            .is_some_and(TypeLayout::contains_str)
                        {
                            if let Some(abs_off) = fr.frame_base.checked_add(fslot.offset as usize) {
                                remap_str_roots_in_mem(
                                    &m.layouts,
                                    fslot.layout_id,
                                    &mut inst.stack_mem,
                                    abs_off,
                                    0,
                                    base_idx,
                                    total_len,
                                    &remap,
                                );
                            }
                        }
                    }
                }
                if let Some((off, _sz, lid)) = inst.root_sret {
                    if m.layouts.get(lid as usize).is_some_and(TypeLayout::contains_str) {
                        remap_str_roots_in_mem(
                            &m.layouts,
                            lid,
                            &mut inst.stack_mem,
                            off,
                            0,
                            base_idx,
                            total_len,
                            &remap,
                        );
                    }
                }
                for node in &mut inst.handler_nodes {
                    if let Some(eh) = m.effect_handlers.get(node.handler_id as usize) {
                        for (k, &cty) in eh.capture_reg_tys.iter().enumerate() {
                            if cty == RegTy::Str {
                                if let Some(cell) = node.captures.get_mut(k) {
                                    let hu = *cell as usize;
                                    if hu >= base_idx && hu < total_len {
                                        *cell = remap[hu - base_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compact：原地前移存活字符串并重算精确字节占用
        let mut new_bytes = 0usize;
        let mut dst_i = base_idx;
        for (src_off, &is_live) in live.iter().enumerate() {
            if is_live {
                let src_i = base_idx + src_off;
                if dst_i != src_i {
                    let moved = std::mem::take(&mut self.strings[src_i]);
                    new_bytes = new_bytes.saturating_add(moved.len());
                    self.strings[dst_i] = moved;
                } else {
                    new_bytes = new_bytes.saturating_add(self.strings[dst_i].len());
                }
                dst_i += 1;
            }
        }
        self.strings.truncate(dst_i);
        self.dynamic_str_bytes = new_bytes;
    }

    /// 返回只读常量字符串池长度（供常驻零泄漏测试核验）。
    pub fn const_string_count(&self) -> usize {
        self.const_string_count
    }

    /// 返回当前字符串池总长度（含只读常量池与运行期动态串，供常驻静默回收测试核验）。
    pub fn string_pool_len(&self) -> usize {
        self.strings.len()
    }

    /// 返回当前动态字符串池占用字节数。
    pub fn dynamic_str_bytes(&self) -> usize {
        self.dynamic_str_bytes
    }

    pub(crate) fn invoke_entry(
        &mut self,
        fn_id: u32,
        init_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        let check_fuel = self.config.fuel_limit.is_some();
        let track_stats = self.config.track_stats;
        if !track_stats {
            if let Some(eng) = self.maybe_promote_tier1(fn_id as usize, tier1) {
                return eng
                    .execute_sync(self, fn_id as usize, init_args, host)
                    .map_err(|e| *e);
            }
        }
        if track_stats {
            self.exec_fn_dispatch_stats(fn_id, init_args, check_fuel, host, tier1)
        } else if check_fuel {
            self.exec_fn_dispatch::<true>(fn_id, init_args, host, tier1)
                .map_err(|e| *e)
        } else {
            self.exec_fn_dispatch::<false>(fn_id, init_args, host, tier1)
                .map_err(|e| *e)
        }
    }

    fn exec_fn_dispatch_stats(
        &mut self,
        fn_id: u32,
        init_args: &[u64],
        check_fuel: bool,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        if self.call_depth >= self.config.max_call_depth {
            return Err(VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        let f_idx = fn_id as usize;
        let Some(fm) = self.fast_fns.get(f_idx) else {
            return Err(VmTrapError {
                trap: VmTrap::Unreachable,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        };
        let num_regs = fm.num_regs;
        let frame_bytes = fm.frame_bytes;
        let saved_reg_top = self.reg_top;
        let saved_stack_top = self.stack_top;
        let new_reg_top = saved_reg_top
            .checked_add(num_regs.max(1))
            .ok_or_else(|| VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            })?;
        if new_reg_top > self.config.max_regs_total
            || saved_reg_top.saturating_add(256) > self.reg_stack.len()
        {
            return Err(VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        let frame_base = if frame_bytes > 0 {
            let aligned = align_up_usize(saved_stack_top, 16).ok_or_else(|| VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            })?;
            let new_stack_top = aligned
                .checked_add(frame_bytes)
                .ok_or_else(|| VmTrapError {
                    trap: VmTrap::StackOverflow,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                })?;
            if new_stack_top > self.stack_mem.len() {
                return Err(VmTrapError {
                    trap: VmTrap::StackOverflow,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                });
            }
            self.stack_mem[aligned..new_stack_top].fill(0);
            self.stack_top = new_stack_top;
            aligned
        } else {
            saved_stack_top
        };
        if !init_args.is_empty() {
            self.reg_stack[saved_reg_top..saved_reg_top + init_args.len()]
                .copy_from_slice(init_args);
        }
        if init_args.len() < num_regs {
            self.reg_stack[saved_reg_top + init_args.len()..saved_reg_top + num_regs].fill(0);
        }
        self.reg_top = new_reg_top;
        self.call_depth += 1;
        if self.config.enable_hot_counters {
            if let Some(c) = self.hot_counters.get_mut(f_idx) {
                *c = c.saturating_add(1);
            }
        }
        self.stats.calls_executed = self.stats.calls_executed.saturating_add(1);
        if self.stack_top > self.stats.peak_stack_bytes {
            self.stats.peak_stack_bytes = self.stack_top;
        }
        if self.call_depth > self.stats.peak_call_depth {
            self.stats.peak_call_depth = self.call_depth;
        }
        let saved_handler_len = self.handler_nodes.len();
        let saved_active_handler = self.active_handler;
        let saved_hot_frames_len = self.active_hot_frames.len();
        if self.fast_fns[f_idx].uses_hot_handles {
            self.active_hot_frames.push(ActiveHotFrame {
                is_hotfix_slot: self.in_hotfix_slot,
                fn_id: f_idx,
                reg_base: saved_reg_top,
                frame_base,
            });
        }
        let res = self.exec_frame_wide(
            f_idx,
            saved_reg_top,
            num_regs,
            frame_base,
            check_fuel,
            true,
            host,
            tier1,
        );
        self.active_hot_frames.truncate(saved_hot_frames_len);
        self.call_depth -= 1;
        self.reg_top = saved_reg_top;
        self.stack_top = saved_stack_top;
        self.active_handler = saved_active_handler;
        if self.handler_nodes.len() > saved_handler_len {
            self.handler_nodes.truncate(saved_handler_len);
        }
        res
    }

    #[cold]
    #[inline(never)]
    fn trap_boxed(trap: VmTrap) -> Box<VmTrapError> {
        Box::new(VmTrapError::new(trap, Vec::new()))
    }

    fn exec_fn_dispatch<const CHECK_FUEL: bool>(
        &mut self,
        fn_id: u32,
        init_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        if self.call_depth >= self.config.max_call_depth {
            return Err(Self::trap_boxed(VmTrap::StackOverflow));
        }
        let f_idx = fn_id as usize;
        let (num_regs, frame_bytes) = {
            let f = self
                .module
                .module()
                .functions
                .get(f_idx)
                .ok_or_else(|| Self::trap_boxed(VmTrap::Unreachable))?;
            (f.reg_types.len(), f.frame_mem_bytes as usize)
        };

        let saved_reg_top = self.reg_top;
        let saved_stack_top = self.stack_top;
        let reg_alloc = num_regs.max(1);
        let new_reg_top = saved_reg_top
            .checked_add(reg_alloc)
            .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
        // 保证快速路径拥有 256 槽安全窗口
        if new_reg_top > self.config.max_regs_total
            || saved_reg_top.saturating_add(256) > self.reg_stack.len()
        {
            return Err(Self::trap_boxed(VmTrap::StackOverflow));
        }

        // 栈内存按 16 字节对齐分配并在 frame_mem_bytes > 0 时强制全量清零防残留伪造（闭环 C-02）
        let frame_base = if frame_bytes > 0 {
            let aligned = align_up_usize(saved_stack_top, 16)
                .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
            let new_stack_top = aligned
                .checked_add(frame_bytes)
                .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
            if new_stack_top > self.stack_mem.len() {
                return Err(Self::trap_boxed(VmTrap::StackOverflow));
            }
            self.stack_mem[aligned..new_stack_top].fill(0);
            self.stack_top = new_stack_top;
            aligned
        } else {
            saved_stack_top
        };

        // 拷贝入口实参到新帧 [0..init_args.len())，并清零剩余寄存器防跨帧残留
        if !init_args.is_empty() {
            self.reg_stack[saved_reg_top..saved_reg_top + init_args.len()]
                .copy_from_slice(init_args);
        }
        if init_args.len() < num_regs {
            self.reg_stack[saved_reg_top + init_args.len()..saved_reg_top + num_regs].fill(0);
        }
        self.reg_top = new_reg_top;
        self.call_depth += 1;

        if self.config.enable_hot_counters
            && !matches!(self.config.exec_tier, ExecutionTier::Tiered { .. })
        {
            if let Some(c) = self.hot_counters.get_mut(f_idx) {
                *c = c.saturating_add(1);
            }
        }

        let saved_handler_len = self.handler_nodes.len();
        let saved_active_handler = self.active_handler;
        let saved_hot_frames_len = self.active_hot_frames.len();
        if self.fast_fns[f_idx].uses_hot_handles {
            self.active_hot_frames.push(ActiveHotFrame {
                is_hotfix_slot: self.in_hotfix_slot,
                fn_id: f_idx,
                reg_base: saved_reg_top,
                frame_base,
            });
        }
        let res = if num_regs <= 256 {
            self.exec_frame_fast::<CHECK_FUEL>(f_idx, saved_reg_top, frame_base, host, tier1)
        } else {
            self.exec_frame_wide(
                f_idx,
                saved_reg_top,
                num_regs,
                frame_base,
                CHECK_FUEL,
                false,
                host,
                tier1,
            )
            .map_err(Box::new)
        };

        self.active_hot_frames.truncate(saved_hot_frames_len);
        self.call_depth -= 1;
        self.reg_top = saved_reg_top;
        self.stack_top = saved_stack_top;
        self.active_handler = saved_active_handler;
        if self.handler_nodes.len() > saved_handler_len {
            self.handler_nodes.truncate(saved_handler_len);
        }
        res
    }

    fn exec_frame_fast<const CHECK_FUEL: bool>(
        &mut self,
        f_idx: usize,
        reg_base: usize,
        frame_base: usize,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        self.run_loop_fast_pinned::<CHECK_FUEL>(f_idx, reg_base, frame_base, host, tier1)
    }

    #[cold]
    #[inline(never)]
    fn wrap_trap_at(&self, f_idx: usize, trap: VmTrap, pc: usize) -> Box<VmTrapError> {
        let f = &self.module.module().functions[f_idx];
        let is_oof = matches!(trap, VmTrap::OutOfFuel);
        let mut err = VmTrapError::new(
            trap,
            vec![TrapFrame {
                fn_name: f.name.clone(),
                file: f.file.clone(),
                line: f.lookup_line(pc),
                pc,
            }],
        );
        if is_oof {
            err.fuel_limit = self.config.fuel_limit;
        }
        Box::new(err)
    }

    #[cold]
    #[inline(never)]
    fn wrap_oob_at(&self, f_idx: usize, idx: u64, len: u64, pc: usize) -> Box<VmTrapError> {
        let mut e = self.wrap_trap_at(f_idx, VmTrap::IndexOutOfBounds, pc);
        e.index_oob = Some((idx, len));
        e
    }

    #[cold]
    #[inline(never)]
    fn append_frame_at(&self, f_idx: usize, mut err: Box<VmTrapError>, pc: usize) -> Box<VmTrapError> {
        let f = &self.module.module().functions[f_idx];
        err.backtrace.push(TrapFrame {
            fn_name: f.name.clone(),
            file: f.file.clone(),
            line: f.lookup_line(pc),
            pc,
        });
        err
    }

    #[cold]
    #[inline(never)]
    fn charge_fuel_at(
        &mut self,
        f_idx: usize,
        since_safepoint: &mut u64,
        pc: usize,
    ) -> Result<(), Box<VmTrapError>> {
        let cost = (*since_safepoint).max(1);
        *since_safepoint = 0;
        if self.fuel_remaining < cost {
            self.fuel_remaining = 0;
            let mut e = self.wrap_trap_at(f_idx, VmTrap::OutOfFuel, pc);
            e.fuel_limit = self.config.fuel_limit;
            return Err(e);
        }
        self.fuel_remaining -= cost;
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_cold_op_at(
        &mut self,
        f_idx: usize,
        reg_base: usize,
        frame_base: usize,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
        op: u8,
        ins: u64,
        pc: usize,
    ) -> Result<(), Box<VmTrapError>> {
        let num_regs = self.fast_fns[f_idx].num_regs;
        let mut ctx = FrameCtx {
            vm: self,
            f_idx,
            reg_base,
            frame_base,
            host,
            tier1,
        };
        ctx.exec_non_branch_op(op, ins, pc, num_regs).map_err(Box::new)
    }

    /// 极速安全分发循环（`<= 256` 寄存器函数）：
    /// 将 `code` / `meta` / `regs: &mut [u64; 256]` / `stack_mem` / `cold_mem` 固定于寄存器切片，
    /// 消除寄存器边界检查与元数据多次查表，并全内联 `VariantLoadField` / `VariantStoreField` / `CopyBytes`。
    fn run_loop_fast_pinned<const CHECK_FUEL: bool>(
        &mut self,
        f_idx: usize,
        reg_base: usize,
        frame_base: usize,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        let mut pc: usize = 0;
        let mut since_safepoint: u64 = 0;

        let mut code: &[u64] = &self.module.module().functions[f_idx].code;
        let mut meta: &[u64] = &self.fast_fns[f_idx].meta;
        let mut const64: &[u64] = &self.module.module().const64;
        let mut jump_tables: &[Vec<u32>] = &self.module.module().jump_tables;
        let mut cold_mem: &[u8] = &self.cold_mem;
        let mut stack_mem: &mut [u8] = &mut self.stack_mem;
        let mut regs: &mut [u64; 256] = (&mut self.reg_stack[reg_base..reg_base + 256])
            .try_into()
            .unwrap();
        let mut strings_len: usize = self.strings.len();

        loop {
            let Some(&ins) = code.get(pc) else {
                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
            };
            if CHECK_FUEL {
                since_safepoint = since_safepoint.saturating_add(1);
            }

            let op = (ins >> 56) as u8;
            match op {
                // ---- 超热 64 位整数与定点算术 ----
                0x10 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    match va.checked_add(vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x11 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    match va.checked_sub(vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x12 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    match va.checked_mul(vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x13 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    if vb == 0 {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::DivByZero, pc));
                    }
                    match va.checked_div(vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x14 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    if vb == 0 {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::DivByZero, pc));
                    }
                    match va.checked_rem(vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x15 => {
                    let (aux, dst, a, _) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    match va.checked_neg() {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, i64_ovf_trap(aux), pc)),
                    }
                }
                0x16 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    match regs[(a as u8) as usize].checked_add(regs[(b as u8) as usize]) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, VmTrap::IntOverflow, pc)),
                    }
                }
                0x17 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    match regs[(a as u8) as usize].checked_sub(regs[(b as u8) as usize]) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, VmTrap::IntOverflow, pc)),
                    }
                }
                0x18 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    match regs[(a as u8) as usize].checked_mul(regs[(b as u8) as usize]) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, VmTrap::IntOverflow, pc)),
                    }
                }
                0x19 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let vb = regs[(b as u8) as usize];
                    if vb == 0 {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::DivByZero, pc));
                    }
                    regs[(dst as u8) as usize] = regs[(a as u8) as usize] / vb;
                    pc += 1;
                }
                0x1A => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let vb = regs[(b as u8) as usize];
                    if vb == 0 {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::DivByZero, pc));
                    }
                    regs[(dst as u8) as usize] = regs[(a as u8) as usize] % vb;
                    pc += 1;
                }
                0x1B => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    match fast_mul_price_qty(va, vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, VmTrap::FixedOverflow, pc)),
                    }
                }
                0x1C => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    match fast_mul_fixed_bps(va, vb) {
                        Some(r) => {
                            regs[(dst as u8) as usize] = r as u64;
                            pc += 1;
                        }
                        None => return Err(self.wrap_trap_at(f_idx, VmTrap::FixedOverflow, pc)),
                    }
                }

                // ---- 寄存器搬运、常量与只读视图透传 ----
                0x01 | 0x09 | 0x0A => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    regs[(dst as u8) as usize] = regs[(a as u8) as usize];
                    pc += 1;
                }
                0x03 | 0x05 => {
                    let (_, dst, imm) = dec_ri(ins);
                    regs[(dst as u8) as usize] = imm as u64;
                    pc += 1;
                }
                0x08 => {
                    let (_, dst, idx) = dec_ri(ins);
                    if (idx as usize) >= strings_len {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    regs[(dst as u8) as usize] = idx as u64;
                    pc += 1;
                }
                0x04 => {
                    let (_, dst, imm) = dec_ri(ins);
                    regs[(dst as u8) as usize] = ((imm as i32) as i64) as u64;
                    pc += 1;
                }
                0x06 => {
                    let (_, dst, idx) = dec_ri(ins);
                    let Some(&v) = const64.get(idx as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    regs[(dst as u8) as usize] = v;
                    pc += 1;
                }

                // ---- 比较与控制流 ----
                0x32 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let res = eval_cmp_i64(
                        aux,
                        regs[(a as u8) as usize] as i64,
                        regs[(b as u8) as usize] as i64,
                    );
                    regs[(dst as u8) as usize] = u64::from(res);
                    pc += 1;
                }
                0x33 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let res = eval_cmp_u64(
                        aux,
                        regs[(a as u8) as usize],
                        regs[(b as u8) as usize],
                    );
                    regs[(dst as u8) as usize] = u64::from(res);
                    pc += 1;
                }
                0x40 => {
                    let (_, _, imm) = dec_ri(ins);
                    let Some(target) = rel_target(pc, imm as i32) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if CHECK_FUEL && target <= pc {
                        self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                        code = &self.module.module().functions[f_idx].code;
                        meta = &self.fast_fns[f_idx].meta;
                        const64 = &self.module.module().const64;
                        jump_tables = &self.module.module().jump_tables;
                        cold_mem = &self.cold_mem;
                        stack_mem = &mut self.stack_mem;
                        regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                            .try_into()
                            .unwrap();
                    }
                    pc = target;
                }
                0x41 => {
                    let (rel, a, _) = dec_br(ins);
                    if regs[(a as u8) as usize] != 0 {
                        let Some(target) = rel_target(pc, rel) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if CHECK_FUEL && target <= pc {
                            self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                            code = &self.module.module().functions[f_idx].code;
                            meta = &self.fast_fns[f_idx].meta;
                            const64 = &self.module.module().const64;
                            jump_tables = &self.module.module().jump_tables;
                            cold_mem = &self.cold_mem;
                            stack_mem = &mut self.stack_mem;
                            regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                .try_into()
                                .unwrap();
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x42 => {
                    let (rel, a, _) = dec_br(ins);
                    if regs[(a as u8) as usize] == 0 {
                        let Some(target) = rel_target(pc, rel) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if CHECK_FUEL && target <= pc {
                            self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                            code = &self.module.module().functions[f_idx].code;
                            meta = &self.fast_fns[f_idx].meta;
                            const64 = &self.module.module().const64;
                            jump_tables = &self.module.module().jump_tables;
                            cold_mem = &self.cold_mem;
                            stack_mem = &mut self.stack_mem;
                            regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                .try_into()
                                .unwrap();
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x43..=0x48 => {
                    let (rel, a, b) = dec_br(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    if eval_cmp_i64(op - 0x43, va, vb) {
                        let Some(target) = rel_target(pc, rel) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if CHECK_FUEL && target <= pc {
                            self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                            code = &self.module.module().functions[f_idx].code;
                            meta = &self.fast_fns[f_idx].meta;
                            const64 = &self.module.module().const64;
                            jump_tables = &self.module.module().jump_tables;
                            cold_mem = &self.cold_mem;
                            stack_mem = &mut self.stack_mem;
                            regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                .try_into()
                                .unwrap();
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x49..=0x4E => {
                    let (rel, a, b) = dec_br(ins);
                    let va = regs[(a as u8) as usize];
                    let vb = regs[(b as u8) as usize];
                    if eval_cmp_u64(op - 0x49, va, vb) {
                        let Some(target) = rel_target(pc, rel) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if CHECK_FUEL && target <= pc {
                            self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                            code = &self.module.module().functions[f_idx].code;
                            meta = &self.fast_fns[f_idx].meta;
                            const64 = &self.module.module().const64;
                            jump_tables = &self.module.module().jump_tables;
                            cold_mem = &self.cold_mem;
                            stack_mem = &mut self.stack_mem;
                            regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                .try_into()
                                .unwrap();
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x4F => {
                    // LoopIncLtI64（先判 va < vb 再安全 +1，I64::MAX 零溢出）
                    let (rel, a, b) = dec_br(ins);
                    let va = regs[(a as u8) as usize] as i64;
                    let vb = regs[(b as u8) as usize] as i64;
                    if va < vb {
                        let next = va.wrapping_add(1);
                        regs[(a as u8) as usize] = next as u64;
                        if next < vb {
                            let Some(target) = rel_target(pc, rel) else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            if CHECK_FUEL && target <= pc {
                                self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                                code = &self.module.module().functions[f_idx].code;
                                meta = &self.fast_fns[f_idx].meta;
                                const64 = &self.module.module().const64;
                                jump_tables = &self.module.module().jump_tables;
                                cold_mem = &self.cold_mem;
                                stack_mem = &mut self.stack_mem;
                                regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                    .try_into()
                                    .unwrap();
                            }
                            pc = target;
                            continue;
                        }
                    }
                    pc += 1;
                }
                0x50 => {
                    // LoopIncLtU64（先判 va < vb 再安全 +1，U64::MAX 零溢出）
                    let (rel, a, b) = dec_br(ins);
                    let va = regs[(a as u8) as usize];
                    let vb = regs[(b as u8) as usize];
                    if va < vb {
                        let next = va.wrapping_add(1);
                        regs[(a as u8) as usize] = next;
                        if next < vb {
                            let Some(target) = rel_target(pc, rel) else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            if CHECK_FUEL && target <= pc {
                                self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                                code = &self.module.module().functions[f_idx].code;
                                meta = &self.fast_fns[f_idx].meta;
                                const64 = &self.module.module().const64;
                                jump_tables = &self.module.module().jump_tables;
                                cold_mem = &self.cold_mem;
                                stack_mem = &mut self.stack_mem;
                                regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                                    .try_into()
                                    .unwrap();
                            }
                            pc = target;
                            continue;
                        }
                    }
                    pc += 1;
                }
                0x51 => {
                    let (_, dst, jt_idx) = dec_ri(ins);
                    let idx = regs[(dst as u8) as usize] as usize;
                    let Some(&t) = jump_tables
                        .get(jt_idx as usize)
                        .and_then(|jt| jt.get(idx))
                    else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let target = t as usize;
                    if CHECK_FUEL && target <= pc {
                        self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                        code = &self.module.module().functions[f_idx].code;
                        meta = &self.fast_fns[f_idx].meta;
                        const64 = &self.module.module().const64;
                        jump_tables = &self.module.module().jump_tables;
                        cold_mem = &self.cold_mem;
                        stack_mem = &mut self.stack_mem;
                        regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                            .try_into()
                            .unwrap();
                    }
                    pc = target;
                }

                // ---- 扁平帧槽指针、零内存、块拷贝与标量直偏移读写 ----
                0x58 => {
                    // FrameSlotPtr（预解码 slot_offset 零查表）
                    let (_, dst, _) = dec_ri(ins);
                    let abs = frame_base + (meta[pc] as usize);
                    regs[(dst as u8) as usize] = encode_ptr(REGION_STACK, abs);
                    pc += 1;
                }
                0x59 | 0x5A => {
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let Ok((region, off)) = decode_ptr(regs[(base as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(new_off) = off.checked_add(off24 as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    regs[(dst as u8) as usize] = encode_ptr(region, new_off);
                    pc += 1;
                }
                0x5D => {
                    // ZeroMem（热路径内联，RI 编码：dst=槽指针寄存器, imm32=清零字节数）
                    let (_, dst, size) = dec_ri(ins);
                    let len = size as usize;
                    let Ok((region, off)) = decode_ptr(regs[(dst as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if region != REGION_STACK {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    let Some(end) = off.checked_add(len) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(buf) = stack_mem.get_mut(off..end) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    buf.fill(0);
                    pc += 1;
                }
                0x5E => {
                    // CopyBytes（热路径内联，B2 状态机转移零冷分发）
                    let (dst_r, src_r, len24) = dec_ptr_off(ins);
                    let len = len24 as usize;
                    if len > 0 {
                        let Ok((dr, doff)) = decode_ptr(regs[(dst_r as u8) as usize]) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        let Ok((sr, soff)) = decode_ptr(regs[(src_r as u8) as usize]) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if dr != REGION_STACK {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                        let (Some(dend), Some(send)) =
                            (doff.checked_add(len), soff.checked_add(len))
                        else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if dend > stack_mem.len() {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                        if sr == REGION_STACK {
                            if send > stack_mem.len() {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            }
                            stack_mem.copy_within(soff..send, doff);
                        } else if sr == REGION_COLD {
                            let Some(src_slice) = cold_mem.get(soff..send) else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            stack_mem[doff..dend].copy_from_slice(src_slice);
                        } else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                    }
                    pc += 1;
                }
                0x60 => {
                    // LoadBoolOff
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let Ok((region, off)) = decode_ptr(regs[(base as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(abs) = off.checked_add(off24 as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let mem: &[u8] = if region == REGION_STACK {
                        stack_mem
                    } else if region == REGION_COLD {
                        cold_mem
                    } else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(&b) = mem.get(abs) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if b > 1 {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    regs[(dst as u8) as usize] = b as u64;
                    pc += 1;
                }
                0x64 | 0x68 => {
                    // LoadI64Off | LoadU64Off
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let Ok((region, off)) = decode_ptr(regs[(base as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(abs) = off.checked_add(off24 as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(end) = abs.checked_add(8) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let mem: &[u8] = if region == REGION_STACK {
                        stack_mem
                    } else if region == REGION_COLD {
                        cold_mem
                    } else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(b) = mem.get(abs..end) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    regs[(dst as u8) as usize] = read_u64_le(b);
                    pc += 1;
                }
                0x6B => {
                    // StoreBoolOff
                    let (val_r, base, off24) = dec_ptr_off(ins);
                    let Ok((region, off)) = decode_ptr(regs[(base as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if region != REGION_STACK {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    let Some(abs) = off.checked_add(off24 as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(slot) = stack_mem.get_mut(abs) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    *slot = u8::from(regs[(val_r as u8) as usize] != 0);
                    pc += 1;
                }
                0x6F | 0x73 => {
                    // StoreI64Off | StoreU64Off
                    let (val_r, base, off24) = dec_ptr_off(ins);
                    let Ok((region, off)) = decode_ptr(regs[(base as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if region != REGION_STACK {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    let Some(abs) = off.checked_add(off24 as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(end) = abs.checked_add(8) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(dst_b) = stack_mem.get_mut(abs..end) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    dst_b.copy_from_slice(&regs[(val_r as u8) as usize].to_le_bytes());
                    pc += 1;
                }

                // ---- 和类型 / 状态机变体标签与字段热路径（预解码零布局查表） ----
                0x78 => {
                    // ReadTag
                    let (_, dst, a, _) = dec_rrr(ins);
                    let Ok((region, off)) = decode_ptr(regs[(a as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let mval = meta[pc];
                    let tb = mval & 0xFF;
                    let vcnt = (mval >> 8) as usize;
                    let mem: &[u8] = if region == REGION_STACK {
                        stack_mem
                    } else if region == REGION_COLD {
                        cold_mem
                    } else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let tag = if tb == 1 {
                        let Some(&b) = mem.get(off) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        b as u64
                    } else if tb == 2 {
                        let Some(b) = off.checked_add(2).and_then(|e| mem.get(off..e)) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        u16::from_le_bytes([b[0], b[1]]) as u64
                    } else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if (tag as usize) >= vcnt {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    regs[(dst as u8) as usize] = tag;
                    pc += 1;
                }
                0x79 => {
                    // InitVariant
                    let (_, dst, var_idx) = dec_ri(ins);
                    let Ok((region, off)) = decode_ptr(regs[(dst as u8) as usize]) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    if region != REGION_STACK {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    let mval = meta[pc];
                    let sz = (mval & 0xFFFF_FFFF) as usize;
                    let tb = mval >> 32;
                    let Some(end) = off.checked_add(sz) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let Some(buf) = stack_mem.get_mut(off..end) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    buf.fill(0);
                    if tb == 1 {
                        let Some(first) = buf.first_mut() else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        *first = var_idx as u8;
                    } else if tb == 2 {
                        let Some(dst_b) = buf.get_mut(0..2) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        dst_b.copy_from_slice(&(var_idx as u16).to_le_bytes());
                    } else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    }
                    pc += 1;
                }
                0x7A => {
                    // VariantStoreField（全内联 + 运行期标签守卫 + 零布局查表）
                    let mval = meta[pc];
                    let leaf_code = ((mval >> 24) & 0xFF) as u8;
                    if (mval & (1u64 << 57)) != 0
                        && matches!(
                            leaf_code,
                            META_LEAF_AGG_COPY | META_LEAF_U64_8B | META_LEAF_STR | META_LEAF_BOOL
                        )
                    {
                        let (src_r, base, var12, _) = dec_ptr_var(ins);
                        let Ok((base_reg, base_off)) = decode_ptr(regs[(base as u8) as usize])
                        else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if base_reg != REGION_STACK {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                        let cur_tag = if (mval & (1u64 << 56)) == 0 {
                            let Some(&b) = stack_mem.get(base_off) else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            b as u64
                        } else {
                            let Some(b) = base_off
                                .checked_add(2)
                                .and_then(|e| stack_mem.get(base_off..e))
                            else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            u16::from_le_bytes([b[0], b[1]]) as u64
                        };
                        if cur_tag != var12 as u64 {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                        let rel_off = (mval & 0x00FF_FFFF) as usize;
                        let Some(abs_off) = base_off.checked_add(rel_off) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        match leaf_code {
                            META_LEAF_U64_8B => {
                                let Some(end) = abs_off.checked_add(8) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                let Some(dst_b) = stack_mem.get_mut(abs_off..end) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                dst_b.copy_from_slice(&regs[(src_r as u8) as usize].to_le_bytes());
                            }
                            META_LEAF_STR => {
                                let h = regs[(src_r as u8) as usize];
                                if (h as usize) >= strings_len {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                }
                                let Some(end) = abs_off.checked_add(8) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                let Some(dst_b) = stack_mem.get_mut(abs_off..end) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                dst_b.copy_from_slice(&h.to_le_bytes());
                            }
                            META_LEAF_BOOL => {
                                let Some(slot) = stack_mem.get_mut(abs_off) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                *slot = u8::from(regs[(src_r as u8) as usize] != 0);
                            }
                            _ => {
                                // META_LEAF_AGG_COPY
                                let fsz = ((mval >> 32) & 0x00FF_FFFF) as usize;
                                if fsz > 0 {
                                    let Ok((sr, soff)) = decode_ptr(regs[(src_r as u8) as usize])
                                    else {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    };
                                    let (Some(dend), Some(send)) =
                                        (abs_off.checked_add(fsz), soff.checked_add(fsz))
                                    else {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    };
                                    if dend > stack_mem.len() {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    }
                                    if sr == REGION_STACK {
                                        if send > stack_mem.len() {
                                            return Err(self.wrap_trap_at(
                                                f_idx,
                                                VmTrap::Unreachable,
                                                pc,
                                            ));
                                        }
                                        stack_mem.copy_within(soff..send, abs_off);
                                    } else if sr == REGION_COLD {
                                        let Some(src_s) = cold_mem.get(soff..send) else {
                                            return Err(self.wrap_trap_at(
                                                f_idx,
                                                VmTrap::Unreachable,
                                                pc,
                                            ));
                                        };
                                        stack_mem[abs_off..dend].copy_from_slice(src_s);
                                    } else {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    }
                                }
                            }
                        }
                        pc += 1;
                    } else {
                        self.exec_cold_op_at(f_idx, reg_base, frame_base, host, tier1, op, ins, pc)?;
                        code = &self.module.module().functions[f_idx].code;
                        meta = &self.fast_fns[f_idx].meta;
                        const64 = &self.module.module().const64;
                        jump_tables = &self.module.module().jump_tables;
                        cold_mem = &self.cold_mem;
                        stack_mem = &mut self.stack_mem;
                        regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                            .try_into()
                            .unwrap();
                        strings_len = self.strings.len();
                        pc += 1;
                    }
                }
                0x7B => {
                    // VariantLoadField（全内联 + 运行期标签守卫 + 零布局查表）
                    let mval = meta[pc];
                    let leaf_code = ((mval >> 24) & 0xFF) as u8;
                    if (mval & (1u64 << 57)) != 0
                        && matches!(
                            leaf_code,
                            META_LEAF_AGG_COPY
                                | META_LEAF_U64_8B
                                | META_LEAF_STR
                                | META_LEAF_BOOL
                                | META_LEAF_AGG_CONST_PTR
                        )
                    {
                        let (dst, base, var12, _) = dec_ptr_var(ins);
                        let Ok((base_reg, base_off)) = decode_ptr(regs[(base as u8) as usize])
                        else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        let cur_tag = {
                            let mem: &[u8] = if base_reg == REGION_STACK {
                                stack_mem
                            } else if base_reg == REGION_COLD {
                                cold_mem
                            } else {
                                return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                            };
                            if (mval & (1u64 << 56)) == 0 {
                                let Some(&b) = mem.get(base_off) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                b as u64
                            } else {
                                let Some(b) =
                                    base_off.checked_add(2).and_then(|e| mem.get(base_off..e))
                                else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                u16::from_le_bytes([b[0], b[1]]) as u64
                            }
                        };
                        if cur_tag != var12 as u64 {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        }
                        let rel_off = (mval & 0x00FF_FFFF) as usize;
                        let Some(abs_off) = base_off.checked_add(rel_off) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        match leaf_code {
                            META_LEAF_U64_8B => {
                                let mem: &[u8] = if base_reg == REGION_STACK {
                                    stack_mem
                                } else {
                                    cold_mem
                                };
                                let Some(b) =
                                    abs_off.checked_add(8).and_then(|e| mem.get(abs_off..e))
                                else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                regs[(dst as u8) as usize] = read_u64_le(b);
                            }
                            META_LEAF_STR => {
                                let mem: &[u8] = if base_reg == REGION_STACK {
                                    stack_mem
                                } else {
                                    cold_mem
                                };
                                let Some(b) =
                                    abs_off.checked_add(8).and_then(|e| mem.get(abs_off..e))
                                else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                let h = read_u64_le(b);
                                if (h as usize) >= strings_len {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                }
                                regs[(dst as u8) as usize] = h;
                            }
                            META_LEAF_BOOL => {
                                let mem: &[u8] = if base_reg == REGION_STACK {
                                    stack_mem
                                } else {
                                    cold_mem
                                };
                                let Some(&b) = mem.get(abs_off) else {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                };
                                if b > 1 {
                                    return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                                }
                                regs[(dst as u8) as usize] = b as u64;
                            }
                            META_LEAF_AGG_CONST_PTR => {
                                regs[(dst as u8) as usize] = encode_ptr(base_reg, abs_off);
                            }
                            _ => {
                                // META_LEAF_AGG_COPY
                                let fsz = ((mval >> 32) & 0x00FF_FFFF) as usize;
                                if fsz > 0 {
                                    let Ok((dr, doff)) = decode_ptr(regs[(dst as u8) as usize])
                                    else {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    };
                                    if dr != REGION_STACK {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    }
                                    let (Some(dend), Some(send)) =
                                        (doff.checked_add(fsz), abs_off.checked_add(fsz))
                                    else {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    };
                                    if dend > stack_mem.len() {
                                        return Err(self.wrap_trap_at(
                                            f_idx,
                                            VmTrap::Unreachable,
                                            pc,
                                        ));
                                    }
                                    if base_reg == REGION_STACK {
                                        if send > stack_mem.len() {
                                            return Err(self.wrap_trap_at(
                                                f_idx,
                                                VmTrap::Unreachable,
                                                pc,
                                            ));
                                        }
                                        stack_mem.copy_within(abs_off..send, doff);
                                    } else {
                                        let Some(src_s) = cold_mem.get(abs_off..send) else {
                                            return Err(self.wrap_trap_at(
                                                f_idx,
                                                VmTrap::Unreachable,
                                                pc,
                                            ));
                                        };
                                        stack_mem[doff..dend].copy_from_slice(src_s);
                                    }
                                }
                            }
                        }
                        pc += 1;
                    } else {
                        self.exec_cold_op_at(f_idx, reg_base, frame_base, host, tier1, op, ins, pc)?;
                        code = &self.module.module().functions[f_idx].code;
                        meta = &self.fast_fns[f_idx].meta;
                        const64 = &self.module.module().const64;
                        jump_tables = &self.module.module().jump_tables;
                        cold_mem = &self.cold_mem;
                        stack_mem = &mut self.stack_mem;
                        regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                            .try_into()
                            .unwrap();
                        strings_len = self.strings.len();
                        pc += 1;
                    }
                }

                // ---- 数组 / Slice 零查表索引 ----
                0x81 | 0x82 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let idx = regs[(b as u8) as usize];
                    let base_val = regs[(a as u8) as usize];
                    let mval = meta[pc];
                    let stride = (mval & 0xFFFF_FFFF) as usize;
                    let ptr_bits = if (mval >> 63) != 0 {
                        let Ok((region, len, off)) = decode_slice(base_val) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if idx >= len as u64 {
                            return Err(self.wrap_oob_at(f_idx, idx, len as u64, pc));
                        }
                        let Some(elem_off) = (idx as usize)
                            .checked_mul(stride)
                            .and_then(|d| off.checked_add(d))
                        else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        encode_ptr(region, elem_off)
                    } else {
                        let cap = (mval >> 32) & 0x7FFF_FFFF;
                        let Ok((region, off)) = decode_ptr(base_val) else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        if idx >= cap {
                            return Err(self.wrap_oob_at(f_idx, idx, cap, pc));
                        }
                        let Some(elem_off) = (idx as usize)
                            .checked_mul(stride)
                            .and_then(|d| off.checked_add(d))
                        else {
                            return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                        };
                        encode_ptr(region, elem_off)
                    };
                    regs[(dst as u8) as usize] = ptr_bits;
                    pc += 1;
                }

                // ---- 函数调用与返回 ----
                0xA0 => {
                    let (dst, arg_base, fn_id) = dec_call(ins);
                    if CHECK_FUEL {
                        self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                    }
                    let Some(callee_meta) = self.fast_fns.get(fn_id as usize) else {
                        return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc));
                    };
                    let pslots = callee_meta.pslots;
                    let ret_kind = callee_meta.ret_kind;
                    let ret = self
                        .exec_subcall::<CHECK_FUEL>(
                            fn_id,
                            reg_base + arg_base as usize,
                            pslots,
                            host,
                            tier1,
                        )
                        .map_err(|e| self.append_frame_at(f_idx, e, pc))?;

                    // 恢复固定切片借用
                    code = &self.module.module().functions[f_idx].code;
                    meta = &self.fast_fns[f_idx].meta;
                    const64 = &self.module.module().const64;
                    jump_tables = &self.module.module().jump_tables;
                    cold_mem = &self.cold_mem;
                    stack_mem = &mut self.stack_mem;
                    regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                        .try_into()
                        .unwrap();
                    strings_len = self.strings.len();

                    match (ret_kind, ret) {
                        (0, RawRet::Void) => {}
                        (2, RawRet::I128(lo, hi)) => {
                            regs[(dst as u8) as usize] = lo;
                            regs[((dst + 1) as u8) as usize] = hi;
                        }
                        (1, RawRet::Val(v)) => {
                            regs[(dst as u8) as usize] = v;
                        }
                        _ => return Err(self.wrap_trap_at(f_idx, VmTrap::Unreachable, pc)),
                    }
                    pc += 1;
                }
                0xA2 => {
                    let (_, _, a, _) = dec_rrr(ins);
                    return Ok(RawRet::Val(regs[(a as u8) as usize]));
                }
                0xA3 => {
                    let (_, _, a, _) = dec_rrr(ins);
                    return Ok(RawRet::I128(
                        regs[(a as u8) as usize],
                        regs[((a + 1) as u8) as usize],
                    ));
                }
                0xA4 => {
                    return Ok(RawRet::Void);
                }
                _ => {
                    if CHECK_FUEL && (0xAF..=0xBB).contains(&op) {
                        self.charge_fuel_at(f_idx, &mut since_safepoint, pc)?;
                    }
                    self.exec_cold_op_at(f_idx, reg_base, frame_base, host, tier1, op, ins, pc)?;
                    code = &self.module.module().functions[f_idx].code;
                    meta = &self.fast_fns[f_idx].meta;
                    const64 = &self.module.module().const64;
                    jump_tables = &self.module.module().jump_tables;
                    cold_mem = &self.cold_mem;
                    stack_mem = &mut self.stack_mem;
                    regs = (&mut self.reg_stack[reg_base..reg_base + 256])
                        .try_into()
                        .unwrap();
                    strings_len = self.strings.len();
                    pc += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_frame_wide(
        &mut self,
        f_idx: usize,
        reg_base: usize,
        num_regs: usize,
        frame_base: usize,
        check_fuel: bool,
        track_stats: bool,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        let mut ctx = FrameCtx {
            vm: self,
            f_idx,
            reg_base,
            frame_base,
            host,
            tier1,
        };
        ctx.run_loop_wide(num_regs, check_fuel, track_stats)
    }

    /// 供宽路径 / 统计模式 / 协程同步子调用通用的子帧启动（支持分层 Tier-1 升级，零泛型副本膨胀）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_subcall_wide(
        &mut self,
        callee_id: u32,
        caller_arg_abs_start: usize,
        pslots: usize,
        check_fuel: bool,
        track_stats: bool,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, VmTrapError> {
        if !track_stats {
            if let Some(eng) = self.maybe_promote_tier1(callee_id as usize, tier1) {
                return eng
                    .execute_sync_from_reg_window(
                        self,
                        callee_id as usize,
                        caller_arg_abs_start,
                        pslots,
                        host,
                    )
                    .map_err(|e| *e);
            }
        }
        if self.call_depth >= self.config.max_call_depth {
            return Err(VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        let f_idx = callee_id as usize;
        let Some(fm) = self.fast_fns.get(f_idx) else {
            return Err(VmTrapError {
                trap: VmTrap::Unreachable,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        };
        let num_regs = fm.num_regs;
        let frame_bytes = fm.frame_bytes;
        let saved_reg_top = self.reg_top;
        let saved_stack_top = self.stack_top;
        let new_reg_top = saved_reg_top
            .checked_add(num_regs.max(1))
            .ok_or_else(|| VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            })?;
        if new_reg_top > self.config.max_regs_total
            || saved_reg_top.saturating_add(256) > self.reg_stack.len()
        {
            return Err(VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        let frame_base = if frame_bytes > 0 {
            let aligned = align_up_usize(saved_stack_top, 16).ok_or_else(|| VmTrapError {
                trap: VmTrap::StackOverflow,
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            })?;
            let new_stack_top = aligned
                .checked_add(frame_bytes)
                .ok_or_else(|| VmTrapError {
                    trap: VmTrap::StackOverflow,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                })?;
            if new_stack_top > self.stack_mem.len() {
                return Err(VmTrapError {
                    trap: VmTrap::StackOverflow,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                });
            }
            self.stack_mem[aligned..new_stack_top].fill(0);
            self.stack_top = new_stack_top;
            aligned
        } else {
            saved_stack_top
        };
        if pslots > 0 {
            let src_end = caller_arg_abs_start
                .checked_add(pslots)
                .ok_or_else(|| VmTrapError {
                    trap: VmTrap::Unreachable,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                })?;
            if src_end > self.reg_stack.len() {
                return Err(VmTrapError {
                    trap: VmTrap::Unreachable,
                    backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
                });
            }
            self.reg_stack
                .copy_within(caller_arg_abs_start..src_end, saved_reg_top);
        }
        if pslots < num_regs {
            self.reg_stack[saved_reg_top + pslots..saved_reg_top + num_regs].fill(0);
        }
        self.reg_top = new_reg_top;
        self.call_depth += 1;
        if self.config.enable_hot_counters
            && !matches!(self.config.exec_tier, ExecutionTier::Tiered { .. })
        {
            if let Some(c) = self.hot_counters.get_mut(f_idx) {
                *c = c.saturating_add(1);
            }
        }
        if track_stats {
            self.stats.calls_executed = self.stats.calls_executed.saturating_add(1);
            if self.stack_top > self.stats.peak_stack_bytes {
                self.stats.peak_stack_bytes = self.stack_top;
            }
            if self.call_depth > self.stats.peak_call_depth {
                self.stats.peak_call_depth = self.call_depth;
            }
        }
        let saved_handler_len = self.handler_nodes.len();
        let saved_active_handler = self.active_handler;
        let saved_hot_frames_len = self.active_hot_frames.len();
        if self.fast_fns[f_idx].uses_hot_handles {
            self.active_hot_frames.push(ActiveHotFrame {
                is_hotfix_slot: self.in_hotfix_slot,
                fn_id: f_idx,
                reg_base: saved_reg_top,
                frame_base,
            });
        }
        let res = if !track_stats && num_regs <= 256 {
            if check_fuel {
                self.exec_frame_fast::<true>(f_idx, saved_reg_top, frame_base, host, tier1)
                    .map_err(|e| *e)
            } else {
                self.exec_frame_fast::<false>(f_idx, saved_reg_top, frame_base, host, tier1)
                    .map_err(|e| *e)
            }
        } else {
            self.exec_frame_wide(
                f_idx,
                saved_reg_top,
                num_regs,
                frame_base,
                check_fuel,
                track_stats,
                host,
                tier1,
            )
        };
        self.active_hot_frames.truncate(saved_hot_frames_len);
        self.call_depth -= 1;
        self.reg_top = saved_reg_top;
        self.stack_top = saved_stack_top;
        self.active_handler = saved_active_handler;
        if self.handler_nodes.len() > saved_handler_len {
            self.handler_nodes.truncate(saved_handler_len);
        }
        res
    }

    /// 供 `Call` 热路径直接从调用方连续寄存器窗口 `[caller_reg_base + arg_base ..]` 启动子帧（支持分层 Tier-1 升级）。
    fn exec_subcall<const CHECK_FUEL: bool>(
        &mut self,
        callee_id: u32,
        caller_arg_abs_start: usize,
        pslots: usize,
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        if let Some(eng) = self.maybe_promote_tier1(callee_id as usize, tier1) {
            return eng.execute_sync_from_reg_window(
                self,
                callee_id as usize,
                caller_arg_abs_start,
                pslots,
                host,
            );
        }
        if self.call_depth >= self.config.max_call_depth {
            return Err(Self::trap_boxed(VmTrap::StackOverflow));
        }
        let f_idx = callee_id as usize;
        let Some(fm) = self.fast_fns.get(f_idx) else {
            return Err(Self::trap_boxed(VmTrap::Unreachable));
        };
        let num_regs = fm.num_regs;
        let frame_bytes = fm.frame_bytes;

        let saved_reg_top = self.reg_top;
        let saved_stack_top = self.stack_top;
        let reg_alloc = num_regs.max(1);
        let new_reg_top = saved_reg_top
            .checked_add(reg_alloc)
            .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
        if new_reg_top > self.config.max_regs_total
            || saved_reg_top.saturating_add(256) > self.reg_stack.len()
        {
            return Err(Self::trap_boxed(VmTrap::StackOverflow));
        }

        let frame_base = if frame_bytes > 0 {
            let aligned = align_up_usize(saved_stack_top, 16)
                .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
            let new_stack_top = aligned
                .checked_add(frame_bytes)
                .ok_or_else(|| Self::trap_boxed(VmTrap::StackOverflow))?;
            if new_stack_top > self.stack_mem.len() {
                return Err(Self::trap_boxed(VmTrap::StackOverflow));
            }
            self.stack_mem[aligned..new_stack_top].fill(0);
            self.stack_top = new_stack_top;
            aligned
        } else {
            saved_stack_top
        };

        // 零堆分配直接从 reg_stack 内复制连续实参窗口至新帧起始处
        if pslots > 0 {
            let src_end = caller_arg_abs_start
                .checked_add(pslots)
                .ok_or_else(|| Self::trap_boxed(VmTrap::Unreachable))?;
            if src_end > self.reg_stack.len() {
                return Err(Self::trap_boxed(VmTrap::Unreachable));
            }
            self.reg_stack
                .copy_within(caller_arg_abs_start..src_end, saved_reg_top);
        }
        if pslots < num_regs {
            self.reg_stack[saved_reg_top + pslots..saved_reg_top + num_regs].fill(0);
        }

        self.reg_top = new_reg_top;
        self.call_depth += 1;

        if self.config.enable_hot_counters
            && !matches!(self.config.exec_tier, ExecutionTier::Tiered { .. })
        {
            if let Some(c) = self.hot_counters.get_mut(f_idx) {
                *c = c.saturating_add(1);
            }
        }

        let saved_handler_len = self.handler_nodes.len();
        let saved_active_handler = self.active_handler;
        let saved_hot_frames_len = self.active_hot_frames.len();
        if self.fast_fns[f_idx].uses_hot_handles {
            self.active_hot_frames.push(ActiveHotFrame {
                is_hotfix_slot: self.in_hotfix_slot,
                fn_id: f_idx,
                reg_base: saved_reg_top,
                frame_base,
            });
        }
        let res = if num_regs <= 256 {
            self.exec_frame_fast::<CHECK_FUEL>(f_idx, saved_reg_top, frame_base, host, tier1)
        } else {
            self.exec_frame_wide(
                f_idx,
                saved_reg_top,
                num_regs,
                frame_base,
                CHECK_FUEL,
                false,
                host,
                tier1,
            )
            .map_err(Box::new)
        };

        self.active_hot_frames.truncate(saved_hot_frames_len);
        self.call_depth -= 1;
        self.reg_top = saved_reg_top;
        self.stack_top = saved_stack_top;
        self.active_handler = saved_active_handler;
        if self.handler_nodes.len() > saved_handler_len {
            self.handler_nodes.truncate(saved_handler_len);
        }
        res
    }

    // ==================== 内存安全读写与结构比对（纵深防御零 panic） ====================

    #[inline(always)]
    pub(crate) fn mem_read(&self, region: u8, off: usize, len: usize) -> Result<&[u8], VmTrap> {
        let end = off.checked_add(len).ok_or(VmTrap::Unreachable)?;
        match region {
            REGION_STACK => self.stack_mem.get(off..end).ok_or(VmTrap::Unreachable),
            REGION_COLD => self.cold_mem.get(off..end).ok_or(VmTrap::Unreachable),
            _ => Err(VmTrap::Unreachable),
        }
    }

    #[inline(always)]
    fn mem_write(&mut self, region: u8, off: usize, len: usize) -> Result<&mut [u8], VmTrap> {
        if region != REGION_STACK {
            return Err(VmTrap::Unreachable);
        }
        let end = off.checked_add(len).ok_or(VmTrap::Unreachable)?;
        self.stack_mem.get_mut(off..end).ok_or(VmTrap::Unreachable)
    }

    #[inline(always)]
    pub(crate) fn mem_write_copy(&mut self, region: u8, off: usize, src: &[u8]) -> Result<(), VmTrap> {
        self.mem_write(region, off, src.len())?.copy_from_slice(src);
        Ok(())
    }

    /// 压入新的词法 `with` 处理器链节点（支持捕获不可变标量/`Str` 窗口）。
    pub(crate) fn push_handler_node(
        &mut self,
        hid: u32,
        reg_base: usize,
        arg_base: u16,
        parent: Option<usize>,
    ) -> Result<usize, VmTrap> {
        let (eff_id, cslots) = {
            let h = self
                .module
                .module()
                .effect_handlers
                .get(hid as usize)
                .ok_or(VmTrap::Unreachable)?;
            (h.eff_id, h.capture_reg_tys.len())
        };
        let start = reg_base + arg_base as usize;
        let end = start.checked_add(cslots).ok_or(VmTrap::Unreachable)?;
        let captures = self
            .reg_stack
            .get(start..end)
            .ok_or(VmTrap::Unreachable)?
            .to_vec();
        let idx = self.handler_nodes.len();
        self.handler_nodes.push(HandlerNode {
            handler_id: hid,
            eff_id,
            captures,
            parent,
        });
        Ok(idx)
    }

    /// 沿链式 `HandlerNode` 父指针向上查找最近匹配的效应处理器（返回 `(method_fn_id, captures, parent)`）。
    pub(crate) fn lookup_handler_fn(
        &self,
        mut cur: Option<usize>,
        eff_id: u16,
        method_idx: u16,
    ) -> Option<(u32, Vec<u64>, Option<usize>)> {
        while let Some(idx) = cur {
            let node = self.handler_nodes.get(idx)?;
            if node.eff_id == eff_id {
                let h = self.module.module().effect_handlers.get(node.handler_id as usize)?;
                let fid = *h.method_fn_ids.get(method_idx as usize)?;
                return Some((fid, node.captures.clone(), node.parent));
            }
            cur = node.parent;
        }
        None
    }

    /// 供同步 `EffectCall` 与异步 `AwaitEffect` 共用的外部宿主实参解封辅助。
    pub(crate) fn prepare_effect_call_args(
        &self,
        cs: crate::jbc::EffectCallSite,
        dst: u16,
        arg_base: u16,
        reg_base: usize,
        num_regs: usize,
    ) -> Result<(String, String, Vec<HostVal>, PendingAwaitTarget), VmTrap> {
        let (eff_id_str, method_name, has_sret, sret_lid, param_tys, ret_rt) = {
            let m = self.module.module();
            let eff = m.effects.get(cs.eff_id as usize).ok_or(VmTrap::Unreachable)?;
            let meth = eff.methods.get(cs.method_idx as usize).ok_or(VmTrap::Unreachable)?;
            (
                eff.canonical_id.clone(),
                meth.name.clone(),
                meth.has_sret,
                meth.sret_layout_id,
                meth.param_reg_tys.clone(),
                meth.ret_reg_ty,
            )
        };
        let get_r = |r: u16| -> Result<u64, VmTrap> {
            let ri = r as usize;
            if ri >= num_regs {
                return Err(VmTrap::Unreachable);
            }
            self.reg_stack.get(reg_base + ri).copied().ok_or(VmTrap::Unreachable)
        };

        let mut sret_ptr_val: Option<u64> = None;
        let mut k = 0usize;
        if has_sret {
            sret_ptr_val = Some(get_r(arg_base)?);
            k = 1;
        }
        let mut host_args = Vec::with_capacity(param_tys.len());
        while k < param_tys.len() {
            let r = arg_base + k as u16;
            match param_tys[k] {
                RegTy::Void => {
                    host_args.push(HostVal::Unit);
                    k += 1;
                }
                RegTy::Bool => {
                    host_args.push(HostVal::Bool(get_r(r)? != 0));
                    k += 1;
                }
                RegTy::I8 => {
                    host_args.push(HostVal::I8(get_r(r)? as i8));
                    k += 1;
                }
                RegTy::I16 => {
                    host_args.push(HostVal::I16(get_r(r)? as i16));
                    k += 1;
                }
                RegTy::I32 => {
                    host_args.push(HostVal::I32(get_r(r)? as i32));
                    k += 1;
                }
                RegTy::I64 => {
                    host_args.push(HostVal::I64(get_r(r)? as i64));
                    k += 1;
                }
                RegTy::U8 => {
                    host_args.push(HostVal::U8(get_r(r)? as u8));
                    k += 1;
                }
                RegTy::U16 => {
                    host_args.push(HostVal::U16(get_r(r)? as u16));
                    k += 1;
                }
                RegTy::U32 => {
                    host_args.push(HostVal::U32(get_r(r)? as u32));
                    k += 1;
                }
                RegTy::U64 => {
                    host_args.push(HostVal::U64(get_r(r)?));
                    k += 1;
                }
                RegTy::I128Lo => {
                    let lo = get_r(r)?;
                    let hi = get_r(r + 1)?;
                    host_args.push(HostVal::I128(combine_i128(lo, hi)));
                    k += 2;
                }
                RegTy::Str => {
                    let h = get_r(r)? as usize;
                    let s = self.strings.get(h).ok_or(VmTrap::Unreachable)?.clone();
                    host_args.push(HostVal::Str(s));
                    k += 1;
                }
                RegTy::MutPtr(lid) | RegTy::ConstPtr(lid) | RegTy::StateView(lid) => {
                    let (reg, off) = decode_ptr(get_r(r)?)?;
                    let sz = self.module.module().layouts[lid as usize].size as usize;
                    let data = self.mem_read(reg, off, sz)?;
                    host_args.push(self.unmarshal_layout_to_host_val(lid, data)?);
                    k += 1;
                }
                RegTy::HotHandle(lid) => {
                    let h = get_r(r)?;
                    self.hot_heap.validate_handle(h, Some(lid))?;
                    host_args.push(HostVal::HotHandle(h));
                    k += 1;
                }
                RegTy::Slice(elid) => {
                    let (reg, len, off) = decode_slice(get_r(r)?)?;
                    let el = &self.module.module().layouts[elid as usize];
                    let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
                        .ok_or(VmTrap::Unreachable)?;
                    let total = len.checked_mul(stride).ok_or(VmTrap::Unreachable)?;
                    let data = self.mem_read(reg, off, total)?;
                    if el.contains_str() || el.contains_hot_handle() {
                        let esz = el.size as usize;
                        let mut items = Vec::with_capacity(len);
                        for i in 0..len {
                            let es = &data[i * stride..i * stride + esz];
                            items.push(self.unmarshal_layout_structured(elid, es)?);
                        }
                        host_args.push(HostVal::Array(items));
                    } else {
                        host_args.push(HostVal::SliceBytes {
                            elem_stride: stride,
                            len,
                            data: data.to_vec(),
                        });
                    }
                    k += 1;
                }
                RegTy::OptSlice(_) | RegTy::I128Hi => return Err(VmTrap::Unreachable),
            }
        }
        let pending = PendingAwaitTarget {
            dst,
            ret_rt,
            sret_ptr_val,
            sret_lid,
        };
        Ok((eff_id_str, method_name, host_args, pending))
    }

    #[inline(always)]
    pub(crate) fn mem_write_fill(&mut self, region: u8, off: usize, len: usize, val: u8) -> Result<(), VmTrap> {
        self.mem_write(region, off, len)?.fill(val);
        Ok(())
    }

    #[inline]
    pub(crate) fn copy_mem(
        &mut self,
        dst_region: u8,
        dst_off: usize,
        src_region: u8,
        src_off: usize,
        len: usize,
    ) -> Result<(), VmTrap> {
        if len == 0 {
            return Ok(());
        }
        if dst_region != REGION_STACK {
            return Err(VmTrap::Unreachable);
        }
        let dst_end = dst_off.checked_add(len).ok_or(VmTrap::Unreachable)?;
        let src_end = src_off.checked_add(len).ok_or(VmTrap::Unreachable)?;
        if dst_end > self.stack_mem.len() {
            return Err(VmTrap::Unreachable);
        }
        match src_region {
            REGION_STACK => {
                if src_end > self.stack_mem.len() {
                    return Err(VmTrap::Unreachable);
                }
                self.stack_mem.copy_within(src_off..src_end, dst_off);
                Ok(())
            }
            REGION_COLD => {
                let src = self.cold_mem.get(src_off..src_end).ok_or(VmTrap::Unreachable)?;
                self.stack_mem[dst_off..dst_end].copy_from_slice(src);
                Ok(())
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    #[inline]
    fn read_tag_at(&self, region: u8, off: usize, lay: &TypeLayout) -> Result<u64, VmTrap> {
        let tb = lay.sum_tag_bytes().ok_or(VmTrap::Unreachable)?;
        let vcnt = lay.sum_variant_count().ok_or(VmTrap::Unreachable)?;
        if tb == 0 || vcnt == 0 {
            // 0 变体空枚举零内存读取直接陷阱（闭环 T2-23 ④）
            return Err(VmTrap::Unreachable);
        }
        let tag = match tb {
            1 => self.mem_read(region, off, 1)?[0] as u64,
            2 => {
                let b = self.mem_read(region, off, 2)?;
                u16::from_le_bytes([b[0], b[1]]) as u64
            }
            _ => return Err(VmTrap::Unreachable),
        };
        if (tag as usize) >= vcnt {
            return Err(VmTrap::Unreachable);
        }
        Ok(tag)
    }

    #[inline]
    pub(crate) fn write_init_variant(
        &mut self,
        region: u8,
        off: usize,
        lay_size: usize,
        tag_bytes: u8,
        var_idx: u32,
    ) -> Result<(), VmTrap> {
        // 先全量清零整个和类型槽，再写变体标签（杜绝旧变体脏字节泄漏）
        let buf = self.mem_write(region, off, lay_size)?;
        buf.fill(0);
        match tag_bytes {
            1 => {
                *buf.first_mut().ok_or(VmTrap::Unreachable)? = var_idx as u8;
            }
            2 => {
                let bytes = (var_idx as u16).to_le_bytes();
                let dst = buf.get_mut(0..2).ok_or(VmTrap::Unreachable)?;
                dst.copy_from_slice(&bytes);
            }
            _ => return Err(VmTrap::Unreachable),
        }
        Ok(())
    }

    #[inline]
    fn load_leaf_at(
        &self,
        region: u8,
        off: usize,
        kind: &LayoutKind,
    ) -> Result<(u64, Option<u64>), VmTrap> {
        match kind {
            LayoutKind::Unit => {
                let _ = self.mem_read(region, off, 0)?;
                Ok((0, None))
            }
            LayoutKind::Bool => {
                let b = self.mem_read(region, off, 1)?[0];
                if b > 1 {
                    return Err(VmTrap::Unreachable);
                }
                Ok((b as u64, None))
            }
            LayoutKind::Int(IntWidth::I8) => {
                let b = self.mem_read(region, off, 1)?[0] as i8;
                Ok(((b as i64) as u64, None))
            }
            LayoutKind::Int(IntWidth::I16) => {
                let b = self.mem_read(region, off, 2)?;
                let v = i16::from_le_bytes([b[0], b[1]]);
                Ok(((v as i64) as u64, None))
            }
            LayoutKind::Int(IntWidth::I32) => {
                let b = self.mem_read(region, off, 4)?;
                let v = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                Ok(((v as i64) as u64, None))
            }
            LayoutKind::Int(IntWidth::I64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps
            | LayoutKind::Int(IntWidth::U64)
            | LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let b = self.mem_read(region, off, 8)?;
                Ok((
                    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
                    None,
                ))
            }
            LayoutKind::Int(IntWidth::U8) => Ok((self.mem_read(region, off, 1)?[0] as u64, None)),
            LayoutKind::Int(IntWidth::U16) => {
                let b = self.mem_read(region, off, 2)?;
                Ok((u16::from_le_bytes([b[0], b[1]]) as u64, None))
            }
            LayoutKind::Int(IntWidth::U32) => {
                let b = self.mem_read(region, off, 4)?;
                Ok((u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64, None))
            }
            LayoutKind::Int(IntWidth::I128) => {
                let b = self.mem_read(region, off, 16)?;
                let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                let hi =
                    u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
                Ok((lo, Some(hi)))
            }
            LayoutKind::Str => {
                let b = self.mem_read(region, off, 8)?;
                let h = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                if (h as usize) >= self.strings.len() {
                    return Err(VmTrap::Unreachable);
                }
                Ok((h, None))
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    #[inline]
    pub(crate) fn store_leaf_at(
        &mut self,
        region: u8,
        off: usize,
        kind: &LayoutKind,
        lo: u64,
        hi: u64,
    ) -> Result<(), VmTrap> {
        match kind {
            LayoutKind::Unit => {
                let _ = self.mem_write(region, off, 0)?;
                Ok(())
            }
            LayoutKind::Bool => {
                self.mem_write(region, off, 1)?[0] = u8::from(lo != 0);
                Ok(())
            }
            LayoutKind::Int(IntWidth::I8 | IntWidth::U8) => {
                self.mem_write(region, off, 1)?[0] = lo as u8;
                Ok(())
            }
            LayoutKind::Int(IntWidth::I16 | IntWidth::U16) => {
                self.mem_write(region, off, 2)?
                    .copy_from_slice(&(lo as u16).to_le_bytes());
                Ok(())
            }
            LayoutKind::Int(IntWidth::I32 | IntWidth::U32) => {
                self.mem_write(region, off, 4)?
                    .copy_from_slice(&(lo as u32).to_le_bytes());
                Ok(())
            }
            LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps
            | LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                self.mem_write(region, off, 8)?
                    .copy_from_slice(&lo.to_le_bytes());
                Ok(())
            }
            LayoutKind::Str => {
                if (lo as usize) >= self.strings.len() {
                    return Err(VmTrap::Unreachable);
                }
                self.mem_write(region, off, 8)?
                    .copy_from_slice(&lo.to_le_bytes());
                Ok(())
            }
            LayoutKind::Int(IntWidth::I128) => {
                let dst = self.mem_write(region, off, 16)?;
                dst[..8].copy_from_slice(&lo.to_le_bytes());
                dst[8..16].copy_from_slice(&hi.to_le_bytes());
                Ok(())
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn write_option_scalar(
        &mut self,
        opt_ptr: u64,
        opt_lid: LayoutId,
        val: Option<(u64, u64)>,
    ) -> Result<(), VmTrap> {
        let (region, off) = decode_ptr(opt_ptr)?;
        let (opt_size, payload_off, some_kind) = {
            let m = self.module.module();
            let opt_lay = m.layouts.get(opt_lid as usize).ok_or(VmTrap::Unreachable)?;
            let LayoutKind::Option {
                payload_off,
                some_layout,
            } = opt_lay.kind
            else {
                return Err(VmTrap::Unreachable);
            };
            let sk = m
                .layouts
                .get(some_layout as usize)
                .ok_or(VmTrap::Unreachable)?
                .kind
                .clone();
            (opt_lay.size as usize, payload_off as usize, sk)
        };
        match val {
            None => self.write_init_variant(region, off, opt_size, 1, 0),
            Some((lo, hi)) => {
                self.write_init_variant(region, off, opt_size, 1, 1)?;
                let dst_off = off.checked_add(payload_off).ok_or(VmTrap::Unreachable)?;
                self.store_leaf_at(region, dst_off, &some_kind, lo, hi)
            }
        }
    }

    /// 结构化深度递归比对（含 `POD_BITWISE_EQ` 快速路径、动态 `Str` 内容比对、`RingBuf` FIFO 逻辑比对与和类型按当前标签比对）。
    pub(crate) fn agg_eq_at(
        &self,
        lid: LayoutId,
        reg_a: u8,
        off_a: usize,
        reg_b: u8,
        off_b: usize,
    ) -> Result<bool, VmTrap> {
        let layouts = &self.module.module().layouts;
        let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
        if lay.is_pod_bitwise_eq() {
            let sa = self.mem_read(reg_a, off_a, lay.size as usize)?;
            let sb = self.mem_read(reg_b, off_b, lay.size as usize)?;
            return Ok(sa == sb);
        }
        match &lay.kind {
            LayoutKind::Unit => Ok(true),
            LayoutKind::Bool
            | LayoutKind::Int(_)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps => {
                let sa = self.mem_read(reg_a, off_a, lay.size as usize)?;
                let sb = self.mem_read(reg_b, off_b, lay.size as usize)?;
                Ok(sa == sb)
            }
            LayoutKind::Str => {
                let (ha, _) = self.load_leaf_at(reg_a, off_a, &LayoutKind::Str)?;
                let (hb, _) = self.load_leaf_at(reg_b, off_b, &LayoutKind::Str)?;
                if ha == hb {
                    return Ok(true);
                }
                let sa = self.strings.get(ha as usize).ok_or(VmTrap::Unreachable)?;
                let sb = self.strings.get(hb as usize).ok_or(VmTrap::Unreachable)?;
                Ok(sa == sb)
            }
            LayoutKind::FixedStr { cap } => {
                let len_a = read_u64_le(self.mem_read(reg_a, off_a, 8)?) as usize;
                let len_b = read_u64_le(self.mem_read(reg_b, off_b, 8)?) as usize;
                if len_a > *cap as usize || len_b > *cap as usize {
                    return Err(VmTrap::Unreachable);
                }
                if len_a != len_b {
                    return Ok(false);
                }
                let ba = self.mem_read(reg_a, off_a.checked_add(8).ok_or(VmTrap::Unreachable)?, len_a)?;
                let bb = self.mem_read(reg_b, off_b.checked_add(8).ok_or(VmTrap::Unreachable)?, len_b)?;
                Ok(ba == bb)
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                for f in fields {
                    let fa = off_a
                        .checked_add(f.offset as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    let fb = off_b
                        .checked_add(f.offset as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    if !self.agg_eq_at(f.layout_id, reg_a, fa, reg_b, fb)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            } => {
                let st = *stride as usize;
                for i in 0..(*cap as usize) {
                    let d = i.checked_mul(st).ok_or(VmTrap::Unreachable)?;
                    let ea = off_a.checked_add(d).ok_or(VmTrap::Unreachable)?;
                    let eb = off_b.checked_add(d).ok_or(VmTrap::Unreachable)?;
                    if !self.agg_eq_at(*elem_layout, reg_a, ea, reg_b, eb)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::RingBuf {
                elem_layout,
                cap,
                stride,
                slots_off,
            } => {
                let cap_u = *cap as usize;
                if cap_u == 0 {
                    return Err(VmTrap::Unreachable);
                }
                let head_a = read_u64_le(self.mem_read(reg_a, off_a, 8)?) as usize;
                let len_a = read_u64_le(
                    self.mem_read(reg_a, off_a.checked_add(8).ok_or(VmTrap::Unreachable)?, 8)?,
                ) as usize;
                let head_b = read_u64_le(self.mem_read(reg_b, off_b, 8)?) as usize;
                let len_b = read_u64_le(
                    self.mem_read(reg_b, off_b.checked_add(8).ok_or(VmTrap::Unreachable)?, 8)?,
                ) as usize;
                if head_a >= cap_u || len_a > cap_u || head_b >= cap_u || len_b > cap_u {
                    return Err(VmTrap::Unreachable);
                }
                if len_a != len_b {
                    return Ok(false);
                }
                let st = *stride as usize;
                let so = *slots_off as usize;
                for k in 0..len_a {
                    let sa_idx = (head_a + k) % cap_u;
                    let sb_idx = (head_b + k) % cap_u;
                    let ea = off_a
                        .checked_add(so)
                        .and_then(|v| v.checked_add(sa_idx.checked_mul(st)?))
                        .ok_or(VmTrap::Unreachable)?;
                    let eb = off_b
                        .checked_add(so)
                        .and_then(|v| v.checked_add(sb_idx.checked_mul(st)?))
                        .ok_or(VmTrap::Unreachable)?;
                    if !self.agg_eq_at(*elem_layout, reg_a, ea, reg_b, eb)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                let ta = self.read_tag_at(reg_a, off_a, lay)?;
                let tb = self.read_tag_at(reg_b, off_b, lay)?;
                if ta != tb {
                    return Ok(false);
                }
                if ta == 0 {
                    return Ok(true);
                }
                let pa = off_a
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                let pb = off_b
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                self.agg_eq_at(*some_layout, reg_a, pa, reg_b, pb)
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                let ta = self.read_tag_at(reg_a, off_a, lay)?;
                let tb = self.read_tag_at(reg_b, off_b, lay)?;
                if ta != tb {
                    return Ok(false);
                }
                let inner_lid = if ta == 0 { *ok_layout } else { *err_layout };
                let pa = off_a
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                let pb = off_b
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                self.agg_eq_at(inner_lid, reg_a, pa, reg_b, pb)
            }
            LayoutKind::Enum {
                payload_off,
                variants,
                ..
            }
            | LayoutKind::StateMachine {
                payload_off,
                variants,
                ..
            }
            | LayoutKind::StateMachineEvent {
                payload_off,
                variants,
                ..
            } => {
                let ta = self.read_tag_at(reg_a, off_a, lay)?;
                let tb = self.read_tag_at(reg_b, off_b, lay)?;
                if ta != tb {
                    return Ok(false);
                }
                let var = variants.get(ta as usize).ok_or(VmTrap::Unreachable)?;
                let base_a = off_a
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                let base_b = off_b
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                for f in &var.fields {
                    let fa = base_a
                        .checked_add(f.offset as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    let fb = base_b
                        .checked_add(f.offset as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    if !self.agg_eq_at(f.layout_id, reg_a, fa, reg_b, fb)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::StateMachineError { str_layout } => {
                let ta = self.read_tag_at(reg_a, off_a, lay)?;
                let tb = self.read_tag_at(reg_b, off_b, lay)?;
                if ta != tb {
                    return Ok(false);
                }
                let fa0 = off_a.checked_add(8).ok_or(VmTrap::Unreachable)?;
                let fb0 = off_b.checked_add(8).ok_or(VmTrap::Unreachable)?;
                if !self.agg_eq_at(*str_layout, reg_a, fa0, reg_b, fb0)? {
                    return Ok(false);
                }
                if ta == 1 {
                    return Ok(true);
                }
                let fa1 = off_a.checked_add(16).ok_or(VmTrap::Unreachable)?;
                let fb1 = off_b.checked_add(16).ok_or(VmTrap::Unreachable)?;
                self.agg_eq_at(*str_layout, reg_a, fa1, reg_b, fb1)
            }
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let sa = self.mem_read(reg_a, off_a, 8)?;
                let sb = self.mem_read(reg_b, off_b, 8)?;
                let ha = u64::from_le_bytes(sa[0..8].try_into().unwrap());
                let hb = u64::from_le_bytes(sb[0..8].try_into().unwrap());
                let mut work = 0usize;
                self.hot_heap
                    .hot_eq(&self.module.module().layouts, ha, hb, 0, &mut work)
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn slice_eq(&self, elem_lid: LayoutId, a_bits: u64, b_bits: u64) -> Result<bool, VmTrap> {
        let (ra, la, oa) = decode_slice(a_bits)?;
        let (rb, lb, ob) = decode_slice(b_bits)?;
        if la != lb {
            return Ok(false);
        }
        if la == 0 {
            return Ok(true);
        }
        let el = self
            .module
            .module()
            .layouts
            .get(elem_lid as usize)
            .ok_or(VmTrap::Unreachable)?;
        let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
            .ok_or(VmTrap::Unreachable)?;
        if el.is_pod_bitwise_eq() && (el.size as usize) == stride {
            let total = la.checked_mul(stride).ok_or(VmTrap::Unreachable)?;
            let sa = self.mem_read(ra, oa, total)?;
            let sb = self.mem_read(rb, ob, total)?;
            return Ok(sa == sb);
        }
        for i in 0..la {
            let d = i.checked_mul(stride).ok_or(VmTrap::Unreachable)?;
            let ea = oa.checked_add(d).ok_or(VmTrap::Unreachable)?;
            let eb = ob.checked_add(d).ok_or(VmTrap::Unreachable)?;
            if !self.agg_eq_at(elem_lid, ra, ea, rb, eb)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

// ==================== 帧执行上下文与热点分发循环 ====================

struct RingBufMeta {
    cap: usize,
    stride: usize,
    slots_off: usize,
    elem_size: usize,
    leaf_kind: Option<LayoutKind>,
}

pub(crate) struct FrameCtx<'a> {
    pub(crate) vm: &'a mut VmCore,
    pub(crate) f_idx: usize,
    pub(crate) reg_base: usize,
    pub(crate) frame_base: usize,
    pub(crate) host: &'a mut dyn HostHandler,
    pub(crate) tier1: Option<&'a dyn Tier1Engine>,
}

impl FrameCtx<'_> {
    fn wrap_trap(&self, trap: VmTrap, pc: usize) -> VmTrapError {
        let f = &self.vm.module.module().functions[self.f_idx];
        let is_oof = matches!(trap, VmTrap::OutOfFuel);
        let mut err = VmTrapError::new(
            trap,
            vec![TrapFrame {
                fn_name: f.name.clone(),
                file: f.file.clone(),
                line: f.lookup_line(pc),
                pc,
            }],
        );
        if is_oof {
            err.fuel_limit = self.vm.config.fuel_limit;
        }
        err
    }

    fn wrap_oob(&self, idx: u64, len: u64, pc: usize) -> VmTrapError {
        let mut e = self.wrap_trap(VmTrap::IndexOutOfBounds, pc);
        e.index_oob = Some((idx, len));
        e
    }

    fn append_frame(&self, mut err: VmTrapError, pc: usize) -> VmTrapError {
        let f = &self.vm.module.module().functions[self.f_idx];
        err.backtrace.push(TrapFrame {
            fn_name: f.name.clone(),
            file: f.file.clone(),
            line: f.lookup_line(pc),
            pc,
        });
        err
    }

    /// 通用宽路径：`> 256` 寄存器大函数与统计模式统一安全分发循环（单份代码零单态膨胀）。
    fn run_loop_wide(
        &mut self,
        num_regs: usize,
        check_fuel: bool,
        track_stats: bool,
    ) -> Result<RawRet, VmTrapError> {
        let mut pc: usize = 0;
        let mut since_safepoint: u64 = 0;
        loop {
            let ins = {
                let code = &self.vm.module.module().functions[self.f_idx].code;
                match code.get(pc) {
                    Some(&i) => i,
                    None => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                }
            };
            if check_fuel {
                since_safepoint = since_safepoint.saturating_add(1);
            }
            if track_stats {
                self.vm.stats.instructions_executed =
                    self.vm.stats.instructions_executed.saturating_add(1);
            }

            let op = (ins >> 56) as u8;
            match op {
                0x40 => {
                    let (_, _, imm) = dec_ri(ins);
                    let target = rel_target(pc, imm as i32)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    if check_fuel && target <= pc {
                        self.charge_fuel(&mut since_safepoint, pc)?;
                    }
                    pc = target;
                }
                0x41 => {
                    let (rel, a, _) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)?;
                    if va != 0 {
                        let target = rel_target(pc, rel)
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        if check_fuel && target <= pc {
                            self.charge_fuel(&mut since_safepoint, pc)?;
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x42 => {
                    let (rel, a, _) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)?;
                    if va == 0 {
                        let target = rel_target(pc, rel)
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        if check_fuel && target <= pc {
                            self.charge_fuel(&mut since_safepoint, pc)?;
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x43..=0x48 => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                    let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                    if eval_cmp_i64(op - 0x43, va, vb) {
                        let target = rel_target(pc, rel)
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        if check_fuel && target <= pc {
                            self.charge_fuel(&mut since_safepoint, pc)?;
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x49..=0x4E => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)?;
                    let vb = self.get_reg_wide(b, num_regs, pc)?;
                    if eval_cmp_u64(op - 0x49, va, vb) {
                        let target = rel_target(pc, rel)
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        if check_fuel && target <= pc {
                            self.charge_fuel(&mut since_safepoint, pc)?;
                        }
                        pc = target;
                    } else {
                        pc += 1;
                    }
                }
                0x4F => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                    let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                    if va < vb {
                        let next = va.wrapping_add(1);
                        self.set_reg_wide(a, next as u64, num_regs, pc)?;
                        if next < vb {
                            let target = rel_target(pc, rel)
                                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                            if check_fuel && target <= pc {
                                self.charge_fuel(&mut since_safepoint, pc)?;
                            }
                            pc = target;
                            continue;
                        }
                    }
                    pc += 1;
                }
                0x50 => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.get_reg_wide(a, num_regs, pc)?;
                    let vb = self.get_reg_wide(b, num_regs, pc)?;
                    if va < vb {
                        let next = va.wrapping_add(1);
                        self.set_reg_wide(a, next, num_regs, pc)?;
                        if next < vb {
                            let target = rel_target(pc, rel)
                                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                            if check_fuel && target <= pc {
                                self.charge_fuel(&mut since_safepoint, pc)?;
                            }
                            pc = target;
                            continue;
                        }
                    }
                    pc += 1;
                }
                0x51 => {
                    let (_, dst, jt_idx) = dec_ri(ins);
                    let idx = self.get_reg_wide(dst, num_regs, pc)? as usize;
                    let target = self
                        .vm
                        .module
                        .module()
                        .jump_tables
                        .get(jt_idx as usize)
                        .and_then(|jt| jt.get(idx))
                        .copied()
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
                        as usize;
                    if check_fuel && target <= pc {
                        self.charge_fuel(&mut since_safepoint, pc)?;
                    }
                    pc = target;
                }
                0xA0 => {
                    let (dst, arg_base, fn_id) = dec_call(ins);
                    if check_fuel {
                        self.charge_fuel(&mut since_safepoint, pc)?;
                    }
                    let (pslots, ret_rt) = {
                        let callee = self
                            .vm
                            .module
                            .module()
                            .functions
                            .get(fn_id as usize)
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        (callee.param_reg_slots as usize, callee.ret_reg_ty)
                    };
                    let ret = self
                        .vm
                        .exec_subcall_wide(
                            fn_id,
                            self.reg_base + arg_base as usize,
                            pslots,
                            check_fuel,
                            track_stats,
                            self.host,
                            self.tier1,
                        )
                        .map_err(|e| self.append_frame(e, pc))?;
                    match (ret_rt, ret) {
                        (RegTy::Void, RawRet::Void) => {}
                        (RegTy::I128Lo, RawRet::I128(lo, hi)) => {
                            self.set_reg_wide(dst, lo, num_regs, pc)?;
                            self.set_reg_wide(dst + 1, hi, num_regs, pc)?;
                        }
                        (_, RawRet::Val(v)) => {
                            self.set_reg_wide(dst, v, num_regs, pc)?;
                        }
                        _ => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                    }
                    pc += 1;
                }
                0xA2 => {
                    let (_, _, a, _) = dec_rrr(ins);
                    return Ok(RawRet::Val(self.get_reg_wide(a, num_regs, pc)?));
                }
                0xA3 => {
                    let (_, _, a, _) = dec_rrr(ins);
                    return Ok(RawRet::I128(
                        self.get_reg_wide(a, num_regs, pc)?,
                        self.get_reg_wide(a + 1, num_regs, pc)?,
                    ));
                }
                0xA4 => return Ok(RawRet::Void),
                _ => {
                    if check_fuel && (0xAF..=0xBB).contains(&op) {
                        self.charge_fuel(&mut since_safepoint, pc)?;
                    }
                    self.exec_non_branch_op(op, ins, pc, num_regs)?;
                    pc += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn get_reg_wide(&self, r: u16, num_regs: usize, pc: usize) -> Result<u64, VmTrapError> {
        let ri = r as usize;
        if ri >= num_regs {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        }
        self.vm
            .reg_stack
            .get(self.reg_base + ri)
            .copied()
            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))
    }

    #[inline(always)]
    fn set_reg_wide(
        &mut self,
        r: u16,
        v: u64,
        num_regs: usize,
        pc: usize,
    ) -> Result<(), VmTrapError> {
        let ri = r as usize;
        if ri >= num_regs {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        }
        if let Some(slot) = self.vm.reg_stack.get_mut(self.reg_base + ri) {
            *slot = v;
            Ok(())
        } else {
            Err(self.wrap_trap(VmTrap::Unreachable, pc))
        }
    }

    #[cold]
    #[inline(never)]
    fn charge_fuel(&mut self, since_safepoint: &mut u64, pc: usize) -> Result<(), VmTrapError> {
        let cost = (*since_safepoint).max(1);
        *since_safepoint = 0;
        if self.vm.fuel_remaining < cost {
            self.vm.fuel_remaining = 0;
            let mut e = self.wrap_trap(VmTrap::OutOfFuel, pc);
            e.fuel_limit = self.vm.config.fuel_limit;
            return Err(e);
        }
        self.vm.fuel_remaining -= cost;
        Ok(())
    }

    #[inline(always)]
    fn eval_elem_ptr(
        &self,
        at: RegTy,
        base_val: u64,
        idx: u64,
        pc: usize,
    ) -> Result<u64, VmTrapError> {
        let m = self.vm.module.module();
        match at {
            RegTy::Slice(elid) => {
                let (region, len, off) =
                    decode_slice(base_val).map_err(|t| self.wrap_trap(t, pc))?;
                if idx >= len as u64 {
                    return Err(self.wrap_oob(idx, len as u64, pc));
                }
                let el = m
                    .layouts
                    .get(elid as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let elem_off = (idx as usize)
                    .checked_mul(stride)
                    .and_then(|d| off.checked_add(d))
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                Ok(encode_ptr(region, elem_off))
            }
            RegTy::MutPtr(lid) | RegTy::ConstPtr(lid) | RegTy::StateView(lid) => {
                let (region, off) = decode_ptr(base_val).map_err(|t| self.wrap_trap(t, pc))?;
                let lay = m
                    .layouts
                    .get(lid as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let LayoutKind::Array { cap, stride, .. } = lay.kind else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                if idx >= cap as u64 {
                    return Err(self.wrap_oob(idx, cap as u64, pc));
                }
                let elem_off = (idx as usize)
                    .checked_mul(stride as usize)
                    .and_then(|d| off.checked_add(d))
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                Ok(encode_ptr(region, elem_off))
            }
            _ => Err(self.wrap_trap(VmTrap::Unreachable, pc)),
        }
    }

    /// 全部非分支通用指令执行（复用于快速路径的冷分支与宽路径全量指令）。
    pub(crate) fn exec_non_branch_op(
        &mut self,
        op: u8,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let Some(opcode) = Opcode::from_u8(op) else {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        };
        match opcode {
            Opcode::Nop => Ok(()),
            Opcode::Mov => {
                let (_, dst, a, _) = dec_rrr(ins);
                let v = self.get_reg_wide(a, num_regs, pc)?;
                self.set_reg_wide(dst, v, num_regs, pc)
            }
            Opcode::MovI128 => {
                let (_, dst, a, _) = dec_rrr(ins);
                let lo = self.get_reg_wide(a, num_regs, pc)?;
                let hi = self.get_reg_wide(a + 1, num_regs, pc)?;
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            Opcode::ConstBool => {
                let (_, dst, imm) = dec_ri(ins);
                self.set_reg_wide(dst, imm as u64, num_regs, pc)
            }
            Opcode::ConstI32Sign => {
                let (_, dst, imm) = dec_ri(ins);
                self.set_reg_wide(dst, ((imm as i32) as i64) as u64, num_regs, pc)
            }
            Opcode::ConstU32Zero => {
                let (_, dst, imm) = dec_ri(ins);
                self.set_reg_wide(dst, imm as u64, num_regs, pc)
            }
            Opcode::Const64 => {
                let (_, dst, idx) = dec_ri(ins);
                let v = *self
                    .vm
                    .module
                    .module()
                    .const64
                    .get(idx as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.set_reg_wide(dst, v, num_regs, pc)
            }
            Opcode::ConstI128 => {
                let (_, dst, idx) = dec_ri(ins);
                let v = *self
                    .vm
                    .module
                    .module()
                    .const128
                    .get(idx as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let (lo, hi) = split_i128(v);
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            Opcode::ConstStr => {
                let (_, dst, idx) = dec_ri(ins);
                if (idx as usize) >= self.vm.strings.len() {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                }
                self.set_reg_wide(dst, idx as u64, num_regs, pc)
            }
            Opcode::AsConstPtr | Opcode::AsStateView => {
                let (_, dst, a, _) = dec_rrr(ins);
                let v = self.get_reg_wide(a, num_regs, pc)?;
                self.set_reg_wide(dst, v, num_regs, pc)
            }
            Opcode::AddI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                let r = va
                    .checked_add(vb)
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::SubI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                let r = va
                    .checked_sub(vb)
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::MulI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                let r = va
                    .checked_mul(vb)
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::DivI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                if vb == 0 {
                    return Err(self.wrap_trap(VmTrap::DivByZero, pc));
                }
                let r = va
                    .checked_div(vb)
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::RemI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                if vb == 0 {
                    return Err(self.wrap_trap(VmTrap::DivByZero, pc));
                }
                let r = va
                    .checked_rem(vb)
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::NegI64 => {
                let (aux, dst, a, _) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let r = va
                    .checked_neg()
                    .ok_or_else(|| self.wrap_trap(i64_ovf_trap(aux), pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::AddU64 => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let r = va
                    .checked_add(vb)
                    .ok_or_else(|| self.wrap_trap(VmTrap::IntOverflow, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::SubU64 => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let r = va
                    .checked_sub(vb)
                    .ok_or_else(|| self.wrap_trap(VmTrap::IntOverflow, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::MulU64 => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let r = va
                    .checked_mul(vb)
                    .ok_or_else(|| self.wrap_trap(VmTrap::IntOverflow, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::DivU64 => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                if vb == 0 {
                    return Err(self.wrap_trap(VmTrap::DivByZero, pc));
                }
                self.set_reg_wide(dst, va / vb, num_regs, pc)
            }
            Opcode::RemU64 => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                if vb == 0 {
                    return Err(self.wrap_trap(VmTrap::DivByZero, pc));
                }
                self.set_reg_wide(dst, va % vb, num_regs, pc)
            }
            Opcode::MulPriceQty => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                let scaled = ((va as i128) * (vb as i128)) / 100_000_000_i128;
                let r = i64::try_from(scaled)
                    .map_err(|_| self.wrap_trap(VmTrap::FixedOverflow, pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::MulFixedBps => {
                let (_, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                let scaled = ((va as i128) * (vb as i128)) / 10_000_i128;
                let r = i64::try_from(scaled)
                    .map_err(|_| self.wrap_trap(VmTrap::FixedOverflow, pc))?;
                self.set_reg_wide(dst, r as u64, num_regs, pc)
            }
            Opcode::FixedFromInt => {
                let (scale, dst, a, _) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let factor = 10_i64.pow(scale as u32);
                let res = va.checked_mul(factor).map(|v| (v as u64, 0));
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }

            // ---- 窄位宽整数、全方法族、I128 与转换 ----
            Opcode::IntBinNarrow => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let aop = ArithOp::from_u8(aux >> 4)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let w = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let r = eval_narrow_bin(w, aop, va, vb).map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::IntNegNarrow => {
                let (aux, dst, a, _) = dec_rrr(ins);
                let w = code_to_int_width(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let r = eval_narrow_neg(w, va).map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::IntMethod => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let mop = IntMethodOp::from_u8(aux >> 4)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let w = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = if mop == IntMethodOp::SatAbs {
                    0
                } else {
                    self.get_reg_wide(b, num_regs, pc)?
                };
                let r = eval_int_method(w, mop, va, vb).map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, r, num_regs, pc)
            }
            Opcode::IntCheckedBin => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let aop = ArithOp::from_u8(aux >> 4)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let w = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let res = eval_int_checked_bin(w, aop, va, vb).map(|v| (v, 0));
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::IntCheckedAbs => {
                let (aux, dst, a, _) = dec_rrr(ins);
                let w = code_to_int_width(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let res = eval_int_checked_abs(w, va).map(|v| (v, 0));
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::I128Bin => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let aop = ArithOp::from_u8(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let vb = combine_i128(
                    self.get_reg_wide(b, num_regs, pc)?,
                    self.get_reg_wide(b + 1, num_regs, pc)?,
                );
                let r = match aop {
                    ArithOp::Add => va.checked_add(vb).ok_or(VmTrap::IntOverflow),
                    ArithOp::Sub => va.checked_sub(vb).ok_or(VmTrap::IntOverflow),
                    ArithOp::Mul => va.checked_mul(vb).ok_or(VmTrap::IntOverflow),
                    ArithOp::Div => {
                        if vb == 0 {
                            Err(VmTrap::DivByZero)
                        } else {
                            va.checked_div(vb).ok_or(VmTrap::IntOverflow)
                        }
                    }
                    ArithOp::Rem => {
                        if vb == 0 {
                            Err(VmTrap::DivByZero)
                        } else {
                            va.checked_rem(vb).ok_or(VmTrap::IntOverflow)
                        }
                    }
                }
                .map_err(|t| self.wrap_trap(t, pc))?;
                let (lo, hi) = split_i128(r);
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            Opcode::I128Neg => {
                let (_, dst, a, _) = dec_rrr(ins);
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let r = va
                    .checked_neg()
                    .ok_or_else(|| self.wrap_trap(VmTrap::IntOverflow, pc))?;
                let (lo, hi) = split_i128(r);
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            Opcode::I128Cmp => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let vb = combine_i128(
                    self.get_reg_wide(b, num_regs, pc)?,
                    self.get_reg_wide(b + 1, num_regs, pc)?,
                );
                let cond = CmpCond::from_u8(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let res = match cond {
                    CmpCond::Eq => va == vb,
                    CmpCond::Ne => va != vb,
                    CmpCond::Lt => va < vb,
                    CmpCond::Le => va <= vb,
                    CmpCond::Gt => va > vb,
                    CmpCond::Ge => va >= vb,
                };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::I128Method => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let mop = IntMethodOp::from_u8(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let r = match mop {
                    IntMethodOp::SatAbs => Ok(va.saturating_abs()),
                    _ => {
                        let vb = combine_i128(
                            self.get_reg_wide(b, num_regs, pc)?,
                            self.get_reg_wide(b + 1, num_regs, pc)?,
                        );
                        match mop {
                            IntMethodOp::SatAdd => Ok(va.saturating_add(vb)),
                            IntMethodOp::SatSub => Ok(va.saturating_sub(vb)),
                            IntMethodOp::SatMul => Ok(va.saturating_mul(vb)),
                            IntMethodOp::Min => Ok(va.min(vb)),
                            IntMethodOp::Max => Ok(va.max(vb)),
                            IntMethodOp::RemEuclid => {
                                if vb == 0 {
                                    Err(VmTrap::DivByZero)
                                } else {
                                    va.checked_rem_euclid(vb).ok_or(VmTrap::IntOverflow)
                                }
                            }
                            IntMethodOp::SatAbs => unreachable!(),
                        }
                    }
                }
                .map_err(|t| self.wrap_trap(t, pc))?;
                let (lo, hi) = split_i128(r);
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            Opcode::I128CheckedBin => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let aop = ArithOp::from_u8(aux)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let vb = combine_i128(
                    self.get_reg_wide(b, num_regs, pc)?,
                    self.get_reg_wide(b + 1, num_regs, pc)?,
                );
                let res = match aop {
                    ArithOp::Add => va.checked_add(vb),
                    ArithOp::Sub => va.checked_sub(vb),
                    ArithOp::Mul => va.checked_mul(vb),
                    ArithOp::Div => va.checked_div(vb),
                    ArithOp::Rem => None,
                }
                .map(split_i128);
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::I128CheckedAbs => {
                let (_, dst, a, _) = dec_rrr(ins);
                let va = combine_i128(
                    self.get_reg_wide(a, num_regs, pc)?,
                    self.get_reg_wide(a + 1, num_regs, pc)?,
                );
                let res = va.checked_abs().map(split_i128);
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::IntWiden => {
                let (aux, dst, a, _) = dec_rrr(ins);
                let sw = code_to_int_width(aux >> 4)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let dw = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let v128 = self.read_int_as_i128(sw, a, num_regs, pc)?;
                self.write_i128_as_int(dw, dst, v128, num_regs, pc)
            }
            Opcode::IntTryNarrow => {
                let (aux, dst, a, _) = dec_rrr(ins);
                let sw = code_to_int_width(aux >> 4)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let dw = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let v128 = self.read_int_as_i128(sw, a, num_regs, pc)?;
                let (lo_b, hi_b) = dw.bounds_i128();
                let res = if v128 >= lo_b && v128 <= hi_b {
                    Some(encode_i128_for_width(dw, v128))
                } else {
                    None
                };
                let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
                let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.vm
                    .write_option_scalar(dst_ptr, opt_lid, res)
                    .map_err(|t| self.wrap_trap(t, pc))
            }

            // ---- 布尔、比较与结构相等 ----
            Opcode::NotBool => {
                let (_, dst, a, _) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                self.set_reg_wide(dst, u64::from(va == 0), num_regs, pc)
            }
            Opcode::CmpBool => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let eq = (self.get_reg_wide(a, num_regs, pc)? != 0)
                    == (self.get_reg_wide(b, num_regs, pc)? != 0);
                let res = if aux == 0 { eq } else { !eq };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::CmpI64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)? as i64;
                let vb = self.get_reg_wide(b, num_regs, pc)? as i64;
                self.set_reg_wide(dst, u64::from(eval_cmp_i64(aux, va, vb)), num_regs, pc)
            }
            Opcode::CmpU64 => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                self.set_reg_wide(dst, u64::from(eval_cmp_u64(aux, va, vb)), num_regs, pc)
            }
            Opcode::CmpNarrow => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let cond = aux >> 4;
                let w = code_to_int_width(aux & 0x0F)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let res = if w.is_signed() {
                    eval_cmp_i64(cond, va as i64, vb as i64)
                } else {
                    eval_cmp_u64(cond, va, vb)
                };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::StrEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let ha = self.get_reg_wide(a, num_regs, pc)?;
                let hb = self.get_reg_wide(b, num_regs, pc)?;
                let eq = if ha == hb {
                    if (ha as usize) >= self.vm.strings.len() {
                        return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                    }
                    true
                } else {
                    let sa = self
                        .vm
                        .strings
                        .get(ha as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let sb = self
                        .vm
                        .strings
                        .get(hb as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    sa == sb
                };
                let res = if aux == 0 { eq } else { !eq };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::SliceEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let RegTy::Slice(elid) = self.vm.module.module().functions[self.f_idx].reg_types[a as usize] else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                let eq = self
                    .vm
                    .slice_eq(elid, va, vb)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let res = if aux == 0 { eq } else { !eq };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::OptSliceEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let va = self.get_reg_wide(a, num_regs, pc)?;
                let vb = self.get_reg_wide(b, num_regs, pc)?;
                let RegTy::OptSlice(elid) = self.vm.module.module().functions[self.f_idx].reg_types[a as usize] else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                let a_none = (va >> 62) == 3;
                let b_none = (vb >> 62) == 3;
                let eq = match (a_none, b_none) {
                    (true, true) => true,
                    (false, false) => self
                        .vm
                        .slice_eq(elid, va, vb)
                        .map_err(|t| self.wrap_trap(t, pc))?,
                    _ => false,
                };
                let res = if aux == 0 { eq } else { !eq };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }
            Opcode::AggEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let (ra, oa) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (rb, ob) = decode_ptr(self.get_reg_wide(b, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let eq = self
                    .vm
                    .agg_eq_at(lid, ra, oa, rb, ob)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let res = if aux == 0 { eq } else { !eq };
                self.set_reg_wide(dst, u64::from(res), num_regs, pc)
            }

            // ---- 栈槽、积类型内存与叶值读写 ----
            Opcode::FrameSlotPtr => {
                let (_, dst, slot_idx) = dec_ri(ins);
                let slot_off = self.vm.module.module().functions[self.f_idx]
                    .frame_slots
                    .get(slot_idx as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
                    .offset as usize;
                self.set_reg_wide(
                    dst,
                    encode_ptr(REGION_STACK, self.frame_base + slot_off),
                    num_regs,
                    pc,
                )
            }
            Opcode::FieldMutPtr | Opcode::FieldConstPtr => {
                let (dst, base, off24) = dec_ptr_off(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let new_off = off
                    .checked_add(off24 as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.set_reg_wide(dst, encode_ptr(region, new_off), num_regs, pc)
            }
            Opcode::LoadVal => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let kind = &self.vm.module.module().layouts[lid as usize].kind;
                let (lo, hi_opt) = self
                    .vm
                    .load_leaf_at(region, off, kind)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                if let Some(hi) = hi_opt {
                    self.set_reg_wide(dst + 1, hi, num_regs, pc)?;
                }
                Ok(())
            }
            Opcode::StoreVal => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let kind = self.vm.module.module().layouts[lid as usize].kind.clone();
                let lo = self.get_reg_wide(a, num_regs, pc)?;
                let hi = if matches!(kind, LayoutKind::Int(IntWidth::I128)) {
                    self.get_reg_wide(a + 1, num_regs, pc)?
                } else {
                    0
                };
                self.vm
                    .store_leaf_at(region, off, &kind, lo, hi)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::ZeroMem => {
                let (_, dst, size) = dec_ri(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.vm
                    .mem_write_fill(region, off, size as usize, 0)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::CopyBytes => {
                let (dst, src, len24) = dec_ptr_off(ins);
                let (dr, doff) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (sr, soff) = decode_ptr(self.get_reg_wide(src, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.vm
                    .copy_mem(dr, doff, sr, soff, len24 as usize)
                    .map_err(|t| self.wrap_trap(t, pc))
            }

            // ---- 积类型直偏移 Load*Off / Store*Off ----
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
                let (region, off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let abs = off
                    .checked_add(off24 as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let kind = load_off_layout_kind(opcode);
                let (lo, hi_opt) = self
                    .vm
                    .load_leaf_at(region, abs, &kind)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                if let Some(hi) = hi_opt {
                    self.set_reg_wide(dst + 1, hi, num_regs, pc)?;
                }
                Ok(())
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
                let (val_r, base, off24) = dec_ptr_off(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let abs = off
                    .checked_add(off24 as usize)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let kind = store_off_layout_kind(opcode);
                let lo = self.get_reg_wide(val_r, num_regs, pc)?;
                let hi = if opcode == Opcode::StoreI128Off {
                    self.get_reg_wide(val_r + 1, num_regs, pc)?
                } else {
                    0
                };
                self.vm
                    .store_leaf_at(region, abs, &kind, lo, hi)
                    .map_err(|t| self.wrap_trap(t, pc))
            }

            // ---- 原子受检和类型指令 ----
            Opcode::ReadTag => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let lay = &self.vm.module.module().layouts[lid as usize];
                let tag = self
                    .vm
                    .read_tag_at(region, off, lay)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, tag, num_regs, pc)
            }
            Opcode::InitVariant => {
                let (_, dst, var_idx) = dec_ri(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (sz, tb) = {
                    let m = self.vm.module.module();
                    let lid = m.functions[self.f_idx].reg_types[dst as usize]
                        .ptr_layout()
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let lay = &m.layouts[lid as usize];
                    (
                        lay.size as usize,
                        lay.sum_tag_bytes()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?,
                    )
                };
                self.vm
                    .write_init_variant(region, off, sz, tb, var_idx)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::VariantStoreField => {
                let (src_r, base, var12, fld12) = dec_ptr_var(ins);
                let (base_reg, base_off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (abs_off, fld_size, fld_leaf_kind) = {
                    let m = self.vm.module.module();
                    let sum_lid = m.functions[self.f_idx].reg_types[base as usize]
                        .ptr_layout()
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let sum_lay = &m.layouts[sum_lid as usize];
                    let cur_tag = self
                        .vm
                        .read_tag_at(base_reg, base_off, sum_lay)
                        .map_err(|t| self.wrap_trap(t, pc))?;
                    if cur_tag != var12 as u64 {
                        return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                    }
                    let (rel_off, fld_lid) = sum_lay
                        .sum_variant_field(var12 as usize, fld12 as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let fld_lay = &m.layouts[fld_lid as usize];
                    let abs = base_off
                        .checked_add(rel_off as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let leaf = if fld_lay.is_leaf() {
                        Some(fld_lay.kind.clone())
                    } else {
                        None
                    };
                    (abs, fld_lay.size as usize, leaf)
                };
                if let Some(kind) = fld_leaf_kind {
                    let lo = self.get_reg_wide(src_r, num_regs, pc)?;
                    let hi = if matches!(kind, LayoutKind::Int(IntWidth::I128)) {
                        self.get_reg_wide(src_r + 1, num_regs, pc)?
                    } else {
                        0
                    };
                    self.vm
                        .store_leaf_at(base_reg, abs_off, &kind, lo, hi)
                        .map_err(|t| self.wrap_trap(t, pc))
                } else {
                    let (sr, soff) = decode_ptr(self.get_reg_wide(src_r, num_regs, pc)?)
                        .map_err(|t| self.wrap_trap(t, pc))?;
                    self.vm
                        .copy_mem(base_reg, abs_off, sr, soff, fld_size)
                        .map_err(|t| self.wrap_trap(t, pc))
                }
            }
            Opcode::VariantLoadField => {
                let (dst, base, var12, fld12) = dec_ptr_var(ins);
                let (base_reg, base_off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (abs_off, fld_size, fld_leaf_kind, dst_rt) = {
                    let m = self.vm.module.module();
                    let f = &m.functions[self.f_idx];
                    let sum_lid = f.reg_types[base as usize]
                        .ptr_layout()
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let sum_lay = &m.layouts[sum_lid as usize];
                    let cur_tag = self
                        .vm
                        .read_tag_at(base_reg, base_off, sum_lay)
                        .map_err(|t| self.wrap_trap(t, pc))?;
                    if cur_tag != var12 as u64 {
                        return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                    }
                    let (rel_off, fld_lid) = sum_lay
                        .sum_variant_field(var12 as usize, fld12 as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let fld_lay = &m.layouts[fld_lid as usize];
                    let abs = base_off
                        .checked_add(rel_off as usize)
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let leaf = if fld_lay.is_leaf() {
                        Some(fld_lay.kind.clone())
                    } else {
                        None
                    };
                    (abs, fld_lay.size as usize, leaf, f.reg_types[dst as usize])
                };
                if let Some(kind) = fld_leaf_kind {
                    let (lo, hi_opt) = self
                        .vm
                        .load_leaf_at(base_reg, abs_off, &kind)
                        .map_err(|t| self.wrap_trap(t, pc))?;
                    self.set_reg_wide(dst, lo, num_regs, pc)?;
                    if let Some(hi) = hi_opt {
                        self.set_reg_wide(dst + 1, hi, num_regs, pc)?;
                    }
                    Ok(())
                } else if matches!(dst_rt, RegTy::ConstPtr(_)) {
                    // Hotfix 只读冷态嵌套投影（R3-M01：直接产出只读 ConstPtr）
                    self.set_reg_wide(dst, encode_ptr(base_reg, abs_off), num_regs, pc)
                } else {
                    // 常规聚合：原子拷出至独立非重叠本地槽
                    let (dr, doff) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
                        .map_err(|t| self.wrap_trap(t, pc))?;
                    self.vm
                        .copy_mem(dr, doff, base_reg, abs_off, fld_size)
                        .map_err(|t| self.wrap_trap(t, pc))
                }
            }

            // ---- 数组与 Slice ----
            Opcode::ArrayAsSlice => {
                let (dst, base, len24) = dec_ptr_off(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(base, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, encode_slice(region, len24 as usize, off), num_regs, pc)
            }
            Opcode::ElemMutPtr | Opcode::ElemConstPtr => {
                let (_, dst, a, b) = dec_rrr(ins);
                let idx = self.get_reg_wide(b, num_regs, pc)?;
                let base_val = self.get_reg_wide(a, num_regs, pc)?;
                let at = self.vm.module.module().functions[self.f_idx].reg_types[a as usize];
                let ptr_bits = self.eval_elem_ptr(at, base_val, idx, pc)?;
                self.set_reg_wide(dst, ptr_bits, num_regs, pc)
            }
            Opcode::SliceLen => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (_, len, _) = decode_slice(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, len as u64, num_regs, pc)
            }
            Opcode::SliceSub => {
                let (_, dst, a, b) = dec_rrr(ins);
                let (region, len, off) = decode_slice(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let start = self.get_reg_wide(b, num_regs, pc)?;
                let end = self.get_reg_wide(b + 1, num_regs, pc)?;
                let out = if start <= end && end <= len as u64 {
                    let RegTy::Slice(elid) = self.vm.module.module().functions[self.f_idx].reg_types[a as usize] else {
                        return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                    };
                    let el = &self.vm.module.module().layouts[elid as usize];
                    let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    let new_off = (start as usize)
                        .checked_mul(stride)
                        .and_then(|d| off.checked_add(d))
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                    encode_slice(region, (end - start) as usize, new_off)
                } else {
                    OPT_SLICE_NONE
                };
                self.set_reg_wide(dst, out, num_regs, pc)
            }
            Opcode::OptSliceNone => {
                let (_, dst, _) = dec_ri(ins);
                self.set_reg_wide(dst, OPT_SLICE_NONE, num_regs, pc)
            }
            Opcode::OptSliceSome => {
                let (_, dst, a, _) = dec_rrr(ins);
                let v = self.get_reg_wide(a, num_regs, pc)?;
                self.set_reg_wide(dst, v, num_regs, pc)
            }
            Opcode::OptSliceIsSome => {
                let (_, dst, a, _) = dec_rrr(ins);
                let v = self.get_reg_wide(a, num_regs, pc)?;
                self.set_reg_wide(dst, u64::from((v >> 62) != 3), num_regs, pc)
            }
            Opcode::OptSliceUnwrap => {
                let (_, dst, a, _) = dec_rrr(ins);
                let v = self.get_reg_wide(a, num_regs, pc)?;
                if (v >> 62) == 3 {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                }
                self.set_reg_wide(dst, v, num_regs, pc)
            }

            // ---- 不透明容器 FixedStr & RingBuf ----
            Opcode::FixedStrFromStr => self.exec_fixed_str_from_str(ins, pc, num_regs),
            Opcode::FixedStrFromAscii => self.exec_fixed_str_from_ascii(ins, pc, num_regs),
            Opcode::FixedStrLen => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let LayoutKind::FixedStr { cap } = self.vm.module.module().layouts[lid as usize].kind else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                let len = read_u64_le(
                    self.vm
                        .mem_read(region, off, 8)
                        .map_err(|t| self.wrap_trap(t, pc))?,
                );
                if len > cap as u64 {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                }
                self.set_reg_wide(dst, len, num_regs, pc)
            }
            Opcode::FixedStrByteAt => self.exec_fixed_str_byte_at(ins, pc, num_regs),
            Opcode::FixedStrToUpper => self.exec_fixed_str_to_upper(ins, pc, num_regs),
            Opcode::FixedStrEqStr => self.exec_fixed_str_eq_str(ins, pc, num_regs),
            Opcode::RingBufLen => {
                let (_, dst, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (_, len) = self
                    .read_ringbuf_header(a, region, off)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, len as u64, num_regs, pc)
            }
            Opcode::RingBufGet => self.exec_ringbuf_get(ins, pc, num_regs),
            Opcode::RingBufLast => self.exec_ringbuf_last(ins, pc, num_regs),
            Opcode::RingBufPushOverwrite => self.exec_ringbuf_push_overwrite(ins, pc, num_regs),
            Opcode::RingBufTryPush => self.exec_ringbuf_try_push(ins, pc, num_regs),
            Opcode::RingBufPopFront => self.exec_ringbuf_pop_front(ins, pc, num_regs),
            Opcode::RingBufClear => {
                let (_, _, a, _) = dec_rrr(ins);
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let sz = self.vm.module.module().layouts[lid as usize].size as usize;
                self.vm
                    .mem_write_fill(region, off, sz, 0)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
            Opcode::RingBufElemConstPtr => {
                let (_, dst, a, b) = dec_rrr(ins);
                let idx = self.get_reg_wide(b, num_regs, pc)?;
                let (region, off) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let (head, len) = self
                    .read_ringbuf_header(a, region, off)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                if idx >= len as u64 {
                    return Err(self.wrap_oob(idx, len as u64, pc));
                }
                let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let LayoutKind::RingBuf {
                    cap,
                    stride,
                    slots_off,
                    ..
                } = self.vm.module.module().layouts[lid as usize].kind
                else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                let cap_u = cap as u64;
                // 闭环 R2-m01：无溢出环回取模
                let slot = ((head as u64 % cap_u) + idx) % cap_u;
                let elem_off = off
                    .checked_add(slots_off as usize)
                    .and_then(|v| v.checked_add((slot as usize).checked_mul(stride as usize)?))
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.set_reg_wide(dst, encode_ptr(region, elem_off), num_regs, pc)
            }
            op_enum @ (Opcode::LayoutDebug
            | Opcode::LayoutToJson
            | Opcode::LayoutFromJson
            | Opcode::LayoutToBytes
            | Opcode::LayoutFromBytes
            | Opcode::StrConcat) => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let writes_reg = matches!(
                    op_enum,
                    Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::StrConcat
                );
                let dst_v = if writes_reg {
                    0
                } else {
                    self.get_reg_wide(dst, num_regs, pc)?
                };
                let a_is_unit = matches!(
                    op_enum,
                    Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
                ) && matches!(
                    self.vm
                        .module
                        .module()
                        .layouts
                        .get(b as usize)
                        .map(|l| &l.kind),
                    Some(LayoutKind::Unit)
                );
                let a_lo = if a_is_unit {
                    0
                } else {
                    self.get_reg_wide(a, num_regs, pc)?
                };
                let a_is_i128 = !a_is_unit
                    && matches!(
                        op_enum,
                        Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
                    )
                    && matches!(
                        self.vm.module.module().functions[self.f_idx]
                            .reg_types
                            .get(a as usize),
                        Some(RegTy::I128Lo)
                    );
                let third = if op_enum == Opcode::StrConcat {
                    self.get_reg_wide(b, num_regs, pc)?
                } else if a_is_i128 {
                    self.get_reg_wide(a + 1, num_regs, pc)?
                } else {
                    0
                };
                let lid = if op_enum == Opcode::StrConcat {
                    0
                } else {
                    b as u32
                };
                let dst_lid = if writes_reg {
                    0
                } else {
                    self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                        .ptr_layout()
                        .unwrap_or(0)
                };
                let out = self
                    .vm
                    .jit_derive_or_str_op(op_enum as u8, aux, lid, [dst_v, a_lo, third, dst_lid as u64])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                if writes_reg {
                    self.set_reg_wide(dst, out, num_regs, pc)
                } else {
                    Ok(())
                }
            }
            Opcode::StrOp => {
                let (sub, dst, a, b) = dec_rrr(ins);
                let kind = StrOpKind::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let writes_opt = kind.writes_option_ptr();
                let dst_v = if writes_opt {
                    self.get_reg_wide(dst, num_regs, pc)?
                } else {
                    0
                };
                let opt_lid = if writes_opt {
                    self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                        .ptr_layout()
                        .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
                } else {
                    0
                };
                let a_v = self.get_reg_wide(a, num_regs, pc)?;
                let b_v = if matches!(kind, StrOpKind::Len | StrOpKind::IsEmpty | StrOpKind::Trim) {
                    0
                } else {
                    self.get_reg_wide(b, num_regs, pc)?
                };
                let b1_v = if kind.uses_b_pair() {
                    self.get_reg_wide(b + 1, num_regs, pc)?
                } else {
                    0
                };
                let out = self
                    .vm
                    .jit_derive_or_str_op(Opcode::StrOp as u8, sub, opt_lid, [dst_v, a_v, b_v, b1_v])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                if writes_opt {
                    Ok(())
                } else {
                    self.set_reg_wide(dst, out, num_regs, pc)
                }
            }

            // ---- `std::hot` 隔离托管堆指令（v0.4: 0xB0..=0xBB） ----
            Opcode::HotNew => {
                let (sub, dst, a, _b) = dec_rrr(ins);
                let kind = HotNewKind::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let dst_lid = self.vm.module.module().functions[self.f_idx].reg_types[dst as usize]
                    .hot_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                // 仅按构造子种类判定是否消费源寄存器 `a`（`r0` 亦为合法入参寄存器）。
                let has_arg = matches!(
                    kind,
                    HotNewKind::StrBufWithCap
                        | HotNewKind::StrBufFromStr
                        | HotNewKind::ListWithCap
                        | HotNewKind::JsonBool
                        | HotNewKind::JsonInt
                        | HotNewKind::JsonStr
                );
                let a_val = if has_arg {
                    self.get_reg_wide(a, num_regs, pc)?
                } else {
                    0
                };
                let out = self
                    .vm
                    .jit_hot_heap_op(op, sub, dst_lid, &[a_val])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, out, num_regs, pc)
            }
            Opcode::HotClone => {
                let (aux, dst, src, _b) = dec_rrr(ins);
                let src_h = self.get_reg_wide(src, num_regs, pc)?;
                let out = self
                    .vm
                    .jit_hot_heap_op(op, aux, 0, &[src_h])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, out, num_regs, pc)
            }
            Opcode::HotCloneAgg => {
                let (aux, dst_ptr, src_ptr, _b) = dec_rrr(ins);
                let dst_lid = self.vm.module.module().functions[self.f_idx].reg_types
                    [dst_ptr as usize]
                    .ptr_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let dp = self.get_reg_wide(dst_ptr, num_regs, pc)?;
                let sp = self.get_reg_wide(src_ptr, num_regs, pc)?;
                let _ = self
                    .vm
                    .jit_hot_heap_op(op, aux, dst_lid, &[dp, sp])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                Ok(())
            }
            Opcode::HotLen => {
                let (aux, dst, handle, _b) = dec_rrr(ins);
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                let out = self
                    .vm
                    .jit_hot_heap_op(op, aux, 0, &[h])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, out, num_regs, pc)
            }
            Opcode::HotClear => {
                let (aux, _dst, handle, _b) = dec_rrr(ins);
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                let _ = self
                    .vm
                    .jit_hot_heap_op(op, aux, 0, &[h])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                Ok(())
            }
            Opcode::HotStrBufOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let sop = HotStrBufOp::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                match sop {
                    HotStrBufOp::PushStr | HotStrBufOp::PushByte => {
                        let av = self.get_reg_wide(arg, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, 0, &[h, av])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotStrBufOp::AsStr => {
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, 0, &[h])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                }
            }
            Opcode::HotListOp => {
                let (sub, dst_or_val, handle, arg) = dec_rrr(ins);
                let lop = HotListOp::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let hlid = self.vm.module.module().functions[self.f_idx].reg_types[handle as usize]
                    .hot_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let elem_lid = match self.vm.module.module().layouts.get(hlid as usize).map(|l| &l.kind) {
                    Some(&LayoutKind::HotList { elem_layout }) => elem_layout,
                    _ => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let elem_is_i128 = matches!(
                    self.vm.module.module().layouts.get(elem_lid as usize).map(|l| &l.kind),
                    Some(LayoutKind::Int(IntWidth::I128))
                );
                let elem_is_unit = matches!(
                    self.vm.module.module().layouts.get(elem_lid as usize).map(|l| &l.kind),
                    Some(LayoutKind::Unit)
                );
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                match lop {
                    HotListOp::Push => {
                        let lo = if elem_is_unit {
                            0
                        } else {
                            self.get_reg_wide(arg, num_regs, pc)?
                        };
                        let hi = if elem_is_i128 {
                            self.get_reg_wide(arg + 1, num_regs, pc)?
                        } else {
                            0
                        };
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, hlid, &[h, lo, hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotListOp::Pop => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst_or_val as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst_or_val, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, h])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotListOp::Get => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst_or_val as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst_or_val, num_regs, pc)?;
                        let idx = self.get_reg_wide(arg, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, h, idx])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotListOp::Set => {
                        let idx = self.get_reg_wide(arg, num_regs, pc)?;
                        let lo = if elem_is_unit {
                            0
                        } else {
                            self.get_reg_wide(arg + 1, num_regs, pc)?
                        };
                        let hi = if elem_is_i128 {
                            self.get_reg_wide(arg + 2, num_regs, pc)?
                        } else {
                            0
                        };
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, hlid, &[h, idx, lo, hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst_or_val, out, num_regs, pc)
                    }
                }
            }
            Opcode::HotMapOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let mop = HotMapOp::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let hlid = self.vm.module.module().functions[self.f_idx].reg_types[handle as usize]
                    .hot_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let (key_lid, val_lid) = match self.vm.module.module().layouts.get(hlid as usize).map(|l| &l.kind) {
                    Some(&LayoutKind::HotMap { key_layout, val_layout }) => (key_layout, val_layout),
                    _ => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let (k_slots, k_i128) = match self.vm.module.module().layouts.get(key_lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::Unit) => (0u16, false),
                    Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                    Some(_) => (1u16, false),
                    None => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let (v_slots, v_i128) = match self.vm.module.module().layouts.get(val_lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::Unit) => (0u16, false),
                    Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                    Some(_) => (1u16, false),
                    None => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                match mop {
                    HotMapOp::Insert => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst, num_regs, pc)?;
                        let k_lo = if k_slots > 0 { self.get_reg_wide(arg, num_regs, pc)? } else { 0 };
                        let k_hi = if k_i128 { self.get_reg_wide(arg + 1, num_regs, pc)? } else { 0 };
                        let v_base = arg + k_slots;
                        let v_lo = if v_slots > 0 { self.get_reg_wide(v_base, num_regs, pc)? } else { 0 };
                        let v_hi = if v_i128 { self.get_reg_wide(v_base + 1, num_regs, pc)? } else { 0 };
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, h, k_lo, k_hi, v_lo, v_hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotMapOp::Get | HotMapOp::Remove => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst, num_regs, pc)?;
                        let k_lo = if k_slots > 0 { self.get_reg_wide(arg, num_regs, pc)? } else { 0 };
                        let k_hi = if k_i128 { self.get_reg_wide(arg + 1, num_regs, pc)? } else { 0 };
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, h, k_lo, k_hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotMapOp::ContainsKey => {
                        let k_lo = if k_slots > 0 { self.get_reg_wide(arg, num_regs, pc)? } else { 0 };
                        let k_hi = if k_i128 { self.get_reg_wide(arg + 1, num_regs, pc)? } else { 0 };
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, hlid, &[h, k_lo, k_hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                    HotMapOp::Keys => {
                        let dst_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .hot_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, dst_lid, &[h])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                }
            }
            Opcode::HotSetOp => {
                let (sub, dst, handle, arg) = dec_rrr(ins);
                let sop = HotSetOp::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let hlid = self.vm.module.module().functions[self.f_idx].reg_types[handle as usize]
                    .hot_layout()
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let elem_lid = match self.vm.module.module().layouts.get(hlid as usize).map(|l| &l.kind) {
                    Some(&LayoutKind::HotSet { elem_layout }) => elem_layout,
                    _ => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let (e_slots, e_i128) = match self.vm.module.module().layouts.get(elem_lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::Unit) => (0u16, false),
                    Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                    Some(_) => (1u16, false),
                    None => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                };
                let h = self.get_reg_wide(handle, num_regs, pc)?;
                match sop {
                    HotSetOp::Insert | HotSetOp::Contains | HotSetOp::Remove => {
                        let e_lo = if e_slots > 0 { self.get_reg_wide(arg, num_regs, pc)? } else { 0 };
                        let e_hi = if e_i128 { self.get_reg_wide(arg + 1, num_regs, pc)? } else { 0 };
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, hlid, &[h, e_lo, e_hi])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                    HotSetOp::ToList => {
                        let dst_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .hot_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, dst_lid, &[h])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                }
            }
            Opcode::HotJsonOp => {
                let (sub, dst, handle_or_str, arg) = dec_rrr(ins);
                let jop = HotJsonOp::from_u8(sub)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let v0 = self.get_reg_wide(handle_or_str, num_regs, pc)?;
                match jop {
                    HotJsonOp::Parse | HotJsonOp::DecimalStr => {
                        let res_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, res_lid, &[v0, dp])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotJsonOp::Stringify | HotJsonOp::IsNull => {
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, 0, &[v0])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                    HotJsonOp::AsBool
                    | HotJsonOp::AsI64
                    | HotJsonOp::AsDecimalStr
                    | HotJsonOp::AsStr => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, v0])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotJsonOp::GetIndex | HotJsonOp::GetField => {
                        let opt_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .ptr_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let dp = self.get_reg_wide(dst, num_regs, pc)?;
                        let av = self.get_reg_wide(arg, num_regs, pc)?;
                        let _ = self
                            .vm
                            .jit_hot_heap_op(op, sub, opt_lid, &[dp, v0, av])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        Ok(())
                    }
                    HotJsonOp::Push | HotJsonOp::RemoveField => {
                        let av = self.get_reg_wide(arg, num_regs, pc)?;
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, 0, &[v0, av])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                    HotJsonOp::SetField => {
                        let k = self.get_reg_wide(arg, num_regs, pc)?;
                        let v = self.get_reg_wide(arg + 1, num_regs, pc)?;
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, 0, &[v0, k, v])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                    HotJsonOp::Keys => {
                        let dst_lid = self.vm.module.module().functions[self.f_idx].reg_types
                            [dst as usize]
                            .hot_layout()
                            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                        let out = self
                            .vm
                            .jit_hot_heap_op(op, sub, dst_lid, &[v0])
                            .map_err(|t| self.wrap_trap(t, pc))?;
                        self.set_reg_wide(dst, out, num_regs, pc)
                    }
                }
            }
            Opcode::HotEq => {
                let (aux, dst, a, b) = dec_rrr(ins);
                let ha = self.get_reg_wide(a, num_regs, pc)?;
                let hb = self.get_reg_wide(b, num_regs, pc)?;
                let out = self
                    .vm
                    .jit_hot_heap_op(op, aux, 0, &[ha, hb])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.set_reg_wide(dst, out, num_regs, pc)
            }
            Opcode::HotGcSafepoint => {
                let _ = self
                    .vm
                    .jit_hot_heap_op(op, 0, 0, &[])
                    .map_err(|t| self.wrap_trap(t, pc))?;
                Ok(())
            }

            // ---- 效应调用、词法处理器与陷阱 ----
            Opcode::EffectCall => self.exec_effect_call(ins, pc, num_regs),
            Opcode::PushHandler => {
                let (_, arg_base, hid) = dec_call(ins);
                let new_h = self
                    .vm
                    .push_handler_node(hid, self.reg_base, arg_base, self.vm.active_handler)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                self.vm.active_handler = Some(new_h);
                Ok(())
            }
            Opcode::PopHandler => {
                let Some(idx) = self.vm.active_handler else {
                    return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                };
                let parent = self
                    .vm
                    .handler_nodes
                    .get(idx)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
                    .parent;
                self.vm.active_handler = parent;
                // Verifier P5A 保证同帧内严格 LIFO 配对，及时弹出顶层节点防止循环内 `with` 堆膨胀
                if idx + 1 == self.vm.handler_nodes.len() {
                    self.vm.handler_nodes.pop();
                }
                Ok(())
            }
            Opcode::Trap => {
                let (_, _, kind_raw) = dec_ri(ins);
                let trap = TrapKind::from_u32(kind_raw)
                    .map(VmTrap::from_trap_kind)
                    .unwrap_or(VmTrap::Unreachable);
                Err(self.wrap_trap(trap, pc))
            }
            Opcode::AssertTrue => {
                let (_, dst, kind_raw) = dec_ri(ins);
                if self.get_reg_wide(dst, num_regs, pc)? == 0 {
                    let trap = TrapKind::from_u32(kind_raw)
                        .map(VmTrap::from_trap_kind)
                        .unwrap_or(VmTrap::Unreachable);
                    return Err(self.wrap_trap(trap, pc));
                }
                Ok(())
            }

            // 分支/调用/返回指令应已在外层分发处理
            _ => Err(self.wrap_trap(VmTrap::Unreachable, pc)),
        }
    }

    // ==================== 冷路径复杂指令实现 ====================

    fn read_int_as_i128(
        &self,
        w: IntWidth,
        r: u16,
        num_regs: usize,
        pc: usize,
    ) -> Result<i128, VmTrapError> {
        if w == IntWidth::I128 {
            Ok(combine_i128(
                self.get_reg_wide(r, num_regs, pc)?,
                self.get_reg_wide(r + 1, num_regs, pc)?,
            ))
        } else {
            let v = self.get_reg_wide(r, num_regs, pc)?;
            if w.is_signed() {
                Ok((v as i64) as i128)
            } else {
                Ok(v as i128)
            }
        }
    }

    fn write_i128_as_int(
        &mut self,
        w: IntWidth,
        dst: u16,
        v: i128,
        num_regs: usize,
        pc: usize,
    ) -> Result<(), VmTrapError> {
        let (lo, hi) = encode_i128_for_width(w, v);
        self.set_reg_wide(dst, lo, num_regs, pc)?;
        if w == IntWidth::I128 {
            self.set_reg_wide(dst + 1, hi, num_regs, pc)?;
        }
        Ok(())
    }

    fn exec_fixed_str_from_str(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, _) = dec_rrr(ins);
        let h = self.get_reg_wide(a, num_regs, pc)? as usize;
        let (dr, doff) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (opt_size, payload_off, cap) = {
            let m = self.vm.module.module();
            let opt_lid = m.functions[self.f_idx].reg_types[dst as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            let opt_lay = &m.layouts[opt_lid as usize];
            let LayoutKind::Option {
                payload_off,
                some_layout,
            } = opt_lay.kind
            else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            let LayoutKind::FixedStr { cap } = m.layouts[some_layout as usize].kind else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            (opt_lay.size as usize, payload_off as usize, cap as usize)
        };
        let str_len = self
            .vm
            .strings
            .get(h)
            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
            .len();
        if str_len > cap {
            self.vm
                .write_init_variant(dr, doff, opt_size, 1, 0)
                .map_err(|t| self.wrap_trap(t, pc))
        } else {
            self.vm
                .write_init_variant(dr, doff, opt_size, 1, 1)
                .map_err(|t| self.wrap_trap(t, pc))?;
            let fs_off = doff
                .checked_add(payload_off)
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            self.vm
                .mem_write_copy(dr, fs_off, &(str_len as u64).to_le_bytes())
                .map_err(|t| self.wrap_trap(t, pc))?;
            if str_len > 0 {
                // `strings` 与 `stack_mem`/`cold_mem` 结构体字段天然不交，零堆拷贝写入 FixedStr
                let data_off = fs_off
                    .checked_add(8)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let data_end = data_off
                    .checked_add(str_len)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                let src_bytes = self.vm.strings[h].as_bytes();
                match dr {
                    REGION_STACK => {
                        let Some(dst_slice) = self.vm.stack_mem.get_mut(data_off..data_end) else {
                            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                        };
                        dst_slice.copy_from_slice(src_bytes);
                    }
                    REGION_COLD => {
                        let Some(dst_slice) = self.vm.cold_mem.get_mut(data_off..data_end) else {
                            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
                        };
                        dst_slice.copy_from_slice(src_bytes);
                    }
                    _ => return Err(self.wrap_trap(VmTrap::Unreachable, pc)),
                }
            }
            Ok(())
        }
    }

    fn exec_fixed_str_from_ascii(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, _) = dec_rrr(ins);
        let (sr, slen, soff) = decode_slice(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (dr, doff) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (opt_size, payload_off, cap) = {
            let m = self.vm.module.module();
            let opt_lid = m.functions[self.f_idx].reg_types[dst as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            let opt_lay = &m.layouts[opt_lid as usize];
            let LayoutKind::Option {
                payload_off,
                some_layout,
            } = opt_lay.kind
            else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            let LayoutKind::FixedStr { cap } = m.layouts[some_layout as usize].kind else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            (opt_lay.size as usize, payload_off as usize, cap as usize)
        };
        let bytes = self
            .vm
            .mem_read(sr, soff, slen)
            .map_err(|t| self.wrap_trap(t, pc))?
            .to_vec();
        if bytes.len() > cap || bytes.iter().any(|&b| b > 0x7F) {
            self.vm
                .write_init_variant(dr, doff, opt_size, 1, 0)
                .map_err(|t| self.wrap_trap(t, pc))
        } else {
            self.vm
                .write_init_variant(dr, doff, opt_size, 1, 1)
                .map_err(|t| self.wrap_trap(t, pc))?;
            let fs_off = doff
                .checked_add(payload_off)
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            self.vm
                .mem_write_copy(dr, fs_off, &(bytes.len() as u64).to_le_bytes())
                .map_err(|t| self.wrap_trap(t, pc))?;
            if !bytes.is_empty() {
                self.vm
                    .mem_write_copy(dr, fs_off + 8, &bytes)
                    .map_err(|t| self.wrap_trap(t, pc))?;
            }
            Ok(())
        }
    }

    fn exec_fixed_str_byte_at(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, b) = dec_rrr(ins);
        let (sr, soff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let idx = self.get_reg_wide(b, num_regs, pc)?;
        let dst_ptr = self.get_reg_wide(dst, num_regs, pc)?;
        let (cap, opt_lid) = {
            let m = self.vm.module.module();
            let f = &m.functions[self.f_idx];
            let alid = f.reg_types[a as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            let LayoutKind::FixedStr { cap } = m.layouts[alid as usize].kind else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            let olid = f.reg_types[dst as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            (cap as u64, olid)
        };
        let len = read_u64_le(
            self.vm
                .mem_read(sr, soff, 8)
                .map_err(|t| self.wrap_trap(t, pc))?,
        );
        if len > cap {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        }
        let val = if idx < len {
            let byte = self
                .vm
                .mem_read(sr, soff + 8 + idx as usize, 1)
                .map_err(|t| self.wrap_trap(t, pc))?[0];
            Some((byte as u64, 0))
        } else {
            None
        };
        self.vm
            .write_option_scalar(dst_ptr, opt_lid, val)
            .map_err(|t| self.wrap_trap(t, pc))
    }

    fn exec_fixed_str_to_upper(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, _) = dec_rrr(ins);
        let (dr, doff) = decode_ptr(self.get_reg_wide(dst, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (sr, soff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (cap, sz) = {
            let m = self.vm.module.module();
            let lid = m.functions[self.f_idx].reg_types[dst as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            let lay = &m.layouts[lid as usize];
            let LayoutKind::FixedStr { cap } = lay.kind else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            (cap as usize, lay.size as usize)
        };
        let len = read_u64_le(
            self.vm
                .mem_read(sr, soff, 8)
                .map_err(|t| self.wrap_trap(t, pc))?,
        ) as usize;
        if len > cap {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        }
        let mut content = self
            .vm
            .mem_read(sr, soff + 8, len)
            .map_err(|t| self.wrap_trap(t, pc))?
            .to_vec();
        for ch in &mut content {
            *ch = ch.to_ascii_uppercase();
        }
        self.vm
            .mem_write_fill(dr, doff, sz, 0)
            .map_err(|t| self.wrap_trap(t, pc))?;
        self.vm
            .mem_write_copy(dr, doff, &(len as u64).to_le_bytes())
            .map_err(|t| self.wrap_trap(t, pc))?;
        if !content.is_empty() {
            self.vm
                .mem_write_copy(dr, doff + 8, &content)
                .map_err(|t| self.wrap_trap(t, pc))?;
        }
        Ok(())
    }

    fn exec_fixed_str_eq_str(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, b) = dec_rrr(ins);
        let (sr, soff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let h = self.get_reg_wide(b, num_regs, pc)? as usize;
        let lid = self.vm.module.module().functions[self.f_idx].reg_types[a as usize]
            .ptr_layout()
            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
        let LayoutKind::FixedStr { cap } = self.vm.module.module().layouts[lid as usize].kind else {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        };
        let len = read_u64_le(
            self.vm
                .mem_read(sr, soff, 8)
                .map_err(|t| self.wrap_trap(t, pc))?,
        ) as usize;
        if len > cap as usize {
            return Err(self.wrap_trap(VmTrap::Unreachable, pc));
        }
        let fs_bytes = self
            .vm
            .mem_read(sr, soff + 8, len)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let target = self
            .vm
            .strings
            .get(h)
            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?
            .as_bytes();
        self.set_reg_wide(dst, u64::from(fs_bytes == target), num_regs, pc)
    }

    fn read_ringbuf_header(
        &self,
        rb_reg: u16,
        region: u8,
        off: usize,
    ) -> Result<(usize, usize), VmTrap> {
        let m = self.vm.module.module();
        let lid = m.functions[self.f_idx].reg_types[rb_reg as usize]
            .ptr_layout()
            .ok_or(VmTrap::Unreachable)?;
        let LayoutKind::RingBuf { cap, .. } = m.layouts[lid as usize].kind else {
            return Err(VmTrap::Unreachable);
        };
        let cap_u = cap as usize;
        if cap_u == 0 {
            return Err(VmTrap::Unreachable);
        }
        let hdr = self.vm.mem_read(region, off, 16)?;
        let head = read_u64_le(&hdr[..8]) as usize;
        let len = read_u64_le(&hdr[8..16]) as usize;
        if head >= cap_u || len > cap_u {
            return Err(VmTrap::Unreachable);
        }
        Ok((head, len))
    }

    fn ringbuf_info(&self, rb_reg: u16) -> Result<RingBufMeta, VmTrap> {
        let m = self.vm.module.module();
        let lid = m.functions[self.f_idx].reg_types[rb_reg as usize]
            .ptr_layout()
            .ok_or(VmTrap::Unreachable)?;
        let LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } = m.layouts[lid as usize].kind
        else {
            return Err(VmTrap::Unreachable);
        };
        let el = &m.layouts[elem_layout as usize];
        let leaf_kind = if el.is_leaf() {
            Some(el.kind.clone())
        } else {
            None
        };
        Ok(RingBufMeta {
            cap: cap as usize,
            stride: stride as usize,
            slots_off: slots_off as usize,
            elem_size: el.size as usize,
            leaf_kind,
        })
    }

    fn write_ringbuf_slot_from_reg(
        &mut self,
        rb_region: u8,
        slot_abs_off: usize,
        meta: &RingBufMeta,
        val_reg: u16,
        num_regs: usize,
        pc: usize,
    ) -> Result<(), VmTrapError> {
        if let Some(kind) = &meta.leaf_kind {
            let lo = self.get_reg_wide(val_reg, num_regs, pc)?;
            let hi = if matches!(kind, LayoutKind::Int(IntWidth::I128)) {
                self.get_reg_wide(val_reg + 1, num_regs, pc)?
            } else {
                0
            };
            self.vm
                .store_leaf_at(rb_region, slot_abs_off, kind, lo, hi)
                .map_err(|t| self.wrap_trap(t, pc))
        } else {
            let (sr, soff) = decode_ptr(self.get_reg_wide(val_reg, num_regs, pc)?)
                .map_err(|t| self.wrap_trap(t, pc))?;
            self.vm
                .copy_mem(rb_region, slot_abs_off, sr, soff, meta.elem_size)
                .map_err(|t| self.wrap_trap(t, pc))
        }
    }

    fn write_option_from_mem(
        &mut self,
        dst_reg: u16,
        src_opt: Option<(u8, usize, usize)>,
        num_regs: usize,
        pc: usize,
    ) -> Result<(), VmTrapError> {
        let (dr, doff) = decode_ptr(self.get_reg_wide(dst_reg, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (opt_size, payload_off) = {
            let m = self.vm.module.module();
            let opt_lid = m.functions[self.f_idx].reg_types[dst_reg as usize]
                .ptr_layout()
                .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
            let opt_lay = &m.layouts[opt_lid as usize];
            let LayoutKind::Option { payload_off, .. } = opt_lay.kind else {
                return Err(self.wrap_trap(VmTrap::Unreachable, pc));
            };
            (opt_lay.size as usize, payload_off as usize)
        };
        match src_opt {
            None => self
                .vm
                .write_init_variant(dr, doff, opt_size, 1, 0)
                .map_err(|t| self.wrap_trap(t, pc)),
            Some((sr, soff, esz)) => {
                self.vm
                    .write_init_variant(dr, doff, opt_size, 1, 1)
                    .map_err(|t| self.wrap_trap(t, pc))?;
                let target = doff
                    .checked_add(payload_off)
                    .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;
                self.vm
                    .copy_mem(dr, target, sr, soff, esz)
                    .map_err(|t| self.wrap_trap(t, pc))
            }
        }
    }

    fn exec_ringbuf_get(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, b) = dec_rrr(ins);
        let idx = self.get_reg_wide(b, num_regs, pc)?;
        let (rr, roff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (head, len) = self
            .read_ringbuf_header(a, rr, roff)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let meta = self.ringbuf_info(a).map_err(|t| self.wrap_trap(t, pc))?;
        if idx < len as u64 {
            let slot = ((head as u64 % meta.cap as u64) + idx) % meta.cap as u64;
            let eoff = roff + meta.slots_off + (slot as usize) * meta.stride;
            self.write_option_from_mem(dst, Some((rr, eoff, meta.elem_size)), num_regs, pc)
        } else {
            self.write_option_from_mem(dst, None, num_regs, pc)
        }
    }

    fn exec_ringbuf_last(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, _) = dec_rrr(ins);
        let (rr, roff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (head, len) = self
            .read_ringbuf_header(a, rr, roff)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let meta = self.ringbuf_info(a).map_err(|t| self.wrap_trap(t, pc))?;
        if len == 0 {
            self.write_option_from_mem(dst, None, num_regs, pc)
        } else {
            let slot = (head + len - 1) % meta.cap;
            let eoff = roff + meta.slots_off + slot * meta.stride;
            self.write_option_from_mem(dst, Some((rr, eoff, meta.elem_size)), num_regs, pc)
        }
    }

    fn exec_ringbuf_push_overwrite(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, b) = dec_rrr(ins);
        let (rr, roff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (head, len) = self
            .read_ringbuf_header(a, rr, roff)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let meta = self.ringbuf_info(a).map_err(|t| self.wrap_trap(t, pc))?;

        if len == meta.cap {
            let old_off = roff + meta.slots_off + head * meta.stride;
            // 先把即将被覆盖的旧槽写入 Option 返回槽，再将新元素写入该槽并推进 head
            self.write_option_from_mem(dst, Some((rr, old_off, meta.elem_size)), num_regs, pc)?;
            self.write_ringbuf_slot_from_reg(rr, old_off, &meta, b, num_regs, pc)?;
            let new_head = (head + 1) % meta.cap;
            self.vm
                .mem_write_copy(rr, roff, &(new_head as u64).to_le_bytes())
                .map_err(|t| self.wrap_trap(t, pc))
        } else {
            let slot = (head + len) % meta.cap;
            let target_off = roff + meta.slots_off + slot * meta.stride;
            self.write_ringbuf_slot_from_reg(rr, target_off, &meta, b, num_regs, pc)?;
            let new_len = len + 1;
            self.vm
                .mem_write_copy(rr, roff + 8, &(new_len as u64).to_le_bytes())
                .map_err(|t| self.wrap_trap(t, pc))?;
            self.write_option_from_mem(dst, None, num_regs, pc)
        }
    }

    fn exec_ringbuf_try_push(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, b) = dec_rrr(ins);
        let (rr, roff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (head, len) = self
            .read_ringbuf_header(a, rr, roff)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let meta = self.ringbuf_info(a).map_err(|t| self.wrap_trap(t, pc))?;
        if len == meta.cap {
            self.set_reg_wide(dst, 0, num_regs, pc)
        } else {
            let slot = (head + len) % meta.cap;
            let target_off = roff + meta.slots_off + slot * meta.stride;
            self.write_ringbuf_slot_from_reg(rr, target_off, &meta, b, num_regs, pc)?;
            let new_len = len + 1;
            self.vm
                .mem_write_copy(rr, roff + 8, &(new_len as u64).to_le_bytes())
                .map_err(|t| self.wrap_trap(t, pc))?;
            self.set_reg_wide(dst, 1, num_regs, pc)
        }
    }

    fn exec_ringbuf_pop_front(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (_, dst, a, _) = dec_rrr(ins);
        let (rr, roff) = decode_ptr(self.get_reg_wide(a, num_regs, pc)?)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let (head, len) = self
            .read_ringbuf_header(a, rr, roff)
            .map_err(|t| self.wrap_trap(t, pc))?;
        let meta = self.ringbuf_info(a).map_err(|t| self.wrap_trap(t, pc))?;
        if len == 0 {
            self.write_option_from_mem(dst, None, num_regs, pc)
        } else {
            let old_off = roff + meta.slots_off + head * meta.stride;
            self.write_option_from_mem(dst, Some((rr, old_off, meta.elem_size)), num_regs, pc)?;
            // 清零出队槽防止旧数据残留
            self.vm
                .mem_write_fill(rr, old_off, meta.elem_size, 0)
                .map_err(|t| self.wrap_trap(t, pc))?;
            let new_head = (head + 1) % meta.cap;
            let new_len = len - 1;
            let mut hdr_bytes = [0u8; 16];
            hdr_bytes[..8].copy_from_slice(&(new_head as u64).to_le_bytes());
            hdr_bytes[8..16].copy_from_slice(&(new_len as u64).to_le_bytes());
            self.vm
                .mem_write_copy(rr, roff, &hdr_bytes)
                .map_err(|t| self.wrap_trap(t, pc))
        }
    }

    fn exec_effect_call(
        &mut self,
        ins: u64,
        pc: usize,
        num_regs: usize,
    ) -> Result<(), VmTrapError> {
        let (dst, arg_base, site_id) = dec_call(ins);
        let cs = *self
            .vm
            .module
            .module()
            .effect_call_sites
            .get(site_id as usize)
            .ok_or_else(|| self.wrap_trap(VmTrap::Unreachable, pc))?;

        // 1. 优先命中当前链式活跃 with 处理器（非重入，以 parent 启动子帧）
        if let Some((h_fn_id, captures, parent_h)) =
            self.vm
                .lookup_handler_fn(self.vm.active_handler, cs.eff_id, cs.method_idx)
        {
            let (has_sret, pslots_eff, ret_rt) = {
                let m = &self.vm.module.module().effects[cs.eff_id as usize].methods
                    [cs.method_idx as usize];
                (m.has_sret, m.param_reg_tys.len(), m.ret_reg_ty)
            };
            let arg_start = self.reg_base + arg_base as usize;
            let mut full_args = Vec::with_capacity(captures.len() + pslots_eff);
            if has_sret {
                full_args.push(self.vm.reg_stack[arg_start]);
                full_args.extend_from_slice(&captures);
                full_args.extend_from_slice(
                    &self.vm.reg_stack[arg_start + 1..arg_start + pslots_eff],
                );
            } else {
                full_args.extend_from_slice(&captures);
                full_args.extend_from_slice(&self.vm.reg_stack[arg_start..arg_start + pslots_eff]);
            }
            let prev_active = self.vm.active_handler;
            self.vm.active_handler = parent_h;
            let call_res = self.vm.invoke_entry(h_fn_id, &full_args, self.host, self.tier1);
            self.vm.active_handler = prev_active;
            let ret = call_res.map_err(|e| self.append_frame(e, pc))?;
            return match (ret_rt, ret) {
                (RegTy::Void, RawRet::Void) => Ok(()),
                (RegTy::I128Lo, RawRet::I128(lo, hi)) => {
                    self.set_reg_wide(dst, lo, num_regs, pc)?;
                    self.set_reg_wide(dst + 1, hi, num_regs, pc)
                }
                (_, RawRet::Val(v)) => self.set_reg_wide(dst, v, num_regs, pc),
                _ => Err(self.wrap_trap(VmTrap::Unreachable, pc)),
            };
        }

        // 2. 未命中处理器则派发至外部 HostHandler（自动结构化封送含 Str 聚合）
        let (eff_id_str, method_name, host_args, pending) = self
            .vm
            .prepare_effect_call_args(cs, dst, arg_base, self.reg_base, num_regs)
            .map_err(|t| self.wrap_trap(t, pc))?;

        let host_res = self
            .host
            .call_effect(&eff_id_str, &method_name, &host_args)
            .map_err(|msg| self.wrap_trap(VmTrap::HostError(msg), pc))?;

        if let Some(sret_ptr) = pending.sret_ptr_val {
            let buf = self
                .vm
                .marshal_host_val_to_layout(pending.sret_lid, &host_res)
                .map_err(|t| self.wrap_trap(t, pc))?;
            let (dr, doff) = decode_ptr(sret_ptr).map_err(|t| self.wrap_trap(t, pc))?;
            self.vm
                .mem_write_copy(dr, doff, &buf)
                .map_err(|t| self.wrap_trap(t, pc))?;
            return Ok(());
        }

        match (pending.ret_rt, host_res) {
            (RegTy::Void, HostVal::Unit) => Ok(()),
            (RegTy::I128Lo, HostVal::I128(v)) => {
                let (lo, hi) = split_i128(v);
                self.set_reg_wide(dst, lo, num_regs, pc)?;
                self.set_reg_wide(dst + 1, hi, num_regs, pc)
            }
            (rt, hv) => {
                let raw = self
                    .vm
                    .marshal_scalar_host_val(rt, &hv)
                    .map_err(|msg| self.wrap_trap(VmTrap::HostError(msg), pc))?;
                self.set_reg_wide(dst, raw, num_regs, pc)
            }
        }
    }
}

// ==================== 纯计算辅助函数 ====================

#[inline(always)]
const fn i64_ovf_trap(aux: u8) -> VmTrap {
    if aux == 0 {
        VmTrap::IntOverflow
    } else {
        VmTrap::FixedOverflow
    }
}

#[inline(always)]
pub(crate) const fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[inline(always)]
pub(crate) const fn decode_ptr(bits: u64) -> Result<(u8, usize), VmTrap> {
    match decode_ptr_raw(bits) {
        Some(v) => Ok(v),
        None => Err(VmTrap::Unreachable),
    }
}

#[inline(always)]
pub(crate) const fn decode_slice(bits: u64) -> Result<(u8, usize, usize), VmTrap> {
    match decode_slice_raw(bits) {
        Some(v) => Ok(v),
        None => Err(VmTrap::Unreachable),
    }
}

#[inline(always)]
pub(crate) const fn rel_target(pc: usize, rel: i32) -> Option<usize> {
    let base = (pc as i64) + 1 + (rel as i64);
    if base < 0 {
        None
    } else {
        Some(base as usize)
    }
}

#[inline(always)]
pub(crate) const fn combine_i128(lo: u64, hi: u64) -> i128 {
    ((lo as u128) | ((hi as u128) << 64)) as i128
}

#[inline(always)]
pub(crate) const fn split_i128(v: i128) -> (u64, u64) {
    let bits = v as u128;
    (bits as u64, (bits >> 64) as u64)
}

#[inline(always)]
pub(crate) fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub(crate) fn read_scalar_i128_from_slice_pub(kind: &LayoutKind, slice: &[u8]) -> Option<i128> {
    match kind {
        LayoutKind::Int(IntWidth::I8) => Some((slice[0] as i8) as i128),
        LayoutKind::Int(IntWidth::I16) => Some(i16::from_le_bytes([slice[0], slice[1]]) as i128),
        LayoutKind::Int(IntWidth::I32) => {
            Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as i128)
        }
        LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Some(read_u64_le(slice) as i64 as i128)
        }
        LayoutKind::Int(IntWidth::U8) => Some(slice[0] as i128),
        LayoutKind::Int(IntWidth::U16) => Some(u16::from_le_bytes([slice[0], slice[1]]) as i128),
        LayoutKind::Int(IntWidth::U32) => {
            Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as i128)
        }
        LayoutKind::Int(IntWidth::U64) => Some(read_u64_le(slice) as i128),
        LayoutKind::Int(IntWidth::I128) => {
            let lo = read_u64_le(&slice[0..8]);
            let hi = read_u64_le(&slice[8..16]);
            Some(combine_i128(lo, hi))
        }
        _ => None,
    }
}

/// 无状态递归校核外部传入字节切片的布局不变量与全部 `FieldDesc.refinement` 精化区间。
///
/// 供 Tier-0 `Vm` 与 Tier-1 `JitSmokeEngine` 共用单一真源，彻底消除双端封送校验分歧。
pub fn validate_external_bytes_for_layouts(
    layouts: &[TypeLayout],
    str_pool_len: usize,
    lid: LayoutId,
    bytes: &[u8],
) -> Result<(), VmTrap> {
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
    if bytes.len() != lay.size as usize {
        return Err(VmTrap::HostError(format!(
            "bytes.len()={} != L{lid}.size={}",
            bytes.len(),
            lay.size
        )));
    }
    validate_external_bytes_at_for_layouts(layouts, str_pool_len, lid, bytes, 0)
}

fn validate_external_bytes_at_for_layouts(
    layouts: &[TypeLayout],
    str_pool_len: usize,
    lid: LayoutId,
    buf: &[u8],
    base: usize,
) -> Result<(), VmTrap> {
    let lay = layouts
        .get(lid as usize)
        .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
    let sz = lay.size as usize;
    let slice = buf
        .get(
            base..base
                .checked_add(sz)
                .ok_or_else(|| VmTrap::HostError("offset overflow".to_string()))?,
        )
        .ok_or_else(|| VmTrap::HostError(format!("L{lid} slice OOB")))?;

    match &lay.kind {
        LayoutKind::Unit
        | LayoutKind::Int(_)
        | LayoutKind::Fixed { .. }
        | LayoutKind::Bps => Ok(()),
        LayoutKind::Bool => {
            if slice[0] > 1 {
                return Err(VmTrap::HostError(format!("invalid Bool byte {}", slice[0])));
            }
            Ok(())
        }
        LayoutKind::Str => {
            let h = usize::try_from(read_u64_le(slice))
                .map_err(|_| VmTrap::HostError("Str handle exceeds usize".to_string()))?;
            if h >= str_pool_len {
                return Err(VmTrap::HostError(format!(
                    "invalid Str handle {h} >= {str_pool_len}"
                )));
            }
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let len = usize::try_from(read_u64_le(&slice[0..8]))
                .map_err(|_| VmTrap::HostError("FixedStr len exceeds usize".to_string()))?;
            if len > *cap as usize || 8 + len > sz {
                return Err(VmTrap::HostError(format!("FixedStr len={len} > cap={cap}")));
            }
            if std::str::from_utf8(&slice[8..8 + len]).is_err() {
                return Err(VmTrap::HostError("FixedStr invalid UTF-8".to_string()));
            }
            if slice[8 + len..].iter().any(|&b| b != 0) {
                return Err(VmTrap::HostError(
                    "FixedStr non-zero trailing bytes".to_string(),
                ));
            }
            Ok(())
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                let foff = base
                    .checked_add(f.offset as usize)
                    .ok_or_else(|| VmTrap::HostError("field offset overflow".to_string()))?;
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    f.layout_id,
                    buf,
                    foff,
                )?;
                if let Some((lo, hi)) = f.refinement {
                    let flay = &layouts[f.layout_id as usize];
                    let fslice = &buf[foff..foff + flay.size as usize];
                    if let Some(val) = read_scalar_i128_from_slice_pub(&flay.kind, fslice) {
                        if val < lo || val > hi {
                            return Err(VmTrap::RefinementViolation);
                        }
                    }
                }
            }
            Ok(())
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            let st = *stride as usize;
            for i in 0..(*cap as usize) {
                let eoff = base
                    .checked_add(
                        i.checked_mul(st)
                            .ok_or_else(|| VmTrap::HostError("array stride overflow".to_string()))?,
                    )
                    .ok_or_else(|| VmTrap::HostError("array offset overflow".to_string()))?;
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    *elem_layout,
                    buf,
                    eoff,
                )?;
            }
            Ok(())
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let cap_u = *cap as usize;
            if cap_u == 0 {
                return Err(VmTrap::HostError("RingBuf cap == 0".to_string()));
            }
            let head = usize::try_from(read_u64_le(&slice[0..8]))
                .map_err(|_| VmTrap::HostError("RingBuf head exceeds usize".to_string()))?;
            let len = usize::try_from(read_u64_le(&slice[8..16]))
                .map_err(|_| VmTrap::HostError("RingBuf len exceeds usize".to_string()))?;
            if head >= cap_u || len > cap_u {
                return Err(VmTrap::HostError(format!(
                    "RingBuf head={head}, len={len}, cap={cap_u}"
                )));
            }
            let st = *stride as usize;
            let so = *slots_off as usize;
            for k in 0..len {
                let slot = (head + k) % cap_u;
                let eoff = base
                    .checked_add(so)
                    .and_then(|v| v.checked_add(slot.checked_mul(st)?))
                    .ok_or_else(|| VmTrap::HostError("RingBuf offset overflow".to_string()))?;
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    *elem_layout,
                    buf,
                    eoff,
                )?;
            }
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = slice[0];
            if tag > 1 {
                return Err(VmTrap::HostError(format!("Option invalid tag {tag}")));
            }
            if tag == 1 {
                let poff = base
                    .checked_add(*payload_off as usize)
                    .ok_or_else(|| VmTrap::HostError("Option payload overflow".to_string()))?;
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    *some_layout,
                    buf,
                    poff,
                )?;
            }
            Ok(())
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = slice[0];
            if tag > 1 {
                return Err(VmTrap::HostError(format!("Result invalid tag {tag}")));
            }
            let inner = if tag == 0 { *ok_layout } else { *err_layout };
            let poff = base
                .checked_add(*payload_off as usize)
                .ok_or_else(|| VmTrap::HostError("Result payload overflow".to_string()))?;
            validate_external_bytes_at_for_layouts(layouts, str_pool_len, inner, buf, poff)
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        }
        | LayoutKind::StateMachine {
            tag_bytes,
            payload_off,
            variants,
            ..
        }
        | LayoutKind::StateMachineEvent {
            tag_bytes,
            payload_off,
            variants,
        } => {
            if variants.is_empty() || *tag_bytes == 0 {
                return Err(VmTrap::HostError("empty sum layout".to_string()));
            }
            let tag = match *tag_bytes {
                1 => slice[0] as usize,
                2 => u16::from_le_bytes([slice[0], slice[1]]) as usize,
                _ => return Err(VmTrap::HostError("invalid tag_bytes".to_string())),
            };
            if tag >= variants.len() {
                return Err(VmTrap::HostError(format!(
                    "sum tag {tag} >= {}",
                    variants.len()
                )));
            }
            let pbase = base
                .checked_add(*payload_off as usize)
                .ok_or_else(|| VmTrap::HostError("sum payload overflow".to_string()))?;
            for f in &variants[tag].fields {
                let foff = pbase
                    .checked_add(f.offset as usize)
                    .ok_or_else(|| VmTrap::HostError("variant field overflow".to_string()))?;
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    f.layout_id,
                    buf,
                    foff,
                )?;
                if let Some((lo, hi)) = f.refinement {
                    let flay = &layouts[f.layout_id as usize];
                    let fslice = &buf[foff..foff + flay.size as usize];
                    if let Some(val) = read_scalar_i128_from_slice_pub(&flay.kind, fslice) {
                        if val < lo || val > hi {
                            return Err(VmTrap::RefinementViolation);
                        }
                    }
                }
            }
            Ok(())
        }
        LayoutKind::StateMachineError { str_layout } => {
            let tag = slice[0];
            if tag > 2 {
                return Err(VmTrap::HostError(format!(
                    "StateMachineError invalid tag {tag}"
                )));
            }
            validate_external_bytes_at_for_layouts(
                layouts,
                str_pool_len,
                *str_layout,
                buf,
                base + 8,
            )?;
            if tag == 0 || tag == 2 {
                validate_external_bytes_at_for_layouts(
                    layouts,
                    str_pool_len,
                    *str_layout,
                    buf,
                    base + 16,
                )?;
            }
            Ok(())
        }
        LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            let h = u64::from_le_bytes(slice[0..8].try_into().unwrap());
            if h == 0 || (h >> 32) == 0 {
                return Err(VmTrap::HostError(format!("invalid HotHandle {h:#x}")));
            }
            Ok(())
        }
    }
}

#[inline(always)]
pub(crate) const fn eval_cmp_i64(cond: u8, a: i64, b: i64) -> bool {
    match cond {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        _ => false,
    }
}

#[inline(always)]
pub(crate) const fn eval_cmp_u64(cond: u8, a: u64, b: u64) -> bool {
    match cond {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        _ => false,
    }
}

#[inline]
pub(crate) const fn encode_i128_for_width(w: IntWidth, v: i128) -> (u64, u64) {
    match w {
        IntWidth::I8 => (((v as i8) as i64) as u64, 0),
        IntWidth::I16 => (((v as i16) as i64) as u64, 0),
        IntWidth::I32 => (((v as i32) as i64) as u64, 0),
        IntWidth::I64 => ((v as i64) as u64, 0),
        IntWidth::U8 => ((v as u8) as u64, 0),
        IntWidth::U16 => ((v as u16) as u64, 0),
        IntWidth::U32 => ((v as u32) as u64, 0),
        IntWidth::U64 => (v as u64, 0),
        IntWidth::I128 => split_i128(v),
    }
}

pub(crate) fn eval_narrow_bin(w: IntWidth, op: ArithOp, a: u64, b: u64) -> Result<u64, VmTrap> {
    macro_rules! signed_op {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                ArithOp::Add => x.checked_add(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Sub => x.checked_sub(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Mul => x.checked_mul(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Div => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x.checked_div(y).ok_or(VmTrap::IntOverflow)?
                }
                ArithOp::Rem => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x.checked_rem(y).ok_or(VmTrap::IntOverflow)?
                }
            };
            Ok((r as i64) as u64)
        }};
    }
    macro_rules! unsigned_op {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                ArithOp::Add => x.checked_add(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Sub => x.checked_sub(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Mul => x.checked_mul(y).ok_or(VmTrap::IntOverflow)?,
                ArithOp::Div => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x / y
                }
                ArithOp::Rem => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x % y
                }
            };
            Ok(r as u64)
        }};
    }
    match w {
        IntWidth::I8 => signed_op!(i8),
        IntWidth::I16 => signed_op!(i16),
        IntWidth::I32 => signed_op!(i32),
        IntWidth::U8 => unsigned_op!(u8),
        IntWidth::U16 => unsigned_op!(u16),
        IntWidth::U32 => unsigned_op!(u32),
        _ => Err(VmTrap::Unreachable),
    }
}

pub(crate) fn eval_narrow_neg(w: IntWidth, a: u64) -> Result<u64, VmTrap> {
    match w {
        IntWidth::I8 => (a as i8)
            .checked_neg()
            .map(|r| (r as i64) as u64)
            .ok_or(VmTrap::IntOverflow),
        IntWidth::I16 => (a as i16)
            .checked_neg()
            .map(|r| (r as i64) as u64)
            .ok_or(VmTrap::IntOverflow),
        IntWidth::I32 => (a as i32)
            .checked_neg()
            .map(|r| (r as i64) as u64)
            .ok_or(VmTrap::IntOverflow),
        _ => Err(VmTrap::Unreachable),
    }
}

pub(crate) fn eval_int_method(w: IntWidth, op: IntMethodOp, a: u64, b: u64) -> Result<u64, VmTrap> {
    macro_rules! signed_m {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                IntMethodOp::SatAdd => x.saturating_add(y),
                IntMethodOp::SatSub => x.saturating_sub(y),
                IntMethodOp::SatMul => x.saturating_mul(y),
                IntMethodOp::Min => x.min(y),
                IntMethodOp::Max => x.max(y),
                IntMethodOp::RemEuclid => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x.checked_rem_euclid(y).ok_or(VmTrap::IntOverflow)?
                }
                IntMethodOp::SatAbs => x.saturating_abs(),
            };
            Ok((r as i64) as u64)
        }};
    }
    macro_rules! unsigned_m {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                IntMethodOp::SatAdd => x.saturating_add(y),
                IntMethodOp::SatSub => x.saturating_sub(y),
                IntMethodOp::SatMul => x.saturating_mul(y),
                IntMethodOp::Min => x.min(y),
                IntMethodOp::Max => x.max(y),
                IntMethodOp::RemEuclid => {
                    if y == 0 {
                        return Err(VmTrap::DivByZero);
                    }
                    x.rem_euclid(y)
                }
                IntMethodOp::SatAbs => return Err(VmTrap::Unreachable),
            };
            Ok(r as u64)
        }};
    }
    match w {
        IntWidth::I8 => signed_m!(i8),
        IntWidth::I16 => signed_m!(i16),
        IntWidth::I32 => signed_m!(i32),
        IntWidth::I64 => signed_m!(i64),
        IntWidth::U8 => unsigned_m!(u8),
        IntWidth::U16 => unsigned_m!(u16),
        IntWidth::U32 => unsigned_m!(u32),
        IntWidth::U64 => unsigned_m!(u64),
        IntWidth::I128 => Err(VmTrap::Unreachable),
    }
}

pub(crate) fn eval_int_checked_bin(w: IntWidth, op: ArithOp, a: u64, b: u64) -> Option<u64> {
    macro_rules! signed_c {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                ArithOp::Add => x.checked_add(y),
                ArithOp::Sub => x.checked_sub(y),
                ArithOp::Mul => x.checked_mul(y),
                ArithOp::Div => x.checked_div(y),
                ArithOp::Rem => None,
            }?;
            Some((r as i64) as u64)
        }};
    }
    macro_rules! unsigned_c {
        ($ty:ty) => {{
            let x = a as $ty;
            let y = b as $ty;
            let r = match op {
                ArithOp::Add => x.checked_add(y),
                ArithOp::Sub => x.checked_sub(y),
                ArithOp::Mul => x.checked_mul(y),
                ArithOp::Div => x.checked_div(y),
                ArithOp::Rem => None,
            }?;
            Some(r as u64)
        }};
    }
    match w {
        IntWidth::I8 => signed_c!(i8),
        IntWidth::I16 => signed_c!(i16),
        IntWidth::I32 => signed_c!(i32),
        IntWidth::I64 => signed_c!(i64),
        IntWidth::U8 => unsigned_c!(u8),
        IntWidth::U16 => unsigned_c!(u16),
        IntWidth::U32 => unsigned_c!(u32),
        IntWidth::U64 => unsigned_c!(u64),
        IntWidth::I128 => None,
    }
}

pub(crate) fn eval_int_checked_abs(w: IntWidth, a: u64) -> Option<u64> {
    match w {
        IntWidth::I8 => (a as i8).checked_abs().map(|r| (r as i64) as u64),
        IntWidth::I16 => (a as i16).checked_abs().map(|r| (r as i64) as u64),
        IntWidth::I32 => (a as i32).checked_abs().map(|r| (r as i64) as u64),
        IntWidth::I64 => (a as i64).checked_abs().map(|r| r as u64),
        _ => None,
    }
}

const fn load_off_layout_kind(op: Opcode) -> LayoutKind {
    match op {
        Opcode::LoadBoolOff => LayoutKind::Bool,
        Opcode::LoadI8Off => LayoutKind::Int(IntWidth::I8),
        Opcode::LoadI16Off => LayoutKind::Int(IntWidth::I16),
        Opcode::LoadI32Off => LayoutKind::Int(IntWidth::I32),
        Opcode::LoadI64Off => LayoutKind::Int(IntWidth::I64),
        Opcode::LoadU8Off => LayoutKind::Int(IntWidth::U8),
        Opcode::LoadU16Off => LayoutKind::Int(IntWidth::U16),
        Opcode::LoadU32Off => LayoutKind::Int(IntWidth::U32),
        Opcode::LoadU64Off => LayoutKind::Int(IntWidth::U64),
        Opcode::LoadI128Off => LayoutKind::Int(IntWidth::I128),
        Opcode::LoadStrOff => LayoutKind::Str,
        _ => LayoutKind::Unit,
    }
}

const fn store_off_layout_kind(op: Opcode) -> LayoutKind {
    match op {
        Opcode::StoreBoolOff => LayoutKind::Bool,
        Opcode::StoreI8Off => LayoutKind::Int(IntWidth::I8),
        Opcode::StoreI16Off => LayoutKind::Int(IntWidth::I16),
        Opcode::StoreI32Off => LayoutKind::Int(IntWidth::I32),
        Opcode::StoreI64Off => LayoutKind::Int(IntWidth::I64),
        Opcode::StoreU8Off => LayoutKind::Int(IntWidth::U8),
        Opcode::StoreU16Off => LayoutKind::Int(IntWidth::U16),
        Opcode::StoreU32Off => LayoutKind::Int(IntWidth::U32),
        Opcode::StoreU64Off => LayoutKind::Int(IntWidth::U64),
        Opcode::StoreI128Off => LayoutKind::Int(IntWidth::I128),
        Opcode::StoreStrOff => LayoutKind::Str,
        _ => LayoutKind::Unit,
    }
}

/// 供测试或辅助工具查看函数是否处于快速 256 寄存器路径。
pub fn func_uses_fast_reg_path(f: &JbcFunc) -> bool {
    f.reg_types.len() <= 256
}

/// 递归标记聚合内存区中所有存活的动态 `Str` 句柄（供常驻协程静默期 Mark-Compact 压缩使用）。
#[allow(clippy::too_many_arguments)]
fn mark_str_roots_in_mem(
    layouts: &[TypeLayout],
    lid: LayoutId,
    mem: &[u8],
    base: usize,
    depth: usize,
    base_idx: usize,
    total_len: usize,
    live: &mut [bool],
) {
    if depth > 64 {
        return;
    }
    let Some(lay) = layouts.get(lid as usize) else {
        return;
    };
    if !lay.contains_str() {
        return;
    }
    let sz = lay.size as usize;
    let Some(end) = base.checked_add(sz) else {
        return;
    };
    if end > mem.len() {
        return;
    }
    match &lay.kind {
        LayoutKind::Str => {
            if sz >= 8 {
                let h = read_u64_le(&mem[base..base + 8]) as usize;
                if h >= base_idx && h < total_len {
                    live[h - base_idx] = true;
                }
            }
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                if let Some(foff) = base.checked_add(f.offset as usize) {
                    mark_str_roots_in_mem(
                        layouts,
                        f.layout_id,
                        mem,
                        foff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            let st = *stride as usize;
            for i in 0..(*cap as usize) {
                if let Some(eoff) = base.checked_add(i.saturating_mul(st)) {
                    mark_str_roots_in_mem(
                        layouts,
                        *elem_layout,
                        mem,
                        eoff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let cap_u = *cap as usize;
            if cap_u == 0 || sz < 16 {
                return;
            }
            let head = read_u64_le(&mem[base..base + 8]) as usize;
            let len = read_u64_le(&mem[base + 8..base + 16]) as usize;
            if head >= cap_u || len > cap_u {
                return;
            }
            let st = *stride as usize;
            let so = *slots_off as usize;
            for k in 0..len {
                let slot = (head + k) % cap_u;
                if let Some(eoff) = base
                    .checked_add(so)
                    .and_then(|v| v.checked_add(slot.saturating_mul(st)))
                {
                    mark_str_roots_in_mem(
                        layouts,
                        *elem_layout,
                        mem,
                        eoff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            if mem[base] == 1 {
                if let Some(poff) = base.checked_add(*payload_off as usize) {
                    mark_str_roots_in_mem(
                        layouts,
                        *some_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = mem[base];
            if let Some(poff) = base.checked_add(*payload_off as usize) {
                if tag == 0 {
                    mark_str_roots_in_mem(
                        layouts,
                        *ok_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                } else if tag == 1 {
                    mark_str_roots_in_mem(
                        layouts,
                        *err_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        }
        | LayoutKind::StateMachine {
            tag_bytes,
            payload_off,
            variants,
            ..
        }
        | LayoutKind::StateMachineEvent {
            tag_bytes,
            payload_off,
            variants,
        } => {
            let tag = match *tag_bytes {
                0 => 0usize,
                1 => mem[base] as usize,
                2 if sz >= 2 => u16::from_le_bytes([mem[base], mem[base + 1]]) as usize,
                _ => return,
            };
            let Some(var) = variants.get(tag) else {
                return;
            };
            let Some(pbase) = base.checked_add(*payload_off as usize) else {
                return;
            };
            for f in &var.fields {
                if let Some(foff) = pbase.checked_add(f.offset as usize) {
                    mark_str_roots_in_mem(
                        layouts,
                        f.layout_id,
                        mem,
                        foff,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        LayoutKind::StateMachineError { str_layout } if sz >= 16 && mem[base] <= 2 => {
            if let Some(o1) = base.checked_add(8) {
                mark_str_roots_in_mem(
                    layouts,
                    *str_layout,
                    mem,
                    o1,
                    depth + 1,
                    base_idx,
                    total_len,
                    live,
                );
            }
            if sz >= 24 {
                if let Some(o2) = base.checked_add(16) {
                    mark_str_roots_in_mem(
                        layouts,
                        *str_layout,
                        mem,
                        o2,
                        depth + 1,
                        base_idx,
                        total_len,
                        live,
                    );
                }
            }
        }
        _ => {}
    }
}

/// 递归重映射聚合内存区中所有存活的动态 `Str` 句柄（与 `mark_str_roots_in_mem` 遍历路径 1:1 对称）。
#[allow(clippy::too_many_arguments)]
fn remap_str_roots_in_mem(
    layouts: &[TypeLayout],
    lid: LayoutId,
    mem: &mut [u8],
    base: usize,
    depth: usize,
    base_idx: usize,
    total_len: usize,
    remap: &[u64],
) {
    if depth > 64 {
        return;
    }
    let Some(lay) = layouts.get(lid as usize) else {
        return;
    };
    if !lay.contains_str() {
        return;
    }
    let sz = lay.size as usize;
    let Some(end) = base.checked_add(sz) else {
        return;
    };
    if end > mem.len() {
        return;
    }
    match &lay.kind {
        LayoutKind::Str => {
            if sz >= 8 {
                let h = read_u64_le(&mem[base..base + 8]) as usize;
                if h >= base_idx && h < total_len {
                    let nh = remap[h - base_idx];
                    mem[base..base + 8].copy_from_slice(&nh.to_le_bytes());
                }
            }
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                if let Some(foff) = base.checked_add(f.offset as usize) {
                    remap_str_roots_in_mem(
                        layouts,
                        f.layout_id,
                        mem,
                        foff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            let st = *stride as usize;
            for i in 0..(*cap as usize) {
                if let Some(eoff) = base.checked_add(i.saturating_mul(st)) {
                    remap_str_roots_in_mem(
                        layouts,
                        *elem_layout,
                        mem,
                        eoff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            let cap_u = *cap as usize;
            if cap_u == 0 || sz < 16 {
                return;
            }
            let head = read_u64_le(&mem[base..base + 8]) as usize;
            let len = read_u64_le(&mem[base + 8..base + 16]) as usize;
            if head >= cap_u || len > cap_u {
                return;
            }
            let st = *stride as usize;
            let so = *slots_off as usize;
            for k in 0..len {
                let slot = (head + k) % cap_u;
                if let Some(eoff) = base
                    .checked_add(so)
                    .and_then(|v| v.checked_add(slot.saturating_mul(st)))
                {
                    remap_str_roots_in_mem(
                        layouts,
                        *elem_layout,
                        mem,
                        eoff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            if mem[base] == 1 {
                if let Some(poff) = base.checked_add(*payload_off as usize) {
                    remap_str_roots_in_mem(
                        layouts,
                        *some_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = mem[base];
            if let Some(poff) = base.checked_add(*payload_off as usize) {
                if tag == 0 {
                    remap_str_roots_in_mem(
                        layouts,
                        *ok_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                } else if tag == 1 {
                    remap_str_roots_in_mem(
                        layouts,
                        *err_layout,
                        mem,
                        poff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        }
        | LayoutKind::StateMachine {
            tag_bytes,
            payload_off,
            variants,
            ..
        }
        | LayoutKind::StateMachineEvent {
            tag_bytes,
            payload_off,
            variants,
        } => {
            let tag = match *tag_bytes {
                0 => 0usize,
                1 => mem[base] as usize,
                2 if sz >= 2 => u16::from_le_bytes([mem[base], mem[base + 1]]) as usize,
                _ => return,
            };
            let Some(var) = variants.get(tag) else {
                return;
            };
            let Some(pbase) = base.checked_add(*payload_off as usize) else {
                return;
            };
            for f in &var.fields {
                if let Some(foff) = pbase.checked_add(f.offset as usize) {
                    remap_str_roots_in_mem(
                        layouts,
                        f.layout_id,
                        mem,
                        foff,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        LayoutKind::StateMachineError { str_layout } if sz >= 16 && mem[base] <= 2 => {
            if let Some(o1) = base.checked_add(8) {
                remap_str_roots_in_mem(
                    layouts,
                    *str_layout,
                    mem,
                    o1,
                    depth + 1,
                    base_idx,
                    total_len,
                    remap,
                );
            }
            if sz >= 24 {
                if let Some(o2) = base.checked_add(16) {
                    remap_str_roots_in_mem(
                        layouts,
                        *str_layout,
                        mem,
                        o2,
                        depth + 1,
                        base_idx,
                        total_len,
                        remap,
                    );
                }
            }
        }
        _ => {}
    }
}
