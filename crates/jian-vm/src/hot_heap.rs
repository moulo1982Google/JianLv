//! 简律 (`jian-vm`) Step 4 `std::hot` 隔离托管堆、精确根扫描与双模回收引擎（`#![forbid(unsafe_code)]`）。
//!
//! 严格遵循 `docs/design/step-4-hotfix-engine-std-hot-and-l5.md`（Rev.3）§4：
//! - 零外部依赖、`#![forbid(unsafe_code)]`；
//! - `HotHeap::new()` 零堆分配惰性初始化，100% 保持 L4 冷启动零堆回归不变式；
//! - 5 类容器：`StrBuf`、`List<T>`、`Map<K, V>`（保插入序+墓碑紧缩）、`Set<T>`、`Json`（零裸浮点，严格 RFC 8259）；
//! - 双模回收：`CallArena`（顶层静默期 `O(1)` 归零）与 `IncrementalGc`（Dijkstra 写屏障 + 读出屏障 + `Sweeping` 游标着色不变式）；
//! - 代际句柄 `slot_idx | ((gen as u64) << 32)` + `LayoutId` 强类型运行时核验。

use crate::abi::IntWidth;
use crate::derive_codec::{MAX_JSON_INPUT_BYTES, MAX_SINGLE_STR_BYTES};
use crate::jbc::{JbcModule, RegTy};
use crate::layout::{LayoutId, LayoutKind, TypeLayout};
use crate::vm::{combine_i128, read_u64_le, split_i128, VmTrap};
use crate::vm_coro::{CoroSlot, CoroSlotOrigin};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

/// `std::hot::Json` 最大树高度上限（防深层嵌套栈溢出）。
pub const MAX_HOT_JSON_DEPTH: u8 = 64;
/// `std::hot::Json` 单数字词素最大字节长度（128B，不展开科学计数法）。
pub const MAX_HOT_DECIMAL_LEXEME_BYTES: usize = 128;
/// 默认热更托管堆最大字节配额（16 MiB）。
pub const DEFAULT_MAX_HOT_HEAP_BYTES: usize = 16 * 1024 * 1024;
/// 默认增量 GC 单步微秒预算（100µs）。
pub const DEFAULT_GC_MAX_STEP_US: u64 = 100;
/// 默认增量 GC 触发分配字节阈值（64 KiB）。
pub const DEFAULT_GC_ALLOC_TRIGGER_BYTES: usize = 64 * 1024;

/// 托管堆回收模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HotHeapMode {
    /// 单次调用 Arena（顶层归零，`CallDepth == 0 && InFlightCoros == 0 && Pinned == 0` 时 `O(1)` 重置）。
    #[default]
    CallArena,
    /// 有界步进三色增量标记-清扫 GC。
    IncrementalGc {
        max_step_us: u64,
        alloc_trigger_bytes: usize,
    },
}

/// 托管堆运行时统计快照。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotHeapStats {
    pub live_objects: usize,
    pub bytes_used: usize,
    pub peak_bytes_used: usize,
    pub arena_resets: u64,
    pub gc_cycles_completed: u64,
    pub gc_steps: u64,
    pub max_gc_step_us: u64,
}

/// `std::hot::Json` 纯内联值树节点（零引用环、零 `f32`/`f64` 裸浮点）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotJsonNode {
    Null,
    Bool(bool),
    Int(i64),
    DecimalStr(Box<str>),
    Str(Box<str>),
    Array {
        items: Vec<HotJsonNode>,
        height: u8,
        bytes: usize,
    },
    Object {
        entries: Vec<(Box<str>, HotJsonNode)>,
        height: u8,
        bytes: usize,
    },
}

impl HotJsonNode {
    /// 返回子树嵌套高度（标量叶节点为 0，空容器为 1）。
    pub fn height(&self) -> u8 {
        match self {
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::DecimalStr(_) | Self::Str(_) => 0,
            Self::Array { height, .. } | Self::Object { height, .. } => *height,
        }
    }

    /// 返回子树估算占用字节数（用于配额防炸弹）。
    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::Null | Self::Bool(_) | Self::Int(_) => 16,
            Self::DecimalStr(s) | Self::Str(s) => 16usize.saturating_add(s.len()),
            Self::Array { bytes, .. } | Self::Object { bytes, .. } => *bytes,
        }
    }

    fn recompute_array_meta(items: &[HotJsonNode]) -> (u8, usize) {
        let mut max_h = 0u8;
        let mut sum_b = 24usize;
        for item in items {
            max_h = max_h.max(item.height());
            sum_b = sum_b.saturating_add(item.approx_bytes());
        }
        (max_h.saturating_add(1), sum_b)
    }

    fn recompute_object_meta(entries: &[(Box<str>, HotJsonNode)]) -> (u8, usize) {
        let mut max_h = 0u8;
        let mut sum_b = 24usize;
        for (k, v) in entries {
            max_h = max_h.max(v.height());
            sum_b = sum_b
                .saturating_add(16)
                .saturating_add(k.len())
                .saturating_add(v.approx_bytes());
        }
        (max_h.saturating_add(1), sum_b)
    }
}

/// 托管容器内部存储的自持值语义载体（绝不存瞬态 `VmCore.strings` 下标）。
#[derive(Clone, Debug)]
pub enum HotVal {
    Unit,
    Bool(bool),
    Scalar(u64),
    I128(i128),
    Str(Box<str>),
    HotHandle(u64),
    AggBytes {
        raw: Box<[u8]>,
        strs: Box<[(usize, Box<str>)]>,
        hot_handles: Box<[(usize, u64)]>,
    },
}

impl HotVal {
    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::Unit | Self::Bool(_) | Self::Scalar(_) | Self::HotHandle(_) => 8,
            Self::I128(_) => 16,
            Self::Str(s) => 16usize.saturating_add(s.len()),
            Self::AggBytes {
                raw,
                strs,
                hot_handles,
            } => {
                let s_bytes: usize = strs.iter().map(|(_, s)| 16usize.saturating_add(s.len())).sum();
                24usize
                    .saturating_add(raw.len())
                    .saturating_add(s_bytes)
                    .saturating_add(hot_handles.len().saturating_mul(16))
            }
        }
    }
}

/// 规范语义键（跳过结构体填充与未激活变体，直接按 UTF-8 内容编码 `Str`，消除串下标差异）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HotKey(Box<[u8]>);

impl HotKey {
    pub fn approx_bytes(&self) -> usize {
        16usize.saturating_add(self.0.len())
    }
}

/// 活跃热句柄帧描述符（供 Shadow Hot Frame Stack 零冷开销精确扫根）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveHotFrame {
    pub is_hotfix_slot: bool,
    pub fn_id: usize,
    pub reg_base: usize,
    pub frame_base: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GcColor {
    White,
    Gray,
    Black,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GcPhase {
    Idle,
    Marking,
    Sweeping,
}

pub(crate) struct HotMapState {
    pub(crate) entries: Vec<Option<(HotKey, HotVal)>>,
    pub(crate) index: HashMap<HotKey, usize>,
    pub(crate) live_len: usize,
    pub(crate) tombstones: usize,
}

pub(crate) struct HotSetState {
    pub(crate) entries: Vec<Option<(HotKey, HotVal)>>,
    pub(crate) index: HashMap<HotKey, usize>,
    pub(crate) live_len: usize,
    pub(crate) tombstones: usize,
}

pub(crate) enum HotObjKind {
    StrBuf(String),
    List(Vec<HotVal>),
    Map(HotMapState),
    Set(HotSetState),
    Json(HotJsonNode),
}

pub(crate) struct HotObj {
    pub(crate) layout_id: LayoutId,
    pub(crate) approx_bytes: usize,
    pub(crate) kind: HotObjKind,
}

struct HotSlot {
    gen: u32,
    pinned: u32,
    color: GcColor,
    obj: Option<HotObj>,
}

/// 聚合克隆递归上下文（避免多参数传递并保持零堆分配）。
struct CloneAggCtx<'a, 'b> {
    layouts: &'a [TypeLayout],
    temp_roots: &'a mut Vec<u64>,
    roots: Option<&'a HotGcRoots<'b>>,
    work_count: &'a mut usize,
}

/// 传给 `HotHeap` 精确根扫描的只读视图（由 `VmCore` 分字段借用构造）。
pub(crate) struct HotGcRoots<'a> {
    pub(crate) module: &'a JbcModule,
    pub(crate) in_hotfix_slot: bool,
    pub(crate) active_hot_frames: &'a [ActiveHotFrame],
    pub(crate) reg_stack: &'a [u64],
    pub(crate) stack_mem: &'a [u8],
    pub(crate) root_hot_stack_slots: &'a [(usize, LayoutId)],
    pub(crate) coro_pool: &'a [CoroSlot],
    pub(crate) temp_roots: &'a [u64],
}

/// `std::hot` 隔离托管堆。
pub struct HotHeap {
    mode: HotHeapMode,
    max_bytes: usize,
    bytes_used: usize,
    slots: Vec<HotSlot>,
    free_list: Vec<u32>,
    active_arena_indices: Vec<u32>,
    live_count: usize,
    pinned_total: usize,
    gc_phase: GcPhase,
    gray_stack: Vec<u32>,
    sweep_cursor: usize,
    bytes_since_gc: usize,
    stats: HotHeapStats,
}

impl HotHeap {
    /// 惰性初始化（严格零堆分配，维持冷路径 L4 零分配基线）。
    pub const fn new(mode: HotHeapMode, max_bytes: usize) -> Self {
        Self {
            mode,
            max_bytes,
            bytes_used: 0,
            slots: Vec::new(),
            free_list: Vec::new(),
            active_arena_indices: Vec::new(),
            live_count: 0,
            pinned_total: 0,
            gc_phase: GcPhase::Idle,
            gray_stack: Vec::new(),
            sweep_cursor: 0,
            bytes_since_gc: 0,
            stats: HotHeapStats {
                live_objects: 0,
                bytes_used: 0,
                peak_bytes_used: 0,
                arena_resets: 0,
                gc_cycles_completed: 0,
                gc_steps: 0,
                max_gc_step_us: 0,
            },
        }
    }

    #[inline]
    pub fn mode(&self) -> HotHeapMode {
        self.mode
    }

    #[inline]
    pub fn pinned_count(&self) -> usize {
        self.pinned_total
    }

    #[inline]
    pub(crate) fn remaining_bytes(&self) -> usize {
        self.max_bytes.saturating_sub(self.bytes_used)
    }

    pub(crate) fn maybe_trigger_incremental_gc(&mut self, roots: &HotGcRoots<'_>) {
        if let HotHeapMode::IncrementalGc {
            alloc_trigger_bytes,
            ..
        } = self.mode
        {
            if self.bytes_since_gc >= alloc_trigger_bytes {
                self.bytes_since_gc = 0;
                self.step_gc_with_roots(roots, true);
            }
        }
    }

    #[inline]
    pub fn stats(&self) -> HotHeapStats {
        let mut s = self.stats;
        s.live_objects = self.live_count;
        s.bytes_used = self.bytes_used;
        s
    }

    #[inline]
    fn encode_handle(idx: usize, gen: u32) -> u64 {
        (idx as u64) | ((gen as u64) << 32)
    }

    #[inline]
    pub(crate) fn decode_handle(h: u64) -> Option<(usize, u32)> {
        if h == 0 {
            return None;
        }
        let idx = (h & 0xFFFF_FFFF) as usize;
        let gen = (h >> 32) as u32;
        if gen == 0 {
            None
        } else {
            Some((idx, gen))
        }
    }

    /// 校核句柄代际、存活状态及可选的期望 `LayoutId`。
    pub fn validate_handle(
        &self,
        handle: u64,
        expected_lid: Option<LayoutId>,
    ) -> Result<usize, VmTrap> {
        let Some((idx, gen)) = Self::decode_handle(handle) else {
            return Err(VmTrap::HostError("invalid null/zero HotHandle".to_string()));
        };
        let Some(slot) = self.slots.get(idx) else {
            return Err(VmTrap::HostError(format!("HotHandle slot {idx} out of bounds")));
        };
        if slot.gen != gen {
            return Err(VmTrap::HostError(format!(
                "stale HotHandle generation (slot={idx}, got={gen}, current={})",
                slot.gen
            )));
        }
        let Some(ref obj) = slot.obj else {
            return Err(VmTrap::HostError(format!("dangling HotHandle slot {idx}")));
        };
        if let Some(exp) = expected_lid {
            if obj.layout_id != exp {
                return Err(VmTrap::HostError(format!(
                    "HotHandle layout mismatch (expected L{exp}, got L{})",
                    obj.layout_id
                )));
            }
        }
        Ok(idx)
    }

    #[inline]
    pub(crate) fn get_obj(&self, idx: usize) -> Result<&HotObj, VmTrap> {
        self.slots
            .get(idx)
            .and_then(|s| s.obj.as_ref())
            .ok_or(VmTrap::Unreachable)
    }

    #[inline]
    pub(crate) fn get_obj_mut(&mut self, idx: usize) -> Result<&mut HotObj, VmTrap> {
        self.slots
            .get_mut(idx)
            .and_then(|s| s.obj.as_mut())
            .ok_or(VmTrap::Unreachable)
    }

    /// 宿主跨调用钉根（仅当前 `hotfix_rev` 内有效）。
    pub fn pin_root(&mut self, handle: u64) -> Result<(), VmTrap> {
        let idx = self.validate_handle(handle, None)?;
        let slot = &mut self.slots[idx];
        if slot.pinned == 0 {
            self.pinned_total = self.pinned_total.saturating_add(1);
        }
        slot.pinned = slot.pinned.saturating_add(1);
        if self.gc_phase == GcPhase::Marking && slot.color == GcColor::White {
            slot.color = GcColor::Gray;
            self.gray_stack.push(idx as u32);
        }
        Ok(())
    }

    /// 取消宿主钉根。
    pub fn unpin_root(&mut self, handle: u64) -> bool {
        let Ok(idx) = self.validate_handle(handle, None) else {
            return false;
        };
        let slot = &mut self.slots[idx];
        if slot.pinned == 0 {
            return false;
        }
        slot.pinned -= 1;
        if slot.pinned == 0 {
            self.pinned_total = self.pinned_total.saturating_sub(1);
        }
        true
    }

    /// 在热更提交或回滚安全点无条件清空全部托管对象并递增代际，彻底防止跨模块 `LayoutId`/常量串混淆。
    pub fn clear_all_on_hotfix_swap(&mut self) {
        self.free_list.clear();
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.obj.take().is_some() {
                slot.gen = slot.gen.wrapping_add(1).max(1);
            }
            slot.pinned = 0;
            slot.color = GcColor::White;
            self.free_list.push(idx as u32);
        }
        self.active_arena_indices.clear();
        self.bytes_used = 0;
        self.live_count = 0;
        self.pinned_total = 0;
        self.gc_phase = GcPhase::Idle;
        self.gray_stack.clear();
        self.sweep_cursor = 0;
        self.bytes_since_gc = 0;
        self.stats.live_objects = 0;
        self.stats.bytes_used = 0;
    }

    /// `CallArena` 模式顶层归零重置（零活跃对象时 `O(1)` 返回）。
    pub fn reset_arena(&mut self) {
        if !matches!(self.mode, HotHeapMode::CallArena) || self.pinned_total > 0 {
            return;
        }
        self.stats.arena_resets = self.stats.arena_resets.saturating_add(1);
        if self.live_count == 0 && self.active_arena_indices.is_empty() {
            return;
        }
        for idx in self.active_arena_indices.drain(..) {
            if let Some(slot) = self.slots.get_mut(idx as usize) {
                if slot.obj.take().is_some() {
                    slot.gen = slot.gen.wrapping_add(1).max(1);
                    slot.color = GcColor::White;
                    self.free_list.push(idx);
                }
            }
        }
        self.bytes_used = 0;
        self.live_count = 0;
        self.gc_phase = GcPhase::Idle;
        self.gray_stack.clear();
        self.sweep_cursor = 0;
        self.bytes_since_gc = 0;
        self.stats.live_objects = 0;
        self.stats.bytes_used = 0;
    }

    /// 仅预检新增配额是否越界（必要时在 `IncrementalGc` 下触发回收），不重复累加 `bytes_used` 或 `bytes_since_gc`。
    pub(crate) fn precheck_bytes_quota(
        &mut self,
        delta: usize,
        roots: Option<&HotGcRoots<'_>>,
    ) -> Result<(), VmTrap> {
        let needed = self.bytes_used.checked_add(delta).ok_or(VmTrap::HotHeapOom)?;
        if needed > self.max_bytes {
            if let (HotHeapMode::IncrementalGc { .. }, Some(r)) = (self.mode, roots) {
                self.collect_full_with_roots(r);
                let after = self.bytes_used.checked_add(delta).ok_or(VmTrap::HotHeapOom)?;
                if after <= self.max_bytes {
                    return Ok(());
                }
            }
            return Err(VmTrap::HotHeapOom);
        }
        Ok(())
    }

    /// 检查并预留配额增量；在 `IncrementalGc` 模式下必要时触发一轮安全回收后再核验 `max_bytes`。
    pub(crate) fn check_and_add_bytes(
        &mut self,
        delta: usize,
        roots: Option<&HotGcRoots<'_>>,
        allow_sweep: bool,
    ) -> Result<(), VmTrap> {
        let needed = self.bytes_used.checked_add(delta).ok_or(VmTrap::HotHeapOom)?;
        if needed > self.max_bytes {
            if allow_sweep {
                if let (HotHeapMode::IncrementalGc { .. }, Some(r)) = (self.mode, roots) {
                    self.collect_full_with_roots(r);
                    let after = self.bytes_used.checked_add(delta).ok_or(VmTrap::HotHeapOom)?;
                    if after > self.max_bytes {
                        return Err(VmTrap::HotHeapOom);
                    }
                    self.bytes_used = after;
                    self.stats.peak_bytes_used = self.stats.peak_bytes_used.max(after);
                    self.stats.bytes_used = after;
                    return Ok(());
                }
            }
            return Err(VmTrap::HotHeapOom);
        }
        self.bytes_used = needed;
        self.stats.peak_bytes_used = self.stats.peak_bytes_used.max(needed);
        self.stats.bytes_used = needed;
        self.bytes_since_gc = self.bytes_since_gc.saturating_add(delta);
        Ok(())
    }

    #[inline]
    pub(crate) fn sub_bytes(&mut self, freed: usize) {
        self.bytes_used = self.bytes_used.saturating_sub(freed);
        self.stats.bytes_used = self.bytes_used;
    }

    /// 分配新 `HotObj` 并严格遵守三色 `Marking` / `Sweeping` 游标着色不变式。
    pub(crate) fn alloc_obj(
        &mut self,
        layout_id: LayoutId,
        approx_bytes: usize,
        kind: HotObjKind,
        roots: Option<&HotGcRoots<'_>>,
        allow_sweep: bool,
    ) -> Result<u64, VmTrap> {
        if let (HotHeapMode::IncrementalGc { alloc_trigger_bytes, .. }, Some(r)) =
            (self.mode, roots)
        {
            if allow_sweep && self.bytes_since_gc >= alloc_trigger_bytes {
                self.bytes_since_gc = 0;
                self.step_gc_with_roots(r, true);
            }
        }
        self.check_and_add_bytes(approx_bytes, roots, allow_sweep)?;

        let idx = if let Some(free_idx) = self.free_list.pop() {
            free_idx as usize
        } else {
            let new_idx = self.slots.len();
            if new_idx >= u32::MAX as usize {
                self.sub_bytes(approx_bytes);
                return Err(VmTrap::HotHeapOom);
            }
            self.slots.push(HotSlot {
                gen: 1,
                pinned: 0,
                color: GcColor::White,
                obj: None,
            });
            new_idx
        };

        let color = match self.gc_phase {
            GcPhase::Idle => GcColor::White,
            GcPhase::Marking => GcColor::Black,
            GcPhase::Sweeping => {
                // 关键不变式：游标尚未扫到该槽时涂 Black（避免本轮误杀并在游标扫过时自动归白）；
                // 已过游标位置则涂 White 留待下轮。
                if idx >= self.sweep_cursor {
                    GcColor::Black
                } else {
                    GcColor::White
                }
            }
        };

        let slot = &mut self.slots[idx];
        if slot.gen == 0 {
            slot.gen = 1;
        }
        slot.color = color;
        slot.obj = Some(HotObj {
            layout_id,
            approx_bytes,
            kind,
        });
        if matches!(self.mode, HotHeapMode::CallArena) {
            self.active_arena_indices.push(idx as u32);
        }
        self.live_count = self.live_count.saturating_add(1);
        self.stats.live_objects = self.live_count;
        Ok(Self::encode_handle(idx, slot.gen))
    }

    // ==================== 三色增量 GC 屏障与精确扫根 ====================

    /// Dijkstra 写屏障：对写入存活容器的 `HotVal` 内部全部嵌套 `HotHandle` 标灰。
    pub(crate) fn write_barrier_val(&mut self, val: &HotVal) {
        if self.gc_phase != GcPhase::Marking {
            return;
        }
        match val {
            HotVal::HotHandle(h) => self.mark_gray_if_white(*h),
            HotVal::AggBytes { hot_handles, .. } => {
                for &(_, h) in hot_handles.iter() {
                    self.mark_gray_if_white(h);
                }
            }
            _ => {}
        }
    }

    /// 读出/提取屏障：在 `Marking` 阶段从容器取出（`pop` / `get` / `remove` / `clone`）任何子句柄时，
    /// 强制将该子槽涂 `Gray` 推入灰栈，彻底阻断 `let inner = outer.pop(); outer.clear();` 逃逸误杀。
    #[inline]
    pub(crate) fn read_barrier_handle(&mut self, handle: u64) {
        if self.gc_phase != GcPhase::Marking {
            return;
        }
        self.mark_gray_if_white(handle);
    }

    /// 对读出的 `HotVal` 内部嵌套 `HotHandle` 执行读出屏障。
    pub(crate) fn read_barrier_val(&mut self, val: &HotVal) {
        if self.gc_phase != GcPhase::Marking {
            return;
        }
        match val {
            HotVal::HotHandle(h) => self.mark_gray_if_white(*h),
            HotVal::AggBytes { hot_handles, .. } => {
                for &(_, h) in hot_handles.iter() {
                    self.mark_gray_if_white(h);
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn mark_gray_if_white(&mut self, handle: u64) {
        let Some((idx, gen)) = Self::decode_handle(handle) else {
            return;
        };
        if let Some(slot) = self.slots.get_mut(idx) {
            if slot.gen == gen && slot.obj.is_some() && slot.color == GcColor::White {
                slot.color = GcColor::Gray;
                self.gray_stack.push(idx as u32);
            }
        }
    }

    fn scan_roots(&mut self, roots: &HotGcRoots<'_>) {
        // 1. 宿主显式钉根槽
        for idx in 0..self.slots.len() {
            if self.slots[idx].obj.is_some()
                && self.slots[idx].pinned > 0
                && self.slots[idx].color == GcColor::White
            {
                self.slots[idx].color = GcColor::Gray;
                self.gray_stack.push(idx as u32);
            }
        }

        // 2. 单条指令原语临时根
        for &h in roots.temp_roots {
            self.mark_gray_if_white(h);
        }

        // 3. 顶层 `Vm::call` 的 `sret` / 聚合入参根槽
        for &(off, lid) in roots.root_hot_stack_slots {
            self.scan_mem_for_roots(&roots.module.layouts, lid, roots.stack_mem, off, 0);
        }

        // 4. 当前活跃热帧根栈（覆盖 Tier-0 与 Tier-1 镜像寄存器 + 局部分配槽）
        self.scan_hot_frame_list(
            roots.module,
            roots.in_hotfix_slot,
            roots.active_hot_frames,
            roots.reg_stack,
            roots.stack_mem,
        );

        // 5. 协程池中挂起的协程（仅扫描与当前上下文归属一致且持有热帧的协程）
        for slot in roots.coro_pool {
            let Some(ref inst) = slot.instance else {
                continue;
            };
            let matches_ctx = matches!(
                (roots.in_hotfix_slot, inst.origin_slot),
                (false, CoroSlotOrigin::Base) | (true, CoroSlotOrigin::Hotfix { .. })
            );
            if !matches_ctx {
                continue;
            }
            if let Some((off, _sz, lid)) = inst.root_sret {
                self.scan_mem_for_roots(&roots.module.layouts, lid, &inst.stack_mem, off, 0);
            }
            if !inst.active_hot_frames.is_empty() {
                self.scan_hot_frame_list(
                    roots.module,
                    roots.in_hotfix_slot,
                    &inst.active_hot_frames,
                    &inst.reg_stack,
                    &inst.stack_mem,
                );
            }
        }
    }

    fn scan_hot_frame_list(
        &mut self,
        module: &JbcModule,
        expected_hotfix_slot: bool,
        frames: &[ActiveHotFrame],
        reg_stack: &[u64],
        stack_mem: &[u8],
    ) {
        for fr in frames {
            if fr.is_hotfix_slot != expected_hotfix_slot {
                continue;
            }
            let Some(func) = module.functions.get(fr.fn_id) else {
                continue;
            };
            // 扫描虚拟寄存器窗中的 `HotHandle` 寄存器
            for (r_idx, &rt) in func.reg_types.iter().enumerate() {
                if matches!(rt, RegTy::HotHandle(_)) {
                    if let Some(&h) = reg_stack.get(fr.reg_base + r_idx) {
                        if h != 0 {
                            self.mark_gray_if_white(h);
                        }
                    }
                }
            }
            // 扫描局部帧槽中的 `CONTAINS_HOT_HANDLE` 聚合布局
            for fslot in &func.frame_slots {
                if module
                    .layouts
                    .get(fslot.layout_id as usize)
                    .is_some_and(TypeLayout::contains_hot_handle)
                {
                    if let Some(abs_off) = fr.frame_base.checked_add(fslot.offset as usize) {
                        self.scan_mem_for_roots(
                            &module.layouts,
                            fslot.layout_id,
                            stack_mem,
                            abs_off,
                            0,
                        );
                    }
                }
            }
        }
    }

    fn scan_mem_for_roots(
        &mut self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        mem: &[u8],
        base: usize,
        depth: usize,
    ) {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return;
        }
        let Some(lay) = layouts.get(lid as usize) else {
            return;
        };
        if !lay.contains_hot_handle() {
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
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                if sz >= 8 {
                    let h = read_u64_le(&mem[base..base + 8]);
                    if h != 0 {
                        self.mark_gray_if_white(h);
                    }
                }
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                for f in fields {
                    if let Some(foff) = base.checked_add(f.offset as usize) {
                        self.scan_mem_for_roots(layouts, f.layout_id, mem, foff, depth + 1);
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
                        self.scan_mem_for_roots(layouts, *elem_layout, mem, eoff, depth + 1);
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
                        self.scan_mem_for_roots(layouts, *elem_layout, mem, eoff, depth + 1);
                    }
                }
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if mem[base] == 1 {
                    if let Some(poff) = base.checked_add(*payload_off as usize) {
                        self.scan_mem_for_roots(layouts, *some_layout, mem, poff, depth + 1);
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
                        self.scan_mem_for_roots(layouts, *ok_layout, mem, poff, depth + 1);
                    } else if tag == 1 {
                        self.scan_mem_for_roots(layouts, *err_layout, mem, poff, depth + 1);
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
                // 仅按当前活跃变体 tag 扫根，绝不将未激活变体中的整数误认作句柄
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
                        self.scan_mem_for_roots(layouts, f.layout_id, mem, foff, depth + 1);
                    }
                }
            }
            _ => {}
        }
    }

    fn trace_slot_children(&mut self, idx: usize) {
        let mut child_handles: Vec<u64> = Vec::new();
        if let Some(ref obj) = self.slots[idx].obj {
            match &obj.kind {
                HotObjKind::List(items) => {
                    for v in items {
                        collect_hot_val_handles(v, &mut child_handles);
                    }
                }
                HotObjKind::Map(m) => {
                    for (_, v) in m.entries.iter().flatten() {
                        collect_hot_val_handles(v, &mut child_handles);
                    }
                }
                HotObjKind::Set(_) | HotObjKind::StrBuf(_) | HotObjKind::Json(_) => {}
            }
        }
        for h in child_handles {
            self.mark_gray_if_white(h);
        }
        if let Some(slot) = self.slots.get_mut(idx) {
            if slot.obj.is_some() {
                slot.color = GcColor::Black;
            }
        }
    }

    /// 执行一步有界步进三色增量 GC。
    pub(crate) fn step_gc_with_roots(&mut self, roots: &HotGcRoots<'_>, allow_sweep: bool) {
        let HotHeapMode::IncrementalGc { max_step_us, .. } = self.mode else {
            return;
        };
        let start = Instant::now();
        self.stats.gc_steps = self.stats.gc_steps.saturating_add(1);

        if self.gc_phase == GcPhase::Idle {
            self.gc_phase = GcPhase::Marking;
            self.gray_stack.clear();
            self.scan_roots(roots);
            if self.gray_stack.is_empty() {
                self.gc_phase = GcPhase::Sweeping;
                self.sweep_cursor = 0;
            }
        }

        let mut work = 0usize;
        while self.gc_phase == GcPhase::Marking {
            let Some(idx) = self.gray_stack.pop() else {
                self.gc_phase = GcPhase::Sweeping;
                self.sweep_cursor = 0;
                break;
            };
            self.trace_slot_children(idx as usize);
            work += 1;
            if work.is_multiple_of(32) && start.elapsed().as_micros() as u64 >= max_step_us {
                break;
            }
        }

        while allow_sweep && self.gc_phase == GcPhase::Sweeping {
            if self.sweep_cursor >= self.slots.len() {
                self.gc_phase = GcPhase::Idle;
                self.stats.gc_cycles_completed = self.stats.gc_cycles_completed.saturating_add(1);
                break;
            }
            let cur = self.sweep_cursor;
            self.sweep_cursor += 1;
            if self.slots[cur].obj.is_some() {
                if self.slots[cur].color == GcColor::White && self.slots[cur].pinned == 0 {
                    if let Some(freed_obj) = self.slots[cur].obj.take() {
                        self.bytes_used = self.bytes_used.saturating_sub(freed_obj.approx_bytes);
                        self.live_count = self.live_count.saturating_sub(1);
                        self.slots[cur].gen = self.slots[cur].gen.wrapping_add(1).max(1);
                        self.free_list.push(cur as u32);
                    }
                } else {
                    self.slots[cur].color = GcColor::White;
                }
            }
            work += 1;
            if work.is_multiple_of(32) && start.elapsed().as_micros() as u64 >= max_step_us {
                break;
            }
        }

        let elapsed = start.elapsed().as_micros() as u64;
        self.stats.max_gc_step_us = self.stats.max_gc_step_us.max(elapsed);
        self.stats.live_objects = self.live_count;
        self.stats.bytes_used = self.bytes_used;
    }

    /// 执行一轮完整 GC 直到回到 `Idle`（用于逼近 `max_bytes` 配额时的强制回收）。
    pub(crate) fn collect_full_with_roots(&mut self, roots: &HotGcRoots<'_>) {
        if !matches!(self.mode, HotHeapMode::IncrementalGc { .. }) {
            return;
        }
        if self.gc_phase == GcPhase::Idle {
            self.gc_phase = GcPhase::Marking;
            self.gray_stack.clear();
            self.scan_roots(roots);
            if self.gray_stack.is_empty() {
                self.gc_phase = GcPhase::Sweeping;
                self.sweep_cursor = 0;
            }
        }
        while let Some(idx) = self.gray_stack.pop() {
            self.trace_slot_children(idx as usize);
        }
        if self.gc_phase == GcPhase::Marking {
            self.gc_phase = GcPhase::Sweeping;
            self.sweep_cursor = 0;
        }
        if self.gc_phase == GcPhase::Sweeping {
            while self.sweep_cursor < self.slots.len() {
                let cur = self.sweep_cursor;
                self.sweep_cursor += 1;
                if self.slots[cur].obj.is_some() {
                    if self.slots[cur].color == GcColor::White && self.slots[cur].pinned == 0 {
                        if let Some(freed_obj) = self.slots[cur].obj.take() {
                            self.bytes_used =
                                self.bytes_used.saturating_sub(freed_obj.approx_bytes);
                            self.live_count = self.live_count.saturating_sub(1);
                            self.slots[cur].gen = self.slots[cur].gen.wrapping_add(1).max(1);
                            self.free_list.push(cur as u32);
                        }
                    } else {
                        self.slots[cur].color = GcColor::White;
                    }
                }
            }
            self.gc_phase = GcPhase::Idle;
            self.stats.gc_cycles_completed = self.stats.gc_cycles_completed.saturating_add(1);
        }
        self.stats.live_objects = self.live_count;
        self.stats.bytes_used = self.bytes_used;
    }

    // ==================== 克隆、相等比较与 Debug 格式化 ====================

    /// 深克隆单个托管对象句柄（保护 `temp_roots` 且禁止在多分配期间推进 `Sweeping`）。
    pub(crate) fn clone_handle(
        &mut self,
        layouts: &[TypeLayout],
        src_handle: u64,
        temp_roots: &mut Vec<u64>,
        roots: Option<&HotGcRoots<'_>>,
        work_count: &mut usize,
    ) -> Result<u64, VmTrap> {
        let src_idx = self.validate_handle(src_handle, None)?;
        self.read_barrier_handle(src_handle);

        let (layout_id, kind_tag, approx) = {
            let obj = self.get_obj(src_idx)?;
            let tag = match &obj.kind {
                HotObjKind::StrBuf(_) => 0u8,
                HotObjKind::List(_) => 1,
                HotObjKind::Map(_) => 2,
                HotObjKind::Set(_) => 3,
                HotObjKind::Json(_) => 4,
            };
            (obj.layout_id, tag, obj.approx_bytes)
        };

        // 对无子句柄的叶托管类型直接预检字节配额并深拷贝
        match kind_tag {
            0 => {
                let s = match &self.get_obj(src_idx)?.kind {
                    HotObjKind::StrBuf(s) => s.clone(),
                    _ => unreachable!(),
                };
                *work_count = work_count.saturating_add(s.len());
                self.alloc_obj(layout_id, 32usize.saturating_add(s.len()), HotObjKind::StrBuf(s), roots, false)
            }
            4 => {
                // 先按源节点估算增量预检配额，防止大 JSON 克隆爆内存
                let node = match &self.get_obj(src_idx)?.kind {
                    HotObjKind::Json(n) => {
                        let need = n.approx_bytes().max(24);
                        if self.bytes_used.saturating_add(need) > self.max_bytes {
                            return Err(VmTrap::HotHeapOom);
                        }
                        n.clone()
                    }
                    _ => unreachable!(),
                };
                *work_count = work_count.saturating_add(node.approx_bytes());
                self.alloc_obj(
                    layout_id,
                    node.approx_bytes().max(24),
                    HotObjKind::Json(node),
                    roots,
                    false,
                )
            }
            1 => {
                // List: 克隆各元素（若元素为 HotHandle 或含 HotHandle 的 AggBytes 则递归深克隆）
                let items_snap = match &self.get_obj(src_idx)?.kind {
                    HotObjKind::List(v) => v.clone(),
                    _ => unreachable!(),
                };
                let mut cloned_items = Vec::with_capacity(items_snap.len());
                let mut total_bytes = 24usize;
                for v in &items_snap {
                    *work_count = work_count.saturating_add(1);
                    let cv = self.clone_hot_val(layouts, v, temp_roots, roots, work_count)?;
                    total_bytes = total_bytes.saturating_add(cv.approx_bytes());
                    cloned_items.push(cv);
                }
                let _ = approx;
                self.alloc_obj(layout_id, total_bytes, HotObjKind::List(cloned_items), roots, false)
            }
            2 => {
                // Map: 按插入序深克隆全部活跃条目
                let entries_snap: Vec<(HotKey, HotVal)> = match &self.get_obj(src_idx)?.kind {
                    HotObjKind::Map(m) => m.entries.iter().flatten().cloned().collect(),
                    _ => unreachable!(),
                };
                let mut new_entries = Vec::with_capacity(entries_snap.len());
                let mut new_index = HashMap::with_capacity(entries_snap.len());
                let mut total_bytes = 48usize;
                for (k, v) in entries_snap {
                    *work_count = work_count.saturating_add(1);
                    let cv = self.clone_hot_val(layouts, &v, temp_roots, roots, work_count)?;
                    total_bytes = total_bytes
                        .saturating_add(k.approx_bytes())
                        .saturating_add(cv.approx_bytes());
                    let pos = new_entries.len();
                    new_index.insert(k.clone(), pos);
                    new_entries.push(Some((k, cv)));
                }
                let live_len = new_entries.len();
                self.alloc_obj(
                    layout_id,
                    total_bytes,
                    HotObjKind::Map(HotMapState {
                        entries: new_entries,
                        index: new_index,
                        live_len,
                        tombstones: 0,
                    }),
                    roots,
                    false,
                )
            }
            3 => {
                let entries_snap: Vec<(HotKey, HotVal)> = match &self.get_obj(src_idx)?.kind {
                    HotObjKind::Set(s) => s.entries.iter().flatten().cloned().collect(),
                    _ => unreachable!(),
                };
                let mut new_entries = Vec::with_capacity(entries_snap.len());
                let mut new_index = HashMap::with_capacity(entries_snap.len());
                let mut total_bytes = 48usize;
                for (k, v) in entries_snap {
                    *work_count = work_count.saturating_add(1);
                    let cv = self.clone_hot_val(layouts, &v, temp_roots, roots, work_count)?;
                    total_bytes = total_bytes
                        .saturating_add(k.approx_bytes())
                        .saturating_add(cv.approx_bytes());
                    let pos = new_entries.len();
                    new_index.insert(k.clone(), pos);
                    new_entries.push(Some((k, cv)));
                }
                let live_len = new_entries.len();
                self.alloc_obj(
                    layout_id,
                    total_bytes,
                    HotObjKind::Set(HotSetState {
                        entries: new_entries,
                        index: new_index,
                        live_len,
                        tombstones: 0,
                    }),
                    roots,
                    false,
                )
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    pub(crate) fn clone_hot_val(
        &mut self,
        layouts: &[TypeLayout],
        val: &HotVal,
        temp_roots: &mut Vec<u64>,
        roots: Option<&HotGcRoots<'_>>,
        work_count: &mut usize,
    ) -> Result<HotVal, VmTrap> {
        self.read_barrier_val(val);
        match val {
            HotVal::Unit => Ok(HotVal::Unit),
            HotVal::Bool(b) => Ok(HotVal::Bool(*b)),
            HotVal::Scalar(v) => Ok(HotVal::Scalar(*v)),
            HotVal::I128(v) => Ok(HotVal::I128(*v)),
            HotVal::Str(s) => Ok(HotVal::Str(s.clone())),
            HotVal::HotHandle(h) => {
                let nh = self.clone_handle(layouts, *h, temp_roots, roots, work_count)?;
                temp_roots.push(nh);
                Ok(HotVal::HotHandle(nh))
            }
            HotVal::AggBytes {
                raw,
                strs,
                hot_handles,
            } => {
                let mut new_handles = Vec::with_capacity(hot_handles.len());
                for &(off, h) in hot_handles.iter() {
                    let nh = self.clone_handle(layouts, h, temp_roots, roots, work_count)?;
                    temp_roots.push(nh);
                    new_handles.push((off, nh));
                }
                Ok(HotVal::AggBytes {
                    raw: raw.clone(),
                    strs: strs.clone(),
                    hot_handles: new_handles.into_boxed_slice(),
                })
            }
        }
    }

    /// 克隆内存聚合切片中的全部活跃 `HotHandle`（支持 `HotCloneAgg` 保持值语义零共享别名）。
    pub(crate) fn clone_agg_handles_in_bytes(
        &mut self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        buf: &mut [u8],
        temp_roots: &mut Vec<u64>,
        roots: Option<&HotGcRoots<'_>>,
        work_count: &mut usize,
    ) -> Result<(), VmTrap> {
        let mut ctx = CloneAggCtx {
            layouts,
            temp_roots,
            roots,
            work_count,
        };
        self.clone_agg_handles_in_bytes_at(&mut ctx, lid, buf, 0, 0)
    }

    fn clone_agg_handles_in_bytes_at(
        &mut self,
        ctx: &mut CloneAggCtx<'_, '_>,
        lid: LayoutId,
        buf: &mut [u8],
        base: usize,
        depth: usize,
    ) -> Result<(), VmTrap> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err(VmTrap::HostError("HotCloneAgg depth exceeded".to_string()));
        }
        let lay = ctx.layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
        if !lay.contains_hot_handle() {
            return Ok(());
        }
        let sz = lay.size as usize;
        let end = base.checked_add(sz).ok_or(VmTrap::Unreachable)?;
        if end > buf.len() {
            return Err(VmTrap::Unreachable);
        }
        match &lay.kind {
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let h = read_u64_le(&buf[base..base + 8]);
                let nh = self.clone_handle(
                    ctx.layouts,
                    h,
                    ctx.temp_roots,
                    ctx.roots,
                    ctx.work_count,
                )?;
                ctx.temp_roots.push(nh);
                buf[base..base + 8].copy_from_slice(&nh.to_le_bytes());
                Ok(())
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                for f in fields {
                    let foff = base.checked_add(f.offset as usize).ok_or(VmTrap::Unreachable)?;
                    self.clone_agg_handles_in_bytes_at(
                        ctx,
                        f.layout_id,
                        buf,
                        foff,
                        depth + 1,
                    )?;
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
                        .checked_add(i.saturating_mul(st))
                        .ok_or(VmTrap::Unreachable)?;
                    self.clone_agg_handles_in_bytes_at(
                        ctx,
                        *elem_layout,
                        buf,
                        eoff,
                        depth + 1,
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
                if cap_u == 0 || sz < 16 {
                    return Err(VmTrap::Unreachable);
                }
                let head = read_u64_le(&buf[base..base + 8]) as usize;
                let len = read_u64_le(&buf[base + 8..base + 16]) as usize;
                if head >= cap_u || len > cap_u {
                    return Err(VmTrap::Unreachable);
                }
                let st = *stride as usize;
                let so = *slots_off as usize;
                for k in 0..len {
                    let slot = (head + k) % cap_u;
                    let eoff = base
                        .checked_add(so)
                        .and_then(|v| v.checked_add(slot.saturating_mul(st)))
                        .ok_or(VmTrap::Unreachable)?;
                    self.clone_agg_handles_in_bytes_at(
                        ctx,
                        *elem_layout,
                        buf,
                        eoff,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if buf[base] == 1 {
                    let poff = base
                        .checked_add(*payload_off as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    self.clone_agg_handles_in_bytes_at(
                        ctx,
                        *some_layout,
                        buf,
                        poff,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                let poff = base
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                match buf[base] {
                    0 => self.clone_agg_handles_in_bytes_at(
                        ctx,
                        *ok_layout,
                        buf,
                        poff,
                        depth + 1,
                    ),
                    1 => self.clone_agg_handles_in_bytes_at(
                        ctx,
                        *err_layout,
                        buf,
                        poff,
                        depth + 1,
                    ),
                    _ => Err(VmTrap::Unreachable),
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
                    1 => buf[base] as usize,
                    2 => u16::from_le_bytes([buf[base], buf[base + 1]]) as usize,
                    _ => return Err(VmTrap::Unreachable),
                };
                let var = variants.get(tag).ok_or(VmTrap::Unreachable)?;
                let pbase = base
                    .checked_add(*payload_off as usize)
                    .ok_or(VmTrap::Unreachable)?;
                for f in &var.fields {
                    let foff = pbase.checked_add(f.offset as usize).ok_or(VmTrap::Unreachable)?;
                    self.clone_agg_handles_in_bytes_at(
                        ctx,
                        f.layout_id,
                        buf,
                        foff,
                        depth + 1,
                    )?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// 深度结构值相等比较（`HotEq` 与 `VmCore::agg_eq_at` 共用，深度上限 64）。
    pub fn hot_eq(
        &self,
        layouts: &[TypeLayout],
        a_handle: u64,
        b_handle: u64,
        depth: usize,
        work_count: &mut usize,
    ) -> Result<bool, VmTrap> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err(VmTrap::HostError("HotEq nesting depth exceeded".to_string()));
        }
        let idx_a = self.validate_handle(a_handle, None)?;
        let idx_b = self.validate_handle(b_handle, None)?;
        let obj_a = self.get_obj(idx_a)?;
        let obj_b = self.get_obj(idx_b)?;
        if obj_a.layout_id != obj_b.layout_id {
            return Err(VmTrap::HostError(format!(
                "HotEq layout mismatch L{} vs L{}",
                obj_a.layout_id, obj_b.layout_id
            )));
        }
        if a_handle == b_handle {
            *work_count = work_count.saturating_add(1);
            return Ok(true);
        }
        match (&obj_a.kind, &obj_b.kind) {
            (HotObjKind::StrBuf(sa), HotObjKind::StrBuf(sb)) => {
                *work_count = work_count.saturating_add(sa.len().min(sb.len()));
                Ok(sa == sb)
            }
            (HotObjKind::List(la), HotObjKind::List(lb)) => {
                if la.len() != lb.len() {
                    return Ok(false);
                }
                let elem_lid = match layouts.get(obj_a.layout_id as usize).map(|l| &l.kind) {
                    Some(LayoutKind::HotList { elem_layout }) => *elem_layout,
                    _ => return Err(VmTrap::Unreachable),
                };
                for (va, vb) in la.iter().zip(lb.iter()) {
                    *work_count = work_count.saturating_add(1);
                    if !self.hot_val_eq(layouts, elem_lid, va, vb, depth + 1, work_count)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (HotObjKind::Map(ma), HotObjKind::Map(mb)) => {
                if ma.live_len != mb.live_len {
                    return Ok(false);
                }
                let val_lid = match layouts.get(obj_a.layout_id as usize).map(|l| &l.kind) {
                    Some(LayoutKind::HotMap { val_layout, .. }) => *val_layout,
                    _ => return Err(VmTrap::Unreachable),
                };
                for (k, va) in ma.entries.iter().flatten() {
                    *work_count = work_count.saturating_add(1);
                    let Some(&pos_b) = mb.index.get(k) else {
                        return Ok(false);
                    };
                    let Some((_, ref vb)) = mb.entries[pos_b] else {
                        return Ok(false);
                    };
                    if !self.hot_val_eq(layouts, val_lid, va, vb, depth + 1, work_count)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (HotObjKind::Set(sa), HotObjKind::Set(sb)) => {
                if sa.live_len != sb.live_len {
                    return Ok(false);
                }
                for (k, _) in sa.entries.iter().flatten() {
                    *work_count = work_count.saturating_add(1);
                    if !sb.index.contains_key(k) {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (HotObjKind::Json(ja), HotObjKind::Json(jb)) => {
                Ok(hot_json_eq(ja, jb, work_count))
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    fn hot_val_eq(
        &self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        va: &HotVal,
        vb: &HotVal,
        depth: usize,
        work_count: &mut usize,
    ) -> Result<bool, VmTrap> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err(VmTrap::HostError("HotVal eq depth exceeded".to_string()));
        }
        match (va, vb) {
            (HotVal::Unit, HotVal::Unit) => Ok(true),
            (HotVal::Bool(a), HotVal::Bool(b)) => Ok(a == b),
            (HotVal::Scalar(a), HotVal::Scalar(b)) => Ok(a == b),
            (HotVal::I128(a), HotVal::I128(b)) => Ok(a == b),
            (HotVal::Str(a), HotVal::Str(b)) => {
                *work_count = work_count.saturating_add(a.len().min(b.len()));
                Ok(a == b)
            }
            (HotVal::HotHandle(ha), HotVal::HotHandle(hb)) => {
                self.hot_eq(layouts, *ha, *hb, depth + 1, work_count)
            }
            (
                HotVal::AggBytes {
                    raw: raw_a,
                    strs: strs_a,
                    hot_handles: hh_a,
                },
                HotVal::AggBytes {
                    raw: raw_b,
                    strs: strs_b,
                    hot_handles: hh_b,
                },
            ) => self.agg_bytes_eq_at(
                layouts,
                lid,
                raw_a,
                strs_a,
                hh_a,
                raw_b,
                strs_b,
                hh_b,
                0,
                0,
                depth + 1,
                work_count,
            ),
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn agg_bytes_eq_at(
        &self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        raw_a: &[u8],
        strs_a: &[(usize, Box<str>)],
        hh_a: &[(usize, u64)],
        raw_b: &[u8],
        strs_b: &[(usize, Box<str>)],
        hh_b: &[(usize, u64)],
        off_a: usize,
        off_b: usize,
        depth: usize,
        work_count: &mut usize,
    ) -> Result<bool, VmTrap> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err(VmTrap::HostError("AggBytes eq depth exceeded".to_string()));
        }
        let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
        let sz = lay.size as usize;
        let sa = raw_a.get(off_a..off_a + sz).ok_or(VmTrap::Unreachable)?;
        let sb = raw_b.get(off_b..off_b + sz).ok_or(VmTrap::Unreachable)?;
        if lay.is_pod_bitwise_eq() {
            return Ok(sa == sb);
        }
        match &lay.kind {
            LayoutKind::Unit => Ok(true),
            LayoutKind::Bool | LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
                Ok(sa == sb)
            }
            LayoutKind::Str => {
                let s1 = strs_a
                    .iter()
                    .find(|(o, _)| *o == off_a)
                    .map(|(_, s)| s.as_ref())
                    .unwrap_or("");
                let s2 = strs_b
                    .iter()
                    .find(|(o, _)| *o == off_b)
                    .map(|(_, s)| s.as_ref())
                    .unwrap_or("");
                *work_count = work_count.saturating_add(s1.len().min(s2.len()));
                Ok(s1 == s2)
            }
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let h1 = hh_a
                    .iter()
                    .find(|(o, _)| *o == off_a)
                    .map(|(_, h)| *h)
                    .ok_or(VmTrap::Unreachable)?;
                let h2 = hh_b
                    .iter()
                    .find(|(o, _)| *o == off_b)
                    .map(|(_, h)| *h)
                    .ok_or(VmTrap::Unreachable)?;
                self.hot_eq(layouts, h1, h2, depth + 1, work_count)
            }
            LayoutKind::FixedStr { cap } => {
                let la = read_u64_le(&sa[0..8]) as usize;
                let lb = read_u64_le(&sb[0..8]) as usize;
                if la > *cap as usize || lb > *cap as usize {
                    return Err(VmTrap::Unreachable);
                }
                Ok(la == lb && sa[8..8 + la] == sb[8..8 + lb])
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                for f in fields {
                    if !self.agg_bytes_eq_at(
                        layouts,
                        f.layout_id,
                        raw_a,
                        strs_a,
                        hh_a,
                        raw_b,
                        strs_b,
                        hh_b,
                        off_a + f.offset as usize,
                        off_b + f.offset as usize,
                        depth + 1,
                        work_count,
                    )? {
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
                    if !self.agg_bytes_eq_at(
                        layouts,
                        *elem_layout,
                        raw_a,
                        strs_a,
                        hh_a,
                        raw_b,
                        strs_b,
                        hh_b,
                        off_a + i * st,
                        off_b + i * st,
                        depth + 1,
                        work_count,
                    )? {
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
                let ha = read_u64_le(&sa[0..8]) as usize;
                let la = read_u64_le(&sa[8..16]) as usize;
                let hb = read_u64_le(&sb[0..8]) as usize;
                let lb = read_u64_le(&sb[8..16]) as usize;
                if la != lb || ha >= cap_u || hb >= cap_u || la > cap_u {
                    return Ok(false);
                }
                let st = *stride as usize;
                let so = *slots_off as usize;
                for k in 0..la {
                    let s1 = (ha + k) % cap_u;
                    let s2 = (hb + k) % cap_u;
                    if !self.agg_bytes_eq_at(
                        layouts,
                        *elem_layout,
                        raw_a,
                        strs_a,
                        hh_a,
                        raw_b,
                        strs_b,
                        hh_b,
                        off_a + so + s1 * st,
                        off_b + so + s2 * st,
                        depth + 1,
                        work_count,
                    )? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if sa[0] != sb[0] {
                    return Ok(false);
                }
                if sa[0] == 0 {
                    return Ok(true);
                }
                self.agg_bytes_eq_at(
                    layouts,
                    *some_layout,
                    raw_a,
                    strs_a,
                    hh_a,
                    raw_b,
                    strs_b,
                    hh_b,
                    off_a + *payload_off as usize,
                    off_b + *payload_off as usize,
                    depth + 1,
                    work_count,
                )
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                if sa[0] != sb[0] {
                    return Ok(false);
                }
                let inner = if sa[0] == 0 { *ok_layout } else { *err_layout };
                self.agg_bytes_eq_at(
                    layouts,
                    inner,
                    raw_a,
                    strs_a,
                    hh_a,
                    raw_b,
                    strs_b,
                    hh_b,
                    off_a + *payload_off as usize,
                    off_b + *payload_off as usize,
                    depth + 1,
                    work_count,
                )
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
                let ta = match *tag_bytes {
                    0 => 0usize,
                    1 => sa[0] as usize,
                    2 => u16::from_le_bytes([sa[0], sa[1]]) as usize,
                    _ => return Err(VmTrap::Unreachable),
                };
                let tb = match *tag_bytes {
                    0 => 0usize,
                    1 => sb[0] as usize,
                    2 => u16::from_le_bytes([sb[0], sb[1]]) as usize,
                    _ => return Err(VmTrap::Unreachable),
                };
                if ta != tb {
                    return Ok(false);
                }
                let var = variants.get(ta).ok_or(VmTrap::Unreachable)?;
                let po = *payload_off as usize;
                for f in &var.fields {
                    if !self.agg_bytes_eq_at(
                        layouts,
                        f.layout_id,
                        raw_a,
                        strs_a,
                        hh_a,
                        raw_b,
                        strs_b,
                        hh_b,
                        off_a + po + f.offset as usize,
                        off_b + po + f.offset as usize,
                        depth + 1,
                        work_count,
                    )? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            LayoutKind::StateMachineError { str_layout } => {
                if sa[0] != sb[0] {
                    return Ok(false);
                }
                if !self.agg_bytes_eq_at(
                    layouts,
                    *str_layout,
                    raw_a,
                    strs_a,
                    hh_a,
                    raw_b,
                    strs_b,
                    hh_b,
                    off_a + 8,
                    off_b + 8,
                    depth + 1,
                    work_count,
                )? {
                    return Ok(false);
                }
                if sa[0] == 1 {
                    return Ok(true);
                }
                self.agg_bytes_eq_at(
                    layouts,
                    *str_layout,
                    raw_a,
                    strs_a,
                    hh_a,
                    raw_b,
                    strs_b,
                    hh_b,
                    off_a + 16,
                    off_b + 16,
                    depth + 1,
                    work_count,
                )
            }
        }
    }

    /// 供 `derive_codec::format_layout_debug_*` 格式化 `HotHandle` 对象（深度 `<= 64` 且受单串上限约束）。
    pub fn format_handle_debug(
        &self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        handle: u64,
        out: &mut String,
        depth: usize,
        display_mode: bool,
    ) -> Result<(), String> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err("format nesting depth exceeded".to_string());
        }
        let idx = self
            .validate_handle(handle, Some(lid))
            .map_err(|t| format!("invalid HotHandle: {t:?}"))?;
        let obj = self
            .get_obj(idx)
            .map_err(|_| "missing HotObj".to_string())?;
        match &obj.kind {
            HotObjKind::StrBuf(s) => {
                if display_mode {
                    if out.len().saturating_add(s.len()) > MAX_SINGLE_STR_BYTES {
                        return Err("formatted string exceeds size limit".to_string());
                    }
                    out.push_str(s);
                } else {
                    out.push_str("StrBuf(");
                    write_debug_str_bounded(s, out)?;
                    out.push(')');
                }
            }
            HotObjKind::List(items) => {
                let elem_lid = match layouts.get(lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::HotList { elem_layout }) => *elem_layout,
                    _ => return Err("not a HotList layout".to_string()),
                };
                out.push_str("List([");
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.format_hot_val_debug(layouts, elem_lid, v, out, depth + 1)?;
                    if out.len() > MAX_SINGLE_STR_BYTES {
                        return Err("formatted string exceeds size limit".to_string());
                    }
                }
                out.push_str("])");
            }
            HotObjKind::Map(m) => {
                let (key_lid, val_lid) = match layouts.get(lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::HotMap {
                        key_layout,
                        val_layout,
                    }) => (*key_layout, *val_layout),
                    _ => return Err("not a HotMap layout".to_string()),
                };
                out.push_str("Map({");
                let mut first = true;
                for (k, v) in m.entries.iter().flatten() {
                    if !first {
                        out.push_str(", ");
                    }
                    first = false;
                    format_hot_key_debug(layouts, key_lid, k, out, depth + 1)?;
                    out.push_str(": ");
                    self.format_hot_val_debug(layouts, val_lid, v, out, depth + 1)?;
                    if out.len() > MAX_SINGLE_STR_BYTES {
                        return Err("formatted string exceeds size limit".to_string());
                    }
                }
                out.push_str("})");
            }
            HotObjKind::Set(s) => {
                let elem_lid = match layouts.get(lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::HotSet { elem_layout }) => *elem_layout,
                    _ => return Err("not a HotSet layout".to_string()),
                };
                out.push_str("Set({");
                let mut first = true;
                for (_, v) in s.entries.iter().flatten() {
                    if !first {
                        out.push_str(", ");
                    }
                    first = false;
                    self.format_hot_val_debug(layouts, elem_lid, v, out, depth + 1)?;
                    if out.len() > MAX_SINGLE_STR_BYTES {
                        return Err("formatted string exceeds size limit".to_string());
                    }
                }
                out.push_str("})");
            }
            HotObjKind::Json(node) => {
                if !display_mode {
                    out.push_str("Json(");
                }
                stringify_hot_json(node, out, MAX_SINGLE_STR_BYTES)?;
                if !display_mode {
                    out.push(')');
                }
            }
        }
        if out.len() > MAX_SINGLE_STR_BYTES {
            return Err("formatted string exceeds size limit".to_string());
        }
        Ok(())
    }

    fn format_hot_val_debug(
        &self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        val: &HotVal,
        out: &mut String,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err("format nesting depth exceeded".to_string());
        }
        match val {
            HotVal::Unit => out.push_str("()"),
            HotVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            HotVal::Scalar(v) => {
                let lay = layouts.get(lid as usize).ok_or("invalid layout")?;
                match lay.kind {
                    LayoutKind::Int(w) => match w {
                        IntWidth::I8 => {
                            let _ = write!(out, "{}", *v as i8);
                        }
                        IntWidth::I16 => {
                            let _ = write!(out, "{}", *v as i16);
                        }
                        IntWidth::I32 => {
                            let _ = write!(out, "{}", *v as i32);
                        }
                        IntWidth::I64 => {
                            let _ = write!(out, "{}", *v as i64);
                        }
                        IntWidth::U8 => {
                            let _ = write!(out, "{}", *v as u8);
                        }
                        IntWidth::U16 => {
                            let _ = write!(out, "{}", *v as u16);
                        }
                        IntWidth::U32 => {
                            let _ = write!(out, "{}", *v as u32);
                        }
                        IntWidth::U64 => {
                            let _ = write!(out, "{v}");
                        }
                        IntWidth::I128 => {}
                    },
                    LayoutKind::Fixed { scale, .. } => {
                        format_fixed_decimal_str(*v as i64, scale, out);
                    }
                    LayoutKind::Bps => {
                        let _ = write!(out, "{}_bps", *v as i64);
                    }
                    _ => {
                        let _ = write!(out, "{v}");
                    }
                }
            }
            HotVal::I128(v) => {
                let _ = write!(out, "{v}");
            }
            HotVal::Str(s) => write_debug_str_bounded(s, out)?,
            HotVal::HotHandle(h) => {
                self.format_handle_debug(layouts, lid, *h, out, depth + 1, false)?;
            }
            HotVal::AggBytes {
                raw,
                strs,
                hot_handles,
            } => {
                self.format_agg_bytes_debug(layouts, lid, raw, strs, hot_handles, 0, out, depth + 1)?;
            }
        }
        if out.len() > MAX_SINGLE_STR_BYTES {
            return Err("formatted string exceeds size limit".to_string());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn format_agg_bytes_debug(
        &self,
        layouts: &[TypeLayout],
        lid: LayoutId,
        raw: &[u8],
        strs: &[(usize, Box<str>)],
        hh: &[(usize, u64)],
        off: usize,
        out: &mut String,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_HOT_JSON_DEPTH as usize {
            return Err("format nesting depth exceeded".to_string());
        }
        let lay = layouts.get(lid as usize).ok_or("invalid layout")?;
        let sz = lay.size as usize;
        let slice = raw.get(off..off + sz).ok_or("AggBytes truncated")?;
        match &lay.kind {
            LayoutKind::Unit => out.push_str("()"),
            LayoutKind::Bool => out.push_str(if slice[0] != 0 { "true" } else { "false" }),
            LayoutKind::Int(w) => {
                let v = read_scalar_i128(&lay.kind, slice).ok_or("int truncated")?;
                let _ = w;
                let _ = write!(out, "{v}");
            }
            LayoutKind::Fixed { scale, .. } => {
                let v = i64::from_le_bytes(slice[0..8].try_into().unwrap());
                format_fixed_decimal_str(v, *scale, out);
            }
            LayoutKind::Bps => {
                let v = i64::from_le_bytes(slice[0..8].try_into().unwrap());
                let _ = write!(out, "{v}_bps");
            }
            LayoutKind::Str => {
                let s = strs
                    .iter()
                    .find(|(o, _)| *o == off)
                    .map(|(_, s)| s.as_ref())
                    .unwrap_or("");
                write_debug_str_bounded(s, out)?;
            }
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let h = hh
                    .iter()
                    .find(|(o, _)| *o == off)
                    .map(|(_, h)| *h)
                    .ok_or("missing HotHandle in AggBytes")?;
                self.format_handle_debug(layouts, lid, h, out, depth + 1, false)?;
            }
            LayoutKind::FixedStr { cap } => {
                let len = read_u64_le(&slice[0..8]) as usize;
                if len > *cap as usize || 8 + len > sz {
                    return Err("FixedStr out of bounds".to_string());
                }
                let s = std::str::from_utf8(&slice[8..8 + len]).map_err(|_| "bad utf8")?;
                write_debug_str_bounded(s, out)?;
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                let name = lay.canonical_name.rsplit("::").next().unwrap_or(&lay.canonical_name);
                out.push_str(name);
                if fields.is_empty() {
                    out.push_str(" {}");
                } else {
                    out.push_str(" { ");
                    for (i, f) in fields.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(&f.name);
                        out.push_str(": ");
                        self.format_agg_bytes_debug(
                            layouts,
                            f.layout_id,
                            raw,
                            strs,
                            hh,
                            off + f.offset as usize,
                            out,
                            depth + 1,
                        )?;
                    }
                    out.push_str(" }");
                }
            }
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            } => {
                out.push('[');
                for i in 0..(*cap as usize) {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.format_agg_bytes_debug(
                        layouts,
                        *elem_layout,
                        raw,
                        strs,
                        hh,
                        off + i * (*stride as usize),
                        out,
                        depth + 1,
                    )?;
                }
                out.push(']');
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if slice[0] == 0 {
                    out.push_str("Option::None");
                } else {
                    out.push_str("Option::Some(");
                    self.format_agg_bytes_debug(
                        layouts,
                        *some_layout,
                        raw,
                        strs,
                        hh,
                        off + *payload_off as usize,
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                }
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                if slice[0] == 0 {
                    out.push_str("Result::Ok(");
                    self.format_agg_bytes_debug(
                        layouts,
                        *ok_layout,
                        raw,
                        strs,
                        hh,
                        off + *payload_off as usize,
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                } else {
                    out.push_str("Result::Err(");
                    self.format_agg_bytes_debug(
                        layouts,
                        *err_layout,
                        raw,
                        strs,
                        hh,
                        off + *payload_off as usize,
                        out,
                        depth + 1,
                    )?;
                    out.push(')');
                }
            }
            LayoutKind::Enum {
                tag_bytes,
                payload_off,
                variants,
            } => {
                let tag = match *tag_bytes {
                    0 => 0usize,
                    1 => slice[0] as usize,
                    2 => u16::from_le_bytes([slice[0], slice[1]]) as usize,
                    _ => return Err("bad tag_bytes".to_string()),
                };
                let var = variants.get(tag).ok_or("bad enum tag")?;
                let name = lay.canonical_name.rsplit("::").next().unwrap_or(&lay.canonical_name);
                let _ = write!(out, "{name}::{}", var.name);
                let pbase = off + *payload_off as usize;
                if !var.fields.is_empty() {
                    if var.fields[0].name == "0" {
                        out.push('(');
                        for (i, f) in var.fields.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            self.format_agg_bytes_debug(
                                layouts,
                                f.layout_id,
                                raw,
                                strs,
                                hh,
                                pbase + f.offset as usize,
                                out,
                                depth + 1,
                            )?;
                        }
                        out.push(')');
                    } else {
                        out.push_str(" { ");
                        for (i, f) in var.fields.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            out.push_str(&f.name);
                            out.push_str(": ");
                            self.format_agg_bytes_debug(
                                layouts,
                                f.layout_id,
                                raw,
                                strs,
                                hh,
                                pbase + f.offset as usize,
                                out,
                                depth + 1,
                            )?;
                        }
                        out.push_str(" }");
                    }
                }
            }
            _ => out.push_str("<hot-agg>"),
        }
        Ok(())
    }
}

// ==================== HotVal / HotKey 编解码辅助 ====================

#[inline]
fn collect_hot_val_handles(v: &HotVal, out: &mut Vec<u64>) {
    match v {
        HotVal::HotHandle(h) => out.push(*h),
        HotVal::AggBytes { hot_handles, .. } => {
            for &(_, h) in hot_handles.iter() {
                out.push(h);
            }
        }
        _ => {}
    }
}

fn read_scalar_i128(kind: &LayoutKind, mem: &[u8]) -> Option<i128> {
    match kind {
        LayoutKind::Int(IntWidth::I8) => Some(i8::from_le_bytes([*mem.first()?]) as i128),
        LayoutKind::Int(IntWidth::I16) => {
            Some(i16::from_le_bytes(mem.get(0..2)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I32) => {
            Some(i32::from_le_bytes(mem.get(0..4)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I64) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Some(i64::from_le_bytes(mem.get(0..8)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::I128) => {
            Some(i128::from_le_bytes(mem.get(0..16)?.try_into().ok()?))
        }
        LayoutKind::Int(IntWidth::U8) => Some(*mem.first()? as i128),
        LayoutKind::Int(IntWidth::U16) => {
            Some(u16::from_le_bytes(mem.get(0..2)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::U32) => {
            Some(u32::from_le_bytes(mem.get(0..4)?.try_into().ok()?) as i128)
        }
        LayoutKind::Int(IntWidth::U64) => {
            Some(u64::from_le_bytes(mem.get(0..8)?.try_into().ok()?) as i128)
        }
        _ => None,
    }
}

fn format_fixed_decimal_str(raw: i64, scale: u8, out: &mut String) {
    let neg = raw < 0;
    let mag = (raw as i128).unsigned_abs();
    if neg {
        out.push('-');
    }
    if scale == 0 {
        let _ = write!(out, "{mag}");
        return;
    }
    let factor = 10_u128.pow(scale as u32);
    let whole = mag / factor;
    let frac = mag % factor;
    let width = scale as usize;
    let _ = write!(out, "{whole}.{frac:0width$}");
}

fn write_debug_str_bounded(s: &str, out: &mut String) -> Result<(), String> {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{{{:04x}}}", c as u32);
            }
            c => out.push(c),
        }
        if out.len() > MAX_SINGLE_STR_BYTES {
            return Err("formatted string exceeds size limit".to_string());
        }
    }
    out.push('"');
    Ok(())
}

fn format_hot_key_debug(
    layouts: &[TypeLayout],
    lid: LayoutId,
    key: &HotKey,
    out: &mut String,
    depth: usize,
) -> Result<(), String> {
    let mut pos = 0usize;
    format_hot_key_bytes_at(layouts, lid, &key.0, &mut pos, out, depth)
}

fn format_hot_key_bytes_at(
    layouts: &[TypeLayout],
    lid: LayoutId,
    buf: &[u8],
    pos: &mut usize,
    out: &mut String,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err("format nesting depth exceeded".to_string());
    }
    let lay = layouts.get(lid as usize).ok_or("invalid key layout")?;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = pos.checked_add(n).ok_or("key offset overflow")?;
        let s = buf.get(*pos..end).ok_or("truncated HotKey")?;
        *pos = end;
        Ok(s)
    };
    match &lay.kind {
        LayoutKind::Unit => out.push_str("()"),
        LayoutKind::Bool => {
            let b = take(pos, 1)?[0];
            out.push_str(if b != 0 { "true" } else { "false" });
        }
        LayoutKind::Int(w) => {
            let sz = w.byte_size();
            let s = take(pos, sz)?;
            let v = read_scalar_i128(&lay.kind, s).ok_or("int key truncated")?;
            let _ = write!(out, "{v}");
        }
        LayoutKind::Fixed { scale, .. } => {
            let v = i64::from_le_bytes(take(pos, 8)?.try_into().unwrap());
            format_fixed_decimal_str(v, *scale, out);
        }
        LayoutKind::Bps => {
            let v = i64::from_le_bytes(take(pos, 8)?.try_into().unwrap());
            let _ = write!(out, "{v}_bps");
        }
        LayoutKind::Str | LayoutKind::FixedStr { .. } => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let raw = take(pos, len)?;
            let s = std::str::from_utf8(raw).map_err(|_| "bad utf8 key")?;
            write_debug_str_bounded(s, out)?;
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            let name = lay.canonical_name.rsplit("::").next().unwrap_or(&lay.canonical_name);
            out.push_str(name);
            out.push_str(" { ");
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&f.name);
                out.push_str(": ");
                format_hot_key_bytes_at(layouts, f.layout_id, buf, pos, out, depth + 1)?;
            }
            out.push_str(" }");
        }
        LayoutKind::Option { some_layout, .. } => {
            let tag = take(pos, 1)?[0];
            if tag == 0 {
                out.push_str("Option::None");
            } else {
                out.push_str("Option::Some(");
                format_hot_key_bytes_at(layouts, *some_layout, buf, pos, out, depth + 1)?;
                out.push(')');
            }
        }
        LayoutKind::Result {
            ok_layout,
            err_layout,
            ..
        } => {
            let tag = take(pos, 1)?[0];
            if tag == 0 {
                out.push_str("Result::Ok(");
                format_hot_key_bytes_at(layouts, *ok_layout, buf, pos, out, depth + 1)?;
                out.push(')');
            } else {
                out.push_str("Result::Err(");
                format_hot_key_bytes_at(layouts, *err_layout, buf, pos, out, depth + 1)?;
                out.push(')');
            }
        }
        LayoutKind::Enum { variants, .. } => {
            let tag = u16::from_le_bytes(take(pos, 2)?.try_into().unwrap()) as usize;
            let var = variants.get(tag).ok_or("bad enum key tag")?;
            let name = lay.canonical_name.rsplit("::").next().unwrap_or(&lay.canonical_name);
            let _ = write!(out, "{name}::{}", var.name);
            if !var.fields.is_empty() {
                out.push('(');
                for (i, f) in var.fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_hot_key_bytes_at(layouts, f.layout_id, buf, pos, out, depth + 1)?;
                }
                out.push(')');
            }
        }
        LayoutKind::Array {
            elem_layout, cap, ..
        } => {
            out.push('[');
            for i in 0..(*cap as usize) {
                if i > 0 {
                    out.push_str(", ");
                }
                format_hot_key_bytes_at(layouts, *elem_layout, buf, pos, out, depth + 1)?;
            }
            out.push(']');
        }
        LayoutKind::RingBuf { elem_layout, .. } => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            out.push('[');
            for i in 0..len {
                if i > 0 {
                    out.push_str(", ");
                }
                format_hot_key_bytes_at(layouts, *elem_layout, buf, pos, out, depth + 1)?;
            }
            out.push(']');
        }
        _ => out.push_str("<key>"),
    }
    Ok(())
}

/// 从内存/寄存器提取 `HotVal`（将 `Str` 深拷贝为自持 `Box<str>`，绝不驻留瞬态串下标）。
pub(crate) fn extract_hot_val_from_reg_or_mem(
    layouts: &[TypeLayout],
    strings: &[String],
    cold_mem: &[u8],
    stack_mem: &[u8],
    lid: LayoutId,
    arg_lo: u64,
    arg_hi: u64,
) -> Result<HotVal, VmTrap> {
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    match &lay.kind {
        LayoutKind::Unit => Ok(HotVal::Unit),
        LayoutKind::Bool => Ok(HotVal::Bool(arg_lo != 0)),
        LayoutKind::Int(IntWidth::I128) => Ok(HotVal::I128(combine_i128(arg_lo, arg_hi))),
        LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            Ok(HotVal::Scalar(arg_lo))
        }
        LayoutKind::Str => {
            let s = strings.get(arg_lo as usize).ok_or(VmTrap::Unreachable)?;
            Ok(HotVal::Str(s.as_str().into()))
        }
        LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => Ok(HotVal::HotHandle(arg_lo)),
        _ => {
            let (region, off) = crate::vm::decode_ptr(arg_lo)?;
            let sz = lay.size as usize;
            let end = off.checked_add(sz).ok_or(VmTrap::Unreachable)?;
            let slice = if region == crate::abi::REGION_STACK {
                stack_mem.get(off..end).ok_or(VmTrap::Unreachable)?
            } else if region == crate::abi::REGION_COLD {
                cold_mem.get(off..end).ok_or(VmTrap::Unreachable)?
            } else {
                return Err(VmTrap::Unreachable);
            };
            let mut raw = slice.to_vec().into_boxed_slice();
            let mut strs = Vec::new();
            let mut hot_handles = Vec::new();
            collect_agg_refs(layouts, strings, lid, &mut raw, 0, &mut strs, &mut hot_handles, 0)?;
            Ok(HotVal::AggBytes {
                raw,
                strs: strs.into_boxed_slice(),
                hot_handles: hot_handles.into_boxed_slice(),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_agg_refs(
    layouts: &[TypeLayout],
    strings: &[String],
    lid: LayoutId,
    raw: &mut [u8],
    base: usize,
    strs: &mut Vec<(usize, Box<str>)>,
    hot_handles: &mut Vec<(usize, u64)>,
    depth: usize,
) -> Result<(), VmTrap> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err(VmTrap::HostError("HotVal agg depth exceeded".to_string()));
    }
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    if !lay.contains_str() && !lay.contains_hot_handle() {
        return Ok(());
    }
    let sz = lay.size as usize;
    if base.checked_add(sz).is_none_or(|e| e > raw.len()) {
        return Err(VmTrap::Unreachable);
    }
    match &lay.kind {
        LayoutKind::Str => {
            let h = read_u64_le(&raw[base..base + 8]) as usize;
            let s = strings.get(h).ok_or(VmTrap::Unreachable)?;
            strs.push((base, s.as_str().into()));
            raw[base..base + 8].fill(0);
            Ok(())
        }
        LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => {
            let h = read_u64_le(&raw[base..base + 8]);
            hot_handles.push((base, h));
            raw[base..base + 8].fill(0);
            Ok(())
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            for f in fields {
                collect_agg_refs(
                    layouts,
                    strings,
                    f.layout_id,
                    raw,
                    base + f.offset as usize,
                    strs,
                    hot_handles,
                    depth + 1,
                )?;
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
                collect_agg_refs(
                    layouts,
                    strings,
                    *elem_layout,
                    raw,
                    base + i * st,
                    strs,
                    hot_handles,
                    depth + 1,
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
            if cap_u == 0 || sz < 16 {
                return Err(VmTrap::Unreachable);
            }
            let head = read_u64_le(&raw[base..base + 8]) as usize;
            let len = read_u64_le(&raw[base + 8..base + 16]) as usize;
            if head >= cap_u || len > cap_u {
                return Err(VmTrap::Unreachable);
            }
            let st = *stride as usize;
            let so = *slots_off as usize;
            for k in 0..len {
                let slot = (head + k) % cap_u;
                collect_agg_refs(
                    layouts,
                    strings,
                    *elem_layout,
                    raw,
                    base + so + slot * st,
                    strs,
                    hot_handles,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            if raw[base] == 1 {
                collect_agg_refs(
                    layouts,
                    strings,
                    *some_layout,
                    raw,
                    base + *payload_off as usize,
                    strs,
                    hot_handles,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => match raw[base] {
            0 => collect_agg_refs(
                layouts,
                strings,
                *ok_layout,
                raw,
                base + *payload_off as usize,
                strs,
                hot_handles,
                depth + 1,
            ),
            1 => collect_agg_refs(
                layouts,
                strings,
                *err_layout,
                raw,
                base + *payload_off as usize,
                strs,
                hot_handles,
                depth + 1,
            ),
            _ => Err(VmTrap::Unreachable),
        },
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
                1 => raw[base] as usize,
                2 => u16::from_le_bytes([raw[base], raw[base + 1]]) as usize,
                _ => return Err(VmTrap::Unreachable),
            };
            let var = variants.get(tag).ok_or(VmTrap::Unreachable)?;
            let po = base + *payload_off as usize;
            for f in &var.fields {
                collect_agg_refs(
                    layouts,
                    strings,
                    f.layout_id,
                    raw,
                    po + f.offset as usize,
                    strs,
                    hot_handles,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::StateMachineError { str_layout } => {
            let tag = raw[base];
            collect_agg_refs(
                layouts,
                strings,
                *str_layout,
                raw,
                base + 8,
                strs,
                hot_handles,
                depth + 1,
            )?;
            if tag == 0 || tag == 2 {
                collect_agg_refs(
                    layouts,
                    strings,
                    *str_layout,
                    raw,
                    base + 16,
                    strs,
                    hot_handles,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// 将 `HotVal` 还原并写回目标切片，同时驻留动态 `Str`。
pub(crate) fn write_hot_val_to_slice<F>(
    layouts: &[TypeLayout],
    lid: LayoutId,
    val: &HotVal,
    dst: &mut [u8],
    mut intern_str: F,
) -> Result<(), VmTrap>
where
    F: FnMut(String) -> Result<u64, VmTrap>,
{
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    let sz = lay.size as usize;
    if dst.len() < sz {
        return Err(VmTrap::Unreachable);
    }
    match (&lay.kind, val) {
        (LayoutKind::Unit, HotVal::Unit) => Ok(()),
        (LayoutKind::Bool, HotVal::Bool(b)) => {
            dst[0] = u8::from(*b);
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I8 | IntWidth::U8), HotVal::Scalar(v)) => {
            dst[0] = *v as u8;
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I16 | IntWidth::U16), HotVal::Scalar(v)) => {
            dst[0..2].copy_from_slice(&(*v as u16).to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I32 | IntWidth::U32), HotVal::Scalar(v)) => {
            dst[0..4].copy_from_slice(&(*v as u32).to_le_bytes());
            Ok(())
        }
        (
            LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps,
            HotVal::Scalar(v),
        ) => {
            dst[0..8].copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I128), HotVal::I128(v)) => {
            let (lo, hi) = split_i128(*v);
            dst[0..8].copy_from_slice(&lo.to_le_bytes());
            dst[8..16].copy_from_slice(&hi.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Str, HotVal::Str(s)) => {
            let h = intern_str(s.to_string())?;
            dst[0..8].copy_from_slice(&h.to_le_bytes());
            Ok(())
        }
        (
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson,
            HotVal::HotHandle(h),
        ) => {
            dst[0..8].copy_from_slice(&h.to_le_bytes());
            Ok(())
        }
        (
            _,
            HotVal::AggBytes {
                raw,
                strs,
                hot_handles,
            },
        ) => {
            if raw.len() != sz {
                return Err(VmTrap::Unreachable);
            }
            dst[0..sz].copy_from_slice(raw);
            for (rel_off, s) in strs.iter() {
                if rel_off + 8 > sz {
                    return Err(VmTrap::Unreachable);
                }
                let h = intern_str(s.to_string())?;
                dst[*rel_off..*rel_off + 8].copy_from_slice(&h.to_le_bytes());
            }
            for &(rel_off, h) in hot_handles.iter() {
                if rel_off + 8 > sz {
                    return Err(VmTrap::Unreachable);
                }
                dst[rel_off..rel_off + 8].copy_from_slice(&h.to_le_bytes());
            }
            Ok(())
        }
        _ => Err(VmTrap::Unreachable),
    }
}

/// 从 `HotVal` 还原为 `HotKey` 并提取新键（或从寄存器/内存直接提取规范 `HotKey` 与 `HotVal`）。
pub(crate) fn extract_hot_key_and_val(
    layouts: &[TypeLayout],
    strings: &[String],
    cold_mem: &[u8],
    stack_mem: &[u8],
    lid: LayoutId,
    arg_lo: u64,
    arg_hi: u64,
) -> Result<(HotKey, HotVal), VmTrap> {
    let val = extract_hot_val_from_reg_or_mem(
        layouts,
        strings,
        cold_mem,
        stack_mem,
        lid,
        arg_lo,
        arg_hi,
    )?;
    let mut key_buf = Vec::new();
    encode_hot_key_from_val(layouts, lid, &val, &mut key_buf, 0)?;
    Ok((HotKey(key_buf.into_boxed_slice()), val))
}

fn encode_hot_key_from_val(
    layouts: &[TypeLayout],
    lid: LayoutId,
    val: &HotVal,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), VmTrap> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err(VmTrap::HostError("HotKey depth exceeded".to_string()));
    }
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    match (&lay.kind, val) {
        (LayoutKind::Unit, HotVal::Unit) => Ok(()),
        (LayoutKind::Bool, HotVal::Bool(b)) => {
            out.push(u8::from(*b));
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I8 | IntWidth::U8), HotVal::Scalar(v)) => {
            out.push(*v as u8);
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I16 | IntWidth::U16), HotVal::Scalar(v)) => {
            out.extend_from_slice(&(*v as u16).to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I32 | IntWidth::U32), HotVal::Scalar(v)) => {
            out.extend_from_slice(&(*v as u32).to_le_bytes());
            Ok(())
        }
        (
            LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps,
            HotVal::Scalar(v),
        ) => {
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Int(IntWidth::I128), HotVal::I128(v)) => {
            out.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
        (LayoutKind::Str, HotVal::Str(s)) => {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
            Ok(())
        }
        (_, HotVal::AggBytes { raw, strs, .. }) => {
            encode_hot_key_from_agg(layouts, lid, raw, strs, 0, out, depth)
        }
        _ => Err(VmTrap::Unreachable),
    }
}

fn encode_hot_key_from_agg(
    layouts: &[TypeLayout],
    lid: LayoutId,
    raw: &[u8],
    strs: &[(usize, Box<str>)],
    base: usize,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), VmTrap> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err(VmTrap::HostError("HotKey agg depth exceeded".to_string()));
    }
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    let sz = lay.size as usize;
    let slice = raw.get(base..base + sz).ok_or(VmTrap::Unreachable)?;
    match &lay.kind {
        LayoutKind::Unit => Ok(()),
        LayoutKind::Bool | LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            out.extend_from_slice(slice);
            Ok(())
        }
        LayoutKind::Str => {
            let s = strs
                .iter()
                .find(|(o, _)| *o == base)
                .map(|(_, s)| s.as_ref())
                .unwrap_or("");
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let len = read_u64_le(&slice[0..8]) as usize;
            if len > *cap as usize || 8 + len > sz {
                return Err(VmTrap::Unreachable);
            }
            out.extend_from_slice(&(len as u32).to_le_bytes());
            out.extend_from_slice(&slice[8..8 + len]);
            Ok(())
        }
        LayoutKind::Struct { fields } => {
            for f in fields {
                encode_hot_key_from_agg(
                    layouts,
                    f.layout_id,
                    raw,
                    strs,
                    base + f.offset as usize,
                    out,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            for i in 0..(*cap as usize) {
                encode_hot_key_from_agg(
                    layouts,
                    *elem_layout,
                    raw,
                    strs,
                    base + i * (*stride as usize),
                    out,
                    depth + 1,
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
            let head = read_u64_le(&slice[0..8]) as usize;
            let len = read_u64_le(&slice[8..16]) as usize;
            if cap_u == 0 || head >= cap_u || len > cap_u {
                return Err(VmTrap::Unreachable);
            }
            out.extend_from_slice(&(len as u32).to_le_bytes());
            for k in 0..len {
                let slot = (head + k) % cap_u;
                encode_hot_key_from_agg(
                    layouts,
                    *elem_layout,
                    raw,
                    strs,
                    base + (*slots_off as usize) + slot * (*stride as usize),
                    out,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = slice[0];
            out.push(tag);
            if tag == 1 {
                encode_hot_key_from_agg(
                    layouts,
                    *some_layout,
                    raw,
                    strs,
                    base + *payload_off as usize,
                    out,
                    depth + 1,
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
            out.push(tag);
            let inner = if tag == 0 { *ok_layout } else { *err_layout };
            encode_hot_key_from_agg(
                layouts,
                inner,
                raw,
                strs,
                base + *payload_off as usize,
                out,
                depth + 1,
            )
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            let tag = match *tag_bytes {
                0 => 0u16,
                1 => slice[0] as u16,
                2 => u16::from_le_bytes([slice[0], slice[1]]),
                _ => return Err(VmTrap::Unreachable),
            };
            let var = variants.get(tag as usize).ok_or(VmTrap::Unreachable)?;
            out.extend_from_slice(&tag.to_le_bytes());
            let po = base + *payload_off as usize;
            for f in &var.fields {
                encode_hot_key_from_agg(
                    layouts,
                    f.layout_id,
                    raw,
                    strs,
                    po + f.offset as usize,
                    out,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ => Err(VmTrap::Unreachable),
    }
}

/// 从规范 `HotKey` 解码还原出元素 `HotVal`（用于 `Map::keys` 等仅需从键还原列表的场景）。
pub(crate) fn decode_hot_val_from_key(
    layouts: &[TypeLayout],
    lid: LayoutId,
    key: &HotKey,
) -> Result<HotVal, VmTrap> {
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    match &lay.kind {
        LayoutKind::Unit => Ok(HotVal::Unit),
        LayoutKind::Bool => Ok(HotVal::Bool(key.0.first().copied().ok_or(VmTrap::Unreachable)? != 0)),
        LayoutKind::Int(w) => {
            let v = read_scalar_i128(&lay.kind, &key.0).ok_or(VmTrap::Unreachable)?;
            if *w == IntWidth::I128 {
                Ok(HotVal::I128(v))
            } else {
                Ok(HotVal::Scalar(v as i64 as u64))
            }
        }
        LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            let v = read_scalar_i128(&lay.kind, &key.0).ok_or(VmTrap::Unreachable)?;
            Ok(HotVal::Scalar(v as i64 as u64))
        }
        LayoutKind::Str => {
            let len = u32::from_le_bytes(key.0.get(0..4).ok_or(VmTrap::Unreachable)?.try_into().unwrap())
                as usize;
            let s = std::str::from_utf8(key.0.get(4..4 + len).ok_or(VmTrap::Unreachable)?)
                .map_err(|_| VmTrap::Unreachable)?;
            Ok(HotVal::Str(s.into()))
        }
        _ => {
            let mut raw = vec![0u8; lay.size as usize].into_boxed_slice();
            let mut strs = Vec::new();
            let mut pos = 0usize;
            decode_key_into_agg(layouts, lid, &key.0, &mut pos, &mut raw, 0, &mut strs, 0)?;
            Ok(HotVal::AggBytes {
                raw,
                strs: strs.into_boxed_slice(),
                hot_handles: Box::default(),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_key_into_agg(
    layouts: &[TypeLayout],
    lid: LayoutId,
    kbytes: &[u8],
    pos: &mut usize,
    raw: &mut [u8],
    base: usize,
    strs: &mut Vec<(usize, Box<str>)>,
    depth: usize,
) -> Result<(), VmTrap> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err(VmTrap::HostError("HotKey decode depth exceeded".to_string()));
    }
    let lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], VmTrap> {
        let end = pos.checked_add(n).ok_or(VmTrap::Unreachable)?;
        let s = kbytes.get(*pos..end).ok_or(VmTrap::Unreachable)?;
        *pos = end;
        Ok(s)
    };
    match &lay.kind {
        LayoutKind::Unit => Ok(()),
        LayoutKind::Bool | LayoutKind::Int(_) | LayoutKind::Fixed { .. } | LayoutKind::Bps => {
            let sz = lay.size as usize;
            let s = take(pos, sz)?;
            raw[base..base + sz].copy_from_slice(s);
            Ok(())
        }
        LayoutKind::Str => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            let sb = take(pos, len)?;
            let s = std::str::from_utf8(sb).map_err(|_| VmTrap::Unreachable)?;
            strs.push((base, s.into()));
            Ok(())
        }
        LayoutKind::FixedStr { cap } => {
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            if len > *cap as usize {
                return Err(VmTrap::Unreachable);
            }
            let sb = take(pos, len)?;
            raw[base..base + 8].copy_from_slice(&(len as u64).to_le_bytes());
            raw[base + 8..base + 8 + len].copy_from_slice(sb);
            Ok(())
        }
        LayoutKind::Struct { fields } => {
            for f in fields {
                decode_key_into_agg(
                    layouts,
                    f.layout_id,
                    kbytes,
                    pos,
                    raw,
                    base + f.offset as usize,
                    strs,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            for i in 0..(*cap as usize) {
                decode_key_into_agg(
                    layouts,
                    *elem_layout,
                    kbytes,
                    pos,
                    raw,
                    base + i * (*stride as usize),
                    strs,
                    depth + 1,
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
            let len = u32::from_le_bytes(take(pos, 4)?.try_into().unwrap()) as usize;
            if len > *cap as usize {
                return Err(VmTrap::Unreachable);
            }
            raw[base..base + 8].copy_from_slice(&0u64.to_le_bytes());
            raw[base + 8..base + 16].copy_from_slice(&(len as u64).to_le_bytes());
            for i in 0..len {
                decode_key_into_agg(
                    layouts,
                    *elem_layout,
                    kbytes,
                    pos,
                    raw,
                    base + (*slots_off as usize) + i * (*stride as usize),
                    strs,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let tag = take(pos, 1)?[0];
            raw[base] = tag;
            if tag == 1 {
                decode_key_into_agg(
                    layouts,
                    *some_layout,
                    kbytes,
                    pos,
                    raw,
                    base + *payload_off as usize,
                    strs,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let tag = take(pos, 1)?[0];
            raw[base] = tag;
            let inner = if tag == 0 { *ok_layout } else { *err_layout };
            decode_key_into_agg(
                layouts,
                inner,
                kbytes,
                pos,
                raw,
                base + *payload_off as usize,
                strs,
                depth + 1,
            )
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            let tag = u16::from_le_bytes(take(pos, 2)?.try_into().unwrap()) as usize;
            let var = variants.get(tag).ok_or(VmTrap::Unreachable)?;
            match *tag_bytes {
                0 => {}
                1 => raw[base] = tag as u8,
                2 => raw[base..base + 2].copy_from_slice(&(tag as u16).to_le_bytes()),
                _ => return Err(VmTrap::Unreachable),
            }
            let po = base + *payload_off as usize;
            for f in &var.fields {
                decode_key_into_agg(
                    layouts,
                    f.layout_id,
                    kbytes,
                    pos,
                    raw,
                    po + f.offset as usize,
                    strs,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ => Err(VmTrap::Unreachable),
    }
}

/// 墓碑占比超过一半且槽数达到 16 时原地紧缩 `Map`，释放无效堆容量。
pub(crate) fn maybe_compact_map(m: &mut HotMapState) -> usize {
    if m.tombstones <= m.entries.len() / 2 || m.entries.len() < 16 {
        return 0;
    }
    let old_cap = m.entries.capacity();
    let mut compacted = Vec::with_capacity(m.live_len);
    m.index.clear();
    for entry in m.entries.drain(..).flatten() {
        let pos = compacted.len();
        m.index.insert(entry.0.clone(), pos);
        compacted.push(Some(entry));
    }
    m.entries = compacted;
    m.tombstones = 0;
    let new_cap = m.entries.capacity();
    old_cap.saturating_sub(new_cap).saturating_mul(16)
}

/// 墓碑占比超过一半且槽数达到 16 时原地紧缩 `Set`。
pub(crate) fn maybe_compact_set(s: &mut HotSetState) -> usize {
    if s.tombstones <= s.entries.len() / 2 || s.entries.len() < 16 {
        return 0;
    }
    let old_cap = s.entries.capacity();
    let mut compacted = Vec::with_capacity(s.live_len);
    s.index.clear();
    for entry in s.entries.drain(..).flatten() {
        let pos = compacted.len();
        s.index.insert(entry.0.clone(), pos);
        compacted.push(Some(entry));
    }
    s.entries = compacted;
    s.tombstones = 0;
    let new_cap = s.entries.capacity();
    old_cap.saturating_sub(new_cap).saturating_mul(16)
}

// ==================== RFC 8259 严格 `std::hot::Json` 解析与序列化 ====================

/// 校验并分类合法 RFC 8259 数字词素：精确 `i64`（不含 `-0`/`.`/`e`/`E`）记为 `Int(i64)`，其余合法词素（<= 128B）记为 `DecimalStr`。
pub fn parse_hot_json_decimal_lexeme(lexeme: &str) -> Result<HotJsonNode, String> {
    if lexeme.is_empty() || lexeme.len() > MAX_HOT_DECIMAL_LEXEME_BYTES {
        return Err(format!(
            "json number lexeme length {} outside 1..={MAX_HOT_DECIMAL_LEXEME_BYTES}",
            lexeme.len()
        ));
    }
    let b = lexeme.as_bytes();
    let mut pos = 0usize;
    if b.get(pos) == Some(&b'-') {
        pos += 1;
    }
    match b.get(pos).copied() {
        Some(b'0') => {
            pos += 1;
            if b.get(pos).is_some_and(u8::is_ascii_digit) {
                return Err("json leading zero not allowed".to_string());
            }
        }
        Some(b'1'..=b'9') => {
            pos += 1;
            while b.get(pos).is_some_and(u8::is_ascii_digit) {
                pos += 1;
            }
        }
        _ => return Err("json invalid number integer part".to_string()),
    }
    let mut has_frac_or_exp = false;
    if b.get(pos) == Some(&b'.') {
        has_frac_or_exp = true;
        pos += 1;
        if !b.get(pos).is_some_and(u8::is_ascii_digit) {
            return Err("json expected fraction digits after '.'".to_string());
        }
        while b.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
    }
    if matches!(b.get(pos).copied(), Some(b'e' | b'E')) {
        has_frac_or_exp = true;
        pos += 1;
        if matches!(b.get(pos).copied(), Some(b'+' | b'-')) {
            pos += 1;
        }
        if !b.get(pos).is_some_and(u8::is_ascii_digit) {
            return Err("json expected exponent digits".to_string());
        }
        while b.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
    }
    if pos != b.len() {
        return Err("json trailing characters in number lexeme".to_string());
    }
    if !has_frac_or_exp && lexeme != "-0" {
        if let Ok(n) = lexeme.parse::<i64>() {
            return Ok(HotJsonNode::Int(n));
        }
    }
    Ok(HotJsonNode::DecimalStr(lexeme.into()))
}

struct HotJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    budget_rem: usize,
}

impl<'a> HotJsonParser<'a> {
    fn new(input: &'a str, budget_rem: usize) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            budget_rem,
        }
    }

    fn charge(&mut self, bytes: usize) -> Result<(), HotJsonParseErr> {
        if bytes > self.budget_rem {
            return Err(HotJsonParseErr::Oom);
        }
        self.budget_rem -= bytes;
        Ok(())
    }

    fn refund(&mut self, bytes: usize) {
        self.budget_rem = self.budget_rem.saturating_add(bytes);
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn eat_byte(&mut self, exp: u8) -> Result<(), HotJsonParseErr> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == exp => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(HotJsonParseErr::Syntax(format!(
                "json expected '{}'",
                exp as char
            ))),
        }
    }

    fn eat_lit(&mut self, lit: &[u8]) -> Result<(), HotJsonParseErr> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(HotJsonParseErr::Syntax("json invalid literal".to_string()))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, HotJsonParseErr> {
        if self.pos + 4 > self.bytes.len() {
            return Err(HotJsonParseErr::Syntax("truncated \\uXXXX".to_string()));
        }
        let mut v = 0u16;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(HotJsonParseErr::Syntax("invalid hex in \\uXXXX".to_string())),
            };
            v = (v << 4) | d;
        }
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, HotJsonParseErr> {
        self.eat_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(HotJsonParseErr::Syntax(
                    "json unescaped control char in string".to_string(),
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| HotJsonParseErr::Syntax("unterminated escape".to_string()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(HotJsonParseErr::Syntax(
                                    "json lone high surrogate".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(HotJsonParseErr::Syntax(
                                    "json invalid low surrogate".to_string(),
                                ));
                            }
                            let cp = 0x10000
                                + (((code as u32) - 0xD800) << 10)
                                + ((low as u32) - 0xDC00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| HotJsonParseErr::Syntax("bad unicode".to_string()))?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(HotJsonParseErr::Syntax(
                                "json lone low surrogate".to_string(),
                            ));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| HotJsonParseErr::Syntax("bad unicode".to_string()))?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(HotJsonParseErr::Syntax(format!(
                            "json invalid escape '\\{}'",
                            esc as char
                        )))
                    }
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| HotJsonParseErr::Syntax("json invalid UTF-8".to_string()))?;
                let ch = s
                    .chars()
                    .next()
                    .ok_or_else(|| HotJsonParseErr::Syntax("json eof".to_string()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
            if out.len() > MAX_SINGLE_STR_BYTES {
                return Err(HotJsonParseErr::Syntax(
                    "json string exceeds single-string limit".to_string(),
                ));
            }
        }
        Err(HotJsonParseErr::Syntax("json unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<HotJsonNode, HotJsonParseErr> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                if self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    return Err(HotJsonParseErr::Syntax(
                        "json leading zero not allowed".to_string(),
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
            }
            _ => return Err(HotJsonParseErr::Syntax("json expected number".to_string())),
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(HotJsonParseErr::Syntax(
                    "json expected fraction digits".to_string(),
                ));
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos).copied(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos).copied(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                return Err(HotJsonParseErr::Syntax(
                    "json expected exponent digits".to_string(),
                ));
            }
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        let lexeme = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| HotJsonParseErr::Syntax("json invalid UTF-8".to_string()))?;
        let node = parse_hot_json_decimal_lexeme(lexeme).map_err(HotJsonParseErr::Syntax)?;
        self.charge(node.approx_bytes())?;
        Ok(node)
    }

    fn parse_value(&mut self, depth: usize) -> Result<HotJsonNode, HotJsonParseErr> {
        match self.peek() {
            Some(b'n') => {
                self.eat_lit(b"null")?;
                self.charge(16)?;
                Ok(HotJsonNode::Null)
            }
            Some(b't') => {
                self.eat_lit(b"true")?;
                self.charge(16)?;
                Ok(HotJsonNode::Bool(true))
            }
            Some(b'f') => {
                self.eat_lit(b"false")?;
                self.charge(16)?;
                Ok(HotJsonNode::Bool(false))
            }
            Some(b'"') => {
                let s = self.parse_string()?;
                let cost = 16usize.saturating_add(s.len());
                self.charge(cost)?;
                Ok(HotJsonNode::Str(s.into_boxed_str()))
            }
            Some(b'[') => {
                if depth >= MAX_HOT_JSON_DEPTH as usize {
                    return Err(HotJsonParseErr::Syntax(format!(
                        "json nesting depth exceeds {MAX_HOT_JSON_DEPTH}"
                    )));
                }
                self.eat_byte(b'[')?;
                self.charge(24)?;
                let mut items = Vec::new();
                if self.peek() != Some(b']') {
                    loop {
                        let v = self.parse_value(depth + 1)?;
                        items.push(v);
                        if self.peek() == Some(b',') {
                            self.eat_byte(b',')?;
                        } else {
                            break;
                        }
                    }
                }
                self.eat_byte(b']')?;
                let (height, bytes) = HotJsonNode::recompute_array_meta(&items);
                Ok(HotJsonNode::Array {
                    items,
                    height,
                    bytes,
                })
            }
            Some(b'{') => {
                if depth >= MAX_HOT_JSON_DEPTH as usize {
                    return Err(HotJsonParseErr::Syntax(format!(
                        "json nesting depth exceeds {MAX_HOT_JSON_DEPTH}"
                    )));
                }
                self.eat_byte(b'{')?;
                self.charge(24)?;
                let mut entries: Vec<(Box<str>, HotJsonNode)> = Vec::new();
                if self.peek() != Some(b'}') {
                    loop {
                        let k = self.parse_string()?;
                        self.eat_byte(b':')?;
                        let key_cost = 16usize.saturating_add(k.len());
                        self.charge(key_cost)?;
                        let v = self.parse_value(depth + 1)?;
                        // 重复键保留首次插入位置、后值覆盖前值并精确退还旧值与重复键配额
                        if let Some((_, slot_v)) = entries.iter_mut().find(|(ek, _)| ek.as_ref() == k) {
                            let old_b = slot_v.approx_bytes();
                            *slot_v = v;
                            self.refund(old_b.saturating_add(key_cost));
                        } else {
                            entries.push((k.into_boxed_str(), v));
                        }
                        if self.peek() == Some(b',') {
                            self.eat_byte(b',')?;
                        } else {
                            break;
                        }
                    }
                }
                self.eat_byte(b'}')?;
                let (height, bytes) = HotJsonNode::recompute_object_meta(&entries);
                Ok(HotJsonNode::Object {
                    entries,
                    height,
                    bytes,
                })
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(HotJsonParseErr::Syntax("json unexpected token".to_string())),
        }
    }
}

pub(crate) enum HotJsonParseErr {
    Syntax(String),
    Oom,
}

/// 解析严格 RFC 8259 JSON 为 `HotJsonNode`（受剩余字节配额与 64 层深度硬限保护）。
pub(crate) fn parse_hot_json(
    input: &str,
    budget_rem: usize,
) -> Result<(HotJsonNode, usize), HotJsonParseErr> {
    if input.len() > MAX_JSON_INPUT_BYTES {
        return Err(HotJsonParseErr::Syntax(format!(
            "json input len {} exceeds max {MAX_JSON_INPUT_BYTES}",
            input.len()
        )));
    }
    let mut p = HotJsonParser::new(input, budget_rem);
    let node = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(HotJsonParseErr::Syntax(
            "json trailing garbage after root value".to_string(),
        ));
    }
    let work = input.len();
    Ok((node, work))
}

/// 序列化 `HotJsonNode` 为紧凑 RFC 8259 JSON 字符串。
pub fn stringify_hot_json(
    node: &HotJsonNode,
    out: &mut String,
    max_bytes: usize,
) -> Result<(), String> {
    stringify_hot_json_inner(node, out, max_bytes, 0)
}

fn stringify_hot_json_inner(
    node: &HotJsonNode,
    out: &mut String,
    max_bytes: usize,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_HOT_JSON_DEPTH as usize {
        return Err("json stringify depth exceeded".to_string());
    }
    match node {
        HotJsonNode::Null => out.push_str("null"),
        HotJsonNode::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        HotJsonNode::Int(n) => {
            let _ = write!(out, "{n}");
        }
        HotJsonNode::DecimalStr(s) => out.push_str(s),
        HotJsonNode::Str(s) => write_json_str_escaped(s, out, max_bytes)?,
        HotJsonNode::Array { items, .. } => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                stringify_hot_json_inner(item, out, max_bytes, depth + 1)?;
            }
            out.push(']');
        }
        HotJsonNode::Object { entries, .. } => {
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_str_escaped(k, out, max_bytes)?;
                out.push(':');
                stringify_hot_json_inner(v, out, max_bytes, depth + 1)?;
            }
            out.push('}');
        }
    }
    if out.len() > max_bytes {
        return Err("json output exceeds size limit".to_string());
    }
    Ok(())
}

fn write_json_str_escaped(s: &str, out: &mut String, max_bytes: usize) -> Result<(), String> {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
        if out.len() > max_bytes {
            return Err("json output exceeds size limit".to_string());
        }
    }
    out.push('"');
    if out.len() > max_bytes {
        return Err("json output exceeds size limit".to_string());
    }
    Ok(())
}

fn hot_json_eq(a: &HotJsonNode, b: &HotJsonNode, work: &mut usize) -> bool {
    *work = work.saturating_add(1);
    match (a, b) {
        (HotJsonNode::Null, HotJsonNode::Null) => true,
        (HotJsonNode::Bool(x), HotJsonNode::Bool(y)) => x == y,
        (HotJsonNode::Int(x), HotJsonNode::Int(y)) => x == y,
        (HotJsonNode::DecimalStr(x), HotJsonNode::DecimalStr(y)) => x == y,
        (HotJsonNode::Str(x), HotJsonNode::Str(y)) => x == y,
        (HotJsonNode::Array { items: xa, .. }, HotJsonNode::Array { items: xb, .. }) => {
            xa.len() == xb.len()
                && xa
                    .iter()
                    .zip(xb.iter())
                    .all(|(ia, ib)| hot_json_eq(ia, ib, work))
        }
        (HotJsonNode::Object { entries: ea, .. }, HotJsonNode::Object { entries: eb, .. }) => {
            if ea.len() != eb.len() {
                return false;
            }
            for (ka, va) in ea {
                let Some((_, vb)) = eb.iter().find(|(kb, _)| kb == ka) else {
                    return false;
                };
                if !hot_json_eq(va, vb, work) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// 更新 `HotJsonNode::Object` 或 `Array` 元数据（供 `Push` / `SetField` / `RemoveField` 复用）。
pub(crate) fn update_json_container_meta(node: &mut HotJsonNode) {
    match node {
        HotJsonNode::Array {
            items,
            height,
            bytes,
        } => {
            let (h, b) = HotJsonNode::recompute_array_meta(items);
            *height = h;
            *bytes = b;
        }
        HotJsonNode::Object {
            entries,
            height,
            bytes,
        } => {
            let (h, b) = HotJsonNode::recompute_object_meta(entries);
            *height = h;
            *bytes = b;
        }
        _ => {}
    }
}
