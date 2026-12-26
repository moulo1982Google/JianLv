//! 简律 (Jian) Step 2A 确定性扁平 `repr(C)` 布局引擎、冷态 `Schema Hash` 与公开接口 `export_abi_hash`。
//!
//! 职责：
//! 1. 为全部 19 类语义类型计算平台无关、小端序、固定 `u64` 长度头的扁平 `repr(C)` 布局；
//! 2. 强制将每个 `StateMachine` 的唯一 `initial state` 置于 `variants[0]`，确保零值与初态语义严格统一；
//! 3. 精确推导 `POD_BITWISE_EQ` / `CONTAINS_STR` / `CONTAINS_RINGBUF` / `CONTAINS_STATE_OR_SM` 四项传递标志；
//! 4. 独立依据 `LayoutTable` 语义元数据生成确定性冷态 `Schema Hash`（SHA-256）与公开契约 `export_abi_hash`；
//! 5. 提供冷热兼容闸门 `verify_cold_schema_entries`，硬拒任何冷态结构变更热更。

use crate::abi::{
    sum_tag_bytes, IntWidth, MAX_CONTAINER_CAP, MAX_ENUM_VARIANTS, MAX_FIELDS_PER_RECORD,
    MAX_FIXED_SCALE, MAX_FIXED_STR_CAP, MAX_STACK_TYPE_BYTES,
};
use crate::sha256::Sha256;
use std::collections::{HashMap, HashSet};

/// 布局表中类型的唯一索引。
pub type LayoutId = u32;

/// 布局传递属性标志位。
pub mod layout_flags {
    /// 可安全按整块字节比较相等（无 `Str`、无 `RingBuf`、非和类型、且零内部/尾部填充字节，或为全尾清零 `FixedStr`）。
    pub const POD_BITWISE_EQ: u16 = 1 << 0;
    /// 直接或传递包含不可变字符串句柄 `Str`（冷状态块严禁置位）。
    pub const CONTAINS_STR: u16 = 1 << 1;
    /// 直接或传递包含 `RingBuf`（需逻辑 FIFO 比较）。
    pub const CONTAINS_RINGBUF: u16 = 1 << 2;
    /// 直接或传递包含冷状态块 `StateBlock` 或一等状态机 `StateMachine`（供 `Hotfix` 防火墙传递执法）。
    pub const CONTAINS_STATE_OR_SM: u16 = 1 << 3;
    /// 直接或传递包含 `std::hot` 隔离托管堆安全句柄（`HotHandle`，冷态/状态机/Bytes/Json 严禁携带）。
    pub const CONTAINS_HOT_HANDLE: u16 = 1 << 4;
    /// 所有已知合法标志位掩码。
    pub const ALL_KNOWN: u16 = POD_BITWISE_EQ
        | CONTAINS_STR
        | CONTAINS_RINGBUF
        | CONTAINS_STATE_OR_SM
        | CONTAINS_HOT_HANDLE;
}

/// 结构体、冷态块或和类型变体的单个字段元数据。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldDesc {
    pub name: String,
    /// 相对于所属积类型起始地址或变体载荷起始地址的字节偏移。
    pub offset: u32,
    pub layout_id: LayoutId,
    /// 字段级精化区间（`Int`/`Fixed` 声明精化时及所有 `Bps` 字段均记录），参与冷态 `Schema Hash`。
    pub refinement: Option<(i128, i128)>,
}

/// 和类型（`Enum` / `StateMachine` / `StateMachineEvent`）的单个变体元数据。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VariantDesc {
    pub name: String,
    pub is_initial: bool,
    pub is_terminal: bool,
    pub fields: Vec<FieldDesc>,
}

/// 确定性 JBC 扁平布局种类（共 17 类具体内存形态）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    Unit,
    Bool,
    Int(IntWidth),
    Fixed {
        unit_name: String,
        scale: u8,
    },
    Bps,
    Str,
    Struct {
        fields: Vec<FieldDesc>,
    },
    StateBlock {
        fields: Vec<FieldDesc>,
    },
    Enum {
        tag_bytes: u8,
        payload_off: u32,
        variants: Vec<VariantDesc>,
    },
    Option {
        payload_off: u32,
        some_layout: LayoutId,
    },
    Result {
        payload_off: u32,
        ok_layout: LayoutId,
        err_layout: LayoutId,
    },
    Array {
        elem_layout: LayoutId,
        cap: u32,
        stride: u32,
    },
    FixedStr {
        cap: u32,
    },
    RingBuf {
        elem_layout: LayoutId,
        cap: u32,
        stride: u32,
        slots_off: u32,
    },
    StateMachine {
        tag_bytes: u8,
        payload_off: u32,
        variants: Vec<VariantDesc>,
        step_fn_id: u32,
    },
    StateMachineEvent {
        tag_bytes: u8,
        payload_off: u32,
        variants: Vec<VariantDesc>,
    },
    StateMachineError {
        str_layout: LayoutId,
    },
    /// `std::hot::StrBuf` 托管堆句柄（固定 8 字节代际句柄，仅限 `hotfix module`）。
    HotStrBuf,
    /// `std::hot::List<T>` 托管堆句柄。
    HotList {
        elem_layout: LayoutId,
    },
    /// `std::hot::Map<K, V>` 托管堆句柄。
    HotMap {
        key_layout: LayoutId,
        val_layout: LayoutId,
    },
    /// `std::hot::Set<T>` 托管堆句柄。
    HotSet {
        elem_layout: LayoutId,
    },
    /// `std::hot::Json` 托管堆句柄。
    HotJson,
}

/// 单个类型的完整扁平 `repr(C)` 布局描述符。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeLayout {
    pub canonical_name: String,
    pub kind: LayoutKind,
    pub size: u32,
    pub align: u32,
    pub flags: u16,
}

impl TypeLayout {
    /// 是否属于叶值类型（可直接装入单寄存器或 `I128` 寄存器对，允许 `LoadVal`/`StoreVal`）。
    pub const fn is_leaf(&self) -> bool {
        matches!(
            self.kind,
            LayoutKind::Unit
                | LayoutKind::Bool
                | LayoutKind::Int(_)
                | LayoutKind::Fixed { .. }
                | LayoutKind::Bps
                | LayoutKind::Str
                | LayoutKind::HotStrBuf
                | LayoutKind::HotList { .. }
                | LayoutKind::HotMap { .. }
                | LayoutKind::HotSet { .. }
                | LayoutKind::HotJson
        )
    }

    /// 是否直接或传递包含 `std::hot` 托管句柄。
    pub const fn contains_hot_handle(&self) -> bool {
        (self.flags & layout_flags::CONTAINS_HOT_HANDLE) != 0
    }

    /// 是否直接或传递包含不可变字符串句柄 `Str`。
    pub const fn contains_str(&self) -> bool {
        (self.flags & layout_flags::CONTAINS_STR) != 0
    }

    /// 是否属于积类型（仅 `Struct` / `StateBlock` 允许 `Field*Ptr` 与 `Load*Off`/`Store*Off`）。
    pub const fn is_product(&self) -> bool {
        matches!(
            self.kind,
            LayoutKind::Struct { .. } | LayoutKind::StateBlock { .. }
        )
    }

    /// 获取积类型的字段表。
    pub fn product_fields(&self) -> Option<&[FieldDesc]> {
        match &self.kind {
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => Some(fields),
            _ => None,
        }
    }

    /// 是否属于和类型（受 `ReadTag`/`InitVariant`/`VariantStoreField`/`VariantLoadField` 保护）。
    pub const fn is_sum(&self) -> bool {
        matches!(
            self.kind,
            LayoutKind::Enum { .. }
                | LayoutKind::Option { .. }
                | LayoutKind::Result { .. }
                | LayoutKind::StateMachine { .. }
                | LayoutKind::StateMachineEvent { .. }
                | LayoutKind::StateMachineError { .. }
        )
    }

    /// 返回和类型的变体数量。
    pub fn sum_variant_count(&self) -> Option<usize> {
        match &self.kind {
            LayoutKind::Enum { variants, .. }
            | LayoutKind::StateMachine { variants, .. }
            | LayoutKind::StateMachineEvent { variants, .. } => Some(variants.len()),
            LayoutKind::Option { .. } | LayoutKind::Result { .. } => Some(2),
            LayoutKind::StateMachineError { .. } => Some(3),
            _ => None,
        }
    }

    /// 返回和类型的标签字节宽度（0 / 1 / 2）。
    pub const fn sum_tag_bytes(&self) -> Option<u8> {
        match self.kind {
            LayoutKind::Enum { tag_bytes, .. }
            | LayoutKind::StateMachine { tag_bytes, .. }
            | LayoutKind::StateMachineEvent { tag_bytes, .. } => Some(tag_bytes),
            LayoutKind::Option { .. }
            | LayoutKind::Result { .. }
            | LayoutKind::StateMachineError { .. } => Some(1),
            _ => None,
        }
    }

    /// 返回和类型的载荷起始偏移。
    pub const fn sum_payload_off(&self) -> Option<u32> {
        match self.kind {
            LayoutKind::Enum { payload_off, .. }
            | LayoutKind::Option { payload_off, .. }
            | LayoutKind::Result { payload_off, .. }
            | LayoutKind::StateMachine { payload_off, .. }
            | LayoutKind::StateMachineEvent { payload_off, .. } => Some(payload_off),
            LayoutKind::StateMachineError { .. } => Some(8),
            _ => None,
        }
    }

    /// 查询和类型指定变体、指定字段相对于和类型基址的绝对字节偏移与目标 `LayoutId`。
    pub fn sum_variant_field(&self, var_idx: usize, fld_idx: usize) -> Option<(u32, LayoutId)> {
        match &self.kind {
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
                let f = variants.get(var_idx)?.fields.get(fld_idx)?;
                Some((payload_off.checked_add(f.offset)?, f.layout_id))
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                if var_idx == 1 && fld_idx == 0 {
                    Some((*payload_off, *some_layout))
                } else {
                    None
                }
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => match (var_idx, fld_idx) {
                (0, 0) => Some((*payload_off, *ok_layout)),
                (1, 0) => Some((*payload_off, *err_layout)),
                _ => None,
            },
            LayoutKind::StateMachineError { str_layout } => match (var_idx, fld_idx) {
                // 0 = Denied { state@8, event@16 }
                (0, 0) => Some((8, *str_layout)),
                (0, 1) => Some((16, *str_layout)),
                // 1 = TerminalState { state@8 }
                (1, 0) => Some((8, *str_layout)),
                // 2 = NoMatchingGuard { state@8, event@16 }
                (2, 0) => Some((8, *str_layout)),
                (2, 1) => Some((16, *str_layout)),
                _ => None,
            },
            _ => None,
        }
    }

    /// 查找 `StateMachine` 中某状态名对应的规范变体下标（唯一初态恒为 `0`）。
    pub fn sm_state_var_idx(&self, state_name: &str) -> Option<usize> {
        match &self.kind {
            LayoutKind::StateMachine { variants, .. } => {
                variants.iter().position(|v| v.name == state_name)
            }
            _ => None,
        }
    }

    /// 查找 `StateMachineEvent` 中某事件名对应的变体下标。
    pub fn sm_event_var_idx(&self, event_name: &str) -> Option<usize> {
        match &self.kind {
            LayoutKind::StateMachineEvent { variants, .. } => {
                variants.iter().position(|v| v.name == event_name)
            }
            _ => None,
        }
    }

    /// 是否直接或传递包含冷态块或状态机。
    pub const fn contains_state_or_sm(&self) -> bool {
        (self.flags & layout_flags::CONTAINS_STATE_OR_SM) != 0
    }

    /// 是否可安全整块字节比对。
    pub const fn is_pod_bitwise_eq(&self) -> bool {
        (self.flags & layout_flags::POD_BITWISE_EQ) != 0
    }
}

/// 冷态 Schema 条目角色。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ColdSchemaRole {
    DefinedColdState = 0,
    RequiredByHotfix = 1,
}

impl ColdSchemaRole {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::DefinedColdState),
            1 => Some(Self::RequiredByHotfix),
            _ => None,
        }
    }
}

/// `.jbc` Section 4 冷态布局指纹表条目。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdSchemaEntry {
    pub canonical_name: String,
    pub role: ColdSchemaRole,
    pub layout_id: LayoutId,
    pub size: u32,
    pub align: u32,
    pub schema_hash: [u8; 32],
}

/// 冷态兼容检查不匹配详情。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdSchemaMismatch {
    pub state_name: String,
    pub expected_hex: String,
    pub found_hex: String,
}

/// 向上对齐（溢出会返回 `None`）。
pub const fn align_up_u64(size: u64, align: u64) -> Option<u64> {
    let a = if align == 0 { 1 } else { align };
    let rem = size % a;
    if rem == 0 {
        Some(size)
    } else {
        size.checked_add(a - rem)
    }
}

/// 向上对齐到 `u32`（安全检查溢出）。
pub fn align_up_u32(size: u32, align: u32) -> Option<u32> {
    let v = align_up_u64(size as u64, align as u64)?;
    u32::try_from(v).ok()
}

/// 将 32 字节摘要格式化为小写十六进制字符串。
pub fn hash_to_hex(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// 规范身份名生成（单文件用裸名，多包根模块省去空 `mod_path`，杜绝 `::::`）。
pub fn format_canonical_type_name(
    pkg_name: &str,
    bucket: &str,
    mod_path: &[String],
    item_name: &str,
) -> String {
    if mod_path.is_empty() {
        format!("{pkg_name}@{bucket}::{item_name}")
    } else {
        format!("{pkg_name}@{bucket}::{}::{item_name}", mod_path.join("::"))
    }
}

/// 字段布局计算输入：`(字段名, 字段布局 ID, 可选精化区间)`。
pub type RawFieldInput = (String, LayoutId, Option<(i128, i128)>);

/// 模块/工程元数据构建产出：`(冷态表, 冷态表总哈希, 公开契约哈希)`。
pub type BuiltMetadata = (Vec<ColdSchemaEntry>, [u8; 32], [u8; 32]);

/// 计算单条积类型字段表的偏移、总尺寸、对齐与是否存在内部/尾部填充。
pub fn compute_fields_layout(
    fields: &[RawFieldInput],
    layouts: &[TypeLayout],
) -> Result<(Vec<FieldDesc>, u32, u32, bool), String> {
    if fields.len() > MAX_FIELDS_PER_RECORD {
        return Err(format!("field count {} exceeds limit {MAX_FIELDS_PER_RECORD}", fields.len()));
    }
    let mut off: u64 = 0;
    let mut max_align: u64 = 1;
    let mut sum_sizes: u64 = 0;
    let mut out = Vec::with_capacity(fields.len());
    for (name, lid, refinement) in fields {
        let fl = layouts
            .get(*lid as usize)
            .ok_or_else(|| format!("field '{name}' references invalid layout L{lid}"))?;
        let fal = (fl.align as u64).max(1);
        max_align = max_align.max(fal);
        off = align_up_u64(off, fal).ok_or_else(|| "field offset overflow".to_string())?;
        let field_off = u32::try_from(off).map_err(|_| "field offset exceeds u32".to_string())?;
        off = off
            .checked_add(fl.size as u64)
            .ok_or_else(|| "field size sum overflow".to_string())?;
        sum_sizes = sum_sizes
            .checked_add(fl.size as u64)
            .ok_or_else(|| "field raw size sum overflow".to_string())?;
        out.push(FieldDesc {
            name: name.clone(),
            offset: field_off,
            layout_id: *lid,
            refinement: *refinement,
        });
    }
    let total = align_up_u64(off, max_align).ok_or_else(|| "struct total size overflow".to_string())?;
    let total_u32 = u32::try_from(total).map_err(|_| "struct total size exceeds u32".to_string())?;
    let align_u32 = u32::try_from(max_align).map_err(|_| "struct align exceeds u32".to_string())?;
    let has_padding = total != sum_sizes;
    Ok((out, total_u32, align_u32, has_padding))
}

/// 依据 `LayoutTable` 独立重算某个布局的物理 `(size, align, flags)`（供构建器与 Verifier 共用单一真源）。
pub fn recompute_layout_metrics(
    kind: &LayoutKind,
    layouts: &[TypeLayout],
) -> Result<(u32, u32, u16), String> {
    use layout_flags::*;
    let (size, align, flags) = match kind {
        LayoutKind::Unit => (0u32, 1u32, POD_BITWISE_EQ),
        LayoutKind::Bool => (1, 1, POD_BITWISE_EQ),
        LayoutKind::Int(w) => {
            let sz = w.byte_size() as u32;
            (sz, sz, POD_BITWISE_EQ)
        }
        LayoutKind::Fixed { scale, .. } => {
            if *scale > MAX_FIXED_SCALE {
                return Err(format!("invalid Fixed scale={scale}"));
            }
            (8, 8, POD_BITWISE_EQ)
        }
        LayoutKind::Bps => (8, 8, POD_BITWISE_EQ),
        LayoutKind::Str => (8, 8, CONTAINS_STR),
        LayoutKind::FixedStr { cap } => {
            if *cap == 0 || (*cap as usize) > MAX_FIXED_STR_CAP {
                return Err(format!("invalid FixedStr cap={cap}"));
            }
            let total = align_up_u64(8u64 + (*cap as u64), 8)
                .ok_or_else(|| "FixedStr size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "FixedStr size exceeds u32".to_string())?;
            // 硬不变量：[8 + len .. size) 全区间恒为 0u8，故可安全整块比对
            (sz, 8, POD_BITWISE_EQ)
        }
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            if fields.len() > MAX_FIELDS_PER_RECORD {
                return Err("field count exceeds limit".to_string());
            }
            let is_state_block = matches!(kind, LayoutKind::StateBlock { .. });
            let mut off: u64 = 0;
            let mut max_align: u64 = 1;
            let mut sum_sizes: u64 = 0;
            let mut all_pod = true;
            let mut trans_flags: u16 = if is_state_block {
                CONTAINS_STATE_OR_SM
            } else {
                0
            };
            for f in fields {
                let fl = layouts
                    .get(f.layout_id as usize)
                    .ok_or_else(|| format!("invalid field layout L{}", f.layout_id))?;
                let fal = (fl.align as u64).max(1);
                max_align = max_align.max(fal);
                off = align_up_u64(off, fal).ok_or_else(|| "offset overflow".to_string())?;
                if (f.offset as u64) != off {
                    return Err(format!(
                        "field '{}' offset {} != expected {}",
                        f.name, f.offset, off
                    ));
                }
                off = off
                    .checked_add(fl.size as u64)
                    .ok_or_else(|| "size overflow".to_string())?;
                sum_sizes = sum_sizes
                    .checked_add(fl.size as u64)
                    .ok_or_else(|| "raw size sum overflow".to_string())?;
                all_pod &= fl.is_pod_bitwise_eq();
                trans_flags |= fl.flags
                    & (CONTAINS_STR
                        | CONTAINS_RINGBUF
                        | CONTAINS_STATE_OR_SM
                        | CONTAINS_HOT_HANDLE);
            }
            let total = align_up_u64(off, max_align).ok_or_else(|| "total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "total size exceeds u32".to_string())?;
            let al = u32::try_from(max_align).map_err(|_| "align exceeds u32".to_string())?;
            let pod = if all_pod && (trans_flags & CONTAINS_HOT_HANDLE) == 0 && total == sum_sizes {
                POD_BITWISE_EQ
            } else {
                0
            };
            (sz, al, trans_flags | pod)
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            if *cap == 0 || (*cap as usize) > MAX_CONTAINER_CAP {
                return Err(format!("invalid Array cap={cap}"));
            }
            let el = layouts
                .get(*elem_layout as usize)
                .ok_or_else(|| format!("invalid Array elem layout L{elem_layout}"))?;
            let exp_stride = align_up_u64(el.size as u64, (el.align as u64).max(1))
                .ok_or_else(|| "Array stride overflow".to_string())?;
            if (*stride as u64) != exp_stride {
                return Err(format!(
                    "Array stride {stride} != expected {exp_stride}"
                ));
            }
            let total = exp_stride
                .checked_mul(*cap as u64)
                .ok_or_else(|| "Array total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "Array size exceeds u32".to_string())?;
            let trans = el.flags
                & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM | CONTAINS_HOT_HANDLE);
            let pod = if el.is_pod_bitwise_eq()
                && (trans & CONTAINS_HOT_HANDLE) == 0
                && exp_stride == (el.size as u64)
            {
                POD_BITWISE_EQ
            } else {
                0
            };
            (sz, el.align.max(1), trans | pod)
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            if *cap == 0 || (*cap as usize) > MAX_CONTAINER_CAP {
                return Err(format!("invalid RingBuf cap={cap}"));
            }
            let el = layouts
                .get(*elem_layout as usize)
                .ok_or_else(|| format!("invalid RingBuf elem layout L{elem_layout}"))?;
            let exp_stride = align_up_u64(el.size as u64, (el.align as u64).max(1))
                .ok_or_else(|| "RingBuf stride overflow".to_string())?;
            if (*stride as u64) != exp_stride {
                return Err("RingBuf stride mismatch".to_string());
            }
            let exp_slots_off = align_up_u64(16, (el.align as u64).max(1))
                .ok_or_else(|| "RingBuf slots_off overflow".to_string())?;
            if (*slots_off as u64) != exp_slots_off {
                return Err("RingBuf slots_off mismatch".to_string());
            }
            let buf_bytes = exp_stride
                .checked_mul(*cap as u64)
                .ok_or_else(|| "RingBuf buffer size overflow".to_string())?;
            let align = (el.align as u64).max(8);
            let total = exp_slots_off
                .checked_add(buf_bytes)
                .and_then(|v| align_up_u64(v, align))
                .ok_or_else(|| "RingBuf total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "RingBuf total size exceeds u32".to_string())?;
            let al = u32::try_from(align).map_err(|_| "RingBuf align exceeds u32".to_string())?;
            let trans = CONTAINS_RINGBUF
                | (el.flags & (CONTAINS_STR | CONTAINS_STATE_OR_SM | CONTAINS_HOT_HANDLE));
            (sz, al, trans)
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            let sl = layouts
                .get(*some_layout as usize)
                .ok_or_else(|| format!("invalid Option payload layout L{some_layout}"))?;
            let align = (sl.align as u64).max(1);
            let exp_off = align_up_u64(1, align).ok_or_else(|| "Option payload_off overflow".to_string())?;
            if (*payload_off as u64) != exp_off {
                return Err("Option payload_off mismatch".to_string());
            }
            let total = exp_off
                .checked_add(sl.size as u64)
                .and_then(|v| align_up_u64(v, align))
                .ok_or_else(|| "Option total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "Option total size exceeds u32".to_string())?;
            let al = u32::try_from(align).map_err(|_| "Option align exceeds u32".to_string())?;
            let trans = sl.flags
                & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM | CONTAINS_HOT_HANDLE);
            (sz, al, trans)
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            let ol = layouts
                .get(*ok_layout as usize)
                .ok_or_else(|| format!("invalid Result Ok layout L{ok_layout}"))?;
            let el = layouts
                .get(*err_layout as usize)
                .ok_or_else(|| format!("invalid Result Err layout L{err_layout}"))?;
            let align = (ol.align as u64).max(el.align as u64).max(1);
            let exp_off = align_up_u64(1, align).ok_or_else(|| "Result payload_off overflow".to_string())?;
            if (*payload_off as u64) != exp_off {
                return Err("Result payload_off mismatch".to_string());
            }
            let max_p = (ol.size as u64).max(el.size as u64);
            let total = exp_off
                .checked_add(max_p)
                .and_then(|v| align_up_u64(v, align))
                .ok_or_else(|| "Result total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "Result total size exceeds u32".to_string())?;
            let al = u32::try_from(align).map_err(|_| "Result align exceeds u32".to_string())?;
            let trans = (ol.flags | el.flags)
                & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM | CONTAINS_HOT_HANDLE);
            (sz, al, trans)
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
            if variants.len() > MAX_ENUM_VARIANTS {
                return Err(format!("variant count {} exceeds limit {MAX_ENUM_VARIANTS}", variants.len()));
            }
            let is_sm = matches!(kind, LayoutKind::StateMachine { .. });
            if is_sm
                && (variants.is_empty()
                    || !variants[0].is_initial
                    || variants[1..].iter().any(|v| v.is_initial))
            {
                return Err("StateMachine layout requires unique initial state at variants[0]".to_string());
            }
            let exp_tag = sum_tag_bytes(variants.len()) as u8;
            if *tag_bytes != exp_tag {
                return Err(format!("sum tag_bytes {tag_bytes} != expected {exp_tag}"));
            }
            let mut max_payload: u64 = 0;
            let mut max_align: u64 = (exp_tag as u64).max(1);
            let mut trans_flags: u16 = if is_sm { CONTAINS_STATE_OR_SM } else { 0 };
            for v in variants {
                if v.fields.len() > MAX_FIELDS_PER_RECORD {
                    return Err("variant field count exceeds limit".to_string());
                }
                let mut voff: u64 = 0;
                let mut valign: u64 = 1;
                for f in &v.fields {
                    let fl = layouts
                        .get(f.layout_id as usize)
                        .ok_or_else(|| format!("variant field references invalid layout L{}", f.layout_id))?;
                    let fal = (fl.align as u64).max(1);
                    valign = valign.max(fal);
                    voff = align_up_u64(voff, fal).ok_or_else(|| "variant field offset overflow".to_string())?;
                    if (f.offset as u64) != voff {
                        return Err(format!(
                            "variant '{}' field '{}' offset {} != expected {}",
                            v.name, f.name, f.offset, voff
                        ));
                    }
                    voff = voff
                        .checked_add(fl.size as u64)
                        .ok_or_else(|| "variant field size overflow".to_string())?;
                    trans_flags |= fl.flags
                        & (CONTAINS_STR
                            | CONTAINS_RINGBUF
                            | CONTAINS_STATE_OR_SM
                            | CONTAINS_HOT_HANDLE);
                }
                let vsz = align_up_u64(voff, valign).ok_or_else(|| "variant total size overflow".to_string())?;
                max_payload = max_payload.max(vsz);
                max_align = max_align.max(valign);
            }
            let exp_poff = align_up_u64(exp_tag as u64, max_align)
                .ok_or_else(|| "sum payload_off overflow".to_string())?;
            if (*payload_off as u64) != exp_poff {
                return Err(format!(
                    "sum payload_off {payload_off} != expected {exp_poff}"
                ));
            }
            let total = exp_poff
                .checked_add(max_payload)
                .and_then(|v| align_up_u64(v, max_align))
                .ok_or_else(|| "sum total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "sum total size exceeds u32".to_string())?;
            let al = u32::try_from(max_align).map_err(|_| "sum align exceeds u32".to_string())?;
            (sz, al, trans_flags)
        }
        LayoutKind::StateMachineError { str_layout } => {
            let sl = layouts
                .get(*str_layout as usize)
                .ok_or_else(|| format!("invalid StateMachineError Str layout L{str_layout}"))?;
            if !matches!(sl.kind, LayoutKind::Str) {
                return Err("StateMachineError.str_layout must point to Str layout".to_string());
            }
            (24, 8, CONTAINS_STR)
        }
        LayoutKind::HotStrBuf | LayoutKind::HotJson => (8, 8, CONTAINS_HOT_HANDLE),
        LayoutKind::HotList { elem_layout } | LayoutKind::HotSet { elem_layout } => {
            if layouts.get(*elem_layout as usize).is_none() {
                return Err(format!("invalid Hot container elem layout L{elem_layout}"));
            }
            (8, 8, CONTAINS_HOT_HANDLE)
        }
        LayoutKind::HotMap {
            key_layout,
            val_layout,
        } => {
            if layouts.get(*key_layout as usize).is_none() {
                return Err(format!("invalid HotMap key layout L{key_layout}"));
            }
            if layouts.get(*val_layout as usize).is_none() {
                return Err(format!("invalid HotMap val layout L{val_layout}"));
            }
            (8, 8, CONTAINS_HOT_HANDLE)
        }
    };

    if (size as usize) > MAX_STACK_TYPE_BYTES {
        return Err(format!(
            "layout size {size} exceeds limit {MAX_STACK_TYPE_BYTES}"
        ));
    }
    if align == 0 || !align.is_power_of_two() || align > 16 {
        return Err(format!("invalid align {align} (must be power of two in 1..=16)"));
    }
    Ok((size, align, flags))
}

/// 独立依据 `LayoutTable` 语义元数据计算冷状态布局的确定性 SHA-256 指纹（`JIAN_COLD_SCHEMA_V1`）。
///
/// 完全独立于内部 `LayoutId` 编号与模块加载顺序，覆盖字段名、偏移、精化区间、
/// `Fixed` 精度、容器容量及嵌套 `Struct`/`Enum`/`StateMachine`/`StateMachineEvent`。
pub fn compute_cold_schema_hash(
    layouts: &[TypeLayout],
    root_id: LayoutId,
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"JIAN_COLD_SCHEMA_V1\0");
    let mut visiting = HashSet::new();
    hash_layout_structural(&mut h, layouts, root_id, &mut visiting)?;
    Ok(h.finalize())
}

pub fn hash_str(h: &mut Sha256, s: &str) {
    h.update(&(s.len() as u32).to_le_bytes());
    h.update(s.as_bytes());
}

pub fn hash_refinement(h: &mut Sha256, r: Option<(i128, i128)>) {
    match r {
        None => h.update(&[0u8]),
        Some((lo, hi)) => {
            h.update(&[1u8]);
            h.update(&lo.to_le_bytes());
            h.update(&hi.to_le_bytes());
        }
    }
}

fn hash_fields_structural(
    h: &mut Sha256,
    layouts: &[TypeLayout],
    fields: &[FieldDesc],
    visiting: &mut HashSet<LayoutId>,
) -> Result<(), String> {
    h.update(&(fields.len() as u32).to_le_bytes());
    for f in fields {
        hash_str(h, &f.name);
        h.update(&f.offset.to_le_bytes());
        hash_refinement(h, f.refinement);
        hash_layout_structural(h, layouts, f.layout_id, visiting)?;
    }
    Ok(())
}

fn hash_variants_structural(
    h: &mut Sha256,
    layouts: &[TypeLayout],
    tag_bytes: u8,
    payload_off: u32,
    variants: &[VariantDesc],
    visiting: &mut HashSet<LayoutId>,
) -> Result<(), String> {
    h.update(&[tag_bytes]);
    h.update(&payload_off.to_le_bytes());
    h.update(&(variants.len() as u32).to_le_bytes());
    for v in variants {
        hash_str(h, &v.name);
        h.update(&[u8::from(v.is_initial), u8::from(v.is_terminal)]);
        hash_fields_structural(h, layouts, &v.fields, visiting)?;
    }
    Ok(())
}

pub fn hash_layout_structural(
    h: &mut Sha256,
    layouts: &[TypeLayout],
    lid: LayoutId,
    visiting: &mut HashSet<LayoutId>,
) -> Result<(), String> {
    if !visiting.insert(lid) {
        return Err(format!("layout L{lid} contains recursive cycle"));
    }
    let l = layouts
        .get(lid as usize)
        .ok_or_else(|| format!("invalid layout index L{lid}"))?;
    hash_str(h, &l.canonical_name);
    h.update(&l.size.to_le_bytes());
    h.update(&l.align.to_le_bytes());
    match &l.kind {
        LayoutKind::Unit => h.update(&[0u8]),
        LayoutKind::Bool => h.update(&[1u8]),
        LayoutKind::Int(w) => {
            h.update(&[2u8]);
            hash_str(h, w.jian_name());
        }
        LayoutKind::Fixed { unit_name, scale } => {
            h.update(&[3u8, *scale]);
            hash_str(h, unit_name);
        }
        LayoutKind::Bps => h.update(&[4u8]),
        LayoutKind::Str => h.update(&[5u8]),
        LayoutKind::Struct { fields } => {
            h.update(&[6u8]);
            hash_fields_structural(h, layouts, fields, visiting)?;
        }
        LayoutKind::StateBlock { fields } => {
            h.update(&[7u8]);
            hash_fields_structural(h, layouts, fields, visiting)?;
        }
        LayoutKind::Enum {
            tag_bytes,
            payload_off,
            variants,
        } => {
            h.update(&[8u8]);
            hash_variants_structural(h, layouts, *tag_bytes, *payload_off, variants, visiting)?;
        }
        LayoutKind::Option {
            payload_off,
            some_layout,
        } => {
            h.update(&[9u8]);
            h.update(&payload_off.to_le_bytes());
            hash_layout_structural(h, layouts, *some_layout, visiting)?;
        }
        LayoutKind::Result {
            payload_off,
            ok_layout,
            err_layout,
        } => {
            h.update(&[10u8]);
            h.update(&payload_off.to_le_bytes());
            hash_layout_structural(h, layouts, *ok_layout, visiting)?;
            hash_layout_structural(h, layouts, *err_layout, visiting)?;
        }
        LayoutKind::Array {
            elem_layout,
            cap,
            stride,
        } => {
            h.update(&[11u8]);
            h.update(&cap.to_le_bytes());
            h.update(&stride.to_le_bytes());
            hash_layout_structural(h, layouts, *elem_layout, visiting)?;
        }
        LayoutKind::FixedStr { cap } => {
            h.update(&[12u8]);
            h.update(&cap.to_le_bytes());
        }
        LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } => {
            h.update(&[13u8]);
            h.update(&cap.to_le_bytes());
            h.update(&stride.to_le_bytes());
            h.update(&slots_off.to_le_bytes());
            hash_layout_structural(h, layouts, *elem_layout, visiting)?;
        }
        LayoutKind::StateMachine {
            tag_bytes,
            payload_off,
            variants,
            ..
        } => {
            h.update(&[14u8]);
            hash_variants_structural(h, layouts, *tag_bytes, *payload_off, variants, visiting)?;
        }
        LayoutKind::StateMachineEvent {
            tag_bytes,
            payload_off,
            variants,
        } => {
            h.update(&[15u8]);
            hash_variants_structural(h, layouts, *tag_bytes, *payload_off, variants, visiting)?;
        }
        LayoutKind::StateMachineError { .. } => h.update(&[16u8]),
        LayoutKind::HotStrBuf => h.update(&[17u8]),
        LayoutKind::HotList { elem_layout } => {
            h.update(&[18u8]);
            hash_layout_structural(h, layouts, *elem_layout, visiting)?;
        }
        LayoutKind::HotMap {
            key_layout,
            val_layout,
        } => {
            h.update(&[19u8]);
            hash_layout_structural(h, layouts, *key_layout, visiting)?;
            hash_layout_structural(h, layouts, *val_layout, visiting)?;
        }
        LayoutKind::HotSet { elem_layout } => {
            h.update(&[20u8]);
            hash_layout_structural(h, layouts, *elem_layout, visiting)?;
        }
        LayoutKind::HotJson => h.update(&[21u8]),
    }
    visiting.remove(&lid);
    Ok(())
}

/// 计算整张 `ColdSchemaTable` 的头部汇总摘要 `cold_schema_hash`。
pub fn compute_cold_table_hash(entries: &[ColdSchemaEntry]) -> [u8; 32] {
    let mut sorted: Vec<&ColdSchemaEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| {
        a.canonical_name
            .cmp(&b.canonical_name)
            .then_with(|| a.role.cmp(&b.role))
    });
    let mut h = Sha256::new();
    h.update(b"JIAN_COLD_TABLE_V1\0");
    h.update(&(sorted.len() as u32).to_le_bytes());
    for e in sorted {
        hash_str(&mut h, &e.canonical_name);
        h.update(&[e.role as u8]);
        h.update(&e.size.to_le_bytes());
        h.update(&e.align.to_le_bytes());
        h.update(&e.schema_hash);
    }
    h.finalize()
}

/// 校核两份冷态 Schema 表的兼容性：任何热更引用或冷态重定义若哈希不一致即硬拒绝。
pub fn verify_cold_schema_entries(
    base: &[ColdSchemaEntry],
    incoming: &[ColdSchemaEntry],
) -> Result<(), ColdSchemaMismatch> {
    let base_defined: HashMap<&str, &[u8; 32]> = base
        .iter()
        .filter(|e| e.role == ColdSchemaRole::DefinedColdState)
        .map(|e| (e.canonical_name.as_str(), &e.schema_hash))
        .collect();

    for inc in incoming {
        match inc.role {
            ColdSchemaRole::RequiredByHotfix => match base_defined.get(inc.canonical_name.as_str())
            {
                Some(&base_hash) if base_hash == &inc.schema_hash => {}
                Some(&base_hash) => {
                    return Err(ColdSchemaMismatch {
                        state_name: inc.canonical_name.clone(),
                        expected_hex: hash_to_hex(&inc.schema_hash),
                        found_hex: hash_to_hex(base_hash),
                    });
                }
                None => {
                    return Err(ColdSchemaMismatch {
                        state_name: inc.canonical_name.clone(),
                        expected_hex: hash_to_hex(&inc.schema_hash),
                        found_hex: "<missing>".to_string(),
                    });
                }
            },
            ColdSchemaRole::DefinedColdState => {
                if let Some(&base_hash) = base_defined.get(inc.canonical_name.as_str()) {
                    if base_hash != &inc.schema_hash {
                        return Err(ColdSchemaMismatch {
                            state_name: inc.canonical_name.clone(),
                            expected_hex: hash_to_hex(base_hash),
                            found_hex: hash_to_hex(&inc.schema_hash),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// 布局派生安全能力预分析结果（供 Verifier P4 传递拦截空枚举与状态机）。
#[derive(Clone, Debug, Default)]
pub struct LayoutDeriveCaps {
    /// 直接或传递包含 0 变体空枚举（`Enum { variants: [] }`）。
    pub contains_empty_enum: Vec<bool>,
    /// 直接或传递包含一等状态机及其事件/错误类型。
    pub contains_sm: Vec<bool>,
}

/// 对拓扑有序的 `LayoutTable` 预计算传递性空枚举与状态机标志（防恶意 `.jbc` 嵌套绕过）。
pub fn analyze_layout_derive_caps(layouts: &[TypeLayout]) -> LayoutDeriveCaps {
    let n = layouts.len();
    let mut empty = vec![false; n];
    let mut sm = vec![false; n];
    // 不动点迭代（布局图无环且拓扑有序，单遍或最多两遍即收敛）
    for _ in 0..=n.min(64) {
        let mut changed = false;
        for (i, l) in layouts.iter().enumerate() {
            let (mut e_i, mut s_i) = (empty[i], sm[i]);
            let mut absorb = |child: LayoutId| {
                if let Some(&ce) = empty.get(child as usize) {
                    e_i |= ce;
                }
                if let Some(&cs) = sm.get(child as usize) {
                    s_i |= cs;
                }
            };
            match &l.kind {
                LayoutKind::Unit
                | LayoutKind::Bool
                | LayoutKind::Int(_)
                | LayoutKind::Fixed { .. }
                | LayoutKind::Bps
                | LayoutKind::Str
                | LayoutKind::FixedStr { .. } => {}
                LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                    for f in fields {
                        absorb(f.layout_id);
                    }
                }
                LayoutKind::Enum { variants, .. } => {
                    if variants.is_empty() {
                        e_i = true;
                    } else {
                        for v in variants {
                            for f in &v.fields {
                                absorb(f.layout_id);
                            }
                        }
                    }
                }
                LayoutKind::Option { some_layout, .. } => absorb(*some_layout),
                LayoutKind::Result {
                    ok_layout,
                    err_layout,
                    ..
                } => {
                    absorb(*ok_layout);
                    absorb(*err_layout);
                }
                LayoutKind::Array { elem_layout, .. }
                | LayoutKind::RingBuf { elem_layout, .. } => absorb(*elem_layout),
                LayoutKind::StateMachine { variants, .. }
                | LayoutKind::StateMachineEvent { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            absorb(f.layout_id);
                        }
                    }
                    s_i = true;
                }
                LayoutKind::StateMachineError { .. } => {
                    s_i = true;
                }
                LayoutKind::HotStrBuf | LayoutKind::HotJson => {}
                LayoutKind::HotList { elem_layout } | LayoutKind::HotSet { elem_layout } => {
                    absorb(*elem_layout);
                }
                LayoutKind::HotMap {
                    key_layout,
                    val_layout,
                } => {
                    absorb(*key_layout);
                    absorb(*val_layout);
                }
            }
            if e_i != empty[i] || s_i != sm[i] {
                empty[i] = e_i;
                sm[i] = s_i;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    LayoutDeriveCaps {
        contains_empty_enum: empty,
        contains_sm: sm,
    }
}

/// 递归计算 `@derive(Bytes)` 规范小端定长线编码字节数；不支持的类型（`Str`/`StateMachine`/0 变体空枚举或溢出）返回 `None`。
pub fn compute_wire_bytes(layouts: &[TypeLayout], lid: LayoutId) -> Option<usize> {
    let mut depth = 0usize;
    compute_wire_bytes_inner(layouts, lid, &mut depth)
}

fn compute_wire_bytes_inner(
    layouts: &[TypeLayout],
    lid: LayoutId,
    depth: &mut usize,
) -> Option<usize> {
    if *depth > 64 {
        return None;
    }
    let lay = layouts.get(lid as usize)?;
    *depth += 1;
    let res = match &lay.kind {
        LayoutKind::Unit => Some(0),
        LayoutKind::Bool | LayoutKind::Int(IntWidth::I8 | IntWidth::U8) => Some(1),
        LayoutKind::Int(IntWidth::I16 | IntWidth::U16) => Some(2),
        LayoutKind::Int(IntWidth::I32 | IntWidth::U32) => Some(4),
        LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
        | LayoutKind::Fixed { .. }
        | LayoutKind::Bps => Some(8),
        LayoutKind::Int(IntWidth::I128) => Some(16),
        LayoutKind::FixedStr { cap } => 4usize.checked_add(*cap as usize),
        LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
            let mut sum = 0usize;
            for f in fields {
                sum = sum.checked_add(compute_wire_bytes_inner(layouts, f.layout_id, depth)?)?;
            }
            Some(sum)
        }
        LayoutKind::Enum {
            tag_bytes,
            variants,
            ..
        } => {
            if variants.is_empty() {
                return None;
            }
            let mut max_pay = 0usize;
            for v in variants {
                let mut sum = 0usize;
                for f in &v.fields {
                    sum = sum.checked_add(compute_wire_bytes_inner(layouts, f.layout_id, depth)?)?;
                }
                max_pay = max_pay.max(sum);
            }
            (*tag_bytes as usize).checked_add(max_pay)
        }
        LayoutKind::Option { some_layout, .. } => {
            1usize.checked_add(compute_wire_bytes_inner(layouts, *some_layout, depth)?)
        }
        LayoutKind::Result {
            ok_layout,
            err_layout,
            ..
        } => {
            let o = compute_wire_bytes_inner(layouts, *ok_layout, depth)?;
            let e = compute_wire_bytes_inner(layouts, *err_layout, depth)?;
            1usize.checked_add(o.max(e))
        }
        LayoutKind::Array {
            elem_layout, cap, ..
        } => {
            let ew = compute_wire_bytes_inner(layouts, *elem_layout, depth)?;
            (*cap as usize).checked_mul(ew)
        }
        LayoutKind::RingBuf {
            elem_layout, cap, ..
        } => {
            let ew = compute_wire_bytes_inner(layouts, *elem_layout, depth)?;
            let total = (*cap as usize).checked_mul(ew)?;
            4usize.checked_add(total)
        }
        LayoutKind::Str
        | LayoutKind::StateMachine { .. }
        | LayoutKind::StateMachineEvent { .. }
        | LayoutKind::StateMachineError { .. }
        | LayoutKind::HotStrBuf
        | LayoutKind::HotList { .. }
        | LayoutKind::HotMap { .. }
        | LayoutKind::HotSet { .. }
        | LayoutKind::HotJson => None,
    };
    *depth -= 1;
    res.filter(|&w| w <= MAX_STACK_TYPE_BYTES)
}

