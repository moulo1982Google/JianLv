//! 简律 (Jian) Step 2A 确定性扁平 `repr(C)` 布局引擎、冷态 `Schema Hash` 与公开接口 `export_abi_hash`。
//!
//! 职责：
//! 1. 为全部 19 类语义类型计算平台无关、小端序、固定 `u64` 长度头的扁平 `repr(C)` 布局；
//! 2. 强制将每个 `StateMachine` 的唯一 `initial state` 置于 `variants[0]`，确保零值与初态语义严格统一；
//! 3. 精确推导 `POD_BITWISE_EQ` / `CONTAINS_STR` / `CONTAINS_RINGBUF` / `CONTAINS_STATE_OR_SM` 四项传递标志；
//! 4. 独立依据 `LayoutTable` 语义元数据生成确定性冷态 `Schema Hash`（SHA-256）与公开契约 `export_abi_hash`；
//! 5. 提供冷热兼容闸门 `verify_cold_schema_entries`，硬拒任何冷态结构变更热更。

use crate::ast::{Item, ModuleKind, Program, Visibility};
use crate::project_check::ParsedModule;
use crate::pkg::ResolvedGraph;
use crate::sha256::{sha256_bytes, Sha256};
use crate::types::{
    sum_tag_bytes, EnumVariantDefKind, IntWidth, SmStateEntry, Ty, TypeInfo, MAX_CONTAINER_CAP,
    MAX_ENUM_VARIANTS, MAX_FIELDS_PER_RECORD, MAX_FIXED_SCALE, MAX_FIXED_STR_CAP,
    MAX_STACK_TYPE_BYTES,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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
    /// 所有已知合法标志位掩码。
    pub const ALL_KNOWN: u16 =
        POD_BITWISE_EQ | CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM;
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
        )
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
                trans_flags |= fl.flags & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM);
            }
            let total = align_up_u64(off, max_align).ok_or_else(|| "total size overflow".to_string())?;
            let sz = u32::try_from(total).map_err(|_| "total size exceeds u32".to_string())?;
            let al = u32::try_from(max_align).map_err(|_| "align exceeds u32".to_string())?;
            let pod = if all_pod && total == sum_sizes {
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
            let pod = if el.is_pod_bitwise_eq() && exp_stride == (el.size as u64) {
                POD_BITWISE_EQ
            } else {
                0
            };
            let trans = el.flags & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM);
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
            let trans =
                CONTAINS_RINGBUF | (el.flags & (CONTAINS_STR | CONTAINS_STATE_OR_SM));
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
            let trans = sl.flags & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM);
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
                & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM);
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
                    trans_flags |=
                        fl.flags & (CONTAINS_STR | CONTAINS_RINGBUF | CONTAINS_STATE_OR_SM);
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

fn hash_str(h: &mut Sha256, s: &str) {
    h.update(&(s.len() as u32).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_refinement(h: &mut Sha256, r: Option<(i128, i128)>) {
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

fn hash_layout_structural(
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

/// 公开接口摘要用的函数导出签名描述。
#[derive(Clone, Debug)]
pub struct ExportedFnAbi {
    pub canonical_name: String,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 依据规范排序的公开函数与公开类型布局计算 `export_abi_hash`。
pub fn compute_export_abi_hash(
    pub_fns: &[ExportedFnAbi],
    pub_type_layouts: &[(String, LayoutId)],
    layouts: &[TypeLayout],
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"JIAN_EXPORT_ABI_V1\0");

    let mut fns_sorted: Vec<&ExportedFnAbi> = pub_fns.iter().collect();
    fns_sorted.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    h.update(&(fns_sorted.len() as u32).to_le_bytes());
    for f in fns_sorted {
        hash_str(&mut h, &f.canonical_name);
        h.update(&(f.params.len() as u32).to_le_bytes());
        for p in &f.params {
            hash_ty_signature(&mut h, p);
        }
        hash_ty_signature(&mut h, &f.ret);
        h.update(&(f.reads.len() as u32).to_le_bytes());
        for r in &f.reads {
            hash_str(&mut h, r);
        }
        h.update(&(f.effects.len() as u32).to_le_bytes());
        for e in &f.effects {
            hash_str(&mut h, e);
        }
    }

    let mut tys_sorted: Vec<(&str, LayoutId)> = pub_type_layouts
        .iter()
        .map(|(n, lid)| (n.as_str(), *lid))
        .collect();
    tys_sorted.sort_by(|a, b| a.0.cmp(b.0));
    h.update(&(tys_sorted.len() as u32).to_le_bytes());
    let mut visiting = HashSet::new();
    for (name, lid) in tys_sorted {
        hash_str(&mut h, name);
        hash_layout_structural(&mut h, layouts, lid, &mut visiting)?;
    }

    Ok(h.finalize())
}

fn hash_ty_signature(h: &mut Sha256, ty: &Ty) {
    match ty {
        Ty::Unit => h.update(&[0u8]),
        Ty::Bool => h.update(&[1u8]),
        Ty::Str => h.update(&[2u8]),
        Ty::Int { width, range } => {
            h.update(&[3u8]);
            hash_str(h, width.jian_name());
            hash_refinement(h, *range);
        }
        Ty::Fixed { name, scale, range } => {
            h.update(&[4u8, *scale]);
            hash_str(h, name);
            hash_refinement(h, *range);
        }
        Ty::Bps { min, max } => {
            h.update(&[5u8]);
            h.update(&min.to_le_bytes());
            h.update(&max.to_le_bytes());
        }
        Ty::Struct(k) => {
            h.update(&[6u8]);
            hash_str(h, k);
        }
        Ty::Enum(k) => {
            h.update(&[7u8]);
            hash_str(h, k);
        }
        Ty::StateBlock(k) => {
            h.update(&[8u8]);
            hash_str(h, k);
        }
        Ty::StateView(k) => {
            h.update(&[9u8]);
            hash_str(h, k);
        }
        Ty::StateMachine(k) => {
            h.update(&[10u8]);
            hash_str(h, k);
        }
        Ty::StateMachineEvent(k) => {
            h.update(&[11u8]);
            hash_str(h, k);
        }
        Ty::StateMachineError(k) => {
            h.update(&[12u8]);
            hash_str(h, k);
        }
        Ty::Option(inner) => {
            h.update(&[13u8]);
            hash_ty_signature(h, inner);
        }
        Ty::Result(ok, err) => {
            h.update(&[14u8]);
            hash_ty_signature(h, ok);
            hash_ty_signature(h, err);
        }
        Ty::Array(elem, cap) => {
            h.update(&[15u8]);
            h.update(&(*cap as u64).to_le_bytes());
            hash_ty_signature(h, elem);
        }
        Ty::Slice(elem) => {
            h.update(&[16u8]);
            hash_ty_signature(h, elem);
        }
        Ty::FixedStr(cap) => {
            h.update(&[17u8]);
            h.update(&(*cap as u64).to_le_bytes());
        }
        Ty::RingBuf(elem, cap) => {
            h.update(&[18u8]);
            h.update(&(*cap as u64).to_le_bytes());
            hash_ty_signature(h, elem);
        }
        Ty::Never => h.update(&[19u8]),
    }
}

/// 将字段 `Ty` 的精化区间提取为 `FieldDesc.refinement`。
pub fn extract_field_refinement(ty: &Ty) -> Option<(i128, i128)> {
    match ty {
        Ty::Int { range, .. } | Ty::Fixed { range, .. } => *range,
        Ty::Bps { min, max } => Some((*min as i128, *max as i128)),
        _ => None,
    }
}

/// 确定性 `LayoutTable` 构建器（用于单文件或多包工程，严格按键排序去重）。
pub struct LayoutBuilder<'a> {
    info: &'a TypeInfo,
    /// 将 `TypeInfo` 内部键（单文件裸名或 `p{pid}_m{mid}::Name`）映射为顺序无关的规范身份名。
    canonical_names: HashMap<String, String>,
    /// 模块规范排序键（`(pkg_name, bucket, mod_path)`），杜绝遍历顺序依赖内部编号或文件系统路径。
    mod_sort_keys: HashMap<usize, (String, String, Vec<String>)>,
    pub layouts: Vec<TypeLayout>,
    cache: HashMap<String, LayoutId>,
}

impl<'a> LayoutBuilder<'a> {
    /// 单文件模式构建器（规范名即源码类型名）。
    pub fn for_single_file(info: &'a TypeInfo) -> Self {
        Self {
            info,
            canonical_names: HashMap::new(),
            mod_sort_keys: HashMap::new(),
            layouts: Vec::new(),
            cache: HashMap::new(),
        }
    }

    /// 多包工程模式构建器（构建与 `pkg_id`/`mod_id` 编号无关的规范名映射）。
    pub fn for_project(graph: &ResolvedGraph, modules: &[ParsedModule], info: &'a TypeInfo) -> Self {
        let mut canonical_names = HashMap::new();
        let mut mod_sort_keys = HashMap::new();
        for pm in modules {
            let pkg = &graph.packages[pm.pkg_id];
            let bucket_str = pkg.bucket.to_string();
            mod_sort_keys.insert(
                pm.mod_id,
                (pkg.name.clone(), bucket_str.clone(), pm.mod_path.clone()),
            );
            for item in &pm.program.items {
                let iname = item.name();
                let internal_key = format!("{}{iname}", pm.key_prefix);
                let canon =
                    format_canonical_type_name(&pkg.name, &bucket_str, &pm.mod_path, iname);
                canonical_names.insert(internal_key, canon);
            }
        }
        Self {
            info,
            canonical_names,
            mod_sort_keys,
            layouts: Vec::new(),
            cache: HashMap::new(),
        }
    }

    /// 获取内部键对应的顺序无关规范名。
    pub fn canonical_name_for(&self, internal_key: &str) -> String {
        self.canonical_names
            .get(internal_key)
            .cloned()
            .unwrap_or_else(|| internal_key.to_string())
    }

    /// 按去精化后的规范键驻留任意可落内存的 `Ty`（非 `Slice`/`StateView`），保证拓扑依赖先入表。
    pub fn intern_ty(&mut self, ty: &Ty) -> Result<LayoutId, String> {
        let base = ty.strip_refinement();
        let cache_key = self.ty_cache_key(&base);
        if let Some(&lid) = self.cache.get(&cache_key) {
            return Ok(lid);
        }

        let (canonical_name, kind) = match &base {
            Ty::Unit | Ty::Never => ("Unit".to_string(), LayoutKind::Unit),
            Ty::Bool => ("Bool".to_string(), LayoutKind::Bool),
            Ty::Str => ("Str".to_string(), LayoutKind::Str),
            Ty::Int { width, .. } => (width.jian_name().to_string(), LayoutKind::Int(*width)),
            Ty::Fixed { name, scale, .. } => {
                let cname = self.canonical_name_for(name);
                (
                    cname.clone(),
                    LayoutKind::Fixed {
                        unit_name: cname,
                        scale: *scale,
                    },
                )
            }
            Ty::Bps { .. } => ("Bps".to_string(), LayoutKind::Bps),
            Ty::FixedStr(cap) => (
                format!("FixedStr<{cap}>"),
                LayoutKind::FixedStr { cap: *cap as u32 },
            ),
            Ty::Array(elem, cap) => {
                let elem_lid = self.intern_ty(elem)?;
                let el = &self.layouts[elem_lid as usize];
                let stride = align_up_u32(el.size, el.align.max(1))
                    .ok_or_else(|| "Array stride overflow".to_string())?;
                let cname = format!("Array<{}, {cap}>", el.canonical_name);
                (
                    cname,
                    LayoutKind::Array {
                        elem_layout: elem_lid,
                        cap: *cap as u32,
                        stride,
                    },
                )
            }
            Ty::RingBuf(elem, cap) => {
                let elem_lid = self.intern_ty(elem)?;
                let el = &self.layouts[elem_lid as usize];
                let stride = align_up_u32(el.size, el.align.max(1))
                    .ok_or_else(|| "RingBuf stride overflow".to_string())?;
                let slots_off = align_up_u32(16, el.align.max(1))
                    .ok_or_else(|| "RingBuf slots_off overflow".to_string())?;
                let cname = format!("RingBuf<{}, {cap}>", el.canonical_name);
                (
                    cname,
                    LayoutKind::RingBuf {
                        elem_layout: elem_lid,
                        cap: *cap as u32,
                        stride,
                        slots_off,
                    },
                )
            }
            Ty::Option(inner) => {
                let some_lid = self.intern_ty(inner)?;
                let sl = &self.layouts[some_lid as usize];
                let payload_off = align_up_u32(1, sl.align.max(1))
                    .ok_or_else(|| "Option payload_off overflow".to_string())?;
                let cname = format!("Option<{}>", sl.canonical_name);
                (
                    cname,
                    LayoutKind::Option {
                        payload_off,
                        some_layout: some_lid,
                    },
                )
            }
            Ty::Result(ok, err) => {
                let ok_lid = self.intern_ty(ok)?;
                let err_lid = self.intern_ty(err)?;
                let oal = self.layouts[ok_lid as usize].align.max(1);
                let eal = self.layouts[err_lid as usize].align.max(1);
                let align = oal.max(eal);
                let payload_off =
                    align_up_u32(1, align).ok_or_else(|| "Result payload_off overflow".to_string())?;
                let cname = format!(
                    "Result<{}, {}>",
                    self.layouts[ok_lid as usize].canonical_name,
                    self.layouts[err_lid as usize].canonical_name
                );
                (
                    cname,
                    LayoutKind::Result {
                        payload_off,
                        ok_layout: ok_lid,
                        err_layout: err_lid,
                    },
                )
            }
            Ty::Struct(key) => {
                let sd = self
                    .info
                    .structs
                    .get(key)
                    .ok_or_else(|| format!("unknown Struct '{key}'"))?;
                let mut raw_fields = Vec::with_capacity(sd.fields.len());
                for (fname, fty) in &sd.fields {
                    let flid = self.intern_ty(fty)?;
                    raw_fields.push((fname.clone(), flid, extract_field_refinement(fty)));
                }
                let (fields, _, _, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                (self.canonical_name_for(key), LayoutKind::Struct { fields })
            }
            Ty::StateBlock(key) => {
                let sb = self
                    .info
                    .state_blocks
                    .get(key)
                    .ok_or_else(|| format!("unknown StateBlock '{key}'"))?;
                let mut raw_fields = Vec::with_capacity(sb.fields.len());
                for (fname, fty) in &sb.fields {
                    let flid = self.intern_ty(fty)?;
                    raw_fields.push((fname.clone(), flid, extract_field_refinement(fty)));
                }
                let (fields, _, _, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::StateBlock { fields },
                )
            }
            Ty::Enum(key) => {
                let ed = self
                    .info
                    .enums
                    .get(key)
                    .ok_or_else(|| format!("unknown Enum '{key}'"))?;
                let mut variants = Vec::with_capacity(ed.variants.len());
                let mut max_align: u32 = (sum_tag_bytes(ed.variants.len()) as u32).max(1);
                for v in &ed.variants {
                    let mut raw_fields = Vec::new();
                    match &v.kind {
                        EnumVariantDefKind::Unit => {}
                        EnumVariantDefKind::Tuple(ts) => {
                            for (idx, t) in ts.iter().enumerate() {
                                let flid = self.intern_ty(t)?;
                                raw_fields.push((
                                    idx.to_string(),
                                    flid,
                                    extract_field_refinement(t),
                                ));
                            }
                        }
                        EnumVariantDefKind::Struct(fs) => {
                            for (fnm, t) in fs {
                                let flid = self.intern_ty(t)?;
                                raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                            }
                        }
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: v.name.clone(),
                        is_initial: false,
                        is_terminal: false,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "Enum payload_off overflow".to_string())?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::Enum {
                        tag_bytes,
                        payload_off,
                        variants,
                    },
                )
            }
            Ty::StateMachine(key) => {
                let sm = self
                    .info
                    .state_machines
                    .get(key)
                    .ok_or_else(|| format!("unknown StateMachine '{key}'"))?;
                // 硬规则（R2-m01）：唯一初态固定排于 variants[0]，其余状态按声明序紧随
                let mut ordered_states: Vec<&SmStateEntry> = Vec::with_capacity(sm.states.len());
                if let Some(init_st) = sm.states.iter().find(|(n, _, _)| n == &sm.initial_state) {
                    ordered_states.push(init_st);
                }
                for st in &sm.states {
                    if st.0 != sm.initial_state {
                        ordered_states.push(st);
                    }
                }
                let mut variants = Vec::with_capacity(ordered_states.len());
                let mut max_align: u32 = (sum_tag_bytes(ordered_states.len()) as u32).max(1);
                for (sname, fs, is_term) in ordered_states {
                    let mut raw_fields = Vec::with_capacity(fs.len());
                    for (fnm, t) in fs {
                        let flid = self.intern_ty(t)?;
                        raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: sname.clone(),
                        is_initial: sname == &sm.initial_state,
                        is_terminal: *is_term,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "StateMachine payload_off overflow".to_string())?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::StateMachine {
                        tag_bytes,
                        payload_off,
                        variants,
                        step_fn_id: u32::MAX, // 由 MIR 阶段回填合成的 `__sm_step` 函数 ID
                    },
                )
            }
            Ty::StateMachineEvent(key) => {
                let sm = self
                    .info
                    .state_machines
                    .get(key)
                    .ok_or_else(|| format!("unknown StateMachine '{key}'"))?;
                let mut variants = Vec::with_capacity(sm.events.len());
                let mut max_align: u32 = (sum_tag_bytes(sm.events.len()) as u32).max(1);
                for (ename, fs) in &sm.events {
                    let mut raw_fields = Vec::with_capacity(fs.len());
                    for (fnm, t) in fs {
                        let flid = self.intern_ty(t)?;
                        raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: ename.clone(),
                        is_initial: false,
                        is_terminal: false,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "StateMachineEvent payload_off overflow".to_string())?;
                (
                    format!("{}::Event", self.canonical_name_for(key)),
                    LayoutKind::StateMachineEvent {
                        tag_bytes,
                        payload_off,
                        variants,
                    },
                )
            }
            Ty::StateMachineError(key) => {
                let str_lid = self.intern_ty(&Ty::Str)?;
                (
                    format!("{}::Error", self.canonical_name_for(key)),
                    LayoutKind::StateMachineError {
                        str_layout: str_lid,
                    },
                )
            }
            Ty::Slice(_) | Ty::StateView(_) => {
                return Err(format!("view type '{base}' cannot be placed in LayoutTable"));
            }
        };

        let (size, align, flags) = recompute_layout_metrics(&kind, &self.layouts)?;
        let lid = self.layouts.len() as LayoutId;
        self.layouts.push(TypeLayout {
            canonical_name,
            kind,
            size,
            align,
            flags,
        });
        self.cache.insert(cache_key, lid);
        Ok(lid)
    }

    /// 预注册单文件程序中的所有冷态块并构建 `ColdSchemaTable` 与 `export_abi_hash`。
    pub fn build_single_file_metadata(&mut self, prog: &Program) -> Result<BuiltMetadata, String> {
        // 先确定性排序所有用户声明的类型与冷态块
        let mut defined_states = BTreeSet::new();
        let mut required_states = BTreeSet::new();
        let mut pub_fns = Vec::new();
        let mut pub_types = Vec::new();

        for item in &prog.items {
            match item {
                Item::StateBlock(sb) => {
                    defined_states.insert(sb.name.clone());
                    let lid = self.intern_ty(&Ty::StateBlock(sb.name.clone()))?;
                    if sb.vis == Visibility::Pub {
                        pub_types.push((sb.name.clone(), lid));
                    }
                }
                Item::Struct(s) => {
                    let lid = self.intern_ty(&Ty::Struct(s.name.clone()))?;
                    if s.vis == Visibility::Pub {
                        pub_types.push((s.name.clone(), lid));
                    }
                }
                Item::Enum(e) => {
                    let lid = self.intern_ty(&Ty::Enum(e.name.clone()))?;
                    if e.vis == Visibility::Pub {
                        pub_types.push((e.name.clone(), lid));
                    }
                }
                Item::StateMachine(sm) => {
                    let lid = self.intern_ty(&Ty::StateMachine(sm.name.clone()))?;
                    let _ = self.intern_ty(&Ty::StateMachineEvent(sm.name.clone()))?;
                    let _ = self.intern_ty(&Ty::StateMachineError(sm.name.clone()))?;
                    if sm.vis == Visibility::Pub {
                        pub_types.push((sm.name.clone(), lid));
                    }
                }
                Item::Unit(u) => {
                    let scale = self.info.units.get(&u.name).map_or(8, |ud| ud.scale);
                    let lid = self.intern_ty(&Ty::Fixed {
                        name: u.name.clone(),
                        scale,
                        range: None,
                    })?;
                    if u.vis == Visibility::Pub {
                        pub_types.push((u.name.clone(), lid));
                    }
                }
                Item::Fn(f) => {
                    if let Some((params, ret, effs)) = self.info.fn_sigs.get(&f.name) {
                        let reads = self.info.fn_reads.get(&f.name).cloned().unwrap_or_default();
                        if prog.module_kind == ModuleKind::Hotfix {
                            for r in &reads {
                                required_states.insert(r.clone());
                            }
                        }
                        if f.vis == Visibility::Pub {
                            pub_fns.push(ExportedFnAbi {
                                canonical_name: f.name.clone(),
                                params: params.clone(),
                                ret: ret.clone(),
                                reads,
                                effects: effs.clone(),
                            });
                        }
                    }
                }
                Item::Effect(_) => {}
            }
        }

        let cold_entries = self.build_cold_entries(
            &defined_states,
            &required_states,
            ColdSchemaRole::DefinedColdState,
        )?;
        let cold_hash = compute_cold_table_hash(&cold_entries);
        let export_hash = compute_export_abi_hash(&pub_fns, &pub_types, &self.layouts)?;
        Ok((cold_entries, cold_hash, export_hash))
    }

    /// 预注册多包工程全部声明并构建确定性 `ColdSchemaTable` 与 `export_abi_hash`。
    ///
    /// 若 `hotfix_only_pkg_id` 为 `Some(pid)`，则仅以 `pid` 为热更包视角生成 `RequiredByHotfix` 冷态引用表。
    pub fn build_project_metadata(
        &mut self,
        modules: &[ParsedModule],
        hotfix_only_pkg_id: Option<usize>,
    ) -> Result<BuiltMetadata, String> {
        let mut defined_states = BTreeSet::new();
        let mut required_states = BTreeSet::new();
        let mut pub_fns = Vec::new();
        let mut pub_types = Vec::new();

        // 按规范 `(pkg_name, bucket, mod_path)` 排序遍历模块保证与加载顺序及路径无关
        let mut mod_order: Vec<&ParsedModule> = modules.iter().collect();
        mod_order.sort_by(|a, b| {
            let ka = self.mod_sort_keys.get(&a.mod_id);
            let kb = self.mod_sort_keys.get(&b.mod_id);
            ka.cmp(&kb)
        });

        for pm in mod_order {
            let in_hotfix_pack_scope = hotfix_only_pkg_id.is_none_or(|pid| pm.pkg_id == pid);
            for item in &pm.program.items {
                let key = format!("{}{}", pm.key_prefix, item.name());
                let cname = self.canonical_name_for(&key);
                match item {
                    Item::StateBlock(sb) => {
                        if hotfix_only_pkg_id.is_none() || pm.pkg_id == hotfix_only_pkg_id.unwrap()
                        {
                            defined_states.insert(key.clone());
                            let lid = self.intern_ty(&Ty::StateBlock(key.clone()))?;
                            if sb.vis == Visibility::Pub && in_hotfix_pack_scope {
                                pub_types.push((cname, lid));
                            }
                        }
                    }
                    Item::Struct(s) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::Struct(key.clone()))?;
                        if s.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                        }
                    }
                    Item::Enum(e) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::Enum(key.clone()))?;
                        if e.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                        }
                    }
                    Item::StateMachine(sm) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::StateMachine(key.clone()))?;
                        let _ = self.intern_ty(&Ty::StateMachineEvent(key.clone()))?;
                        let _ = self.intern_ty(&Ty::StateMachineError(key.clone()))?;
                        if sm.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                        }
                    }
                    Item::Unit(u) if in_hotfix_pack_scope => {
                        let scale = self.info.units.get(&key).map_or(8, |ud| ud.scale);
                        let lid = self.intern_ty(&Ty::Fixed {
                            name: key.clone(),
                            scale,
                            range: None,
                        })?;
                        if u.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                        }
                    }
                    Item::Fn(f) if in_hotfix_pack_scope => {
                        if let Some((params, ret, effs)) = self.info.fn_sigs.get(&key) {
                            let reads = self.info.fn_reads.get(&key).cloned().unwrap_or_default();
                            if pm.effective_kind == ModuleKind::Hotfix {
                                for r in &reads {
                                    required_states.insert(r.clone());
                                }
                            }
                            if f.vis == Visibility::Pub {
                                let canon_reads = reads
                                    .iter()
                                    .map(|r| self.canonical_name_for(r))
                                    .collect();
                                let canon_effs = effs
                                    .iter()
                                    .map(|e| self.canonical_name_for(e))
                                    .collect();
                                let canon_params =
                                    params.iter().map(|t| self.canonicalize_ty(t)).collect();
                                let canon_ret = self.canonicalize_ty(ret);
                                pub_fns.push(ExportedFnAbi {
                                    canonical_name: cname,
                                    params: canon_params,
                                    ret: canon_ret,
                                    reads: canon_reads,
                                    effects: canon_effs,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let fallback_role = if hotfix_only_pkg_id.is_some() {
            ColdSchemaRole::RequiredByHotfix
        } else {
            ColdSchemaRole::DefinedColdState
        };
        let cold_entries =
            self.build_cold_entries(&defined_states, &required_states, fallback_role)?;
        let cold_hash = compute_cold_table_hash(&cold_entries);
        let export_hash = compute_export_abi_hash(&pub_fns, &pub_types, &self.layouts)?;
        Ok((cold_entries, cold_hash, export_hash))
    }

    fn build_cold_entries(
        &mut self,
        defined_states: &BTreeSet<String>,
        required_states: &BTreeSet<String>,
        fallback_role: ColdSchemaRole,
    ) -> Result<Vec<ColdSchemaEntry>, String> {
        let mut by_key: BTreeMap<(String, ColdSchemaRole), ColdSchemaEntry> = BTreeMap::new();
        for skey in defined_states {
            let lid = self.intern_ty(&Ty::StateBlock(skey.clone()))?;
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), ColdSchemaRole::DefinedColdState),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: ColdSchemaRole::DefinedColdState,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        for skey in required_states {
            let lid = self.intern_ty(&Ty::StateBlock(skey.clone()))?;
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), ColdSchemaRole::RequiredByHotfix),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: ColdSchemaRole::RequiredByHotfix,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        // 补齐任何因嵌套而被驻留但尚未直接列入的 StateBlock 布局，确保满足 P2 全覆盖不变量
        let mut extra_state_lids = Vec::new();
        for (idx, l) in self.layouts.iter().enumerate() {
            if matches!(l.kind, LayoutKind::StateBlock { .. }) {
                let has_any = by_key.keys().any(|(cn, _)| cn == &l.canonical_name);
                if !has_any {
                    extra_state_lids.push(idx as LayoutId);
                }
            }
        }
        for lid in extra_state_lids {
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), fallback_role),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: fallback_role,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        Ok(by_key.into_values().collect())
    }

    fn canonicalize_ty(&self, ty: &Ty) -> Ty {
        match ty {
            Ty::Fixed { name, scale, range } => Ty::Fixed {
                name: self.canonical_name_for(name),
                scale: *scale,
                range: *range,
            },
            Ty::Struct(k) => Ty::Struct(self.canonical_name_for(k)),
            Ty::Enum(k) => Ty::Enum(self.canonical_name_for(k)),
            Ty::StateBlock(k) => Ty::StateBlock(self.canonical_name_for(k)),
            Ty::StateView(k) => Ty::StateView(self.canonical_name_for(k)),
            Ty::StateMachine(k) => Ty::StateMachine(self.canonical_name_for(k)),
            Ty::StateMachineEvent(k) => Ty::StateMachineEvent(self.canonical_name_for(k)),
            Ty::StateMachineError(k) => Ty::StateMachineError(self.canonical_name_for(k)),
            Ty::Option(i) => Ty::Option(Box::new(self.canonicalize_ty(i))),
            Ty::Result(o, e) => {
                Ty::Result(Box::new(self.canonicalize_ty(o)), Box::new(self.canonicalize_ty(e)))
            }
            Ty::Array(e, n) => Ty::Array(Box::new(self.canonicalize_ty(e)), *n),
            Ty::Slice(e) => Ty::Slice(Box::new(self.canonicalize_ty(e))),
            Ty::RingBuf(e, n) => Ty::RingBuf(Box::new(self.canonicalize_ty(e)), *n),
            other => other.clone(),
        }
    }

    fn ty_cache_key(&self, ty: &Ty) -> String {
        match ty {
            Ty::Unit | Ty::Never => "Unit".to_string(),
            Ty::Bool => "Bool".to_string(),
            Ty::Str => "Str".to_string(),
            Ty::Int { width, .. } => format!("Int:{}", width.jian_name()),
            Ty::Fixed { name, scale, .. } => {
                format!("Fixed:{}:{scale}", self.canonical_name_for(name))
            }
            Ty::Bps { .. } => "Bps".to_string(),
            Ty::Struct(k) => format!("S:{k}"),
            Ty::Enum(k) => format!("E:{k}"),
            Ty::StateBlock(k) => format!("SB:{k}"),
            Ty::StateMachine(k) => format!("SM:{k}"),
            Ty::StateMachineEvent(k) => format!("SME:{k}"),
            Ty::StateMachineError(k) => format!("SMERR:{k}"),
            Ty::Option(i) => format!("Opt<{}>", self.ty_cache_key(i)),
            Ty::Result(o, e) => format!("Res<{},{}>", self.ty_cache_key(o), self.ty_cache_key(e)),
            Ty::Array(e, n) => format!("Arr<{};{n}>", self.ty_cache_key(e)),
            Ty::FixedStr(n) => format!("FStr<{n}>"),
            Ty::RingBuf(e, n) => format!("RB<{};{n}>", self.ty_cache_key(e)),
            Ty::Slice(e) => format!("Sl<{}>", self.ty_cache_key(e)),
            Ty::StateView(k) => format!("SV:{k}"),
        }
    }

    /// 供 `T1` 测试验证任意字节序列哈希与内部 `sha256_bytes` 一致性。
    pub fn digest_bytes(data: &[u8]) -> [u8; 32] {
        sha256_bytes(data)
    }
}
