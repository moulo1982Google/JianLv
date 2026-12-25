//! 简律 (Jian) Step 1B 静态类型系统、精确位宽整数、定点单位、冷热块、一等状态机与三档所有权分类。

use crate::ast::Visibility;
use std::collections::{HashMap, HashSet};
use std::fmt;

/// 硬上限：任何单一类型（含嵌套数组/结构体/冷态块）静态栈字节估算不得超过 256 KB。
pub const MAX_STACK_TYPE_BYTES: usize = 256 * 1024;
/// 硬上限：数组/环形缓冲最大元素容量（防止编译期溢出与超大栈帧）。
pub const MAX_CONTAINER_CAP: usize = 65_536;
/// 硬上限：定长栈字符串最大字节容量。
pub const MAX_FIXED_STR_CAP: usize = 4_096;
/// 硬上限：定点小数精度最大支持 `scale = 12`（默认内置 `Price`/`Qty`/`Notional` 为 `8`）。
pub const MAX_FIXED_SCALE: u8 = 12;
/// 硬上限：枚举/状态机变体最大数量（与 `.jbc` `PTR_VAR` 12 位变体索引严格对齐）。
pub const MAX_ENUM_VARIANTS: usize = 4_096;
/// 硬上限：结构体/冷态块/变体字段最大数量（与 `.jbc` `PTR_VAR` 12 位字段索引严格对齐）。
pub const MAX_FIELDS_PER_RECORD: usize = 4_096;

/// 和类型变体标签统一宽度规则（与 `src/layout.rs` 和 `.jbc` ABI v0.1 逐字节对齐）。
pub const fn sum_tag_bytes(variant_count: usize) -> usize {
    match variant_count {
        0 => 0,
        1..=256 => 1,
        _ => 2,
    }
}

/// 简律三档所有权分类（独立于 Rust 后端 `is_rust_copy()`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OwnershipKind {
    /// 透明按值拷贝（含标量、`Str`、`FixedStr`、`Slice`、`StateView`、`Order::Error` 及纯值 `Array<T, N>`）。
    ValueCopy,
    /// 默认 Move，允许显式 `.clone()`（`RingBuf`、`StateBlock`、含 Move 元素复合类型）。
    MoveCloneable,
    /// 严格线性不可克隆（`StateMachine` 及任意包含 `StateMachine` 的复合类型）。
    MoveLinear,
}

impl OwnershipKind {
    pub const fn is_move(self) -> bool {
        !matches!(self, Self::ValueCopy)
    }

    pub const fn is_linear(self) -> bool {
        matches!(self, Self::MoveLinear)
    }

    pub const fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::MoveLinear, _) | (_, Self::MoveLinear) => Self::MoveLinear,
            (Self::MoveCloneable, _) | (_, Self::MoveCloneable) => Self::MoveCloneable,
            (Self::ValueCopy, Self::ValueCopy) => Self::ValueCopy,
        }
    }
}

/// 精确位宽整数族（`Int` 为 `I64` 的严格类型别名）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntWidth {
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
}

impl IntWidth {
    pub fn from_type_name(name: &str) -> Option<Self> {
        match name {
            "I8" => Some(Self::I8),
            "I16" => Some(Self::I16),
            "I32" => Some(Self::I32),
            "I64" | "Int" => Some(Self::I64),
            "I128" => Some(Self::I128),
            "U8" => Some(Self::U8),
            "U16" => Some(Self::U16),
            "U32" => Some(Self::U32),
            "U64" => Some(Self::U64),
            _ => None,
        }
    }

    pub fn from_suffix(suf: &str) -> Option<Self> {
        match suf {
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" => Some(Self::I64),
            "i128" => Some(Self::I128),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            _ => None,
        }
    }

    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    pub const fn bounds_i128(self) -> (i128, i128) {
        match self {
            Self::I8 => (i8::MIN as i128, i8::MAX as i128),
            Self::I16 => (i16::MIN as i128, i16::MAX as i128),
            Self::I32 => (i32::MIN as i128, i32::MAX as i128),
            Self::I64 => (i64::MIN as i128, i64::MAX as i128),
            Self::I128 => (i128::MIN, i128::MAX),
            Self::U8 => (0, u8::MAX as i128),
            Self::U16 => (0, u16::MAX as i128),
            Self::U32 => (0, u32::MAX as i128),
            Self::U64 => (0, u64::MAX as i128),
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
            Self::I128 => 16,
        }
    }

    pub const fn rust_name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I128 => "i128",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }

    pub const fn jian_name(self) -> &'static str {
        match self {
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::I128 => "I128",
            Self::U8 => "U8",
            Self::U16 => "U16",
            Self::U32 => "U32",
            Self::U64 => "U64",
        }
    }

    /// 精确无损扩宽白名单（`Dst::from(src)` 仅在值域完全包含时放行）。
    pub const fn is_lossless_from(self, src: Self) -> bool {
        if matches!(
            (self, src),
            (Self::I8, Self::I8)
                | (Self::I16, Self::I16)
                | (Self::I32, Self::I32)
                | (Self::I64, Self::I64)
                | (Self::I128, Self::I128)
                | (Self::U8, Self::U8)
                | (Self::U16, Self::U16)
                | (Self::U32, Self::U32)
                | (Self::U64, Self::U64)
        ) {
            return true;
        }
        let (smin, smax) = src.bounds_i128();
        let (dmin, dmax) = self.bounds_i128();
        smin >= dmin && smax <= dmax
    }
}

/// 定点单位元数据（含内置 `Price`/`Qty`/`Notional` 及用户 `unit` 声明）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitDef {
    pub name: String,
    pub scale: u8,
    pub suffix: Option<String>,
    pub builtin: bool,
}

impl UnitDef {
    pub const fn scale_factor(scale: u8) -> i128 {
        10_i128.pow(scale as u32)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
    pub field_vis: Vec<Visibility>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockDef {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
    pub field_vis: Vec<Visibility>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDef {
    pub name: String,
    pub variants: Vec<EnumVariantDef>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumVariantDef {
    pub name: String,
    pub kind: EnumVariantDefKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnumVariantDefKind {
    Unit,
    Tuple(Vec<Ty>),
    Struct(Vec<(String, Ty)>),
}

pub type SmStateEntry = (String, Vec<(String, Ty)>, bool);
pub type SmEventEntry = (String, Vec<(String, Ty)>);

/// 一等状态机语义定义（包含唯一初态、全部状态及终态标记、全部事件）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateMachineDef {
    pub name: String,
    pub initial_state: String,
    /// `(state_name, fields, is_terminal)`
    pub states: Vec<SmStateEntry>,
    /// `(event_name, fields)`
    pub events: Vec<SmEventEntry>,
}

/// 已解析语义类型（多模块/多包模式下 `String` 键为规范全局唯一键，单文件模式下保持裸名兼容）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ty {
    Unit,
    Bool,
    Str,
    Int {
        width: IntWidth,
        range: Option<(i128, i128)>,
    },
    Fixed {
        name: String,
        scale: u8,
        range: Option<(i128, i128)>,
    },
    Bps {
        min: i64,
        max: i64,
    },
    Struct(String),
    Enum(String),
    StateBlock(String),
    StateView(String),
    StateMachine(String),
    StateMachineEvent(String),
    StateMachineError(String),
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Array(Box<Ty>, usize),
    Slice(Box<Ty>),
    FixedStr(usize),
    RingBuf(Box<Ty>, usize),
    Never,
}

/// 打包类型表引用，简化递归类型谓词签名。
#[derive(Clone, Copy)]
pub struct TypeTables<'a> {
    pub structs: &'a HashMap<String, StructDef>,
    pub enums: &'a HashMap<String, EnumDef>,
    pub state_blocks: &'a HashMap<String, StateBlockDef>,
    pub state_machines: &'a HashMap<String, StateMachineDef>,
}

impl Ty {
    pub const fn i64() -> Self {
        Self::Int {
            width: IntWidth::I64,
            range: None,
        }
    }

    pub const fn u64() -> Self {
        Self::Int {
            width: IntWidth::U64,
            range: None,
        }
    }

    pub fn fixed_price() -> Self {
        Self::Fixed {
            name: "Price".to_string(),
            scale: 8,
            range: None,
        }
    }

    pub fn fixed_qty() -> Self {
        Self::Fixed {
            name: "Qty".to_string(),
            scale: 8,
            range: None,
        }
    }

    pub fn fixed_notional() -> Self {
        Self::Fixed {
            name: "Notional".to_string(),
            scale: 8,
            range: None,
        }
    }

    /// 剥离精化区间，保留基础类型。
    pub fn strip_refinement(&self) -> Self {
        match self {
            Self::Int { width, .. } => Self::Int {
                width: *width,
                range: None,
            },
            Self::Fixed { name, scale, .. } => Self::Fixed {
                name: name.clone(),
                scale: *scale,
                range: None,
            },
            Self::Bps { .. } => Self::Bps {
                min: i64::MIN,
                max: i64::MAX,
            },
            other => other.clone(),
        }
    }

    pub fn is_refined(&self) -> bool {
        match self {
            Self::Int { range, .. } | Self::Fixed { range, .. } => range.is_some(),
            Self::Bps { min, max } => *min != i64::MIN || *max != i64::MAX,
            _ => false,
        }
    }

    /// 是否支持有序比较（`<`/`<=`/`>`/`>=`）。
    pub fn is_ordered_scalar(&self) -> bool {
        matches!(self, Self::Int { .. } | Self::Fixed { .. } | Self::Bps { .. })
    }

    /// 递归检查类型自身或其嵌套结构/枚举/容器/状态机是否包含任何精化区间。
    pub fn contains_refinement(&self, tables: TypeTables<'_>) -> bool {
        self.contains_refinement_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_refinement_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Int { range, .. } | Self::Fixed { range, .. } => range.is_some(),
            Self::Bps { min, max } => *min != i64::MIN || *max != i64::MAX,
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _) => inner.contains_refinement_inner(tables, visiting, memo),
            Self::Result(ok, err) => {
                ok.contains_refinement_inner(tables, visiting, memo)
                    || err.contains_refinement_inner(tables, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_refinement_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_blocks.get(name).is_some_and(|sb| {
                    sb.fields
                        .iter()
                        .any(|(_, t)| t.contains_refinement_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_refinement_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_refinement_inner(tables, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachine(name) => {
                let key = format!("SM:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.states.iter().any(|(_, fs, _)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_refinement_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.events.iter().any(|(_, fs)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_refinement_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            _ => false,
        }
    }

    /// 递归检查类型内部是否包含非逃逸视图 `Slice<T>`（带记忆化，严格 `O(V + E)`）。
    pub fn contains_slice(&self, tables: TypeTables<'_>) -> bool {
        self.contains_slice_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_slice_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Slice(_) => true,
            Self::Option(inner) | Self::Array(inner, _) | Self::RingBuf(inner, _) => {
                inner.contains_slice_inner(tables, visiting, memo)
            }
            Self::Result(ok, err) => {
                ok.contains_slice_inner(tables, visiting, memo)
                    || err.contains_slice_inner(tables, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_slice_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_blocks.get(name).is_some_and(|sb| {
                    sb.fields
                        .iter()
                        .any(|(_, t)| t.contains_slice_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_slice_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_slice_inner(tables, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachine(name) => {
                let key = format!("SM:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.states.iter().any(|(_, fs, _)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_slice_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.events.iter().any(|(_, fs)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_slice_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            _ => false,
        }
    }

    /// 递归检查类型内部是否包含非逃逸视图 `StateView<S>`。
    pub fn contains_state_view(&self, tables: TypeTables<'_>) -> bool {
        self.contains_state_view_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_state_view_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::StateView(_) => true,
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _) => inner.contains_state_view_inner(tables, visiting, memo),
            Self::Result(ok, err) => {
                ok.contains_state_view_inner(tables, visiting, memo)
                    || err.contains_state_view_inner(tables, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_state_view_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_blocks.get(name).is_some_and(|sb| {
                    sb.fields
                        .iter()
                        .any(|(_, t)| t.contains_state_view_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_state_view_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_state_view_inner(tables, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachine(name) => {
                let key = format!("SM:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.states.iter().any(|(_, fs, _)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_state_view_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.events.iter().any(|(_, fs)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_state_view_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            _ => false,
        }
    }

    /// 递归检查类型是否直接或间接包含冷状态块 `StateBlock` 或状态机 `StateMachine`（供 `hotfix` 按值防火墙使用）。
    pub fn contains_state_or_sm(&self, tables: TypeTables<'_>) -> bool {
        self.contains_state_or_sm_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_state_or_sm_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::StateBlock(_) | Self::StateMachine(_) => true,
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _) => inner.contains_state_or_sm_inner(tables, visiting, memo),
            Self::Result(ok, err) => {
                ok.contains_state_or_sm_inner(tables, visiting, memo)
                    || err.contains_state_or_sm_inner(tables, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_state_or_sm_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_state_or_sm_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_state_or_sm_inner(tables, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.events.iter().any(|(_, fs)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_state_or_sm_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            _ => false,
        }
    }

    /// 递归穿透全部复合载体（含 `StateMachine` 全部状态字段），检测冷状态块 `state <Name>` 中严禁出现的堆/视图类型（`Str`/`Slice`/`StateView`）。
    pub fn contains_non_cold_heap_or_view(&self, tables: TypeTables<'_>) -> bool {
        self.contains_non_cold_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_non_cold_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Str | Self::Slice(_) | Self::StateView(_) | Self::StateMachineError(_) => true,
            Self::Option(inner) | Self::Array(inner, _) | Self::RingBuf(inner, _) => {
                inner.contains_non_cold_inner(tables, visiting, memo)
            }
            Self::Result(ok, err) => {
                ok.contains_non_cold_inner(tables, visiting, memo)
                    || err.contains_non_cold_inner(tables, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_blocks.get(name).is_some_and(|sb| {
                    sb.fields
                        .iter()
                        .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_non_cold_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachine(name) => {
                let key = format!("SM:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.states.iter().any(|(_, fs, _)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.state_machines.get(name).is_some_and(|sm| {
                    sm.events.iter().any(|(_, fs)| {
                        fs.iter()
                            .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            _ => false,
        }
    }

    /// 计算简律三档所有权分类（带记忆化，严格 `O(V + E)`）。
    pub fn ownership_kind(&self, tables: TypeTables<'_>) -> OwnershipKind {
        self.ownership_kind_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn ownership_kind_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, OwnershipKind>,
    ) -> OwnershipKind {
        match self {
            Self::Unit
            | Self::Bool
            | Self::Str
            | Self::Int { .. }
            | Self::Fixed { .. }
            | Self::Bps { .. }
            | Self::Slice(_)
            | Self::StateView(_)
            | Self::FixedStr(_)
            | Self::StateMachineError(_)
            | Self::Never => OwnershipKind::ValueCopy,
            Self::StateMachine(_) => OwnershipKind::MoveLinear,
            Self::RingBuf(elem, _) => {
                let ek = elem.ownership_kind_inner(tables, visiting, memo);
                OwnershipKind::MoveCloneable.combine(ek)
            }
            // 定长 `Array<T, N>` 忠实对齐 Rust `[T; N]`：纯 ValueCopy 元素保持 ValueCopy，Move 元素自动升级
            Self::Array(elem, _) | Self::Option(elem) => {
                elem.ownership_kind_inner(tables, visiting, memo)
            }
            Self::Result(ok, err) => ok
                .ownership_kind_inner(tables, visiting, memo)
                .combine(err.ownership_kind_inner(tables, visiting, memo)),
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return OwnershipKind::ValueCopy;
                }
                let res = tables.structs.get(name).map_or(OwnershipKind::ValueCopy, |sd| {
                    sd.fields.iter().fold(OwnershipKind::ValueCopy, |acc, (_, t)| {
                        acc.combine(t.ownership_kind_inner(tables, visiting, memo))
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return OwnershipKind::MoveCloneable;
                }
                let res = tables
                    .state_blocks
                    .get(name)
                    .map_or(OwnershipKind::MoveCloneable, |sb| {
                        sb.fields
                            .iter()
                            .fold(OwnershipKind::MoveCloneable, |acc, (_, t)| {
                                acc.combine(t.ownership_kind_inner(tables, visiting, memo))
                            })
                    });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return OwnershipKind::ValueCopy;
                }
                let res = tables.enums.get(name).map_or(OwnershipKind::ValueCopy, |ed| {
                    ed.variants.iter().fold(OwnershipKind::ValueCopy, |acc, v| match &v.kind {
                        EnumVariantDefKind::Unit => acc,
                        EnumVariantDefKind::Tuple(ts) => ts.iter().fold(acc, |a, t| {
                            a.combine(t.ownership_kind_inner(tables, visiting, memo))
                        }),
                        EnumVariantDefKind::Struct(fs) => fs.iter().fold(acc, |a, (_, t)| {
                            a.combine(t.ownership_kind_inner(tables, visiting, memo))
                        }),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&v) = memo.get(&key) {
                    return v;
                }
                if !visiting.insert(key.clone()) {
                    return OwnershipKind::ValueCopy;
                }
                let res = tables
                    .state_machines
                    .get(name)
                    .map_or(OwnershipKind::ValueCopy, |sm| {
                        sm.events.iter().fold(OwnershipKind::ValueCopy, |acc, (_, fs)| {
                            fs.iter().fold(acc, |a, (_, t)| {
                                a.combine(t.ownership_kind_inner(tables, visiting, memo))
                            })
                        })
                    });
                visiting.remove(&key);
                memo.insert(key, res);
                res
            }
        }
    }

    /// 递归检查类型是否直接或间接包含数组或冷状态块（用于 `for` 循环借用重绑源传播）。
    pub fn contains_array_or_state(&self, tables: TypeTables<'_>) -> bool {
        self.contains_array_or_state_inner(tables, &mut HashSet::new())
    }

    fn contains_array_or_state_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
    ) -> bool {
        match self {
            Self::Array(_, _) | Self::StateBlock(_) => true,
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let res = tables.structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, t)| t.contains_array_or_state_inner(tables, visiting))
                });
                visiting.remove(&key);
                res
            }
            _ => false,
        }
    }

    /// 检查 `Slice<T>` 是否仅以合法局部形式出现（允许裸 `Slice<T>` 或单层 `Option<Slice<T>>`，不含 `StateView`）。
    pub fn is_valid_local_slice_type(&self, tables: TypeTables<'_>) -> bool {
        if self.contains_state_view(tables) {
            return false;
        }
        match self {
            Self::Slice(inner) => !inner.contains_slice(tables),
            Self::Option(inner) => match inner.as_ref() {
                Self::Slice(elem) => !elem.contains_slice(tables),
                other => !other.contains_slice(tables),
            },
            _ => !self.contains_slice(tables),
        }
    }

    /// 检查 `StateView<S>` 是否仅以合法形式出现（仅允许裸 `StateView<S>`，严禁 `Option<StateView<S>>` 或任何嵌套）。
    pub fn is_valid_local_state_view_type(&self, tables: TypeTables<'_>) -> bool {
        match self {
            Self::StateView(_) => true,
            _ => !self.contains_state_view(tables),
        }
    }

    /// 判断类型在生成的 Rust 代码中是否实现了 `Copy`（独立于 Jian `OwnershipKind`）。
    pub fn is_rust_copy(&self) -> bool {
        matches!(
            self,
            Self::Unit
                | Self::Bool
                | Self::Int { .. }
                | Self::Fixed { .. }
                | Self::Bps { .. }
                | Self::Slice(_)
                | Self::StateView(_)
                | Self::FixedStr(_)
                | Self::Never
        )
    }

    /// 按保守 `(size, align)` 对齐规则估算静态栈字节占用（带记忆化，严格 `O(V + E)`）。
    pub fn static_size_bytes(&self, tables: TypeTables<'_>) -> usize {
        self.static_layout_inner(tables, &mut HashSet::new(), &mut HashMap::new())
            .0
    }

    fn align_up(size: usize, align: usize) -> usize {
        let a = align.max(1);
        let rem = size % a;
        if rem == 0 {
            size
        } else {
            size.saturating_add(a - rem)
        }
    }

    fn layout_fields(
        fields: &[(String, Ty)],
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, (usize, usize)>,
    ) -> (usize, usize) {
        let mut offset = 0usize;
        let mut max_align = 1usize;
        for (_, t) in fields {
            let (fsz, fal) = t.static_layout_inner(tables, visiting, memo);
            max_align = max_align.max(fal);
            offset = Self::align_up(offset, fal).saturating_add(fsz);
        }
        (Self::align_up(offset, max_align), max_align)
    }

    fn static_layout_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, (usize, usize)>,
    ) -> (usize, usize) {
        match self {
            Self::Unit | Self::Never => (0, 1),
            Self::Bool => (1, 1),
            Self::Str => (24, 8),
            Self::Int { width, .. } => {
                let sz = width.byte_size();
                (sz, sz)
            }
            Self::Fixed { .. } | Self::Bps { .. } | Self::StateView(_) => (8, 8),
            Self::Slice(_) => (16, 8),
            Self::StateMachineError(_) => (56, 8),
            Self::FixedStr(n) => (Self::align_up(n.saturating_add(8), 8), 8),
            Self::Option(inner) => {
                let (isz, ialign) = inner.static_layout_inner(tables, visiting, memo);
                let align = ialign.max(1);
                let tag_padded = Self::align_up(1, align);
                (Self::align_up(tag_padded.saturating_add(isz), align), align)
            }
            Self::Result(ok, err) => {
                let (osz, oal) = ok.static_layout_inner(tables, visiting, memo);
                let (esz, eal) = err.static_layout_inner(tables, visiting, memo);
                let align = oal.max(eal).max(1);
                let tag_padded = Self::align_up(1, align);
                let payload = osz.max(esz);
                (Self::align_up(tag_padded.saturating_add(payload), align), align)
            }
            Self::Array(elem, n) => {
                let (esz, eal) = elem.static_layout_inner(tables, visiting, memo);
                let stride = Self::align_up(esz, eal);
                (stride.saturating_mul(*n), eal)
            }
            Self::RingBuf(elem, n) => {
                let (osz, oal) =
                    Self::Option(elem.clone()).static_layout_inner(tables, visiting, memo);
                let align = oal.max(8);
                let buf_sz = Self::align_up(osz, oal).saturating_mul(*n);
                let total = Self::align_up(buf_sz, 8).saturating_add(16);
                (Self::align_up(total, align), align)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return (0, 1);
                }
                let layout = tables
                    .structs
                    .get(name)
                    .map_or((0, 1), |sd| Self::layout_fields(&sd.fields, tables, visiting, memo));
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
            Self::StateBlock(name) => {
                let key = format!("SB:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return (0, 1);
                }
                let layout = tables
                    .state_blocks
                    .get(name)
                    .map_or((0, 1), |sb| Self::layout_fields(&sb.fields, tables, visiting, memo));
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return (0, 1);
                }
                let layout = tables.enums.get(name).map_or((0, 1), |ed| {
                    let mut max_payload = 0usize;
                    let mut max_align = 1usize;
                    for v in &ed.variants {
                        let (vsz, val) = match &v.kind {
                            EnumVariantDefKind::Unit => (0, 1),
                            EnumVariantDefKind::Tuple(ts) => {
                                let mut off = 0usize;
                                let mut ma = 1usize;
                                for t in ts {
                                    let (fsz, fal) = t.static_layout_inner(tables, visiting, memo);
                                    ma = ma.max(fal);
                                    off = Self::align_up(off, fal).saturating_add(fsz);
                                }
                                (Self::align_up(off, ma), ma)
                            }
                            EnumVariantDefKind::Struct(fs) => {
                                Self::layout_fields(fs, tables, visiting, memo)
                            }
                        };
                        max_payload = max_payload.max(vsz);
                        max_align = max_align.max(val);
                    }
                    let tag_sz = sum_tag_bytes(ed.variants.len());
                    let align = max_align.max(tag_sz.max(1));
                    let total = Self::align_up(tag_sz, align).saturating_add(max_payload);
                    (Self::align_up(total, align), align)
                });
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
            Self::StateMachine(name) => {
                let key = format!("SM:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return (0, 1);
                }
                let layout = tables.state_machines.get(name).map_or((0, 1), |sm| {
                    let mut max_payload = 0usize;
                    let mut max_align = 1usize;
                    for (_, fs, _) in &sm.states {
                        let (vsz, val) = Self::layout_fields(fs, tables, visiting, memo);
                        max_payload = max_payload.max(vsz);
                        max_align = max_align.max(val);
                    }
                    let tag_sz = sum_tag_bytes(sm.states.len());
                    let align = max_align.max(tag_sz.max(1));
                    let total = Self::align_up(tag_sz, align).saturating_add(max_payload);
                    (Self::align_up(total, align), align)
                });
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
            Self::StateMachineEvent(name) => {
                let key = format!("SME:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return (0, 1);
                }
                let layout = tables.state_machines.get(name).map_or((0, 1), |sm| {
                    let mut max_payload = 0usize;
                    let mut max_align = 1usize;
                    for (_, fs) in &sm.events {
                        let (vsz, val) = Self::layout_fields(fs, tables, visiting, memo);
                        max_payload = max_payload.max(vsz);
                        max_align = max_align.max(val);
                    }
                    let tag_sz = sum_tag_bytes(sm.events.len());
                    let align = max_align.max(tag_sz.max(1));
                    let total = Self::align_up(tag_sz, align).saturating_add(max_payload);
                    (Self::align_up(total, align), align)
                });
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
        }
    }

    /// 带显示名映射的诊断格式化（支持跨兼容桶冲突时自动展示 `pkg@ver::Type`）。
    pub fn display_with(&self, display_map: &HashMap<String, String>) -> String {
        let map_name = |k: &str| display_map.get(k).cloned().unwrap_or_else(|| k.to_string());
        match self {
            Self::Unit => "Unit".to_string(),
            Self::Bool => "Bool".to_string(),
            Self::Str => "Str".to_string(),
            Self::Int { width, range } => match range {
                Some((min, max)) => format!("{}<{min}..={max}>", width.jian_name()),
                None => width.jian_name().to_string(),
            },
            Self::Fixed { name, range, .. } => {
                let dn = map_name(name);
                match range {
                    Some((min, max)) => format!("{dn}<{min}..={max}>"),
                    None => dn,
                }
            }
            Self::Bps { min, max } => format!("Bps<{min}..={max}>"),
            Self::Struct(k) | Self::Enum(k) | Self::StateBlock(k) | Self::StateMachine(k) => {
                map_name(k)
            }
            Self::StateView(k) => format!("StateView<{}>", map_name(k)),
            Self::StateMachineEvent(k) => format!("{}::Event", map_name(k)),
            Self::StateMachineError(k) => format!("{}::Error", map_name(k)),
            Self::Option(inner) => format!("Option<{}>", inner.display_with(display_map)),
            Self::Result(ok, err) => format!(
                "Result<{}, {}>",
                ok.display_with(display_map),
                err.display_with(display_map)
            ),
            Self::Array(elem, cap) => format!("Array<{}, {cap}>", elem.display_with(display_map)),
            Self::Slice(elem) => format!("Slice<{}>", elem.display_with(display_map)),
            Self::FixedStr(cap) => format!("FixedStr<{cap}>"),
            Self::RingBuf(elem, cap) => {
                format!("RingBuf<{}, {cap}>", elem.display_with(display_map))
            }
            Self::Never => "Never".to_string(),
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_with(&HashMap::new()))
    }
}

/// 已折叠的原子整型/定点/基点常量，确保 `T::MIN` 在 `codegen` 中精确输出而不溢出。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoldedConst {
    Int(IntWidth, i128),
    Fixed(String, i64),
    Bps(i64),
}

/// 静态解析后的限定路径目标（供 `codegen` 零歧义生成多包/一等状态机代码）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedPathTarget {
    StructCtor(String),
    StateBlockCtor(String),
    EnumVariant(String, String),
    StateMachineInit(String, String),
    StateMachineEventCtor(String, String),
    StateMachineErrorCtor(String, String),
    FnCall(String),
    BuiltinAssoc(String, String),
}

/// 静态检查收集的完整语义表，供 `codegen` 零歧义消费。
#[derive(Clone, Debug, Default)]
pub struct TypeInfo {
    pub units: HashMap<String, UnitDef>,
    pub unit_suffixes: HashMap<String, String>,
    pub structs: HashMap<String, StructDef>,
    pub enums: HashMap<String, EnumDef>,
    pub state_blocks: HashMap<String, StateBlockDef>,
    pub state_machines: HashMap<String, StateMachineDef>,
    pub fn_sigs: HashMap<String, (Vec<Ty>, Ty, Vec<String>)>,
    pub fn_reads: HashMap<String, Vec<String>>,
    pub effect_sigs: HashMap<String, HashMap<String, (Vec<Ty>, Ty)>>,
    pub expr_tys: HashMap<usize, Ty>,
    pub folded_consts: HashMap<usize, FoldedConst>,
    /// 标记哪几个 `ExprKind::MethodCall` 的 `expr.id` 实际为 `Effect.method(...)` 调用，并记录规范 `EffectId`。
    pub effect_calls: HashSet<usize>,
    pub resolved_effect_calls: HashMap<usize, String>,
    /// 记录表达式路径/调用/结构体字面量的规范目标，彻底消除多模块/状态机代码生成歧义。
    pub resolved_paths: HashMap<usize, ResolvedPathTarget>,
    /// 标记哪几个 `Match`（表达式 `expr.id` 或语句 `stmt.id`）作用于精化类型且无通配分支，需要生成 `_ => unreachable!`。
    pub refined_match_needs_fallback: HashSet<usize>,
    /// 标记哪几个 `Match`（表达式 `expr.id` 或语句 `stmt.id`）是作用于 Move 值的只读借用匹配（需发射 Edition 无关 `&(<pat>) + ref`）。
    pub readonly_matches: HashSet<usize>,
    /// 记录只读 `Match` 每个分支需要从 `&T` 重绑为值类型 `T` 的变量表 `(match_id, arm_idx) -> [(var_name, ty)]`。
    pub readonly_match_arm_rebinds: HashMap<(usize, usize), Vec<(String, Ty)>>,
    /// 标记 `let _: MoveTy = expr;` 对应的 `expr.id`，使后端发射全限定 `std::mem::drop::<T>(expr);`。
    pub move_drop_exprs: HashSet<usize>,
    /// 标记处于消费位的 Move 变量/状态字段/事件字段表达式 `expr.id`，后端不插 `.clone()`。
    pub move_consume_exprs: HashSet<usize>,
    /// 标记哪几个 `ExprKind::Binary` (`==`/`!=`) 作用于 Move 两侧，后端发射 `(&lhs) == (&rhs)`。
    pub move_eq_exprs: HashSet<usize>,
    /// 记录每个 `state machine` 解析后的状态字段与事件字段类型。
    pub sm_state_fields: HashMap<(String, String), HashMap<String, Ty>>,
    pub sm_event_fields: HashMap<(String, String), HashMap<String, Ty>>,
    /// 多模块/多包展示名与 Rust 零碰撞标识符映射（单文件模式下为空，沿用原生名称）。
    pub type_display: HashMap<String, String>,
    pub type_rust_names: HashMap<String, String>,
    pub sm_rust_names: HashMap<String, (String, String, String)>,
    pub fn_rust_names: HashMap<String, String>,
    pub effect_rust_names: HashMap<String, String>,
    pub effect_param_names: HashMap<String, String>,
}

impl TypeInfo {
    pub fn tables(&self) -> TypeTables<'_> {
        TypeTables {
            structs: &self.structs,
            enums: &self.enums,
            state_blocks: &self.state_blocks,
            state_machines: &self.state_machines,
        }
    }
}

/// 安全将 `(-)? u128` 折叠为 `i128`（完整支持 `i128::MIN = -(2^127)` 而绝不溢出）。
pub fn fold_signed_u128(neg: bool, raw: u128) -> Option<i128> {
    if neg {
        const ABS_I128_MIN: u128 = 1u128 << 127;
        if raw == ABS_I128_MIN {
            Some(i128::MIN)
        } else if raw < ABS_I128_MIN {
            Some(-(raw as i128))
        } else {
            None
        }
    } else if raw <= i128::MAX as u128 {
        Some(raw as i128)
    } else {
        None
    }
}

/// 按给定十进制精度 `scale` 解析无浮点十进制字面量为 `i64` 定点原始值。
pub fn parse_fixed_scaled_i64(
    neg: bool,
    int_part: &str,
    frac_part: &str,
    scale: u8,
) -> Result<i64, FixedLitError> {
    if frac_part.len() > scale as usize {
        return Err(FixedLitError::TooManyDecimals);
    }
    let int_val = int_part
        .parse::<u128>()
        .map_err(|_| FixedLitError::Overflow)?;
    let mut frac_val = if frac_part.is_empty() {
        0u128
    } else {
        frac_part
            .parse::<u128>()
            .map_err(|_| FixedLitError::Overflow)?
    };
    for _ in 0..(scale as usize - frac_part.len()) {
        frac_val = frac_val.checked_mul(10).ok_or(FixedLitError::Overflow)?;
    }
    let factor = 10u128.pow(scale as u32);
    let mag = int_val
        .checked_mul(factor)
        .and_then(|v| v.checked_add(frac_val))
        .ok_or(FixedLitError::Overflow)?;
    let signed = fold_signed_u128(neg, mag).ok_or(FixedLitError::Overflow)?;
    i64::try_from(signed).map_err(|_| FixedLitError::Overflow)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedLitError {
    TooManyDecimals,
    Overflow,
}
