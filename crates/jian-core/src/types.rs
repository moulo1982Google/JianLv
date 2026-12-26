//! 简律 (Jian) 静态类型系统、精确位宽整数、定点单位、冷热块、一等状态机、Trait/单态化与双层迭代器类型定义。

use crate::ast::{FnDecl, ModuleKind, ReceiverKind, Visibility};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

pub use jian_vm::abi::{
    sum_tag_bytes, IntWidth, MAX_CONTAINER_CAP, MAX_ENUM_VARIANTS, MAX_FIELDS_PER_RECORD,
    MAX_FIXED_SCALE, MAX_FIXED_STR_CAP, MAX_STACK_TYPE_BYTES,
};

/// 惰性迭代器组合子链最大嵌套深度上限。
pub const MAX_ITER_CHAIN_DEPTH: usize = 16;
/// 编译期泛型单态化递归深度上限。
pub const MAX_MONO_DEPTH: usize = 16;
/// 编译期泛型单态化最大总实例数上限。
pub const MAX_MONO_INSTANCES: usize = 1024;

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

/// 惰性迭代器管道种类：严格区分「拥有型一等值迭代器」与「借用型不可命名管道视图」。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IterPipeKind {
    /// `(start..end).iter()` / `(start..=end).iter()`：纯标量结构 `{ cur, end, done }`
    Range {
        width: IntWidth,
        inclusive: bool,
    },
    /// `arr.iter()`：借用型管道视图（非逃逸，禁入 LayoutTable 与泛型参数）
    ArrayRef {
        elem: Box<Ty>,
        cap: usize,
    },
    /// `sl.iter()`：借用型管道视图（非逃逸）
    SliceRef {
        elem: Box<Ty>,
    },
    /// `rb.iter()`：借用型管道视图（非逃逸，按 FIFO 序）
    RingBufRef {
        elem: Box<Ty>,
        cap: usize,
    },
    /// `list.iter()`：`std::hot::List<T>` 借用型管道视图（非逃逸，禁入 LayoutTable 与泛型参数）
    HotListRef {
        elem: Box<Ty>,
    },
    Take {
        inner: Box<IterPipeKind>,
    },
    Skip {
        inner: Box<IterPipeKind>,
    },
    StepBy {
        inner: Box<IterPipeKind>,
    },
    Filter {
        inner: Box<IterPipeKind>,
        pred_fn: String,
    },
    Map {
        inner: Box<IterPipeKind>,
        map_fn: String,
        out_ty: Box<Ty>,
    },
    Chain {
        first: Box<IterPipeKind>,
        second: Box<IterPipeKind>,
        elem: Box<Ty>,
    },
    /// 用户自定义 `impl Iterator for Struct/Enum` 嵌套进入组合子链
    UserOwned {
        ty: Box<Ty>,
        item: Box<Ty>,
    },
}

impl IterPipeKind {
    /// 是否包含任何借用容器源（`ArrayRef` / `SliceRef` / `RingBufRef` / `HotListRef`）。
    pub fn is_borrowed(&self) -> bool {
        match self {
            Self::ArrayRef { .. }
            | Self::SliceRef { .. }
            | Self::RingBufRef { .. }
            | Self::HotListRef { .. } => true,
            Self::Range { .. } | Self::UserOwned { .. } => false,
            Self::Take { inner }
            | Self::Skip { inner }
            | Self::StepBy { inner }
            | Self::Filter { inner, .. }
            | Self::Map { inner, .. } => inner.is_borrowed(),
            Self::Chain { first, second, .. } => first.is_borrowed() || second.is_borrowed(),
        }
    }

    /// 组合子链嵌套深度（基础源为 0，每套一层组合子 +1）。
    pub fn depth(&self) -> usize {
        match self {
            Self::Range { .. }
            | Self::ArrayRef { .. }
            | Self::SliceRef { .. }
            | Self::RingBufRef { .. }
            | Self::HotListRef { .. }
            | Self::UserOwned { .. } => 0,
            Self::Take { inner }
            | Self::Skip { inner }
            | Self::StepBy { inner }
            | Self::Filter { inner, .. }
            | Self::Map { inner, .. } => 1 + inner.depth(),
            Self::Chain { first, second, .. } => 1 + first.depth().max(second.depth()),
        }
    }

    /// 产出元素 `Item` 的静态类型。
    pub fn item_ty(&self) -> Ty {
        match self {
            Self::Range { width, .. } => Ty::Int {
                width: *width,
                range: None,
            },
            Self::ArrayRef { elem, .. }
            | Self::SliceRef { elem }
            | Self::RingBufRef { elem, .. }
            | Self::HotListRef { elem }
            | Self::Chain { elem, .. } => (**elem).clone(),
            Self::Take { inner }
            | Self::Skip { inner }
            | Self::StepBy { inner }
            | Self::Filter { inner, .. } => inner.item_ty(),
            Self::Map { out_ty, .. } => (**out_ty).clone(),
            Self::UserOwned { item, .. } => (**item).clone(),
        }
    }

    /// 确定性规范键（用于 LayoutTable 缓存、合成 `__iter_next_*` 命名与单态化去重）。
    pub fn canon_key(&self) -> String {
        match self {
            Self::Range { width, inclusive } => {
                let tag = if *inclusive { "incl" } else { "excl" };
                format!("__iter_range_{}_{tag}", width.jian_name())
            }
            Self::ArrayRef { elem, cap } => {
                format!("__iter_arrref_{}_{cap}", elem.target_type_key())
            }
            Self::SliceRef { elem } => format!("__iter_sliceref_{}", elem.target_type_key()),
            Self::RingBufRef { elem, cap } => {
                format!("__iter_rbref_{}_{cap}", elem.target_type_key())
            }
            Self::HotListRef { elem } => {
                format!("__iter_hotlistref_{}", elem.target_type_key())
            }
            Self::Take { inner } => format!("__iter_take_({})", inner.canon_key()),
            Self::Skip { inner } => format!("__iter_skip_({})", inner.canon_key()),
            Self::StepBy { inner } => format!("__iter_step_({})", inner.canon_key()),
            Self::Filter { inner, pred_fn } => {
                format!("__iter_filter_({},{pred_fn})", inner.canon_key())
            }
            Self::Map { inner, map_fn, .. } => {
                format!("__iter_map_({},{map_fn})", inner.canon_key())
            }
            Self::Chain { first, second, .. } => {
                format!("__iter_chain_({},{})", first.canon_key(), second.canon_key())
            }
            Self::UserOwned { ty, .. } => format!("__iter_user_({})", ty.target_type_key()),
        }
    }

    /// 仅对拥有型一等值迭代器返回合成结构体字段列表（`UserOwned` 返回 `None`，直接复用原类型布局）。
    pub fn owned_struct_fields(&self) -> Option<Vec<(String, Ty)>> {
        if self.is_borrowed() {
            return None;
        }
        match self {
            Self::Range { width, .. } => Some(vec![
                (
                    "cur".to_string(),
                    Ty::Int {
                        width: *width,
                        range: None,
                    },
                ),
                (
                    "end".to_string(),
                    Ty::Int {
                        width: *width,
                        range: None,
                    },
                ),
                ("done".to_string(), Ty::Bool),
            ]),
            Self::Take { inner } => Some(vec![
                ("inner".to_string(), inner.as_owned_field_ty()),
                ("rem".to_string(), Ty::u64()),
            ]),
            Self::Skip { inner } => Some(vec![
                ("inner".to_string(), inner.as_owned_field_ty()),
                ("to_skip".to_string(), Ty::u64()),
                ("skipped".to_string(), Ty::Bool),
            ]),
            Self::StepBy { inner } => Some(vec![
                ("inner".to_string(), inner.as_owned_field_ty()),
                ("step".to_string(), Ty::u64()),
                ("started".to_string(), Ty::Bool),
            ]),
            Self::Filter { inner, .. } | Self::Map { inner, .. } => {
                Some(vec![("inner".to_string(), inner.as_owned_field_ty())])
            }
            Self::Chain { first, second, .. } => Some(vec![
                ("first".to_string(), first.as_owned_field_ty()),
                ("second".to_string(), second.as_owned_field_ty()),
                ("on_second".to_string(), Ty::Bool),
            ]),
            Self::UserOwned { .. }
            | Self::ArrayRef { .. }
            | Self::SliceRef { .. }
            | Self::RingBufRef { .. }
            | Self::HotListRef { .. } => None,
        }
    }

    /// 作为父拥有型组合子字段时的真实 `Ty`（`UserOwned` 展开为原用户类型，其余为 `Ty::Iter`）。
    pub fn as_owned_field_ty(&self) -> Ty {
        match self {
            Self::UserOwned { ty, .. } => (**ty).clone(),
            other => Ty::Iter(Box::new(other.clone())),
        }
    }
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
    /// `std::hot::StrBuf` 托管堆句柄（仅限 `ModuleKind::Hotfix`）
    HotStrBuf,
    /// `std::hot::List<T>` 托管堆句柄（仅限 `ModuleKind::Hotfix`）
    HotList(Box<Ty>),
    /// `std::hot::Map<K, V>` 托管堆句柄（仅限 `ModuleKind::Hotfix`）
    HotMap(Box<Ty>, Box<Ty>),
    /// `std::hot::Set<T>` 托管堆句柄（仅限 `ModuleKind::Hotfix`）
    HotSet(Box<Ty>),
    /// `std::hot::Json` 托管堆句柄（仅限 `ModuleKind::Hotfix`）
    HotJson,
    /// 受限泛型函数声明处检查用的类型参数占位（单态化展开后 100% 消除）。
    TypeParam {
        name: String,
        bound_trait: String,
        assoc_eq: Option<(String, Box<Ty>)>,
    },
    /// 泛型参数关联类型投影 `T::Assoc`（单态化展开后替换为具体绑定类型）。
    AssocProj {
        param: String,
        trait_key: String,
        assoc: String,
    },
    /// 双层惰性迭代器（拥有型值迭代器或借用型不可命名管道视图）。
    Iter(Box<IterPipeKind>),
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

    pub const fn u8() -> Self {
        Self::Int {
            width: IntWidth::U8,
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

    /// 生成去精化后的确定性规范类型键（供全局 `impl` Coherence 索引与单态化命名）。
    pub fn target_type_key(&self) -> String {
        match self.strip_refinement() {
            Self::Unit => "Unit".to_string(),
            Self::Bool => "Bool".to_string(),
            Self::Str => "Str".to_string(),
            Self::Int { width, .. } => width.jian_name().to_string(),
            Self::Fixed { name, .. } => format!("Fixed:{name}"),
            Self::Bps { .. } => "Bps".to_string(),
            Self::Struct(k) => format!("Struct:{k}"),
            Self::Enum(k) => format!("Enum:{k}"),
            Self::StateBlock(k) => format!("State:{k}"),
            Self::StateView(k) => format!("StateView:{k}"),
            Self::StateMachine(k) => format!("SM:{k}"),
            Self::StateMachineEvent(k) => format!("SMEvent:{k}"),
            Self::StateMachineError(k) => format!("SMErr:{k}"),
            Self::Option(i) => format!("Option<{}>", i.target_type_key()),
            Self::Result(o, e) => format!("Result<{},{}>", o.target_type_key(), e.target_type_key()),
            Self::Array(e, n) => format!("Array<{};{n}>", e.target_type_key()),
            Self::Slice(e) => format!("Slice<{}>", e.target_type_key()),
            Self::FixedStr(n) => format!("FixedStr<{n}>"),
            Self::RingBuf(e, n) => format!("RingBuf<{};{n}>", e.target_type_key()),
            Self::HotStrBuf => "HotStrBuf".to_string(),
            Self::HotList(e) => format!("HotList<{}>", e.target_type_key()),
            Self::HotMap(k, v) => format!("HotMap<{},{}>", k.target_type_key(), v.target_type_key()),
            Self::HotSet(e) => format!("HotSet<{}>", e.target_type_key()),
            Self::HotJson => "HotJson".to_string(),
            Self::TypeParam { name, .. } => format!("TP:{name}"),
            Self::AssocProj { param, assoc, .. } => format!("AP:{param}::{assoc}"),
            Self::Iter(p) => p.canon_key(),
            Self::Never => "Never".to_string(),
        }
    }

    /// 剥离顶层标量精化区间，保留基础类型。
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

    /// 递归剥离自身及所有容器（`Option`/`Result`/`Array`/`Slice`/`RingBuf`）内嵌的标量精化区间。
    pub fn strip_refinement_deep(&self) -> Self {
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
            Self::Option(inner) => Self::Option(Box::new(inner.strip_refinement_deep())),
            Self::Result(ok, err) => Self::Result(
                Box::new(ok.strip_refinement_deep()),
                Box::new(err.strip_refinement_deep()),
            ),
            Self::Array(elem, n) => Self::Array(Box::new(elem.strip_refinement_deep()), *n),
            Self::Slice(elem) => Self::Slice(Box::new(elem.strip_refinement_deep())),
            Self::RingBuf(elem, n) => Self::RingBuf(Box::new(elem.strip_refinement_deep()), *n),
            Self::HotList(elem) => Self::HotList(Box::new(elem.strip_refinement_deep())),
            Self::HotMap(k, v) => Self::HotMap(
                Box::new(k.strip_refinement_deep()),
                Box::new(v.strip_refinement_deep()),
            ),
            Self::HotSet(elem) => Self::HotSet(Box::new(elem.strip_refinement_deep())),
            other => other.clone(),
        }
    }

    /// 检查类型自身或直接内嵌容器是否携带标量精化区间（不跨入具名 `struct`/`enum`/`state` 内部字段）。
    pub fn contains_inline_refinement(&self) -> bool {
        match self {
            Self::Int { range, .. } | Self::Fixed { range, .. } => range.is_some(),
            Self::Bps { min, max } => *min != i64::MIN || *max != i64::MAX,
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _)
            | Self::HotList(inner)
            | Self::HotSet(inner) => inner.contains_inline_refinement(),
            Self::Result(ok, err) | Self::HotMap(ok, err) => {
                ok.contains_inline_refinement() || err.contains_inline_refinement()
            }
            _ => false,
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
            | Self::RingBuf(inner, _)
            | Self::HotList(inner)
            | Self::HotSet(inner) => inner.contains_refinement_inner(tables, visiting, memo),
            Self::Result(ok, err) | Self::HotMap(ok, err) => {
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
            Self::Iter(p) if p.is_borrowed() => true,
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::RingBuf(inner, _)
            | Self::HotList(inner)
            | Self::HotSet(inner) => inner.contains_slice_inner(tables, visiting, memo),
            Self::Result(ok, err) | Self::HotMap(ok, err) => {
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
            | Self::RingBuf(inner, _)
            | Self::HotList(inner)
            | Self::HotSet(inner) => inner.contains_state_view_inner(tables, visiting, memo),
            Self::Result(ok, err) | Self::HotMap(ok, err) => {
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
            Self::Iter(p) => {
                if let Some(fields) = p.owned_struct_fields() {
                    fields
                        .iter()
                        .any(|(_, t)| t.contains_state_or_sm_inner(tables, visiting, memo))
                } else if let IterPipeKind::UserOwned { ty, .. } = p.as_ref() {
                    ty.contains_state_or_sm_inner(tables, visiting, memo)
                } else {
                    false
                }
            }
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _)
            | Self::HotList(inner)
            | Self::HotSet(inner) => inner.contains_state_or_sm_inner(tables, visiting, memo),
            Self::Result(ok, err) | Self::HotMap(ok, err) => {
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

    /// 递归检查类型是否直接或间接包含 `std::hot` 隔离托管堆句柄。
    pub fn contains_hot_handle(&self, tables: TypeTables<'_>) -> bool {
        self.contains_hot_handle_inner(tables, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_hot_handle_inner(
        &self,
        tables: TypeTables<'_>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::HotStrBuf
            | Self::HotList(_)
            | Self::HotMap(_, _)
            | Self::HotSet(_)
            | Self::HotJson => true,
            Self::Iter(p) => match p.as_ref() {
                IterPipeKind::HotListRef { .. } => true,
                IterPipeKind::UserOwned { ty, .. } => {
                    ty.contains_hot_handle_inner(tables, visiting, memo)
                }
                _ => p.owned_struct_fields().is_some_and(|fs| {
                    fs.iter()
                        .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo))
                }),
            },
            Self::Option(inner)
            | Self::Array(inner, _)
            | Self::Slice(inner)
            | Self::RingBuf(inner, _) => inner.contains_hot_handle_inner(tables, visiting, memo),
            Self::Result(ok, err) => {
                ok.contains_hot_handle_inner(tables, visiting, memo)
                    || err.contains_hot_handle_inner(tables, visiting, memo)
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
                        .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo))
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
                        .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo))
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
                            .any(|t| t.contains_hot_handle_inner(tables, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo)),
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
                            .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo))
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
                            .any(|(_, t)| t.contains_hot_handle_inner(tables, visiting, memo))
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
            Self::Str
            | Self::Slice(_)
            | Self::StateView(_)
            | Self::StateMachineError(_)
            | Self::HotStrBuf
            | Self::HotList(_)
            | Self::HotMap(_, _)
            | Self::HotSet(_)
            | Self::HotJson => true,
            Self::Iter(p) => {
                if p.is_borrowed() {
                    true
                } else if let Some(fields) = p.owned_struct_fields() {
                    fields
                        .iter()
                        .any(|(_, t)| t.contains_non_cold_inner(tables, visiting, memo))
                } else if let IterPipeKind::UserOwned { ty, .. } = p.as_ref() {
                    ty.contains_non_cold_inner(tables, visiting, memo)
                } else {
                    false
                }
            }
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
            Self::TypeParam { .. }
            | Self::AssocProj { .. }
            | Self::HotStrBuf
            | Self::HotList(_)
            | Self::HotMap(_, _)
            | Self::HotSet(_)
            | Self::HotJson => OwnershipKind::MoveCloneable,
            Self::Iter(p) => {
                if p.is_borrowed() {
                    OwnershipKind::ValueCopy
                } else if let Some(fields) = p.owned_struct_fields() {
                    fields
                        .iter()
                        .fold(OwnershipKind::MoveCloneable, |acc, (_, t)| {
                            acc.combine(t.ownership_kind_inner(tables, visiting, memo))
                        })
                } else if let IterPipeKind::UserOwned { ty, .. } = p.as_ref() {
                    OwnershipKind::MoveCloneable
                        .combine(ty.ownership_kind_inner(tables, visiting, memo))
                } else {
                    OwnershipKind::MoveCloneable
                }
            }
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
            Self::TypeParam { .. } | Self::AssocProj { .. } => (8, 8),
            Self::Iter(p) => {
                if p.is_borrowed() {
                    (16, 8)
                } else if let Some(fields) = p.owned_struct_fields() {
                    Self::layout_fields(&fields, tables, visiting, memo)
                } else if let IterPipeKind::UserOwned { ty, .. } = p.as_ref() {
                    ty.static_layout_inner(tables, visiting, memo)
                } else {
                    (0, 1)
                }
            }
            Self::Bool => (1, 1),
            Self::Str => (24, 8),
            Self::Int { width, .. } => {
                let sz = width.byte_size();
                (sz, sz)
            }
            Self::Fixed { .. }
            | Self::Bps { .. }
            | Self::StateView(_)
            | Self::HotStrBuf
            | Self::HotList(_)
            | Self::HotMap(_, _)
            | Self::HotSet(_)
            | Self::HotJson => (8, 8),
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
            Self::HotStrBuf => "StrBuf".to_string(),
            Self::HotList(elem) => format!("List<{}>", elem.display_with(display_map)),
            Self::HotMap(k, v) => format!(
                "Map<{}, {}>",
                k.display_with(display_map),
                v.display_with(display_map)
            ),
            Self::HotSet(elem) => format!("Set<{}>", elem.display_with(display_map)),
            Self::HotJson => "Json".to_string(),
            Self::TypeParam { name, .. } => name.clone(),
            Self::AssocProj { param, assoc, .. } => format!("{param}::{assoc}"),
            Self::Iter(p) => {
                let item_disp = p.item_ty().display_with(display_map);
                if p.is_borrowed() {
                    format!("BorrowedIter<Item = {item_disp}>")
                } else {
                    format!("Iter<Item = {item_disp}>")
                }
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
    /// 顶层常量引用（规范常量键）
    ConstRef(String),
    /// 类型关联常量 `T::BYTES_LEN`
    TypeBytesLen(Ty),
    /// 单态化后的具体函数调用键
    MonoFnCall(String),
    /// `std::hot` 内置托管容器构造器（`HotTypeKind`, 构造器方法名）
    StdHotCtor(crate::std_hot::HotTypeKind, String),
}

/// 特征方法静态定义。
#[derive(Clone, Debug)]
pub struct TraitMethodDef {
    pub name: String,
    pub receiver: ReceiverKind,
    pub params: Vec<Ty>,
    pub ret_ty: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 特征静态定义（含内置 6 大特征与用户 `trait`）。
#[derive(Clone, Debug)]
pub struct TraitDef {
    pub canonical_key: String,
    pub name: String,
    pub pkg_id: usize,
    pub vis: Visibility,
    pub is_builtin: bool,
    pub derive_only: bool,
    pub assoc_types: Vec<String>,
    pub methods: BTreeMap<String, TraitMethodDef>,
}

/// 单个 `impl` 方法的静态语义元数据。
#[derive(Clone, Debug)]
pub struct ImplMethodInfo {
    pub fn_key: String,
    pub name: String,
    pub receiver: ReceiverKind,
    pub params: Vec<Ty>,
    pub ret_ty: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 单个 `impl Trait for Target` 块的全局注册元数据。
#[derive(Clone, Debug)]
pub struct ImplDef {
    pub trait_key: String,
    pub target_ty: Ty,
    pub target_key: String,
    pub pkg_id: usize,
    pub mod_id: usize,
    pub module_kind: ModuleKind,
    pub is_derived: bool,
    pub assoc_types: BTreeMap<String, Ty>,
    pub methods: BTreeMap<String, ImplMethodInfo>,
    /// 指向对应模块 `Program.items` 中 `Item::Impl` 的 `(mod_id, item_idx)`（派生/内置为 `None`）。
    pub ast_loc: Option<(usize, usize)>,
}

/// 受限泛型函数的类型参数元数据。
#[derive(Clone, Debug)]
pub struct GenericFnParamDef {
    pub name: String,
    pub bound_trait: String,
    pub assoc_eq: Option<(String, Ty)>,
}

/// 受限泛型函数模板元数据。
#[derive(Clone, Debug)]
pub struct GenericFnDef {
    pub canonical_key: String,
    pub mod_id: usize,
    pub item_idx: usize,
    pub file: String,
    pub key_prefix: String,
    pub module_kind: ModuleKind,
    pub type_params: Vec<GenericFnParamDef>,
    pub param_tys: Vec<Ty>,
    pub ret_ty: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 工作表单态化后生成的独立具体函数（深拷贝 AST 并重编号全部 `Expr.id` / `Match.id`，与普通 `FnDecl` 100% 同构）。
#[derive(Clone, Debug)]
pub struct MonoFnDecl {
    pub mono_key: String,
    pub template_key: String,
    pub mod_id: usize,
    pub key_prefix: String,
    pub file: String,
    pub module_kind: ModuleKind,
    pub decl: FnDecl,
    pub param_tys: Vec<Ty>,
    pub ret_ty: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 惰性迭代器操作类别（入口、组合子、终端消费者）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IterMethodOp {
    EnterRange,
    EnterArray,
    EnterSlice,
    EnterRingBuf,
    EnterHotList,
    Take,
    Skip,
    StepBy,
    Filter(String),
    Map(String),
    Chain,
    Next,
    Count,
    Sum,
    Any(String),
    All(String),
    Find(String),
    Fold(String),
}

/// 方法调用或限定特征方法调用的精确决议目标（供 `mir.rs` 零歧义降级）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedMethodTarget {
    ImplMethod {
        trait_key: String,
        fn_key: String,
        receiver: ReceiverKind,
        target_ty: Ty,
    },
    GenericTraitMethod {
        param_name: String,
        trait_key: String,
        method_name: String,
        receiver: ReceiverKind,
    },
    BuiltinDeriveOp {
        trait_key: String,
        method_name: String,
        target_ty: Ty,
    },
    IterOp {
        op: IterMethodOp,
        pipe: IterPipeKind,
    },
}

/// `format(...)` 单个实参的编译期降级策略。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatArgMode {
    /// 内置可显示类型或 `@derive(Debug)`：走 `LayoutDebug (aux=1)` Display 模式（顶层 `Str`/`FixedStr` 去引号）。
    LayoutDisplay(Ty),
    /// 用户手写 `impl Debug`：直接调用其自定义 `debug_str(self) -> Str`。
    CustomDebugCall { fn_key: String, target_ty: Ty },
}

/// `format(...)` 解析与校验后的编译期降级计划。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatPlan {
    pub literals: Vec<String>,
    pub args: Vec<FormatArgMode>,
}

/// 顶层常量静态定义与沙盒求值产物。
#[derive(Clone, Debug)]
pub struct ConstDef {
    pub canonical_key: String,
    pub name: String,
    pub mod_id: usize,
    pub vis: Visibility,
    pub ty: Ty,
    pub evaluated: Option<jian_vm::vm::HostVal>,
}

/// 将结构化 `HostVal` 按确定性小端编码写入字节流（供 `export_abi_hash` V3 纳入 `pub const` 值指纹）。
pub fn encode_host_val_canonical(val: &jian_vm::vm::HostVal, out: &mut Vec<u8>) {
    use jian_vm::vm::HostVal;
    match val {
        HostVal::Unit => out.push(0),
        HostVal::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        HostVal::I8(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::I16(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::I32(v) => {
            out.push(4);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::I64(v) => {
            out.push(5);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::I128(v) => {
            out.push(6);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::U8(v) => {
            out.push(7);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::U16(v) => {
            out.push(8);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::U32(v) => {
            out.push(9);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::U64(v) => {
            out.push(10);
            out.extend_from_slice(&v.to_le_bytes());
        }
        HostVal::Str(s) => {
            out.push(11);
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        HostVal::FixedStr(s) => {
            out.push(12);
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        HostVal::Bytes(b) => {
            out.push(13);
            out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            out.extend_from_slice(b);
        }
        HostVal::SliceBytes {
            elem_stride,
            len,
            data,
        } => {
            out.push(14);
            out.extend_from_slice(&(*elem_stride as u64).to_le_bytes());
            out.extend_from_slice(&(*len as u64).to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(data);
        }
        HostVal::Record(fields) => {
            out.push(15);
            out.extend_from_slice(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                encode_host_val_canonical(f, out);
            }
        }
        HostVal::Sum { tag, fields } => {
            out.push(16);
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                encode_host_val_canonical(f, out);
            }
        }
        HostVal::Array(elems) => {
            out.push(17);
            out.extend_from_slice(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                encode_host_val_canonical(e, out);
            }
        }
        HostVal::RingBuf(elems) => {
            out.push(18);
            out.extend_from_slice(&(elems.len() as u64).to_le_bytes());
            for e in elems {
                encode_host_val_canonical(e, out);
            }
        }
        HostVal::HotHandle(h) => {
            out.push(19);
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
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
    /// 标记哪几个规范函数键为 `async fn`。
    pub fn_async: HashSet<String>,
    pub effect_sigs: HashMap<String, HashMap<String, (Vec<Ty>, Ty)>>,
    /// 标记哪几个 `(canonical_effect_key, method_name)` 为 `async` 效应方法。
    pub effect_async_methods: HashSet<(String, String)>,
    /// 记录每个 `ExprKind::With`（按 `expr.id`）解析后的规范 `Effect` 键。
    pub resolved_with_effects: HashMap<usize, String>,
    /// 记录每个 `ExprKind::With`（按 `expr.id`）确定性排序后的只读标量/`Str` 捕获变量列表。
    pub with_captures: HashMap<usize, Vec<(String, Ty)>>,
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
    /// Step 3B：特征表、全局 Coherence `impl` 表与方法定位表。
    pub traits: HashMap<String, TraitDef>,
    pub impls: HashMap<(String, String), ImplDef>,
    pub impl_method_locs: HashMap<String, (usize, usize, usize)>,
    /// Step 3B：泛型函数模板与工作表单态化产出的具体函数列表。
    pub generic_fns: HashMap<String, GenericFnDef>,
    pub mono_fn_decls: Vec<MonoFnDecl>,
    /// Step 3B：方法调用 / 限定特征调用 / 迭代器操作精确目标映射（按 `expr.id` 索引）。
    pub resolved_methods: HashMap<usize, ResolvedMethodTarget>,
    /// Step 3B：类型白名单派生记录（`type_canonical_key -> {"Eq", "Clone", ...}`）。
    pub derived_traits: HashMap<String, BTreeSet<String>>,
    /// Step 3B：需要合成 `__iter_next_*` 函数的拥有型一等值迭代器注册表（按规范键有序）。
    pub owned_iter_types: BTreeMap<String, IterPipeKind>,
    /// Step 3B：`format(...)` 按 `expr.id` 索引的模板分段与实参降级计划。
    pub format_plans: HashMap<usize, FormatPlan>,
    /// Step 3B：数组重复 `[init; CAP]` 经静态解析后的常量容量表（按 `expr.id` 索引）。
    pub resolved_const_caps: HashMap<usize, usize>,
    /// Step 3B：顶层 `const` 静态定义与沙盒求值结果表（按规范常量键索引）。
    pub const_defs: HashMap<String, ConstDef>,
    /// Step 3B：顶层 `const fn` 规范函数键集合。
    pub const_fns: HashSet<String>,
    /// Step 3B：`embed_bytes("...")` 按 `expr.id` 缓存的原始字节流。
    pub embedded_bytes: HashMap<usize, Vec<u8>>,
    /// Step 3B：`embed_str("...")` 按 `expr.id` 缓存的原始 UTF-8 字符串（不篡改 LF/CRLF）。
    pub embedded_strs: HashMap<usize, String>,
    /// Step 3B：`match` 模式中解析出的常量值表（按 `(file, line, col, len)` 精确定位，支持 `CONST`/`-CONST`/`alias::CONST`）。
    pub resolved_pattern_consts: HashMap<(String, usize, usize, usize), (Ty, jian_vm::vm::HostVal)>,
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
