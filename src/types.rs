//! 简律 (Jian) Step 1A 语义类型系统与检查产物 (`TypeInfo`)。
//!
//! 本模块由 `checker` 构建并交由 `codegen` 直接消费，确保前后端类型推导、
//! 常量折叠与安全门禁 100% 单一真源，杜绝重复推导引发的漂移。

use std::collections::{HashMap, HashSet};
use std::fmt;

/// 静态栈值/容器总尺寸硬上限（256 KB，防止 Windows 1MB 默认线程栈溢出）。
pub const MAX_STACK_TYPE_BYTES: usize = 262_144;
/// `Array<T, N>` 与 `RingBuf<T, N>` 单层元素数量上限。
pub const MAX_CONTAINER_CAP: usize = 65_536;
/// `FixedStr<N>` 字节容量上限。
pub const MAX_FIXED_STR_CAP: usize = 4_096;
/// `Fixed<scale = S>` 允许的最大十进制小数位。
pub const MAX_FIXED_SCALE: u8 = 12;

/// 精确位宽整数枚举（`Int` 为 `I64` 的严格别名）。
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

    /// 校验 `src -> self` 是否为数学上 100% 无损扩宽。
    pub const fn is_lossless_from(self, src: Self) -> bool {
        if self as u8 == src as u8 {
            return true;
        }
        matches!(
            (src, self),
            (Self::I8, Self::I16 | Self::I32 | Self::I64 | Self::I128)
                | (Self::I16, Self::I32 | Self::I64 | Self::I128)
                | (Self::I32, Self::I64 | Self::I128)
                | (Self::I64, Self::I128)
                | (
                    Self::U8,
                    Self::U16 | Self::U32 | Self::U64 | Self::I16 | Self::I32 | Self::I64 | Self::I128
                )
                | (
                    Self::U16,
                    Self::U32 | Self::U64 | Self::I32 | Self::I64 | Self::I128
                )
                | (Self::U32, Self::U64 | Self::I64 | Self::I128)
                | (Self::U64, Self::I128)
        )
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

/// 已解析语义类型。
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
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Array(Box<Ty>, usize),
    Slice(Box<Ty>),
    FixedStr(usize),
    RingBuf(Box<Ty>, usize),
    Never,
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

    /// 剥离精化区间，返回对应基类型（用于二元运算与 `match` 模式字面量期望类型传播）。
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
        matches!(
            self,
            Self::Int { range: Some(_), .. }
                | Self::Fixed { range: Some(_), .. }
                | Self::Bps { .. }
        )
    }

    /// 判定类型是否支持 `< <= > >=` 序比较（仅限精确整数、同单位 `Fixed`、`Bps`）。
    pub fn is_ordered_scalar(&self) -> bool {
        matches!(self, Self::Int { .. } | Self::Fixed { .. } | Self::Bps { .. })
    }

    /// 归纳谓词：判断类型（含嵌套于 `Option`/`Result`/`Struct`/`Enum` 内）是否包含精化区间。
    pub fn contains_refinement(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
    ) -> bool {
        self.contains_refinement_inner(structs, enums, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_refinement_inner(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Int { range: Some(_), .. }
            | Self::Fixed { range: Some(_), .. }
            | Self::Bps { .. } => true,
            Self::Option(inner) | Self::Array(inner, _) | Self::RingBuf(inner, _) => {
                inner.contains_refinement_inner(structs, enums, visiting, memo)
            }
            Self::Result(ok, err) => {
                ok.contains_refinement_inner(structs, enums, visiting, memo)
                    || err.contains_refinement_inner(structs, enums, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let hit = structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, fty)| fty.contains_refinement_inner(structs, enums, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, hit);
                hit
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let hit = enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_refinement_inner(structs, enums, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs.iter().any(|(_, t)| {
                            t.contains_refinement_inner(structs, enums, visiting, memo)
                        }),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, hit);
                hit
            }
            _ => false,
        }
    }

    /// 归纳谓词：判断类型是否直接或间接包含非逃逸视图 `Slice<T>`（带记忆化，严格 `O(V + E)`）。
    pub fn contains_slice(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
    ) -> bool {
        self.contains_slice_inner(structs, enums, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_slice_inner(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Slice(_) => true,
            Self::Option(inner) | Self::Array(inner, _) | Self::RingBuf(inner, _) => {
                inner.contains_slice_inner(structs, enums, visiting, memo)
            }
            Self::Result(ok, err) => {
                ok.contains_slice_inner(structs, enums, visiting, memo)
                    || err.contains_slice_inner(structs, enums, visiting, memo)
            }
            Self::Struct(name) => {
                let key = format!("S:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let hit = structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, fty)| fty.contains_slice_inner(structs, enums, visiting, memo))
                });
                visiting.remove(&key);
                memo.insert(key, hit);
                hit
            }
            Self::Enum(name) => {
                let key = format!("E:{name}");
                if let Some(&cached) = memo.get(&key) {
                    return cached;
                }
                if !visiting.insert(key.clone()) {
                    return false;
                }
                let hit = enums.get(name).is_some_and(|ed| {
                    ed.variants.iter().any(|v| match &v.kind {
                        EnumVariantDefKind::Unit => false,
                        EnumVariantDefKind::Tuple(ts) => ts
                            .iter()
                            .any(|t| t.contains_slice_inner(structs, enums, visiting, memo)),
                        EnumVariantDefKind::Struct(fs) => fs
                            .iter()
                            .any(|(_, t)| t.contains_slice_inner(structs, enums, visiting, memo)),
                    })
                });
                visiting.remove(&key);
                memo.insert(key, hit);
                hit
            }
            _ => false,
        }
    }

    /// 归纳谓词：判断类型是否直接或通过结构体字段间接包含 `Array<T, N>`（用于识别可派生 `Slice<T>` 的底层数组根）。
    pub fn contains_array(&self, structs: &HashMap<String, StructDef>) -> bool {
        self.contains_array_inner(structs, &mut HashSet::new(), &mut HashMap::new())
    }

    fn contains_array_inner(
        &self,
        structs: &HashMap<String, StructDef>,
        visiting: &mut HashSet<String>,
        memo: &mut HashMap<String, bool>,
    ) -> bool {
        match self {
            Self::Array(_, _) => true,
            Self::Struct(name) => {
                if let Some(&cached) = memo.get(name) {
                    return cached;
                }
                if !visiting.insert(name.clone()) {
                    return false;
                }
                let hit = structs.get(name).is_some_and(|sd| {
                    sd.fields
                        .iter()
                        .any(|(_, fty)| fty.contains_array_inner(structs, visiting, memo))
                });
                visiting.remove(name);
                memo.insert(name.clone(), hit);
                hit
            }
            _ => false,
        }
    }

    /// 判断类型是否为局部绑定/形参允许的视图形态（仅裸 `Slice<T>` 或单层 `Option<Slice<T>>`，且内层 `T` 不含 `Slice`）。
    pub fn is_valid_local_slice_type(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
    ) -> bool {
        match self {
            Self::Slice(inner) => !inner.contains_slice(structs, enums),
            Self::Option(inner) => match inner.as_ref() {
                Self::Slice(elem) => !elem.contains_slice(structs, enums),
                _ => !self.contains_slice(structs, enums),
            },
            _ => !self.contains_slice(structs, enums),
        }
    }

    /// 判断类型在生成的 Rust 代码中是否实现了 `Copy`（无需在读取处额外插入 `.clone()`）。
    pub fn is_rust_copy(&self) -> bool {
        matches!(
            self,
            Self::Unit
                | Self::Bool
                | Self::Int { .. }
                | Self::Fixed { .. }
                | Self::Bps { .. }
                | Self::Slice(_)
                | Self::FixedStr(_)
                | Self::Never
        )
    }

    /// 按保守 `(size, align)` 对齐规则估算静态栈字节占用（带记忆化，严格 `O(V + E)`，防菱形 DAG 卡死与对齐低估）。
    pub fn static_size_bytes(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
    ) -> usize {
        self.static_layout_inner(structs, enums, &mut HashSet::new(), &mut HashMap::new())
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

    fn static_layout_inner(
        &self,
        structs: &HashMap<String, StructDef>,
        enums: &HashMap<String, EnumDef>,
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
            Self::Fixed { .. } | Self::Bps { .. } => (8, 8),
            Self::Slice(_) => (16, 8),
            Self::FixedStr(n) => (Self::align_up(n.saturating_add(8), 8), 8),
            Self::Option(inner) => {
                let (isz, ialign) = inner.static_layout_inner(structs, enums, visiting, memo);
                let align = ialign.max(1);
                let tag_padded = Self::align_up(1, align);
                (Self::align_up(tag_padded.saturating_add(isz), align), align)
            }
            Self::Result(ok, err) => {
                let (osz, oal) = ok.static_layout_inner(structs, enums, visiting, memo);
                let (esz, eal) = err.static_layout_inner(structs, enums, visiting, memo);
                let align = oal.max(eal).max(1);
                let tag_padded = Self::align_up(1, align);
                let payload = osz.max(esz);
                (Self::align_up(tag_padded.saturating_add(payload), align), align)
            }
            Self::Array(elem, n) => {
                let (esz, eal) = elem.static_layout_inner(structs, enums, visiting, memo);
                let stride = Self::align_up(esz, eal);
                (stride.saturating_mul(*n), eal)
            }
            Self::RingBuf(elem, n) => {
                // 底层为 `[Option<T>; N]` + `head: usize` + `len: usize`
                let (osz, oal) =
                    Self::Option(elem.clone()).static_layout_inner(structs, enums, visiting, memo);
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
                let layout = structs.get(name).map_or((0, 1), |sd| {
                    let mut offset = 0usize;
                    let mut max_align = 1usize;
                    for (_, t) in &sd.fields {
                        let (fsz, fal) = t.static_layout_inner(structs, enums, visiting, memo);
                        max_align = max_align.max(fal);
                        offset = Self::align_up(offset, fal).saturating_add(fsz);
                    }
                    (Self::align_up(offset, max_align), max_align)
                });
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
                let layout = enums.get(name).map_or((0, 1), |ed| {
                    let mut max_payload = 0usize;
                    let mut max_align = 1usize;
                    for v in &ed.variants {
                        let (vsz, val) = match &v.kind {
                            EnumVariantDefKind::Unit => (0, 1),
                            EnumVariantDefKind::Tuple(ts) => {
                                let mut off = 0usize;
                                let mut ma = 1usize;
                                for t in ts {
                                    let (fsz, fal) =
                                        t.static_layout_inner(structs, enums, visiting, memo);
                                    ma = ma.max(fal);
                                    off = Self::align_up(off, fal).saturating_add(fsz);
                                }
                                (Self::align_up(off, ma), ma)
                            }
                            EnumVariantDefKind::Struct(fs) => {
                                let mut off = 0usize;
                                let mut ma = 1usize;
                                for (_, t) in fs {
                                    let (fsz, fal) =
                                        t.static_layout_inner(structs, enums, visiting, memo);
                                    ma = ma.max(fal);
                                    off = Self::align_up(off, fal).saturating_add(fsz);
                                }
                                (Self::align_up(off, ma), ma)
                            }
                        };
                        max_payload = max_payload.max(vsz);
                        max_align = max_align.max(val);
                    }
                    let tag_sz = if ed.variants.len() <= 1 { 0 } else { 1 };
                    let total = Self::align_up(tag_sz, max_align).saturating_add(max_payload);
                    (Self::align_up(total, max_align), max_align)
                });
                visiting.remove(&key);
                memo.insert(key, layout);
                layout
            }
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unit => write!(f, "Unit"),
            Self::Bool => write!(f, "Bool"),
            Self::Str => write!(f, "Str"),
            Self::Int { width, range } => {
                write!(f, "{}", width.jian_name())?;
                if let Some((min, max)) = range {
                    write!(f, "<{min}..={max}>")?;
                }
                Ok(())
            }
            Self::Fixed { name, range, .. } => {
                write!(f, "{name}")?;
                if let Some((min, max)) = range {
                    write!(f, "<{min}..={max}>")?;
                }
                Ok(())
            }
            Self::Bps { min, max } => write!(f, "Bps<{min}..={max}>"),
            Self::Struct(n) | Self::Enum(n) => write!(f, "{n}"),
            Self::Option(inner) => write!(f, "Option<{inner}>"),
            Self::Result(ok, err) => write!(f, "Result<{ok}, {err}>"),
            Self::Array(elem, cap) => write!(f, "Array<{elem}, {cap}>"),
            Self::Slice(elem) => write!(f, "Slice<{elem}>"),
            Self::FixedStr(cap) => write!(f, "FixedStr<{cap}>"),
            Self::RingBuf(elem, cap) => write!(f, "RingBuf<{elem}, {cap}>"),
            Self::Never => write!(f, "Never"),
        }
    }
}

/// 已折叠的原子整型/定点/基点常量，确保 `T::MIN` 在 `codegen` 中精确输出而不溢出。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoldedConst {
    Int(IntWidth, i128),
    Fixed(String, i64),
    Bps(i64),
}

/// 静态检查收集的完整语义表，供 `codegen` 零歧义消费。
#[derive(Clone, Debug, Default)]
pub struct TypeInfo {
    pub units: HashMap<String, UnitDef>,
    pub unit_suffixes: HashMap<String, String>,
    pub structs: HashMap<String, StructDef>,
    pub enums: HashMap<String, EnumDef>,
    pub fn_sigs: HashMap<String, (Vec<Ty>, Ty, Vec<String>)>,
    pub effect_sigs: HashMap<String, HashMap<String, (Vec<Ty>, Ty)>>,
    pub expr_tys: HashMap<usize, Ty>,
    pub folded_consts: HashMap<usize, FoldedConst>,
    /// 标记哪几个 `ExprKind::MethodCall` 的 `expr.id` 实际为 `Effect.method(...)` 调用。
    pub effect_calls: HashSet<usize>,
    /// 标记哪几个 `Match`（表达式 `expr.id` 或语句 `stmt.id`）作用于精化类型且无通配分支，需要生成 `_ => unreachable!`。
    pub refined_match_needs_fallback: HashSet<usize>,
    /// 记录每个 `state machine` 解析后的状态字段与事件字段类型。
    pub sm_state_fields: HashMap<(String, String), HashMap<String, Ty>>,
    pub sm_event_fields: HashMap<(String, String), HashMap<String, Ty>>,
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
