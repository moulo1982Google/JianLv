//! 简律 (Jian) 跨 Crate 共享纯运行期 ABI 常量、位宽类型与指针区域编码。
//!
//! 本模块不依赖任何编译器前端 AST / TypeInfo，供 `jian-vm`、`jian-core` 与 `jian-jit` 唯一真源共用。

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

/// 和类型变体标签统一宽度规则（与 `layout.rs` 和 `.jbc` ABI 逐字节对齐）。
pub const fn sum_tag_bytes(variant_count: usize) -> usize {
    match variant_count {
        0 => 0,
        1..=256 => 1,
        _ => 2,
    }
}

/// 模块冷热层级声明（`state module;` / `hotfix module;` / 缺省 `Normal`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ModuleKind {
    #[default]
    Normal,
    State,
    Hotfix,
}

impl ModuleKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::State => "state module",
            Self::Hotfix => "hotfix module",
        }
    }
}

/// 保留高危系统效应名集合（无论在何处声明，`hotfix module` 均严禁直接/别名/传递调用）。
pub const FORBIDDEN_HOTFIX_EFFECTS: &[&str] =
    &["Fs", "Process", "Net", "RawSocket", "UnsafeHost"];

pub fn is_forbidden_hotfix_effect_name(name: &str) -> bool {
    FORBIDDEN_HOTFIX_EFFECTS.contains(&name)
}

pub fn is_builtin_or_reserved_system_effect(name: &str) -> bool {
    name == "Console" || is_forbidden_hotfix_effect_name(name)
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

/// 虚拟机内部带区标签指针区域常量（高 2 位 `bits[62..64]` 标记区域，低 32 位为字节偏移）。
pub const REGION_STACK: u8 = 0;
pub const REGION_COLD: u8 = 1;

/// 将 `(region, byte_off)` 编码为 64 位带区标签指针（供 Tier-0 VM 与 Tier-1 JIT 共享）。
#[inline(always)]
pub const fn encode_ptr(region: u8, byte_off: usize) -> u64 {
    (((region as u64) & 0x3) << 62) | ((byte_off as u64) & 0xFFFF_FFFF)
}

/// 解码 64 位带区标签指针；非法区域位（`> 1`）返回 `None`。
#[inline(always)]
pub const fn decode_ptr_raw(bits: u64) -> Option<(u8, usize)> {
    let region = (bits >> 62) as u8;
    if region > 1 {
        return None;
    }
    Some((region, (bits & 0xFFFF_FFFF) as usize))
}

/// `Option<Slice<T>>` 空值哨兵编码（高 2 位 `region == 3`，合法切片仅使用 `0 | 1`）。
pub const OPT_SLICE_NONE: u64 = 3u64 << 62;

/// 将 `(region, len, byte_off)` 编码为 64 位紧致切片值（供 Tier-0 VM 与 Tier-1 JIT/AOT 共享唯一真源）。
#[inline(always)]
pub const fn encode_slice(region: u8, len: usize, byte_off: usize) -> u64 {
    (((region as u64) & 0x3) << 62)
        | (((len as u64) & 0x3FFF_FFFF) << 32)
        | ((byte_off as u64) & 0xFFFF_FFFF)
}

/// 解码 64 位紧致切片值；非法区域位（`> 1`）返回 `None`。
#[inline(always)]
pub const fn decode_slice_raw(bits: u64) -> Option<(u8, usize, usize)> {
    let region = (bits >> 62) as u8;
    if region > 1 {
        return None;
    }
    let len = ((bits >> 32) & 0x3FFF_FFFF) as usize;
    let off = (bits & 0xFFFF_FFFF) as usize;
    Some((region, len, off))
}
