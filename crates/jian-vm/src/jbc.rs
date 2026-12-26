//! 简律 (Jian) Step 2A 跨平台 `.jbc` 二进制格式 v0.1、64 位定宽 ISA 编解码器与可读反汇编器。
//!
//! 严格遵循 `docs/design/step-2a-mir-jbc-and-tier0-vm.md`（Rev.4 终审定稿）§4：
//! - 固定 120 字节小端文件头（`JBC\0`、`0.1`、`flags`、`entry_fn_id`、`cold_schema_hash`、`export_abi_hash`、`payload_len`、`payload_sha256`）；
//! - 6 个规范有序段（`StringPool` 强锁 `pool[0] == ""`、`ConstPool`、完整语义 `LayoutTable`、`ColdSchemaTable`、`EffectTable`、`FunctionTable`）；
//! - 64 位小端定宽指令字，6 种零歧义格式（`RRR`/`RI`/`BR`/`CALL`/`PTR_OFF`/`PTR_VAR`）；
//! - 全流程确定性编码（SHA-256 跨平台位级可复现）与零 panic 解码。

use crate::abi::ModuleKind;
use crate::diag::{Diagnostic, Span};
use crate::layout::{
    hash_to_hex, ColdSchemaEntry, ColdSchemaRole, FieldDesc, LayoutId, LayoutKind, TypeLayout,
    VariantDesc,
};
use crate::sha256::sha256_bytes;
use crate::abi::{IntWidth, MAX_ENUM_VARIANTS, MAX_FIELDS_PER_RECORD};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

/// `.jbc` 文件魔数（4 字节 ASCII `JBC\0`）。
pub const JBC_MAGIC: [u8; 4] = *b"JBC\0";
/// 当前格式主版本号。
pub const JBC_FORMAT_MAJOR: u16 = 0;
/// 当前格式次版本号（v0.5 兼容解码 v0.1..=v0.4，新增 `Opcode::StrOp (0xAF)` 只读字符串原语）。
pub const JBC_FORMAT_MINOR: u16 = 5;
/// 固定文件头字节长度。
pub const JBC_HEADER_LEN: usize = 120;

/// `.jbc` 头部标志位常量。
pub mod jbc_flags {
    pub const HAS_MAIN: u32 = 1 << 0;
    pub const HAS_SOURCE_MAP: u32 = 1 << 1;
    pub const HOTFIX_PACK: u32 = 1 << 2;
    pub const ALL_KNOWN: u32 = HAS_MAIN | HAS_SOURCE_MAP | HOTFIX_PACK;
}

/// 函数级标志位常量。
pub mod fn_flags {
    pub const IS_COLD_STATE: u32 = 1 << 0;
    pub const IS_HOTFIX: u32 = 1 << 1;
    pub const IS_SM_STEP: u32 = 1 << 2;
    pub const HAS_ENSURES: u32 = 1 << 3;
    pub const IS_ASYNC: u32 = 1 << 4;
    pub const ALL_KNOWN: u32 = IS_COLD_STATE | IS_HOTFIX | IS_SM_STEP | HAS_ENSURES | IS_ASYNC;
}

/// 防 DoS 安全配额上限（与 P1 严格对齐）。
pub mod jbc_limits {
    pub const MAX_STRING_POOL_BYTES: usize = 16 * 1024 * 1024;
    pub const MAX_CONST_COUNT: usize = 65_536;
    pub const MAX_JUMP_TABLES: usize = 16_384;
    pub const MAX_JUMP_TABLE_ENTRIES: usize = 65_536;
    pub const MAX_LAYOUT_COUNT: usize = 16_384;
    pub const MAX_COLD_SCHEMA_COUNT: usize = 16_384;
    pub const MAX_EFFECT_COUNT: usize = 4_096;
    pub const MAX_EFFECT_CALL_SITES: usize = 65_536;
    pub const MAX_EFFECT_HANDLERS: usize = 4_096;
    pub const MAX_HANDLER_CAPTURES: usize = 256;
    pub const MAX_HANDLER_DEPTH: usize = 64;
    pub const MAX_FN_COUNT: usize = 65_536;
    pub const MAX_CODE_LEN_PER_FN: usize = 1_000_000;
    pub const MAX_REGS_PER_FN: usize = 65_535;
    pub const MAX_FRAME_MEM_BYTES: usize = 2 * 1024 * 1024;
    pub const MAX_FRAME_SLOTS_PER_FN: usize = 65_535;
}

/// 静态虚拟寄存器类型（每寄存器终生单一 `RegTy`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegTy {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    I128Lo,
    I128Hi,
    Str,
    MutPtr(LayoutId),
    ConstPtr(LayoutId),
    StateView(LayoutId),
    Slice(LayoutId),
    OptSlice(LayoutId),
    /// Step 4 (v0.4)：`std::hot` 隔离托管堆安全代际句柄（仅限 `ModuleKind::Hotfix`）。
    HotHandle(LayoutId),
}

impl RegTy {
    /// 是否属于需 P5 必初始化数据流保护的非标量句柄类型。
    pub const fn is_handle(self) -> bool {
        matches!(
            self,
            Self::Str
                | Self::MutPtr(_)
                | Self::ConstPtr(_)
                | Self::StateView(_)
                | Self::Slice(_)
                | Self::OptSlice(_)
                | Self::HotHandle(_)
        )
    }

    /// 是否为指针或冷态视图（携带目标 `LayoutId`）。
    pub const fn ptr_layout(self) -> Option<LayoutId> {
        match self {
            Self::MutPtr(l) | Self::ConstPtr(l) | Self::StateView(l) => Some(l),
            _ => None,
        }
    }

    /// 是否为 `std::hot` 隔离热堆句柄（携带目标 `LayoutId`）。
    pub const fn hot_layout(self) -> Option<LayoutId> {
        match self {
            Self::HotHandle(l) => Some(l),
            _ => None,
        }
    }

    /// 是否为只读指针或只读冷态视图。
    pub const fn is_readonly_ptr(self) -> bool {
        matches!(self, Self::ConstPtr(_) | Self::StateView(_))
    }

    /// 是否为严禁跨越 `AwaitEffect`/`AwaitCall` 挂起点保持活跃的指针或视图寄存器。
    pub const fn is_non_suspendable_ptr(self) -> bool {
        matches!(
            self,
            Self::MutPtr(_)
                | Self::ConstPtr(_)
                | Self::StateView(_)
                | Self::Slice(_)
                | Self::OptSlice(_)
        )
    }

    /// 是否允许被 `with` 处理器按值捕获（仅限标量原语、`I128` 寄存器对与不可变 `Str`）。
    pub const fn is_capturable_pure_val(self) -> bool {
        matches!(
            self,
            Self::Bool
                | Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::I128Lo
                | Self::I128Hi
                | Self::Str
        )
    }

    /// 将整数位宽映射为对应寄存器类型（`I128` 返回 `I128Lo`）。
    pub const fn from_int_width(w: IntWidth) -> Self {
        match w {
            IntWidth::I8 => Self::I8,
            IntWidth::I16 => Self::I16,
            IntWidth::I32 => Self::I32,
            IntWidth::I64 => Self::I64,
            IntWidth::I128 => Self::I128Lo,
            IntWidth::U8 => Self::U8,
            IntWidth::U16 => Self::U16,
            IntWidth::U32 => Self::U32,
            IntWidth::U64 => Self::U64,
        }
    }

    /// 将叶 `LayoutKind` 映射为精确 `RegTy`（`I128` 返回 `I128Lo`）。
    pub const fn from_leaf_layout_kind(kind: &LayoutKind) -> Option<Self> {
        match kind {
            LayoutKind::Unit => Some(Self::Void),
            LayoutKind::Bool => Some(Self::Bool),
            LayoutKind::Int(w) => Some(Self::from_int_width(*w)),
            LayoutKind::Fixed { .. } | LayoutKind::Bps => Some(Self::I64),
            LayoutKind::Str => Some(Self::Str),
            _ => None,
        }
    }

    /// 结合 `LayoutId` 与 `LayoutKind` 映射叶类型寄存器类型（包含 5 类 `std::hot` `HotHandle(lid)`）。
    pub const fn from_leaf_layout(lid: LayoutId, kind: &LayoutKind) -> Option<Self> {
        match kind {
            LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => Some(Self::HotHandle(lid)),
            _ => Self::from_leaf_layout_kind(kind),
        }
    }
}

/// `HotNew (0xB0)` 子操作编码（0..=12）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotNewKind {
    StrBufNew = 0,
    StrBufWithCap = 1,
    StrBufFromStr = 2,
    ListNew = 3,
    ListWithCap = 4,
    MapNew = 5,
    SetNew = 6,
    JsonNull = 7,
    JsonBool = 8,
    JsonInt = 9,
    JsonStr = 10,
    JsonArray = 11,
    JsonObject = 12,
}

impl HotNewKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::StrBufNew),
            1 => Some(Self::StrBufWithCap),
            2 => Some(Self::StrBufFromStr),
            3 => Some(Self::ListNew),
            4 => Some(Self::ListWithCap),
            5 => Some(Self::MapNew),
            6 => Some(Self::SetNew),
            7 => Some(Self::JsonNull),
            8 => Some(Self::JsonBool),
            9 => Some(Self::JsonInt),
            10 => Some(Self::JsonStr),
            11 => Some(Self::JsonArray),
            12 => Some(Self::JsonObject),
            _ => None,
        }
    }
}

/// `HotStrBufOp (0xB5)` 子操作编码。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotStrBufOp {
    PushStr = 0,
    PushByte = 1,
    AsStr = 2,
}

impl HotStrBufOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::PushStr),
            1 => Some(Self::PushByte),
            2 => Some(Self::AsStr),
            _ => None,
        }
    }
}

/// `HotListOp (0xB6)` 子操作编码。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotListOp {
    Push = 0,
    Pop = 1,
    Get = 2,
    Set = 3,
}

impl HotListOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Push),
            1 => Some(Self::Pop),
            2 => Some(Self::Get),
            3 => Some(Self::Set),
            _ => None,
        }
    }
}

/// `HotMapOp (0xB7)` 子操作编码。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotMapOp {
    Insert = 0,
    Get = 1,
    ContainsKey = 2,
    Remove = 3,
    Keys = 4,
}

impl HotMapOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Insert),
            1 => Some(Self::Get),
            2 => Some(Self::ContainsKey),
            3 => Some(Self::Remove),
            4 => Some(Self::Keys),
            _ => None,
        }
    }
}

/// `HotSetOp (0xB8)` 子操作编码。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotSetOp {
    Insert = 0,
    Contains = 1,
    Remove = 2,
    ToList = 3,
}

impl HotSetOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Insert),
            1 => Some(Self::Contains),
            2 => Some(Self::Remove),
            3 => Some(Self::ToList),
            _ => None,
        }
    }
}

/// `HotJsonOp (0xB9)` 子操作编码。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HotJsonOp {
    Parse = 0,
    DecimalStr = 1,
    Stringify = 2,
    IsNull = 3,
    AsBool = 4,
    AsI64 = 5,
    AsDecimalStr = 6,
    AsStr = 7,
    GetIndex = 8,
    GetField = 9,
    Push = 10,
    SetField = 11,
    RemoveField = 12,
    Keys = 13,
}

impl HotJsonOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Parse),
            1 => Some(Self::DecimalStr),
            2 => Some(Self::Stringify),
            3 => Some(Self::IsNull),
            4 => Some(Self::AsBool),
            5 => Some(Self::AsI64),
            6 => Some(Self::AsDecimalStr),
            7 => Some(Self::AsStr),
            8 => Some(Self::GetIndex),
            9 => Some(Self::GetField),
            10 => Some(Self::Push),
            11 => Some(Self::SetField),
            12 => Some(Self::RemoveField),
            13 => Some(Self::Keys),
            _ => None,
        }
    }
}

/// 整数位宽紧凑 4 位编码（供 `aux` 字节复用）。
pub const fn int_width_to_code(w: IntWidth) -> u8 {
    match w {
        IntWidth::I8 => 0,
        IntWidth::I16 => 1,
        IntWidth::I32 => 2,
        IntWidth::I64 => 3,
        IntWidth::I128 => 4,
        IntWidth::U8 => 5,
        IntWidth::U16 => 6,
        IntWidth::U32 => 7,
        IntWidth::U64 => 8,
    }
}

/// 从 4 位编码还原 `IntWidth`。
pub const fn code_to_int_width(code: u8) -> Option<IntWidth> {
    match code {
        0 => Some(IntWidth::I8),
        1 => Some(IntWidth::I16),
        2 => Some(IntWidth::I32),
        3 => Some(IntWidth::I64),
        4 => Some(IntWidth::I128),
        5 => Some(IntWidth::U8),
        6 => Some(IntWidth::U16),
        7 => Some(IntWidth::U32),
        8 => Some(IntWidth::U64),
        _ => None,
    }
}

/// 比较条件紧凑编码（0..=5）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpCond {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

impl CmpCond {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Eq),
            1 => Some(Self::Ne),
            2 => Some(Self::Lt),
            3 => Some(Self::Le),
            4 => Some(Self::Gt),
            5 => Some(Self::Ge),
            _ => None,
        }
    }
}

/// 算术操作紧凑编码（`IntBinNarrow`/`IntCheckedBin`/`I128Bin`/`I128CheckedBin`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ArithOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Rem = 4,
}

impl ArithOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Add),
            1 => Some(Self::Sub),
            2 => Some(Self::Mul),
            3 => Some(Self::Div),
            4 => Some(Self::Rem),
            _ => None,
        }
    }
}

/// 整数/定点方法紧凑编码（`IntMethod`/`I128Method`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IntMethodOp {
    SatAdd = 0,
    SatSub = 1,
    SatMul = 2,
    Min = 3,
    Max = 4,
    RemEuclid = 5,
    SatAbs = 6,
}

impl IntMethodOp {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SatAdd),
            1 => Some(Self::SatSub),
            2 => Some(Self::SatMul),
            3 => Some(Self::Min),
            4 => Some(Self::Max),
            5 => Some(Self::RemEuclid),
            6 => Some(Self::SatAbs),
            _ => None,
        }
    }
}

/// 运行时陷阱种类判别码（供 `Trap` / `AssertTrue` 指令 `imm32` 编码）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TrapKind {
    IntOverflow = 0,
    FixedOverflow = 1,
    DivByZero = 2,
    IndexOutOfBounds = 3,
    RefinementViolation = 4,
    RequiresViolation = 5,
    EnsuresViolation = 6,
    OutOfFuel = 7,
    StackOverflow = 8,
    HostError = 9,
    Unreachable = 10,
}

impl TrapKind {
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::IntOverflow),
            1 => Some(Self::FixedOverflow),
            2 => Some(Self::DivByZero),
            3 => Some(Self::IndexOutOfBounds),
            4 => Some(Self::RefinementViolation),
            5 => Some(Self::RequiresViolation),
            6 => Some(Self::EnsuresViolation),
            7 => Some(Self::OutOfFuel),
            8 => Some(Self::StackOverflow),
            9 => Some(Self::HostError),
            10 => Some(Self::Unreachable),
            _ => None,
        }
    }
}

/// 64 位定宽 ISA v0.1 全部操作码（高位字节 `bits[56..64]`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    // 1. 常量、搬运与指针协变
    Nop = 0x00,
    Mov = 0x01,
    MovI128 = 0x02,
    ConstBool = 0x03,
    ConstI32Sign = 0x04,
    ConstU32Zero = 0x05,
    Const64 = 0x06,
    ConstI128 = 0x07,
    ConstStr = 0x08,
    AsConstPtr = 0x09,
    AsStateView = 0x0A,

    // 2. 64 位整数与定点热算术
    AddI64 = 0x10,
    SubI64 = 0x11,
    MulI64 = 0x12,
    DivI64 = 0x13,
    RemI64 = 0x14,
    NegI64 = 0x15,
    AddU64 = 0x16,
    SubU64 = 0x17,
    MulU64 = 0x18,
    DivU64 = 0x19,
    RemU64 = 0x1A,
    MulPriceQty = 0x1B,
    MulFixedBps = 0x1C,
    FixedFromInt = 0x1D,

    // 3. 窄位宽、方法族、I128 与转换
    IntBinNarrow = 0x20,
    IntNegNarrow = 0x21,
    IntMethod = 0x22,
    IntCheckedBin = 0x23,
    IntCheckedAbs = 0x24,
    I128Bin = 0x25,
    I128Neg = 0x26,
    I128Cmp = 0x27,
    I128Method = 0x28,
    I128CheckedBin = 0x29,
    I128CheckedAbs = 0x2A,
    IntWiden = 0x2B,
    IntTryNarrow = 0x2C,

    // 4. 布尔、比较与结构相等
    NotBool = 0x30,
    CmpBool = 0x31,
    CmpI64 = 0x32,
    CmpU64 = 0x33,
    CmpNarrow = 0x34,
    StrEq = 0x35,
    SliceEq = 0x36,
    OptSliceEq = 0x37,
    AggEq = 0x38,

    // 5. 控制流与融合超指令
    Jmp = 0x40,
    BrIfTrue = 0x41,
    BrIfFalse = 0x42,
    JmpIfEqI64 = 0x43,
    JmpIfNeI64 = 0x44,
    JmpIfLtI64 = 0x45,
    JmpIfLeI64 = 0x46,
    JmpIfGtI64 = 0x47,
    JmpIfGeI64 = 0x48,
    JmpIfEqU64 = 0x49,
    JmpIfNeU64 = 0x4A,
    JmpIfLtU64 = 0x4B,
    JmpIfLeU64 = 0x4C,
    JmpIfGtU64 = 0x4D,
    JmpIfGeU64 = 0x4E,
    LoopIncLtI64 = 0x4F,
    LoopIncLtU64 = 0x50,
    JumpTable = 0x51,

    // 6. 栈槽、积类型内存与叶值读写
    FrameSlotPtr = 0x58,
    FieldMutPtr = 0x59,
    FieldConstPtr = 0x5A,
    LoadVal = 0x5B,
    StoreVal = 0x5C,
    ZeroMem = 0x5D,
    CopyBytes = 0x5E,

    LoadBoolOff = 0x60,
    LoadI8Off = 0x61,
    LoadI16Off = 0x62,
    LoadI32Off = 0x63,
    LoadI64Off = 0x64,
    LoadU8Off = 0x65,
    LoadU16Off = 0x66,
    LoadU32Off = 0x67,
    LoadU64Off = 0x68,
    LoadI128Off = 0x69,
    LoadStrOff = 0x6A,

    StoreBoolOff = 0x6B,
    StoreI8Off = 0x6C,
    StoreI16Off = 0x6D,
    StoreI32Off = 0x6E,
    StoreI64Off = 0x6F,
    StoreU8Off = 0x70,
    StoreU16Off = 0x71,
    StoreU32Off = 0x72,
    StoreU64Off = 0x73,
    StoreI128Off = 0x74,
    StoreStrOff = 0x75,

    // 7. 原子受检和类型指令（零可变内部指针）
    ReadTag = 0x78,
    InitVariant = 0x79,
    VariantStoreField = 0x7A,
    VariantLoadField = 0x7B,

    // 8. 数组与 Slice
    ArrayAsSlice = 0x80,
    ElemMutPtr = 0x81,
    ElemConstPtr = 0x82,
    SliceLen = 0x83,
    SliceSub = 0x84,
    OptSliceNone = 0x85,
    OptSliceSome = 0x86,
    OptSliceIsSome = 0x87,
    OptSliceUnwrap = 0x88,

    // 9. 不透明容器 FixedStr & RingBuf
    FixedStrFromStr = 0x90,
    FixedStrFromAscii = 0x91,
    FixedStrLen = 0x92,
    FixedStrByteAt = 0x93,
    FixedStrToUpper = 0x94,
    FixedStrEqStr = 0x95,
    RingBufLen = 0x96,
    RingBufGet = 0x97,
    RingBufLast = 0x98,
    RingBufPushOverwrite = 0x99,
    RingBufTryPush = 0x9A,
    RingBufPopFront = 0x9B,
    RingBufClear = 0x9C,
    RingBufElemConstPtr = 0x9D,
    /// Step 3B (v0.3)：按布局表格式化 `Debug` / `Display` 字符串（`aux: 0=Debug, 1=Display`，`b: LayoutId`）。
    LayoutDebug = 0x9E,
    /// Step 3B (v0.3)：按布局表编码确定性无损 JSON 字符串（`b: LayoutId`）。
    LayoutToJson = 0x9F,

    // 10. 调用、效应、返回、陷阱、无栈协程与词法处理器（v0.2 扩展 0xA7..=0xAA；v0.3 扩展 0xAB..=0xAE）
    Call = 0xA0,
    EffectCall = 0xA1,
    Ret = 0xA2,
    RetI128 = 0xA3,
    RetVoid = 0xA4,
    Trap = 0xA5,
    AssertTrue = 0xA6,
    AwaitEffect = 0xA7,
    AwaitCall = 0xA8,
    PushHandler = 0xA9,
    PopHandler = 0xAA,
    /// Step 3B (v0.3)：按布局表严格解析 JSON 至 `dst: MutPtr(Result<TargetL, Str>)`。
    LayoutFromJson = 0xAB,
    /// Step 3B (v0.3)：按布局表零堆编码确定性小端定长字节至 `dst: MutPtr(Array<U8, N>)`。
    LayoutToBytes = 0xAC,
    /// Step 3B (v0.3)：按布局表零堆解码确定性小端字节至 `dst: MutPtr(Result<TargetL, Str>)`。
    LayoutFromBytes = 0xAD,
    /// Step 3B (v0.3)：受配额保护的不可变字符串拼接 `dst = concat(a, b)`。
    StrConcat = 0xAE,
    /// Step 4B (v0.5)：不可变只读字符串方法族（子码 `StrOpKind 0..=11`，全层可用）。
    StrOp = 0xAF,

    // 11. `std::hot` 隔离托管堆指令（v0.4 扩展 0xB0..=0xBB，仅限 ModuleKind::Hotfix）
    HotNew = 0xB0,
    HotClone = 0xB1,
    HotCloneAgg = 0xB2,
    HotLen = 0xB3,
    HotClear = 0xB4,
    HotStrBufOp = 0xB5,
    HotListOp = 0xB6,
    HotMapOp = 0xB7,
    HotSetOp = 0xB8,
    HotJsonOp = 0xB9,
    HotEq = 0xBA,
    HotGcSafepoint = 0xBB,
}

impl Opcode {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::Nop),
            0x01 => Some(Self::Mov),
            0x02 => Some(Self::MovI128),
            0x03 => Some(Self::ConstBool),
            0x04 => Some(Self::ConstI32Sign),
            0x05 => Some(Self::ConstU32Zero),
            0x06 => Some(Self::Const64),
            0x07 => Some(Self::ConstI128),
            0x08 => Some(Self::ConstStr),
            0x09 => Some(Self::AsConstPtr),
            0x0A => Some(Self::AsStateView),
            0x10 => Some(Self::AddI64),
            0x11 => Some(Self::SubI64),
            0x12 => Some(Self::MulI64),
            0x13 => Some(Self::DivI64),
            0x14 => Some(Self::RemI64),
            0x15 => Some(Self::NegI64),
            0x16 => Some(Self::AddU64),
            0x17 => Some(Self::SubU64),
            0x18 => Some(Self::MulU64),
            0x19 => Some(Self::DivU64),
            0x1A => Some(Self::RemU64),
            0x1B => Some(Self::MulPriceQty),
            0x1C => Some(Self::MulFixedBps),
            0x1D => Some(Self::FixedFromInt),
            0x20 => Some(Self::IntBinNarrow),
            0x21 => Some(Self::IntNegNarrow),
            0x22 => Some(Self::IntMethod),
            0x23 => Some(Self::IntCheckedBin),
            0x24 => Some(Self::IntCheckedAbs),
            0x25 => Some(Self::I128Bin),
            0x26 => Some(Self::I128Neg),
            0x27 => Some(Self::I128Cmp),
            0x28 => Some(Self::I128Method),
            0x29 => Some(Self::I128CheckedBin),
            0x2A => Some(Self::I128CheckedAbs),
            0x2B => Some(Self::IntWiden),
            0x2C => Some(Self::IntTryNarrow),
            0x30 => Some(Self::NotBool),
            0x31 => Some(Self::CmpBool),
            0x32 => Some(Self::CmpI64),
            0x33 => Some(Self::CmpU64),
            0x34 => Some(Self::CmpNarrow),
            0x35 => Some(Self::StrEq),
            0x36 => Some(Self::SliceEq),
            0x37 => Some(Self::OptSliceEq),
            0x38 => Some(Self::AggEq),
            0x40 => Some(Self::Jmp),
            0x41 => Some(Self::BrIfTrue),
            0x42 => Some(Self::BrIfFalse),
            0x43 => Some(Self::JmpIfEqI64),
            0x44 => Some(Self::JmpIfNeI64),
            0x45 => Some(Self::JmpIfLtI64),
            0x46 => Some(Self::JmpIfLeI64),
            0x47 => Some(Self::JmpIfGtI64),
            0x48 => Some(Self::JmpIfGeI64),
            0x49 => Some(Self::JmpIfEqU64),
            0x4A => Some(Self::JmpIfNeU64),
            0x4B => Some(Self::JmpIfLtU64),
            0x4C => Some(Self::JmpIfLeU64),
            0x4D => Some(Self::JmpIfGtU64),
            0x4E => Some(Self::JmpIfGeU64),
            0x4F => Some(Self::LoopIncLtI64),
            0x50 => Some(Self::LoopIncLtU64),
            0x51 => Some(Self::JumpTable),
            0x58 => Some(Self::FrameSlotPtr),
            0x59 => Some(Self::FieldMutPtr),
            0x5A => Some(Self::FieldConstPtr),
            0x5B => Some(Self::LoadVal),
            0x5C => Some(Self::StoreVal),
            0x5D => Some(Self::ZeroMem),
            0x5E => Some(Self::CopyBytes),
            0x60 => Some(Self::LoadBoolOff),
            0x61 => Some(Self::LoadI8Off),
            0x62 => Some(Self::LoadI16Off),
            0x63 => Some(Self::LoadI32Off),
            0x64 => Some(Self::LoadI64Off),
            0x65 => Some(Self::LoadU8Off),
            0x66 => Some(Self::LoadU16Off),
            0x67 => Some(Self::LoadU32Off),
            0x68 => Some(Self::LoadU64Off),
            0x69 => Some(Self::LoadI128Off),
            0x6A => Some(Self::LoadStrOff),
            0x6B => Some(Self::StoreBoolOff),
            0x6C => Some(Self::StoreI8Off),
            0x6D => Some(Self::StoreI16Off),
            0x6E => Some(Self::StoreI32Off),
            0x6F => Some(Self::StoreI64Off),
            0x70 => Some(Self::StoreU8Off),
            0x71 => Some(Self::StoreU16Off),
            0x72 => Some(Self::StoreU32Off),
            0x73 => Some(Self::StoreU64Off),
            0x74 => Some(Self::StoreI128Off),
            0x75 => Some(Self::StoreStrOff),
            0x78 => Some(Self::ReadTag),
            0x79 => Some(Self::InitVariant),
            0x7A => Some(Self::VariantStoreField),
            0x7B => Some(Self::VariantLoadField),
            0x80 => Some(Self::ArrayAsSlice),
            0x81 => Some(Self::ElemMutPtr),
            0x82 => Some(Self::ElemConstPtr),
            0x83 => Some(Self::SliceLen),
            0x84 => Some(Self::SliceSub),
            0x85 => Some(Self::OptSliceNone),
            0x86 => Some(Self::OptSliceSome),
            0x87 => Some(Self::OptSliceIsSome),
            0x88 => Some(Self::OptSliceUnwrap),
            0x90 => Some(Self::FixedStrFromStr),
            0x91 => Some(Self::FixedStrFromAscii),
            0x92 => Some(Self::FixedStrLen),
            0x93 => Some(Self::FixedStrByteAt),
            0x94 => Some(Self::FixedStrToUpper),
            0x95 => Some(Self::FixedStrEqStr),
            0x96 => Some(Self::RingBufLen),
            0x97 => Some(Self::RingBufGet),
            0x98 => Some(Self::RingBufLast),
            0x99 => Some(Self::RingBufPushOverwrite),
            0x9A => Some(Self::RingBufTryPush),
            0x9B => Some(Self::RingBufPopFront),
            0x9C => Some(Self::RingBufClear),
            0x9D => Some(Self::RingBufElemConstPtr),
            0x9E => Some(Self::LayoutDebug),
            0x9F => Some(Self::LayoutToJson),
            0xA0 => Some(Self::Call),
            0xA1 => Some(Self::EffectCall),
            0xA2 => Some(Self::Ret),
            0xA3 => Some(Self::RetI128),
            0xA4 => Some(Self::RetVoid),
            0xA5 => Some(Self::Trap),
            0xA6 => Some(Self::AssertTrue),
            0xA7 => Some(Self::AwaitEffect),
            0xA8 => Some(Self::AwaitCall),
            0xA9 => Some(Self::PushHandler),
            0xAA => Some(Self::PopHandler),
            0xAB => Some(Self::LayoutFromJson),
            0xAC => Some(Self::LayoutToBytes),
            0xAD => Some(Self::LayoutFromBytes),
            0xAE => Some(Self::StrConcat),
            0xAF => Some(Self::StrOp),
            0xB0 => Some(Self::HotNew),
            0xB1 => Some(Self::HotClone),
            0xB2 => Some(Self::HotCloneAgg),
            0xB3 => Some(Self::HotLen),
            0xB4 => Some(Self::HotClear),
            0xB5 => Some(Self::HotStrBufOp),
            0xB6 => Some(Self::HotListOp),
            0xB7 => Some(Self::HotMapOp),
            0xB8 => Some(Self::HotSetOp),
            0xB9 => Some(Self::HotJsonOp),
            0xBA => Some(Self::HotEq),
            0xBB => Some(Self::HotGcSafepoint),
            _ => None,
        }
    }

    /// 是否为无条件终结当前基本块/函数的指令。
    pub const fn is_unconditional_terminator(self) -> bool {
        matches!(
            self,
            Self::Jmp | Self::JumpTable | Self::Ret | Self::RetI128 | Self::RetVoid | Self::Trap
        )
    }
}

/// `Opcode::StrOp (0xAF)` 子操作码编码（Step 4B / `.jbc` v0.5，0..=11）。
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrOpKind {
    Len = 0,
    IsEmpty = 1,
    StartsWith = 2,
    EndsWith = 3,
    Contains = 4,
    StripPrefix = 5,
    StripSuffix = 6,
    Trim = 7,
    IndexOf = 8,
    ByteAt = 9,
    SliceBytes = 10,
    Replace = 11,
}

impl StrOpKind {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Len),
            1 => Some(Self::IsEmpty),
            2 => Some(Self::StartsWith),
            3 => Some(Self::EndsWith),
            4 => Some(Self::Contains),
            5 => Some(Self::StripPrefix),
            6 => Some(Self::StripSuffix),
            7 => Some(Self::Trim),
            8 => Some(Self::IndexOf),
            9 => Some(Self::ByteAt),
            10 => Some(Self::SliceBytes),
            11 => Some(Self::Replace),
            _ => None,
        }
    }

    /// 是否将结果写入 `dst` 指向的 `MutPtr(Option<...>)`（而非直接写入目标寄存器 `dst`）。
    pub const fn writes_option_ptr(self) -> bool {
        matches!(
            self,
            Self::StripPrefix
                | Self::StripSuffix
                | Self::IndexOf
                | Self::ByteAt
                | Self::SliceBytes
        )
    }

    /// 是否读取连续寄存器对 `[b, b+1]`。
    pub const fn uses_b_pair(self) -> bool {
        matches!(self, Self::SliceBytes | Self::Replace)
    }
}

// ==================== 64 位指令字位域编解码辅助 ====================

#[inline]
pub const fn enc_rrr(op: Opcode, aux: u8, dst: u16, a: u16, b: u16) -> u64 {
    ((op as u64) << 56)
        | ((aux as u64) << 48)
        | ((dst as u64) << 32)
        | ((a as u64) << 16)
        | (b as u64)
}

#[inline]
pub const fn enc_ri(op: Opcode, aux: u8, dst: u16, imm32: u32) -> u64 {
    ((op as u64) << 56) | ((aux as u64) << 48) | ((dst as u64) << 32) | (imm32 as u64)
}

#[inline]
pub const fn enc_br(op: Opcode, rel24: i32, a: u16, b: u16) -> u64 {
    let r24 = (rel24 as u32) & 0x00FF_FFFF;
    ((op as u64) << 56) | ((r24 as u64) << 32) | ((a as u64) << 16) | (b as u64)
}

#[inline]
pub const fn enc_call(op: Opcode, dst: u16, arg_base: u16, id24: u32) -> u64 {
    ((op as u64) << 56)
        | ((dst as u64) << 40)
        | ((arg_base as u64) << 24)
        | ((id24 & 0x00FF_FFFF) as u64)
}

#[inline]
pub const fn enc_ptr_off(op: Opcode, dst_or_val: u16, base: u16, off24: u32) -> u64 {
    enc_call(op, dst_or_val, base, off24)
}

#[inline]
pub const fn enc_ptr_var(op: Opcode, dst: u16, base: u16, var12: u16, fld12: u16) -> u64 {
    let low24 = (((var12 as u32) & 0x0FFF) << 12) | ((fld12 as u32) & 0x0FFF);
    enc_call(op, dst, base, low24)
}

#[inline(always)]
pub const fn dec_op_raw(ins: u64) -> u8 {
    (ins >> 56) as u8
}

#[inline(always)]
pub const fn dec_rrr(ins: u64) -> (u8, u16, u16, u16) {
    (
        ((ins >> 48) & 0xFF) as u8,
        ((ins >> 32) & 0xFFFF) as u16,
        ((ins >> 16) & 0xFFFF) as u16,
        (ins & 0xFFFF) as u16,
    )
}

#[inline(always)]
pub const fn dec_ri(ins: u64) -> (u8, u16, u32) {
    (
        ((ins >> 48) & 0xFF) as u8,
        ((ins >> 32) & 0xFFFF) as u16,
        (ins & 0xFFFF_FFFF) as u32,
    )
}

#[inline(always)]
pub const fn dec_br(ins: u64) -> (i32, u16, u16) {
    let raw24 = ((ins >> 32) & 0x00FF_FFFF) as i32;
    let rel24 = (raw24 << 8) >> 8;
    (rel24, ((ins >> 16) & 0xFFFF) as u16, (ins & 0xFFFF) as u16)
}

#[inline(always)]
pub const fn dec_call(ins: u64) -> (u16, u16, u32) {
    (
        ((ins >> 40) & 0xFFFF) as u16,
        ((ins >> 24) & 0xFFFF) as u16,
        (ins & 0x00FF_FFFF) as u32,
    )
}

#[inline(always)]
pub const fn dec_ptr_off(ins: u64) -> (u16, u16, u32) {
    dec_call(ins)
}

#[inline(always)]
pub const fn dec_ptr_var(ins: u64) -> (u16, u16, u16, u16) {
    let (dst, base, low24) = dec_call(ins);
    (dst, base, ((low24 >> 12) & 0x0FFF) as u16, (low24 & 0x0FFF) as u16)
}

// ==================== `.jbc` 模块内存数据结构 ====================

/// 函数本地栈帧中的严格非重叠槽描述符。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameSlotDesc {
    pub offset: u32,
    pub layout_id: LayoutId,
}

/// 效应方法 ABI 描述（支持标量、`I128`、`Str`、聚合 `sret`、`Slice`、`StateView` 与 `is_async`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectMethodDesc {
    pub name: String,
    pub is_async: bool,
    pub has_sret: bool,
    pub sret_layout_id: LayoutId,
    pub param_reg_tys: Vec<RegTy>,
    pub ret_reg_ty: RegTy,
}

/// 词法作用域 `with` 效应处理器描述符（v0.2 存入 Section 5 尾部子段）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectHandlerDesc {
    pub eff_id: u16,
    pub capture_reg_tys: Vec<RegTy>,
    pub method_fn_ids: Vec<u32>,
}

/// 效应能力描述符。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectDesc {
    pub canonical_id: String,
    pub is_forbidden_hotfix: bool,
    pub methods: Vec<EffectMethodDesc>,
}

/// 扁平化效应调用点索引。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectCallSite {
    pub eff_id: u16,
    pub method_idx: u16,
}

/// 单个 `.jbc` 函数实体。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JbcFunc {
    pub name: String,
    pub file: String,
    pub module_kind: ModuleKind,
    pub fn_flags: u32,
    pub param_reg_slots: u16,
    pub has_sret: bool,
    pub ret_reg_ty: RegTy,
    pub sret_layout_id: LayoutId,
    pub frame_mem_bytes: u32,
    pub frame_slots: Vec<FrameSlotDesc>,
    pub reg_types: Vec<RegTy>,
    pub required_effects: Vec<u16>,
    pub reads_states: Vec<LayoutId>,
    pub code: Vec<u64>,
    pub line_table: Vec<(u32, u32)>,
}

impl JbcFunc {
    /// 按指令 `pc` 二分查询最近源码行号（无源码表则返回 `0`）。
    pub fn lookup_line(&self, pc: usize) -> u32 {
        if self.line_table.is_empty() {
            return 0;
        }
        let pc_u32 = pc as u32;
        match self.line_table.binary_search_by_key(&pc_u32, |&(p, _)| p) {
            Ok(i) => self.line_table[i].1,
            Err(0) => self.line_table[0].1,
            Err(i) => self.line_table[i - 1].1,
        }
    }
}

/// 完整的 `.jbc` 模块内存表示（解码或编码前的未校验载体；运行前必须经 `jbc_verify` 签发 `VerifiedModule`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JbcModule {
    pub format_major: u16,
    pub format_minor: u16,
    pub flags: u32,
    pub entry_fn_id: u32,
    pub cold_schema_hash: [u8; 32],
    pub export_abi_hash: [u8; 32],
    pub string_pool: Vec<String>,
    pub const64: Vec<u64>,
    pub const128: Vec<i128>,
    pub jump_tables: Vec<Vec<u32>>,
    pub layouts: Vec<TypeLayout>,
    pub cold_schemas: Vec<ColdSchemaEntry>,
    pub effects: Vec<EffectDesc>,
    pub effect_call_sites: Vec<EffectCallSite>,
    pub effect_handlers: Vec<EffectHandlerDesc>,
    pub functions: Vec<JbcFunc>,
}

// ==================== 确定性二进制编码器 ====================

const SEC_STRINGS: u8 = 1;
const SEC_CONSTS: u8 = 2;
const SEC_LAYOUTS: u8 = 3;
const SEC_COLD_SCHEMAS: u8 = 4;
const SEC_EFFECTS: u8 = 5;
const SEC_FUNCTIONS: u8 = 6;

/// 将 `JbcModule` 确定性编码为规范 `.jbc` v0.1 二进制字节流（固定 120 字节头 + SHA-256 负载校验）。
pub fn encode_jbc(module: &JbcModule) -> Result<Vec<u8>, String> {
    // 保留调用方 `string_pool` 索引稳定性（确保指令内 `ConstStr` 索引不漂移），同时补齐全部元数据字符串
    let mut pool: Vec<String> = Vec::new();
    let mut str_map: HashMap<String, u32> = HashMap::new();
    if module.string_pool.is_empty() {
        pool.push(String::new());
        str_map.insert(String::new(), 0);
    } else {
        for s in &module.string_pool {
            let idx = pool.len() as u32;
            pool.push(s.clone());
            str_map.entry(s.clone()).or_insert(idx);
        }
    }

    // 收集所有尚未入池的元数据字符串并按字典序确定性追加
    let mut meta_strs = BTreeSet::new();
    for l in &module.layouts {
        meta_strs.insert(l.canonical_name.clone());
        match &l.kind {
            LayoutKind::Fixed { unit_name, .. } => {
                meta_strs.insert(unit_name.clone());
            }
            LayoutKind::Struct { fields } | LayoutKind::StateBlock { fields } => {
                for f in fields {
                    meta_strs.insert(f.name.clone());
                }
            }
            LayoutKind::Enum { variants, .. }
            | LayoutKind::StateMachine { variants, .. }
            | LayoutKind::StateMachineEvent { variants, .. } => {
                for v in variants {
                    meta_strs.insert(v.name.clone());
                    for f in &v.fields {
                        meta_strs.insert(f.name.clone());
                    }
                }
            }
            _ => {}
        }
    }
    for cs in &module.cold_schemas {
        meta_strs.insert(cs.canonical_name.clone());
    }
    for eff in &module.effects {
        meta_strs.insert(eff.canonical_id.clone());
        for m in &eff.methods {
            meta_strs.insert(m.name.clone());
        }
    }
    for f in &module.functions {
        meta_strs.insert(f.name.clone());
        meta_strs.insert(f.file.clone());
    }
    for s in meta_strs {
        if !str_map.contains_key(&s) {
            let idx = pool.len() as u32;
            str_map.insert(s.clone(), idx);
            pool.push(s);
        }
    }

    let sid = |s: &str| -> u32 { *str_map.get(s).expect("string must be interned") };

    let mut payload = Vec::new();

    // Section 1: StringPool
    let mut s1 = Vec::new();
    write_u32(&mut s1, pool.len() as u32);
    for s in &pool {
        write_u32(&mut s1, s.len() as u32);
        s1.extend_from_slice(s.as_bytes());
    }
    write_section(&mut payload, SEC_STRINGS, &s1)?;

    // Section 2: ConstPool
    let mut s2 = Vec::new();
    write_u32(&mut s2, module.const64.len() as u32);
    for &v in &module.const64 {
        s2.extend_from_slice(&v.to_le_bytes());
    }
    write_u32(&mut s2, module.const128.len() as u32);
    for &v in &module.const128 {
        s2.extend_from_slice(&v.to_le_bytes());
    }
    write_u32(&mut s2, module.jump_tables.len() as u32);
    for jt in &module.jump_tables {
        write_u32(&mut s2, jt.len() as u32);
        for &target in jt {
            write_u32(&mut s2, target);
        }
    }
    write_section(&mut payload, SEC_CONSTS, &s2)?;

    // Section 3: LayoutTable
    let mut s3 = Vec::new();
    write_u32(&mut s3, module.layouts.len() as u32);
    for l in &module.layouts {
        write_u32(&mut s3, sid(&l.canonical_name));
        write_u32(&mut s3, l.size);
        write_u32(&mut s3, l.align);
        write_u16(&mut s3, l.flags);
        match &l.kind {
            LayoutKind::Unit => s3.push(0),
            LayoutKind::Bool => s3.push(1),
            LayoutKind::Int(w) => {
                s3.push(2);
                s3.push(int_width_to_code(*w));
            }
            LayoutKind::Fixed { unit_name, scale } => {
                s3.push(3);
                write_u32(&mut s3, sid(unit_name));
                s3.push(*scale);
            }
            LayoutKind::Bps => s3.push(4),
            LayoutKind::Str => s3.push(5),
            LayoutKind::Struct { fields } => {
                s3.push(6);
                encode_fields(&mut s3, fields, &sid);
            }
            LayoutKind::StateBlock { fields } => {
                s3.push(7);
                encode_fields(&mut s3, fields, &sid);
            }
            LayoutKind::Enum {
                tag_bytes,
                payload_off,
                variants,
            } => {
                s3.push(8);
                s3.push(*tag_bytes);
                write_u32(&mut s3, *payload_off);
                encode_variants(&mut s3, variants, &sid);
            }
            LayoutKind::Option {
                payload_off,
                some_layout,
            } => {
                s3.push(9);
                write_u32(&mut s3, *payload_off);
                write_u32(&mut s3, *some_layout);
            }
            LayoutKind::Result {
                payload_off,
                ok_layout,
                err_layout,
            } => {
                s3.push(10);
                write_u32(&mut s3, *payload_off);
                write_u32(&mut s3, *ok_layout);
                write_u32(&mut s3, *err_layout);
            }
            LayoutKind::Array {
                elem_layout,
                cap,
                stride,
            } => {
                s3.push(11);
                write_u32(&mut s3, *elem_layout);
                write_u32(&mut s3, *cap);
                write_u32(&mut s3, *stride);
            }
            LayoutKind::FixedStr { cap } => {
                s3.push(12);
                write_u32(&mut s3, *cap);
            }
            LayoutKind::RingBuf {
                elem_layout,
                cap,
                stride,
                slots_off,
            } => {
                s3.push(13);
                write_u32(&mut s3, *elem_layout);
                write_u32(&mut s3, *cap);
                write_u32(&mut s3, *stride);
                write_u32(&mut s3, *slots_off);
            }
            LayoutKind::StateMachine {
                tag_bytes,
                payload_off,
                variants,
                step_fn_id,
            } => {
                s3.push(14);
                s3.push(*tag_bytes);
                write_u32(&mut s3, *payload_off);
                write_u32(&mut s3, *step_fn_id);
                encode_variants(&mut s3, variants, &sid);
            }
            LayoutKind::StateMachineEvent {
                tag_bytes,
                payload_off,
                variants,
            } => {
                s3.push(15);
                s3.push(*tag_bytes);
                write_u32(&mut s3, *payload_off);
                encode_variants(&mut s3, variants, &sid);
            }
            LayoutKind::StateMachineError { str_layout } => {
                s3.push(16);
                write_u32(&mut s3, *str_layout);
            }
            LayoutKind::HotStrBuf => s3.push(17),
            LayoutKind::HotList { elem_layout } => {
                s3.push(18);
                write_u32(&mut s3, *elem_layout);
            }
            LayoutKind::HotMap {
                key_layout,
                val_layout,
            } => {
                s3.push(19);
                write_u32(&mut s3, *key_layout);
                write_u32(&mut s3, *val_layout);
            }
            LayoutKind::HotSet { elem_layout } => {
                s3.push(20);
                write_u32(&mut s3, *elem_layout);
            }
            LayoutKind::HotJson => s3.push(21),
        }
    }
    write_section(&mut payload, SEC_LAYOUTS, &s3)?;

    // Section 4: ColdSchemaTable
    let mut s4 = Vec::new();
    write_u32(&mut s4, module.cold_schemas.len() as u32);
    for cs in &module.cold_schemas {
        write_u32(&mut s4, sid(&cs.canonical_name));
        s4.push(cs.role as u8);
        write_u32(&mut s4, cs.layout_id);
        write_u32(&mut s4, cs.size);
        write_u32(&mut s4, cs.align);
        s4.extend_from_slice(&cs.schema_hash);
    }
    write_section(&mut payload, SEC_COLD_SCHEMAS, &s4)?;

    // Section 5: EffectTable + EffectCallSite (+ v0.2 EffectHandlerTable)
    let is_v2 = module.format_minor >= 2;
    let mut s5 = Vec::new();
    write_u32(&mut s5, module.effects.len() as u32);
    for eff in &module.effects {
        write_u32(&mut s5, sid(&eff.canonical_id));
        s5.push(u8::from(eff.is_forbidden_hotfix));
        write_u32(&mut s5, eff.methods.len() as u32);
        for m in &eff.methods {
            write_u32(&mut s5, sid(&m.name));
            if is_v2 {
                s5.push(u8::from(m.is_async));
            }
            s5.push(u8::from(m.has_sret));
            write_u32(&mut s5, m.sret_layout_id);
            write_u32(&mut s5, m.param_reg_tys.len() as u32);
            for &rt in &m.param_reg_tys {
                encode_reg_ty(&mut s5, rt);
            }
            encode_reg_ty(&mut s5, m.ret_reg_ty);
        }
    }
    write_u32(&mut s5, module.effect_call_sites.len() as u32);
    for cs in &module.effect_call_sites {
        write_u16(&mut s5, cs.eff_id);
        write_u16(&mut s5, cs.method_idx);
    }
    if is_v2 {
        write_u32(&mut s5, module.effect_handlers.len() as u32);
        for h in &module.effect_handlers {
            write_u16(&mut s5, h.eff_id);
            write_u32(&mut s5, h.capture_reg_tys.len() as u32);
            for &rt in &h.capture_reg_tys {
                encode_reg_ty(&mut s5, rt);
            }
            write_u32(&mut s5, h.method_fn_ids.len() as u32);
            for &fid in &h.method_fn_ids {
                write_u32(&mut s5, fid);
            }
        }
    }
    write_section(&mut payload, SEC_EFFECTS, &s5)?;

    // Section 6: FunctionTable
    let mut s6 = Vec::new();
    write_u32(&mut s6, module.functions.len() as u32);
    for f in &module.functions {
        write_u32(&mut s6, sid(&f.name));
        write_u32(&mut s6, sid(&f.file));
        s6.push(match f.module_kind {
            ModuleKind::Normal => 0,
            ModuleKind::State => 1,
            ModuleKind::Hotfix => 2,
        });
        write_u32(&mut s6, f.fn_flags);
        write_u16(&mut s6, f.param_reg_slots);
        s6.push(u8::from(f.has_sret));
        encode_reg_ty(&mut s6, f.ret_reg_ty);
        write_u32(&mut s6, f.sret_layout_id);
        write_u32(&mut s6, f.frame_mem_bytes);
        write_u32(&mut s6, f.frame_slots.len() as u32);
        for sl in &f.frame_slots {
            write_u32(&mut s6, sl.offset);
            write_u32(&mut s6, sl.layout_id);
        }
        write_u32(&mut s6, f.reg_types.len() as u32);
        for &rt in &f.reg_types {
            encode_reg_ty(&mut s6, rt);
        }
        write_u32(&mut s6, f.required_effects.len() as u32);
        for &e in &f.required_effects {
            write_u16(&mut s6, e);
        }
        write_u32(&mut s6, f.reads_states.len() as u32);
        for &r in &f.reads_states {
            write_u32(&mut s6, r);
        }
        write_u32(&mut s6, f.code.len() as u32);
        for &ins in &f.code {
            s6.extend_from_slice(&ins.to_le_bytes());
        }
        write_u32(&mut s6, f.line_table.len() as u32);
        for &(pc, line) in &f.line_table {
            write_u32(&mut s6, pc);
            write_u32(&mut s6, line);
        }
    }
    write_section(&mut payload, SEC_FUNCTIONS, &s6)?;

    let payload_sha = sha256_bytes(&payload);
    let mut out = Vec::with_capacity(JBC_HEADER_LEN + payload.len());
    out.extend_from_slice(&JBC_MAGIC);
    write_u16(&mut out, module.format_major);
    write_u16(&mut out, module.format_minor);
    write_u32(&mut out, module.flags);
    write_u32(&mut out, module.entry_fn_id);
    out.extend_from_slice(&module.cold_schema_hash);
    out.extend_from_slice(&module.export_abi_hash);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_sha);
    debug_assert_eq!(out.len(), JBC_HEADER_LEN);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_section(payload: &mut Vec<u8>, tag: u8, body: &[u8]) -> Result<(), String> {
    let len = u32::try_from(body.len()).map_err(|_| "section length exceeds u32".to_string())?;
    payload.push(tag);
    write_u32(payload, len);
    payload.extend_from_slice(body);
    Ok(())
}

fn encode_fields(out: &mut Vec<u8>, fields: &[FieldDesc], sid: &impl Fn(&str) -> u32) {
    write_u32(out, fields.len() as u32);
    for f in fields {
        write_u32(out, sid(&f.name));
        write_u32(out, f.offset);
        write_u32(out, f.layout_id);
        match f.refinement {
            None => out.push(0),
            Some((lo, hi)) => {
                out.push(1);
                out.extend_from_slice(&lo.to_le_bytes());
                out.extend_from_slice(&hi.to_le_bytes());
            }
        }
    }
}

fn encode_variants(out: &mut Vec<u8>, variants: &[VariantDesc], sid: &impl Fn(&str) -> u32) {
    write_u32(out, variants.len() as u32);
    for v in variants {
        write_u32(out, sid(&v.name));
        out.push(u8::from(v.is_initial));
        out.push(u8::from(v.is_terminal));
        encode_fields(out, &v.fields, sid);
    }
}

fn encode_reg_ty(out: &mut Vec<u8>, rt: RegTy) {
    match rt {
        RegTy::Void => out.push(0),
        RegTy::Bool => out.push(1),
        RegTy::I8 => out.push(2),
        RegTy::I16 => out.push(3),
        RegTy::I32 => out.push(4),
        RegTy::I64 => out.push(5),
        RegTy::U8 => out.push(6),
        RegTy::U16 => out.push(7),
        RegTy::U32 => out.push(8),
        RegTy::U64 => out.push(9),
        RegTy::I128Lo => out.push(10),
        RegTy::I128Hi => out.push(11),
        RegTy::Str => out.push(12),
        RegTy::MutPtr(l) => {
            out.push(13);
            write_u32(out, l);
        }
        RegTy::ConstPtr(l) => {
            out.push(14);
            write_u32(out, l);
        }
        RegTy::StateView(l) => {
            out.push(15);
            write_u32(out, l);
        }
        RegTy::Slice(l) => {
            out.push(16);
            write_u32(out, l);
        }
        RegTy::OptSlice(l) => {
            out.push(17);
            write_u32(out, l);
        }
        RegTy::HotHandle(l) => {
            out.push(18);
            write_u32(out, l);
        }
    }
}

// ==================== 零 Panic Fail-Closed 解码器（同时承载 P1 容器与配额校验） ====================

struct Reader<'a> {
    file: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(file: &'a str, bytes: &'a [u8]) -> Self {
        Self {
            file,
            bytes,
            pos: 0,
        }
    }

    fn err_trunc(&self, detail: impl Into<String>) -> Box<Diagnostic> {
        Box::new(
            Diagnostic::error_key(
                "E_JBC_TRUNCATED",
                "E_JBC_TRUNCATED.msg",
                self.file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", detail.into()),
        )
    }

    fn err_limit(&self, detail: impl Into<String>) -> Box<Diagnostic> {
        Box::new(
            Diagnostic::error_key(
                "E_JBC_LIMIT_EXCEEDED",
                "E_JBC_LIMIT_EXCEEDED.msg",
                self.file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", detail.into()),
        )
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], Box<Diagnostic>> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| self.err_trunc("offset overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| self.err_trunc(format!("need {n} bytes, remaining {}", self.remaining())))?;
        self.pos = end;
        Ok(slice)
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_u8(&mut self) -> Result<u8, Box<Diagnostic>> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_bool_u8(&mut self, field: &str) -> Result<bool, Box<Diagnostic>> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(self.err_trunc(format!("bool field '{field}' = {v} (expected 0/1)"))),
        }
    }

    fn read_u16(&mut self) -> Result<u16, Box<Diagnostic>> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, Box<Diagnostic>> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, Box<Diagnostic>> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i128(&mut self) -> Result<i128, Box<Diagnostic>> {
        let b = self.read_bytes(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(i128::from_le_bytes(arr))
    }

    fn read_hash32(&mut self) -> Result<[u8; 32], Box<Diagnostic>> {
        let b = self.read_bytes(32)?;
        let mut arr = [0u8; 32];
        arr.copy_from_slice(b);
        Ok(arr)
    }

    fn read_section_slice(&mut self, expected_tag: u8) -> Result<&'a [u8], Box<Diagnostic>> {
        let tag = self.read_u8()?;
        if tag != expected_tag {
            return Err(self.err_trunc(format!("expected section tag {expected_tag}, got {tag}")));
        }
        let len = self.read_u32()? as usize;
        self.read_bytes(len)
    }

    fn ensure_eof(&self, sec_name: &str) -> Result<(), Box<Diagnostic>> {
        if self.remaining() != 0 {
            return Err(self.err_trunc(format!(
                "section {sec_name} has {} trailing unconsumed bytes",
                self.remaining()
            )));
        }
        Ok(())
    }
}

/// 零 panic 解码 `.jbc` 字节流（完整执行 P1 魔数/版本/标志/长度/SHA-256/资源配额/UTF-8 校验）。
pub fn decode_jbc(file: &str, bytes: &[u8]) -> Result<JbcModule, Box<Diagnostic>> {
    if bytes.len() < 4 {
        return Err(Box::new(
            Diagnostic::error_key(
                "E_JBC_TRUNCATED",
                "E_JBC_TRUNCATED.msg",
                file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", format!("file size {} < 120-byte header", bytes.len())),
        ));
    }
    if bytes[..4] != JBC_MAGIC {
        return Err(Box::new(Diagnostic::error_key(
            "E_JBC_BAD_MAGIC",
            "E_JBC_BAD_MAGIC.msg",
            file,
            Span::new(1, 1, 1),
        )));
    }
    if bytes.len() < JBC_HEADER_LEN {
        return Err(Box::new(
            Diagnostic::error_key(
                "E_JBC_TRUNCATED",
                "E_JBC_TRUNCATED.msg",
                file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", format!("file size {} < 120-byte header", bytes.len())),
        ));
    }

    let mut hdr = Reader::new(file, &bytes[..JBC_HEADER_LEN]);
    let _ = hdr.read_bytes(4)?;
    let format_major = hdr.read_u16()?;
    let format_minor = hdr.read_u16()?;
    if format_major != JBC_FORMAT_MAJOR || format_minor == 0 || format_minor > JBC_FORMAT_MINOR {
        return Err(Box::new(
            Diagnostic::error_key(
                "E_JBC_UNSUPPORTED_VERSION",
                "E_JBC_UNSUPPORTED_VERSION.msg",
                file,
                Span::new(1, 1, 1),
            )
            .with_arg("major", format_major.to_string())
            .with_arg("minor", format_minor.to_string()),
        ));
    }
    let flags = hdr.read_u32()?;
    if (flags & !jbc_flags::ALL_KNOWN) != 0 {
        return Err(hdr.err_trunc(format!("header has non-zero reserved flags 0x{flags:08x}")));
    }
    let entry_fn_id = hdr.read_u32()?;
    let cold_schema_hash = hdr.read_hash32()?;
    let export_abi_hash = hdr.read_hash32()?;
    let payload_len = hdr.read_u64()?;
    let payload_sha256 = hdr.read_hash32()?;

    let actual_payload = &bytes[JBC_HEADER_LEN..];
    if (actual_payload.len() as u64) != payload_len {
        return Err(hdr.err_trunc(format!(
            "declared payload_len={payload_len} != actual {} bytes",
            actual_payload.len()
        )));
    }
    if sha256_bytes(actual_payload) != payload_sha256 {
        return Err(Box::new(Diagnostic::error_key(
            "E_JBC_BAD_CHECKSUM",
            "E_JBC_BAD_CHECKSUM.msg",
            file,
            Span::new(1, 1, 1),
        )));
    }

    let mut pr = Reader::new(file, actual_payload);

    // Section 1: StringPool
    let s1_bytes = pr.read_section_slice(SEC_STRINGS)?;
    if s1_bytes.len() > jbc_limits::MAX_STRING_POOL_BYTES {
        return Err(pr.err_limit(format!(
            "StringPool bytes {} exceeds limit {}",
            s1_bytes.len(),
            jbc_limits::MAX_STRING_POOL_BYTES
        )));
    }
    let mut r1 = Reader::new(file, s1_bytes);
    let str_count = r1.read_u32()? as usize;
    if str_count == 0 {
        return Err(Box::new(
            Diagnostic::error_key(
                "E_JBC_INVALID_UTF8",
                "E_JBC_INVALID_UTF8.msg",
                file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", "StringPool must not be empty (index 0 must be \"\")"),
        ));
    }
    if str_count > jbc_limits::MAX_CONST_COUNT * 4 {
        return Err(r1.err_limit(format!("StringPool count {str_count} exceeds limit")));
    }
    let mut string_pool = Vec::with_capacity(str_count.min(1024));
    let mut total_str_bytes = 0usize;
    for idx in 0..str_count {
        let blen = r1.read_u32()? as usize;
        total_str_bytes = total_str_bytes
            .checked_add(blen)
            .ok_or_else(|| r1.err_limit("StringPool total bytes overflow"))?;
        if total_str_bytes > jbc_limits::MAX_STRING_POOL_BYTES {
            return Err(r1.err_limit(format!(
                "StringPool total bytes exceeds limit {}",
                jbc_limits::MAX_STRING_POOL_BYTES
            )));
        }
        let raw = r1.read_bytes(blen)?;
        let s = std::str::from_utf8(raw).map_err(|_| {
            Box::new(
                Diagnostic::error_key(
                    "E_JBC_INVALID_UTF8",
                    "E_JBC_INVALID_UTF8.msg",
                    file,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", format!("StringPool[{idx}] invalid UTF-8")),
            )
        })?;
        string_pool.push(s.to_string());
    }
    r1.ensure_eof("StringPool")?;
    if !string_pool[0].is_empty() {
        return Err(Box::new(
            Diagnostic::error_key(
                "E_JBC_INVALID_UTF8",
                "E_JBC_INVALID_UTF8.msg",
                file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", "StringPool[0] must be \"\""),
        ));
    }

    let get_str = |id: u32| -> Result<String, Box<Diagnostic>> {
        string_pool.get(id as usize).cloned().ok_or_else(|| {
            Box::new(
                Diagnostic::error_key(
                    "E_JBC_OFFSET_OOB",
                    "E_JBC_OFFSET_OOB.msg",
                    file,
                    Span::new(1, 1, 1),
                )
                .with_arg("func", "<module>")
                .with_arg("pc", "0")
                .with_arg("detail", format!("StringPool index {id} out of bounds")),
            )
        })
    };

    // Section 2: ConstPool
    let s2_bytes = pr.read_section_slice(SEC_CONSTS)?;
    let mut r2 = Reader::new(file, s2_bytes);
    let c64_count = r2.read_u32()? as usize;
    if c64_count > jbc_limits::MAX_CONST_COUNT {
        return Err(r2.err_limit(format!("const64 count {c64_count} exceeds limit")));
    }
    let mut const64 = Vec::with_capacity(c64_count.min(1024));
    for _ in 0..c64_count {
        const64.push(r2.read_u64()?);
    }
    let c128_count = r2.read_u32()? as usize;
    if c128_count > jbc_limits::MAX_CONST_COUNT {
        return Err(r2.err_limit(format!("const128 count {c128_count} exceeds limit")));
    }
    let mut const128 = Vec::with_capacity(c128_count.min(256));
    for _ in 0..c128_count {
        const128.push(r2.read_i128()?);
    }
    let jt_count = r2.read_u32()? as usize;
    if jt_count > jbc_limits::MAX_JUMP_TABLES {
        return Err(r2.err_limit(format!("jump_tables count {jt_count} exceeds limit")));
    }
    let mut jump_tables = Vec::with_capacity(jt_count.min(256));
    let mut total_jt_entries = 0usize;
    for _ in 0..jt_count {
        let len = r2.read_u32()? as usize;
        total_jt_entries = total_jt_entries
            .checked_add(len)
            .ok_or_else(|| r2.err_limit("jump_tables total entries overflow"))?;
        if total_jt_entries > jbc_limits::MAX_JUMP_TABLE_ENTRIES {
            return Err(r2.err_limit("jump_tables total entries exceeds limit"));
        }
        let mut tbl = Vec::with_capacity(len.min(256));
        for _ in 0..len {
            tbl.push(r2.read_u32()?);
        }
        jump_tables.push(tbl);
    }
    r2.ensure_eof("ConstPool")?;

    // Section 3: LayoutTable
    let s3_bytes = pr.read_section_slice(SEC_LAYOUTS)?;
    let mut r3 = Reader::new(file, s3_bytes);
    let layout_count = r3.read_u32()? as usize;
    if layout_count > jbc_limits::MAX_LAYOUT_COUNT {
        return Err(r3.err_limit(format!("LayoutTable count {layout_count} exceeds limit")));
    }
    let mut layouts = Vec::with_capacity(layout_count.min(256));
    for _ in 0..layout_count {
        let canonical_name = get_str(r3.read_u32()?)?;
        let size = r3.read_u32()?;
        let align = r3.read_u32()?;
        let lflags = r3.read_u16()?;
        let kind_tag = r3.read_u8()?;
        let kind = match kind_tag {
            0 => LayoutKind::Unit,
            1 => LayoutKind::Bool,
            2 => {
                let wc = r3.read_u8()?;
                let w = code_to_int_width(wc).ok_or_else(|| {
                    Box::new(
                        Diagnostic::error_key(
                            "E_JBC_INVALID_LAYOUT",
                            "E_JBC_INVALID_LAYOUT.msg",
                            file,
                            Span::new(1, 1, 1),
                        )
                        .with_arg("detail", format!("invalid integer width code {wc}")),
                    )
                })?;
                LayoutKind::Int(w)
            }
            3 => {
                let unit_name = get_str(r3.read_u32()?)?;
                let scale = r3.read_u8()?;
                LayoutKind::Fixed { unit_name, scale }
            }
            4 => LayoutKind::Bps,
            5 => LayoutKind::Str,
            6 => LayoutKind::Struct {
                fields: decode_fields(&mut r3, &get_str)?,
            },
            7 => LayoutKind::StateBlock {
                fields: decode_fields(&mut r3, &get_str)?,
            },
            8 => {
                let tag_bytes = r3.read_u8()?;
                let payload_off = r3.read_u32()?;
                let variants = decode_variants(&mut r3, &get_str)?;
                LayoutKind::Enum {
                    tag_bytes,
                    payload_off,
                    variants,
                }
            }
            9 => LayoutKind::Option {
                payload_off: r3.read_u32()?,
                some_layout: r3.read_u32()?,
            },
            10 => LayoutKind::Result {
                payload_off: r3.read_u32()?,
                ok_layout: r3.read_u32()?,
                err_layout: r3.read_u32()?,
            },
            11 => LayoutKind::Array {
                elem_layout: r3.read_u32()?,
                cap: r3.read_u32()?,
                stride: r3.read_u32()?,
            },
            12 => LayoutKind::FixedStr { cap: r3.read_u32()? },
            13 => LayoutKind::RingBuf {
                elem_layout: r3.read_u32()?,
                cap: r3.read_u32()?,
                stride: r3.read_u32()?,
                slots_off: r3.read_u32()?,
            },
            14 => {
                let tag_bytes = r3.read_u8()?;
                let payload_off = r3.read_u32()?;
                let step_fn_id = r3.read_u32()?;
                let variants = decode_variants(&mut r3, &get_str)?;
                LayoutKind::StateMachine {
                    tag_bytes,
                    payload_off,
                    variants,
                    step_fn_id,
                }
            }
            15 => {
                let tag_bytes = r3.read_u8()?;
                let payload_off = r3.read_u32()?;
                let variants = decode_variants(&mut r3, &get_str)?;
                LayoutKind::StateMachineEvent {
                    tag_bytes,
                    payload_off,
                    variants,
                }
            }
            16 => LayoutKind::StateMachineError {
                str_layout: r3.read_u32()?,
            },
            17 => LayoutKind::HotStrBuf,
            18 => LayoutKind::HotList {
                elem_layout: r3.read_u32()?,
            },
            19 => LayoutKind::HotMap {
                key_layout: r3.read_u32()?,
                val_layout: r3.read_u32()?,
            },
            20 => LayoutKind::HotSet {
                elem_layout: r3.read_u32()?,
            },
            21 => LayoutKind::HotJson,
            other => {
                return Err(Box::new(
                    Diagnostic::error_key(
                        "E_JBC_INVALID_LAYOUT",
                        "E_JBC_INVALID_LAYOUT.msg",
                        file,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", format!("unknown LayoutKind tag {other}")),
                ));
            }
        };
        layouts.push(TypeLayout {
            canonical_name,
            kind,
            size,
            align,
            flags: lflags,
        });
    }
    r3.ensure_eof("LayoutTable")?;

    // Section 4: ColdSchemaTable
    let s4_bytes = pr.read_section_slice(SEC_COLD_SCHEMAS)?;
    let mut r4 = Reader::new(file, s4_bytes);
    let cs_count = r4.read_u32()? as usize;
    if cs_count > jbc_limits::MAX_COLD_SCHEMA_COUNT {
        return Err(r4.err_limit(format!("ColdSchemaTable count {cs_count} exceeds limit")));
    }
    let mut cold_schemas = Vec::with_capacity(cs_count.min(128));
    for _ in 0..cs_count {
        let canonical_name = get_str(r4.read_u32()?)?;
        let role_raw = r4.read_u8()?;
        let role = ColdSchemaRole::from_u8(role_raw).ok_or_else(|| {
            Box::new(
                Diagnostic::error_key(
                    "E_JBC_COLD_SCHEMA_INVALID",
                    "E_JBC_COLD_SCHEMA_INVALID.msg",
                    file,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", format!("invalid ColdRole code {role_raw}")),
            )
        })?;
        let layout_id = r4.read_u32()?;
        let size = r4.read_u32()?;
        let align = r4.read_u32()?;
        let schema_hash = r4.read_hash32()?;
        cold_schemas.push(ColdSchemaEntry {
            canonical_name,
            role,
            layout_id,
            size,
            align,
            schema_hash,
        });
    }
    r4.ensure_eof("ColdSchemaTable")?;

    // Section 5: EffectTable (+ v0.2 EffectHandlerTable)
    let is_v2 = format_minor >= 2;
    let s5_bytes = pr.read_section_slice(SEC_EFFECTS)?;
    let mut r5 = Reader::new(file, s5_bytes);
    let eff_count = r5.read_u32()? as usize;
    if eff_count > jbc_limits::MAX_EFFECT_COUNT {
        return Err(r5.err_limit(format!("EffectTable count {eff_count} exceeds limit")));
    }
    let mut effects = Vec::with_capacity(eff_count.min(64));
    for _ in 0..eff_count {
        let canonical_id = get_str(r5.read_u32()?)?;
        let is_forbidden_hotfix = r5.read_bool_u8("is_forbidden_hotfix")?;
        let m_count = r5.read_u32()? as usize;
        if m_count > MAX_FIELDS_PER_RECORD {
            return Err(r5.err_limit(format!("effect method count {m_count} exceeds limit")));
        }
        let mut methods = Vec::with_capacity(m_count.min(32));
        for _ in 0..m_count {
            let name = get_str(r5.read_u32()?)?;
            let is_async = if is_v2 {
                r5.read_bool_u8("is_async")?
            } else {
                false
            };
            let has_sret = r5.read_bool_u8("has_sret")?;
            let sret_layout_id = r5.read_u32()?;
            let p_count = r5.read_u32()? as usize;
            if p_count > 1024 {
                return Err(r5.err_limit(format!("effect method param count {p_count} exceeds limit")));
            }
            let mut param_reg_tys = Vec::with_capacity(p_count);
            for _ in 0..p_count {
                param_reg_tys.push(decode_reg_ty(&mut r5)?);
            }
            let ret_reg_ty = decode_reg_ty(&mut r5)?;
            methods.push(EffectMethodDesc {
                name,
                is_async,
                has_sret,
                sret_layout_id,
                param_reg_tys,
                ret_reg_ty,
            });
        }
        effects.push(EffectDesc {
            canonical_id,
            is_forbidden_hotfix,
            methods,
        });
    }
    let site_count = r5.read_u32()? as usize;
    if site_count > jbc_limits::MAX_EFFECT_CALL_SITES {
        return Err(r5.err_limit(format!("EffectCallSite count {site_count} exceeds limit")));
    }
    let mut effect_call_sites = Vec::with_capacity(site_count.min(128));
    for _ in 0..site_count {
        effect_call_sites.push(EffectCallSite {
            eff_id: r5.read_u16()?,
            method_idx: r5.read_u16()?,
        });
    }
    let mut effect_handlers = Vec::new();
    if is_v2 {
        let h_count = r5.read_u32()? as usize;
        if h_count > jbc_limits::MAX_EFFECT_HANDLERS {
            return Err(r5.err_limit(format!("EffectHandlerTable count {h_count} exceeds limit")));
        }
        effect_handlers = Vec::with_capacity(h_count.min(64));
        for _ in 0..h_count {
            let eff_id = r5.read_u16()?;
            let cap_count = r5.read_u32()? as usize;
            if cap_count > jbc_limits::MAX_HANDLER_CAPTURES {
                return Err(r5.err_limit(format!("EffectHandler captures {cap_count} exceeds limit")));
            }
            let mut capture_reg_tys = Vec::with_capacity(cap_count.min(64));
            for _ in 0..cap_count {
                capture_reg_tys.push(decode_reg_ty(&mut r5)?);
            }
            let fn_count = r5.read_u32()? as usize;
            if fn_count > MAX_FIELDS_PER_RECORD {
                return Err(r5.err_limit(format!("EffectHandler methods {fn_count} exceeds limit")));
            }
            let mut method_fn_ids = Vec::with_capacity(fn_count.min(32));
            for _ in 0..fn_count {
                method_fn_ids.push(r5.read_u32()?);
            }
            effect_handlers.push(EffectHandlerDesc {
                eff_id,
                capture_reg_tys,
                method_fn_ids,
            });
        }
    }
    r5.ensure_eof("EffectTable")?;

    // Section 6: FunctionTable
    let s6_bytes = pr.read_section_slice(SEC_FUNCTIONS)?;
    let mut r6 = Reader::new(file, s6_bytes);
    let fn_count = r6.read_u32()? as usize;
    if fn_count > jbc_limits::MAX_FN_COUNT {
        return Err(r6.err_limit(format!("FunctionTable count {fn_count} exceeds limit")));
    }
    let mut functions = Vec::with_capacity(fn_count.min(256));
    for _ in 0..fn_count {
        let name = get_str(r6.read_u32()?)?;
        let f_file = get_str(r6.read_u32()?)?;
        let mk_raw = r6.read_u8()?;
        let module_kind = match mk_raw {
            0 => ModuleKind::Normal,
            1 => ModuleKind::State,
            2 => ModuleKind::Hotfix,
            _ => {
                return Err(Box::new(
                    Diagnostic::error_key(
                        "E_JBC_INVALID_FN",
                        "E_JBC_INVALID_FN.msg",
                        file,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", format!("fn '{name}' invalid module_kind={mk_raw}")),
                ));
            }
        };
        let f_flags = r6.read_u32()?;
        let param_reg_slots = r6.read_u16()?;
        let has_sret = r6.read_bool_u8("has_sret")?;
        let ret_reg_ty = decode_reg_ty(&mut r6)?;
        let sret_layout_id = r6.read_u32()?;
        let frame_mem_bytes = r6.read_u32()?;
        if (frame_mem_bytes as usize) > jbc_limits::MAX_FRAME_MEM_BYTES {
            return Err(r6.err_limit(format!(
                "fn '{name}' frame_mem_bytes={frame_mem_bytes} exceeds limit {}",
                jbc_limits::MAX_FRAME_MEM_BYTES
            )));
        }
        let slot_count = r6.read_u32()? as usize;
        if slot_count > jbc_limits::MAX_FRAME_SLOTS_PER_FN {
            return Err(r6.err_limit(format!("fn '{name}' frame_slots count {slot_count} exceeds limit")));
        }
        let mut frame_slots = Vec::with_capacity(slot_count.min(128));
        for _ in 0..slot_count {
            frame_slots.push(FrameSlotDesc {
                offset: r6.read_u32()?,
                layout_id: r6.read_u32()?,
            });
        }
        let reg_count = r6.read_u32()? as usize;
        if reg_count > jbc_limits::MAX_REGS_PER_FN {
            return Err(r6.err_limit(format!(
                "fn '{name}' reg_count={reg_count} exceeds limit {}",
                jbc_limits::MAX_REGS_PER_FN
            )));
        }
        let mut reg_types = Vec::with_capacity(reg_count.min(256));
        for _ in 0..reg_count {
            reg_types.push(decode_reg_ty(&mut r6)?);
        }
        let req_eff_count = r6.read_u32()? as usize;
        if req_eff_count > jbc_limits::MAX_EFFECT_COUNT {
            return Err(r6.err_limit(format!("fn '{name}' required_effects count exceeds limit")));
        }
        let mut required_effects = Vec::with_capacity(req_eff_count.min(32));
        for _ in 0..req_eff_count {
            required_effects.push(r6.read_u16()?);
        }
        let reads_count = r6.read_u32()? as usize;
        if reads_count > jbc_limits::MAX_COLD_SCHEMA_COUNT {
            return Err(r6.err_limit(format!("fn '{name}' reads_states count exceeds limit")));
        }
        let mut reads_states = Vec::with_capacity(reads_count.min(32));
        for _ in 0..reads_count {
            reads_states.push(r6.read_u32()?);
        }
        let code_len = r6.read_u32()? as usize;
        if code_len > jbc_limits::MAX_CODE_LEN_PER_FN {
            return Err(r6.err_limit(format!(
                "fn '{name}' code_len={code_len} exceeds limit {}",
                jbc_limits::MAX_CODE_LEN_PER_FN
            )));
        }
        let mut code = Vec::with_capacity(code_len.min(1024));
        for _ in 0..code_len {
            code.push(r6.read_u64()?);
        }
        let line_count = r6.read_u32()? as usize;
        if line_count > jbc_limits::MAX_CODE_LEN_PER_FN {
            return Err(r6.err_limit(format!("fn '{name}' line_table exceeds limit")));
        }
        let mut line_table = Vec::with_capacity(line_count.min(256));
        for _ in 0..line_count {
            line_table.push((r6.read_u32()?, r6.read_u32()?));
        }
        functions.push(JbcFunc {
            name,
            file: f_file,
            module_kind,
            fn_flags: f_flags,
            param_reg_slots,
            has_sret,
            ret_reg_ty,
            sret_layout_id,
            frame_mem_bytes,
            frame_slots,
            reg_types,
            required_effects,
            reads_states,
            code,
            line_table,
        });
    }
    r6.ensure_eof("FunctionTable")?;
    pr.ensure_eof("Payload")?;

    Ok(JbcModule {
        format_major,
        format_minor,
        flags,
        entry_fn_id,
        cold_schema_hash,
        export_abi_hash,
        string_pool,
        const64,
        const128,
        jump_tables,
        layouts,
        cold_schemas,
        effects,
        effect_call_sites,
        effect_handlers,
        functions,
    })
}

fn decode_fields(
    r: &mut Reader<'_>,
    get_str: &impl Fn(u32) -> Result<String, Box<Diagnostic>>,
) -> Result<Vec<FieldDesc>, Box<Diagnostic>> {
    let count = r.read_u32()? as usize;
    if count > MAX_FIELDS_PER_RECORD {
        return Err(r.err_limit(format!("field count {count} exceeds limit {MAX_FIELDS_PER_RECORD}")));
    }
    let mut fields = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let name = get_str(r.read_u32()?)?;
        let offset = r.read_u32()?;
        let layout_id = r.read_u32()?;
        let has_ref = r.read_bool_u8("has_refinement")?;
        let refinement = if has_ref {
            let lo = r.read_i128()?;
            let hi = r.read_i128()?;
            Some((lo, hi))
        } else {
            None
        };
        fields.push(FieldDesc {
            name,
            offset,
            layout_id,
            refinement,
        });
    }
    Ok(fields)
}

fn decode_variants(
    r: &mut Reader<'_>,
    get_str: &impl Fn(u32) -> Result<String, Box<Diagnostic>>,
) -> Result<Vec<VariantDesc>, Box<Diagnostic>> {
    let count = r.read_u32()? as usize;
    if count > MAX_ENUM_VARIANTS {
        return Err(r.err_limit(format!("variant count {count} exceeds limit {MAX_ENUM_VARIANTS}")));
    }
    let mut variants = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let name = get_str(r.read_u32()?)?;
        let is_initial = r.read_bool_u8("is_initial")?;
        let is_terminal = r.read_bool_u8("is_terminal")?;
        let fields = decode_fields(r, get_str)?;
        variants.push(VariantDesc {
            name,
            is_initial,
            is_terminal,
            fields,
        });
    }
    Ok(variants)
}

fn decode_reg_ty(r: &mut Reader<'_>) -> Result<RegTy, Box<Diagnostic>> {
    let tag = r.read_u8()?;
    match tag {
        0 => Ok(RegTy::Void),
        1 => Ok(RegTy::Bool),
        2 => Ok(RegTy::I8),
        3 => Ok(RegTy::I16),
        4 => Ok(RegTy::I32),
        5 => Ok(RegTy::I64),
        6 => Ok(RegTy::U8),
        7 => Ok(RegTy::U16),
        8 => Ok(RegTy::U32),
        9 => Ok(RegTy::U64),
        10 => Ok(RegTy::I128Lo),
        11 => Ok(RegTy::I128Hi),
        12 => Ok(RegTy::Str),
        13 => Ok(RegTy::MutPtr(r.read_u32()?)),
        14 => Ok(RegTy::ConstPtr(r.read_u32()?)),
        15 => Ok(RegTy::StateView(r.read_u32()?)),
        16 => Ok(RegTy::Slice(r.read_u32()?)),
        17 => Ok(RegTy::OptSlice(r.read_u32()?)),
        18 => Ok(RegTy::HotHandle(r.read_u32()?)),
        other => Err(r.err_trunc(format!("invalid RegTy tag {other}"))),
    }
}

// ==================== 人类可读反汇编器 ====================

/// 将 `.jbc` 模块反汇编为可读工程摘要（含头部指纹、布局表、冷态表、效应表与全部指令）。
pub fn disasm_module(m: &JbcModule) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "JBC v{}.{} flags=0x{:08x} entry_fn={}",
        m.format_major,
        m.format_minor,
        m.flags,
        if m.entry_fn_id == u32::MAX {
            "<none>".to_string()
        } else {
            m.entry_fn_id.to_string()
        }
    );
    let _ = writeln!(out, "cold_schema_hash: {}", hash_to_hex(&m.cold_schema_hash));
    let _ = writeln!(out, "export_abi_hash:  {}", hash_to_hex(&m.export_abi_hash));
    let _ = writeln!(
        out,
        "pools: strings={} const64={} const128={} jump_tables={}",
        m.string_pool.len(),
        m.const64.len(),
        m.const128.len(),
        m.jump_tables.len()
    );

    let _ = writeln!(out, "\n[Layouts ({})]", m.layouts.len());
    for (i, l) in m.layouts.iter().enumerate() {
        let _ = writeln!(
            out,
            "  L{i}: {} size={} align={} flags=0x{:04x}",
            l.canonical_name, l.size, l.align, l.flags
        );
    }

    let _ = writeln!(out, "\n[ColdSchemas ({})]", m.cold_schemas.len());
    for cs in &m.cold_schemas {
        let _ = writeln!(
            out,
            "  {} role={:?} L{} size={} align={} hash={}",
            cs.canonical_name,
            cs.role,
            cs.layout_id,
            cs.size,
            cs.align,
            hash_to_hex(&cs.schema_hash)
        );
    }

    let _ = writeln!(out, "\n[Effects ({})]", m.effects.len());
    for (i, e) in m.effects.iter().enumerate() {
        let _ = writeln!(
            out,
            "  E{i}: {} forbidden_hotfix={} methods={}",
            e.canonical_id,
            e.is_forbidden_hotfix,
            e.methods.len()
        );
    }

    let _ = writeln!(out, "\n[Functions ({})]", m.functions.len());
    for (fi, f) in m.functions.iter().enumerate() {
        let _ = writeln!(
            out,
            "  fn F{fi} {} [{}] regs={} params={} sret={} frame_mem={}B slots={}",
            f.name,
            f.module_kind.as_str(),
            f.reg_types.len(),
            f.param_reg_slots,
            f.has_sret,
            f.frame_mem_bytes,
            f.frame_slots.len()
        );
        for (pc, &ins) in f.code.iter().enumerate() {
            let op_raw = dec_op_raw(ins);
            let op_opt = Opcode::from_u8(op_raw);
            let op_name = op_opt
                .map(|o| format!("{o:?}"))
                .unwrap_or_else(|| format!("UNKNOWN(0x{op_raw:02x})"));
            if let Some(op) = op_opt {
                if (0xAF..=0xBB).contains(&op_raw) {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let sub_info = match op {
                        Opcode::StrOp => StrOpKind::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotNew => HotNewKind::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotStrBufOp => HotStrBufOp::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotListOp => HotListOp::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotMapOp => HotMapOp::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotSetOp => HotSetOp::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotJsonOp => HotJsonOp::from_u8(aux)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|| format!("sub={aux}")),
                        Opcode::HotLen => if aux == 0 { "len" } else { "is_empty" }.to_string(),
                        _ => format!("aux={aux}"),
                    };
                    let _ = writeln!(
                        out,
                        "    {pc:04}: {op_name:<22} 0x{ins:016x} ; {sub_info} dst=r{dst} a=r{a} b=r{b}"
                    );
                    continue;
                }
            }
            let _ = writeln!(out, "    {pc:04}: {op_name:<22} 0x{ins:016x}");
        }
    }
    out
}
