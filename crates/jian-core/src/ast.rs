//! 简律 (Jian) 抽象语法树 (AST) 定义（Step 3B 升级）。

use crate::diag::Span;
use std::fmt;

/// 三档可见性：模块私有 < 包内可见 `pub(pkg)` < 对外契约 `pub`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Visibility {
    #[default]
    Private,
    PubPkg,
    Pub,
}

impl Visibility {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Private => "private",
            Self::PubPkg => "pub(pkg)",
            Self::Pub => "pub",
        }
    }
}

pub use jian_vm::abi::ModuleKind;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub module_kind: ModuleKind,
    pub module_header_span: Option<Span>,
    pub imports: Vec<ImportDecl>,
    pub items: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDecl {
    /// 模块或符号路径段，例如 `["pkg", "math", "fixed"]` 或 `["dep", "Order"]`。
    pub path: Vec<String>,
    pub kind: ImportKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportKind {
    /// `import a::b::c;` 或 `import a::b::c as alias;`
    Single { alias: Option<(String, Span)> },
    /// `import a::b::{ X, Y as Z };`
    Group(Vec<ImportGroupItem>),
    /// 禁止的通配符导入 `import a::b::*;`
    Wildcard,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportGroupItem {
    pub name: String,
    pub alias: Option<(String, Span)>,
    pub span: Span,
    pub is_wildcard: bool,
}

/// `@derive(...)` 中的单个白名单条目。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeriveItem {
    pub name: String,
    pub span: Span,
}

/// 顶层类型声明前的 `@derive(Eq, Clone, ...)` 属性节点。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeriveAttr {
    pub items: Vec<DeriveItem>,
    pub span: Span,
}

/// 容器容量与数组重复计数节点：支持无后缀整数字面量或 1~3 段常量路径
/// （如 `CAP`、`alias::CAP`、`Header::BYTES_LEN`、`alias::Header::BYTES_LEN`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstCap {
    Lit(u128, Span),
    Path(Vec<String>, Span),
}

impl ConstCap {
    pub const fn span(&self) -> Span {
        match self {
            Self::Lit(_, sp) | Self::Path(_, sp) => *sp,
        }
    }
}

impl fmt::Display for ConstCap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lit(n, _) => write!(f, "{n}"),
            Self::Path(segs, _) => write!(f, "{}", segs.join("::")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    Effect(EffectDecl),
    Fn(FnDecl),
    StateMachine(StateMachineDecl),
    StateBlock(StateBlockDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Unit(UnitDecl),
    Const(ConstDecl),
    Trait(TraitDecl),
    Impl(ImplDecl),
}

impl Item {
    pub const fn vis(&self) -> Visibility {
        match self {
            Self::Effect(d) => d.vis,
            Self::Fn(d) => d.vis,
            Self::StateMachine(d) => d.vis,
            Self::StateBlock(d) => d.vis,
            Self::Struct(d) => d.vis,
            Self::Enum(d) => d.vis,
            Self::Unit(d) => d.vis,
            Self::Const(d) => d.vis,
            Self::Trait(d) => d.vis,
            Self::Impl(_) => Visibility::Private,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Effect(d) => &d.name,
            Self::Fn(d) => &d.name,
            Self::StateMachine(d) => &d.name,
            Self::StateBlock(d) => &d.name,
            Self::Struct(d) => &d.name,
            Self::Enum(d) => &d.name,
            Self::Unit(d) => &d.name,
            Self::Const(d) => &d.name,
            Self::Trait(d) => &d.name,
            Self::Impl(d) => &d.label,
        }
    }

    pub const fn span(&self) -> Span {
        match self {
            Self::Effect(d) => d.span,
            Self::Fn(d) => d.span,
            Self::StateMachine(d) => d.span,
            Self::StateBlock(d) => d.span,
            Self::Struct(d) => d.span,
            Self::Enum(d) => d.span,
            Self::Unit(d) => d.span,
            Self::Const(d) => d.span,
            Self::Trait(d) => d.span,
            Self::Impl(d) => d.span,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectDecl {
    pub vis: Visibility,
    pub name: String,
    pub span: Span,
    pub methods: Vec<EffectMethod>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectMethod {
    pub is_async: bool,
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockDecl {
    pub vis: Visibility,
    pub derives: Vec<DeriveAttr>,
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDecl {
    pub vis: Visibility,
    pub derives: Vec<DeriveAttr>,
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDecl {
    pub vis: Visibility,
    pub derives: Vec<DeriveAttr>,
    pub name: String,
    pub variants: Vec<EnumVariantDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumVariantDecl {
    pub name: String,
    pub kind: EnumVariantKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnumVariantKind {
    Unit,
    Tuple(Vec<TypeRef>),
    Struct(Vec<FieldDecl>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitDecl {
    pub vis: Visibility,
    pub name: String,
    pub scale: u128,
    pub scale_span: Span,
    pub suffix: Option<(String, Span)>,
    pub span: Span,
}

/// 顶层常量声明：`const NAME: Type = expr;`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstDecl {
    pub vis: Visibility,
    pub name: String,
    pub ty: TypeRef,
    pub value: Expr,
    pub span: Span,
}

/// 特征关联类型约束：`Item = I64`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssocTypeConstraint {
    pub name: String,
    pub ty: TypeRef,
    pub span: Span,
}

/// 单个特征约束：`Path` 或 `Path<Assoc = Ty>`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraitBound {
    pub trait_path: Vec<String>,
    pub assoc: Option<AssocTypeConstraint>,
    pub span: Span,
}

/// 受限泛型函数的类型参数：`T: TraitBound`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeParam {
    pub name: String,
    pub bound: TraitBound,
    pub span: Span,
}

/// 特征方法接收者模式：无 `self`（关联函数）、只读 `self` 或可变 `mut self`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReceiverKind {
    None,
    RefSelf,
    MutSelf,
}

/// 特征关联类型声明：`type Item;`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraitAssocTypeDecl {
    pub name: String,
    pub span: Span,
}

/// 特征方法签名声明。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraitMethodSig {
    pub name: String,
    pub receiver: ReceiverKind,
    pub receiver_span: Option<Span>,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub reads: Vec<(Vec<String>, Span)>,
    pub effects: Vec<(Vec<String>, Span)>,
    pub span: Span,
}

/// 顶层特征声明：`trait Name { ... }`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraitDecl {
    pub vis: Visibility,
    pub name: String,
    pub assoc_types: Vec<TraitAssocTypeDecl>,
    pub methods: Vec<TraitMethodSig>,
    pub span: Span,
}

/// `impl` 中的关联类型绑定：`type Item = I64;`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImplAssocTypeBind {
    pub name: String,
    pub ty: TypeRef,
    pub span: Span,
}

/// `impl` 中的方法实现体。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImplMethodDef {
    pub name: String,
    pub receiver: ReceiverKind,
    pub receiver_span: Option<Span>,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub reads: Vec<(Vec<String>, Span)>,
    pub effects: Vec<(Vec<String>, Span)>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// 顶层特征实现块：`impl Trait for Type { ... }`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImplDecl {
    pub trait_path: Vec<String>,
    pub trait_span: Span,
    pub target_ty: TypeRef,
    pub assoc_types: Vec<ImplAssocTypeBind>,
    pub methods: Vec<ImplMethodDef>,
    pub label: String,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub mutable: bool,
    pub name: String,
    pub ty: TypeRef,
    pub span: Span,
}

/// 精化类型边界与 `match` 数值模式共享的标量常量节点。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarBound {
    pub neg: bool,
    pub kind: ScalarBoundKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScalarBoundKind {
    Int {
        raw: u128,
        suffix: Option<String>,
    },
    Dec {
        int_part: String,
        frac_part: String,
        suffix: String,
    },
    /// `match` 常量模式原子（单段 `CONST` 或两段 `alias::CONST`，可配前导 `-`）。
    ConstPath(Vec<String>),
}

impl fmt::Display for ScalarBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.neg {
            write!(f, "-")?;
        }
        match &self.kind {
            ScalarBoundKind::Int { raw, suffix } => {
                write!(f, "{raw}")?;
                if let Some(suf) = suffix {
                    write!(f, "_{suf}")?;
                }
                Ok(())
            }
            ScalarBoundKind::Dec {
                int_part,
                frac_part,
                suffix,
            } => write!(f, "{int_part}.{frac_part}_{suffix}"),
            ScalarBoundKind::ConstPath(segs) => write!(f, "{}", segs.join("::")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRef {
    Unit,
    Bool,
    Str,
    /// 单段命名类型（涵盖内置标量、用户 `unit`/`struct`/`enum`/`state`/`state machine` 及 `std::hot` 泛型容器）。
    Named {
        name: String,
        type_args: Vec<TypeRef>,
        range: Option<Box<(ScalarBound, ScalarBound)>>,
        span: Span,
    },
    /// 多段限定类型路径（如 `alias::Tick<1.0_tk..=5.0_tk>`、`Order::Event`、`hot::List<I64>`）。
    Qualified {
        segments: Vec<String>,
        type_args: Vec<TypeRef>,
        range: Option<Box<(ScalarBound, ScalarBound)>>,
        span: Span,
    },
    Option(Box<TypeRef>),
    Result(Box<TypeRef>, Box<TypeRef>),
    Array(Box<TypeRef>, ConstCap),
    Slice(Box<TypeRef>),
    FixedStr(ConstCap),
    RingBuf(Box<TypeRef>, ConstCap),
    StateView(Box<TypeRef>, Span),
}

impl TypeRef {
    pub fn span_opt(&self) -> Option<Span> {
        match self {
            Self::Named { span, .. }
            | Self::Qualified { span, .. }
            | Self::StateView(_, span) => Some(*span),
            Self::Array(_, cap) | Self::FixedStr(cap) | Self::RingBuf(_, cap) => Some(cap.span()),
            Self::Option(inner) | Self::Slice(inner) => inner.span_opt(),
            Self::Result(ok, _) => ok.span_opt(),
            Self::Unit | Self::Bool | Self::Str => None,
        }
    }
}

impl fmt::Display for TypeRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unit => write!(f, "Unit"),
            Self::Bool => write!(f, "Bool"),
            Self::Str => write!(f, "Str"),
            Self::Named {
                name,
                type_args,
                range,
                ..
            } => {
                write!(f, "{name}")?;
                if !type_args.is_empty() {
                    let args: Vec<String> = type_args.iter().map(ToString::to_string).collect();
                    write!(f, "<{}>", args.join(", "))?;
                }
                if let Some(bounds) = range {
                    let (min, max) = bounds.as_ref();
                    write!(f, "<{min}..={max}>")?;
                }
                Ok(())
            }
            Self::Qualified {
                segments,
                type_args,
                range,
                ..
            } => {
                write!(f, "{}", segments.join("::"))?;
                if !type_args.is_empty() {
                    let args: Vec<String> = type_args.iter().map(ToString::to_string).collect();
                    write!(f, "<{}>", args.join(", "))?;
                }
                if let Some(bounds) = range {
                    let (min, max) = bounds.as_ref();
                    write!(f, "<{min}..={max}>")?;
                }
                Ok(())
            }
            Self::Option(inner) => write!(f, "Option<{inner}>"),
            Self::Result(ok, err) => write!(f, "Result<{ok}, {err}>"),
            Self::Array(elem, cap) => write!(f, "Array<{elem}, {cap}>"),
            Self::Slice(elem) => write!(f, "Slice<{elem}>"),
            Self::FixedStr(cap) => write!(f, "FixedStr<{cap}>"),
            Self::RingBuf(elem, cap) => write!(f, "RingBuf<{elem}, {cap}>"),
            Self::StateView(inner, _) => write!(f, "StateView<{inner}>"),
        }
    }
}

/// 路径泛型/常量参数，例如 `FixedStr<8>::from_str`、`RingBuf<I32, CAP>::new`、`Option<alias::Order>::None`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathArg {
    Type(TypeRef),
    ConstCap(ConstCap),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnDecl {
    pub vis: Visibility,
    pub is_const: bool,
    pub is_async: bool,
    pub name: String,
    pub type_params: Vec<TypeParam>,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub reads: Vec<(Vec<String>, Span)>,
    pub effects: Vec<(Vec<String>, Span)>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithMethod {
    pub is_async: bool,
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithExpr {
    pub effect_path: Vec<String>,
    pub effect_span: Span,
    pub methods: Vec<WithMethod>,
    pub body: Block,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IfNode {
    pub cond: Box<Expr>,
    pub then_block: Block,
    pub else_branch: Option<Box<ElseBranch>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElseBranch {
    Block(Block),
    ElseIf(IfNode),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchArm {
    pub patterns: Vec<Pattern>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub kind: PatternKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatternKind {
    Wildcard,
    Bool(bool),
    Scalar(ScalarBound),
    ScalarRange {
        start: ScalarBound,
        end: ScalarBound,
    },
    Binding(String),
    /// 2~4 段单元变体路径（如 `Enum::Var`、`alias::Enum::Var`）。
    VariantUnit {
        path: Vec<String>,
    },
    /// 2~4 段元组变体路径（如 `Option::Some(x)`、`alias::Enum::Var(x)`）。
    VariantTuple {
        path: Vec<String>,
        pats: Vec<Pattern>,
    },
    /// 2~4 段结构体/状态机/事件/错误变体路径（如 `alias::Struct { .. }`、`Order::Pending { .. }`、`alias::Order::Error::Denied { .. }`）。
    VariantStruct {
        path: Vec<String>,
        fields: Vec<(String, Pattern, Span)>,
        has_rest: bool,
    },
    /// 单段本地结构体或冷态块模式（如 `Point { x, y }`）。
    Struct {
        struct_name: String,
        fields: Vec<(String, Pattern, Span)>,
        has_rest: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stmt {
    Let {
        name: Option<String>,
        mutable: bool,
        ty: TypeRef,
        value: Expr,
        span: Span,
    },
    Assign {
        target: Expr,
        value: Expr,
        span: Span,
    },
    If(IfNode),
    Match {
        id: usize,
        scrutinee: Expr,
        arms: Vec<MatchArm>,
        span: Span,
    },
    ForRange {
        var: Option<String>,
        start: Expr,
        end: Expr,
        inclusive: bool,
        body: Block,
        span: Span,
    },
    ForIter {
        var: Option<String>,
        iter: Expr,
        body: Block,
        span: Span,
    },
    Break {
        span: Span,
    },
    Continue {
        span: Span,
    },
    Return {
        value: Expr,
        span: Span,
    },
    Expr {
        value: Expr,
        span: Span,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expr {
    pub id: usize,
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprKind {
    UnitLit,
    IntLit {
        raw: u128,
        suffix: Option<String>,
    },
    DecLit {
        int_part: String,
        frac_part: String,
        suffix: String,
    },
    BoolLit(bool),
    StrLit(String),
    Ident(String),
    /// `impl` 方法体内的 `self` 接收者表达式。
    SelfVal,
    StateField {
        field: String,
    },
    EventField {
        field: String,
    },
    FieldAccess {
        base: Box<Expr>,
        field: String,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Try {
        expr: Box<Expr>,
    },
    FnCall {
        callee: String,
        type_args: Vec<TypeRef>,
        args: Vec<Expr>,
    },
    /// 2~4 段限定值路径（含可选首段内置泛型参数），如 `Option<alias::Order>::None`、`alias::Enum::Var`、`Header::BYTES_LEN`。
    PathValue {
        path: Vec<String>,
        type_args: Vec<PathArg>,
    },
    /// 2~4 段限定调用路径，如 `FixedStr<8>::from_str(...)`、`alias::calc::<T>(...)`、`Trait::method(...)`。
    PathCall {
        path: Vec<String>,
        type_args: Vec<PathArg>,
        turbofish: Vec<TypeRef>,
        args: Vec<Expr>,
    },
    /// 2~4 段限定结构体/变体/状态机构造，如 `alias::Point { .. }`、`Order::Pending { .. }`、`alias::Order::Event::Fill { .. }`。
    PathStruct {
        path: Vec<String>,
        type_args: Vec<PathArg>,
        fields: Vec<(String, Expr, Span)>,
    },
    StructLit {
        name: String,
        fields: Vec<(String, Expr, Span)>,
    },
    ArrayLit {
        elems: Vec<Expr>,
    },
    ArrayRepeat {
        init: Box<Expr>,
        count: ConstCap,
    },
    /// 受控括号区间主表达式 `(start..end)` / `(start..=end)`（静态要求紧接 `.iter()`）。
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
    },
    /// 编译期二进制资产嵌入 `embed_bytes("rel/path")`。
    EmbedBytes {
        args: Vec<Expr>,
    },
    /// 编译期 UTF-8 文本资产嵌入 `embed_str("rel/path")`。
    EmbedStr {
        args: Vec<Expr>,
    },
    /// 内建类型安全格式化原语 `format("...", args...)`。
    Format {
        args: Vec<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    If(IfNode),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    Block(Block),
    /// Direct-Await 协程挂起调用表达式：`await f(...)` / `await alias::Eff.m(...)`。
    Await {
        call: Box<Expr>,
    },
    /// 词法作用域效应处理器表达式：`with Eff { ... } in { ... }`。
    With(Box<WithExpr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinaryOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateMachineDecl {
    pub vis: Visibility,
    pub derives: Vec<DeriveAttr>,
    pub name: String,
    pub span: Span,
    pub states: Vec<StateDecl>,
    pub events: Vec<EventDecl>,
    pub rules: Vec<TransitionRule>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDecl {
    pub name: String,
    pub is_initial: bool,
    pub is_terminal: bool,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventDecl {
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldDecl {
    pub vis: Visibility,
    pub name: String,
    pub ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransitionRule {
    On {
        from_state: String,
        event: String,
        guard: Option<Expr>,
        to_state: String,
        field_inits: Vec<(String, Expr, Span)>,
        span: Span,
    },
    Deny {
        from_state: String,
        event: String,
        span: Span,
    },
}
