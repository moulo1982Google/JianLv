//! 简律 (Jian) Step 1A 抽象语法树 (AST) 定义。

use crate::diag::Span;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    Effect(EffectDecl),
    Fn(FnDecl),
    StateMachine(StateMachineDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Unit(UnitDecl),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectDecl {
    pub name: String,
    pub span: Span,
    pub methods: Vec<EffectMethod>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectMethod {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDecl {
    pub name: String,
    pub fields: Vec<FieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDecl {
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
    pub name: String,
    pub scale: u128,
    pub scale_span: Span,
    pub suffix: Option<(String, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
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
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRef {
    Unit,
    Bool,
    Str,
    /// 通用命名类型（涵盖 `Int`/`I8..I128`/`U8..U64`/`Price`/`Qty`/`Notional`/`Bps`、用户 `unit`/`struct`/`enum`）。
    Named {
        name: String,
        range: Option<Box<(ScalarBound, ScalarBound)>>,
        span: Span,
    },
    Option(Box<TypeRef>),
    Result(Box<TypeRef>, Box<TypeRef>),
    Array(Box<TypeRef>, u128, Span),
    Slice(Box<TypeRef>),
    FixedStr(u128, Span),
    RingBuf(Box<TypeRef>, u128, Span),
}

impl TypeRef {
    pub fn span_opt(&self) -> Option<Span> {
        match self {
            Self::Named { span, .. }
            | Self::Array(_, _, span)
            | Self::FixedStr(_, span)
            | Self::RingBuf(_, _, span) => Some(*span),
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
            Self::Named { name, range, .. } => {
                write!(f, "{name}")?;
                if let Some(bounds) = range {
                    let (min, max) = bounds.as_ref();
                    write!(f, "<{min}..={max}>")?;
                }
                Ok(())
            }
            Self::Option(inner) => write!(f, "Option<{inner}>"),
            Self::Result(ok, err) => write!(f, "Result<{ok}, {err}>"),
            Self::Array(elem, cap, _) => write!(f, "Array<{elem}, {cap}>"),
            Self::Slice(elem) => write!(f, "Slice<{elem}>"),
            Self::FixedStr(cap, _) => write!(f, "FixedStr<{cap}>"),
            Self::RingBuf(elem, cap, _) => write!(f, "RingBuf<{elem}, {cap}>"),
        }
    }
}

/// 路径泛型/常量参数，例如 `FixedStr<8>::from_str`、`RingBuf<I32, 3>::new`、`Option<I32>::None`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathArg {
    Type(TypeRef),
    ConstInt(u128, Span),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: TypeRef,
    pub effects: Vec<(String, Span)>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
    pub body: Vec<Stmt>,
    pub span: Span,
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
    VariantUnit {
        enum_name: String,
        variant: String,
    },
    VariantTuple {
        enum_name: String,
        variant: String,
        pats: Vec<Pattern>,
    },
    VariantStruct {
        enum_name: String,
        variant: String,
        fields: Vec<(String, Pattern, Span)>,
        has_rest: bool,
    },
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
        args: Vec<Expr>,
    },
    PathValue {
        type_name: String,
        type_args: Vec<PathArg>,
        member: String,
    },
    PathCall {
        type_name: String,
        type_args: Vec<PathArg>,
        member: String,
        args: Vec<Expr>,
    },
    PathStruct {
        type_name: String,
        type_args: Vec<PathArg>,
        member: String,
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
        count: u128,
        count_span: Span,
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
