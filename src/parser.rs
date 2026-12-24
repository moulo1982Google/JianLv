//! 简律 (Jian) Step 1A 递归下降语法分析器。
//!
//! 关键消歧防线：
//! 1. `PathTypeArgs`（如 `FixedStr<8>::from_str`）采用“后跟 `::`”受限前瞻，与 `<` 比较零冲突；
//! 2. `ExprNoStruct` 同时门控结构体字面量与枚举结构体变体 `Enum::Variant { ... }`，防止 `if x == E::V { ... }` 误吞代码块；
//! 3. `ValueBlock` 内顶层 `if`/`match` 闭合于 `}` 后绝不吞入跨行中缀运算符（`-x`、`[1,2]`）；
//! 4. `MatchArm` 非块表达式在 `}` 前尾逗号可选，`return;` 给出专属 `return ();` 修复提示。

use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};

pub fn parse(file: &str, tokens: &[Token]) -> Result<Program, Vec<Diagnostic>> {
    let (prog, errors) = parse_lossy(file, tokens);
    if errors.is_empty() {
        Ok(prog)
    } else {
        Err(errors)
    }
}

/// 容错语法分析：即便局部函数体存在未完结输入（如编辑器刚键入 `Enum::`），仍返回已恢复的顶层声明树。
pub fn parse_lossy(file: &str, tokens: &[Token]) -> (Program, Vec<Diagnostic>) {
    let mut p = Parser {
        file: file.to_string(),
        tokens,
        pos: 0,
        next_id: 1,
        errors: Vec::new(),
    };
    let prog = p.parse_program();
    (prog, p.errors)
}

struct Parser<'a> {
    file: String,
    tokens: &'a [Token],
    pos: usize,
    next_id: usize,
    errors: Vec<Diagnostic>,
}

type StructPatFields = (Vec<(String, Pattern, Span)>, bool);

impl<'a> Parser<'a> {
    fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn mk_expr(&mut self, kind: ExprKind, span: Span) -> Expr {
        Expr {
            id: self.alloc_id(),
            kind,
            span,
        }
    }

    fn peek(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_at(&self, offset: usize) -> &'a Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn advance(&mut self) -> &'a Token {
        let tok = self.peek();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, expected_desc: &str) -> Result<Span, ()> {
        if self.check(kind) {
            Ok(self.advance().span)
        } else {
            let tok = self.peek();
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_EXPECTED",
                    "E_PARSE_EXPECTED.msg",
                    &self.file,
                    tok.span,
                )
                .with_arg("expected", expected_desc)
                .with_expected_found(expected_desc, format!("{:?}", tok.kind)),
            );
            Err(())
        }
    }

    fn expect_ident(&mut self, role: &str) -> Result<(String, Span), ()> {
        let tok = self.peek();
        if let TokenKind::Ident(ref s) = tok.kind {
            let res = (s.clone(), tok.span);
            self.advance();
            Ok(res)
        } else {
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_EXPECTED_IDENT",
                    "E_PARSE_EXPECTED_IDENT.msg",
                    &self.file,
                    tok.span,
                )
                .with_arg("role", role)
                .with_expected_found(role, format!("{:?}", tok.kind)),
            );
            Err(())
        }
    }

    /// 绑定名支持普通标识符或单字符 `_`（丢弃绑定）。
    fn expect_binding_name(&mut self, role: &str) -> Result<(Option<String>, Span), ()> {
        let tok = self.peek();
        match &tok.kind {
            TokenKind::Ident(s) => {
                let res = (Some(s.clone()), tok.span);
                self.advance();
                Ok(res)
            }
            TokenKind::Underscore => {
                let span = self.advance().span;
                Ok((None, span))
            }
            _ => {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_EXPECTED_IDENT",
                        "E_PARSE_EXPECTED_IDENT.msg",
                        &self.file,
                        tok.span,
                    )
                    .with_arg("role", role)
                    .with_expected_found(role, format!("{:?}", tok.kind)),
                );
                Err(())
            }
        }
    }

    /// 解析上下文关键字（如 `scale`、`suffix`、`Fixed`），不占用全局硬保留字。
    fn expect_context_word(&mut self, word: &str) -> Result<Span, ()> {
        let tok = self.peek();
        if let TokenKind::Ident(ref s) = tok.kind {
            if s == word {
                let sp = tok.span;
                self.advance();
                return Ok(sp);
            }
        }
        self.errors.push(
            Diagnostic::error_key(
                "E_PARSE_EXPECTED",
                "E_PARSE_EXPECTED.msg",
                &self.file,
                tok.span,
            )
            .with_arg("expected", format!("`{word}`"))
            .with_expected_found(format!("`{word}`"), format!("{:?}", tok.kind)),
        );
        Err(())
    }

    fn eat_context_word(&mut self, word: &str) -> bool {
        if let TokenKind::Ident(ref s) = self.peek().kind {
            if s == word {
                self.advance();
                return true;
            }
        }
        false
    }

    /// 解析严格无后缀非负整数字面量（用于 `scale`、容器容量 `N`、`[init; N]`）。
    fn parse_bare_uint(&mut self) -> Result<(u128, Span), ()> {
        let tok = self.peek();
        if let TokenKind::IntLit { raw, suffix: None } = tok.kind {
            let sp = tok.span;
            self.advance();
            Ok((raw, sp))
        } else {
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_EXPECTED_INT",
                    "E_PARSE_EXPECTED_INT.msg",
                    &self.file,
                    tok.span,
                )
                .with_expected_found("unsuffixed integer", format!("{:?}", tok.kind)),
            );
            Err(())
        }
    }

    fn parse_scalar_bound(&mut self) -> Result<ScalarBound, ()> {
        let neg_span = if self.eat(&TokenKind::Minus) {
            Some(self.tokens[self.pos - 1].span)
        } else {
            None
        };
        let tok = self.peek();
        let neg = neg_span.is_some();
        match tok.kind.clone() {
            TokenKind::IntLit { raw, suffix } => {
                let sp = self.advance().span;
                let span = neg_span.map_or(sp, |ns| Span::new(ns.line, ns.col, sp.end_col));
                Ok(ScalarBound {
                    neg,
                    kind: ScalarBoundKind::Int { raw, suffix },
                    span,
                })
            }
            TokenKind::DecLit {
                int_part,
                frac_part,
                suffix,
            } => {
                let sp = self.advance().span;
                let span = neg_span.map_or(sp, |ns| Span::new(ns.line, ns.col, sp.end_col));
                Ok(ScalarBound {
                    neg,
                    kind: ScalarBoundKind::Dec {
                        int_part,
                        frac_part,
                        suffix,
                    },
                    span,
                })
            }
            _ => {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_EXPECTED_INT",
                        "E_PARSE_EXPECTED_INT.msg",
                        &self.file,
                        tok.span,
                    )
                    .with_expected_found("scalar bound", format!("{:?}", tok.kind)),
                );
                Err(())
            }
        }
    }

    fn sync_top_level(&mut self) {
        while !matches!(
            self.peek().kind,
            TokenKind::Effect
                | TokenKind::Fn
                | TokenKind::State
                | TokenKind::Struct
                | TokenKind::Enum
                | TokenKind::Unit
                | TokenKind::Eof
        ) {
            self.advance();
        }
    }

    fn parse_program(&mut self) -> Program {
        let mut items = Vec::new();
        while !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Effect => match self.parse_effect() {
                    Ok(e) => items.push(Item::Effect(e)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Fn => match self.parse_fn() {
                    Ok(f) => items.push(Item::Fn(f)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::State => match self.parse_state_machine() {
                    Ok(sm) => items.push(Item::StateMachine(sm)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Struct => match self.parse_struct() {
                    Ok(s) => items.push(Item::Struct(s)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Enum => match self.parse_enum() {
                    Ok(e) => items.push(Item::Enum(e)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Unit => match self.parse_unit() {
                    Ok(u) => items.push(Item::Unit(u)),
                    Err(()) => self.sync_top_level(),
                },
                _ => {
                    let tok = self.peek();
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_TOP_LEVEL",
                            "E_PARSE_TOP_LEVEL.msg",
                            &self.file,
                            tok.span,
                        )
                        .with_expected_found(
                            "effect | fn | state machine | struct | enum | unit",
                            format!("{:?}", tok.kind),
                        ),
                    );
                    self.advance();
                    self.sync_top_level();
                }
            }
        }
        Program { items }
    }

    fn parse_struct(&mut self) -> Result<StructDecl, ()> {
        let start = self.expect(&TokenKind::Struct, "`struct`")?;
        let (name, _) = self.expect_ident("struct name")?;
        let fields = self.parse_field_block()?;
        Ok(StructDecl {
            name,
            fields,
            span: start,
        })
    }

    fn parse_enum(&mut self) -> Result<EnumDecl, ()> {
        let start = self.expect(&TokenKind::Enum, "`enum`")?;
        let (name, _) = self.expect_ident("enum name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut variants = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (vname, vspan) = self.expect_ident("enum variant name")?;
            let kind = if self.check(&TokenKind::LParen) {
                self.advance();
                let mut tys = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    tys.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)`")?;
                EnumVariantKind::Tuple(tys)
            } else if self.check(&TokenKind::LBrace) {
                let fields = self.parse_field_block()?;
                EnumVariantKind::Struct(fields)
            } else {
                EnumVariantKind::Unit
            };
            variants.push(EnumVariantDecl {
                name: vname,
                kind,
                span: vspan,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(EnumDecl {
            name,
            variants,
            span: start,
        })
    }

    fn parse_unit(&mut self) -> Result<UnitDecl, ()> {
        let start = self.expect(&TokenKind::Unit, "`unit`")?;
        let (name, _) = self.expect_ident("unit name")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        self.expect_context_word("Fixed")?;
        self.expect(&TokenKind::Lt, "`<`")?;
        self.expect_context_word("scale")?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let (scale, scale_span) = self.parse_bare_uint()?;
        self.expect(&TokenKind::Gt, "`>`")?;
        let suffix = if self.eat_context_word("suffix") {
            let (tag, tsp) = self.expect_ident("unit suffix")?;
            Some((tag, tsp))
        } else {
            None
        };
        self.expect(&TokenKind::Semi, "`;`")?;
        Ok(UnitDecl {
            name,
            scale,
            scale_span,
            suffix,
            span: start,
        })
    }

    fn parse_effect(&mut self) -> Result<EffectDecl, ()> {
        let start = self.expect(&TokenKind::Effect, "`effect`")?;
        let (name, _) = self.expect_ident("effect name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let m_span = self.expect(&TokenKind::Fn, "`fn` inside effect")?;
            let (m_name, _) = self.expect_ident("effect method name")?;
            let params = self.parse_params()?;
            self.expect(&TokenKind::Arrow, "`->`")?;
            let ret_ty = self.parse_type()?;
            self.expect(&TokenKind::Semi, "`;`")?;
            methods.push(EffectMethod {
                name: m_name,
                params,
                ret_ty,
                span: m_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(EffectDecl {
            name,
            span: start,
            methods,
        })
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            let (name, span) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            params.push(Param { name, ty, span });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_type(&mut self) -> Result<TypeRef, ()> {
        let (name, span) = self.expect_ident("type name")?;
        match name.as_str() {
            "Unit" => Ok(TypeRef::Unit),
            "Bool" => Ok(TypeRef::Bool),
            "Str" => Ok(TypeRef::Str),
            "Option" => {
                self.expect(&TokenKind::Lt, "`<` after `Option`")?;
                let inner = self.parse_type()?;
                self.expect(&TokenKind::Gt, "`>` after `Option<T>`")?;
                Ok(TypeRef::Option(Box::new(inner)))
            }
            "Result" => {
                self.expect(&TokenKind::Lt, "`<` after `Result`")?;
                let ok = self.parse_type()?;
                self.expect(&TokenKind::Comma, "`,` in `Result<T, E>`")?;
                let err = self.parse_type()?;
                self.expect(&TokenKind::Gt, "`>` after `Result<T, E>`")?;
                Ok(TypeRef::Result(Box::new(ok), Box::new(err)))
            }
            "Array" => {
                self.expect(&TokenKind::Lt, "`<` after `Array`")?;
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Comma, "`,` in `Array<T, N>`")?;
                let (cap, csp) = self.parse_bare_uint()?;
                self.expect(&TokenKind::Gt, "`>` after `Array<T, N>`")?;
                Ok(TypeRef::Array(Box::new(elem), cap, csp))
            }
            "Slice" => {
                self.expect(&TokenKind::Lt, "`<` after `Slice`")?;
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Gt, "`>` after `Slice<T>`")?;
                Ok(TypeRef::Slice(Box::new(elem)))
            }
            "FixedStr" => {
                self.expect(&TokenKind::Lt, "`<` after `FixedStr`")?;
                let (cap, csp) = self.parse_bare_uint()?;
                self.expect(&TokenKind::Gt, "`>` after `FixedStr<N>`")?;
                Ok(TypeRef::FixedStr(cap, csp))
            }
            "RingBuf" => {
                self.expect(&TokenKind::Lt, "`<` after `RingBuf`")?;
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Comma, "`,` in `RingBuf<T, N>`")?;
                let (cap, csp) = self.parse_bare_uint()?;
                self.expect(&TokenKind::Gt, "`>` after `RingBuf<T, N>`")?;
                Ok(TypeRef::RingBuf(Box::new(elem), cap, csp))
            }
            "Bps" => {
                self.expect(&TokenKind::Lt, "`<` after `Bps`")?;
                let min = self.parse_scalar_bound()?;
                self.expect(&TokenKind::DotDotEq, "`..=` in `Bps<min..=max>`")?;
                let max = self.parse_scalar_bound()?;
                self.expect(&TokenKind::Gt, "`>` after `Bps` range")?;
                Ok(TypeRef::Named {
                    name,
                    range: Some(Box::new((min, max))),
                    span,
                })
            }
            _ => {
                let range = if self.eat(&TokenKind::Lt) {
                    let min = self.parse_scalar_bound()?;
                    self.expect(&TokenKind::DotDotEq, "`..=` in refinement range")?;
                    let max = self.parse_scalar_bound()?;
                    self.expect(&TokenKind::Gt, "`>` after refinement range")?;
                    Some(Box::new((min, max)))
                } else {
                    None
                };
                Ok(TypeRef::Named { name, range, span })
            }
        }
    }

    fn parse_fn(&mut self) -> Result<FnDecl, ()> {
        let start = self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, _) = self.expect_ident("function name")?;
        let params = self.parse_params()?;
        self.expect(&TokenKind::Arrow, "`->`")?;
        let ret_ty = self.parse_type()?;

        if !self.eat(&TokenKind::Uses) {
            let tok = self.peek();
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_MISSING_USES",
                    "E_PARSE_MISSING_USES.msg",
                    &self.file,
                    tok.span,
                )
                .with_arg("name", &name)
                .with_symbol(&name)
                .with_hint_key("E_PARSE_MISSING_USES.hint"),
            );
            return Err(());
        }
        self.expect(&TokenKind::LBracket, "`[`")?;
        let mut effects = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
            let (eff, esp) = self.expect_ident("effect name")?;
            effects.push((eff, esp));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;

        let mut requires = Vec::new();
        let mut ensures = Vec::new();
        loop {
            if self.eat(&TokenKind::Requires) {
                // 契约紧邻函数体 `{`，禁用顶层结构体字面量避免误吞函数体开括号。
                requires.push(self.parse_expr_with(false)?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr_with(false)?);
            } else {
                break;
            }
        }

        let body = self.parse_fn_block()?;
        Ok(FnDecl {
            name,
            params,
            ret_ty,
            effects,
            requires,
            ensures,
            body,
            span: start,
        })
    }

    /// 函数体块仅允许语句（坚持显式 `return <expr>;` 铁律，不接受隐式尾表达式）。
    fn parse_fn_block(&mut self) -> Result<Vec<Stmt>, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(stmts)
    }

    /// 语句块（用于 `Stmt::If`、`Stmt::For`），同样仅允许语句。
    fn parse_stmt_block(&mut self) -> Result<Block, ()> {
        let start = self.expect(&TokenKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Block {
            stmts,
            tail: None,
            span: start,
        })
    }

    /// 求值块（用于表达式位 `if` / `match` 分支）：允许零或多条语句后接可选无分号尾表达式。
    fn parse_value_block(&mut self) -> Result<Block, ()> {
        let start = self.expect(&TokenKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        let mut tail: Option<Box<Expr>> = None;

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Let
                | TokenKind::For
                | TokenKind::Break
                | TokenKind::Continue
                | TokenKind::Return => {
                    stmts.push(self.parse_stmt()?);
                }
                TokenKind::If => {
                    // 块内顶层 `if` 绝不吞入跨行中缀运算符（如 `-x` 或 `[1,2]`）。
                    // 递归判断整条 `if / else if` 链是否闭合于最终 `else`：
                    // 若未闭合，但位于块尾且任一叶子分支写出了尾表达式，则交由 `check_if_expr` 精准报 `E_IF_EXPR_MISSING_ELSE`；
                    // 其余未闭合情况归为语句位 `Stmt::If`，避免无 `else` 的 `Unit` 分支误报。
                    let node = self.parse_if_node(true)?;
                    let sp = node.span;
                    if !Self::if_has_complete_else(&node) {
                        if self.check(&TokenKind::RBrace) && Self::if_any_branch_has_tail(&node) {
                            tail = Some(Box::new(self.mk_expr(ExprKind::If(node), sp)));
                            break;
                        }
                        let _ = self.eat(&TokenKind::Semi);
                        stmts.push(Stmt::If(node));
                    } else if self.eat(&TokenKind::Semi) {
                        stmts.push(Stmt::Expr {
                            value: self.mk_expr(ExprKind::If(node), sp),
                            span: sp,
                        });
                    } else if self.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(self.mk_expr(ExprKind::If(node), sp)));
                        break;
                    } else {
                        stmts.push(Stmt::If(node));
                    }
                }
                TokenKind::Match => {
                    let expr = self.parse_match_expr()?;
                    let sp = expr.span;
                    if self.eat(&TokenKind::Semi) {
                        stmts.push(Stmt::Expr {
                            value: expr,
                            span: sp,
                        });
                    } else if self.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else if let ExprKind::Match { scrutinee, arms } = expr.kind {
                        stmts.push(Stmt::Match {
                            id: expr.id,
                            scrutinee: *scrutinee,
                            arms,
                            span: sp,
                        });
                    }
                }
                _ => {
                    let expr = self.parse_expr_with(true)?;
                    let sp = expr.span;
                    if self.eat(&TokenKind::Eq) {
                        self.validate_assign_target(&expr);
                        let value = self.parse_expr_with(true)?;
                        self.expect(&TokenKind::Semi, "`;`")?;
                        stmts.push(Stmt::Assign {
                            target: expr,
                            value,
                            span: sp,
                        });
                    } else if self.eat(&TokenKind::Semi) {
                        stmts.push(Stmt::Expr {
                            value: expr,
                            span: sp,
                        });
                    } else if self.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else {
                        self.expect(&TokenKind::Semi, "`;` or `}`")?;
                        return Err(());
                    }
                }
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(Block {
            stmts,
            tail,
            span: start,
        })
    }

    fn if_has_complete_else(node: &IfNode) -> bool {
        match node.else_branch.as_deref() {
            None => false,
            Some(ElseBranch::Block(_)) => true,
            Some(ElseBranch::ElseIf(inner)) => Self::if_has_complete_else(inner),
        }
    }

    fn if_any_branch_has_tail(node: &IfNode) -> bool {
        if node.then_block.tail.is_some() {
            return true;
        }
        match node.else_branch.as_deref() {
            None => false,
            Some(ElseBranch::Block(b)) => b.tail.is_some(),
            Some(ElseBranch::ElseIf(inner)) => Self::if_any_branch_has_tail(inner),
        }
    }

    fn is_assign_target(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Ident(_) => true,
            ExprKind::FieldAccess { base, .. } | ExprKind::Index { base, .. } => {
                Self::is_assign_target(base)
            }
            _ => false,
        }
    }

    fn validate_assign_target(&mut self, expr: &Expr) {
        if !Self::is_assign_target(expr) {
            self.errors.push(
                Diagnostic::error_key(
                    "E_INVALID_ASSIGN_TARGET",
                    "E_INVALID_ASSIGN_TARGET.msg",
                    &self.file,
                    expr.span,
                )
                .with_hint_key("E_INVALID_ASSIGN_TARGET.hint"),
            );
        }
    }

    fn parse_if_node(&mut self, value_blocks: bool) -> Result<IfNode, ()> {
        let span = self.expect(&TokenKind::If, "`if`")?;
        let cond = self.parse_expr_with(false)?;
        let then_block = if value_blocks {
            self.parse_value_block()?
        } else {
            self.parse_stmt_block()?
        };
        let else_branch = if self.eat(&TokenKind::Else) {
            if self.check(&TokenKind::If) {
                Some(Box::new(ElseBranch::ElseIf(
                    self.parse_if_node(value_blocks)?,
                )))
            } else if value_blocks {
                Some(Box::new(ElseBranch::Block(self.parse_value_block()?)))
            } else {
                Some(Box::new(ElseBranch::Block(self.parse_stmt_block()?)))
            }
        } else {
            None
        };
        Ok(IfNode {
            cond: Box::new(cond),
            then_block,
            else_branch,
            span,
        })
    }

    fn parse_match_expr(&mut self) -> Result<Expr, ()> {
        let span = self.expect(&TokenKind::Match, "`match`")?;
        let scrutinee = self.parse_expr_with(false)?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut arms = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let arm_span = self.peek().span;
            let mut patterns = vec![self.parse_pattern()?];
            while self.eat(&TokenKind::Pipe) {
                patterns.push(self.parse_pattern()?);
            }
            self.expect(&TokenKind::FatArrow, "`=>`")?;
            let (body, is_block) = if self.check(&TokenKind::LBrace) {
                let blk = self.parse_value_block()?;
                let bsp = blk.span;
                (self.mk_expr(ExprKind::Block(blk), bsp), true)
            } else {
                (self.parse_expr_with(true)?, false)
            };
            if is_block {
                self.eat(&TokenKind::Comma);
            } else if !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                self.expect(&TokenKind::Comma, "`,` after match arm")?;
            } else {
                self.eat(&TokenKind::Comma);
            }
            arms.push(MatchArm {
                patterns,
                body,
                span: arm_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(self.mk_expr(
            ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            span,
        ))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ()> {
        match self.peek().kind {
            TokenKind::Let => {
                let span = self.advance().span;
                let mutable = self.eat(&TokenKind::Mut);
                let (name, _) = self.expect_binding_name("variable name")?;
                self.expect(
                    &TokenKind::Colon,
                    "`:` (explicit type annotation required in Jian)",
                )?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Eq, "`=`")?;
                let value = self.parse_expr_with(true)?;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Let {
                    name,
                    mutable,
                    ty,
                    value,
                    span,
                })
            }
            TokenKind::If => Ok(Stmt::If(self.parse_if_node(false)?)),
            TokenKind::Match => {
                let expr = self.parse_match_expr()?;
                let sp = expr.span;
                let _ = self.eat(&TokenKind::Semi);
                if let ExprKind::Match { scrutinee, arms } = expr.kind {
                    Ok(Stmt::Match {
                        id: expr.id,
                        scrutinee: *scrutinee,
                        arms,
                        span: sp,
                    })
                } else {
                    unreachable!()
                }
            }
            TokenKind::For => {
                let span = self.advance().span;
                let (var, _) = self.expect_binding_name("loop variable")?;
                self.expect(&TokenKind::In, "`in`")?;
                let start = self.parse_expr_with(false)?;
                if self.eat(&TokenKind::DotDot) {
                    let end = self.parse_expr_with(false)?;
                    let body = self.parse_stmt_block()?;
                    Ok(Stmt::ForRange {
                        var,
                        start,
                        end,
                        inclusive: false,
                        body,
                        span,
                    })
                } else if self.eat(&TokenKind::DotDotEq) {
                    let end = self.parse_expr_with(false)?;
                    let body = self.parse_stmt_block()?;
                    Ok(Stmt::ForRange {
                        var,
                        start,
                        end,
                        inclusive: true,
                        body,
                        span,
                    })
                } else {
                    let body = self.parse_stmt_block()?;
                    Ok(Stmt::ForIter {
                        var,
                        iter: start,
                        body,
                        span,
                    })
                }
            }
            TokenKind::Break => {
                let span = self.advance().span;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Break { span })
            }
            TokenKind::Continue => {
                let span = self.advance().span;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Continue { span })
            }
            TokenKind::Return => {
                let span = self.advance().span;
                // `-> Unit` 函数必须显式写 `return ();`，拦截裸 `return;` 并给出专属修复提示。
                if self.check(&TokenKind::Semi) {
                    let semi_span = self.advance().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_EXPECTED",
                            "E_PARSE_RETURN_VALUE.msg",
                            &self.file,
                            semi_span,
                        )
                        .with_expected_found("expr (or `()` for Unit)", "`;`")
                        .with_hint_key("E_PARSE_RETURN_VALUE.hint"),
                    );
                    return Err(());
                }
                let value = self.parse_expr_with(true)?;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Return { value, span })
            }
            _ => {
                let expr = self.parse_expr_with(true)?;
                let span = expr.span;
                if self.eat(&TokenKind::Eq) {
                    self.validate_assign_target(&expr);
                    let value = self.parse_expr_with(true)?;
                    self.expect(&TokenKind::Semi, "`;`")?;
                    Ok(Stmt::Assign {
                        target: expr,
                        value,
                        span,
                    })
                } else {
                    self.expect(&TokenKind::Semi, "`;`")?;
                    Ok(Stmt::Expr { value: expr, span })
                }
            }
        }
    }

    fn parse_pattern(&mut self) -> Result<Pattern, ()> {
        let tok = self.peek();
        let span = tok.span;
        match tok.kind.clone() {
            TokenKind::Underscore => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Wildcard,
                    span,
                })
            }
            TokenKind::True => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Bool(true),
                    span,
                })
            }
            TokenKind::False => {
                self.advance();
                Ok(Pattern {
                    kind: PatternKind::Bool(false),
                    span,
                })
            }
            TokenKind::Minus | TokenKind::IntLit { .. } | TokenKind::DecLit { .. } => {
                let start = self.parse_scalar_bound()?;
                let sp = start.span;
                if self.eat(&TokenKind::DotDotEq) {
                    let end = self.parse_scalar_bound()?;
                    let full_sp = Span::new(sp.line, sp.col, end.span.end_col);
                    Ok(Pattern {
                        kind: PatternKind::ScalarRange { start, end },
                        span: full_sp,
                    })
                } else {
                    Ok(Pattern {
                        kind: PatternKind::Scalar(start),
                        span: sp,
                    })
                }
            }
            TokenKind::Ident(name) => {
                self.advance();
                if self.eat(&TokenKind::ColonColon) {
                    let (variant, vsp) = self.expect_ident("enum variant name")?;
                    if self.eat(&TokenKind::LParen) {
                        let mut pats = Vec::new();
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            pats.push(self.parse_pattern()?);
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RParen, "`)`")?;
                        Ok(Pattern {
                            kind: PatternKind::VariantTuple {
                                enum_name: name,
                                variant,
                                pats,
                            },
                            span: Span::new(span.line, span.col, vsp.end_col),
                        })
                    } else if self.check(&TokenKind::LBrace) {
                        let (fields, has_rest) = self.parse_struct_pat_fields()?;
                        Ok(Pattern {
                            kind: PatternKind::VariantStruct {
                                enum_name: name,
                                variant,
                                fields,
                                has_rest,
                            },
                            span: Span::new(span.line, span.col, vsp.end_col),
                        })
                    } else {
                        Ok(Pattern {
                            kind: PatternKind::VariantUnit {
                                enum_name: name,
                                variant,
                            },
                            span: Span::new(span.line, span.col, vsp.end_col),
                        })
                    }
                } else if self.check(&TokenKind::LBrace) {
                    let (fields, has_rest) = self.parse_struct_pat_fields()?;
                    Ok(Pattern {
                        kind: PatternKind::Struct {
                            struct_name: name,
                            fields,
                            has_rest,
                        },
                        span,
                    })
                } else {
                    Ok(Pattern {
                        kind: PatternKind::Binding(name),
                        span,
                    })
                }
            }
            _ => {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_PATTERN",
                        "E_PARSE_PATTERN.msg",
                        &self.file,
                        span,
                    )
                    .with_expected_found("pattern", format!("{:?}", tok.kind)),
                );
                Err(())
            }
        }
    }

    fn parse_struct_pat_fields(&mut self) -> Result<StructPatFields, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut fields = Vec::new();
        let mut has_rest = false;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.eat(&TokenKind::DotDot) {
                has_rest = true;
                let _ = self.eat(&TokenKind::Comma);
                break;
            }
            let (fname, fspan) = self.expect_ident("field name")?;
            let pat = if self.eat(&TokenKind::Colon) {
                self.parse_pattern()?
            } else {
                Pattern {
                    kind: PatternKind::Binding(fname.clone()),
                    span: fspan,
                }
            };
            fields.push((fname, pat, fspan));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok((fields, has_rest))
    }

    fn parse_state_machine(&mut self) -> Result<StateMachineDecl, ()> {
        let start = self.expect(&TokenKind::State, "`state`")?;
        self.expect(&TokenKind::Machine, "`machine`")?;
        let (name, _) = self.expect_ident("state machine name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;

        let mut states = Vec::new();
        let mut events = Vec::new();
        let mut rules = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Initial | TokenKind::Terminal | TokenKind::State => {
                    let span = self.peek().span;
                    let is_initial = self.eat(&TokenKind::Initial);
                    let is_terminal = self.eat(&TokenKind::Terminal);
                    self.expect(&TokenKind::State, "`state`")?;
                    let (sname, _) = self.expect_ident("state name")?;
                    let fields = self.parse_field_block()?;
                    states.push(StateDecl {
                        name: sname,
                        is_initial,
                        is_terminal,
                        fields,
                        span,
                    });
                }
                TokenKind::Event => {
                    let span = self.advance().span;
                    let (ename, _) = self.expect_ident("event name")?;
                    let fields = self.parse_field_block()?;
                    events.push(EventDecl {
                        name: ename,
                        fields,
                        span,
                    });
                }
                TokenKind::On => {
                    let span = self.advance().span;
                    let (from_state, _) = self.expect_ident("source state name")?;
                    self.expect(&TokenKind::Plus, "`+`")?;
                    let (event, _) = self.expect_ident("event name")?;
                    let guard = if self.eat(&TokenKind::When) {
                        Some(self.parse_expr_with(false)?)
                    } else {
                        None
                    };
                    self.expect(&TokenKind::Arrow, "`->`")?;
                    let (to_state, _) = self.expect_ident("target state name")?;
                    let field_inits = self.parse_field_inits()?;
                    rules.push(TransitionRule::On {
                        from_state,
                        event,
                        guard,
                        to_state,
                        field_inits,
                        span,
                    });
                }
                TokenKind::Deny => {
                    let span = self.advance().span;
                    let (from_state, _) = self.expect_ident("source state name")?;
                    self.expect(&TokenKind::Plus, "`+`")?;
                    let (event, _) = self.expect_ident("event name")?;
                    self.expect(&TokenKind::Semi, "`;`")?;
                    rules.push(TransitionRule::Deny {
                        from_state,
                        event,
                        span,
                    });
                }
                _ => {
                    let tok = self.peek();
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_SM_ITEM",
                        "E_PARSE_SM_ITEM.msg",
                        &self.file,
                        tok.span,
                    ));
                    return Err(());
                }
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(StateMachineDecl {
            name,
            span: start,
            states,
            events,
            rules,
        })
    }

    fn parse_field_block(&mut self) -> Result<Vec<FieldDecl>, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (name, span) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            fields.push(FieldDecl { name, ty, span });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(fields)
    }

    fn parse_field_inits(&mut self) -> Result<Vec<(String, Expr, Span)>, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut field_inits = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (fname, fspan) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let expr = self.parse_expr_with(true)?;
            field_inits.push((fname, expr, fspan));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(field_inits)
    }

    fn parse_expr_with(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        self.parse_or(allow_struct_lit)
    }

    fn parse_or(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_and(allow_struct_lit)?;
        while self.eat(&TokenKind::OrOr) {
            let rhs = self.parse_and(allow_struct_lit)?;
            let span = lhs.span;
            lhs = self.mk_expr(
                ExprKind::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_cmp(allow_struct_lit)?;
        while self.eat(&TokenKind::AndAnd) {
            let rhs = self.parse_cmp(allow_struct_lit)?;
            let span = lhs.span;
            lhs = self.mk_expr(
                ExprKind::Binary {
                    op: BinaryOp::And,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_add(allow_struct_lit)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::BangEq => BinaryOp::Ne,
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::Le => BinaryOp::Le,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::Ge => BinaryOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add(allow_struct_lit)?;
            let span = lhs.span;
            lhs = self.mk_expr(
                ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_mul(allow_struct_lit)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul(allow_struct_lit)?;
            let span = lhs.span;
            lhs = self.mk_expr(
                ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut lhs = self.parse_unary(allow_struct_lit)?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::Percent => BinaryOp::Rem,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary(allow_struct_lit)?;
            let span = lhs.span;
            lhs = self.mk_expr(
                ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            );
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        match self.peek().kind {
            TokenKind::Minus => {
                let span = self.advance().span;
                let expr = self.parse_unary(allow_struct_lit)?;
                Ok(self.mk_expr(
                    ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            TokenKind::Bang => {
                let span = self.advance().span;
                let expr = self.parse_unary(allow_struct_lit)?;
                Ok(self.mk_expr(
                    ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                ))
            }
            _ => self.parse_postfix(allow_struct_lit),
        }
    }

    fn parse_postfix(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let mut expr = self.parse_primary(allow_struct_lit)?;
        loop {
            if self.eat(&TokenKind::Dot) {
                let (member, msp) = self.expect_ident("method or field name")?;
                let sp = Span::new(expr.span.line, expr.span.col, msp.end_col);
                if self.check(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    expr = self.mk_expr(
                        ExprKind::MethodCall {
                            receiver: Box::new(expr),
                            method: member,
                            args,
                        },
                        sp,
                    );
                } else {
                    expr = self.mk_expr(
                        ExprKind::FieldAccess {
                            base: Box::new(expr),
                            field: member,
                        },
                        sp,
                    );
                }
            } else if self.eat(&TokenKind::LBracket) {
                let index = self.parse_expr_with(true)?;
                let rbr = self.expect(&TokenKind::RBracket, "`]`")?;
                let sp = Span::new(expr.span.line, expr.span.col, rbr.end_col);
                expr = self.mk_expr(
                    ExprKind::Index {
                        base: Box::new(expr),
                        index: Box::new(index),
                    },
                    sp,
                );
            } else if self.eat(&TokenKind::Question) {
                let qsp = self.tokens[self.pos - 1].span;
                let sp = Span::new(expr.span.line, expr.span.col, qsp.end_col);
                expr = self.mk_expr(
                    ExprKind::Try {
                        expr: Box::new(expr),
                    },
                    sp,
                );
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            args.push(self.parse_expr_with(true)?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    /// 受限前瞻：仅当 `< PathArg, ... >` 后紧跟 `::` 时才提交泛型路径实参，
    /// 否则无副作用回退游标，把 `<` 留给外层比较运算符。
    fn try_parse_path_type_args(&mut self) -> Option<Vec<PathArg>> {
        if !self.check(&TokenKind::Lt) {
            return None;
        }
        let saved_pos = self.pos;
        let saved_err_len = self.errors.len();
        let saved_id = self.next_id;

        self.advance(); // 消费 `<`
        let mut args = Vec::new();
        let mut ok = true;
        while !self.check(&TokenKind::Gt) && !self.check(&TokenKind::Eof) {
            if let TokenKind::IntLit { raw, suffix: None } = self.peek().kind {
                let sp = self.advance().span;
                args.push(PathArg::ConstInt(raw, sp));
            } else if let Ok(ty) = self.parse_type() {
                args.push(PathArg::Type(ty));
            } else {
                ok = false;
                break;
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if ok && !args.is_empty() && self.eat(&TokenKind::Gt) && self.check(&TokenKind::ColonColon)
        {
            return Some(args);
        }

        // 回退一切状态，绝不泄露临时错误。
        self.pos = saved_pos;
        self.errors.truncate(saved_err_len);
        self.next_id = saved_id;
        None
    }

    fn parse_primary(&mut self, allow_struct_lit: bool) -> Result<Expr, ()> {
        let tok = self.peek();
        match tok.kind.clone() {
            TokenKind::IntLit { raw, suffix } => {
                let span = self.advance().span;
                Ok(self.mk_expr(ExprKind::IntLit { raw, suffix }, span))
            }
            TokenKind::DecLit {
                int_part,
                frac_part,
                suffix,
            } => {
                let span = self.advance().span;
                Ok(self.mk_expr(
                    ExprKind::DecLit {
                        int_part,
                        frac_part,
                        suffix,
                    },
                    span,
                ))
            }
            TokenKind::True => {
                let span = self.advance().span;
                Ok(self.mk_expr(ExprKind::BoolLit(true), span))
            }
            TokenKind::False => {
                let span = self.advance().span;
                Ok(self.mk_expr(ExprKind::BoolLit(false), span))
            }
            TokenKind::StrLit(s) => {
                let span = self.advance().span;
                Ok(self.mk_expr(ExprKind::StrLit(s), span))
            }
            TokenKind::If => {
                let node = self.parse_if_node(true)?;
                let sp = node.span;
                Ok(self.mk_expr(ExprKind::If(node), sp))
            }
            TokenKind::Match => self.parse_match_expr(),
            TokenKind::State | TokenKind::Event => {
                let is_state = tok.kind == TokenKind::State;
                let span = self.advance().span;
                self.expect(&TokenKind::Dot, "`.` after `state` or `event`")?;
                let (field, fsp) = self.expect_ident("field name")?;
                let full_span = Span::new(span.line, span.col, fsp.end_col);
                if is_state {
                    Ok(self.mk_expr(ExprKind::StateField { field }, full_span))
                } else {
                    Ok(self.mk_expr(ExprKind::EventField { field }, full_span))
                }
            }
            TokenKind::Ident(name) => {
                let span = self.advance().span;
                // 1. 泛型路径 `Type<Args>::member...` 或普通路径 `Type::member...`
                let type_args = self.try_parse_path_type_args().unwrap_or_default();
                if self.eat(&TokenKind::ColonColon) {
                    let (member, msp) = self.expect_ident("associated item or variant name")?;
                    let sp = Span::new(span.line, span.col, msp.end_col);
                    if self.check(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        return Ok(self.mk_expr(
                            ExprKind::PathCall {
                                type_name: name,
                                type_args,
                                member,
                                args,
                            },
                            sp,
                        ));
                    }
                    if allow_struct_lit && self.check(&TokenKind::LBrace) {
                        let fields = self.parse_field_inits()?;
                        return Ok(self.mk_expr(
                            ExprKind::PathStruct {
                                type_name: name,
                                type_args,
                                member,
                                fields,
                            },
                            sp,
                        ));
                    }
                    return Ok(self.mk_expr(
                        ExprKind::PathValue {
                            type_name: name,
                            type_args,
                            member,
                        },
                        sp,
                    ));
                }

                // 2. 结构体字面量（仅 allow_struct_lit == true）
                if allow_struct_lit && self.check(&TokenKind::LBrace) {
                    let fields = self.parse_field_inits()?;
                    return Ok(self.mk_expr(ExprKind::StructLit { name, fields }, span));
                }

                // 3. 普通函数调用
                if self.check(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    return Ok(self.mk_expr(ExprKind::FnCall { callee: name, args }, span));
                }

                Ok(self.mk_expr(ExprKind::Ident(name), span))
            }
            TokenKind::LParen => {
                let start = self.advance().span;
                if self.eat(&TokenKind::RParen) {
                    let end = self.tokens[self.pos - 1].span;
                    return Ok(self.mk_expr(
                        ExprKind::UnitLit,
                        Span::new(start.line, start.col, end.end_col),
                    ));
                }
                let inner = self.parse_expr_with(true)?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::LBracket => {
                let start = self.advance().span;
                if self.eat(&TokenKind::RBracket) {
                    let end = self.tokens[self.pos - 1].span;
                    return Ok(self.mk_expr(
                        ExprKind::ArrayLit { elems: Vec::new() },
                        Span::new(start.line, start.col, end.end_col),
                    ));
                }
                let first = self.parse_expr_with(true)?;
                if self.eat(&TokenKind::Semi) {
                    let (count, count_span) = self.parse_bare_uint()?;
                    let end = self.expect(&TokenKind::RBracket, "`]`")?;
                    return Ok(self.mk_expr(
                        ExprKind::ArrayRepeat {
                            init: Box::new(first),
                            count,
                            count_span,
                        },
                        Span::new(start.line, start.col, end.end_col),
                    ));
                }
                let mut elems = vec![first];
                while self.eat(&TokenKind::Comma) {
                    if self.check(&TokenKind::RBracket) {
                        break;
                    }
                    elems.push(self.parse_expr_with(true)?);
                }
                let end = self.expect(&TokenKind::RBracket, "`]`")?;
                Ok(self.mk_expr(
                    ExprKind::ArrayLit { elems },
                    Span::new(start.line, start.col, end.end_col),
                ))
            }
            _ => {
                let span = tok.span;
                let got = format!("{:?}", tok.kind);
                let _ = self.peek_at(1);
                self.errors.push(
                    Diagnostic::error_key("E_PARSE_EXPR", "E_PARSE_EXPR.msg", &self.file, span)
                        .with_expected_found("expr", got),
                );
                Err(())
            }
        }
    }
}
