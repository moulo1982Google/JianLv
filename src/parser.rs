use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};

pub fn parse(file: &str, tokens: &[Token]) -> Result<Program, Vec<Diagnostic>> {
    let mut p = Parser {
        file: file.to_string(),
        tokens,
        pos: 0,
        errors: Vec::new(),
    };
    let prog = p.parse_program();
    if p.errors.is_empty() {
        Ok(prog)
    } else {
        Err(p.errors)
    }
}

struct Parser<'a> {
    file: String,
    tokens: &'a [Token],
    pos: usize,
    errors: Vec<Diagnostic>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &'a Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_next(&self) -> &'a Token {
        self.tokens
            .get(self.pos + 1)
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

    fn sync_top_level(&mut self) {
        while !matches!(
            self.peek().kind,
            TokenKind::Effect | TokenKind::Fn | TokenKind::State | TokenKind::Eof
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
                _ => {
                    let tok = self.peek();
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_TOP_LEVEL",
                            "E_PARSE_TOP_LEVEL.msg",
                            &self.file,
                            tok.span,
                        )
                        .with_expected_found("effect | fn | state machine", format!("{:?}", tok.kind)),
                    );
                    self.advance();
                    self.sync_top_level();
                }
            }
        }
        Program { items }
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

    fn parse_signed_int(&mut self) -> Result<i64, ()> {
        let neg = self.eat(&TokenKind::Minus);
        let tok = self.peek();
        if let TokenKind::IntLit(v) = tok.kind {
            self.advance();
            Ok(if neg { -v } else { v })
        } else {
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_EXPECTED_INT",
                    "E_PARSE_EXPECTED_INT.msg",
                    &self.file,
                    tok.span,
                )
                .with_expected_found("Int", format!("{:?}", tok.kind)),
            );
            Err(())
        }
    }

    fn parse_type(&mut self) -> Result<TypeRef, ()> {
        let (name, span) = self.expect_ident("type name")?;
        match name.as_str() {
            "Int" => Ok(TypeRef::Int),
            "Bool" => Ok(TypeRef::Bool),
            "Str" => Ok(TypeRef::Str),
            "Price" => Ok(TypeRef::Price),
            "Qty" => Ok(TypeRef::Qty),
            "Bps" => {
                self.expect(&TokenKind::Lt, "`<` after `Bps`")?;
                let min = self.parse_signed_int()?;
                self.expect(&TokenKind::DotDotEq, "`..=` in `Bps<min..=max>`")?;
                let max = self.parse_signed_int()?;
                self.expect(&TokenKind::Gt, "`>` after `Bps` range")?;
                Ok(TypeRef::Bps { min, max })
            }
            other => {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_UNKNOWN_TYPE",
                        "E_PARSE_UNKNOWN_TYPE.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("ty", other)
                    .with_expected_found("Int | Bool | Str | Price | Qty | Bps<min..=max>", other),
                );
                Err(())
            }
        }
    }

    fn parse_fn(&mut self) -> Result<FnDecl, ()> {
        let start = self.expect(&TokenKind::Fn, "`fn`")?;
        let (name, _) = self.expect_ident("function name")?;
        let params = self.parse_params()?;
        self.expect(&TokenKind::Arrow, "`->`")?;
        let ret_ty = self.parse_type()?;

        // Mandatory explicit `uses [...]` clause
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
                requires.push(self.parse_expr()?);
            } else if self.eat(&TokenKind::Ensures) {
                ensures.push(self.parse_expr()?);
            } else {
                break;
            }
        }

        let body = self.parse_block()?;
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

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ()> {
        match self.peek().kind {
            TokenKind::Let => {
                let span = self.advance().span;
                let (name, _) = self.expect_ident("variable name")?;
                self.expect(&TokenKind::Colon, "`:` (explicit type annotation required in Jian)")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Eq, "`=`")?;
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Let {
                    name,
                    ty,
                    value,
                    span,
                })
            }
            TokenKind::If => {
                let span = self.advance().span;
                let cond = self.parse_expr()?;
                let then_body = self.parse_block()?;
                let else_body = if self.eat(&TokenKind::Else) {
                    self.parse_block()?
                } else {
                    Vec::new()
                };
                Ok(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    span,
                })
            }
            TokenKind::Return => {
                let span = self.advance().span;
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Return { value, span })
            }
            _ => {
                let value = self.parse_expr()?;
                let span = value.span;
                self.expect(&TokenKind::Semi, "`;`")?;
                Ok(Stmt::Expr { value, span })
            }
        }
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
                        Some(self.parse_expr()?)
                    } else {
                        None
                    };
                    self.expect(&TokenKind::Arrow, "`->`")?;
                    let (to_state, _) = self.expect_ident("target state name")?;
                    self.expect(&TokenKind::LBrace, "`{`")?;
                    let mut field_inits = Vec::new();
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        let (fname, fspan) = self.expect_ident("target field name")?;
                        self.expect(&TokenKind::Colon, "`:`")?;
                        let expr = self.parse_expr()?;
                        field_inits.push((fname, expr, fspan));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBrace, "`}`")?;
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

    fn parse_expr(&mut self) -> Result<Expr, ()> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_and()?;
        while self.eat(&TokenKind::OrOr) {
            let rhs = self.parse_and()?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_cmp()?;
        while self.eat(&TokenKind::AndAnd) {
            let rhs = self.parse_cmp()?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::And,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_add()?;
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
            let rhs = self.parse_add()?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul()?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            let span = lhs.span;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ()> {
        match self.peek().kind {
            TokenKind::Minus => {
                let span = self.advance().span;
                let expr = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            TokenKind::Bang => {
                let span = self.advance().span;
                let expr = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut args = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            args.push(self.parse_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, ()> {
        let tok = self.peek();
        match tok.kind.clone() {
            TokenKind::IntLit(v) => {
                let span = self.advance().span;
                Ok(Expr {
                    kind: ExprKind::IntLit(v),
                    span,
                })
            }
            TokenKind::True => {
                let span = self.advance().span;
                Ok(Expr {
                    kind: ExprKind::BoolLit(true),
                    span,
                })
            }
            TokenKind::False => {
                let span = self.advance().span;
                Ok(Expr {
                    kind: ExprKind::BoolLit(false),
                    span,
                })
            }
            TokenKind::StrLit(s) => {
                let span = self.advance().span;
                Ok(Expr {
                    kind: ExprKind::StrLit(s),
                    span,
                })
            }
            TokenKind::State | TokenKind::Event => {
                let base = if tok.kind == TokenKind::State {
                    "state".to_string()
                } else {
                    "event".to_string()
                };
                let span = self.advance().span;
                self.expect(&TokenKind::Dot, "`.` after `state` or `event`")?;
                let (field, _) = self.expect_ident("field name")?;
                Ok(Expr {
                    kind: ExprKind::FieldAccess { base, field },
                    span,
                })
            }
            TokenKind::Ident(name) => {
                let span = self.advance().span;
                if self.check(&TokenKind::Dot) {
                    self.advance();
                    let (member, _) = self.expect_ident("method or field name")?;
                    if self.check(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        Ok(Expr {
                            kind: ExprKind::EffectCall {
                                effect: name,
                                method: member,
                                args,
                            },
                            span,
                        })
                    } else {
                        Ok(Expr {
                            kind: ExprKind::FieldAccess {
                                base: name,
                                field: member,
                            },
                            span,
                        })
                    }
                } else if self.check(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    Ok(Expr {
                        kind: ExprKind::FnCall { callee: name, args },
                        span,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Ident(name),
                        span,
                    })
                }
            }
            TokenKind::LParen => {
                let _ = self.advance();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            _ => {
                let span = tok.span;
                let got = format!("{:?}", tok.kind);
                let _ = self.peek_next();
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_EXPR",
                        "E_PARSE_EXPR.msg",
                        &self.file,
                        span,
                    )
                    .with_expected_found("expr", got),
                );
                Err(())
            }
        }
    }
}
