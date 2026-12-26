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

type IdentPathList = Vec<(Vec<String>, Span)>;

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
    let mut next_id = 1usize;
    parse_lossy_with_id_base(file, tokens, &mut next_id)
}

/// 带跨文件全局递增节点编号基址的容错语法分析（供多文件工程编排消除跨文件 `Expr.id` 冲突）。
pub fn parse_lossy_with_id_base(
    file: &str,
    tokens: &[Token],
    next_id: &mut usize,
) -> (Program, Vec<Diagnostic>) {
    let mut p = Parser {
        file: file.to_string(),
        tokens,
        pos: 0,
        next_id: *next_id,
        errors: Vec::new(),
    };
    let prog = p.parse_program();
    *next_id = p.next_id;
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

    /// 解析严格无后缀非负整数字面量（用于 `unit` `scale`）。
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

    /// 解析容器容量或数组重复计数：支持无后缀整数字面量或 1~3 段常量路径（如 `CAP`、`alias::CAP`、`T::BYTES_LEN`）。
    fn parse_const_cap(&mut self) -> Result<ConstCap, ()> {
        let tok = self.peek();
        if let TokenKind::IntLit { raw, suffix: None } = tok.kind {
            let sp = tok.span;
            self.advance();
            return Ok(ConstCap::Lit(raw, sp));
        }
        if matches!(tok.kind, TokenKind::Ident(_)) {
            let (segs, sp) = self.parse_ident_path("const capacity")?;
            if segs.len() > 3 {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_EXPECTED_INT",
                        "E_PARSE_EXPECTED_INT.msg",
                        &self.file,
                        sp,
                    )
                    .with_expected_found("unsuffixed integer or 1..=3 segment const path", segs.join("::")),
                );
                return Err(());
            }
            return Ok(ConstCap::Path(segs, sp));
        }
        self.errors.push(
            Diagnostic::error_key(
                "E_PARSE_EXPECTED_INT",
                "E_PARSE_EXPECTED_INT.msg",
                &self.file,
                tok.span,
            )
            .with_expected_found("unsuffixed integer or const path", format!("{:?}", tok.kind)),
        );
        Err(())
    }

    /// 解析 `match` 常量模式原子：支持字面量或 1~2 段常量路径，并可选前导 `-`。
    fn parse_pattern_scalar_bound(&mut self) -> Result<ScalarBound, ()> {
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
            TokenKind::Ident(_) => {
                let (segs, sp) = self.parse_ident_path("const pattern")?;
                if segs.len() > 2 {
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_PATTERN",
                            "E_PARSE_PATTERN.msg",
                            &self.file,
                            sp,
                        )
                        .with_expected_found("1..=2 segment const path", segs.join("::")),
                    );
                    return Err(());
                }
                let span = neg_span.map_or(sp, |ns| Span::new(ns.line, ns.col, sp.end_col));
                Ok(ScalarBound {
                    neg,
                    kind: ScalarBoundKind::ConstPath(segs),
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
                    .with_expected_found("scalar or const bound", format!("{:?}", tok.kind)),
                );
                Err(())
            }
        }
    }

    fn parse_scalar_bound(&mut self) -> Result<ScalarBound, ()> {
        self.parse_pattern_scalar_bound()
    }

    fn sync_top_level(&mut self) {
        while !matches!(
            self.peek().kind,
            TokenKind::At
                | TokenKind::Pub
                | TokenKind::Import
                | TokenKind::Hotfix
                | TokenKind::Effect
                | TokenKind::Async
                | TokenKind::Const
                | TokenKind::Fn
                | TokenKind::Trait
                | TokenKind::Impl
                | TokenKind::State
                | TokenKind::Struct
                | TokenKind::Enum
                | TokenKind::Unit
                | TokenKind::Eof
        ) {
            self.advance();
        }
    }

    fn parse_derives(&mut self) -> Result<Vec<DeriveAttr>, ()> {
        let mut attrs = Vec::new();
        while self.check(&TokenKind::At) {
            let at_sp = self.advance().span;
            let (attr_name, name_sp) = self.expect_ident("attribute name (`derive`)")?;
            if attr_name != "derive" {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_DERIVE_UNKNOWN",
                        "E_DERIVE_UNKNOWN.msg",
                        &self.file,
                        name_sp,
                    )
                    .with_arg("name", attr_name),
                );
                if self.eat(&TokenKind::LParen) {
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        self.advance();
                    }
                    let _ = self.eat(&TokenKind::RParen);
                }
                continue;
            }
            self.expect(&TokenKind::LParen, "`(` after `@derive`")?;
            let mut items = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                let (dname, dsp) = self.expect_ident("derive item name")?;
                items.push(DeriveItem {
                    name: dname,
                    span: dsp,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            let rp_sp = self.expect(&TokenKind::RParen, "`)` after `@derive(...)`")?;
            if items.is_empty() {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_PARSE_EXPECTED",
                        "E_PARSE_EXPECTED.msg",
                        &self.file,
                        Span::new(at_sp.line, at_sp.col, rp_sp.end_col),
                    )
                    .with_arg("expected", "at least one derive item inside `@derive(...)`"),
                );
            }
            attrs.push(DeriveAttr {
                items,
                span: Span::new(at_sp.line, at_sp.col, rp_sp.end_col),
            });
        }
        Ok(attrs)
    }

    fn parse_visibility(&mut self) -> Result<(Visibility, Option<Span>), ()> {
        if !self.check(&TokenKind::Pub) {
            return Ok((Visibility::Private, None));
        }
        let start = self.advance().span;
        if self.eat(&TokenKind::LParen) {
            self.expect_context_word("pkg")?;
            let end = self.expect(&TokenKind::RParen, "`)`")?;
            Ok((
                Visibility::PubPkg,
                Some(Span::new(start.line, start.col, end.end_col)),
            ))
        } else {
            Ok((Visibility::Pub, Some(start)))
        }
    }

    fn parse_import_decl(&mut self) -> Result<ImportDecl, ()> {
        let start = self.expect(&TokenKind::Import, "`import`")?;
        let mut path = Vec::new();
        let (first, _) = self.expect_ident("import path segment")?;
        path.push(first);
        let mut kind = ImportKind::Single { alias: None };

        loop {
            if self.eat(&TokenKind::ColonColon) {
                if self.check(&TokenKind::Star) {
                    let star_sp = self.advance().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_IMPORT_WILDCARD_FORBIDDEN",
                            "E_IMPORT_WILDCARD_FORBIDDEN.msg",
                            &self.file,
                            star_sp,
                        )
                        .with_hint_key("E_IMPORT_WILDCARD_FORBIDDEN.hint"),
                    );
                    kind = ImportKind::Wildcard;
                    break;
                } else if self.check(&TokenKind::LBrace) {
                    self.advance();
                    let mut group = Vec::new();
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        if self.check(&TokenKind::Star) {
                            let star_sp = self.advance().span;
                            self.errors.push(
                                Diagnostic::error_key(
                                    "E_IMPORT_WILDCARD_FORBIDDEN",
                                    "E_IMPORT_WILDCARD_FORBIDDEN.msg",
                                    &self.file,
                                    star_sp,
                                )
                                .with_hint_key("E_IMPORT_WILDCARD_FORBIDDEN.hint"),
                            );
                            group.push(ImportGroupItem {
                                name: "*".to_string(),
                                alias: None,
                                span: star_sp,
                                is_wildcard: true,
                            });
                        } else {
                            let (name, sp) = self.expect_ident("imported symbol")?;
                            let alias = if self.eat(&TokenKind::As) {
                                Some(self.expect_ident("import alias")?)
                            } else {
                                None
                            };
                            group.push(ImportGroupItem {
                                name,
                                alias,
                                span: sp,
                                is_wildcard: false,
                            });
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBrace, "`}`")?;
                    kind = ImportKind::Group(group);
                    break;
                } else {
                    let (seg, _) = self.expect_ident("import path segment")?;
                    path.push(seg);
                }
            } else if self.eat(&TokenKind::As) {
                let alias = self.expect_ident("import alias")?;
                kind = ImportKind::Single { alias: Some(alias) };
                break;
            } else {
                break;
            }
        }
        let end = self.expect(&TokenKind::Semi, "`;`")?;
        Ok(ImportDecl {
            path,
            kind,
            span: Span::new(start.line, start.col, end.end_col),
        })
    }

    fn parse_program(&mut self) -> Program {
        let mut module_kind = ModuleKind::Normal;
        let mut module_header_span: Option<Span> = None;
        let mut imports = Vec::new();
        let mut items = Vec::new();
        let mut seen_any_decl = false;
        let mut seen_any_item = false;

        while !self.check(&TokenKind::Eof) {
            // 模块头 `state module;` 或 `hotfix module;`
            let is_state_mod =
                self.check(&TokenKind::State) && self.peek_at(1).kind == TokenKind::Module;
            let is_hotfix_mod =
                self.check(&TokenKind::Hotfix) && self.peek_at(1).kind == TokenKind::Module;
            if is_state_mod || is_hotfix_mod {
                let start = self.advance().span;
                let _ = self.advance(); // `module`
                let end = self.expect(&TokenKind::Semi, "`;`").unwrap_or(start);
                let full_sp = Span::new(start.line, start.col, end.end_col);
                if seen_any_decl || module_header_span.is_some() {
                    self.errors.push(Diagnostic::error_key(
                        "E_MOD_HEADER_POSITION",
                        "E_MOD_HEADER_POSITION.msg",
                        &self.file,
                        full_sp,
                    ));
                } else {
                    module_kind = if is_state_mod {
                        ModuleKind::State
                    } else {
                        ModuleKind::Hotfix
                    };
                    module_header_span = Some(full_sp);
                }
                seen_any_decl = true;
                continue;
            }

            // `import` 声明
            if self.check(&TokenKind::Import) {
                if seen_any_item {
                    let sp = self.peek().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_TOP_LEVEL",
                            "E_PARSE_TOP_LEVEL.msg",
                            &self.file,
                            sp,
                        )
                        .with_expected_found(
                            "effect | fn | state | struct | enum | unit",
                            "Import",
                        ),
                    );
                }
                match self.parse_import_decl() {
                    Ok(imp) => imports.push(imp),
                    Err(()) => self.sync_top_level(),
                }
                seen_any_decl = true;
                continue;
            }

            // 可选顶层属性列表 `@derive(...)`
            let derives = match self.parse_derives() {
                Ok(d) => d,
                Err(()) => {
                    self.sync_top_level();
                    continue;
                }
            };

            // 可选可见性修饰符 `pub` / `pub(pkg)`
            let (vis, vis_span) = match self.parse_visibility() {
                Ok(v) => v,
                Err(()) => {
                    self.sync_top_level();
                    continue;
                }
            };
            if let Some(vsp) = vis_span {
                let bad_vis_target = self.check(&TokenKind::Import)
                    || self.check(&TokenKind::Impl)
                    || (self.check(&TokenKind::State) && self.peek_at(1).kind == TokenKind::Module)
                    || (self.check(&TokenKind::Hotfix)
                        && self.peek_at(1).kind == TokenKind::Module);
                if bad_vis_target {
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_INVALID_VISIBILITY",
                        "E_PARSE_INVALID_VISIBILITY.msg",
                        &self.file,
                        vsp,
                    ));
                    if !self.check(&TokenKind::Impl) {
                        continue;
                    }
                }
            }

            let can_derive = matches!(self.peek().kind, TokenKind::Struct | TokenKind::Enum)
                || (self.check(&TokenKind::State) && self.peek_at(1).kind != TokenKind::Module);
            if !derives.is_empty() && !can_derive {
                self.errors.push(Diagnostic::error_key(
                    "E_DERIVE_INVALID_TARGET",
                    "E_DERIVE_INVALID_TARGET.msg",
                    &self.file,
                    derives[0].span,
                ));
            }

            seen_any_decl = true;
            seen_any_item = true;
            match self.peek().kind {
                TokenKind::Effect => match self.parse_effect(vis) {
                    Ok(e) => items.push(Item::Effect(e)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Const => {
                    if matches!(self.peek_at(1).kind, TokenKind::Fn | TokenKind::Async) {
                        let c_span = self.advance().span;
                        let a_span = if self.check(&TokenKind::Async) {
                            Some(self.advance().span)
                        } else {
                            None
                        };
                        match self.parse_fn(vis, Some(c_span), a_span) {
                            Ok(f) => items.push(Item::Fn(f)),
                            Err(()) => self.sync_top_level(),
                        }
                    } else {
                        match self.parse_const_decl(vis) {
                            Ok(c) => items.push(Item::Const(c)),
                            Err(()) => self.sync_top_level(),
                        }
                    }
                }
                TokenKind::Async => {
                    let a_span = self.advance().span;
                    let c_span = if self.check(&TokenKind::Const) {
                        Some(self.advance().span)
                    } else {
                        None
                    };
                    match self.parse_fn(vis, c_span, Some(a_span)) {
                        Ok(f) => items.push(Item::Fn(f)),
                        Err(()) => self.sync_top_level(),
                    }
                }
                TokenKind::Fn => match self.parse_fn(vis, None, None) {
                    Ok(f) => items.push(Item::Fn(f)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Trait => match self.parse_trait(vis) {
                    Ok(t) => items.push(Item::Trait(t)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Impl => match self.parse_impl() {
                    Ok(im) => items.push(Item::Impl(im)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::State => {
                    if self.peek_at(1).kind == TokenKind::Machine {
                        match self.parse_state_machine(vis, derives) {
                            Ok(sm) => items.push(Item::StateMachine(sm)),
                            Err(()) => self.sync_top_level(),
                        }
                    } else if matches!(self.peek_at(1).kind, TokenKind::Ident(_)) {
                        match self.parse_state_block(vis, derives) {
                            Ok(sb) => items.push(Item::StateBlock(sb)),
                            Err(()) => self.sync_top_level(),
                        }
                    } else {
                        let tok = self.peek();
                        self.errors.push(
                            Diagnostic::error_key(
                                "E_PARSE_TOP_LEVEL",
                                "E_PARSE_TOP_LEVEL.msg",
                                &self.file,
                                tok.span,
                            )
                            .with_expected_found(
                                "state module | state machine | state <Name>",
                                format!("{:?}", self.peek_at(1).kind),
                            ),
                        );
                        self.advance();
                        self.sync_top_level();
                    }
                }
                TokenKind::Struct => match self.parse_struct(vis, derives) {
                    Ok(s) => items.push(Item::Struct(s)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Enum => match self.parse_enum(vis, derives) {
                    Ok(e) => items.push(Item::Enum(e)),
                    Err(()) => self.sync_top_level(),
                },
                TokenKind::Unit => match self.parse_unit(vis) {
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
                            "effect | fn | const | trait | impl | state | struct | enum | unit",
                            format!("{:?}", tok.kind),
                        ),
                    );
                    self.advance();
                    self.sync_top_level();
                }
            }
        }
        Program {
            module_kind,
            module_header_span,
            imports,
            items,
        }
    }

    fn parse_state_block(
        &mut self,
        vis: Visibility,
        derives: Vec<DeriveAttr>,
    ) -> Result<StateBlockDecl, ()> {
        let start = self.expect(&TokenKind::State, "`state`")?;
        let (name, _) = self.expect_ident("state block name")?;
        let fields = self.parse_field_block(true)?;
        Ok(StateBlockDecl {
            vis,
            derives,
            name,
            fields,
            span: start,
        })
    }

    fn parse_struct(
        &mut self,
        vis: Visibility,
        derives: Vec<DeriveAttr>,
    ) -> Result<StructDecl, ()> {
        let start = self.expect(&TokenKind::Struct, "`struct`")?;
        let (name, _) = self.expect_ident("struct name")?;
        let fields = self.parse_field_block(true)?;
        Ok(StructDecl {
            vis,
            derives,
            name,
            fields,
            span: start,
        })
    }

    fn parse_enum(&mut self, vis: Visibility, derives: Vec<DeriveAttr>) -> Result<EnumDecl, ()> {
        let start = self.expect(&TokenKind::Enum, "`enum`")?;
        let (name, _) = self.expect_ident("enum name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut variants = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Pub) {
                let (_, vsp) = self.parse_visibility()?;
                if let Some(sp) = vsp {
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_INVALID_VISIBILITY",
                        "E_PARSE_INVALID_VISIBILITY.msg",
                        &self.file,
                        sp,
                    ));
                }
            }
            let (vname, vspan) = self.expect_ident("enum variant name")?;
            let kind = if self.check(&TokenKind::LParen) {
                self.advance();
                let mut tys = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    if self.check(&TokenKind::Pub) {
                        let (_, vsp) = self.parse_visibility()?;
                        if let Some(sp) = vsp {
                            self.errors.push(Diagnostic::error_key(
                                "E_PARSE_INVALID_VISIBILITY",
                                "E_PARSE_INVALID_VISIBILITY.msg",
                                &self.file,
                                sp,
                            ));
                        }
                    }
                    tys.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "`)`")?;
                EnumVariantKind::Tuple(tys)
            } else if self.check(&TokenKind::LBrace) {
                let fields = self.parse_field_block(false)?;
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
            vis,
            derives,
            name,
            variants,
            span: start,
        })
    }

    fn parse_const_decl(&mut self, vis: Visibility) -> Result<ConstDecl, ()> {
        let start = self.expect(&TokenKind::Const, "`const`")?;
        let (name, _) = self.expect_ident("const name")?;
        self.expect(&TokenKind::Colon, "`:` after const name")?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Eq, "`=`")?;
        let value = self.parse_expr_with(true)?;
        self.expect(&TokenKind::Semi, "`;`")?;
        Ok(ConstDecl {
            vis,
            name,
            ty,
            value,
            span: start,
        })
    }

    fn parse_method_params(&mut self) -> Result<(ReceiverKind, Option<Span>, Vec<Param>), ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut receiver = ReceiverKind::None;
        let mut receiver_span = None;
        if self.check(&TokenKind::SelfVal) {
            let sp = self.advance().span;
            receiver = ReceiverKind::RefSelf;
            receiver_span = Some(sp);
            let _ = self.eat(&TokenKind::Comma);
        } else if self.check(&TokenKind::Mut) && self.peek_at(1).kind == TokenKind::SelfVal {
            let msp = self.advance().span;
            let ssp = self.advance().span;
            receiver = ReceiverKind::MutSelf;
            receiver_span = Some(Span::new(msp.line, msp.col, ssp.end_col));
            let _ = self.eat(&TokenKind::Comma);
        }
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            let mutable = self.eat(&TokenKind::Mut);
            let (name, span) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            params.push(Param {
                mutable,
                name,
                ty,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok((receiver, receiver_span, params))
    }

    fn parse_reads_and_uses(
        &mut self,
        fn_name: &str,
    ) -> Result<(IdentPathList, IdentPathList), ()> {
        let mut reads = Vec::new();
        if self.eat_context_word("reads") {
            self.expect(&TokenKind::LBracket, "`[` after `reads`")?;
            while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                let (path, psp) = self.parse_ident_path("state name in reads")?;
                reads.push((path, psp));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBracket, "`]`")?;
        }

        if !self.eat(&TokenKind::Uses) {
            let tok = self.peek();
            self.errors.push(
                Diagnostic::error_key(
                    "E_PARSE_MISSING_USES",
                    "E_PARSE_MISSING_USES.msg",
                    &self.file,
                    tok.span,
                )
                .with_arg("name", fn_name)
                .with_symbol(fn_name)
                .with_hint_key("E_PARSE_MISSING_USES.hint"),
            );
            return Err(());
        }
        self.expect(&TokenKind::LBracket, "`[`")?;
        let mut effects = Vec::new();
        while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
            let (eff_path, esp) = self.parse_ident_path("effect name")?;
            effects.push((eff_path, esp));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]`")?;

        // 单一规范顺序约束：`reads [...]` 不得置于 `uses [...]` 之后
        if matches!(&self.peek().kind, TokenKind::Ident(w) if w == "reads") {
            let rsp = self.peek().span;
            self.errors.push(
                Diagnostic::error_key("E_PARSE_EXPECTED", "E_PARSE_EXPECTED.msg", &self.file, rsp)
                    .with_arg("expected", "`reads [...]` before `uses [...]`"),
            );
            self.advance();
            if self.eat(&TokenKind::LBracket) {
                while !self.check(&TokenKind::RBracket) && !self.check(&TokenKind::Eof) {
                    self.advance();
                }
                let _ = self.eat(&TokenKind::RBracket);
            }
        }
        Ok((reads, effects))
    }

    fn parse_trait(&mut self, vis: Visibility) -> Result<TraitDecl, ()> {
        let start = self.expect(&TokenKind::Trait, "`trait`")?;
        let (name, _) = self.expect_ident("trait name")?;
        if self.check(&TokenKind::Colon) || self.check(&TokenKind::Lt) {
            let bad_sp = self.peek().span;
            let detail = if self.check(&TokenKind::Colon) {
                "trait inheritance (`trait B: A`) is forbidden"
            } else {
                "generic traits (`trait Foo<T>`) are forbidden"
            };
            self.errors.push(
                Diagnostic::error_key(
                    "E_TRAIT_SYNTAX_FORBIDDEN",
                    "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                    &self.file,
                    bad_sp,
                )
                .with_arg("detail", detail)
                .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
            );
            while !self.check(&TokenKind::LBrace) && !self.check(&TokenKind::Eof) {
                self.advance();
            }
        }
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut assoc_types = Vec::new();
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Pub) {
                let (_, vsp) = self.parse_visibility()?;
                if let Some(sp) = vsp {
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_INVALID_VISIBILITY",
                        "E_PARSE_INVALID_VISIBILITY.msg",
                        &self.file,
                        sp,
                    ));
                }
            }
            if self.check(&TokenKind::Type) {
                let tsp = self.advance().span;
                let (aname, _) = self.expect_ident("associated type name")?;
                if self.check(&TokenKind::Lt) {
                    let gsp = self.peek().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_TRAIT_SYNTAX_FORBIDDEN",
                            "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                            &self.file,
                            gsp,
                        )
                        .with_arg("detail", "generic associated types (GAT) are forbidden")
                        .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                    );
                    while !self.check(&TokenKind::Semi) && !self.check(&TokenKind::Eof) {
                        self.advance();
                    }
                }
                self.expect(&TokenKind::Semi, "`;`")?;
                assoc_types.push(TraitAssocTypeDecl {
                    name: aname,
                    span: tsp,
                });
                continue;
            }
            while matches!(self.peek().kind, TokenKind::Async | TokenKind::Const) {
                let q = if self.check(&TokenKind::Async) {
                    "async"
                } else {
                    "const"
                };
                let qsp = self.advance().span;
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN",
                        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN.msg",
                        &self.file,
                        qsp,
                    )
                    .with_arg("qualifier", q),
                );
            }
            let m_span = self.expect(&TokenKind::Fn, "`fn` or `type` inside trait")?;
            let (m_name, _) = self.expect_ident("trait method name")?;
            if self.check(&TokenKind::Lt) {
                let gsp = self.peek().span;
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_SYNTAX_FORBIDDEN",
                        "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                        &self.file,
                        gsp,
                    )
                    .with_arg("detail", "generic trait methods (`fn m<T>`) are forbidden")
                    .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                );
                while !self.check(&TokenKind::LParen) && !self.check(&TokenKind::Eof) {
                    self.advance();
                }
            }
            let (receiver, receiver_span, params) = self.parse_method_params()?;
            self.expect(&TokenKind::Arrow, "`->`")?;
            let ret_ty = self.parse_type()?;
            let (reads, effects) = self.parse_reads_and_uses(&m_name)?;
            self.expect(&TokenKind::Semi, "`;`")?;
            methods.push(TraitMethodSig {
                name: m_name,
                receiver,
                receiver_span,
                params,
                ret_ty,
                reads,
                effects,
                span: m_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(TraitDecl {
            vis,
            name,
            assoc_types,
            methods,
            span: start,
        })
    }

    fn parse_impl(&mut self) -> Result<ImplDecl, ()> {
        let start = self.expect(&TokenKind::Impl, "`impl`")?;
        if self.check(&TokenKind::Lt) {
            let gsp = self.peek().span;
            self.errors.push(
                Diagnostic::error_key(
                    "E_TRAIT_SYNTAX_FORBIDDEN",
                    "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                    &self.file,
                    gsp,
                )
                .with_arg("detail", "generic impl blocks (`impl<T>`) are forbidden")
                .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
            );
            return Err(());
        }
        let (trait_path, trait_span) = self.parse_ident_path("trait path")?;
        if self.check(&TokenKind::LBrace) {
            self.errors.push(Diagnostic::error_key(
                "E_IMPL_REQUIRES_TRAIT",
                "E_IMPL_REQUIRES_TRAIT.msg",
                &self.file,
                start,
            ));
            // 跳过整个固有 impl 块以便继续恢复后续顶层项
            let mut depth = 0usize;
            while !self.check(&TokenKind::Eof) {
                if self.eat(&TokenKind::LBrace) {
                    depth += 1;
                } else if self.eat(&TokenKind::RBrace) {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                } else {
                    self.advance();
                }
            }
            return Err(());
        }
        self.expect(&TokenKind::For, "`for` in `impl Trait for Type`")?;
        let target_ty = self.parse_type()?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut assoc_types = Vec::new();
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Pub) {
                let (_, vsp) = self.parse_visibility()?;
                if let Some(sp) = vsp {
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_INVALID_VISIBILITY",
                        "E_PARSE_INVALID_VISIBILITY.msg",
                        &self.file,
                        sp,
                    ));
                }
            }
            if self.check(&TokenKind::Type) {
                let tsp = self.advance().span;
                let (aname, _) = self.expect_ident("associated type name")?;
                if self.check(&TokenKind::Lt) {
                    let gsp = self.peek().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_TRAIT_SYNTAX_FORBIDDEN",
                            "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                            &self.file,
                            gsp,
                        )
                        .with_arg("detail", "generic associated types (GAT) are forbidden")
                        .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                    );
                    while !self.check(&TokenKind::Eq)
                        && !self.check(&TokenKind::Semi)
                        && !self.check(&TokenKind::Eof)
                    {
                        self.advance();
                    }
                }
                self.expect(&TokenKind::Eq, "`=`")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Semi, "`;`")?;
                assoc_types.push(ImplAssocTypeBind {
                    name: aname,
                    ty,
                    span: tsp,
                });
                continue;
            }
            while matches!(self.peek().kind, TokenKind::Async | TokenKind::Const) {
                let q = if self.check(&TokenKind::Async) {
                    "async"
                } else {
                    "const"
                };
                let qsp = self.advance().span;
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN",
                        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN.msg",
                        &self.file,
                        qsp,
                    )
                    .with_arg("qualifier", q),
                );
            }
            let m_span = self.expect(&TokenKind::Fn, "`fn` or `type` inside impl")?;
            let (m_name, _) = self.expect_ident("impl method name")?;
            if self.check(&TokenKind::Lt) {
                let gsp = self.peek().span;
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_SYNTAX_FORBIDDEN",
                        "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                        &self.file,
                        gsp,
                    )
                    .with_arg("detail", "generic impl methods (`fn m<T>`) are forbidden")
                    .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                );
                while !self.check(&TokenKind::LParen) && !self.check(&TokenKind::Eof) {
                    self.advance();
                }
            }
            let (receiver, receiver_span, params) = self.parse_method_params()?;
            self.expect(&TokenKind::Arrow, "`->`")?;
            let ret_ty = self.parse_type()?;
            let (reads, effects) = self.parse_reads_and_uses(&m_name)?;
            let mut requires = Vec::new();
            let mut ensures = Vec::new();
            loop {
                if self.eat(&TokenKind::Requires) {
                    requires.push(self.parse_expr_with(false)?);
                } else if self.eat(&TokenKind::Ensures) {
                    ensures.push(self.parse_expr_with(false)?);
                } else {
                    break;
                }
            }
            let body = self.parse_fn_block()?;
            methods.push(ImplMethodDef {
                name: m_name,
                receiver,
                receiver_span,
                params,
                ret_ty,
                reads,
                effects,
                requires,
                ensures,
                body,
                span: m_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        let label = format!("impl {} for {}", trait_path.join("::"), target_ty);
        Ok(ImplDecl {
            trait_path,
            trait_span,
            target_ty,
            assoc_types,
            methods,
            label,
            span: start,
        })
    }

    fn parse_unit(&mut self, vis: Visibility) -> Result<UnitDecl, ()> {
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
            vis,
            name,
            scale,
            scale_span,
            suffix,
            span: start,
        })
    }

    fn parse_effect(&mut self, vis: Visibility) -> Result<EffectDecl, ()> {
        let start = self.expect(&TokenKind::Effect, "`effect`")?;
        let (name, _) = self.expect_ident("effect name")?;
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let async_span = if self.check(&TokenKind::Async) {
                Some(self.advance().span)
            } else {
                None
            };
            let fn_span = self.expect(&TokenKind::Fn, "`fn` inside effect")?;
            let m_span = async_span.unwrap_or(fn_span);
            let (m_name, _) = self.expect_ident("effect method name")?;
            let params = self.parse_params()?;
            self.expect(&TokenKind::Arrow, "`->`")?;
            let ret_ty = self.parse_type()?;
            self.expect(&TokenKind::Semi, "`;`")?;
            methods.push(EffectMethod {
                is_async: async_span.is_some(),
                name: m_name,
                params,
                ret_ty,
                span: m_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}`")?;
        Ok(EffectDecl {
            vis,
            name,
            span: start,
            methods,
        })
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, ()> {
        self.expect(&TokenKind::LParen, "`(`")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            let mutable = self.eat(&TokenKind::Mut);
            let (name, span) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            params.push(Param {
                mutable,
                name,
                ty,
                span,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_ident_path(&mut self, role: &str) -> Result<(Vec<String>, Span), ()> {
        let (first, start) = self.expect_ident(role)?;
        let mut segs = vec![first];
        let mut end_col = start.end_col;
        while self.eat(&TokenKind::ColonColon) {
            let (next, nsp) = self.expect_ident(role)?;
            end_col = nsp.end_col;
            segs.push(next);
        }
        Ok((segs, Span::new(start.line, start.col, end_col)))
    }

    fn parse_type(&mut self) -> Result<TypeRef, ()> {
        let (name, span) = self.expect_ident("type name")?;
        if !self.check(&TokenKind::ColonColon) {
            match name.as_str() {
                "Unit" => return Ok(TypeRef::Unit),
                "Bool" => return Ok(TypeRef::Bool),
                "Str" => return Ok(TypeRef::Str),
                "Option" => {
                    self.expect(&TokenKind::Lt, "`<` after `Option`")?;
                    let inner = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>` after `Option<T>`")?;
                    return Ok(TypeRef::Option(Box::new(inner)));
                }
                "Result" => {
                    self.expect(&TokenKind::Lt, "`<` after `Result`")?;
                    let ok = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "`,` in `Result<T, E>`")?;
                    let err = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>` after `Result<T, E>`")?;
                    return Ok(TypeRef::Result(Box::new(ok), Box::new(err)));
                }
                "Array" => {
                    self.expect(&TokenKind::Lt, "`<` after `Array`")?;
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "`,` in `Array<T, N>`")?;
                    let cap = self.parse_const_cap()?;
                    self.expect(&TokenKind::Gt, "`>` after `Array<T, N>`")?;
                    return Ok(TypeRef::Array(Box::new(elem), cap));
                }
                "Slice" => {
                    self.expect(&TokenKind::Lt, "`<` after `Slice`")?;
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "`>` after `Slice<T>`")?;
                    return Ok(TypeRef::Slice(Box::new(elem)));
                }
                "FixedStr" => {
                    self.expect(&TokenKind::Lt, "`<` after `FixedStr`")?;
                    let cap = self.parse_const_cap()?;
                    self.expect(&TokenKind::Gt, "`>` after `FixedStr<N>`")?;
                    return Ok(TypeRef::FixedStr(cap));
                }
                "RingBuf" => {
                    self.expect(&TokenKind::Lt, "`<` after `RingBuf`")?;
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "`,` in `RingBuf<T, N>`")?;
                    let cap = self.parse_const_cap()?;
                    self.expect(&TokenKind::Gt, "`>` after `RingBuf<T, N>`")?;
                    return Ok(TypeRef::RingBuf(Box::new(elem), cap));
                }
                "StateView" => {
                    self.expect(&TokenKind::Lt, "`<` after `StateView`")?;
                    let inner = self.parse_type()?;
                    let end = self.expect(&TokenKind::Gt, "`>` after `StateView<S>`")?;
                    return Ok(TypeRef::StateView(
                        Box::new(inner),
                        Span::new(span.line, span.col, end.end_col),
                    ));
                }
                "Bps" => {
                    self.expect(&TokenKind::Lt, "`<` after `Bps`")?;
                    let min = self.parse_scalar_bound()?;
                    self.expect(&TokenKind::DotDotEq, "`..=` in `Bps<min..=max>`")?;
                    let max = self.parse_scalar_bound()?;
                    self.expect(&TokenKind::Gt, "`>` after `Bps` range")?;
                    return Ok(TypeRef::Named {
                        name,
                        type_args: Vec::new(),
                        range: Some(Box::new((min, max))),
                        span,
                    });
                }
                _ => {}
            }
        }

        let mut segments = vec![name];
        let mut end_col = span.end_col;
        while self.eat(&TokenKind::ColonColon) {
            let (seg, ssp) = self.expect_ident("qualified type segment")?;
            end_col = ssp.end_col;
            segments.push(seg);
        }
        let mut type_args = Vec::new();
        let mut range = None;
        if self.eat(&TokenKind::Lt) {
            let starts_with_num_or_minus = matches!(
                self.peek().kind,
                TokenKind::IntLit { .. } | TokenKind::DecLit { .. } | TokenKind::Minus
            );
            let is_refinement = if starts_with_num_or_minus {
                true
            } else {
                let saved_pos = self.pos;
                let saved_err = self.errors.len();
                let saved_id = self.next_id;
                let probe =
                    self.parse_scalar_bound().is_ok() && self.check(&TokenKind::DotDotEq);
                self.pos = saved_pos;
                self.errors.truncate(saved_err);
                self.next_id = saved_id;
                probe
            };
            if is_refinement {
                let min = self.parse_scalar_bound()?;
                self.expect(&TokenKind::DotDotEq, "`..=` in refinement range")?;
                let max = self.parse_scalar_bound()?;
                let gsp = self.expect(&TokenKind::Gt, "`>` after refinement range")?;
                end_col = gsp.end_col;
                range = Some(Box::new((min, max)));
            } else {
                while !self.check(&TokenKind::Gt) && !self.check(&TokenKind::Eof) {
                    type_args.push(self.parse_type()?);
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                let gsp = self.expect(&TokenKind::Gt, "`>` after type arguments")?;
                if type_args.is_empty() {
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_EXPECTED",
                            "E_PARSE_EXPECTED.msg",
                            &self.file,
                            gsp,
                        )
                        .with_arg("expected", "at least one type argument in `<...>`"),
                    );
                    return Err(());
                }
                end_col = gsp.end_col;
            }
        }
        let full_span = Span::new(span.line, span.col, end_col);
        if segments.len() == 1 {
            Ok(TypeRef::Named {
                name: segments.into_iter().next().unwrap(),
                type_args,
                range,
                span: full_span,
            })
        } else {
            Ok(TypeRef::Qualified {
                segments,
                type_args,
                range,
                span: full_span,
            })
        }
    }

    fn parse_type_param_list(&mut self) -> Result<Vec<TypeParam>, ()> {
        let mut type_params = Vec::new();
        if !self.eat(&TokenKind::Lt) {
            return Ok(type_params);
        }
        while !self.check(&TokenKind::Gt) && !self.check(&TokenKind::Eof) {
            let (tp_name, tp_sp) = self.expect_ident("type parameter name")?;
            if !self.eat(&TokenKind::Colon) {
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_SYNTAX_FORBIDDEN",
                        "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                        &self.file,
                        tp_sp,
                    )
                    .with_arg(
                        "detail",
                        "unbounded type parameter; every type parameter requires a single trait bound `<T: Trait>`",
                    )
                    .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                );
                return Err(());
            }
            let (trait_path, bound_sp) = self.parse_ident_path("trait bound")?;
            let assoc = if self.eat(&TokenKind::Lt) {
                let (aname, asp) = self.expect_ident("associated type name")?;
                self.expect(&TokenKind::Eq, "`=` in associated type constraint")?;
                let aty = self.parse_type()?;
                if self.check(&TokenKind::Comma) {
                    let csp = self.peek().span;
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_TRAIT_SYNTAX_FORBIDDEN",
                            "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                            &self.file,
                            csp,
                        )
                        .with_arg(
                            "detail",
                            "at most one associated type equality constraint `<Assoc = Type>` is allowed",
                        )
                        .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                    );
                    return Err(());
                }
                let gsp = self.expect(&TokenKind::Gt, "`>`")?;
                Some(AssocTypeConstraint {
                    name: aname,
                    ty: aty,
                    span: Span::new(asp.line, asp.col, gsp.end_col),
                })
            } else {
                None
            };
            if self.check(&TokenKind::Plus) {
                let psp = self.peek().span;
                self.errors.push(
                    Diagnostic::error_key(
                        "E_TRAIT_SYNTAX_FORBIDDEN",
                        "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                        &self.file,
                        psp,
                    )
                    .with_arg("detail", "multiple trait bounds (`T: A + B`) are forbidden")
                    .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
                );
                return Err(());
            }
            type_params.push(TypeParam {
                name: tp_name,
                bound: TraitBound {
                    trait_path,
                    assoc,
                    span: bound_sp,
                },
                span: tp_sp,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::Gt, "`>`")?;
        Ok(type_params)
    }

    fn parse_fn(
        &mut self,
        vis: Visibility,
        const_span: Option<Span>,
        async_span: Option<Span>,
    ) -> Result<FnDecl, ()> {
        let fn_span = self.expect(&TokenKind::Fn, "`fn`")?;
        let start = const_span.or(async_span).unwrap_or(fn_span);
        let (name, _) = self.expect_ident("function name")?;
        let type_params = self.parse_type_param_list()?;
        let params = self.parse_params()?;
        self.expect(&TokenKind::Arrow, "`->`")?;
        let ret_ty = self.parse_type()?;
        let (reads, effects) = self.parse_reads_and_uses(&name)?;

        if matches!(&self.peek().kind, TokenKind::Ident(w) if w == "where") {
            let wsp = self.peek().span;
            self.errors.push(
                Diagnostic::error_key(
                    "E_TRAIT_SYNTAX_FORBIDDEN",
                    "E_TRAIT_SYNTAX_FORBIDDEN.msg",
                    &self.file,
                    wsp,
                )
                .with_arg("detail", "`where` clauses are forbidden")
                .with_hint_key("E_TRAIT_SYNTAX_FORBIDDEN.hint"),
            );
            return Err(());
        }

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
            vis,
            is_const: const_span.is_some(),
            is_async: async_span.is_some(),
            name,
            type_params,
            params,
            ret_ty,
            reads,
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
                TokenKind::With => {
                    let expr = self.parse_with_expr()?;
                    let sp = expr.span;
                    if self.eat(&TokenKind::Semi) {
                        stmts.push(Stmt::Expr {
                            value: expr,
                            span: sp,
                        });
                    } else if self.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else {
                        stmts.push(Stmt::Expr {
                            value: expr,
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
            ExprKind::Ident(_) | ExprKind::SelfVal => true,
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
            TokenKind::With => {
                let expr = self.parse_with_expr()?;
                let span = expr.span;
                let _ = self.eat(&TokenKind::Semi);
                Ok(Stmt::Expr { value: expr, span })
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
                let start = self.parse_pattern_scalar_bound()?;
                let sp = start.span;
                if self.eat(&TokenKind::DotDotEq) {
                    let end = self.parse_pattern_scalar_bound()?;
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
                let mut path = vec![name];
                let mut end_col = span.end_col;
                while self.eat(&TokenKind::ColonColon) {
                    let (seg, ssp) = self.expect_ident("qualified pattern segment")?;
                    end_col = ssp.end_col;
                    path.push(seg);
                }
                let full_sp = Span::new(span.line, span.col, end_col);
                if self.eat(&TokenKind::DotDotEq) {
                    if path.len() > 2 {
                        self.errors.push(
                            Diagnostic::error_key(
                                "E_PARSE_PATTERN",
                                "E_PARSE_PATTERN.msg",
                                &self.file,
                                full_sp,
                            )
                            .with_expected_found("1..=2 segment const path", path.join("::")),
                        );
                        return Err(());
                    }
                    let start = ScalarBound {
                        neg: false,
                        kind: ScalarBoundKind::ConstPath(path),
                        span: full_sp,
                    };
                    let end = self.parse_pattern_scalar_bound()?;
                    let rng_sp = Span::new(full_sp.line, full_sp.col, end.span.end_col);
                    return Ok(Pattern {
                        kind: PatternKind::ScalarRange { start, end },
                        span: rng_sp,
                    });
                }
                if path.len() > 4 {
                    self.errors.push(
                        Diagnostic::error_key(
                            "E_PARSE_PATTERN",
                            "E_PARSE_PATTERN.msg",
                            &self.file,
                            full_sp,
                        )
                        .with_expected_found("1..=4 segment path pattern", path.join("::")),
                    );
                    return Err(());
                }
                if self.eat(&TokenKind::LParen) {
                    if path.len() < 2 {
                        self.errors.push(
                            Diagnostic::error_key(
                                "E_PARSE_PATTERN",
                                "E_PARSE_PATTERN.msg",
                                &self.file,
                                full_sp,
                            )
                            .with_expected_found("qualified variant pattern", path.join("::")),
                        );
                        return Err(());
                    }
                    let mut pats = Vec::new();
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        pats.push(self.parse_pattern()?);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "`)`")?;
                    Ok(Pattern {
                        kind: PatternKind::VariantTuple { path, pats },
                        span: full_sp,
                    })
                } else if self.check(&TokenKind::LBrace) {
                    let (fields, has_rest) = self.parse_struct_pat_fields()?;
                    if path.len() == 1 {
                        Ok(Pattern {
                            kind: PatternKind::Struct {
                                struct_name: path.into_iter().next().unwrap(),
                                fields,
                                has_rest,
                            },
                            span: full_sp,
                        })
                    } else {
                        Ok(Pattern {
                            kind: PatternKind::VariantStruct {
                                path,
                                fields,
                                has_rest,
                            },
                            span: full_sp,
                        })
                    }
                } else if path.len() == 1 {
                    Ok(Pattern {
                        kind: PatternKind::Binding(path.into_iter().next().unwrap()),
                        span: full_sp,
                    })
                } else {
                    Ok(Pattern {
                        kind: PatternKind::VariantUnit { path },
                        span: full_sp,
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

    fn expect_field_ident(&mut self, role: &str) -> Result<(String, Span), ()> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.advance();
                Ok((s, tok.span))
            }
            TokenKind::State => {
                self.advance();
                Ok(("state".to_string(), tok.span))
            }
            TokenKind::Event => {
                self.advance();
                Ok(("event".to_string(), tok.span))
            }
            _ => self.expect_ident(role),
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
            let (fname, fspan) = self.expect_field_ident("field name")?;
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

    fn parse_state_machine(
        &mut self,
        vis: Visibility,
        derives: Vec<DeriveAttr>,
    ) -> Result<StateMachineDecl, ()> {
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
                    let fields = self.parse_field_block(false)?;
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
                    let fields = self.parse_field_block(false)?;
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
            vis,
            derives,
            name,
            span: start,
            states,
            events,
            rules,
        })
    }

    fn parse_field_block(&mut self, allow_vis: bool) -> Result<Vec<FieldDecl>, ()> {
        self.expect(&TokenKind::LBrace, "`{`")?;
        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (vis, vsp) = self.parse_visibility()?;
            if !allow_vis {
                if let Some(sp) = vsp {
                    self.errors.push(Diagnostic::error_key(
                        "E_PARSE_INVALID_VISIBILITY",
                        "E_PARSE_INVALID_VISIBILITY.msg",
                        &self.file,
                        sp,
                    ));
                }
            }
            let (name, span) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            fields.push(FieldDecl {
                vis: if allow_vis { vis } else { Visibility::Private },
                name,
                ty,
                span,
            });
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
            let (fname, fspan) = self.expect_field_ident("field name")?;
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
                let (member, msp) = self.expect_field_ident("method or field name")?;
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

    /// 受限前瞻：仅对内置泛型名尝试解析 `< PathArg, ... >` 且后紧跟 `::` 时才提交，
    /// 否则无副作用回退游标，把 `<` 留给外层比较运算符，彻底保护 `outer(a < b, c > (d + 1))`。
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
                args.push(PathArg::ConstCap(ConstCap::Lit(raw, sp)));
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

    /// 解析零歧义 Turbofish 类型实参列表 `::<T, U>`（进入前已消费 `::` 且当前 token 为 `<`）。
    fn parse_turbofish_type_args(&mut self) -> Result<Vec<TypeRef>, ()> {
        self.expect(&TokenKind::Lt, "`<` in Turbofish `::<...>`")?;
        let mut tys = Vec::new();
        while !self.check(&TokenKind::Gt) && !self.check(&TokenKind::Eof) {
            tys.push(self.parse_type()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let gsp = self.expect(&TokenKind::Gt, "`>` after Turbofish type arguments")?;
        if tys.is_empty() {
            self.errors.push(
                Diagnostic::error_key("E_PARSE_EXPECTED", "E_PARSE_EXPECTED.msg", &self.file, gsp)
                    .with_arg("expected", "at least one type argument in `::<...>`"),
            );
            return Err(());
        }
        Ok(tys)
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
            TokenKind::With => self.parse_with_expr(),
            TokenKind::Await => self.parse_await_expr(),
            TokenKind::SelfVal => {
                let span = self.advance().span;
                Ok(self.mk_expr(ExprKind::SelfVal, span))
            }
            TokenKind::State | TokenKind::Event => {
                let is_state = tok.kind == TokenKind::State;
                let span = self.advance().span;
                if self.eat(&TokenKind::Dot) {
                    let (field, fsp) = self.expect_field_ident("field name")?;
                    let full_span = Span::new(span.line, span.col, fsp.end_col);
                    if is_state {
                        Ok(self.mk_expr(ExprKind::StateField { field }, full_span))
                    } else {
                        Ok(self.mk_expr(ExprKind::EventField { field }, full_span))
                    }
                } else {
                    let name = if is_state { "state" } else { "event" }.to_string();
                    Ok(self.mk_expr(ExprKind::Ident(name), span))
                }
            }
            TokenKind::Ident(name) => {
                let span = self.advance().span;
                // 1. `<PathArgs>::` 受限前瞻（严格要求 `>` 后紧跟 `::`，绝不劫持 `outer(a < b, c > (d + 1))`）
                let mut type_args = self.try_parse_path_type_args().unwrap_or_default();
                let mut type_args_seg_idx: Option<usize> =
                    if type_args.is_empty() { None } else { Some(0) };
                if self.eat(&TokenKind::ColonColon) {
                    // 1a. 单段 Turbofish：`foo::<T>(args)` 或 `List::<T>::new(...)`
                    if type_args.is_empty() && self.check(&TokenKind::Lt) {
                        let turbo_tys = self.parse_turbofish_type_args()?;
                        if self.eat(&TokenKind::ColonColon) {
                            type_args = turbo_tys.into_iter().map(PathArg::Type).collect();
                            type_args_seg_idx = Some(0);
                        } else {
                            let args = self.parse_call_args()?;
                            return Ok(self.mk_expr(
                                ExprKind::FnCall {
                                    callee: name,
                                    type_args: turbo_tys,
                                    args,
                                },
                                span,
                            ));
                        }
                    }
                    let mut path = vec![name];
                    let (member, msp) = self.expect_ident("associated item or variant name")?;
                    let mut end_col = msp.end_col;
                    path.push(member);
                    let mut turbofish = Vec::new();
                    let mut mid_generic_err = false;
                    if let Some(pa) = self.try_parse_path_type_args() {
                        if type_args.is_empty() {
                            type_args = pa;
                            type_args_seg_idx = Some(path.len() - 1);
                        } else {
                            mid_generic_err = true;
                        }
                    }
                    while self.eat(&TokenKind::ColonColon) {
                        if self.check(&TokenKind::Lt) {
                            let t_args = self.parse_turbofish_type_args()?;
                            if self.check(&TokenKind::ColonColon) {
                                if type_args.is_empty() {
                                    type_args = t_args.into_iter().map(PathArg::Type).collect();
                                    type_args_seg_idx = Some(path.len() - 1);
                                    continue;
                                } else {
                                    mid_generic_err = true;
                                    continue;
                                }
                            } else {
                                turbofish = t_args;
                                break;
                            }
                        }
                        let (seg, ssp) = self.expect_ident("qualified path segment")?;
                        end_col = ssp.end_col;
                        path.push(seg);
                        if let Some(pa) = self.try_parse_path_type_args() {
                            if type_args.is_empty() {
                                type_args = pa;
                                type_args_seg_idx = Some(path.len() - 1);
                            } else {
                                mid_generic_err = true;
                            }
                        }
                    }
                    let sp = Span::new(span.line, span.col, end_col);
                    if mid_generic_err
                        || type_args_seg_idx.is_some_and(|idx| idx + 2 != path.len())
                    {
                        self.errors.push(
                            Diagnostic::error_key(
                                "E_PARSE_EXPECTED",
                                "E_PARSE_EXPECTED.msg",
                                &self.file,
                                sp,
                            )
                            .with_arg("expected", "type arguments only on type segment before `::member`"),
                        );
                    }
                    if path.len() > 4 {
                        self.errors.push(
                            Diagnostic::error_key(
                                "E_PARSE_EXPR",
                                "E_PARSE_EXPR.msg",
                                &self.file,
                                sp,
                            )
                            .with_expected_found("1..=4 segment path", path.join("::")),
                        );
                        return Err(());
                    }
                    if !turbofish.is_empty() || self.check(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        return Ok(self.mk_expr(
                            ExprKind::PathCall {
                                path,
                                type_args,
                                turbofish,
                                args,
                            },
                            sp,
                        ));
                    }
                    if allow_struct_lit && self.check(&TokenKind::LBrace) {
                        let fields = self.parse_field_inits()?;
                        return Ok(self.mk_expr(
                            ExprKind::PathStruct {
                                path,
                                type_args,
                                fields,
                            },
                            sp,
                        ));
                    }
                    return Ok(self.mk_expr(
                        ExprKind::PathValue { path, type_args },
                        sp,
                    ));
                }

                // 2. 结构体字面量（仅 allow_struct_lit == true）
                if allow_struct_lit && self.check(&TokenKind::LBrace) {
                    let fields = self.parse_field_inits()?;
                    return Ok(self.mk_expr(ExprKind::StructLit { name, fields }, span));
                }

                // 3. 内建原语调用或普通函数调用
                if self.check(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    return match name.as_str() {
                        "embed_bytes" => Ok(self.mk_expr(ExprKind::EmbedBytes { args }, span)),
                        "embed_str" => Ok(self.mk_expr(ExprKind::EmbedStr { args }, span)),
                        "format" => Ok(self.mk_expr(ExprKind::Format { args }, span)),
                        _ => Ok(self.mk_expr(
                            ExprKind::FnCall {
                                callee: name,
                                type_args: Vec::new(),
                                args,
                            },
                            span,
                        )),
                    };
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
                if self.eat(&TokenKind::DotDot) {
                    let end_expr = self.parse_expr_with(true)?;
                    let rp = self.expect(&TokenKind::RParen, "`)`")?;
                    return Ok(self.mk_expr(
                        ExprKind::Range {
                            start: Box::new(inner),
                            end: Box::new(end_expr),
                            inclusive: false,
                        },
                        Span::new(start.line, start.col, rp.end_col),
                    ));
                }
                if self.eat(&TokenKind::DotDotEq) {
                    let end_expr = self.parse_expr_with(true)?;
                    let rp = self.expect(&TokenKind::RParen, "`)`")?;
                    return Ok(self.mk_expr(
                        ExprKind::Range {
                            start: Box::new(inner),
                            end: Box::new(end_expr),
                            inclusive: true,
                        },
                        Span::new(start.line, start.col, rp.end_col),
                    ));
                }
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
                    let count = self.parse_const_cap()?;
                    let end = self.expect(&TokenKind::RBracket, "`]`")?;
                    return Ok(self.mk_expr(
                        ExprKind::ArrayRepeat {
                            init: Box::new(first),
                            count,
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

    /// 解析唯一规范 `await` 原子调用表达式（`parse_primary` 层，外层 `parse_postfix` 绑定 `?`/`.`/`[]`，`parse_unary` 绑定 `!`/`-`）：
    /// `AwaitAtom ::= "await" CallCallee "(" ArgList? ")"`
    /// `CallCallee ::= QualifiedPath | QualifiedPath "." Ident`
    fn parse_await_expr(&mut self) -> Result<Expr, ()> {
        let start = self.expect(&TokenKind::Await, "`await`")?;
        let (first, first_sp) = self.expect_ident("callee after `await`")?;
        let mut path = vec![first];
        let mut end_col = first_sp.end_col;
        while self.eat(&TokenKind::ColonColon) {
            let (seg, ssp) = self.expect_ident("qualified path segment after `::`")?;
            end_col = ssp.end_col;
            path.push(seg);
        }
        if path.len() > 4 {
            let psp = Span::new(first_sp.line, first_sp.col, end_col);
            self.errors.push(
                Diagnostic::error_key("E_PARSE_EXPR", "E_PARSE_EXPR.msg", &self.file, psp)
                    .with_expected_found("1..=4 segment path", path.join("::")),
            );
            return Err(());
        }
        let path_span = Span::new(first_sp.line, first_sp.col, end_col);
        let call = if self.eat(&TokenKind::Dot) {
            let (method, msp) = self.expect_field_ident("effect method name after `.`")?;
            let args = self.parse_call_args()?;
            let close_sp = self.tokens[self.pos.saturating_sub(1)].span;
            let recv = if path.len() == 1 {
                self.mk_expr(ExprKind::Ident(path.into_iter().next().unwrap()), path_span)
            } else {
                self.mk_expr(
                    ExprKind::PathValue {
                        path,
                        type_args: Vec::new(),
                    },
                    path_span,
                )
            };
            let call_span = Span::new(
                first_sp.line,
                first_sp.col,
                if close_sp.line == first_sp.line {
                    close_sp.end_col
                } else {
                    msp.end_col
                },
            );
            self.mk_expr(
                ExprKind::MethodCall {
                    receiver: Box::new(recv),
                    method,
                    args,
                },
                call_span,
            )
        } else if self.check(&TokenKind::LParen) {
            let args = self.parse_call_args()?;
            let close_sp = self.tokens[self.pos.saturating_sub(1)].span;
            let call_span = Span::new(
                first_sp.line,
                first_sp.col,
                if close_sp.line == first_sp.line {
                    close_sp.end_col
                } else {
                    end_col
                },
            );
            if path.len() == 1 {
                self.mk_expr(
                    ExprKind::FnCall {
                        callee: path.into_iter().next().unwrap(),
                        type_args: Vec::new(),
                        args,
                    },
                    call_span,
                )
            } else {
                self.mk_expr(
                    ExprKind::PathCall {
                        path,
                        type_args: Vec::new(),
                        turbofish: Vec::new(),
                        args,
                    },
                    call_span,
                )
            }
        } else {
            let tok = self.peek();
            self.errors.push(
                Diagnostic::error_key("E_PARSE_EXPECTED", "E_PARSE_EXPECTED.msg", &self.file, tok.span)
                    .with_arg("expected", "`(` or `.method(...)` after `await` callee"),
            );
            return Err(());
        };
        let full_span = Span::new(
            start.line,
            start.col,
            if call.span.line == start.line {
                call.span.end_col
            } else {
                start.end_col
            },
        );
        Ok(self.mk_expr(ExprKind::Await { call: Box::new(call) }, full_span))
    }

    /// 解析词法效应处理器表达式：`with Path { WithMethod* } in Block`。
    fn parse_with_expr(&mut self) -> Result<Expr, ()> {
        let start = self.expect(&TokenKind::With, "`with`")?;
        let (effect_path, effect_span) = self.parse_ident_path("effect name after `with`")?;
        self.expect(&TokenKind::LBrace, "`{` after `with <Effect>`")?;
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let async_span = if self.check(&TokenKind::Async) {
                Some(self.advance().span)
            } else {
                None
            };
            let fn_span = self.expect(&TokenKind::Fn, "`fn` inside `with` handler")?;
            let m_span = async_span.unwrap_or(fn_span);
            let (m_name, _) = self.expect_ident("handler method name")?;
            let params = self.parse_params()?;
            self.expect(&TokenKind::Arrow, "`->`")?;
            let ret_ty = self.parse_type()?;
            let body = self.parse_fn_block()?;
            methods.push(WithMethod {
                is_async: async_span.is_some(),
                name: m_name,
                params,
                ret_ty,
                body,
                span: m_span,
            });
        }
        self.expect(&TokenKind::RBrace, "`}` after `with` handler methods")?;
        self.expect(&TokenKind::In, "`in` after `with { ... }`")?;
        let body = self.parse_value_block()?;
        Ok(self.mk_expr(
            ExprKind::With(Box::new(WithExpr {
                effect_path,
                effect_span,
                methods,
                body,
            })),
            start,
        ))
    }
}
