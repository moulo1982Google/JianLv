//! 简律 (Jian) Step 3B 零配置确定性代码格式化器（`jian fmt`）。
//!
//! 严格遵循 `docs/design/step-3b-traits-iterators-derive-const-fmt.md` §7：
//! - 先经完整词法与语法校验，存在任意语法错误时立即返回 `Err(diags)` 绝不写盘；
//! - 统一 4 空格缩进、统一 `\n` 行尾与文末单一 `\n`、剥离 UTF-8 BOM、清除行尾空白、多空行折叠为至多 1 空行；
//! - 基于 `lexer::tokenize_with_trivia` 维护单调偏移游标 `comment_cursor`，在所有语法锚点、表达式内部运算符、
//!   空块/空结构体闭合 `}` 与 `EOF` 前全量排空 `//` 与 `/* ... */` 注释，且原样保留数字下划线/后缀与字符串转义；
//! - 产出文本后强制执行写盘前注释保真与重解析双自检，任何偏差立即报 `E_FMT_COMMENT_INVARIANT` 拒绝写盘。

use crate::diag::{Diagnostic, Span};
use crate::lexer::{self, CommentKind, CommentToken, RichToken, TokenKind, TriviaStream};
use crate::parser;
use std::collections::{HashMap, HashSet};

/// 格式化单份简律源码并返回规范化文本（不执行任何磁盘写操作）。
///
/// 若原文存在词法/语法错误则返回原始诊断；若内部注释保真自检未通过则返回 `E_FMT_COMMENT_INVARIANT`。
pub fn format_source(file: &str, src: &str) -> Result<String, Vec<Diagnostic>> {
    let stream = lexer::tokenize_with_trivia(file, src)?;
    let plain_tokens: Vec<lexer::Token> = stream.tokens.iter().map(|rt| rt.token.clone()).collect();
    let _ = parser::parse(file, &plain_tokens)?;

    let formatted = format_trivia_stream(&stream);

    // 写盘前强自检：重扫注释序列并验证 100% 文本等价 + 语法可无错重解析
    verify_comment_and_parse_invariant(file, &stream.comments, &formatted)?;
    Ok(formatted)
}

fn normalize_comment_for_check(c: &CommentToken) -> String {
    let lf = c.text.replace("\r\n", "\n");
    match c.kind {
        CommentKind::Line => lf.trim_end().to_string(),
        CommentKind::Block => lf,
    }
}

fn verify_comment_and_parse_invariant(
    file: &str,
    orig_comments: &[CommentToken],
    formatted: &str,
) -> Result<(), Vec<Diagnostic>> {
    let fail = || {
        vec![Diagnostic::error_key(
            "E_FMT_COMMENT_INVARIANT",
            "E_FMT_COMMENT_INVARIANT.msg",
            file,
            Span::new(1, 1, 1),
        )]
    };
    let Ok(new_stream) = lexer::tokenize_with_trivia(file, formatted) else {
        return Err(fail());
    };
    if orig_comments.len() != new_stream.comments.len() {
        return Err(fail());
    }
    for (a, b) in orig_comments.iter().zip(new_stream.comments.iter()) {
        if a.kind != b.kind || normalize_comment_for_check(a) != normalize_comment_for_check(b) {
            return Err(fail());
        }
    }
    let new_plain: Vec<lexer::Token> = new_stream
        .tokens
        .iter()
        .map(|rt| rt.token.clone())
        .collect();
    if parser::parse(file, &new_plain).is_err() {
        return Err(fail());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BraceKind {
    Empty,
    ImportGroup,
    InlineRecord,
    MultiLine,
}

fn is_builtin_generic_head(name: &str) -> bool {
    matches!(
        name,
        "Option"
            | "Result"
            | "Array"
            | "Slice"
            | "FixedStr"
            | "RingBuf"
            | "StateView"
            | "Iterator"
            | "List"
            | "Map"
            | "Set"
    )
}

fn is_valid_inside_angle(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Ident(_)
            | TokenKind::ColonColon
            | TokenKind::Comma
            | TokenKind::Colon
            | TokenKind::Eq
            | TokenKind::DotDot
            | TokenKind::DotDotEq
            | TokenKind::Minus
            | TokenKind::IntLit { .. }
            | TokenKind::DecLit { .. }
            | TokenKind::Lt
            | TokenKind::Gt
            | TokenKind::SelfVal
            | TokenKind::Type
    )
}

/// 精确判定所有属于泛型参数、精化区间 `<lo..=hi>` 或 Turbofish `::<...>` 的 `<` 与 `>` 索引。
fn compute_angle_bracket_set(tokens: &[RichToken]) -> (HashSet<usize>, HashSet<usize>) {
    let mut opens = HashSet::new();
    let mut closes = HashSet::new();
    let mut generic_fn_ranges: Vec<(usize, usize)> = Vec::new();
    let n = tokens.len();

    for i in 0..n {
        if tokens[i].token.kind != TokenKind::Lt {
            continue;
        }
        let is_turbofish = i >= 1 && tokens[i - 1].token.kind == TokenKind::ColonColon;
        let is_generic_fn = i >= 2
            && matches!(tokens[i - 1].token.kind, TokenKind::Ident(_))
            && tokens[i - 2].token.kind == TokenKind::Fn;
        let is_builtin_generic = i >= 1
            && matches!(
                &tokens[i - 1].token.kind,
                TokenKind::Ident(name) if is_builtin_generic_head(name)
            );
        let is_upper_ident = i >= 1
            && matches!(
                &tokens[i - 1].token.kind,
                TokenKind::Ident(name) if name.bytes().next().is_some_and(|b| b.is_ascii_uppercase())
            );

        if !(is_turbofish || is_generic_fn || is_builtin_generic || is_upper_ident) {
            continue;
        }

        // 向右扫描匹配成对 `>`，并确认内部仅含合法类型/精化边界/关联类型约束记号
        let mut depth = 0usize;
        let mut has_dot_dot_eq_at_top = false;
        let mut has_eq_at_top = false;
        let mut matched_close: Option<usize> = None;
        let mut j = i;
        while j < n {
            let k = &tokens[j].token.kind;
            if *k == TokenKind::Lt {
                depth += 1;
            } else if *k == TokenKind::Gt {
                depth -= 1;
                if depth == 0 {
                    matched_close = Some(j);
                    break;
                }
            } else if !is_valid_inside_angle(k) {
                break;
            } else if depth == 1 && *k == TokenKind::DotDotEq {
                has_dot_dot_eq_at_top = true;
            } else if depth == 1 && *k == TokenKind::Eq {
                has_eq_at_top = true;
            }
            j += 1;
        }

        let Some(close_idx) = matched_close else {
            continue;
        };
        let inside_generic_fn = generic_fn_ranges
            .iter()
            .any(|&(lo, hi)| lo < i && close_idx < hi);
        // 对非内置泛型/非 `fn` / 非 `::<` 的大写标识符，仅当内部确为 `<lo..=hi>` 精化区间
        // 或位于泛型函数参数列表内的用户特征关联类型约束 `<Assoc = Ty>` 时按尖括号处理，
        // 避免误判 `if CAP < x && y > 0` 这类常量比较表达式。
        if is_turbofish
            || is_generic_fn
            || is_builtin_generic
            || has_dot_dot_eq_at_top
            || (inside_generic_fn && has_eq_at_top)
        {
            opens.insert(i);
            closes.insert(close_idx);
            if is_generic_fn {
                generic_fn_ranges.push((i, close_idx));
            }
        }
    }
    (opens, closes)
}

fn has_comment_in_range(comments: &[CommentToken], byte_lo: usize, byte_hi: usize) -> bool {
    comments
        .iter()
        .any(|c| c.byte_start >= byte_lo && c.byte_end <= byte_hi)
}

fn is_decl_or_control_header(tokens: &[RichToken], open_i: usize) -> bool {
    if open_i == 0 {
        return true;
    }
    let prev = &tokens[open_i - 1].token.kind;
    if matches!(
        prev,
        TokenKind::Else
            | TokenKind::In
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::FatArrow
            | TokenKind::LBrace
            | TokenKind::Semi
    ) {
        return true;
    }
    // 向前追溯当前顶层声明/语句头（跳过括号平衡内部），判定是否处于声明/控制流头部
    let mut k = open_i;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut angle = 0usize;
    while k > 0 {
        k -= 1;
        match &tokens[k].token.kind {
            TokenKind::RParen => paren += 1,
            TokenKind::LParen => {
                if paren == 0 {
                    return false;
                }
                paren -= 1;
            }
            TokenKind::RBracket => bracket += 1,
            TokenKind::LBracket => {
                if bracket == 0 {
                    return false;
                }
                bracket -= 1;
            }
            TokenKind::Gt => angle += 1,
            TokenKind::Lt => angle = angle.saturating_sub(1),
            TokenKind::LBrace | TokenKind::RBrace | TokenKind::Semi
                if paren == 0 && bracket == 0 && angle == 0 =>
            {
                break;
            }
            TokenKind::Struct
            | TokenKind::Enum
            | TokenKind::State
            | TokenKind::Machine
            | TokenKind::Event
            | TokenKind::Trait
            | TokenKind::Impl
            | TokenKind::Effect
            | TokenKind::Fn
            | TokenKind::If
            | TokenKind::Match
            | TokenKind::For
            | TokenKind::With
            | TokenKind::On
            | TokenKind::When
                if paren == 0 && bracket == 0 && angle == 0 =>
            {
                return true;
            }
            TokenKind::Eq | TokenKind::Return | TokenKind::Comma | TokenKind::FatArrow
                if paren == 0 && bracket == 0 && angle == 0 =>
            {
                return false;
            }
            _ => {}
        }
    }
    false
}

/// 预计算每对 `{` 与 `}` 的布局类型（空块 / 导入组 / 单行短结构体字面量或模式 / 多行缩进块）。
fn compute_brace_kinds(
    tokens: &[RichToken],
    comments: &[CommentToken],
) -> (HashMap<usize, BraceKind>, HashMap<usize, BraceKind>) {
    let mut open_kinds = HashMap::new();
    let mut close_kinds = HashMap::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();

    for (i, rt) in tokens.iter().enumerate() {
        match rt.token.kind {
            TokenKind::LBrace => stack.push(i),
            TokenKind::RBrace => {
                if let Some(open_i) = stack.pop() {
                    pairs.push((open_i, i));
                }
            }
            _ => {}
        }
    }

    for (open_i, close_i) in pairs {
        let has_comments = has_comment_in_range(
            comments,
            tokens[open_i].byte_end,
            tokens[close_i].byte_start,
        );
        let kind = if open_i + 1 == close_i {
            if has_comments {
                BraceKind::MultiLine
            } else {
                BraceKind::Empty
            }
        } else if open_i > 0
            && tokens[open_i - 1].token.kind == TokenKind::ColonColon
            && !has_comments
        {
            BraceKind::ImportGroup
        } else if !has_comments && !is_decl_or_control_header(tokens, open_i) {
            let mut has_nested_or_stmt = false;
            let mut est_len = 0usize;
            for rt in &tokens[open_i + 1..close_i] {
                if matches!(
                    rt.token.kind,
                    TokenKind::LBrace
                        | TokenKind::RBrace
                        | TokenKind::Semi
                        | TokenKind::FatArrow
                        | TokenKind::Let
                        | TokenKind::Return
                        | TokenKind::If
                        | TokenKind::Match
                        | TokenKind::For
                        | TokenKind::With
                ) {
                    has_nested_or_stmt = true;
                    break;
                }
                est_len += rt.raw.len() + 1;
            }
            if !has_nested_or_stmt && est_len <= 60 {
                BraceKind::InlineRecord
            } else {
                BraceKind::MultiLine
            }
        } else {
            BraceKind::MultiLine
        };
        open_kinds.insert(open_i, kind);
        close_kinds.insert(close_i, kind);
    }

    (open_kinds, close_kinds)
}

fn is_unary_minus_prev(prev: Option<&TokenKind>, prev_was_angle_open: bool) -> bool {
    if prev_was_angle_open {
        return true;
    }
    match prev {
        None => true,
        Some(k) => matches!(
            k,
            TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::LBrace
                | TokenKind::Comma
                | TokenKind::Semi
                | TokenKind::Colon
                | TokenKind::Eq
                | TokenKind::EqEq
                | TokenKind::BangEq
                | TokenKind::Lt
                | TokenKind::Le
                | TokenKind::Gt
                | TokenKind::Ge
                | TokenKind::Plus
                | TokenKind::Minus
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Percent
                | TokenKind::AndAnd
                | TokenKind::OrOr
                | TokenKind::DotDot
                | TokenKind::DotDotEq
                | TokenKind::FatArrow
                | TokenKind::Arrow
                | TokenKind::Return
                | TokenKind::If
                | TokenKind::When
                | TokenKind::In
                | TokenKind::Pipe
                | TokenKind::Bang
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn needs_space_between(
    prev: &TokenKind,
    prev_raw: &str,
    prev_is_angle_open: bool,
    prev_is_angle_close: bool,
    prev_is_unary_minus: bool,
    cur: &TokenKind,
    cur_is_angle_open: bool,
    cur_is_angle_close: bool,
    cur_is_unary_minus: bool,
    in_inline_record: bool,
) -> bool {
    // 1. 绝不加前导空格的右粘连记号
    if matches!(
        cur,
        TokenKind::Comma
            | TokenKind::Semi
            | TokenKind::Colon
            | TokenKind::ColonColon
            | TokenKind::Dot
            | TokenKind::DotDot
            | TokenKind::DotDotEq
            | TokenKind::Question
            | TokenKind::RParen
            | TokenKind::RBracket
    ) {
        return false;
    }
    if cur_is_angle_close {
        return false;
    }
    if *cur == TokenKind::RBrace {
        return in_inline_record && *prev != TokenKind::LBrace;
    }

    // 2. 绝不加尾随空格的左粘连记号
    if matches!(
        prev,
        TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::ColonColon
            | TokenKind::Dot
            | TokenKind::DotDot
            | TokenKind::DotDotEq
            | TokenKind::Bang
            | TokenKind::At
    ) {
        return false;
    }
    if prev_is_angle_open || prev_is_unary_minus {
        return false;
    }
    if *prev == TokenKind::LBrace {
        return in_inline_record;
    }

    // 3. 尖括号 `<` 紧贴前置类型/函数名（如 `Option<T>`、`fn foo<T>`），但二元 `<` 需空格
    if cur_is_angle_open {
        return false;
    }

    // 4. `(` 紧贴函数名、类型名或 `pub`（如 `foo(x)`、`pub(pkg)`），但关键字/运算符/逗号/冒号后留空格（如 `if (a)`、`return (0..5).iter()`）
    if *cur == TokenKind::LParen {
        return !matches!(
            prev,
            TokenKind::Ident(_)
                | TokenKind::Pub
                | TokenKind::SelfVal
                | TokenKind::RParen
                | TokenKind::RBracket
        ) && !prev_is_angle_close;
    }

    // 5. `[` 紧贴索引对象 `arr[0]`，但在 `uses [...]`、`reads [...]`、关键字、运算符后留空格
    if *cur == TokenKind::LBracket {
        if *prev == TokenKind::Uses || (*prev == TokenKind::Ident("reads".to_string()) && prev_raw == "reads") {
            return true;
        }
        return !matches!(
            prev,
            TokenKind::Ident(_)
                | TokenKind::SelfVal
                | TokenKind::RParen
                | TokenKind::RBracket
        );
    }

    // 6. 一元 `-` 前面若为关键字/运算符/逗号/冒号等则留空格（已在上面排除 `(`, `[`, `..` 等）
    if cur_is_unary_minus {
        return true;
    }

    // 7. 其余相邻记号一律单空格分隔（包括二元运算符、关键字、`->`、`=>`、`,`、`:`、`{`、标识符）
    true
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("    ");
    }
}

fn format_trivia_stream(stream: &TriviaStream) -> String {
    let tokens = &stream.tokens;
    let comments = &stream.comments;
    let (angle_opens, angle_closes) = compute_angle_bracket_set(tokens);
    let (open_braces, close_braces) = compute_brace_kinds(tokens, comments);

    let mut out = String::with_capacity(tokens.len() * 6);
    let mut indent: usize = 0;
    let mut comment_cursor: usize = 0;
    let mut pending_newline = false;
    let mut at_line_start = true;
    let mut brace_stack: Vec<BraceKind> = Vec::new();
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut angle_depth: usize = 0;
    let mut in_attr: bool = false;
    let mut attr_paren_depth: usize = 0;
    let mut in_import: bool = false;

    let mut prev_kind: Option<TokenKind> = None;
    let mut prev_raw: String = String::new();
    let mut prev_is_angle_open = false;
    let mut prev_is_angle_close = false;
    let mut prev_is_unary_minus = false;
    let mut just_emitted_inline_comment = false;

    let flush_pending_newline = |out: &mut String,
                                 pending_newline: &mut bool,
                                 at_line_start: &mut bool| {
        if *pending_newline {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            *pending_newline = false;
            *at_line_start = true;
        }
    };

    // 多行 `/* ... */` 块注释仅做 `\r\n -> \n` 原样保留，避免改写内部缩进破坏 ASCII 图表或触发注释保真自检失败
    let format_block_comment = |raw: &str, _cur_indent: usize| -> String { raw.replace("\r\n", "\n") };

    for (idx, rt) in tokens.iter().enumerate() {
        let cur_kind = &rt.token.kind;
        let is_eof = *cur_kind == TokenKind::Eof;
        let cur_is_angle_open = angle_opens.contains(&idx);
        let cur_is_angle_close = angle_closes.contains(&idx);

        // 若紧跟 `}` 的是 `else`/`in`/`,`/`;`/`)`/`]`/`.`/`?` 或二元运算符，撤销 `}` 产生的待换行以保持紧凑合法句式；
        // 对 `-` 仅当与前一个 `}` 处于同一源码行时按二元减号粘连，避免把跨行一元负号（如 `match` 负分支或新行 `-x`）误合并。
        let same_line_after_prev =
            idx > 0 && rt.token.span.line == tokens[idx - 1].token.span.line;
        let can_attach_after_rbrace = matches!(
            cur_kind,
            TokenKind::Else
                | TokenKind::In
                | TokenKind::Comma
                | TokenKind::Semi
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::Dot
                | TokenKind::Question
                | TokenKind::Plus
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Percent
                | TokenKind::EqEq
                | TokenKind::BangEq
                | TokenKind::Lt
                | TokenKind::Le
                | TokenKind::Gt
                | TokenKind::Ge
                | TokenKind::AndAnd
                | TokenKind::OrOr
        ) || (*cur_kind == TokenKind::Minus && same_line_after_prev);
        if pending_newline
            && prev_kind == Some(TokenKind::RBrace)
            && can_attach_after_rbrace
            && !has_comment_in_range(
                comments,
                tokens[idx - 1].byte_end,
                rt.byte_start,
            )
        {
            pending_newline = false;
        }
        let cur_is_unary_minus = *cur_kind == TokenKind::Minus
            && (pending_newline
                || at_line_start
                || is_unary_minus_prev(prev_kind.as_ref(), prev_is_angle_open));

        // 1. 单调排空所有早于当前 Token（含 EOF）的注释
        while comment_cursor < comments.len()
            && (is_eof || comments[comment_cursor].byte_start < rt.byte_start)
        {
            let c = &comments[comment_cursor];
            comment_cursor += 1;

            if c.inline_after_prev_code && !at_line_start {
                // 行尾注释或表达式中间内联块注释（如 `a /* mid */ + b`、`let x = 1; // init`）
                let is_mid_inline_block = !pending_newline
                    && c.kind == CommentKind::Block
                    && !c.text.contains('\n');
                if is_mid_inline_block {
                    if !out.ends_with([' ', '(', '[', '\n']) {
                        out.push(' ');
                    }
                    out.push_str(&c.text);
                    just_emitted_inline_comment = true;
                } else {
                    if !out.ends_with([' ', '\n']) {
                        out.push(' ');
                    }
                    match c.kind {
                        CommentKind::Line => out.push_str(c.text.trim_end()),
                        CommentKind::Block => {
                            out.push_str(&format_block_comment(&c.text, indent));
                        }
                    }
                    pending_newline = true;
                    just_emitted_inline_comment = false;
                }
            } else {
                // 独立成行注释（块前、语句前、空块内、EOF 尾注释）
                flush_pending_newline(&mut out, &mut pending_newline, &mut at_line_start);
                if !out.is_empty() && c.blank_lines_before > 0 && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                push_indent(&mut out, indent);
                match c.kind {
                    CommentKind::Line => out.push_str(c.text.trim_end()),
                    CommentKind::Block => out.push_str(&format_block_comment(&c.text, indent)),
                }
                at_line_start = false;
                pending_newline = true;
                just_emitted_inline_comment = false;
            }
        }

        if is_eof {
            break;
        }

        // 2. 处理闭合 `}` 缩进回退
        let mut cur_close_brace_kind: Option<BraceKind> = None;
        if *cur_kind == TokenKind::RBrace {
            let bkind = close_braces
                .get(&idx)
                .copied()
                .or_else(|| brace_stack.last().copied())
                .unwrap_or(BraceKind::MultiLine);
            cur_close_brace_kind = Some(bkind);
            brace_stack.pop();
            if bkind == BraceKind::MultiLine {
                indent = indent.saturating_sub(1);
                if !at_line_start {
                    pending_newline = true;
                }
            }
        }

        // 3. 落行与空行折算（顶层项/多行语句间最多保留 1 空行）
        if pending_newline {
            flush_pending_newline(&mut out, &mut pending_newline, &mut at_line_start);
            if !out.is_empty()
                && rt.blank_lines_before > 0
                && !out.ends_with("\n\n")
                && *cur_kind != TokenKind::RBrace
                && prev_kind != Some(TokenKind::LBrace)
            {
                out.push('\n');
            }
        }

        let in_inline_record = brace_stack.last().copied() == Some(BraceKind::InlineRecord);

        // 4. 缩进或行内空格
        if at_line_start {
            push_indent(&mut out, indent);
            at_line_start = false;
            just_emitted_inline_comment = false;
        } else if just_emitted_inline_comment {
            if !matches!(
                cur_kind,
                TokenKind::Comma
                    | TokenKind::Semi
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::Dot
                    | TokenKind::Question
            ) {
                out.push(' ');
            }
            just_emitted_inline_comment = false;
        } else if let Some(ref pk) = prev_kind {
            if needs_space_between(
                pk,
                &prev_raw,
                prev_is_angle_open,
                prev_is_angle_close,
                prev_is_unary_minus,
                cur_kind,
                cur_is_angle_open,
                cur_is_angle_close,
                cur_is_unary_minus,
                in_inline_record,
            ) {
                out.push(' ');
            }
        }

        // 5. 输出原始词法切片（原样保留数字下划线、后缀与字符串转义）
        out.push_str(&rt.raw);

        // 6. 更新括号/块/属性状态并决定本记号后是否待换行
        match cur_kind {
            TokenKind::At => {
                in_attr = true;
                attr_paren_depth = 0;
            }
            TokenKind::Import => {
                in_import = true;
            }
            TokenKind::LParen => {
                paren_depth += 1;
                if in_attr {
                    attr_paren_depth += 1;
                }
            }
            TokenKind::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                if in_attr {
                    attr_paren_depth = attr_paren_depth.saturating_sub(1);
                    if attr_paren_depth == 0 {
                        in_attr = false;
                        pending_newline = true;
                    }
                }
            }
            TokenKind::LBracket => bracket_depth += 1,
            TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
            TokenKind::Lt if cur_is_angle_open => angle_depth += 1,
            TokenKind::Gt if cur_is_angle_close => angle_depth = angle_depth.saturating_sub(1),
            TokenKind::LBrace => {
                let bkind = open_braces
                    .get(&idx)
                    .copied()
                    .unwrap_or(BraceKind::MultiLine);
                brace_stack.push(bkind);
                if bkind == BraceKind::MultiLine {
                    indent += 1;
                    pending_newline = true;
                }
            }
            TokenKind::RBrace => {
                let bkind = cur_close_brace_kind.unwrap_or(BraceKind::MultiLine);
                if (bkind == BraceKind::MultiLine || (bkind == BraceKind::Empty && !in_import))
                    && (indent == 0 || brace_stack.last().copied() == Some(BraceKind::MultiLine))
                {
                    pending_newline = true;
                }
            }
            TokenKind::Semi => {
                in_import = false;
                if paren_depth == 0 && bracket_depth == 0 && angle_depth == 0 {
                    pending_newline = true;
                }
            }
            TokenKind::Comma
                if paren_depth == 0
                    && bracket_depth == 0
                    && angle_depth == 0
                    && brace_stack.last().copied() == Some(BraceKind::MultiLine) =>
            {
                pending_newline = true;
            }
            _ => {}
        }

        prev_kind = Some(cur_kind.clone());
        prev_raw = rt.raw.clone();
        prev_is_angle_open = cur_is_angle_open;
        prev_is_angle_close = cur_is_angle_close;
        prev_is_unary_minus = cur_is_unary_minus;
    }

    // 统一文末单一 `\n`（纯空文件输出空串）
    let trimmed = out.trim_end_matches([' ', '\t', '\r', '\n']);
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}
