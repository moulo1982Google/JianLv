//! 简律 (Jian) 词法分析器（Step 3B 升级）。
//!
//! 支持 41 个硬保留关键字、上下文敏感词（`scale`/`suffix`/`pkg`/`reads`/`derive` 保持为标识符）、
//! `@` 属性引导符、非嵌套 `/* ... */` 块注释、自动剥离 UTF-8 BOM、
//! 严格下划线数字状态机 `DIGIT ("_" DIGIT)*`、`u128` 无符号整数字面量、
//! 强制后缀定点十进制字面量与裸浮点静态拦截，以及供 `jian fmt` 使用的 `tokenize_with_trivia`。

use crate::diag::{Diagnostic, Span};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    // 原有 19 个关键字
    Effect,
    Fn,
    Uses,
    Requires,
    Ensures,
    Let,
    If,
    Else,
    Return,
    True,
    False,
    State,
    Machine,
    Initial,
    Terminal,
    Event,
    On,
    When,
    Deny,

    // Step 1A 新增 9 个硬保留关键字
    Struct,
    Enum,
    Unit,
    Match,
    Mut,
    For,
    In,
    Break,
    Continue,

    // Step 1B 新增 5 个硬保留关键字
    Pub,
    Import,
    As,
    Module,
    Hotfix,

    // Step 2B 新增 3 个硬保留关键字
    Async,
    Await,
    With,

    // Step 3B 新增 5 个硬保留关键字
    Trait,
    Impl,
    Const,
    Type,
    SelfVal,

    // 标识符、通配符与字面量
    Ident(String),
    Underscore,
    IntLit {
        raw: u128,
        suffix: Option<String>,
    },
    DecLit {
        int_part: String,
        frac_part: String,
        suffix: String,
    },
    StrLit(String),

    // 标点与运算符
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    ColonColon,
    Semi,
    Dot,
    DotDot,
    DotDotEq,
    Arrow,
    FatArrow,
    Question,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eq,
    EqEq,
    Bang,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Pipe,
    At,

    Eof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// 注释种类（供 `jian fmt` 保真排空）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommentKind {
    Line,
    Block,
}

/// 携带原始字节偏移与空行上下文的注释节点。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommentToken {
    pub kind: CommentKind,
    pub text: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub line: usize,
    pub end_line: usize,
    pub col: usize,
    pub blank_lines_before: usize,
    pub inline_after_prev_code: bool,
}

/// 携带原始源码切片与字节偏移的代码 Token（保留数字下划线、后缀与字符串原始转义）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RichToken {
    pub token: Token,
    pub raw: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub blank_lines_before: usize,
}

/// 保留完整注释与原始字面量切片的词法流（仅 `jian fmt` 使用，不干扰主编译热路径）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriviaStream {
    pub had_bom: bool,
    pub tokens: Vec<RichToken>,
    pub comments: Vec<CommentToken>,
}

/// 扫描一段符合 `DIGIT ("_" DIGIT)*` 的纯数字串，遇到 `_` 后接字母时停在 `_` 之前。
/// 若遇到连续下划线或孤立尾部下划线则记录 `E_LEX_INVALID_NUMBER` 并返回 `Err(())`。
#[allow(clippy::too_many_arguments)]
fn scan_digits(
    file: &str,
    src: &str,
    bytes: &[u8],
    i: &mut usize,
    col: &mut usize,
    line: usize,
    start_i: usize,
    start_col: usize,
    errors: &mut Vec<Diagnostic>,
) -> Result<String, ()> {
    let len = bytes.len();
    let mut digits = String::new();
    while *i < len {
        let b = bytes[*i];
        if b.is_ascii_digit() {
            digits.push(b as char);
            *i += 1;
            *col += 1;
        } else if b == b'_' {
            if *i + 1 < len && bytes[*i + 1].is_ascii_digit() {
                // 合法数字千分位分隔符
                *i += 1;
                *col += 1;
            } else if *i + 1 < len && bytes[*i + 1].is_ascii_alphabetic() {
                // 后缀起始下划线，留给外层后缀扫描器处理
                break;
            } else {
                // 连续 `__` 或尾部孤立 `_`：消费后续非法连续字符并以完整数字字面量报错
                while *i < len && (bytes[*i].is_ascii_alphanumeric() || bytes[*i] == b'_') {
                    *i += 1;
                    *col += 1;
                }
                let raw = &src[start_i..*i];
                errors.push(
                    Diagnostic::error_key(
                        "E_LEX_INVALID_NUMBER",
                        "E_LEX_INVALID_NUMBER.msg",
                        file,
                        Span::new(line, start_col, *col),
                    )
                    .with_arg("raw", raw)
                    .with_hint_key("E_LEX_INVALID_NUMBER.hint"),
                );
                return Err(());
            }
        } else {
            break;
        }
    }
    Ok(digits)
}

pub fn tokenize(file: &str, src: &str) -> Result<Vec<Token>, Vec<Diagnostic>> {
    let (tokens, errors) = tokenize_lossy(file, src);
    if errors.is_empty() {
        Ok(tokens)
    } else {
        Err(errors)
    }
}

/// 容错词法扫描：即使存在局部词法错误也返回已扫描 Token 流，供 LSP 恢复补全与大纲。
pub fn tokenize_lossy(file: &str, src: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let (tokens, _trivia, errors) = scan_tokens_internal(file, src, false);
    (tokens, errors)
}

/// 保留全部注释与原始 Token 切片的词法扫描，供 `jian fmt` 无损保真格式化使用。
pub fn tokenize_with_trivia(file: &str, src: &str) -> Result<TriviaStream, Vec<Diagnostic>> {
    let (_tokens, trivia, errors) = scan_tokens_internal(file, src, true);
    if errors.is_empty() {
        Ok(trivia.expect("trivia stream collected"))
    } else {
        Err(errors)
    }
}

struct LexSink<'a> {
    src: &'a str,
    tokens: Vec<Token>,
    rich_tokens: Option<Vec<RichToken>>,
    comments: Option<Vec<CommentToken>>,
    newlines_since_prev: usize,
    seen_any: bool,
    last_code_line: usize,
}

impl<'a> LexSink<'a> {
    fn new(src: &'a str, collect_trivia: bool) -> Self {
        Self {
            src,
            tokens: Vec::new(),
            rich_tokens: if collect_trivia { Some(Vec::new()) } else { None },
            comments: if collect_trivia { Some(Vec::new()) } else { None },
            newlines_since_prev: 0,
            seen_any: false,
            last_code_line: 0,
        }
    }

    fn on_newline(&mut self) {
        self.newlines_since_prev += 1;
    }

    fn push_tok(&mut self, tok: Token, start_i: usize, end_i: usize) {
        if let Some(ref mut rt) = self.rich_tokens {
            rt.push(RichToken {
                token: tok.clone(),
                raw: self.src[start_i..end_i].to_string(),
                byte_start: start_i,
                byte_end: end_i,
                blank_lines_before: if self.seen_any {
                    self.newlines_since_prev.saturating_sub(1)
                } else {
                    0
                },
            });
            self.last_code_line = tok.span.line;
            self.newlines_since_prev = 0;
            self.seen_any = true;
        }
        self.tokens.push(tok);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_comment(
        &mut self,
        kind: CommentKind,
        text: String,
        byte_start: usize,
        byte_end: usize,
        line: usize,
        end_line: usize,
        col: usize,
    ) {
        if let Some(ref mut cmts) = self.comments {
            cmts.push(CommentToken {
                kind,
                text,
                byte_start,
                byte_end,
                line,
                end_line,
                col,
                blank_lines_before: if self.seen_any {
                    self.newlines_since_prev.saturating_sub(1)
                } else {
                    0
                },
                inline_after_prev_code: self.last_code_line == line,
            });
            self.newlines_since_prev = 0;
            self.seen_any = true;
        }
    }
}

fn scan_tokens_internal(
    file: &str,
    src: &str,
    collect_trivia: bool,
) -> (Vec<Token>, Option<TriviaStream>, Vec<Diagnostic>) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    // 自动剥离文件开头单个 UTF-8 BOM（EF BB BF），保持首行首列位置为 (1, 1)
    let had_bom = src.starts_with('\u{FEFF}');
    let mut i = if had_bom { '\u{FEFF}'.len_utf8() } else { 0usize };
    let mut line = 1usize;
    let mut col = 1usize;
    let mut sink = LexSink::new(src, collect_trivia);
    let mut errors = Vec::new();

    while i < len {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
                col += 1;
            }
            b'\n' => {
                i += 1;
                line += 1;
                col = 1;
                sink.on_newline();
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                let start_i = i;
                let start_line = line;
                let start_col = col;
                while i < len && bytes[i] != b'\n' {
                    let ch = src[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                    col += 1;
                }
                if collect_trivia {
                    let raw_text = src[start_i..i].trim_end_matches('\r');
                    sink.push_comment(
                        CommentKind::Line,
                        raw_text.to_string(),
                        start_i,
                        start_i + raw_text.len(),
                        start_line,
                        start_line,
                        start_col,
                    );
                }
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                let start_i = i;
                let start_line = line;
                let start_col = col;
                i += 2;
                col += 2;
                let mut closed = false;
                while i < len {
                    if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        col += 2;
                        closed = true;
                        break;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    if ch == '\n' {
                        i += 1;
                        line += 1;
                        col = 1;
                    } else {
                        i += ch.len_utf8();
                        col += 1;
                    }
                }
                if !closed {
                    errors.push(Diagnostic::error_key(
                        "E_LEX_UNTERMINATED_COMMENT",
                        "E_LEX_UNTERMINATED_COMMENT.msg",
                        file,
                        Span::new(start_line, start_col, start_col + 2),
                    ));
                } else if collect_trivia {
                    sink.push_comment(
                        CommentKind::Block,
                        src[start_i..i].replace("\r\n", "\n"),
                        start_i,
                        i,
                        start_line,
                        line,
                        start_col,
                    );
                }
            }
            b'"' => {
                let start_i = i;
                let start_col = col;
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < len {
                    let ch = src[i..].chars().next().unwrap();
                    if ch == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if ch == '\n' {
                        break;
                    }
                    if ch == '\\' && i + 1 < len {
                        i += 1;
                        col += 1;
                        let esc = src[i..].chars().next().unwrap();
                        match esc {
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            other => {
                                errors.push(
                                    Diagnostic::error_key(
                                        "E_LEX_ESCAPE",
                                        "E_LEX_ESCAPE.msg",
                                        file,
                                        Span::new(line, col, col + 1),
                                    )
                                    .with_arg("ch", other.to_string()),
                                );
                                s.push(other);
                            }
                        }
                        i += esc.len_utf8();
                        col += 1;
                    } else {
                        s.push(ch);
                        i += ch.len_utf8();
                        col += 1;
                    }
                }
                if !closed {
                    errors.push(Diagnostic::error_key(
                        "E_LEX_UNTERMINATED_STR",
                        "E_LEX_UNTERMINATED_STR.msg",
                        file,
                        Span::new(line, start_col, col),
                    ));
                } else {
                    sink.push_tok(
                        Token {
                            kind: TokenKind::StrLit(s),
                            span: Span::new(line, start_col, col),
                        },
                        start_i,
                        i,
                    );
                }
            }
            b'0'..=b'9' => {
                let start_col = col;
                let start_i = i;
                let Ok(int_part) = scan_digits(
                    file,
                    src,
                    bytes,
                    &mut i,
                    &mut col,
                    line,
                    start_i,
                    start_col,
                    &mut errors,
                ) else {
                    continue;
                };

                // 仅当 `.` 后紧跟 ASCII 数字时才作为小数点，避免误吞 `0..10`、`0..=10` 或 `100.raw()`。
                let mut frac_part: Option<String> = None;
                if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    i += 1;
                    col += 1;
                    match scan_digits(
                        file,
                        src,
                        bytes,
                        &mut i,
                        &mut col,
                        line,
                        start_i,
                        start_col,
                        &mut errors,
                    ) {
                        Ok(fp) => frac_part = Some(fp),
                        Err(()) => continue,
                    }
                }

                // 扫描可选单一规范后缀 `_<suffix>`，拦截无 `_` 直接紧跟字母（如 `42u32`）。
                let mut suffix: Option<String> = None;
                let mut number_bad = false;
                if i < len && bytes[i] == b'_' && i + 1 < len && bytes[i + 1].is_ascii_alphabetic()
                {
                    i += 1;
                    col += 1;
                    let suf_start = i;
                    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                        col += 1;
                    }
                    let suf = &src[suf_start..i];
                    if suf.contains('_') {
                        errors.push(
                            Diagnostic::error_key(
                                "E_LEX_INVALID_NUMBER",
                                "E_LEX_INVALID_NUMBER.msg",
                                file,
                                Span::new(line, start_col, col),
                            )
                            .with_arg("raw", &src[start_i..i])
                            .with_hint_key("E_LEX_INVALID_NUMBER.hint"),
                        );
                        number_bad = true;
                    } else {
                        suffix = Some(suf.to_string());
                    }
                } else if i < len && bytes[i].is_ascii_alphabetic() {
                    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                        col += 1;
                    }
                    errors.push(
                        Diagnostic::error_key(
                            "E_LEX_INVALID_NUMBER",
                            "E_LEX_INVALID_NUMBER.msg",
                            file,
                            Span::new(line, start_col, col),
                        )
                        .with_arg("raw", &src[start_i..i])
                        .with_hint_key("E_LEX_INVALID_NUMBER.hint"),
                    );
                    number_bad = true;
                }

                if number_bad {
                    continue;
                }

                let span = Span::new(line, start_col, col);
                if let Some(fp) = frac_part {
                    match suffix {
                        Some(suf) => sink.push_tok(
                            Token {
                                kind: TokenKind::DecLit {
                                    int_part,
                                    frac_part: fp,
                                    suffix: suf,
                                },
                                span,
                            },
                            start_i,
                            i,
                        ),
                        None => errors.push(
                            Diagnostic::error_key(
                                "E_LEX_FLOAT_FORBIDDEN",
                                "E_LEX_FLOAT_FORBIDDEN.msg",
                                file,
                                span,
                            )
                            .with_arg("raw", &src[start_i..i])
                            .with_hint_key("E_LEX_FLOAT_FORBIDDEN.hint"),
                        ),
                    }
                } else {
                    match int_part.parse::<u128>() {
                        Ok(v) => sink.push_tok(
                            Token {
                                kind: TokenKind::IntLit { raw: v, suffix },
                                span,
                            },
                            start_i,
                            i,
                        ),
                        Err(_) => errors.push(
                            Diagnostic::error_key(
                                "E_LEX_INT_OVERFLOW",
                                "E_LEX_INT_OVERFLOW.msg",
                                file,
                                span,
                            )
                            .with_arg("raw", int_part),
                        ),
                    }
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start_col = col;
                let start_i = i;
                while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let word = &src[start_i..i];
                let kind = match word {
                    "_" => TokenKind::Underscore,
                    "effect" => TokenKind::Effect,
                    "fn" => TokenKind::Fn,
                    "uses" => TokenKind::Uses,
                    "requires" => TokenKind::Requires,
                    "ensures" => TokenKind::Ensures,
                    "let" => TokenKind::Let,
                    "if" => TokenKind::If,
                    "else" => TokenKind::Else,
                    "return" => TokenKind::Return,
                    "true" => TokenKind::True,
                    "false" => TokenKind::False,
                    "state" => TokenKind::State,
                    "machine" => TokenKind::Machine,
                    "initial" => TokenKind::Initial,
                    "terminal" => TokenKind::Terminal,
                    "event" => TokenKind::Event,
                    "on" => TokenKind::On,
                    "when" => TokenKind::When,
                    "deny" => TokenKind::Deny,
                    "struct" => TokenKind::Struct,
                    "enum" => TokenKind::Enum,
                    "unit" => TokenKind::Unit,
                    "match" => TokenKind::Match,
                    "mut" => TokenKind::Mut,
                    "for" => TokenKind::For,
                    "in" => TokenKind::In,
                    "break" => TokenKind::Break,
                    "continue" => TokenKind::Continue,
                    "pub" => TokenKind::Pub,
                    "import" => TokenKind::Import,
                    "as" => TokenKind::As,
                    "module" => TokenKind::Module,
                    "hotfix" => TokenKind::Hotfix,
                    "async" => TokenKind::Async,
                    "await" => TokenKind::Await,
                    "with" => TokenKind::With,
                    "trait" => TokenKind::Trait,
                    "impl" => TokenKind::Impl,
                    "const" => TokenKind::Const,
                    "type" => TokenKind::Type,
                    "self" => TokenKind::SelfVal,
                    _ => TokenKind::Ident(word.to_string()),
                };
                sink.push_tok(
                    Token {
                        kind,
                        span: Span::new(line, start_col, col),
                    },
                    start_i,
                    i,
                );
            }
            b'.' if i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'=' => {
                let start_i = i;
                i += 3;
                sink.push_tok(
                    Token {
                        kind: TokenKind::DotDotEq,
                        span: Span::new(line, col, col + 3),
                    },
                    start_i,
                    i,
                );
                col += 3;
            }
            b'.' if i + 1 < len && bytes[i + 1] == b'.' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::DotDot,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b':' if i + 1 < len && bytes[i + 1] == b':' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::ColonColon,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'>' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::Arrow,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'>' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::FatArrow,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'=' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::EqEq,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'!' if i + 1 < len && bytes[i + 1] == b'=' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::BangEq,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'<' if i + 1 < len && bytes[i + 1] == b'=' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::Le,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'>' if i + 1 < len && bytes[i + 1] == b'=' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::Ge,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'&' if i + 1 < len && bytes[i + 1] == b'&' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::AndAnd,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            b'|' if i + 1 < len && bytes[i + 1] == b'|' => {
                let start_i = i;
                i += 2;
                sink.push_tok(
                    Token {
                        kind: TokenKind::OrOr,
                        span: Span::new(line, col, col + 2),
                    },
                    start_i,
                    i,
                );
                col += 2;
            }
            _ => {
                let single = match b {
                    b'{' => Some(TokenKind::LBrace),
                    b'}' => Some(TokenKind::RBrace),
                    b'(' => Some(TokenKind::LParen),
                    b')' => Some(TokenKind::RParen),
                    b'[' => Some(TokenKind::LBracket),
                    b']' => Some(TokenKind::RBracket),
                    b',' => Some(TokenKind::Comma),
                    b':' => Some(TokenKind::Colon),
                    b';' => Some(TokenKind::Semi),
                    b'.' => Some(TokenKind::Dot),
                    b'?' => Some(TokenKind::Question),
                    b'+' => Some(TokenKind::Plus),
                    b'-' => Some(TokenKind::Minus),
                    b'*' => Some(TokenKind::Star),
                    b'/' => Some(TokenKind::Slash),
                    b'%' => Some(TokenKind::Percent),
                    b'=' => Some(TokenKind::Eq),
                    b'!' => Some(TokenKind::Bang),
                    b'<' => Some(TokenKind::Lt),
                    b'>' => Some(TokenKind::Gt),
                    b'|' => Some(TokenKind::Pipe),
                    b'@' => Some(TokenKind::At),
                    _ => None,
                };
                if let Some(kind) = single {
                    let start_i = i;
                    i += 1;
                    sink.push_tok(
                        Token {
                            kind,
                            span: Span::new(line, col, col + 1),
                        },
                        start_i,
                        i,
                    );
                    col += 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    errors.push(
                        Diagnostic::error_key(
                            "E_LEX_UNEXPECTED_CHAR",
                            "E_LEX_UNEXPECTED_CHAR.msg",
                            file,
                            Span::new(line, col, col + 1),
                        )
                        .with_arg("ch", ch.to_string()),
                    );
                    i += ch.len_utf8();
                    col += 1;
                }
            }
        }
    }

    sink.push_tok(
        Token {
            kind: TokenKind::Eof,
            span: Span::new(line, col, col),
        },
        len,
        len,
    );

    let trivia = if collect_trivia {
        Some(TriviaStream {
            had_bom,
            tokens: sink.rich_tokens.unwrap_or_default(),
            comments: sink.comments.unwrap_or_default(),
        })
    } else {
        None
    };

    (sink.tokens, trivia, errors)
}
