//! 简律 (Jian) Step 1B 词法分析器。
//!
//! 支持 33 个硬保留关键字、上下文敏感词（`scale`/`suffix`/`pkg`/`reads` 保持为标识符）、
//! 严格下划线数字状态机 `DIGIT ("_" DIGIT)*`、`u128` 无符号整数字面量、
//! 强制后缀定点十进制字面量与裸浮点静态拦截。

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

    Eof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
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
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();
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
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                    col += 1;
                }
            }
            b'"' => {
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
                    tokens.push(Token {
                        kind: TokenKind::StrLit(s),
                        span: Span::new(line, start_col, col),
                    });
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
                        Some(suf) => tokens.push(Token {
                            kind: TokenKind::DecLit {
                                int_part,
                                frac_part: fp,
                                suffix: suf,
                            },
                            span,
                        }),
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
                        Ok(v) => tokens.push(Token {
                            kind: TokenKind::IntLit { raw: v, suffix },
                            span,
                        }),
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
                    _ => TokenKind::Ident(word.to_string()),
                };
                tokens.push(Token {
                    kind,
                    span: Span::new(line, start_col, col),
                });
            }
            b'.' if i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::DotDotEq,
                    span: Span::new(line, col, col + 3),
                });
                i += 3;
                col += 3;
            }
            b'.' if i + 1 < len && bytes[i + 1] == b'.' => {
                tokens.push(Token {
                    kind: TokenKind::DotDot,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b':' if i + 1 < len && bytes[i + 1] == b':' => {
                tokens.push(Token {
                    kind: TokenKind::ColonColon,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokenKind::Arrow,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokenKind::FatArrow,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'=' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::EqEq,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'!' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::BangEq,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'<' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Le,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'>' if i + 1 < len && bytes[i + 1] == b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Ge,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'&' if i + 1 < len && bytes[i + 1] == b'&' => {
                tokens.push(Token {
                    kind: TokenKind::AndAnd,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
                col += 2;
            }
            b'|' if i + 1 < len && bytes[i + 1] == b'|' => {
                tokens.push(Token {
                    kind: TokenKind::OrOr,
                    span: Span::new(line, col, col + 2),
                });
                i += 2;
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
                    _ => None,
                };
                if let Some(kind) = single {
                    tokens.push(Token {
                        kind,
                        span: Span::new(line, col, col + 1),
                    });
                    i += 1;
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

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(line, col, col),
    });

    (tokens, errors)
}
