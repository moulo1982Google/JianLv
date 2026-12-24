use crate::diag::{Diagnostic, Span};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords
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

    // Identifiers & literals
    Ident(String),
    IntLit(i64),
    StrLit(String),

    // Punctuation & operators
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semi,
    Dot,
    DotDotEq,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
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

    Eof,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn tokenize(file: &str, src: &str) -> Result<Vec<Token>, Vec<Diagnostic>> {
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
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                let raw: String = src[start_i..i].chars().filter(|&c| c != '_').collect();
                match raw.parse::<i64>() {
                    Ok(v) => tokens.push(Token {
                        kind: TokenKind::IntLit(v),
                        span: Span::new(line, start_col, col),
                    }),
                    Err(_) => errors.push(
                        Diagnostic::error_key(
                            "E_LEX_INT_OVERFLOW",
                            "E_LEX_INT_OVERFLOW.msg",
                            file,
                            Span::new(line, start_col, col),
                        )
                        .with_arg("raw", raw),
                    ),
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
            b'-' if i + 1 < len && bytes[i + 1] == b'>' => {
                tokens.push(Token {
                    kind: TokenKind::Arrow,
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
                    b'+' => Some(TokenKind::Plus),
                    b'-' => Some(TokenKind::Minus),
                    b'*' => Some(TokenKind::Star),
                    b'/' => Some(TokenKind::Slash),
                    b'=' => Some(TokenKind::Eq),
                    b'!' => Some(TokenKind::Bang),
                    b'<' => Some(TokenKind::Lt),
                    b'>' => Some(TokenKind::Gt),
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

    if errors.is_empty() {
        Ok(tokens)
    } else {
        Err(errors)
    }
}
