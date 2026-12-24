use crate::i18n::{Locale, MessageCatalog};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub end_col: usize,
}

impl Span {
    pub const fn new(line: usize, col: usize, end_col: usize) -> Self {
        Self { line, col, end_col }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }

    pub const fn i18n_key(self) -> &'static str {
        match self {
            Self::Error => "ui.severity.error",
            Self::Warning => "ui.severity.warning",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: Severity,
    pub file: String,
    pub span: Span,
    pub msg_key: String,
    pub hint_key: Option<String>,
    pub args: Vec<(String, String)>,
    pub symbol: Option<String>,
    pub expected: Option<String>,
    pub found: Option<String>,
}

impl Diagnostic {
    pub fn error_key(
        code: &'static str,
        msg_key: impl Into<String>,
        file: impl Into<String>,
        span: Span,
    ) -> Self {
        Self {
            code,
            severity: Severity::Error,
            file: file.into(),
            span,
            msg_key: msg_key.into(),
            hint_key: None,
            args: Vec::new(),
            symbol: None,
            expected: None,
            found: None,
        }
    }

    pub fn warning_key(
        code: &'static str,
        msg_key: impl Into<String>,
        file: impl Into<String>,
        span: Span,
    ) -> Self {
        Self {
            code,
            severity: Severity::Warning,
            file: file.into(),
            span,
            msg_key: msg_key.into(),
            hint_key: None,
            args: Vec::new(),
            symbol: None,
            expected: None,
            found: None,
        }
    }

    pub fn with_arg(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.args.push((key.into(), val.into()));
        self
    }

    pub fn with_hint_key(mut self, key: impl Into<String>) -> Self {
        self.hint_key = Some(key.into());
        self
    }

    pub fn with_symbol(mut self, s: impl Into<String>) -> Self {
        self.symbol = Some(s.into());
        self
    }

    pub fn with_expected_found(
        mut self,
        expected: impl Into<String>,
        found: impl Into<String>,
    ) -> Self {
        self.expected = Some(expected.into());
        self.found = Some(found.into());
        self
    }

    pub fn render_message(&self, catalog: &MessageCatalog) -> String {
        catalog.render_owned(&self.msg_key, &self.args)
    }

    pub fn render_hint(&self, catalog: &MessageCatalog) -> Option<String> {
        self.hint_key
            .as_ref()
            .map(|k| catalog.render_owned(k, &self.args))
    }

    pub fn format_text(&self, catalog: &MessageCatalog) -> String {
        let sev = catalog.render(self.severity.i18n_key(), &[]);
        let msg = self.render_message(catalog);
        let mut out = format!(
            "{}:{}:{}: {} [{}]: {}",
            self.file, self.span.line, self.span.col, sev, self.code, msg
        );
        if let (Some(exp), Some(fnd)) = (&self.expected, &self.found) {
            out.push_str(&catalog.render(
                "ui.expected_found",
                &[("expected", exp.as_str()), ("found", fnd.as_str())],
            ));
        }
        if let Some(hint) = self.render_hint(catalog) {
            out.push_str("\n  ");
            out.push_str(&catalog.render("ui.fix_hint", &[("hint", hint.as_str())]));
        }
        out
    }

    pub fn to_json_with_catalog(&self, catalog: &MessageCatalog) -> String {
        let mut out = String::from("{");
        push_json_kv(&mut out, "code", self.code, true);
        push_json_kv(&mut out, "severity", self.severity.as_str(), false);
        push_json_kv(&mut out, "file", &self.file, false);
        out.push_str(&format!(
            ",\"span\":{{\"line\":{},\"col\":{},\"end_col\":{}}}",
            self.span.line, self.span.col, self.span.end_col
        ));
        let msg = self.render_message(catalog);
        push_json_kv(&mut out, "message", &msg, false);
        if let Some(ref sym) = self.symbol {
            push_json_kv(&mut out, "symbol", sym, false);
        }
        if let Some(ref exp) = self.expected {
            push_json_kv(&mut out, "expected", exp, false);
        }
        if let Some(ref fnd) = self.found {
            push_json_kv(&mut out, "found", fnd, false);
        }
        if let Some(hint) = self.render_hint(catalog) {
            push_json_kv(&mut out, "fix_hint", &hint, false);
        }
        out.push('}');
        out
    }

    pub fn to_json(&self) -> String {
        let cat = MessageCatalog::builtin(Locale::Zh);
        self.to_json_with_catalog(&cat)
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cat = MessageCatalog::builtin(Locale::Zh);
        write!(f, "{}", self.format_text(&cat))
    }
}

pub fn diagnostics_to_json_with_catalog(diags: &[Diagnostic], catalog: &MessageCatalog) -> String {
    let mut out = String::from("{\"ok\":");
    let has_errors = diags.iter().any(|d| d.severity == Severity::Error);
    out.push_str(if has_errors { "false" } else { "true" });
    out.push_str(",\"diagnostics\":[");
    for (i, d) in diags.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&d.to_json_with_catalog(catalog));
    }
    out.push_str("]}");
    out
}

pub fn diagnostics_to_json(diags: &[Diagnostic]) -> String {
    let cat = MessageCatalog::builtin(Locale::Zh);
    diagnostics_to_json_with_catalog(diags, &cat)
}

fn push_json_kv(buf: &mut String, key: &str, val: &str, first: bool) {
    if !first {
        buf.push(',');
    }
    buf.push('"');
    buf.push_str(key);
    buf.push_str("\":\"");
    for ch in val.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => buf.push_str(&format!("\\u{:04x}", c as u32)),
            c => buf.push(c),
        }
    }
    buf.push('"');
}
