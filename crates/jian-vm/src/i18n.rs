use std::collections::HashMap;
use std::fs;
use std::path::Path;

const BUILTIN_ZH: &str = include_str!("../../../locales/zh.messages");
const BUILTIN_EN: &str = include_str!("../../../locales/en.messages");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locale {
    Zh,
    En,
}

impl Locale {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "zh" | "zh-cn" | "zh_cn" | "cn" => Some(Self::Zh),
            "en" | "en-us" | "en_us" => Some(Self::En),
            _ => None,
        }
    }
}

/// 诊断信息多语言配置表：支持内置 `zh`/`en` 配置表与外部 `.messages` 文件热加载。
#[derive(Clone, Debug)]
pub struct MessageCatalog {
    entries: HashMap<String, String>,
    fallback: Option<Box<MessageCatalog>>,
}

impl MessageCatalog {
    pub fn builtin(locale: Locale) -> Self {
        let primary = match locale {
            Locale::Zh => Self::parse_str(BUILTIN_ZH),
            Locale::En => Self::parse_str(BUILTIN_EN),
        };
        let fallback = match locale {
            Locale::Zh => Self::parse_str(BUILTIN_EN),
            Locale::En => Self::parse_str(BUILTIN_ZH),
        };
        Self {
            entries: primary,
            fallback: Some(Box::new(Self {
                entries: fallback,
                fallback: None,
            })),
        }
    }

    /// 从外部配置表文件加载，未覆盖的 key 自动回退至指定内置语言。
    pub fn from_file(path: &Path, fallback_locale: Locale) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read locale catalog '{}': {e}", path.display()))?;
        Ok(Self {
            entries: Self::parse_str(&content),
            fallback: Some(Box::new(Self::builtin(fallback_locale))),
        })
    }

    pub fn parse_str(content: &str) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                // 保留 `=` 后至多一个前导空格之后的内容（允许 `ui.expected_found` 保留有意义空格）
                let val_raw = v.strip_prefix(' ').unwrap_or(v);
                let val = unescape_template(val_raw);
                if !key.is_empty() {
                    map.insert(key.to_string(), val);
                }
            }
        }
        map
    }

    pub fn get_template(&self, key: &str) -> Option<&str> {
        if let Some(v) = self.entries.get(key) {
            return Some(v.as_str());
        }
        self.fallback.as_deref().and_then(|fb| fb.get_template(key))
    }

    pub fn render(&self, key: &str, args: &[(&str, &str)]) -> String {
        let Some(tpl) = self.get_template(key) else {
            return format!("<missing-i18n-key:{key}>");
        };
        let mut out = tpl.to_string();
        for (k, v) in args {
            let needle = format!("{{{k}}}");
            out = out.replace(&needle, v);
        }
        out
    }

    pub fn render_owned(&self, key: &str, args: &[(String, String)]) -> String {
        let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        self.render(key, &refs)
    }
}

fn unescape_template(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn zh_and_en_catalogs_have_exact_key_parity() {
        let zh: BTreeSet<String> = MessageCatalog::parse_str(BUILTIN_ZH).into_keys().collect();
        let en: BTreeSet<String> = MessageCatalog::parse_str(BUILTIN_EN).into_keys().collect();
        let missing_in_en: Vec<&String> = zh.difference(&en).collect();
        let missing_in_zh: Vec<&String> = en.difference(&zh).collect();
        assert!(
            missing_in_en.is_empty() && missing_in_zh.is_empty(),
            "locale key mismatch! missing_in_en={missing_in_en:?}, missing_in_zh={missing_in_zh:?}"
        );
        assert!(zh.len() >= 70, "expected full diagnostic catalog, got {}", zh.len());
    }
}
