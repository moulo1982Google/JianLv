//! 简律 (Jian) Step 3B 编译期静态资源嵌入（`embed_bytes` / `embed_str`）5 层安全沙盒与词法扫描器。
//!
//! 严格遵循 `docs/design/step-3b-traits-iterators-derive-const-fmt.md` §6.2：
//! 1. 层 1：拒绝空路径、`\0`、`\`、前导 `/`、Windows 盘符前缀及任何 `..` 段（`E_EMBED_PATH_ESCAPE`）；
//! 2. 层 2：必须具备明确磁盘沙盒根目录（包根目录或单文件 `.jian` 父目录），内存文档报 `E_EMBED_NO_BASE_DIR`；
//! 3. 层 3：目标文件必须存在（`E_EMBED_FILE_NOT_FOUND`）；
//! 4. 层 4：`fs::canonicalize` 双端规范化并强校 `canon_file.starts_with(&canon_root)`，拦阻符号链接与 Junction 逃逸；
//! 5. 层 5：强校目标为普通文件（拒绝目录、FIFO 与设备节点），并在读盘前与读盘后双重核验大小与 UTF-8 合法性。

use crate::diag::{Diagnostic, Span};
use crate::lexer::{self, TokenKind};
use std::fs;
use std::path::{Path, PathBuf};

/// `embed_bytes(...)` 单文件大小上限（64 KiB）。
pub const MAX_EMBED_BYTES: usize = 65_536;
/// `embed_str(...)` 单文件大小上限（1 MiB）。
pub const MAX_EMBED_STR: usize = 1_048_576;
/// 单模块全部嵌入资产累计上限（4 MiB）。
pub const MAX_EMBED_MODULE_TOTAL: usize = 4 * 1024 * 1024;

/// 词法扫描提取的嵌入字面量调用记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScannedEmbedLit {
    pub is_str: bool,
    pub raw_path: String,
    pub span: Span,
}

/// 层 1 路径校验：拒绝空路径、`\0`、`\`、前导 `/`、Windows 盘符与 `..` 越界段，返回 `/` 规范化相对路径。
#[allow(clippy::result_large_err)]
pub fn validate_embed_rel_path(
    callee: &str,
    rel_path: &str,
    file: &str,
    span: Span,
) -> Result<String, Diagnostic> {
    let escape = |detail: &str| {
        Diagnostic::error_key("E_EMBED_PATH_ESCAPE", "E_EMBED_PATH_ESCAPE.msg", file, span)
            .with_arg("callee", callee)
            .with_arg("path", rel_path)
            .with_arg("detail", detail)
    };
    if rel_path.is_empty() {
        return Err(escape("empty path"));
    }
    if rel_path.contains('\0') {
        return Err(escape("NUL byte is forbidden"));
    }
    if rel_path.contains('\\') {
        return Err(escape("backslash separator is forbidden; use '/'"));
    }
    if rel_path.starts_with('/') {
        return Err(escape("absolute path is forbidden"));
    }
    let bytes = rel_path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(escape("Windows drive prefix is forbidden"));
    }
    let mut clean_parts: Vec<&str> = Vec::new();
    for seg in rel_path.split('/') {
        if seg.is_empty() {
            return Err(escape("empty path segment or trailing '/' is forbidden"));
        }
        if seg == ".." {
            return Err(escape("parent traversal '..' is forbidden"));
        }
        if seg.contains(':') {
            return Err(escape("colon is forbidden in embedded relative path"));
        }
        if seg == "." {
            continue;
        }
        clean_parts.push(seg);
    }
    if clean_parts.is_empty() {
        return Err(escape("path resolves to directory itself"));
    }
    Ok(clean_parts.join("/"))
}

/// 执行完整 5 层路径沙盒校验并读取原始未篡改字节流（不做任何 LF/CRLF 改写）。
///
/// 返回 `(normalized_rel_path, canonical_abs_path, raw_bytes)`。
#[allow(clippy::too_many_arguments, clippy::result_large_err)]
pub fn resolve_and_read_embed(
    base_dir: Option<&Path>,
    callee: &str,
    rel_path: &str,
    is_str: bool,
    mod_total_bytes: &mut usize,
    file: &str,
    span: Span,
) -> Result<(String, PathBuf, Vec<u8>), Diagnostic> {
    // 层 1：词法与相对路径形态校验
    let norm_rel = validate_embed_rel_path(callee, rel_path, file, span)?;

    // 层 2：强锁磁盘沙盒根目录（内存文档无基目录立即拒绝）
    let Some(raw_root) = base_dir else {
        return Err(Diagnostic::error_key(
            "E_EMBED_NO_BASE_DIR",
            "E_EMBED_NO_BASE_DIR.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path));
    };
    let effective_root = if raw_root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        raw_root
    };
    let Ok(canon_root) = fs::canonicalize(effective_root) else {
        return Err(Diagnostic::error_key(
            "E_EMBED_NO_BASE_DIR",
            "E_EMBED_NO_BASE_DIR.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path));
    };

    // 层 3 & 层 4：拼接路径、双端 canonicalize 并阻断符号链接 / Junction 逃逸
    let mut joined = effective_root.to_path_buf();
    for seg in norm_rel.split('/') {
        joined.push(seg);
    }
    let canon_file = match fs::canonicalize(&joined) {
        Ok(p) => p,
        Err(_) => {
            // 若目标本身是悬空符号链接且指向沙盒外部，仍报路径越界；其余缺失报文件不存在
            if let Ok(link_target) = fs::read_link(&joined) {
                if link_target.is_absolute()
                    || link_target
                        .components()
                        .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    return Err(Diagnostic::error_key(
                        "E_EMBED_PATH_ESCAPE",
                        "E_EMBED_PATH_ESCAPE.msg",
                        file,
                        span,
                    )
                    .with_arg("callee", callee)
                    .with_arg("path", rel_path)
                    .with_arg("detail", "symlink target escapes sandbox root"));
                }
            }
            return Err(Diagnostic::error_key(
                "E_EMBED_FILE_NOT_FOUND",
                "E_EMBED_FILE_NOT_FOUND.msg",
                file,
                span,
            )
            .with_arg("callee", callee)
            .with_arg("path", rel_path));
        }
    };
    if !canon_file.starts_with(&canon_root) {
        return Err(Diagnostic::error_key(
            "E_EMBED_PATH_ESCAPE",
            "E_EMBED_PATH_ESCAPE.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
        .with_arg("detail", "canonical path escapes sandbox root"));
    }

    // 层 5：强校目标为普通文件（拒绝目录、设备文件等）
    let Ok(meta) = fs::metadata(&canon_file) else {
        return Err(Diagnostic::error_key(
            "E_EMBED_FILE_NOT_FOUND",
            "E_EMBED_FILE_NOT_FOUND.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path));
    };
    if !meta.is_file() {
        return Err(Diagnostic::error_key(
            "E_EMBED_FILE_NOT_FOUND",
            "E_EMBED_FILE_NOT_FOUND.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path));
    }

    let max_single = if is_str {
        MAX_EMBED_STR
    } else {
        MAX_EMBED_BYTES
    };
    let meta_len = meta.len();
    if !is_str && meta_len == 0 {
        return Err(Diagnostic::error_key(
            "E_EMBED_EMPTY_FILE",
            "E_EMBED_EMPTY_FILE.msg",
            file,
            span,
        )
        .with_arg("path", rel_path));
    }
    if meta_len > max_single as u64 {
        return Err(Diagnostic::error_key(
            "E_EMBED_TOO_LARGE",
            "E_EMBED_TOO_LARGE.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
        .with_arg("size", meta_len.to_string())
        .with_arg("limit", max_single.to_string()));
    }
    let projected_total = (*mod_total_bytes as u64).saturating_add(meta_len);
    if projected_total > MAX_EMBED_MODULE_TOTAL as u64 {
        return Err(Diagnostic::error_key(
            "E_EMBED_TOO_LARGE",
            "E_EMBED_TOO_LARGE.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
        .with_arg("size", projected_total.to_string())
        .with_arg("limit", MAX_EMBED_MODULE_TOTAL.to_string()));
    }

    let bytes = fs::read(&canon_file).map_err(|_| {
        Diagnostic::error_key(
            "E_EMBED_FILE_NOT_FOUND",
            "E_EMBED_FILE_NOT_FOUND.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
    })?;

    // 读盘后二次复核，防 TOCTOU 文件大小变化
    if !is_str && bytes.is_empty() {
        return Err(Diagnostic::error_key(
            "E_EMBED_EMPTY_FILE",
            "E_EMBED_EMPTY_FILE.msg",
            file,
            span,
        )
        .with_arg("path", rel_path));
    }
    if bytes.len() > max_single {
        return Err(Diagnostic::error_key(
            "E_EMBED_TOO_LARGE",
            "E_EMBED_TOO_LARGE.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
        .with_arg("size", bytes.len().to_string())
        .with_arg("limit", max_single.to_string()));
    }
    let next_total = mod_total_bytes.saturating_add(bytes.len());
    if next_total > MAX_EMBED_MODULE_TOTAL {
        return Err(Diagnostic::error_key(
            "E_EMBED_TOO_LARGE",
            "E_EMBED_TOO_LARGE.msg",
            file,
            span,
        )
        .with_arg("callee", callee)
        .with_arg("path", rel_path)
        .with_arg("size", next_total.to_string())
        .with_arg("limit", MAX_EMBED_MODULE_TOTAL.to_string()));
    }
    if is_str && std::str::from_utf8(&bytes).is_err() {
        return Err(Diagnostic::error_key(
            "E_EMBED_INVALID_UTF8",
            "E_EMBED_INVALID_UTF8.msg",
            file,
            span,
        )
        .with_arg("path", rel_path));
    }

    *mod_total_bytes = next_total;
    Ok((norm_rel, canon_file, bytes))
}

/// 轻量词法扫描：从源码中提取所有 `embed_bytes("...")` 与 `embed_str("...")` 字面量调用（自动忽略注释与字符串内部伪文本）。
pub fn scan_embed_literals(file: &str, src: &str) -> Vec<ScannedEmbedLit> {
    let (tokens, _) = lexer::tokenize_lossy(file, src);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < tokens.len() {
        // 排除点号方法调用 `obj.embed_str("x")`、限定路径 `Eff::embed_bytes("y")` 与函数声明 `fn embed_str(...)`
        if i > 0
            && matches!(
                tokens[i - 1].kind,
                TokenKind::Dot | TokenKind::ColonColon | TokenKind::Fn
            )
        {
            i += 1;
            continue;
        }
        let is_str = match &tokens[i].kind {
            TokenKind::Ident(name) if name == "embed_bytes" => false,
            TokenKind::Ident(name) if name == "embed_str" => true,
            _ => {
                i += 1;
                continue;
            }
        };
        if tokens[i + 1].kind == TokenKind::LParen {
            if let TokenKind::StrLit(ref path) = tokens[i + 2].kind {
                let closed = tokens[i + 3].kind == TokenKind::RParen
                    || (tokens[i + 3].kind == TokenKind::Comma
                        && tokens.get(i + 4).is_some_and(|t| t.kind == TokenKind::RParen));
                if closed {
                    out.push(ScannedEmbedLit {
                        is_str,
                        raw_path: path.clone(),
                        span: tokens[i].span,
                    });
                    i += 4;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

/// 从单文件路径推导沙盒基目录（仅当路径对应磁盘已存在文件时返回规范父目录；虚拟文件名返回 `None`）。
pub fn infer_single_file_base_dir(file: &str) -> Option<PathBuf> {
    let p = Path::new(file);
    if !p.is_file() {
        return None;
    }
    let parent = p.parent().unwrap_or_else(|| Path::new("."));
    if parent.as_os_str().is_empty() {
        Some(PathBuf::from("."))
    } else {
        Some(parent.to_path_buf())
    }
}
