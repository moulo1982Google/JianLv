//! 简律 (Jian) 多文件包图解析、目录即模块防火墙、MVS / 菱形依赖裁决、`git`/`vendor`/`Jian.lock` 管理引擎。

use crate::diag::{Diagnostic, Span};
use crate::manifest::{
    is_valid_jian_ident_segment, parse_manifest, CompatBucket, DepSource, LockFile, LockPackage,
    Manifest, OverrideSpec, PkgKind, PkgLayer, SemVer, VersionReq,
};
use crate::sha256::Sha256;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// 包图解析运行选项。
#[derive(Clone, Debug, Default)]
pub struct ResolveOptions {
    pub offline: bool,
    pub frozen: bool,
    pub cache_dir: Option<PathBuf>,
    pub target_package: Option<String>,
}

/// 单个被扫描加载的 `.jian` 模块源码。
#[derive(Clone, Debug)]
pub struct ModuleFile {
    /// 包内模块路径段：`src/lib.jian` 为空 `[]`，`src/main.jian` 为 `["main"]`，`src/a/b.jian` 为 `["a", "b"]`。
    pub mod_path: Vec<String>,
    /// 相对于包根目录且统一为 `/` 分隔的路径（如 `src/math/fixed.jian`）。
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub display_path: String,
    pub source: String,
    pub is_lib_root: bool,
    pub is_entry_main: bool,
}

/// 已解析包依赖边。
#[derive(Clone, Debug)]
pub struct ResolvedDepEdge {
    pub alias: String,
    pub target_pkg_id: usize,
    pub allow_effects: Vec<(String, Span)>,
    pub dep_span: Span,
}

/// 包内通过 `embed_bytes`/`embed_str` 引用的静态嵌入资产（原始字节未篡改，纳入 `content_sha256`/缓存/vendor）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedAsset {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub sha256: String,
}

/// 已完成 MVS 收敛并按拓扑序编号的包节点。
#[derive(Clone, Debug)]
pub struct ResolvedPkg {
    pub id: usize,
    pub name: String,
    pub version: SemVer,
    pub bucket: CompatBucket,
    pub kind: PkgKind,
    pub layer: PkgLayer,
    /// 该包是否声明为冷状态层，或包含 `state module;` / 顶层 `state <Name> { ... }` 冷状态块。
    pub has_cold_state: bool,
    pub root_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest_display: String,
    pub manifest: Manifest,
    pub source_desc: String,
    pub git_commit: Option<String>,
    pub content_sha256: String,
    pub modules: Vec<ModuleFile>,
    pub embedded_assets: Vec<EmbeddedAsset>,
    pub deps: Vec<ResolvedDepEdge>,
}

impl ResolvedPkg {
    /// 获取入口模块（`app` 为 `is_entry_main`，`lib` 为 `is_lib_root`）。
    pub fn entry_module_index(&self) -> Option<usize> {
        match self.kind {
            PkgKind::App => self.modules.iter().position(|m| m.is_entry_main),
            PkgKind::Lib => self.modules.iter().position(|m| m.is_lib_root),
        }
    }
}

/// 完整工作区 / 单包已解析包图。
#[derive(Clone, Debug)]
pub struct ResolvedGraph {
    pub root_dir: PathBuf,
    pub root_manifest_display: String,
    pub is_virtual_workspace: bool,
    pub deny_duplicate_majors: bool,
    pub workspace_member_ids: Vec<usize>,
    /// 拓扑有序包列表（依赖包在前，消费方在后）。
    pub packages: Vec<ResolvedPkg>,
    /// 在多个兼容桶同时出现的包名集合（用于类型展示带版本号、用户效应带 `@bucket`）。
    pub has_multi_bucket_names: HashSet<String>,
    pub lock_path: PathBuf,
}

/// 规范化路径展示字符串：剥离 Windows `\\?\` UNC 前缀并统一 `/` 分隔符。
pub fn normalize_display_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw
        .strip_prefix(r"\\?\")
        .or_else(|| raw.strip_prefix("//?/"))
        .unwrap_or(&raw);
    stripped.replace('\\', "/")
}

/// 将目标路径按基目录计算 `/` 规范化相对路径（不调用可能产出 UNC 前缀的 `canonicalize`）。
pub fn relative_slash_path(base: &Path, target: &Path) -> String {
    let base_norm = clean_lexical_path(base);
    let target_norm = clean_lexical_path(target);
    let b_comps: Vec<Component<'_>> = base_norm.components().collect();
    let t_comps: Vec<Component<'_>> = target_norm.components().collect();

    let mut common = 0;
    while common < b_comps.len() && common < t_comps.len() && b_comps[common] == t_comps[common] {
        common += 1;
    }
    if common == 0 {
        return normalize_display_path(&target_norm);
    }
    let mut parts = Vec::new();
    for _ in common..b_comps.len() {
        parts.push("..".to_string());
    }
    for c in &t_comps[common..] {
        if let Component::Normal(s) = c {
            parts.push(s.to_string_lossy().into_owned());
        }
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    }
}

fn clean_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// 检查路径自身是否为符号链接；禁止符号链接逃逸。
fn ensure_not_symlink(path: &Path, diag_file: &str, span: Span, diags: &mut Vec<Diagnostic>) -> bool {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_PATH",
                        "E_MANIFEST_INVALID_PATH.msg",
                        diag_file,
                        span,
                    )
                    .with_arg("path", normalize_display_path(path)),
                );
                false
            } else {
                true
            }
        }
        Err(_) => true,
    }
}

/// 逐段校验从 `base` 出发的相对路径每个中间目录与末端路径均非符号链接（防止中间父目录软链逃逸）。
fn ensure_rel_path_no_symlinks(
    base: &Path,
    rel: &str,
    diag_file: &str,
    span: Span,
    diags: &mut Vec<Diagnostic>,
) -> bool {
    let mut cur = clean_lexical_path(base);
    for comp in Path::new(rel).components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                cur.pop();
            }
            other => {
                cur.push(other.as_os_str());
                if !ensure_not_symlink(&cur, diag_file, span, diags) {
                    return false;
                }
            }
        }
    }
    true
}

/// 轻量词法扫描模块源码是否含 `state module;` 或顶层 `state <Ident> { ... }` 冷状态块（不受注释/字符串干扰）。
fn module_declares_cold_state(src: &str) -> bool {
    let (tokens, _) = crate::lexer::tokenize_lossy("<scan>", src);
    let mut brace_depth: usize = 0;
    for i in 0..tokens.len() {
        match tokens[i].kind {
            crate::lexer::TokenKind::LBrace => brace_depth += 1,
            crate::lexer::TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            crate::lexer::TokenKind::State if brace_depth == 0 => {
                if matches!(
                    tokens.get(i + 1).map(|t| &t.kind),
                    Some(crate::lexer::TokenKind::Module)
                ) {
                    return true;
                }
                if matches!(
                    (
                        tokens.get(i + 1).map(|t| &t.kind),
                        tokens.get(i + 2).map(|t| &t.kind),
                    ),
                    (
                        Some(crate::lexer::TokenKind::Ident(_)),
                        Some(crate::lexer::TokenKind::LBrace),
                    )
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// 定位用户传入的目录或 `Jian.toml` 文件路径。
pub fn resolve_manifest_path(input: &Path) -> Option<PathBuf> {
    if input.is_dir() {
        let m = input.join("Jian.toml");
        if m.is_file() {
            Some(m)
        } else {
            None
        }
    } else if input.file_name().and_then(|s| s.to_str()) == Some("Jian.toml") && input.is_file() {
        Some(input.to_path_buf())
    } else {
        None
    }
}

/// 向上查找最近的 `Jian.toml`（专供 LSP 工程发现）。
pub fn find_nearest_manifest(file_path: &Path) -> Option<PathBuf> {
    let mut cur = if file_path.is_dir() {
        file_path.to_path_buf()
    } else {
        file_path.parent()?.to_path_buf()
    };
    loop {
        let cand = cur.join("Jian.toml");
        if cand.is_file() {
            return Some(cand);
        }
        if !cur.pop() {
            return None;
        }
    }
}

#[derive(Clone, Debug)]
struct LoadedPkg {
    name: String,
    version: SemVer,
    bucket: CompatBucket,
    kind: PkgKind,
    layer: PkgLayer,
    has_cold_state: bool,
    root_dir: PathBuf,
    manifest_path: PathBuf,
    manifest_display: String,
    manifest: Manifest,
    source_desc: String,
    git_commit: Option<String>,
    content_sha256: String,
    modules: Vec<ModuleFile>,
    embedded_assets: Vec<EmbeddedAsset>,
}

/// 加载单个包目录：校验无 symlink、解析 `Jian.toml`、扫描 `src/` 模块防火墙、计算确定性 `content_sha256`。
fn load_single_package(
    pkg_dir: &Path,
    source_desc: String,
    git_commit: Option<String>,
    caller_file: &str,
    caller_span: Span,
) -> Result<LoadedPkg, Vec<Diagnostic>> {
    let mut diags = Vec::new();
    let pkg_dir = clean_lexical_path(pkg_dir);
    if !ensure_not_symlink(&pkg_dir, caller_file, caller_span, &mut diags) {
        return Err(diags);
    }
    let manifest_path = pkg_dir.join("Jian.toml");
    let manifest_display = normalize_display_path(&manifest_path);
    if !manifest_path.exists() {
        diags.push(
            Diagnostic::error_key(
                "E_MANIFEST_INVALID_PATH",
                "E_MANIFEST_INVALID_PATH.msg",
                caller_file,
                caller_span,
            )
            .with_arg("path", &manifest_display),
        );
        return Err(diags);
    }
    if !ensure_not_symlink(&manifest_path, caller_file, caller_span, &mut diags) {
        return Err(diags);
    }
    let manifest_src = fs::read_to_string(&manifest_path).map_err(|_| {
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            caller_file,
            caller_span,
        )
        .with_arg("path", &manifest_display)]
    })?;
    let manifest = parse_manifest(&manifest_path, &manifest_src)?;
    let Some(ref pkg_meta) = manifest.package else {
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_PARSE",
            "E_MANIFEST_PARSE.msg",
            &manifest_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "expected [package] section")]);
    };

    let modules = scan_pkg_modules(&pkg_dir, &manifest_display, pkg_meta, &mut diags);
    if !diags.is_empty() {
        return Err(diags);
    }
    let (embedded_assets, embed_raw_blobs) = scan_pkg_embedded_assets(&pkg_dir, &modules, &mut diags);
    if !diags.is_empty() {
        return Err(diags);
    }
    let has_cold_state = pkg_meta.layer == PkgLayer::State
        || modules
            .iter()
            .any(|m| module_declares_cold_state(&m.source));
    let content_sha256 =
        compute_pkg_content_sha256_with_embeds(&manifest_src, &modules, &embed_raw_blobs);

    Ok(LoadedPkg {
        name: pkg_meta.name.clone(),
        version: pkg_meta.version,
        bucket: pkg_meta.version.compat_bucket(),
        kind: pkg_meta.kind,
        layer: pkg_meta.layer,
        has_cold_state,
        root_dir: pkg_dir,
        manifest_path,
        manifest_display,
        manifest,
        source_desc,
        git_commit,
        content_sha256,
        modules,
        embedded_assets,
    })
}

fn scan_pkg_modules(
    pkg_dir: &Path,
    manifest_display: &str,
    pkg_meta: &crate::manifest::PackageMeta,
    diags: &mut Vec<Diagnostic>,
) -> Vec<ModuleFile> {
    let src_dir = pkg_dir.join("src");
    if !src_dir.is_dir() {
        diags.push(
            Diagnostic::error_key(
                "E_MANIFEST_INVALID_PATH",
                "E_MANIFEST_INVALID_PATH.msg",
                manifest_display,
                pkg_meta.span,
            )
            .with_arg("path", "src/"),
        );
        return Vec::new();
    }
    if !ensure_not_symlink(&src_dir, manifest_display, pkg_meta.span, diags) {
        return Vec::new();
    }

    let custom_entry = pkg_meta.entry.as_ref().map(|(e, _)| e.as_str());
    let mut modules = Vec::new();
    let mut prefix: Vec<String> = Vec::new();
    scan_dir_recursive(
        pkg_dir,
        &src_dir,
        &mut prefix,
        pkg_meta.kind,
        custom_entry,
        manifest_display,
        &mut modules,
        diags,
    );
    modules.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    // 校验必需的包入口文件是否存在
    let expected_entry = match (pkg_meta.kind, custom_entry) {
        (_, Some(e)) => e.to_string(),
        (PkgKind::App, None) => "src/main.jian".to_string(),
        (PkgKind::Lib, None) => "src/lib.jian".to_string(),
    };
    let has_entry = modules.iter().any(|m| m.rel_path == expected_entry);
    if !has_entry {
        let sp = pkg_meta.entry.as_ref().map_or(pkg_meta.span, |(_, s)| *s);
        diags.push(
            Diagnostic::error_key(
                "E_MANIFEST_INVALID_PATH",
                "E_MANIFEST_INVALID_PATH.msg",
                manifest_display,
                sp,
            )
            .with_arg("path", &expected_entry),
        );
    }

    modules
}

#[allow(clippy::too_many_arguments)]
fn scan_dir_recursive(
    pkg_dir: &Path,
    dir: &Path,
    prefix: &mut Vec<String>,
    pkg_kind: PkgKind,
    custom_entry: Option<&str>,
    manifest_display: &str,
    out: &mut Vec<ModuleFile>,
    diags: &mut Vec<Diagnostic>,
) {
    let Ok(rd) = fs::read_dir(dir) else {
        diags.push(
            Diagnostic::error_key(
                "E_MANIFEST_INVALID_PATH",
                "E_MANIFEST_INVALID_PATH.msg",
                manifest_display,
                Span::new(1, 1, 1),
            )
            .with_arg("path", normalize_display_path(dir)),
        );
        return;
    };
    let mut entries: Vec<fs::DirEntry> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());

    let mut seen_folded: HashMap<String, String> = HashMap::new();

    for entry in entries {
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let rel_path = relative_slash_path(pkg_dir, &path);
        let display_path = normalize_display_path(&path);

        if !ensure_not_symlink(&path, &display_path, Span::new(1, 1, 1), diags) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };

        let folded = file_name.to_ascii_lowercase();
        if let Some(prev) = seen_folded.insert(folded, file_name.clone()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MOD_PATH_CONFLICT",
                    "E_MOD_PATH_CONFLICT.msg",
                    &display_path,
                    Span::new(1, 1, 1),
                )
                .with_arg("path", format!("{prev} / {file_name}")),
            );
            continue;
        }

        if meta.is_dir() {
            if prefix.is_empty() && matches!(file_name.as_str(), "lib" | "main") {
                diags.push(
                    Diagnostic::error_key(
                        "E_MOD_INVALID_NAME",
                        "E_MOD_INVALID_NAME.msg",
                        &display_path,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("name", &file_name),
                );
                continue;
            }
            if !is_valid_jian_ident_segment(&file_name) {
                diags.push(
                    Diagnostic::error_key(
                        "E_MOD_INVALID_NAME",
                        "E_MOD_INVALID_NAME.msg",
                        &display_path,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("name", &file_name),
                );
                continue;
            }
            prefix.push(file_name);
            scan_dir_recursive(
                pkg_dir,
                &path,
                prefix,
                pkg_kind,
                custom_entry,
                manifest_display,
                out,
                diags,
            );
            prefix.pop();
        } else if meta.is_file() && file_name.to_ascii_lowercase().ends_with(".jian") {
            if file_name.eq_ignore_ascii_case("mod.jian") {
                diags.push(
                    Diagnostic::error_key(
                        "E_MOD_FORBIDDEN_MOD_FILE",
                        "E_MOD_FORBIDDEN_MOD_FILE.msg",
                        &display_path,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("path", &rel_path),
                );
                continue;
            }
            let stem = &file_name[..file_name.len() - 5];
            let is_top_lib = prefix.is_empty() && stem == "lib";
            let is_top_main = prefix.is_empty() && stem == "main";
            if !is_top_lib && !is_top_main && !is_valid_jian_ident_segment(stem) {
                diags.push(
                    Diagnostic::error_key(
                        "E_MOD_INVALID_NAME",
                        "E_MOD_INVALID_NAME.msg",
                        &display_path,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("name", stem),
                );
                continue;
            }
            let source = match fs::read_to_string(&path) {
                Ok(s) => s,
                Err(_) => {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_INVALID_PATH",
                            "E_MANIFEST_INVALID_PATH.msg",
                            &display_path,
                            Span::new(1, 1, 1),
                        )
                        .with_arg("path", &rel_path),
                    );
                    continue;
                }
            };
            let (is_entry_main, is_lib_root) = match pkg_kind {
                PkgKind::Lib => (false, custom_entry.map_or(is_top_lib, |e| e == rel_path)),
                PkgKind::App => (
                    custom_entry.map_or(is_top_main, |e| e == rel_path),
                    is_top_lib && custom_entry.is_none_or(|e| e != rel_path),
                ),
            };
            let mod_path = if is_lib_root {
                Vec::new()
            } else {
                let mut mp = prefix.clone();
                mp.push(stem.to_string());
                mp
            };
            out.push(ModuleFile {
                mod_path,
                rel_path,
                abs_path: path,
                display_path,
                source,
                is_lib_root,
                is_entry_main,
            });
        }
    }
}

/// 扫描包内全部模块的 `embed_bytes` / `embed_str` 资产，执行 5 层沙盒与无符号链接校验并返回按路径排序的原始字节。
fn scan_pkg_embedded_assets(
    pkg_dir: &Path,
    modules: &[ModuleFile],
    diags: &mut Vec<Diagnostic>,
) -> (Vec<EmbeddedAsset>, Vec<(String, Vec<u8>)>) {
    let mut by_rel: BTreeMap<String, (PathBuf, String, Vec<u8>)> = BTreeMap::new();
    for m in modules {
        let mut mod_total = 0usize;
        for lit in crate::embed::scan_embed_literals(&m.display_path, &m.source) {
            let callee = if lit.is_str { "embed_str" } else { "embed_bytes" };
            match crate::embed::resolve_and_read_embed(
                Some(pkg_dir),
                callee,
                &lit.raw_path,
                lit.is_str,
                &mut mod_total,
                &m.display_path,
                lit.span,
            ) {
                Ok((norm_rel, abs_path, bytes)) => {
                    let digest = jian_vm::layout::hash_to_hex(&jian_vm::sha256::sha256_bytes(&bytes));
                    by_rel
                        .entry(norm_rel)
                        .or_insert((abs_path, digest, bytes));
                }
                Err(d) => diags.push(d),
            }
        }
    }
    let mut assets = Vec::with_capacity(by_rel.len());
    let mut blobs = Vec::with_capacity(by_rel.len());
    for (rel_path, (abs_path, sha256, bytes)) in by_rel {
        assets.push(EmbeddedAsset {
            rel_path: rel_path.clone(),
            abs_path,
            sha256,
        });
        blobs.push((rel_path, bytes));
    }
    (assets, blobs)
}

/// 计算包确定性 `content_sha256`（源码 `\r\n` 归一化为 `\n`，按相对路径升序）。
pub fn compute_pkg_content_sha256(manifest_src: &str, modules: &[ModuleFile]) -> String {
    compute_pkg_content_sha256_with_embeds(manifest_src, modules, &[])
}

/// 计算包含嵌入静态资产的包确定性 `content_sha256`（嵌入资产严格按原始未篡改字节计算，绝不做 CRLF 替换）。
pub fn compute_pkg_content_sha256_with_embeds(
    manifest_src: &str,
    modules: &[ModuleFile],
    embed_raw_blobs: &[(String, Vec<u8>)],
) -> String {
    let mut hasher = Sha256::new();
    let norm_manifest = manifest_src.replace("\r\n", "\n");
    feed_file_hash(&mut hasher, "Jian.toml", norm_manifest.as_bytes());

    let mut sorted: Vec<&ModuleFile> = modules.iter().collect();
    sorted.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    for m in sorted {
        let norm_src = m.source.replace("\r\n", "\n");
        feed_file_hash(&mut hasher, &m.rel_path, norm_src.as_bytes());
    }
    if !embed_raw_blobs.is_empty() {
        let mut sorted_embeds: Vec<&(String, Vec<u8>)> = embed_raw_blobs.iter().collect();
        sorted_embeds.sort_by(|a, b| a.0.cmp(&b.0));
        for (rel_path, raw_bytes) in sorted_embeds {
            hasher.update(b"EMBED ");
            hasher.update(rel_path.as_bytes());
            hasher.update(b"\n");
            hasher.update(raw_bytes.len().to_string().as_bytes());
            hasher.update(b"\n");
            hasher.update(raw_bytes);
            hasher.update(b"\n");
        }
    }
    hasher.finalize_hex()
}

fn feed_file_hash(hasher: &mut Sha256, rel_path: &str, bytes: &[u8]) {
    hasher.update(b"FILE ");
    hasher.update(rel_path.as_bytes());
    hasher.update(b"\n");
    hasher.update(bytes.len().to_string().as_bytes());
    hasher.update(b"\n");
    hasher.update(bytes);
    hasher.update(b"\n");
}

fn default_cache_dir(opts: &ResolveOptions) -> PathBuf {
    if let Some(ref c) = opts.cache_dir {
        return c.clone();
    }
    if let Ok(v) = env::var("JIAN_CACHE_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".jian").join("cache")
}

/// 尝试在 `<root>/vendor/` 中查找满足约束的离线包目录。
fn find_vendored_dir(
    workspace_root: &Path,
    dep_name: &str,
    version_req: Option<VersionReq>,
) -> Option<PathBuf> {
    let vendor_dir = workspace_root.join("vendor");
    if !vendor_dir.is_dir() {
        return None;
    }
    if let Some(req) = version_req {
        let exact = vendor_dir.join(format!("{dep_name}-b{}", req.bucket().fs_tag()));
        if exact.join("Jian.toml").is_file() {
            return Some(exact);
        }
    }
    let prefix = format!("{dep_name}-b");
    let mut matches: Vec<PathBuf> = fs::read_dir(&vendor_dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
                && p.join("Jian.toml").is_file()
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// 拉取或命中缓存获取 `git` 依赖，返回 `(本地目录, 40 位 git_commit SHA)`。
fn fetch_or_get_git_dep(
    url: &str,
    tag: Option<&str>,
    rev: Option<&str>,
    opts: &ResolveOptions,
    caller_file: &str,
    caller_span: Span,
) -> Result<(PathBuf, String), Vec<Diagnostic>> {
    let ref_name = rev.or(tag).unwrap_or("HEAD");
    let url_hash = crate::sha256::sha256_hex(url.as_bytes());
    let ref_hash = crate::sha256::sha256_hex(ref_name.as_bytes());
    let cache_root = default_cache_dir(opts).join("git").join(&url_hash[..16]);
    let target_dir = cache_root.join(&ref_hash[..16]);
    let commit_marker = target_dir.join(".jian_git_commit");

    if target_dir.join("Jian.toml").is_file() && commit_marker.is_file() {
        let sha = fs::read_to_string(&commit_marker)
            .unwrap_or_default()
            .trim()
            .to_string();
        if sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok((target_dir, sha));
        }
    }

    if opts.offline {
        return Err(vec![Diagnostic::error_key(
            "E_PKG_OFFLINE_MISSING",
            "E_PKG_OFFLINE_MISSING.msg",
            caller_file,
            caller_span,
        )
        .with_arg("dep", format!("{url}#{ref_name}"))]);
    }

    let _ = fs::create_dir_all(&cache_root);
    let staging = cache_root.join(format!("tmp_{}_{}", std::process::id(), &ref_hash[..8]));
    let _ = fs::remove_dir_all(&staging);
    if fs::create_dir_all(&staging).is_err() {
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            caller_file,
            caller_span,
        )
        .with_arg("path", normalize_display_path(&staging))]);
    }

    let run_git = |args: &[&str]| -> Option<std::process::Output> {
        Command::new("git")
            .current_dir(&staging)
            .env("GIT_TERMINAL_PROMPT", "0")
            .args(args)
            .output()
            .ok()
    };

    let init_ok = run_git(&["init", "--quiet"]).is_some_and(|o| o.status.success());
    let remote_ok = init_ok
        && run_git(&["remote", "add", "origin", "--", url]).is_some_and(|o| o.status.success());
    if !remote_ok {
        let _ = fs::remove_dir_all(&staging);
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_GIT_URL",
            "E_MANIFEST_INVALID_GIT_URL.msg",
            caller_file,
            caller_span,
        )
        .with_arg("url", url)]);
    }

    // 优先浅拉取指定 ref，若服务器不支持浅拉取指定提交则回退普通拉取（严禁 --recurse-submodules）
    let mut fetched =
        run_git(&["fetch", "--quiet", "--depth", "1", "origin", "--", ref_name])
            .is_some_and(|o| o.status.success());
    let checked_out = if fetched {
        run_git(&["checkout", "--quiet", "--detach", "FETCH_HEAD"])
            .is_some_and(|o| o.status.success())
    } else {
        fetched = run_git(&["fetch", "--quiet", "origin"]).is_some_and(|o| o.status.success());
        fetched
            && run_git(&["checkout", "--quiet", "--detach", ref_name])
                .is_some_and(|o| o.status.success())
    };
    if !checked_out {
        let _ = fs::remove_dir_all(&staging);
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_GIT_URL",
            "E_MANIFEST_INVALID_GIT_URL.msg",
            caller_file,
            caller_span,
        )
        .with_arg("url", format!("{url}#{ref_name}"))]);
    }

    let rev_out = run_git(&["rev-parse", "HEAD"]);
    let commit_sha = rev_out
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    if commit_sha.len() != 40 {
        let _ = fs::remove_dir_all(&staging);
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_GIT_URL",
            "E_MANIFEST_INVALID_GIT_URL.msg",
            caller_file,
            caller_span,
        )
        .with_arg("url", url)]);
    }

    let _ = fs::write(staging.join(".jian_git_commit"), &commit_sha);
    let _ = fs::remove_dir_all(&target_dir);
    if fs::rename(&staging, &target_dir).is_err() {
        // Windows 偶发杀软句柄竞争时退回拷贝
        let _ = copy_dir_no_symlinks(&staging, &target_dir);
        let _ = fs::remove_dir_all(&staging);
    }

    Ok((target_dir, commit_sha))
}

#[allow(clippy::too_many_arguments)]
fn load_dep_candidate(
    workspace_root: &Path,
    declaring_dir: &Path,
    dep_name: &str,
    source: &DepSource,
    version_req: Option<VersionReq>,
    opts: &ResolveOptions,
    caller_file: &str,
    caller_span: Span,
) -> Result<LoadedPkg, Vec<Diagnostic>> {
    // 1. 优先命中根目录 vendor/ 离线镜像（禁止 vendor 根目录为符号链接）
    let mut sym_diags = Vec::new();
    if !ensure_not_symlink(
        &workspace_root.join("vendor"),
        caller_file,
        caller_span,
        &mut sym_diags,
    ) {
        return Err(sym_diags);
    }
    if let Some(vendored) = find_vendored_dir(workspace_root, dep_name, version_req) {
        let src_desc = format!("vendor:{}", relative_slash_path(workspace_root, &vendored));
        let pkg = load_single_package(&vendored, src_desc, None, caller_file, caller_span)?;
        if pkg.name != dep_name {
            return Err(vec![Diagnostic::error_key(
                "E_MANIFEST_INVALID_DEP",
                "E_MANIFEST_INVALID_DEP.msg",
                caller_file,
                caller_span,
            )
            .with_arg("dep", dep_name)]);
        }
        return Ok(pkg);
    }

    // 2. 按声明来源加载
    let (pkg_dir, src_desc, git_commit) = match source {
        DepSource::Path { raw, span } => {
            if !ensure_rel_path_no_symlinks(declaring_dir, raw, caller_file, *span, &mut sym_diags)
            {
                return Err(sym_diags);
            }
            let joined = clean_lexical_path(&declaring_dir.join(raw));
            if !joined.join("Jian.toml").is_file() {
                let code = if opts.offline {
                    "E_PKG_OFFLINE_MISSING"
                } else {
                    "E_MANIFEST_INVALID_PATH"
                };
                let key = if opts.offline {
                    "E_PKG_OFFLINE_MISSING.msg"
                } else {
                    "E_MANIFEST_INVALID_PATH.msg"
                };
                let arg_k = if opts.offline { "dep" } else { "path" };
                return Err(vec![Diagnostic::error_key(code, key, caller_file, *span)
                    .with_arg(arg_k, raw)]);
            }
            let rel = relative_slash_path(workspace_root, &joined);
            (joined, format!("path:{rel}"), None)
        }
        DepSource::Git {
            url,
            url_span,
            tag,
            rev,
        } => {
            let tag_s = tag.as_ref().map(|(s, _)| s.as_str());
            let rev_s = rev.as_ref().map(|(s, _)| s.as_str());
            let (dir, sha) = fetch_or_get_git_dep(url, tag_s, rev_s, opts, caller_file, *url_span)?;
            let desc = if let Some(t) = tag_s {
                format!("git:{url}#tag={t}")
            } else {
                format!("git:{url}#rev={}", rev_s.unwrap_or("HEAD"))
            };
            (dir, desc, Some(sha))
        }
    };

    let pkg = load_single_package(&pkg_dir, src_desc, git_commit, caller_file, caller_span)?;
    if pkg.name != dep_name {
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_DEP",
            "E_MANIFEST_INVALID_DEP.msg",
            caller_file,
            caller_span,
        )
        .with_arg("dep", dep_name)]);
    }
    Ok(pkg)
}

#[derive(Clone, Debug)]
struct EdgeReq {
    req: Option<VersionReq>,
    span: Span,
    caller_file: String,
    caller_key: PkgKey,
    caller_manifest: PathBuf,
    is_root: bool,
    candidate: LoadedPkg,
}

type PkgKey = (String, CompatBucket);
type PkgAdjEdge = (String, PkgKey, Vec<(String, Span)>, Span);
type PkgAdjMap = BTreeMap<PkgKey, Vec<PkgAdjEdge>>;

/// 解析整个单包或 `[workspace]` 依赖图：含 MVS、同版本异哈希检测、`[override]`、DAG 环检查与 `--frozen` 锁核验。
pub fn resolve_package_graph(
    manifest_path: &Path,
    opts: &ResolveOptions,
) -> Result<ResolvedGraph, Vec<Diagnostic>> {
    let manifest_path = clean_lexical_path(manifest_path);
    let root_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let root_manifest_display = normalize_display_path(&manifest_path);

    let mut diags = Vec::new();
    if !ensure_not_symlink(&manifest_path, &root_manifest_display, Span::new(1, 1, 1), &mut diags) {
        return Err(diags);
    }
    let root_src = fs::read_to_string(&manifest_path).map_err(|_| {
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            &root_manifest_display,
            Span::new(1, 1, 1),
        )
        .with_arg("path", &root_manifest_display)]
    })?;
    let root_manifest = parse_manifest(&manifest_path, &root_src)?;
    let is_virtual_workspace = root_manifest.package.is_none() && root_manifest.workspace.is_some();
    let deny_duplicate_majors = root_manifest.deny_duplicate_majors();

    // 1. 加载根 `[override]` 表
    let mut overrides_by_key: HashMap<PkgKey, (OverrideSpec, LoadedPkg)> = HashMap::new();
    let mut overrides_by_name: HashMap<String, Vec<(OverrideSpec, LoadedPkg)>> = HashMap::new();
    for ov in &root_manifest.overrides {
        let cand = load_dep_candidate(
            &root_dir,
            &root_dir,
            &ov.name,
            &ov.source,
            ov.version.map(|(v, _)| VersionReq::Exact(v)),
            opts,
            &root_manifest_display,
            ov.span,
        )?;
        if let Some((expected_v, vsp)) = ov.version {
            if cand.version != expected_v {
                diags.push(
                    Diagnostic::error_key(
                        "E_PKG_VERSION_CONFLICT",
                        "E_PKG_VERSION_CONFLICT.msg",
                        &root_manifest_display,
                        vsp,
                    )
                    .with_arg("pkg", &ov.name)
                    .with_arg("detail", format!("override expects {expected_v}, found {}", cand.version)),
                );
                continue;
            }
        }
        let key = (cand.name.clone(), cand.bucket);
        overrides_by_key.insert(key, (ov.clone(), cand.clone()));
        overrides_by_name
            .entry(cand.name.clone())
            .or_default()
            .push((ov.clone(), cand));
    }
    if !diags.is_empty() {
        return Err(diags);
    }

    // 2. 加载根包或工作区全部成员包
    let mut root_pkgs: Vec<LoadedPkg> = Vec::new();
    if root_manifest.package.is_some() {
        let p = load_single_package(
            &root_dir,
            "workspace".to_string(),
            None,
            &root_manifest_display,
            Span::new(1, 1, 1),
        )?;
        root_pkgs.push(p);
    }
    if let Some(ref ws) = root_manifest.workspace {
        for (member_rel, msp) in &ws.members {
            if !ensure_rel_path_no_symlinks(
                &root_dir,
                member_rel,
                &root_manifest_display,
                *msp,
                &mut diags,
            ) {
                return Err(diags);
            }
            let mdir = clean_lexical_path(&root_dir.join(member_rel));
            let rel_src = format!("path:{}", relative_slash_path(&root_dir, &mdir));
            let p = load_single_package(&mdir, rel_src, None, &root_manifest_display, *msp)?;
            root_pkgs.push(p);
        }
    }
    if root_pkgs.is_empty() {
        return Err(vec![Diagnostic::error_key(
            "E_MANIFEST_PARSE",
            "E_MANIFEST_PARSE.msg",
            &root_manifest_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "empty workspace")]);
    }

    // 3. 递归发现全部依赖边并按 `(name, bucket)` 收集候选集（同时做加载期环防死循环）
    let mut bucket_edges: BTreeMap<PkgKey, Vec<EdgeReq>> = BTreeMap::new();
    let mut root_keys: Vec<PkgKey> = Vec::new();
    for rp in &root_pkgs {
        let key = (rp.name.clone(), rp.bucket);
        root_keys.push(key.clone());
        bucket_edges.entry(key.clone()).or_default().push(EdgeReq {
            req: Some(VersionReq::Exact(rp.version)),
            span: Span::new(1, 1, 1),
            caller_file: rp.manifest_display.clone(),
            caller_key: key,
            caller_manifest: rp.manifest_path.clone(),
            is_root: true,
            candidate: rp.clone(),
        });
    }

    let mut stack: Vec<PkgKey> = Vec::new();
    let mut explored_manifests: HashSet<PathBuf> = HashSet::new();
    let mut edge_targets: HashMap<(PathBuf, String), PkgKey> = HashMap::new();
    for rp in &root_pkgs {
        collect_deps_dfs(
            &root_dir,
            rp,
            opts,
            &overrides_by_key,
            &overrides_by_name,
            &mut bucket_edges,
            &mut edge_targets,
            &mut stack,
            &mut explored_manifests,
            &mut diags,
        );
    }
    if !diags.is_empty() {
        return Err(diags);
    }

    // 4. 迭代不动点 MVS + 根可达性剪枝：落选候选包的传递依赖与幽灵边不进入最终包图、锁文件或冲突集合
    let mut active_edges = bucket_edges.clone();
    let mut selected: BTreeMap<PkgKey, LoadedPkg> = BTreeMap::new();
    let mut bucket_errors: HashMap<PkgKey, Vec<Diagnostic>> = HashMap::new();
    let mut reachable: HashSet<PkgKey> = HashSet::new();
    let max_iters = bucket_edges.len() + 3;
    for _ in 0..max_iters {
        let (cand_sel, cand_errs) = select_mvs_buckets(
            &active_edges,
            &overrides_by_key,
            &overrides_by_name,
            &root_manifest_display,
        );
        let mut cur_reach: HashSet<PkgKey> = HashSet::new();
        let mut q: VecDeque<PkgKey> = VecDeque::new();
        for rk in &root_keys {
            if cur_reach.insert(rk.clone()) {
                q.push_back(rk.clone());
            }
        }
        while let Some(k) = q.pop_front() {
            if let Some(lp) = cand_sel.get(&k) {
                for dep in &lp.manifest.dependencies {
                    if let Some(tk) = edge_targets.get(&(lp.manifest_path.clone(), dep.name.clone()))
                    {
                        if cur_reach.insert(tk.clone()) {
                            q.push_back(tk.clone());
                        }
                    }
                }
            }
        }
        let mut next_edges: BTreeMap<PkgKey, Vec<EdgeReq>> = BTreeMap::new();
        for (k, edges) in &bucket_edges {
            let kept: Vec<EdgeReq> = edges
                .iter()
                .filter(|e| {
                    e.is_root
                        || (cur_reach.contains(&e.caller_key)
                            && cand_sel
                                .get(&e.caller_key)
                                .is_some_and(|p| p.manifest_path == e.caller_manifest))
                })
                .cloned()
                .collect();
            if !kept.is_empty() {
                next_edges.insert(k.clone(), kept);
            }
        }
        let converged = next_edges.len() == active_edges.len()
            && next_edges.iter().all(|(k, v)| {
                active_edges.get(k).is_some_and(|old| {
                    old.len() == v.len()
                        && old.iter().zip(v.iter()).all(|(a, b)| {
                            a.caller_manifest == b.caller_manifest && a.is_root == b.is_root
                        })
                })
            });
        selected = cand_sel;
        bucket_errors = cand_errs;
        reachable = cur_reach;
        if converged {
            break;
        }
        active_edges = next_edges;
    }
    for k in &reachable {
        if let Some(errs) = bucket_errors.get(k) {
            diags.extend(errs.iter().cloned());
        }
    }
    if !diags.is_empty() {
        return Err(diags);
    }
    selected.retain(|k, _| reachable.contains(k));

    // 5. 构建收敛并剪枝后的依赖邻接表并执行拓扑排序（环检 `E_PKG_CYCLE`）
    let mut adj: PkgAdjMap = BTreeMap::new();
    for (key, pkg) in &selected {
        let mut dep_list = Vec::new();
        for dep in &pkg.manifest.dependencies {
            let target_key = if let Some(tk) =
                edge_targets.get(&(pkg.manifest_path.clone(), dep.name.clone()))
            {
                tk.clone()
            } else {
                let target_bucket = if let Some((req, _)) = dep.version {
                    req.bucket()
                } else {
                    let matching_keys: Vec<&PkgKey> =
                        selected.keys().filter(|(n, _)| n == &dep.name).collect();
                    if matching_keys.len() == 1 {
                        matching_keys[0].1
                    } else {
                        let cand = load_dep_candidate(
                            &root_dir,
                            &pkg.root_dir,
                            &dep.name,
                            &dep.source,
                            None,
                            opts,
                            &pkg.manifest_display,
                            dep.span,
                        )?;
                        cand.bucket
                    }
                };
                (dep.name.clone(), target_bucket)
            };
            dep_list.push((dep.name.clone(), target_key, dep.allow_effects.clone(), dep.span));
        }
        adj.insert(key.clone(), dep_list);
    }

    let topo_keys = topo_sort_packages(&selected, &adj, &mut diags);
    if !diags.is_empty() {
        return Err(diags);
    }

    let mut key_to_id: HashMap<PkgKey, usize> = HashMap::new();
    for (idx, k) in topo_keys.iter().enumerate() {
        key_to_id.insert(k.clone(), idx);
    }

    let mut packages = Vec::with_capacity(topo_keys.len());
    for (idx, key) in topo_keys.iter().enumerate() {
        let lp = selected.get(key).expect("selected pkg");
        let deps = adj
            .get(key)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(alias, tkey, allow_effects, dep_span)| {
                key_to_id.get(&tkey).map(|&target_pkg_id| ResolvedDepEdge {
                    alias,
                    target_pkg_id,
                    allow_effects,
                    dep_span,
                })
            })
            .collect();
        packages.push(ResolvedPkg {
            id: idx,
            name: lp.name.clone(),
            version: lp.version,
            bucket: lp.bucket,
            kind: lp.kind,
            layer: lp.layer,
            has_cold_state: lp.has_cold_state,
            root_dir: lp.root_dir.clone(),
            manifest_path: lp.manifest_path.clone(),
            manifest_display: lp.manifest_display.clone(),
            manifest: lp.manifest.clone(),
            source_desc: lp.source_desc.clone(),
            git_commit: lp.git_commit.clone(),
            content_sha256: lp.content_sha256.clone(),
            modules: lp.modules.clone(),
            embedded_assets: lp.embedded_assets.clone(),
            deps,
        });
    }

    // 6. 跨兼容桶重复包检测（冷状态独占 + `deny_duplicate_majors`）
    let mut buckets_by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for p in &packages {
        buckets_by_name.entry(p.name.clone()).or_default().push(p.id);
    }
    let mut has_multi_bucket_names = HashSet::new();
    for (name, ids) in &buckets_by_name {
        if ids.len() >= 2 {
            has_multi_bucket_names.insert(name.clone());
            let vers = ids
                .iter()
                .map(|&id| packages[id].version.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let any_cold_state = ids.iter().any(|&id| packages[id].has_cold_state);
            if any_cold_state {
                diags.push(
                    Diagnostic::error_key(
                        "E_PKG_DUPLICATE_STATE_MAJOR",
                        "E_PKG_DUPLICATE_STATE_MAJOR.msg",
                        &root_manifest_display,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("pkg", name)
                    .with_arg("versions", &vers)
                    .with_hint_key("E_PKG_DUPLICATE_STATE_MAJOR.hint"),
                );
            } else if deny_duplicate_majors {
                diags.push(
                    Diagnostic::error_key(
                        "E_PKG_DUPLICATE_MAJOR",
                        "E_PKG_DUPLICATE_MAJOR.msg",
                        &root_manifest_display,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("pkg", name)
                    .with_arg("versions", &vers),
                );
            }
        }
    }
    if !diags.is_empty() {
        return Err(diags);
    }

    let workspace_member_ids: Vec<usize> = root_keys
        .iter()
        .filter_map(|k| key_to_id.get(k).copied())
        .collect();
    let lock_path = root_dir.join("Jian.lock");

    let graph = ResolvedGraph {
        root_dir,
        root_manifest_display,
        is_virtual_workspace,
        deny_duplicate_majors,
        workspace_member_ids,
        packages,
        has_multi_bucket_names,
        lock_path,
    };

    // 7. `--frozen` 锁文件结构、哈希与 Git commit 核验（效应摘要将在类型检查完成后再由 `verify_lock_effects` 核验）
    if opts.frozen {
        verify_lock_structure_and_hashes(&graph)?;
    }

    Ok(graph)
}

/// 对活跃候选边表按兼容桶执行 MVS / `[override]` / 同版本异哈希冲突裁决。
#[allow(clippy::type_complexity)]
fn select_mvs_buckets(
    edges_map: &BTreeMap<PkgKey, Vec<EdgeReq>>,
    overrides_by_key: &HashMap<PkgKey, (OverrideSpec, LoadedPkg)>,
    overrides_by_name: &HashMap<String, Vec<(OverrideSpec, LoadedPkg)>>,
    root_manifest_display: &str,
) -> (BTreeMap<PkgKey, LoadedPkg>, HashMap<PkgKey, Vec<Diagnostic>>) {
    let mut selected: BTreeMap<PkgKey, LoadedPkg> = BTreeMap::new();
    let mut errors: HashMap<PkgKey, Vec<Diagnostic>> = HashMap::new();

    for (key, edges) in edges_map {
        if let Some((_, ov_pkg)) = overrides_by_key.get(key) {
            selected.insert(key.clone(), ov_pkg.clone());
            continue;
        }
        // 若根 `[override]` 声明了同名包但落在其他桶（且目标桶无需求），视为跨桶强压违规
        if let Some(ovs) = overrides_by_name.get(&key.0) {
            let mut ov_errs = Vec::new();
            for (ov_spec, ov_pkg) in ovs {
                if !edges_map.contains_key(&(ov_pkg.name.clone(), ov_pkg.bucket)) {
                    ov_errs.push(
                        Diagnostic::error_key(
                            "E_PKG_VERSION_CONFLICT",
                            "E_PKG_VERSION_CONFLICT.msg",
                            root_manifest_display,
                            ov_spec.span,
                        )
                        .with_arg("pkg", &key.0)
                        .with_arg(
                            "detail",
                            format!(
                                "override bucket {} mismatches required bucket {}",
                                ov_pkg.bucket, key.1
                            ),
                        ),
                    );
                }
            }
            if !ov_errs.is_empty() {
                errors.insert(key.clone(), ov_errs);
                continue;
            }
        }

        let all_reqs: Vec<VersionReq> = edges.iter().filter_map(|e| e.req).collect();
        let mut viable: Vec<&LoadedPkg> = edges
            .iter()
            .map(|e| &e.candidate)
            .filter(|cand| {
                cand.bucket == key.1 && all_reqs.iter().all(|req| req.matches(cand.version))
            })
            .collect();

        if viable.is_empty() {
            let first = &edges[0];
            let req_desc = all_reqs
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            errors.insert(
                key.clone(),
                vec![Diagnostic::error_key(
                    "E_PKG_VERSION_CONFLICT",
                    "E_PKG_VERSION_CONFLICT.msg",
                    &first.caller_file,
                    first.span,
                )
                .with_arg("pkg", &key.0)
                .with_arg(
                    "detail",
                    format!("no candidate satisfies constraints [{req_desc}]"),
                )],
            );
            continue;
        }

        viable.sort_by_key(|c| c.version);
        let chosen_ver = viable[0].version;
        let same_ver_cands: Vec<&LoadedPkg> = viable
            .into_iter()
            .filter(|c| c.version == chosen_ver)
            .collect();

        let first_hash = &same_ver_cands[0].content_sha256;
        if same_ver_cands.iter().any(|c| &c.content_sha256 != first_hash) {
            let first = &edges[0];
            errors.insert(
                key.clone(),
                vec![Diagnostic::error_key(
                    "E_PKG_VERSION_CONFLICT",
                    "E_PKG_VERSION_CONFLICT.msg",
                    &first.caller_file,
                    first.span,
                )
                .with_arg("pkg", &key.0)
                .with_arg(
                    "detail",
                    format!("divergent content hashes for identical version {chosen_ver}"),
                )],
            );
            continue;
        }
        selected.insert(key.clone(), same_ver_cands[0].clone());
    }
    (selected, errors)
}

#[allow(clippy::too_many_arguments)]
fn collect_deps_dfs(
    workspace_root: &Path,
    pkg: &LoadedPkg,
    opts: &ResolveOptions,
    overrides_by_key: &HashMap<PkgKey, (OverrideSpec, LoadedPkg)>,
    overrides_by_name: &HashMap<String, Vec<(OverrideSpec, LoadedPkg)>>,
    bucket_edges: &mut BTreeMap<PkgKey, Vec<EdgeReq>>,
    edge_targets: &mut HashMap<(PathBuf, String), PkgKey>,
    stack: &mut Vec<PkgKey>,
    explored_manifests: &mut HashSet<PathBuf>,
    diags: &mut Vec<Diagnostic>,
) {
    let cur_key = (pkg.name.clone(), pkg.bucket);
    stack.push(cur_key.clone());

    for dep in &pkg.manifest.dependencies {
        // 先检查是否被根 `[override]` 命中（含省略 `version` 字段的依赖声明）
        let cand_res = if let Some((req, _)) = dep.version {
            if let Some((_, ov_pkg)) = overrides_by_key.get(&(dep.name.clone(), req.bucket())) {
                Ok(ov_pkg.clone())
            } else {
                load_dep_candidate(
                    workspace_root,
                    &pkg.root_dir,
                    &dep.name,
                    &dep.source,
                    Some(req),
                    opts,
                    &pkg.manifest_display,
                    dep.span,
                )
            }
        } else if let Some(ovs) = overrides_by_name.get(&dep.name) {
            if ovs.len() == 1 {
                Ok(ovs[0].1.clone())
            } else {
                load_dep_candidate(
                    workspace_root,
                    &pkg.root_dir,
                    &dep.name,
                    &dep.source,
                    None,
                    opts,
                    &pkg.manifest_display,
                    dep.span,
                )
                .map(|c| {
                    overrides_by_key
                        .get(&(dep.name.clone(), c.bucket))
                        .map_or(c, |(_, ov)| ov.clone())
                })
            }
        } else {
            load_dep_candidate(
                workspace_root,
                &pkg.root_dir,
                &dep.name,
                &dep.source,
                None,
                opts,
                &pkg.manifest_display,
                dep.span,
            )
        };

        let cand = match cand_res {
            Ok(c) => c,
            Err(mut ds) => {
                diags.append(&mut ds);
                continue;
            }
        };
        let target_bucket = dep
            .version
            .map_or(cand.bucket, |(req, _)| req.bucket());
        let target_key = (dep.name.clone(), target_bucket);
        edge_targets.insert(
            (pkg.manifest_path.clone(), dep.name.clone()),
            target_key.clone(),
        );

        // 检出依赖环
        if let Some(pos) = stack.iter().position(|k| k == &target_key) {
            let mut chain: Vec<String> = stack[pos..].iter().map(|(n, _)| n.clone()).collect();
            chain.push(target_key.0.clone());
            diags.push(
                Diagnostic::error_key(
                    "E_PKG_CYCLE",
                    "E_PKG_CYCLE.msg",
                    &pkg.manifest_display,
                    dep.span,
                )
                .with_arg("cycle", chain.join(" -> ")),
            );
            continue;
        }

        bucket_edges.entry(target_key).or_default().push(EdgeReq {
            req: dep.version.map(|(r, _)| r),
            span: dep.span,
            caller_file: pkg.manifest_display.clone(),
            caller_key: cur_key.clone(),
            caller_manifest: pkg.manifest_path.clone(),
            is_root: false,
            candidate: cand.clone(),
        });

        if explored_manifests.insert(cand.manifest_path.clone()) {
            collect_deps_dfs(
                workspace_root,
                &cand,
                opts,
                overrides_by_key,
                overrides_by_name,
                bucket_edges,
                edge_targets,
                stack,
                explored_manifests,
                diags,
            );
        }
    }

    stack.pop();
}

fn topo_sort_packages(
    selected: &BTreeMap<PkgKey, LoadedPkg>,
    adj: &PkgAdjMap,
    diags: &mut Vec<Diagnostic>,
) -> Vec<PkgKey> {
    let mut state: HashMap<PkgKey, u8> = HashMap::new(); // 0=unvisited, 1=visiting, 2=done
    let mut stack: Vec<PkgKey> = Vec::new();
    let mut order: Vec<PkgKey> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        key: &PkgKey,
        selected: &BTreeMap<PkgKey, LoadedPkg>,
        adj: &PkgAdjMap,
        state: &mut HashMap<PkgKey, u8>,
        stack: &mut Vec<PkgKey>,
        order: &mut Vec<PkgKey>,
        diags: &mut Vec<Diagnostic>,
    ) {
        state.insert(key.clone(), 1);
        stack.push(key.clone());
        if let Some(edges) = adj.get(key) {
            for (_, next, _, sp) in edges {
                match state.get(next).copied().unwrap_or(0) {
                    0 => dfs(next, selected, adj, state, stack, order, diags),
                    1 => {
                        let pos = stack.iter().position(|k| k == next).unwrap_or(0);
                        let mut chain: Vec<String> =
                            stack[pos..].iter().map(|(n, _)| n.clone()).collect();
                        chain.push(next.0.clone());
                        let file = selected
                            .get(key)
                            .map_or("", |p| p.manifest_display.as_str());
                        diags.push(
                            Diagnostic::error_key("E_PKG_CYCLE", "E_PKG_CYCLE.msg", file, *sp)
                                .with_arg("cycle", chain.join(" -> ")),
                        );
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(key.clone(), 2);
        order.push(key.clone());
    }

    for key in selected.keys() {
        if state.get(key).copied().unwrap_or(0) == 0 {
            dfs(key, selected, adj, &mut state, &mut stack, &mut order, diags);
        }
    }
    order
}

/// 在 `--frozen` 模式下核验 `Jian.lock` 存在、包集合/版本/依赖关系及内容哈希/Git commit 无漂移。
pub fn verify_lock_structure_and_hashes(graph: &ResolvedGraph) -> Result<(), Vec<Diagnostic>> {
    let lock_display = normalize_display_path(&graph.lock_path);
    if !graph.lock_path.is_file() {
        return Err(vec![Diagnostic::error_key(
            "E_LOCK_OUTDATED",
            "E_LOCK_OUTDATED.msg",
            &lock_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "Jian.lock not found")]);
    }
    let src = fs::read_to_string(&graph.lock_path).map_err(|_| {
        vec![Diagnostic::error_key(
            "E_LOCK_OUTDATED",
            "E_LOCK_OUTDATED.msg",
            &lock_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "failed to read Jian.lock")]
    })?;
    let lock = LockFile::parse(&lock_display, &src)?;

    let mut lock_map: HashMap<(String, CompatBucket), &LockPackage> = HashMap::new();
    for lp in &lock.packages {
        lock_map.insert((lp.name.clone(), lp.bucket), lp);
    }

    let mut diags = Vec::new();
    if lock.packages.len() != graph.packages.len() {
        diags.push(
            Diagnostic::error_key(
                "E_LOCK_OUTDATED",
                "E_LOCK_OUTDATED.msg",
                &lock_display,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", "package set mismatch"),
        );
        return Err(diags);
    }

    for p in &graph.packages {
        let Some(lp) = lock_map.get(&(p.name.clone(), p.bucket)) else {
            diags.push(
                Diagnostic::error_key(
                    "E_LOCK_OUTDATED",
                    "E_LOCK_OUTDATED.msg",
                    &lock_display,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", format!("missing package {}@{}", p.name, p.version)),
            );
            continue;
        };
        if lp.version != p.version {
            diags.push(
                Diagnostic::error_key(
                    "E_LOCK_OUTDATED",
                    "E_LOCK_OUTDATED.msg",
                    &lock_display,
                    Span::new(1, 1, 1),
                )
                .with_arg(
                    "detail",
                    format!("version mismatch for {}: lock {} vs actual {}", p.name, lp.version, p.version),
                ),
            );
            continue;
        }
        let mut actual_deps: Vec<String> = p
            .deps
            .iter()
            .map(|d| {
                let tp = &graph.packages[d.target_pkg_id];
                format!("{}@{}", tp.name, tp.version)
            })
            .collect();
        actual_deps.sort();
        let mut lock_deps = lp.dependencies.clone();
        lock_deps.sort();
        if actual_deps != lock_deps {
            diags.push(
                Diagnostic::error_key(
                    "E_LOCK_OUTDATED",
                    "E_LOCK_OUTDATED.msg",
                    &lock_display,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", format!("dependencies changed for {}", p.name)),
            );
            continue;
        }
        if lp.content_sha256 != p.content_sha256 {
            diags.push(
                Diagnostic::error_key(
                    "E_LOCK_HASH_MISMATCH",
                    "E_LOCK_HASH_MISMATCH.msg",
                    &lock_display,
                    Span::new(1, 1, 1),
                )
                .with_arg("pkg", &p.name),
            );
        }
        if !p.source_desc.starts_with("vendor:") {
            if lp.source != p.source_desc {
                diags.push(
                    Diagnostic::error_key(
                        "E_LOCK_OUTDATED",
                        "E_LOCK_OUTDATED.msg",
                        &lock_display,
                        Span::new(1, 1, 1),
                    )
                    .with_arg(
                        "detail",
                        format!(
                            "source changed for {}: lock '{}' vs actual '{}'",
                            p.name, lp.source, p.source_desc
                        ),
                    ),
                );
                continue;
            }
            if lp.git_commit != p.git_commit {
                diags.push(
                    Diagnostic::error_key(
                        "E_LOCK_HASH_MISMATCH",
                        "E_LOCK_HASH_MISMATCH.msg",
                        &lock_display,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("pkg", &p.name),
                );
            }
        }
    }

    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(())
}

/// 在类型检查与效应汇总完成后，於 `--frozen` 模式下补核 `required_effects` 漂移。
pub fn verify_lock_effects(
    graph: &ResolvedGraph,
    pkg_effects: &HashMap<usize, Vec<String>>,
) -> Result<(), Vec<Diagnostic>> {
    let lock_display = normalize_display_path(&graph.lock_path);
    let src = fs::read_to_string(&graph.lock_path).map_err(|_| {
        vec![Diagnostic::error_key(
            "E_LOCK_OUTDATED",
            "E_LOCK_OUTDATED.msg",
            &lock_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "Jian.lock not found")]
    })?;
    let lock = LockFile::parse(&lock_display, &src)?;
    let mut lock_map: HashMap<(String, CompatBucket), &LockPackage> = HashMap::new();
    for lp in &lock.packages {
        lock_map.insert((lp.name.clone(), lp.bucket), lp);
    }
    let mut diags = Vec::new();
    for p in &graph.packages {
        if let Some(lp) = lock_map.get(&(p.name.clone(), p.bucket)) {
            let mut lock_effs = lp.required_effects.clone();
            lock_effs.sort();
            let mut actual_effs = pkg_effects.get(&p.id).cloned().unwrap_or_default();
            actual_effs.sort();
            if lock_effs != actual_effs {
                diags.push(
                    Diagnostic::error_key(
                        "E_LOCK_HASH_MISMATCH",
                        "E_LOCK_HASH_MISMATCH.msg",
                        &lock_display,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("pkg", &p.name),
                );
            }
        }
    }
    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(())
}

/// 构建确定性 `LockFile` 对象。
pub fn build_lockfile(
    graph: &ResolvedGraph,
    pkg_effects: &HashMap<usize, Vec<String>>,
) -> LockFile {
    let packages = graph
        .packages
        .iter()
        .map(|p| {
            let mut deps: Vec<String> = p
                .deps
                .iter()
                .map(|d| {
                    let tp = &graph.packages[d.target_pkg_id];
                    format!("{}@{}", tp.name, tp.version)
                })
                .collect();
            deps.sort();
            let mut effs = pkg_effects.get(&p.id).cloned().unwrap_or_default();
            effs.sort();
            effs.dedup();
            LockPackage {
                name: p.name.clone(),
                version: p.version,
                bucket: p.bucket,
                source: p.source_desc.clone(),
                git_commit: p.git_commit.clone(),
                content_sha256: p.content_sha256.clone(),
                layer: p.layer,
                required_effects: effs,
                dependencies: deps,
            }
        })
        .collect();
    LockFile {
        lock_version: 1,
        packages,
    }
}

/// 根据 `-p / --package` 或自动探测规则选择 `compile` / `run` 目标 `app` 包。
pub fn select_target_app(
    graph: &ResolvedGraph,
    requested: Option<&str>,
) -> Result<usize, Vec<Diagnostic>> {
    if let Some(req_name) = requested {
        if let Some(&id) = graph
            .workspace_member_ids
            .iter()
            .find(|&&id| graph.packages[id].name == req_name)
        {
            return Ok(id);
        }
        return Err(vec![Diagnostic::error_key(
            "E_WORKSPACE_AMBIGUOUS_TARGET",
            "E_WORKSPACE_AMBIGUOUS_TARGET.msg",
            &graph.root_manifest_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", format!("unknown member '{req_name}'"))]);
    }

    let app_members: Vec<usize> = graph
        .workspace_member_ids
        .iter()
        .copied()
        .filter(|&id| graph.packages[id].kind == PkgKind::App)
        .collect();

    match app_members.len() {
        1 => Ok(app_members[0]),
        0 => Err(vec![Diagnostic::error_key(
            "E_NO_MAIN",
            "E_NO_MAIN.msg",
            &graph.root_manifest_display,
            Span::new(1, 1, 1),
        )
        .with_hint_key("E_NO_MAIN.hint")]),
        _ => {
            let names = app_members
                .iter()
                .map(|&id| graph.packages[id].name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            Err(vec![Diagnostic::error_key(
                "E_WORKSPACE_AMBIGUOUS_TARGET",
                "E_WORKSPACE_AMBIGUOUS_TARGET.msg",
                &graph.root_manifest_display,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", &names)])
        }
    }
}

/// 根据 `-p / --package` 或层属性自动选择热更目标成员（支持 `layer = "hotfix"` 的 `lib` 与 `app`）。
pub fn select_target_hotfix(
    graph: &ResolvedGraph,
    requested: Option<&str>,
) -> Result<usize, Vec<Diagnostic>> {
    if let Some(req_name) = requested {
        if let Some(&id) = graph
            .workspace_member_ids
            .iter()
            .find(|&&id| graph.packages[id].name == req_name)
        {
            return Ok(id);
        }
        return Err(vec![Diagnostic::error_key(
            "E_WORKSPACE_AMBIGUOUS_TARGET",
            "E_WORKSPACE_AMBIGUOUS_TARGET.msg",
            &graph.root_manifest_display,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", format!("unknown member '{req_name}'"))]);
    }

    let hotfix_members: Vec<usize> = graph
        .workspace_member_ids
        .iter()
        .copied()
        .filter(|&id| graph.packages[id].layer == PkgLayer::Hotfix)
        .collect();
    match hotfix_members.len() {
        1 => return Ok(hotfix_members[0]),
        n if n > 1 => {
            let names = hotfix_members
                .iter()
                .map(|&id| graph.packages[id].name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(vec![Diagnostic::error_key(
                "E_WORKSPACE_AMBIGUOUS_TARGET",
                "E_WORKSPACE_AMBIGUOUS_TARGET.msg",
                &graph.root_manifest_display,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", &names)]);
        }
        _ => {}
    }

    let app_members: Vec<usize> = graph
        .workspace_member_ids
        .iter()
        .copied()
        .filter(|&id| graph.packages[id].kind == PkgKind::App)
        .collect();
    if app_members.len() == 1 {
        return Ok(app_members[0]);
    }
    if graph.workspace_member_ids.len() == 1 {
        return Ok(graph.workspace_member_ids[0]);
    }
    let names = graph
        .workspace_member_ids
        .iter()
        .map(|&id| graph.packages[id].name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    Err(vec![Diagnostic::error_key(
        "E_WORKSPACE_AMBIGUOUS_TARGET",
        "E_WORKSPACE_AMBIGUOUS_TARGET.msg",
        &graph.root_manifest_display,
        Span::new(1, 1, 1),
    )
    .with_arg("detail", &names)])
}

/// 渲染 `jian tree [--duplicates]` 输出文本。
pub fn render_tree(graph: &ResolvedGraph, duplicates_only: bool) -> String {
    let mut out = String::new();
    if duplicates_only {
        let mut dup_names: Vec<&String> = graph.has_multi_bucket_names.iter().collect();
        dup_names.sort();
        if dup_names.is_empty() {
            out.push_str("(no duplicate packages)\n");
            return out;
        }
        for name in dup_names {
            let mut ids: Vec<usize> = graph
                .packages
                .iter()
                .filter(|p| &p.name == name)
                .map(|p| p.id)
                .collect();
            ids.sort_by_key(|&id| graph.packages[id].version);
            for id in ids {
                let p = &graph.packages[id];
                out.push_str(&format!("{} v{} (bucket {})\n", p.name, p.version, p.bucket));
                for parent in &graph.packages {
                    if parent.deps.iter().any(|d| d.target_pkg_id == id) {
                        out.push_str(&format!("  <- {} v{}\n", parent.name, parent.version));
                    }
                }
            }
        }
        return out;
    }

    fn print_node(graph: &ResolvedGraph, id: usize, depth: usize, out: &mut String) {
        let p = &graph.packages[id];
        let indent = "  ".repeat(depth);
        out.push_str(&format!(
            "{indent}{} v{} [{}]\n",
            p.name,
            p.version,
            p.layer.as_str()
        ));
        let mut deps = p.deps.clone();
        deps.sort_by(|a, b| a.alias.cmp(&b.alias));
        for d in deps {
            print_node(graph, d.target_pkg_id, depth + 1, out);
        }
    }

    let mut roots = graph.workspace_member_ids.clone();
    roots.sort_by(|&a, &b| graph.packages[a].name.cmp(&graph.packages[b].name));
    for r in roots {
        print_node(graph, r, 0, &mut out);
    }
    out
}

/// 渲染 `jian audit` 输出文本（包层级 + 排序后的规范传递效应清单）。
pub fn render_audit(
    graph: &ResolvedGraph,
    pkg_effects: &HashMap<usize, Vec<String>>,
) -> String {
    let mut pkgs: Vec<&ResolvedPkg> = graph.packages.iter().collect();
    pkgs.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then(a.bucket.cmp(&b.bucket))
            .then(a.version.cmp(&b.version))
    });
    let mut out = String::new();
    for p in pkgs {
        let mut effs = pkg_effects.get(&p.id).cloned().unwrap_or_default();
        effs.sort();
        effs.dedup();
        out.push_str(&format!(
            "{}@{} [layer={}] effects=[{}]\n",
            p.name,
            p.version,
            p.layer.as_str(),
            effs.join(", ")
        ));
    }
    out
}

/// 将外部依赖打包至 `<root>/vendor/<name>-b<bucket>/`（严格拒绝 symlink）。
pub fn vendor_packages(graph: &ResolvedGraph) -> Result<PathBuf, Vec<Diagnostic>> {
    let vendor_root = graph.root_dir.join("vendor");
    let ws_set: BTreeSet<usize> = graph.workspace_member_ids.iter().copied().collect();
    let mut diags = Vec::new();
    if !ensure_not_symlink(
        &vendor_root,
        &graph.root_manifest_display,
        Span::new(1, 1, 1),
        &mut diags,
    ) {
        return Err(diags);
    }
    let _ = fs::create_dir_all(&vendor_root);

    for p in &graph.packages {
        if ws_set.contains(&p.id) {
            continue;
        }
        let dst = vendor_root.join(format!("{}-b{}", p.name, p.bucket.fs_tag()));
        let _ = fs::remove_dir_all(&dst);
        if fs::create_dir_all(&dst).is_err() {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_PATH",
                    "E_MANIFEST_INVALID_PATH.msg",
                    &p.manifest_display,
                    Span::new(1, 1, 1),
                )
                .with_arg("path", normalize_display_path(&dst)),
            );
            continue;
        }
        if !ensure_not_symlink(&p.manifest_path, &p.manifest_display, Span::new(1, 1, 1), &mut diags)
        {
            continue;
        }
        let _ = fs::copy(&p.manifest_path, dst.join("Jian.toml"));
        for m in &p.modules {
            if !ensure_not_symlink(&m.abs_path, &m.display_path, Span::new(1, 1, 1), &mut diags) {
                continue;
            }
            let target_file = dst.join(&m.rel_path);
            if let Some(parent) = target_file.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(&target_file, &m.source);
        }
        for ea in &p.embedded_assets {
            let src_joined = p.root_dir.join(&ea.rel_path);
            if !ensure_not_symlink(&src_joined, &p.manifest_display, Span::new(1, 1, 1), &mut diags)
                || !ensure_not_symlink(
                    &ea.abs_path,
                    &p.manifest_display,
                    Span::new(1, 1, 1),
                    &mut diags,
                )
            {
                continue;
            }
            let target_asset = dst.join(&ea.rel_path);
            if let Some(parent) = target_asset.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::copy(&ea.abs_path, &target_asset);
        }
    }

    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(vendor_root)
}

fn copy_dir_no_symlinks(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let target = dst.join(entry.file_name());
        if meta.is_dir() {
            copy_dir_no_symlinks(&path, &target)?;
        } else if meta.is_file() {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}
