//! 简律 (Jian) 纯声明式 `Jian.toml` 与确定性 `Jian.lock` 解析与校验（零第三方依赖，带精确行列 `Span`）。

use crate::diag::{Diagnostic, Span};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};

/// 严格 SemVer（MAJOR.MINOR.PATCH）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let parts: Vec<&str> = raw.split('.').collect();
        if parts.len() != 3 {
            return None;
        }
        for p in &parts {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            if p.len() > 1 && p.starts_with('0') {
                return None;
            }
        }
        Some(Self {
            major: parts[0].parse().ok()?,
            minor: parts[1].parse().ok()?,
            patch: parts[2].parse().ok()?,
        })
    }

    pub const fn compat_bucket(self) -> CompatBucket {
        if self.major >= 1 {
            CompatBucket::Major(self.major)
        } else {
            CompatBucket::ZeroMinor(self.minor)
        }
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// 兼容版本桶：`major >= 1` 按主版本分桶，`0.y.z` 按 `(0, y)` 分桶防止破坏性 0.x 误合并。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompatBucket {
    ZeroMinor(u64),
    Major(u64),
}

impl CompatBucket {
    pub fn parse(raw: &str) -> Option<Self> {
        if let Some(rest) = raw.strip_prefix("0.") {
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            return Some(Self::ZeroMinor(rest.parse().ok()?));
        }
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let m: u64 = raw.parse().ok()?;
        if m == 0 {
            return None;
        }
        Some(Self::Major(m))
    }

    /// 供 `vendor/<name>-b<tag>/` 与锁文件使用的文件系统安全桶标签。
    pub fn fs_tag(self) -> String {
        match self {
            Self::Major(m) => m.to_string(),
            Self::ZeroMinor(y) => format!("0_{y}"),
        }
    }
}

impl fmt::Display for CompatBucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Major(m) => write!(f, "{m}"),
            Self::ZeroMinor(y) => write!(f, "0.{y}"),
        }
    }
}

/// 依赖版本约束：`^M.m.p`（兼容简写 `M.m.p`）或精确 `=M.m.p`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VersionReq {
    Caret(SemVer),
    Exact(SemVer),
}

impl VersionReq {
    pub fn parse(raw: &str) -> Option<Self> {
        if let Some(rest) = raw.strip_prefix('=') {
            Some(Self::Exact(SemVer::parse(rest)?))
        } else if let Some(rest) = raw.strip_prefix('^') {
            Some(Self::Caret(SemVer::parse(rest)?))
        } else {
            Some(Self::Caret(SemVer::parse(raw)?))
        }
    }

    pub const fn bucket(self) -> CompatBucket {
        match self {
            Self::Caret(v) | Self::Exact(v) => v.compat_bucket(),
        }
    }

    pub const fn min_version(self) -> SemVer {
        match self {
            Self::Caret(v) | Self::Exact(v) => v,
        }
    }

    pub fn matches(self, actual: SemVer) -> bool {
        match self {
            Self::Exact(v) => actual == v,
            Self::Caret(v) => actual.compat_bucket() == v.compat_bucket() && actual >= v,
        }
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Caret(v) => write!(f, "^{v}"),
            Self::Exact(v) => write!(f, "={v}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkgKind {
    App,
    Lib,
}

impl PkgKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::App => "app",
            Self::Lib => "lib",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PkgLayer {
    State,
    Hotfix,
    Mixed,
}

impl PkgLayer {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::State => "state",
            Self::Hotfix => "hotfix",
            Self::Mixed => "mixed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "state" => Some(Self::State),
            "hotfix" => Some(Self::Hotfix),
            "mixed" => Some(Self::Mixed),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepSource {
    Path {
        raw: String,
        span: Span,
    },
    Git {
        url: String,
        url_span: Span,
        tag: Option<(String, Span)>,
        rev: Option<(String, Span)>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepSpec {
    pub name: String,
    pub name_span: Span,
    pub source: DepSource,
    pub version: Option<(VersionReq, Span)>,
    pub allow_effects: Vec<(String, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverrideSpec {
    pub name: String,
    pub name_span: Span,
    pub source: DepSource,
    pub version: Option<(SemVer, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageMeta {
    pub name: String,
    pub name_span: Span,
    pub version: SemVer,
    pub version_span: Span,
    pub kind: PkgKind,
    pub layer: PkgLayer,
    pub entry: Option<(String, Span)>,
    pub deny_duplicate_majors: bool,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceMeta {
    pub members: Vec<(String, Span)>,
    pub deny_duplicate_majors: bool,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub path: PathBuf,
    pub package: Option<PackageMeta>,
    pub workspace: Option<WorkspaceMeta>,
    pub dependencies: Vec<DepSpec>,
    pub overrides: Vec<OverrideSpec>,
}

impl Manifest {
    pub fn deny_duplicate_majors(&self) -> bool {
        self.package
            .as_ref()
            .is_some_and(|p| p.deny_duplicate_majors)
            || self
                .workspace
                .as_ref()
                .is_some_and(|w| w.deny_duplicate_majors)
    }
}

/// 确定性锁文件结构（`Jian.lock`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockFile {
    pub lock_version: u64,
    pub packages: Vec<LockPackage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockPackage {
    pub name: String,
    pub version: SemVer,
    pub bucket: CompatBucket,
    pub source: String,
    pub git_commit: Option<String>,
    pub content_sha256: String,
    pub layer: PkgLayer,
    pub required_effects: Vec<String>,
    pub dependencies: Vec<String>,
}

impl LockFile {
    pub fn render(&self) -> String {
        let mut pkgs = self.packages.clone();
        pkgs.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then(a.bucket.cmp(&b.bucket))
                .then(a.version.cmp(&b.version))
        });

        let mut out = format!("lock_version = {}\n", self.lock_version);
        for p in &pkgs {
            out.push_str("\n[[package]]\n");
            out.push_str(&format!("name = {}\n", toml_quote(&p.name)));
            out.push_str(&format!("version = {}\n", toml_quote(&p.version.to_string())));
            out.push_str(&format!("bucket = {}\n", toml_quote(&p.bucket.to_string())));
            out.push_str(&format!("source = {}\n", toml_quote(&p.source)));
            if let Some(ref c) = p.git_commit {
                out.push_str(&format!("git_commit = {}\n", toml_quote(c)));
            }
            out.push_str(&format!("content_sha256 = {}\n", toml_quote(&p.content_sha256)));
            out.push_str(&format!("layer = {}\n", toml_quote(p.layer.as_str())));
            let mut effs = p.required_effects.clone();
            effs.sort();
            effs.dedup();
            out.push_str(&format!(
                "required_effects = [{}]\n",
                effs.iter()
                    .map(|e| toml_quote(e))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            let mut deps = p.dependencies.clone();
            deps.sort();
            deps.dedup();
            out.push_str(&format!(
                "dependencies = [{}]\n",
                deps.iter()
                    .map(|d| toml_quote(d))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        out
    }

    pub fn parse(file: &str, src: &str) -> Result<Self, Vec<Diagnostic>> {
        let doc = parse_toml_doc(file, src)?;
        let mut diags = Vec::new();
        let lock_version = match doc.root_entries.get("lock_version") {
            Some(TomlVal::Int(v, _)) => *v,
            Some(other) => {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_PARSE",
                        "E_MANIFEST_PARSE.msg",
                        file,
                        other.span(),
                    )
                    .with_arg("detail", "lock_version"),
                );
                1
            }
            None => {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_PARSE",
                        "E_MANIFEST_PARSE.msg",
                        file,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", "missing lock_version"),
                );
                1
            }
        };

        let mut packages = Vec::new();
        for (tbl_name, tbl_span, entries) in &doc.array_tables {
            if tbl_name != "package" {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_UNKNOWN_KEY",
                        "E_MANIFEST_UNKNOWN_KEY.msg",
                        file,
                        *tbl_span,
                    )
                    .with_arg("key", tbl_name),
                );
                continue;
            }
            let Some(name) = get_str(entries, "name") else {
                diags.push(
                    Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, *tbl_span)
                        .with_arg("detail", "package.name"),
                );
                continue;
            };
            let Some((ver_s, ver_sp)) = get_str_spanned(entries, "version") else {
                diags.push(
                    Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, *tbl_span)
                        .with_arg("detail", "package.version"),
                );
                continue;
            };
            let Some(version) = SemVer::parse(&ver_s) else {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_VERSION",
                        "E_MANIFEST_INVALID_VERSION.msg",
                        file,
                        ver_sp,
                    )
                    .with_arg("ver", &ver_s),
                );
                continue;
            };
            let bucket = match get_str_spanned(entries, "bucket") {
                Some((b_s, b_sp)) => match CompatBucket::parse(&b_s) {
                    Some(b) => b,
                    None => {
                        diags.push(
                            Diagnostic::error_key(
                                "E_MANIFEST_INVALID_VERSION",
                                "E_MANIFEST_INVALID_VERSION.msg",
                                file,
                                b_sp,
                            )
                            .with_arg("ver", &b_s),
                        );
                        version.compat_bucket()
                    }
                },
                None => version.compat_bucket(),
            };
            let source = get_str(entries, "source").unwrap_or_default();
            let git_commit = get_str(entries, "git_commit");
            let content_sha256 = get_str(entries, "content_sha256").unwrap_or_default();
            let layer = get_str(entries, "layer")
                .and_then(|s| PkgLayer::parse(&s))
                .unwrap_or(PkgLayer::Mixed);
            let required_effects = get_str_array(file, entries, "required_effects", &mut diags)
                .into_iter()
                .map(|(s, _)| s)
                .collect();
            let dependencies = get_str_array(file, entries, "dependencies", &mut diags)
                .into_iter()
                .map(|(s, _)| s)
                .collect();
            packages.push(LockPackage {
                name,
                version,
                bucket,
                source,
                git_commit,
                content_sha256,
                layer,
                required_effects,
                dependencies,
            });
        }

        if !diags.is_empty() {
            return Err(diags);
        }
        Ok(Self {
            lock_version,
            packages,
        })
    }
}

/// 严禁在 `Jian.toml` 中出现的黑盒构建/安装钩子字段或节名。
const FORBIDDEN_HOOK_KEYS: &[&str] = &[
    "build",
    "build_script",
    "postinstall",
    "preinstall",
    "scripts",
    "hooks",
];

/// 硬保留关键字及保留命名空间（禁止用作包名或模块名）。
pub const RESERVED_MOD_NAMES: &[&str] = &[
    "effect", "fn", "uses", "requires", "ensures", "let", "if", "else", "return", "true", "false",
    "state", "machine", "initial", "terminal", "event", "on", "when", "deny", "struct", "enum",
    "unit", "match", "mut", "for", "in", "break", "continue", "pub", "import", "as", "module",
    "hotfix", "pkg", "std", "self", "super",
];

/// 校验包名或模块段名是否满足 `[a-z][a-z0-9_]*` 且不命中保留字。
pub fn is_valid_jian_ident_segment(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_lowercase() {
        return false;
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return false;
    }
    !RESERVED_MOD_NAMES.contains(&name)
}

/// 校验相对路径是否停留在根目录下（禁绝对路径、盘符前缀与 `..` 逃逸）。
pub fn is_safe_relative_subpath(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return false;
    }
    let p = Path::new(raw);
    if p.is_absolute() {
        return false;
    }
    let mut depth: i32 = 0;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    depth > 0
}

/// 校验 Git URL 白名单（禁止 `-` 参数注入、明文 `http://` 及空白/控制字符）。
pub fn is_valid_git_url(url: &str) -> bool {
    if url.is_empty() || url.starts_with('-') {
        return false;
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    url.starts_with("https://")
        || url.starts_with("ssh://")
        || url.starts_with("file://")
        || url.starts_with("git@")
}

/// 解析 `Jian.toml` 并执行完整静态校验。
pub fn parse_manifest(path: &Path, src: &str) -> Result<Manifest, Vec<Diagnostic>> {
    let file = path.to_string_lossy().replace('\\', "/");
    let doc = parse_toml_doc(&file, src)?;
    let mut diags = Vec::new();

    // 1. 顶层裸键校验（不允许在无节位置放未知键或钩子）
    for (k, v) in &doc.root_entries {
        if FORBIDDEN_HOOK_KEYS.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    &file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        } else {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    &file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        }
    }

    for (tbl_name, tbl_span, _) in &doc.array_tables {
        if FORBIDDEN_HOOK_KEYS.contains(&tbl_name.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    &file,
                    *tbl_span,
                )
                .with_arg("key", tbl_name),
            );
        } else {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    &file,
                    *tbl_span,
                )
                .with_arg("key", tbl_name),
            );
        }
    }

    let mut package: Option<PackageMeta> = None;
    let mut workspace: Option<WorkspaceMeta> = None;
    let mut dependencies: Vec<DepSpec> = Vec::new();
    let mut overrides: Vec<OverrideSpec> = Vec::new();
    let mut seen_dep_names: HashSet<String> = HashSet::new();
    let mut seen_override_names: HashSet<String> = HashSet::new();

    for (sec_name, (sec_span, entries)) in &doc.tables {
        if FORBIDDEN_HOOK_KEYS.contains(&sec_name.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    &file,
                    *sec_span,
                )
                .with_arg("key", sec_name),
            );
            continue;
        }
        if sec_name == "package" {
            package = parse_package_section(&file, *sec_span, entries, &mut diags);
        } else if sec_name == "workspace" {
            workspace = parse_workspace_section(&file, *sec_span, entries, &mut diags);
        } else if sec_name == "dependencies" {
            for (dep_name, val) in entries {
                if FORBIDDEN_HOOK_KEYS.contains(&dep_name.as_str()) {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_FORBIDDEN_HOOK",
                            "E_MANIFEST_FORBIDDEN_HOOK.msg",
                            &file,
                            val.span(),
                        )
                        .with_arg("key", dep_name),
                    );
                    continue;
                }
                if !seen_dep_names.insert(dep_name.clone()) {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_INVALID_DEP",
                            "E_MANIFEST_INVALID_DEP.msg",
                            &file,
                            val.span(),
                        )
                        .with_arg("dep", dep_name),
                    );
                    continue;
                }
                match val {
                    TomlVal::InlineTable(map, sp) => {
                        if let Some(d) = parse_dep_table(&file, dep_name, *sp, map, &mut diags) {
                            dependencies.push(d);
                        }
                    }
                    _ => {
                        diags.push(
                            Diagnostic::error_key(
                                "E_MANIFEST_INVALID_DEP",
                                "E_MANIFEST_INVALID_DEP.msg",
                                &file,
                                val.span(),
                            )
                            .with_arg("dep", dep_name),
                        );
                    }
                }
            }
        } else if let Some(dep_name) = sec_name.strip_prefix("dependencies.") {
            if dep_name.is_empty() || dep_name.contains('.') {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_UNKNOWN_KEY",
                        "E_MANIFEST_UNKNOWN_KEY.msg",
                        &file,
                        *sec_span,
                    )
                    .with_arg("key", sec_name),
                );
                continue;
            }
            if !seen_dep_names.insert(dep_name.to_string()) {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_DEP",
                        "E_MANIFEST_INVALID_DEP.msg",
                        &file,
                        *sec_span,
                    )
                    .with_arg("dep", dep_name),
                );
                continue;
            }
            if let Some(d) = parse_dep_table(&file, dep_name, *sec_span, entries, &mut diags) {
                dependencies.push(d);
            }
        } else if sec_name == "override" {
            for (ov_name, val) in entries {
                if !seen_override_names.insert(ov_name.clone()) {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_INVALID_DEP",
                            "E_MANIFEST_INVALID_DEP.msg",
                            &file,
                            val.span(),
                        )
                        .with_arg("dep", ov_name),
                    );
                    continue;
                }
                match val {
                    TomlVal::InlineTable(map, sp) => {
                        if let Some(ov) = parse_override_table(&file, ov_name, *sp, map, &mut diags) {
                            overrides.push(ov);
                        }
                    }
                    _ => {
                        diags.push(
                            Diagnostic::error_key(
                                "E_MANIFEST_INVALID_DEP",
                                "E_MANIFEST_INVALID_DEP.msg",
                                &file,
                                val.span(),
                            )
                            .with_arg("dep", ov_name),
                        );
                    }
                }
            }
        } else if let Some(ov_name) = sec_name.strip_prefix("override.") {
            if ov_name.is_empty() || ov_name.contains('.') {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_UNKNOWN_KEY",
                        "E_MANIFEST_UNKNOWN_KEY.msg",
                        &file,
                        *sec_span,
                    )
                    .with_arg("key", sec_name),
                );
                continue;
            }
            if !seen_override_names.insert(ov_name.to_string()) {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_DEP",
                        "E_MANIFEST_INVALID_DEP.msg",
                        &file,
                        *sec_span,
                    )
                    .with_arg("dep", ov_name),
                );
                continue;
            }
            if let Some(ov) = parse_override_table(&file, ov_name, *sec_span, entries, &mut diags) {
                overrides.push(ov);
            }
        } else {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    &file,
                    *sec_span,
                )
                .with_arg("key", sec_name),
            );
        }
    }

    if package.is_none() && workspace.is_none() && diags.is_empty() {
        diags.push(
            Diagnostic::error_key(
                "E_MANIFEST_PARSE",
                "E_MANIFEST_PARSE.msg",
                &file,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", "missing [package] or [workspace]"),
        );
    }

    if !diags.is_empty() {
        return Err(diags);
    }
    Ok(Manifest {
        path: path.to_path_buf(),
        package,
        workspace,
        dependencies,
        overrides,
    })
}

fn parse_package_section(
    file: &str,
    sec_span: Span,
    entries: &BTreeMap<String, TomlVal>,
    diags: &mut Vec<Diagnostic>,
) -> Option<PackageMeta> {
    const ALLOWED: &[&str] = &[
        "name",
        "version",
        "kind",
        "layer",
        "entry",
        "deny_duplicate_majors",
    ];
    for (k, v) in entries {
        if FORBIDDEN_HOOK_KEYS.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        } else if !ALLOWED.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        }
    }

    let (name, name_span) = match get_str_spanned(entries, "name") {
        Some((n, sp)) => {
            if !is_valid_jian_ident_segment(&n) {
                diags.push(
                    Diagnostic::error_key("E_MOD_INVALID_NAME", "E_MOD_INVALID_NAME.msg", file, sp)
                        .with_arg("name", &n),
                );
            }
            (n, sp)
        }
        None => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, sec_span)
                    .with_arg("detail", "package.name"),
            );
            return None;
        }
    };

    let (version, version_span) = match get_str_spanned(entries, "version") {
        Some((vs, sp)) => match SemVer::parse(&vs) {
            Some(v) => (v, sp),
            None => {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_VERSION",
                        "E_MANIFEST_INVALID_VERSION.msg",
                        file,
                        sp,
                    )
                    .with_arg("ver", &vs),
                );
                return None;
            }
        },
        None => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, sec_span)
                    .with_arg("detail", "package.version"),
            );
            return None;
        }
    };

    let kind = match entries.get("kind") {
        None => PkgKind::App,
        Some(TomlVal::Str(s, _)) if s == "app" => PkgKind::App,
        Some(TomlVal::Str(s, _)) if s == "lib" => PkgKind::Lib,
        Some(other) => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, other.span())
                    .with_arg("detail", "package.kind (expected app | lib)"),
            );
            PkgKind::App
        }
    };

    let layer = match entries.get("layer") {
        None => PkgLayer::Mixed,
        Some(TomlVal::Str(s, sp)) => match PkgLayer::parse(s) {
            Some(l) => l,
            None => {
                diags.push(
                    Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, *sp)
                        .with_arg("detail", "package.layer (expected state | hotfix | mixed)"),
                );
                PkgLayer::Mixed
            }
        },
        Some(other) => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, other.span())
                    .with_arg("detail", "package.layer"),
            );
            PkgLayer::Mixed
        }
    };

    let entry = match entries.get("entry") {
        None => None,
        Some(TomlVal::Str(s, sp)) => {
            let norm = s.replace('\\', "/");
            if !is_safe_relative_subpath(&norm)
                || !norm.starts_with("src/")
                || !norm.ends_with(".jian")
            {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_PATH",
                        "E_MANIFEST_INVALID_PATH.msg",
                        file,
                        *sp,
                    )
                    .with_arg("path", s),
                );
            }
            Some((norm, *sp))
        }
        Some(other) => {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_PATH",
                    "E_MANIFEST_INVALID_PATH.msg",
                    file,
                    other.span(),
                )
                .with_arg("path", "entry"),
            );
            None
        }
    };

    let deny_duplicate_majors = match entries.get("deny_duplicate_majors") {
        None => false,
        Some(TomlVal::Bool(b, _)) => *b,
        Some(other) => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, other.span())
                    .with_arg("detail", "package.deny_duplicate_majors"),
            );
            false
        }
    };

    Some(PackageMeta {
        name,
        name_span,
        version,
        version_span,
        kind,
        layer,
        entry,
        deny_duplicate_majors,
        span: sec_span,
    })
}

fn parse_workspace_section(
    file: &str,
    sec_span: Span,
    entries: &BTreeMap<String, TomlVal>,
    diags: &mut Vec<Diagnostic>,
) -> Option<WorkspaceMeta> {
    const ALLOWED: &[&str] = &["members", "deny_duplicate_majors"];
    for (k, v) in entries {
        if FORBIDDEN_HOOK_KEYS.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        } else if !ALLOWED.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        }
    }

    let members = get_str_array(file, entries, "members", diags);
    for (m, sp) in &members {
        let norm = m.replace('\\', "/");
        if !is_safe_relative_subpath(&norm) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_PATH",
                    "E_MANIFEST_INVALID_PATH.msg",
                    file,
                    *sp,
                )
                .with_arg("path", m),
            );
        }
    }

    let deny_duplicate_majors = match entries.get("deny_duplicate_majors") {
        None => false,
        Some(TomlVal::Bool(b, _)) => *b,
        Some(other) => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, other.span())
                    .with_arg("detail", "workspace.deny_duplicate_majors"),
            );
            false
        }
    };

    Some(WorkspaceMeta {
        members,
        deny_duplicate_majors,
        span: sec_span,
    })
}

fn parse_dep_table(
    file: &str,
    dep_name: &str,
    span: Span,
    entries: &BTreeMap<String, TomlVal>,
    diags: &mut Vec<Diagnostic>,
) -> Option<DepSpec> {
    const ALLOWED: &[&str] = &["path", "git", "tag", "rev", "version", "allow_effects"];
    if !is_valid_jian_ident_segment(dep_name) {
        diags.push(
            Diagnostic::error_key("E_MOD_INVALID_NAME", "E_MOD_INVALID_NAME.msg", file, span)
                .with_arg("name", dep_name),
        );
    }
    for (k, v) in entries {
        if FORBIDDEN_HOOK_KEYS.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        } else if !ALLOWED.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        }
    }

    let source = parse_dep_source(file, dep_name, span, entries, diags)?;
    let version = match entries.get("version") {
        None => None,
        Some(TomlVal::Str(vs, sp)) => match VersionReq::parse(vs) {
            Some(req) => Some((req, *sp)),
            None => {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_VERSION",
                        "E_MANIFEST_INVALID_VERSION.msg",
                        file,
                        *sp,
                    )
                    .with_arg("ver", vs),
                );
                None
            }
        },
        Some(other) => {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_VERSION",
                    "E_MANIFEST_INVALID_VERSION.msg",
                    file,
                    other.span(),
                )
                .with_arg("ver", "version"),
            );
            None
        }
    };
    let allow_effects = get_str_array(file, entries, "allow_effects", diags);

    Some(DepSpec {
        name: dep_name.to_string(),
        name_span: span,
        source,
        version,
        allow_effects,
        span,
    })
}

fn parse_override_table(
    file: &str,
    ov_name: &str,
    span: Span,
    entries: &BTreeMap<String, TomlVal>,
    diags: &mut Vec<Diagnostic>,
) -> Option<OverrideSpec> {
    const ALLOWED: &[&str] = &["path", "git", "tag", "rev", "version"];
    for (k, v) in entries {
        if FORBIDDEN_HOOK_KEYS.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_FORBIDDEN_HOOK",
                    "E_MANIFEST_FORBIDDEN_HOOK.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        } else if !ALLOWED.contains(&k.as_str()) {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_UNKNOWN_KEY",
                    "E_MANIFEST_UNKNOWN_KEY.msg",
                    file,
                    v.span(),
                )
                .with_arg("key", k),
            );
        }
    }
    let source = parse_dep_source(file, ov_name, span, entries, diags)?;
    let version = match entries.get("version") {
        None => None,
        Some(TomlVal::Str(vs, sp)) => match SemVer::parse(vs) {
            Some(v) => Some((v, *sp)),
            None => {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_VERSION",
                        "E_MANIFEST_INVALID_VERSION.msg",
                        file,
                        *sp,
                    )
                    .with_arg("ver", vs),
                );
                None
            }
        },
        Some(other) => {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_VERSION",
                    "E_MANIFEST_INVALID_VERSION.msg",
                    file,
                    other.span(),
                )
                .with_arg("ver", "version"),
            );
            None
        }
    };
    Some(OverrideSpec {
        name: ov_name.to_string(),
        name_span: span,
        source,
        version,
        span,
    })
}

fn parse_dep_source(
    file: &str,
    dep_name: &str,
    span: Span,
    entries: &BTreeMap<String, TomlVal>,
    diags: &mut Vec<Diagnostic>,
) -> Option<DepSource> {
    let path_v = get_str_spanned(entries, "path");
    let git_v = get_str_spanned(entries, "git");
    match (path_v, git_v) {
        (Some((raw, sp)), None) => {
            if raw.is_empty() || raw.contains('\0') {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_PATH",
                        "E_MANIFEST_INVALID_PATH.msg",
                        file,
                        sp,
                    )
                    .with_arg("path", &raw),
                );
                return None;
            }
            if entries.contains_key("tag") || entries.contains_key("rev") {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_DEP",
                        "E_MANIFEST_INVALID_DEP.msg",
                        file,
                        span,
                    )
                    .with_arg("dep", dep_name),
                );
                return None;
            }
            Some(DepSource::Path { raw, span: sp })
        }
        (None, Some((url, url_span))) => {
            if !is_valid_git_url(&url) {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_GIT_URL",
                        "E_MANIFEST_INVALID_GIT_URL.msg",
                        file,
                        url_span,
                    )
                    .with_arg("url", &url),
                );
                return None;
            }
            let tag = get_str_spanned(entries, "tag");
            let rev = get_str_spanned(entries, "rev");
            if tag.is_none() && rev.is_none() {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_GIT_UNPINNED",
                        "E_MANIFEST_GIT_UNPINNED.msg",
                        file,
                        url_span,
                    )
                    .with_arg("dep", dep_name),
                );
                return None;
            }
            if tag.is_some() && rev.is_some() {
                diags.push(
                    Diagnostic::error_key(
                        "E_MANIFEST_INVALID_DEP",
                        "E_MANIFEST_INVALID_DEP.msg",
                        file,
                        span,
                    )
                    .with_arg("dep", dep_name),
                );
                return None;
            }
            if let Some((ref t, sp)) = tag {
                if t.is_empty() || t.starts_with('-') || t.chars().any(char::is_whitespace) {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_INVALID_GIT_URL",
                            "E_MANIFEST_INVALID_GIT_URL.msg",
                            file,
                            sp,
                        )
                        .with_arg("url", t),
                    );
                    return None;
                }
            }
            if let Some((ref r, sp)) = rev {
                if r.is_empty() || r.starts_with('-') || r.chars().any(char::is_whitespace) {
                    diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_INVALID_GIT_URL",
                            "E_MANIFEST_INVALID_GIT_URL.msg",
                            file,
                            sp,
                        )
                        .with_arg("url", r),
                    );
                    return None;
                }
            }
            Some(DepSource::Git {
                url,
                url_span,
                tag,
                rev,
            })
        }
        _ => {
            diags.push(
                Diagnostic::error_key(
                    "E_MANIFEST_INVALID_DEP",
                    "E_MANIFEST_INVALID_DEP.msg",
                    file,
                    span,
                )
                .with_arg("dep", dep_name),
            );
            None
        }
    }
}

fn get_str(entries: &BTreeMap<String, TomlVal>, key: &str) -> Option<String> {
    match entries.get(key) {
        Some(TomlVal::Str(s, _)) => Some(s.clone()),
        _ => None,
    }
}

fn get_str_spanned(entries: &BTreeMap<String, TomlVal>, key: &str) -> Option<(String, Span)> {
    match entries.get(key) {
        Some(TomlVal::Str(s, sp)) => Some((s.clone(), *sp)),
        _ => None,
    }
}

fn get_str_array(
    file: &str,
    entries: &BTreeMap<String, TomlVal>,
    key: &str,
    diags: &mut Vec<Diagnostic>,
) -> Vec<(String, Span)> {
    let Some(v) = entries.get(key) else {
        return Vec::new();
    };
    match v {
        TomlVal::Array(items, _) => {
            let mut out = Vec::new();
            for item in items {
                match item {
                    TomlVal::Str(s, sp) => out.push((s.clone(), *sp)),
                    other => diags.push(
                        Diagnostic::error_key(
                            "E_MANIFEST_PARSE",
                            "E_MANIFEST_PARSE.msg",
                            file,
                            other.span(),
                        )
                        .with_arg("detail", key),
                    ),
                }
            }
            out
        }
        other => {
            diags.push(
                Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", file, other.span())
                    .with_arg("detail", key),
            );
            Vec::new()
        }
    }
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ======================= 零外部依赖 Spanned TOML 子集解析器 =======================

#[derive(Clone, Debug)]
enum TomlVal {
    Str(String, Span),
    Bool(bool, Span),
    Int(u64, Span),
    Array(Vec<TomlVal>, Span),
    InlineTable(BTreeMap<String, TomlVal>, Span),
}

impl TomlVal {
    fn span(&self) -> Span {
        match self {
            Self::Str(_, s)
            | Self::Bool(_, s)
            | Self::Int(_, s)
            | Self::Array(_, s)
            | Self::InlineTable(_, s) => *s,
        }
    }
}

struct TomlDoc {
    root_entries: BTreeMap<String, TomlVal>,
    tables: BTreeMap<String, (Span, BTreeMap<String, TomlVal>)>,
    array_tables: Vec<(String, Span, BTreeMap<String, TomlVal>)>,
}

struct TomlParser<'a> {
    file: &'a str,
    chars: Vec<char>,
    pos: usize,
    line: usize,
    col: usize,
    diags: Vec<Diagnostic>,
}

impl<'a> TomlParser<'a> {
    fn new(file: &'a str, src: &str) -> Self {
        Self {
            file,
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            diags: Vec::new(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_hws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\r')) {
            self.bump();
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while matches!(self.peek(), Some(' ' | '\t' | '\r' | '\n')) {
                self.bump();
            }
            if self.peek() == Some('#') {
                while let Some(c) = self.bump() {
                    if c == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn skip_to_eol(&mut self) {
        while let Some(c) = self.bump() {
            if c == '\n' {
                break;
            }
        }
    }

    fn err(&mut self, detail: &str, span: Span) {
        self.diags.push(
            Diagnostic::error_key("E_MANIFEST_PARSE", "E_MANIFEST_PARSE.msg", self.file, span)
                .with_arg("detail", detail),
        );
    }

    fn parse_bare_key(&mut self) -> Option<(String, Span)> {
        let start_line = self.line;
        let start_col = self.col;
        let mut s = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                s.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if s.is_empty() {
            return None;
        }
        Some((s, Span::new(start_line, start_col, self.col)))
    }

    fn parse_key_segment(&mut self) -> Option<(String, Span)> {
        if self.peek() == Some('"') {
            self.parse_string()
        } else {
            self.parse_bare_key()
        }
    }

    fn parse_string(&mut self) -> Option<(String, Span)> {
        let start_line = self.line;
        let start_col = self.col;
        if self.bump() != Some('"') {
            return None;
        }
        let mut out = String::new();
        while let Some(c) = self.bump() {
            match c {
                '"' => {
                    return Some((out, Span::new(start_line, start_col, self.col)));
                }
                '\\' => match self.bump() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    _ => {
                        self.err("invalid string escape", Span::new(self.line, self.col, self.col + 1));
                        return None;
                    }
                },
                '\n' => {
                    self.err("unterminated string", Span::new(start_line, start_col, self.col));
                    return None;
                }
                other => out.push(other),
            }
        }
        self.err("unterminated string", Span::new(start_line, start_col, self.col));
        None
    }

    fn parse_value(&mut self) -> Option<TomlVal> {
        self.skip_hws();
        let start_line = self.line;
        let start_col = self.col;
        match self.peek()? {
            '"' => {
                let (s, sp) = self.parse_string()?;
                Some(TomlVal::Str(s, sp))
            }
            '[' => self.parse_array(),
            '{' => self.parse_inline_table(),
            c if c.is_ascii_digit() => {
                let mut raw = String::new();
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_digit() || ch == '_' {
                        if ch != '_' {
                            raw.push(ch);
                        }
                        self.bump();
                    } else {
                        break;
                    }
                }
                match raw.parse::<u64>() {
                    Ok(v) => Some(TomlVal::Int(v, Span::new(start_line, start_col, self.col))),
                    Err(_) => {
                        self.err("invalid integer", Span::new(start_line, start_col, self.col));
                        None
                    }
                }
            }
            _ => {
                let (word, sp) = self.parse_bare_key()?;
                match word.as_str() {
                    "true" => Some(TomlVal::Bool(true, sp)),
                    "false" => Some(TomlVal::Bool(false, sp)),
                    _ => {
                        self.err("unexpected value", sp);
                        None
                    }
                }
            }
        }
    }

    fn parse_array(&mut self) -> Option<TomlVal> {
        let start_line = self.line;
        let start_col = self.col;
        self.bump(); // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(']') {
                self.bump();
                return Some(TomlVal::Array(
                    items,
                    Span::new(start_line, start_col, self.col),
                ));
            }
            let v = self.parse_value()?;
            items.push(v);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    return Some(TomlVal::Array(
                        items,
                        Span::new(start_line, start_col, self.col),
                    ));
                }
                _ => {
                    self.err("expected ',' or ']'", Span::new(self.line, self.col, self.col + 1));
                    return None;
                }
            }
        }
    }

    fn parse_inline_table(&mut self) -> Option<TomlVal> {
        let start_line = self.line;
        let start_col = self.col;
        self.bump(); // '{'
        let mut map = BTreeMap::new();
        loop {
            self.skip_hws();
            if self.peek() == Some('}') {
                self.bump();
                return Some(TomlVal::InlineTable(
                    map,
                    Span::new(start_line, start_col, self.col),
                ));
            }
            let Some((k, ksp)) = self.parse_key_segment() else {
                self.err("expected key in inline table", Span::new(self.line, self.col, self.col + 1));
                return None;
            };
            self.skip_hws();
            if self.bump() != Some('=') {
                self.err("expected '=' in inline table", ksp);
                return None;
            }
            let val = self.parse_value()?;
            if map.insert(k, val).is_some() {
                self.err("duplicate key in inline table", ksp);
            }
            self.skip_hws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('}') => {
                    self.bump();
                    return Some(TomlVal::InlineTable(
                        map,
                        Span::new(start_line, start_col, self.col),
                    ));
                }
                _ => {
                    self.err("expected ',' or '}'", Span::new(self.line, self.col, self.col + 1));
                    return None;
                }
            }
        }
    }

    fn parse_section_header(&mut self) -> Option<(String, bool, Span)> {
        let start_line = self.line;
        let start_col = self.col;
        self.bump(); // '['
        let is_array = if self.peek() == Some('[') {
            self.bump();
            true
        } else {
            false
        };
        self.skip_hws();
        let mut segs = Vec::new();
        let Some((first, _)) = self.parse_key_segment() else {
            self.err("expected table name", Span::new(start_line, start_col, self.col + 1));
            self.skip_to_eol();
            return None;
        };
        segs.push(first);
        loop {
            self.skip_hws();
            if self.peek() == Some('.') {
                self.bump();
                self.skip_hws();
                let Some((next, _)) = self.parse_key_segment() else {
                    self.err("expected subtable name", Span::new(self.line, self.col, self.col + 1));
                    self.skip_to_eol();
                    return None;
                };
                segs.push(next);
            } else {
                break;
            }
        }
        self.skip_hws();
        let closed = if is_array {
            self.peek() == Some(']') && self.peek_at(1) == Some(']') && {
                self.bump();
                self.bump();
                true
            }
        } else {
            self.peek() == Some(']') && {
                self.bump();
                true
            }
        };
        if !closed {
            self.err("unclosed table header", Span::new(start_line, start_col, self.col + 1));
            self.skip_to_eol();
            return None;
        }
        let sp = Span::new(start_line, start_col, self.col);
        self.skip_hws();
        if matches!(self.peek(), Some('#')) {
            self.skip_to_eol();
        } else if matches!(self.peek(), Some('\n') | None) {
            self.bump();
        } else {
            self.err("unexpected trailing tokens after table header", sp);
            self.skip_to_eol();
        }
        Some((segs.join("."), is_array, sp))
    }
}

enum CurTarget {
    Root,
    Table(String),
    ArrayTable(usize),
}

fn parse_toml_doc(file: &str, src: &str) -> Result<TomlDoc, Vec<Diagnostic>> {
    let mut p = TomlParser::new(file, src);
    let mut doc = TomlDoc {
        root_entries: BTreeMap::new(),
        tables: BTreeMap::new(),
        array_tables: Vec::new(),
    };
    let mut target = CurTarget::Root;

    loop {
        p.skip_ws_and_comments();
        let Some(ch) = p.peek() else {
            break;
        };
        if ch == '[' {
            if let Some((name, is_arr, sp)) = p.parse_section_header() {
                if is_arr {
                    let idx = doc.array_tables.len();
                    doc.array_tables.push((name, sp, BTreeMap::new()));
                    target = CurTarget::ArrayTable(idx);
                } else {
                    if doc.tables.contains_key(&name) {
                        p.err("duplicate table", sp);
                    } else {
                        doc.tables.insert(name.clone(), (sp, BTreeMap::new()));
                    }
                    target = CurTarget::Table(name);
                }
            }
            continue;
        }

        let Some((key, ksp)) = p.parse_key_segment() else {
            p.err("expected key", Span::new(p.line, p.col, p.col + 1));
            p.skip_to_eol();
            continue;
        };
        p.skip_hws();
        if p.bump() != Some('=') {
            p.err("expected '='", ksp);
            p.skip_to_eol();
            continue;
        }
        let Some(val) = p.parse_value() else {
            p.skip_to_eol();
            continue;
        };
        p.skip_hws();
        if p.peek() == Some('#') {
            p.skip_to_eol();
        } else if matches!(p.peek(), Some('\n') | None) {
            p.bump();
        } else {
            p.err("unexpected trailing token on line", Span::new(p.line, p.col, p.col + 1));
            p.skip_to_eol();
        }

        let map = match &target {
            CurTarget::Root => &mut doc.root_entries,
            CurTarget::Table(t) => &mut doc.tables.get_mut(t).expect("table exists").1,
            CurTarget::ArrayTable(idx) => &mut doc.array_tables[*idx].2,
        };
        if map.insert(key, val).is_some() {
            p.err("duplicate key", ksp);
        }
    }

    if !p.diags.is_empty() {
        return Err(p.diags);
    }
    Ok(doc)
}
