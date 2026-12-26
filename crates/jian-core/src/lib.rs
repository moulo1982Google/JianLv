#![forbid(unsafe_code)]

pub use jian_vm::{abi, diag, exe_pack, i18n, jbc, jbc_verify, jit_hook, sha256, vm};

pub mod ast;
pub mod cache;
pub mod checker;
mod checker_move;
pub mod checker_pat;
pub mod checker_scope;
pub mod checker_trait;
pub mod codegen;
pub mod const_eval;
pub mod embed;
pub mod exe_builder;
pub mod fmt;
pub mod layout_build;
pub mod lexer;
pub mod manifest;
pub mod mir;
mod mir_iter;
pub mod parser;
pub mod pkg;
pub mod project_check;
pub mod std_host;
pub mod std_hot;
pub mod types;

/// 统一布局模块门面：合并 `jian-vm` 纯运行期布局校核与 `jian-core` 编译器 `LayoutBuilder`。
pub mod layout {
    pub use crate::layout_build::*;
    pub use jian_vm::layout::*;
}

use diag::{Diagnostic, Severity, Span};
use pkg::{ResolveOptions, ResolvedGraph};
use project_check::ProjectCheckOutput;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct CheckOutput {
    pub program: Option<ast::Program>,
    pub diagnostics: Vec<Diagnostic>,
}

impl CheckOutput {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }
}

pub fn check_source(file: &str, src: &str) -> CheckOutput {
    let (out, _) = check_source_with_info(file, src);
    out
}

/// 检查单文件源码并显式指定 `embed_*` 资产沙盒基目录（`None` 表示内存无盘文档，禁止嵌入文件）。
pub fn check_source_with_base_dir(
    file: &str,
    src: &str,
    base_dir: Option<&Path>,
) -> CheckOutput {
    let (out, _) = check_source_with_info_and_base_dir(file, src, base_dir);
    out
}

/// 容错解析：即便存在未完结语句（如编辑器刚输入 `Enum::`）仍返回已恢复的顶层声明树，专供 LSP 使用。
pub fn parse_source_lossy(file: &str, src: &str) -> ast::Program {
    let (tokens, _) = lexer::tokenize_lossy(file, src);
    let (prog, _) = parser::parse_lossy(file, &tokens);
    prog
}

pub fn check_source_with_info(file: &str, src: &str) -> (CheckOutput, Option<types::TypeInfo>) {
    let base_dir = embed::infer_single_file_base_dir(file);
    check_source_with_info_and_base_dir(file, src, base_dir.as_deref())
}

pub fn check_source_with_info_and_base_dir(
    file: &str,
    src: &str,
    base_dir: Option<&Path>,
) -> (CheckOutput, Option<types::TypeInfo>) {
    let tokens = match lexer::tokenize(file, src) {
        Ok(t) => t,
        Err(diagnostics) => {
            return (
                CheckOutput {
                    program: None,
                    diagnostics,
                },
                None,
            );
        }
    };
    let prog = match parser::parse(file, &tokens) {
        Ok(p) => p,
        Err(diagnostics) => {
            return (
                CheckOutput {
                    program: None,
                    diagnostics,
                },
                None,
            );
        }
    };
    let (diagnostics, info) = checker::check_program_with_info_and_base_dir(file, &prog, base_dir);
    (
        CheckOutput {
            program: Some(prog),
            diagnostics,
        },
        Some(info),
    )
}

pub fn compile_to_rust(file: &str, src: &str) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let (out, info) = check_source_with_info(file, src);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
    let info = info.expect("type info must exist when no errors");
    let unsupported = codegen::check_rust_backend_supported(file, &prog, &info);
    if !unsupported.is_empty() {
        return Err(unsupported);
    }
    let rust_code = codegen::generate_rust(&prog, &info);
    Ok((rust_code, out.diagnostics))
}

pub fn compile_to_rust_bin(
    file: &str,
    src: &str,
) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let (out, info) = check_source_with_info(file, src);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
    let info = info.expect("type info must exist when no errors");
    let unsupported = codegen::check_rust_backend_supported(file, &prog, &info);
    if !unsupported.is_empty() {
        return Err(unsupported);
    }
    let main_fn = prog.items.iter().find_map(|item| match item {
        ast::Item::Fn(f) if f.name == "main" => Some(f),
        _ => None,
    });
    let Some(main_fn) = main_fn else {
        return Err(vec![Diagnostic::error_key(
            "E_NO_MAIN",
            "E_NO_MAIN.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_hint_key("E_NO_MAIN.hint")]);
    };
    let main_ret_ok = info
        .fn_sigs
        .get("main")
        .is_some_and(|(params, ret_ty, _)| params.is_empty() && *ret_ty == types::Ty::i64());
    if !main_ret_ok {
        return Err(vec![Diagnostic::error_key(
            "E_INVALID_MAIN",
            "E_INVALID_MAIN.msg",
            file,
            main_fn.span,
        )]);
    }
    let mut call_args = Vec::new();
    for (eff_path, esp) in &main_fn.effects {
        let raw = eff_path.join("::");
        if raw == "Console" {
            call_args.push("&__JianStdConsole");
        } else {
            return Err(vec![Diagnostic::error_key(
                "E_UNSUPPORTED_MAIN_EFFECT",
                "E_UNSUPPORTED_MAIN_EFFECT.msg",
                file,
                *esp,
            )
            .with_arg("effect", &raw)]);
        }
    }

    let mut rust_code = codegen::generate_rust(&prog, &info);
    append_bin_main_harness(&mut rust_code, &call_args);
    Ok((rust_code, out.diagnostics))
}

/// 检查多文件包或工作区（接受工程目录或 `Jian.toml` 路径）。
pub fn check_project(
    input: &Path,
    opts: &ResolveOptions,
) -> Result<ProjectCheckOutput, Vec<Diagnostic>> {
    let manifest_path = pkg::resolve_manifest_path(input).ok_or_else(|| {
        let disp = pkg::normalize_display_path(input);
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("path", &disp)]
    })?;
    let graph = pkg::resolve_package_graph(&manifest_path, opts)?;
    Ok(project_check::check_project_graph(graph, opts))
}

/// 仅解析包图并返回结构（供 `jian tree` / `jian vendor` 复用）。
pub fn resolve_project_graph(
    input: &Path,
    opts: &ResolveOptions,
) -> Result<ResolvedGraph, Vec<Diagnostic>> {
    let manifest_path = pkg::resolve_manifest_path(input).ok_or_else(|| {
        let disp = pkg::normalize_display_path(input);
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("path", &disp)]
    })?;
    pkg::resolve_package_graph(&manifest_path, opts)
}

/// 将多文件包 / 工作区编译为完整安全 Rust 源码。
pub fn compile_project_to_rust(
    input: &Path,
    opts: &ResolveOptions,
) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let out = check_project(input, opts)?;
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    // 虚拟工作区、显式 `-p` 或含 `app` 包时统一经 `select_target_app` 裁决目标入口（单 `lib` 包无 `-p` 时编译库本身）
    let app_count = out
        .graph
        .workspace_member_ids
        .iter()
        .filter(|&&id| out.graph.packages[id].kind == manifest::PkgKind::App)
        .count();
    let entry_main_key = if out.graph.is_virtual_workspace
        || opts.target_package.is_some()
        || app_count >= 1
    {
        let app_id = pkg::select_target_app(&out.graph, opts.target_package.as_deref())?;
        out.modules
            .iter()
            .find(|m| m.pkg_id == app_id && m.is_entry_main)
            .map(|m| format!("{}main", m.key_prefix))
    } else {
        None
    };

    let unsupported = codegen::check_project_rust_backend_supported(&out.modules, &out.info);
    if !unsupported.is_empty() {
        return Err(unsupported);
    }
    let rust_code = codegen::generate_project_rust(&out.modules, &out.info, entry_main_key.as_deref());
    Ok((rust_code, out.diagnostics))
}

/// 将多文件包 / 工作区编译为可执行 Rust 源码（含唯一目标 `app` 的 `fn main()` 装配）。
pub fn compile_project_to_rust_bin(
    input: &Path,
    opts: &ResolveOptions,
) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let out = check_project(input, opts)?;
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let unsupported = codegen::check_project_rust_backend_supported(&out.modules, &out.info);
    if !unsupported.is_empty() {
        return Err(unsupported);
    }
    let app_id = pkg::select_target_app(&out.graph, opts.target_package.as_deref())?;
    let entry_mod = out
        .modules
        .iter()
        .find(|m| m.pkg_id == app_id && m.is_entry_main)
        .ok_or_else(|| {
            vec![Diagnostic::error_key(
                "E_NO_MAIN",
                "E_NO_MAIN.msg",
                &out.graph.packages[app_id].manifest_display,
                Span::new(1, 1, 1),
            )
            .with_hint_key("E_NO_MAIN.hint")]
        })?;

    let main_fn = entry_mod.program.items.iter().find_map(|item| match item {
        ast::Item::Fn(f) if f.name == "main" => Some(f),
        _ => None,
    });
    let Some(main_fn) = main_fn else {
        return Err(vec![Diagnostic::error_key(
            "E_NO_MAIN",
            "E_NO_MAIN.msg",
            &entry_mod.display_path,
            Span::new(1, 1, 1),
        )
        .with_hint_key("E_NO_MAIN.hint")]);
    };

    let main_key = format!("{}main", entry_mod.key_prefix);
    let main_sig = out.info.fn_sigs.get(&main_key);
    let main_ret_ok =
        main_sig.is_some_and(|(params, ret_ty, _)| params.is_empty() && *ret_ty == types::Ty::i64());
    if !main_ret_ok {
        return Err(vec![Diagnostic::error_key(
            "E_INVALID_MAIN",
            "E_INVALID_MAIN.msg",
            &entry_mod.display_path,
            main_fn.span,
        )]);
    }

    let mut call_args = Vec::new();
    let effs = main_sig.map(|(_, _, e)| e.as_slice()).unwrap_or(&[]);
    for (idx, eff_key) in effs.iter().enumerate() {
        if eff_key == "Console" {
            call_args.push("&__JianStdConsole");
        } else {
            let esp = main_fn
                .effects
                .get(idx)
                .map_or(main_fn.span, |(_, s)| *s);
            let disp = out
                .info
                .type_display
                .get(eff_key)
                .cloned()
                .unwrap_or_else(|| eff_key.clone());
            return Err(vec![Diagnostic::error_key(
                "E_UNSUPPORTED_MAIN_EFFECT",
                "E_UNSUPPORTED_MAIN_EFFECT.msg",
                &entry_mod.display_path,
                esp,
            )
            .with_arg("effect", &disp)]);
        }
    }

    let mut rust_code = codegen::generate_project_rust(&out.modules, &out.info, Some(&main_key));
    append_bin_main_harness(&mut rust_code, &call_args);
    Ok((rust_code, out.diagnostics))
}

fn append_bin_main_harness(rust_code: &mut String, call_args: &[&str]) {
    rust_code.push_str(&format!(
        r#"
struct __JianStdConsole;
impl Console for __JianStdConsole {{
    fn println(&self, msg: std::string::String) -> i64 {{
        println!("{{msg}}");
        0
    }}
    fn print(&self, msg: std::string::String) -> i64 {{
        print!("{{msg}}");
        0
    }}
}}

fn main() {{
    let code = jian_main({});
    std::process::exit(code as i32);
}}
"#,
        call_args.join(", ")
    ));
}

// ==================== Step 2A: .jbc 编译、强制校验与 Tier-0 VM 运行 API ====================

/// 虚拟机端到端执行错误分类（区分编译/校验诊断与运行时陷阱）。
#[derive(Clone, Debug)]
pub enum VmRunError {
    Diagnostics(Vec<Diagnostic>),
    Trap(vm::VmTrapError),
}

/// 将单文件简律源码编译为经 Bytecode Verifier 强制校验通过的 `.jbc` 字节流。
pub fn compile_to_jbc(file: &str, src: &str) -> Result<(Vec<u8>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let base_dir = embed::infer_single_file_base_dir(file);
    compile_to_jbc_with_base_dir(file, src, base_dir.as_deref())
}

/// 将单文件源码编译为 `.jbc` 字节流并显式指定 `embed_*` 资产沙盒基目录。
pub fn compile_to_jbc_with_base_dir(
    file: &str,
    src: &str,
    base_dir: Option<&Path>,
) -> Result<(Vec<u8>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let (out, info) = check_source_with_info_and_base_dir(file, src, base_dir);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
    let info = info.expect("type info must exist when no errors");
    let module = mir::lower_program_to_jbc(file, &prog, &info).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_JBC_INVALID_FN",
            "E_JBC_INVALID_FN.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let bytes = jbc::encode_jbc(&module).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_JBC_INVALID_FN",
            "E_JBC_INVALID_FN.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let _ = jbc_verify::verify_jbc_bytes(file, &bytes)?;
    Ok((bytes, out.diagnostics))
}

/// 将单文件热更源码（须以 `hotfix module;` 开头）编译为带 `HOTFIX_PACK` 标记的 `.jbc` 字节流。
///
/// 若包含合法 `main() -> Int`，自动同时保留 `HAS_MAIN | HOTFIX_PACK | HAS_SOURCE_MAP`。
pub fn compile_hotfix_source_to_jbc(
    file: &str,
    src: &str,
) -> Result<(Vec<u8>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let base_dir = embed::infer_single_file_base_dir(file);
    let (out, info) = check_source_with_info_and_base_dir(file, src, base_dir.as_deref());
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
    let info = info.expect("type info must exist when no errors");
    if prog.module_kind != ast::ModuleKind::Hotfix {
        return Err(vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", "hotfix source must declare `hotfix module;`")]);
    }
    let module = mir::lower_program_to_jbc(file, &prog, &info).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let bytes = jbc::encode_jbc(&module).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let _ = jbc_verify::verify_jbc_bytes(file, &bytes)?;
    Ok((bytes, out.diagnostics))
}

/// 将多文件包或工作区中的指定热更成员编译为带 `HOTFIX_PACK` 标记的独立 `.jbc` 字节流。
///
/// 通过静态调用图 BFS 仅拉取可达跨包纯算辅助函数并重命名为 `__hotfix_priv$...`，
/// 支持 `layer = "hotfix"` 的 `lib` 或 `app`（带合法 `main` 时保留 `HAS_MAIN`）。
pub fn compile_hotfix_project_to_jbc(
    input: &Path,
    opts: &ResolveOptions,
    hotfix_pkg_name: Option<&str>,
) -> Result<(Vec<u8>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let disp = pkg::normalize_display_path(input);
    let manifest_path = pkg::resolve_manifest_path(input).ok_or_else(|| {
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("path", &disp)]
    })?;
    let graph = pkg::resolve_package_graph(&manifest_path, opts)?;
    let requested = hotfix_pkg_name.or(opts.target_package.as_deref());
    let hotfix_pkg_id = pkg::select_target_hotfix(&graph, requested)?;

    let out = project_check::check_project_graph(graph, opts);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let has_non_hotfix_mod = out
        .modules
        .iter()
        .any(|m| m.pkg_id == hotfix_pkg_id && m.effective_kind != ast::ModuleKind::Hotfix);
    if has_non_hotfix_mod {
        return Err(vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg(
            "detail",
            format!(
                "target package '{}' must be a `hotfix` layer package or contain only `hotfix module;` files",
                out.graph.packages[hotfix_pkg_id].name
            ),
        )]);
    }

    let entry_pkg_id = if out.graph.packages[hotfix_pkg_id].kind == manifest::PkgKind::App {
        Some(hotfix_pkg_id)
    } else {
        None
    };
    let module = mir::lower_project_to_jbc(
        &out.graph,
        &out.modules,
        &out.info,
        entry_pkg_id,
        Some(hotfix_pkg_id),
    )
    .map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let bytes = jbc::encode_jbc(&module).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_HOTFIX_INVALID_PACK",
            "E_HOTFIX_INVALID_PACK.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let _ = jbc_verify::verify_jbc_bytes(&disp, &bytes)?;
    Ok((bytes, out.diagnostics))
}

/// 将单文件源码编译为 `.jbc` 字节流，支持显式缓存目录（`None` 表示绕过缓存）。
///
/// 返回 `(jbc_bytes, warnings, cache_hit)`：
/// - 仅当 `warnings.is_empty()` 时写入缓存，保证告警绝不被静默吞没；
/// - 命中缓存后强制执行 `verify_jbc_bytes`，坏缓存自动删除并透明重编。
pub fn compile_to_jbc_with_cache_dir(
    file: &str,
    src: &str,
    cache_dir: Option<&Path>,
) -> Result<(Vec<u8>, Vec<Diagnostic>, bool), Vec<Diagnostic>> {
    let base_dir = embed::infer_single_file_base_dir(file);
    let cache_key = cache_dir.and_then(|_| {
        cache::compute_single_file_cache_key_with_embeds(file, src, base_dir.as_deref())
    });
    if let (Some(dir), Some(ref key)) = (cache_dir, &cache_key) {
        if let Some(bytes) = cache::read_verified_cache(dir, key, file) {
            return Ok((bytes, Vec::new(), true));
        }
    }
    let (bytes, warnings) = compile_to_jbc_with_base_dir(file, src, base_dir.as_deref())?;
    if warnings.is_empty() {
        if let (Some(dir), Some(ref key)) = (cache_dir, &cache_key) {
            cache::write_cache_atomic(dir, key, &bytes);
        }
    }
    Ok((bytes, warnings, false))
}

/// 将单文件源码编译为 `.jbc` 字节流，按全局缓存策略（`JIAN_CACHE_DIR` / `~/.jian/cache`）读写。
pub fn compile_to_jbc_with_cache(
    file: &str,
    src: &str,
    use_cache: bool,
) -> Result<(Vec<u8>, Vec<Diagnostic>, bool), Vec<Diagnostic>> {
    let dir = if use_cache {
        cache::resolve_cache_dir()
    } else {
        None
    };
    compile_to_jbc_with_cache_dir(file, src, dir.as_deref())
}

/// 将多文件包或工作区编译为经 Bytecode Verifier 强制校验通过的 `.jbc` 字节流。
pub fn compile_project_to_jbc(
    input: &Path,
    opts: &ResolveOptions,
) -> Result<(Vec<u8>, Vec<Diagnostic>), Vec<Diagnostic>> {
    let (bytes, warnings, _) = compile_project_to_jbc_with_cache_dir(input, opts, "jbc", None)?;
    Ok((bytes, warnings))
}

/// 将多文件包或工作区编译为 `.jbc` 字节流，支持显式缓存目录（`None` 表示绕过缓存）。
///
/// 严格在 `pkg::resolve_package_graph`（含 `--frozen`/`--offline`/MVS/`Jian.toml` 校验）通过后再计算缓存键。
pub fn compile_project_to_jbc_with_cache_dir(
    input: &Path,
    opts: &ResolveOptions,
    target_kind: &str,
    cache_dir: Option<&Path>,
) -> Result<(Vec<u8>, Vec<Diagnostic>, bool), Vec<Diagnostic>> {
    let disp = pkg::normalize_display_path(input);
    let manifest_path = pkg::resolve_manifest_path(input).ok_or_else(|| {
        vec![Diagnostic::error_key(
            "E_MANIFEST_INVALID_PATH",
            "E_MANIFEST_INVALID_PATH.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("path", &disp)]
    })?;
    let graph = pkg::resolve_package_graph(&manifest_path, opts)?;

    let app_count = graph
        .workspace_member_ids
        .iter()
        .filter(|&&id| graph.packages[id].kind == manifest::PkgKind::App)
        .count();
    let entry_pkg_id = if graph.is_virtual_workspace
        || opts.target_package.is_some()
        || app_count >= 1
    {
        Some(pkg::select_target_app(
            &graph,
            opts.target_package.as_deref(),
        )?)
    } else {
        None
    };
    let member_pkg_name = entry_pkg_id.map(|id| graph.packages[id].name.as_str());

    let cache_key =
        cache_dir.map(|_| cache::compute_project_cache_key(&graph, target_kind, member_pkg_name));
    if let (Some(dir), Some(ref key)) = (cache_dir, &cache_key) {
        if let Some(bytes) = cache::read_verified_cache(dir, key, &disp) {
            return Ok((bytes, Vec::new(), true));
        }
    }

    let out = project_check::check_project_graph(graph, opts);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let module = mir::lower_project_to_jbc(&out.graph, &out.modules, &out.info, entry_pkg_id, None)
        .map_err(|msg| {
            vec![Diagnostic::error_key(
                "E_JBC_INVALID_FN",
                "E_JBC_INVALID_FN.msg",
                &disp,
                Span::new(1, 1, 1),
            )
            .with_arg("detail", msg)]
        })?;
    let bytes = jbc::encode_jbc(&module).map_err(|msg| {
        vec![Diagnostic::error_key(
            "E_JBC_INVALID_FN",
            "E_JBC_INVALID_FN.msg",
            &disp,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", msg)]
    })?;
    let _ = jbc_verify::verify_jbc_bytes(&disp, &bytes)?;
    if out.diagnostics.is_empty() {
        if let (Some(dir), Some(ref key)) = (cache_dir, &cache_key) {
            cache::write_cache_atomic(dir, key, &bytes);
        }
    }
    Ok((bytes, out.diagnostics, false))
}

/// 将多文件包或工作区编译为 `.jbc` 字节流，按全局缓存策略（`JIAN_CACHE_DIR` / `~/.jian/cache`）读写。
pub fn compile_project_to_jbc_with_cache(
    input: &Path,
    opts: &ResolveOptions,
    target_kind: &str,
    use_cache: bool,
) -> Result<(Vec<u8>, Vec<Diagnostic>, bool), Vec<Diagnostic>> {
    let dir = if use_cache {
        cache::resolve_cache_dir()
    } else {
        None
    };
    compile_project_to_jbc_with_cache_dir(input, opts, target_kind, dir.as_deref())
}

/// 校核 `.jbc` 模块是否满足 `jian run` 的标准入口要求（`HAS_MAIN`、`() -> I64` 且仅允许 `Console` 效应）。
pub fn validate_jbc_runnable_main(
    file: &str,
    verified: &jbc_verify::VerifiedModule,
    strict_console_only: bool,
) -> Result<(), Vec<Diagnostic>> {
    let m = verified.module();
    if (m.flags & jbc::jbc_flags::HAS_MAIN) == 0 {
        let has_any_main = m
            .functions
            .iter()
            .any(|f| f.name == "main" || f.name.ends_with("::main"));
        if has_any_main {
            return Err(vec![Diagnostic::error_key(
                "E_INVALID_MAIN",
                "E_INVALID_MAIN.msg",
                file,
                Span::new(1, 1, 1),
            )]);
        }
        return Err(vec![Diagnostic::error_key(
            "E_NO_MAIN",
            "E_NO_MAIN.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_hint_key("E_NO_MAIN.hint")]);
    }
    let entry = &m.functions[m.entry_fn_id as usize];
    if entry.has_sret || entry.param_reg_slots != 0 || entry.ret_reg_ty != jbc::RegTy::I64 {
        return Err(vec![Diagnostic::error_key(
            "E_INVALID_MAIN",
            "E_INVALID_MAIN.msg",
            file,
            Span::new(1, 1, 1),
        )]);
    }
    if strict_console_only {
        for &eid in &entry.required_effects {
            let eff = &m.effects[eid as usize];
            if !std_host::is_valid_std_host_effect_desc(eff, &m.layouts) {
                return Err(vec![Diagnostic::error_key(
                    "E_UNSUPPORTED_MAIN_EFFECT",
                    "E_UNSUPPORTED_MAIN_EFFECT.msg",
                    file,
                    Span::new(1, 1, 1),
                )
                .with_arg("effect", &eff.canonical_id)]);
            }
        }
    }
    Ok(())
}

/// 校验并直接运行原始 `.jbc` 字节流（强制走 `verify_jbc_bytes`，`strict_console_only` 控制是否仅允许 `Console` 效应）。
pub fn run_jbc_bytes_on_vm(
    file: &str,
    bytes: &[u8],
    config: vm::VmConfig,
    host: &mut dyn vm::HostHandler,
    strict_console_only: bool,
) -> Result<i64, VmRunError> {
    let verified = jbc_verify::verify_jbc_bytes(file, bytes).map_err(VmRunError::Diagnostics)?;
    validate_jbc_runnable_main(file, &verified, strict_console_only)
        .map_err(VmRunError::Diagnostics)?;
    let mut engine = vm::Vm::new(verified, config)
        .map_err(|d| VmRunError::Diagnostics(vec![*d]))?;
    engine.run_main(host).map_err(VmRunError::Trap)
}

/// 编译单文件源码并在 Tier-0 `jian-vm` 上运行（返回 `(main_exit_code, warnings)`）。
pub fn run_source_on_vm(
    file: &str,
    src: &str,
    config: vm::VmConfig,
    host: &mut dyn vm::HostHandler,
) -> Result<(i64, Vec<Diagnostic>), VmRunError> {
    let (bytes, warnings) = compile_to_jbc(file, src).map_err(VmRunError::Diagnostics)?;
    let code = run_jbc_bytes_on_vm(file, &bytes, config, host, false)?;
    Ok((code, warnings))
}

/// 编译多文件包/工作区并在 Tier-0 `jian-vm` 上运行（返回 `(main_exit_code, warnings)`）。
pub fn run_project_on_vm(
    input: &Path,
    opts: &ResolveOptions,
    config: vm::VmConfig,
    host: &mut dyn vm::HostHandler,
) -> Result<(i64, Vec<Diagnostic>), VmRunError> {
    let (bytes, warnings) =
        compile_project_to_jbc(input, opts).map_err(VmRunError::Diagnostics)?;
    let disp = pkg::normalize_display_path(input);
    let code = run_jbc_bytes_on_vm(&disp, &bytes, config, host, true)?;
    Ok((code, warnings))
}
