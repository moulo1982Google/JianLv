#![forbid(unsafe_code)]

pub mod ast;
pub mod checker;
mod checker_move;
pub mod checker_pat;
pub mod checker_scope;
pub mod codegen;
pub mod diag;
pub mod i18n;
pub mod jbc;
pub mod jbc_verify;
pub mod layout;
pub mod lexer;
pub mod lsp;
pub mod manifest;
pub mod parser;
pub mod pkg;
pub mod project_check;
pub mod sha256;
pub mod types;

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

/// 容错解析：即便存在未完结语句（如编辑器刚输入 `Enum::`）仍返回已恢复的顶层声明树，专供 LSP 使用。
pub fn parse_source_lossy(file: &str, src: &str) -> ast::Program {
    let (tokens, _) = lexer::tokenize_lossy(file, src);
    let (prog, _) = parser::parse_lossy(file, &tokens);
    prog
}

pub fn check_source_with_info(file: &str, src: &str) -> (CheckOutput, Option<types::TypeInfo>) {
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
    let (diagnostics, info) = checker::check_program_with_info(file, &prog);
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
