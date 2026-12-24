#![forbid(unsafe_code)]

pub mod ast;
pub mod checker;
pub mod checker_pat;
pub mod codegen;
pub mod diag;
pub mod i18n;
pub mod lexer;
pub mod lsp;
pub mod parser;
pub mod types;

use diag::{Diagnostic, Severity};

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
        return Err(vec![diag::Diagnostic::error_key(
            "E_NO_MAIN",
            "E_NO_MAIN.msg",
            file,
            diag::Span::new(1, 1, 1),
        )
        .with_hint_key("E_NO_MAIN.hint")]);
    };
    // 同时接受 `Int` 与无精化 `I64` 作为 `main` 返回类型（`Int` 为 `I64` 严格别名）。
    let main_ret_ok = info
        .fn_sigs
        .get("main")
        .is_some_and(|(params, ret_ty, _)| params.is_empty() && *ret_ty == types::Ty::i64());
    if !main_ret_ok {
        return Err(vec![diag::Diagnostic::error_key(
            "E_INVALID_MAIN",
            "E_INVALID_MAIN.msg",
            file,
            main_fn.span,
        )]);
    }
    let mut call_args = Vec::new();
    for (eff, esp) in &main_fn.effects {
        if eff == "Console" {
            call_args.push("&__JianStdConsole");
        } else {
            return Err(vec![diag::Diagnostic::error_key(
                "E_UNSUPPORTED_MAIN_EFFECT",
                "E_UNSUPPORTED_MAIN_EFFECT.msg",
                file,
                *esp,
            )
            .with_arg("effect", eff)]);
        }
    }

    let mut rust_code = codegen::generate_rust(&prog, &info);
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
    Ok((rust_code, out.diagnostics))
}
