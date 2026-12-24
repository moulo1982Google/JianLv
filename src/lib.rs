pub mod ast;
pub mod checker;
pub mod codegen;
pub mod diag;
pub mod i18n;
pub mod lexer;
pub mod lsp;
pub mod parser;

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
    let tokens = match lexer::tokenize(file, src) {
        Ok(t) => t,
        Err(diagnostics) => {
            return CheckOutput {
                program: None,
                diagnostics,
            }
        }
    };
    let prog = match parser::parse(file, &tokens) {
        Ok(p) => p,
        Err(diagnostics) => {
            return CheckOutput {
                program: None,
                diagnostics,
            }
        }
    };
    let diagnostics = checker::check_program(file, &prog);
    CheckOutput {
        program: Some(prog),
        diagnostics,
    }
}

pub fn compile_to_rust(file: &str, src: &str) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let out = check_source(file, src);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
    let rust_code = codegen::generate_rust(&prog);
    Ok((rust_code, out.diagnostics))
}

pub fn compile_to_rust_bin(file: &str, src: &str) -> Result<(String, Vec<Diagnostic>), Vec<Diagnostic>> {
    let out = check_source(file, src);
    if out.has_errors() {
        return Err(out.diagnostics);
    }
    let prog = out.program.expect("program must exist when no errors");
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
    if !main_fn.params.is_empty() || main_fn.ret_ty != ast::TypeRef::Int {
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

    let mut rust_code = codegen::generate_rust(&prog);
    rust_code.push_str(&format!(
        r#"
struct __JianStdConsole;
impl Console for __JianStdConsole {{
    fn println(&self, msg: String) -> i64 {{
        println!("{{msg}}");
        0
    }}
    fn print(&self, msg: String) -> i64 {{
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
