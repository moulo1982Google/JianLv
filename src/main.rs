#![forbid(unsafe_code)]

use jian::diag::diagnostics_to_json_with_catalog;
use jian::i18n::{Locale, MessageCatalog};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn usage(catalog: &MessageCatalog) {
    eprintln!("{}", catalog.render("ui.usage", &[]));
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let default_locale = env::var("JIAN_LANG")
        .ok()
        .and_then(|v| Locale::parse(&v))
        .unwrap_or(Locale::Zh);

    if args.is_empty() {
        usage(&MessageCatalog::builtin(default_locale));
        process::exit(2);
    }

    let cmd = args[0].as_str();
    // 支持顶层裸敲 -h/--help 与 -V/--version 并返回退出码 0。
    if matches!(cmd, "-h" | "--help") {
        usage(&MessageCatalog::builtin(default_locale));
        return;
    }
    if matches!(cmd, "-V" | "--version") {
        println!("jian {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let mut format = "text".to_string();
    let mut locale = default_locale;
    let mut locale_file: Option<String> = None;
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --format");
                    process::exit(2);
                }
                format = args[i].clone();
            }
            "--lang" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --lang");
                    process::exit(2);
                }
                match Locale::parse(&args[i]) {
                    Some(l) => locale = l,
                    None => {
                        eprintln!("unsupported --lang '{}' (expected: zh | en)", args[i]);
                        process::exit(2);
                    }
                }
            }
            "--locale-file" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for --locale-file");
                    process::exit(2);
                }
                locale_file = Some(args[i].clone());
            }
            "-o" | "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for -o");
                    process::exit(2);
                }
                output = Some(args[i].clone());
            }
            "-h" | "--help" => {
                usage(&MessageCatalog::builtin(locale));
                return;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown option: {other}");
                process::exit(2);
            }
            path => {
                input = Some(path.to_string());
            }
        }
        i += 1;
    }

    let catalog = if let Some(ref path) = locale_file {
        match MessageCatalog::from_file(Path::new(path), locale) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{e}");
                process::exit(1);
            }
        }
    } else {
        MessageCatalog::builtin(locale)
    };

    // 内置 LSP 服务通过标准输入/输出通信，不需要传入单个源文件路径。
    if cmd == "lsp" {
        match jian::lsp::run_stdio(&catalog, locale) {
            Ok(code) => process::exit(code),
            Err(e) => {
                eprintln!("jian lsp error: {e}");
                process::exit(1);
            }
        }
    }

    let Some(file) = input else {
        usage(&catalog);
        process::exit(2);
    };
    let src = match fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read '{file}': {e}");
            process::exit(1);
        }
    };

    match cmd {
        "check" => {
            let res = jian::check_source(&file, &src);
            if format == "json" {
                println!("{}", diagnostics_to_json_with_catalog(&res.diagnostics, &catalog));
            } else if res.diagnostics.is_empty() {
                println!("{}", catalog.render("ui.check_ok", &[("file", &file)]));
            } else {
                for d in &res.diagnostics {
                    eprintln!("{}", d.format_text(&catalog));
                }
            }
            if res.has_errors() {
                process::exit(1);
            }
        }
        "compile" => match jian::compile_to_rust(&file, &src) {
            Ok((rust_code, warnings)) => {
                if format == "json" {
                    println!("{}", diagnostics_to_json_with_catalog(&warnings, &catalog));
                } else {
                    for w in &warnings {
                        eprintln!("{}", w.format_text(&catalog));
                    }
                }
                if let Some(out_path) = output {
                    if let Err(e) = fs::write(&out_path, rust_code) {
                        eprintln!("failed to write '{out_path}': {e}");
                        process::exit(1);
                    }
                    if format != "json" {
                        println!(
                            "{}",
                            catalog.render("ui.compiled", &[("file", &file), ("out", &out_path)])
                        );
                    }
                } else {
                    print!("{rust_code}");
                }
            }
            Err(diags) => {
                if format == "json" {
                    println!("{}", diagnostics_to_json_with_catalog(&diags, &catalog));
                } else {
                    for d in &diags {
                        eprintln!("{}", d.format_text(&catalog));
                    }
                }
                process::exit(1);
            }
        },
        "run" => match jian::compile_to_rust_bin(&file, &src) {
            Ok((rust_code, warnings)) => {
                for w in &warnings {
                    eprintln!("{}", w.format_text(&catalog));
                }
                let tmp_dir = env::temp_dir().join(format!("jian_run_{}", process::id()));
                let _ = fs::create_dir_all(&tmp_dir);
                let rs_path = tmp_dir.join("main.rs");
                let exe_path = tmp_dir.join(if cfg!(windows) { "main.exe" } else { "main" });
                if let Err(e) = fs::write(&rs_path, rust_code) {
                    eprintln!("failed to write temp rust file: {e}");
                    process::exit(1);
                }
                let build = process::Command::new("rustc")
                    .arg("-O")
                    .arg(&rs_path)
                    .arg("-o")
                    .arg(&exe_path)
                    .status();
                match build {
                    Ok(st) if st.success() => {
                        let run_status = process::Command::new(&exe_path).status();
                        let _ = fs::remove_dir_all(&tmp_dir);
                        match run_status {
                            Ok(rs) => process::exit(rs.code().unwrap_or(1)),
                            Err(e) => {
                                eprintln!("failed to execute compiled binary: {e}");
                                process::exit(1);
                            }
                        }
                    }
                    Ok(_) => {
                        let _ = fs::remove_dir_all(&tmp_dir);
                        process::exit(1);
                    }
                    Err(e) => {
                        let _ = fs::remove_dir_all(&tmp_dir);
                        eprintln!("failed to invoke rustc: {e}");
                        process::exit(1);
                    }
                }
            }
            Err(diags) => {
                if format == "json" {
                    println!("{}", diagnostics_to_json_with_catalog(&diags, &catalog));
                } else {
                    for d in &diags {
                        eprintln!("{}", d.format_text(&catalog));
                    }
                }
                process::exit(1);
            }
        },
        _ => {
            usage(&catalog);
            process::exit(2);
        }
    }
}
