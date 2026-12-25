#![forbid(unsafe_code)]

use jian::diag::{diagnostics_to_json_with_catalog, Diagnostic};
use jian::i18n::{Locale, MessageCatalog};
use jian::pkg::{self, ResolveOptions};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

fn usage(catalog: &MessageCatalog) {
    eprintln!("{}", catalog.render("ui.usage", &[]));
}

fn print_diagnostics(diags: &[Diagnostic], format: &str, catalog: &MessageCatalog) {
    if format == "json" {
        println!("{}", diagnostics_to_json_with_catalog(diags, catalog));
    } else {
        for d in diags {
            eprintln!("{}", d.format_text(catalog));
        }
    }
}

fn is_project_target(path: &Path) -> bool {
    path.is_dir() || path.file_name().and_then(|s| s.to_str()) == Some("Jian.toml")
}

fn run_compiled_rust(rust_code: String, warnings: &[Diagnostic], catalog: &MessageCatalog) -> ! {
    for w in warnings {
        eprintln!("{}", w.format_text(catalog));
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
    let mut target_package: Option<String> = None;
    let mut offline = false;
    let mut frozen = false;
    let mut duplicates = false;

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
            "-p" | "--package" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("missing value for -p/--package");
                    process::exit(2);
                }
                target_package = Some(args[i].clone());
            }
            "--offline" => {
                offline = true;
            }
            "--frozen" => {
                frozen = true;
            }
            "--duplicates" => {
                duplicates = true;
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

    if cmd == "lsp" {
        match jian::lsp::run_stdio(&catalog, locale) {
            Ok(code) => process::exit(code),
            Err(e) => {
                eprintln!("jian lsp error: {e}");
                process::exit(1);
            }
        }
    }

    let resolve_opts = ResolveOptions {
        offline,
        frozen,
        cache_dir: None,
        target_package,
    };

    // 包与工程管理子命令（目录可省略，默认当前目录 `.`）
    match cmd {
        "lock" => {
            let target = input.unwrap_or_else(|| ".".to_string());
            let mut lock_opts = resolve_opts.clone();
            lock_opts.frozen = false;
            match jian::check_project(Path::new(&target), &lock_opts) {
                Ok(out) => {
                    if out.has_errors() {
                        print_diagnostics(&out.diagnostics, &format, &catalog);
                        process::exit(1);
                    }
                    let lock = pkg::build_lockfile(&out.graph, &out.pkg_required_effects);
                    let content = lock.render();
                    if let Err(e) = fs::write(&out.graph.lock_path, content) {
                        eprintln!(
                            "failed to write '{}': {e}",
                            pkg::normalize_display_path(&out.graph.lock_path)
                        );
                        process::exit(1);
                    }
                    let lock_disp = pkg::normalize_display_path(&out.graph.lock_path);
                    println!(
                        "{}",
                        catalog.render("ui.lock_written", &[("path", &lock_disp)])
                    );
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
            return;
        }
        "tree" => {
            let target = input.unwrap_or_else(|| ".".to_string());
            match jian::resolve_project_graph(Path::new(&target), &resolve_opts) {
                Ok(graph) => {
                    print!("{}", pkg::render_tree(&graph, duplicates));
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
            return;
        }
        "audit" => {
            let target = input.unwrap_or_else(|| ".".to_string());
            match jian::check_project(Path::new(&target), &resolve_opts) {
                Ok(out) => {
                    if out.has_errors() {
                        print_diagnostics(&out.diagnostics, &format, &catalog);
                        process::exit(1);
                    }
                    print!("{}", pkg::render_audit(&out.graph, &out.pkg_required_effects));
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
            return;
        }
        "vendor" => {
            let target = input.unwrap_or_else(|| ".".to_string());
            match jian::resolve_project_graph(Path::new(&target), &resolve_opts) {
                Ok(graph) => match pkg::vendor_packages(&graph) {
                    Ok(vdir) => {
                        let vdir_disp = pkg::normalize_display_path(&vdir);
                        println!(
                            "{}",
                            catalog.render("ui.vendor_written", &[("path", &vdir_disp)])
                        );
                    }
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                },
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
            return;
        }
        _ => {}
    }

    let Some(file) = input else {
        usage(&catalog);
        process::exit(2);
    };
    let path = Path::new(&file);
    let project_mode = is_project_target(path);

    match cmd {
        "check" => {
            if project_mode {
                match jian::check_project(path, &resolve_opts) {
                    Ok(res) => {
                        if format == "json" {
                            println!(
                                "{}",
                                diagnostics_to_json_with_catalog(&res.diagnostics, &catalog)
                            );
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
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                }
            } else {
                let src = match fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to read '{file}': {e}");
                        process::exit(1);
                    }
                };
                let res = jian::check_source(&file, &src);
                if format == "json" {
                    println!(
                        "{}",
                        diagnostics_to_json_with_catalog(&res.diagnostics, &catalog)
                    );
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
        }
        "compile" => {
            let compiled = if project_mode {
                jian::compile_project_to_rust(path, &resolve_opts)
            } else {
                let src = match fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to read '{file}': {e}");
                        process::exit(1);
                    }
                };
                jian::compile_to_rust(&file, &src)
            };
            match compiled {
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
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
        }
        "run" => {
            let compiled = if project_mode {
                jian::compile_project_to_rust_bin(path, &resolve_opts)
            } else {
                let src = match fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to read '{file}': {e}");
                        process::exit(1);
                    }
                };
                jian::compile_to_rust_bin(&file, &src)
            };
            match compiled {
                Ok((rust_code, warnings)) => run_compiled_rust(rust_code, &warnings, &catalog),
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
        }
        _ => {
            usage(&catalog);
            process::exit(2);
        }
    }
}
