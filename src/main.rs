#![forbid(unsafe_code)]

use jian::diag::{diagnostics_to_json_with_catalog, Diagnostic, Span};
use jian::exe_pack::EmbeddedPayload;
#[cfg(feature = "jit")]
use jian::host::{run_verified_with_host_loop_and_tier1, StdHost};
use jian::host::{run_jbc_bytes_with_std_host, WalMode};
use jian::i18n::{Locale, MessageCatalog};
use jian::pkg::{self, ResolveOptions};
use jian::vm::VmConfig;
use jian::VmRunError;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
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
    let default_locale = env::var("JIAN_LANG")
        .ok()
        .and_then(|v| Locale::parse(&v))
        .unwrap_or(Locale::Zh);

    // 启动入口 O(1) 探测 `JIAN_EXE_V1` (52B) 与 `JIAN_EAO_V1` (60B) 尾标：命中则作为单文件可执行体直接运行
    if let Ok(exe_path) = env::current_exe() {
        match jian::exe_pack::try_extract_embedded_payload(&exe_path) {
            Ok(Some(EmbeddedPayload::JbcOnly(jbc_bytes))) => {
                let exe_disp = pkg::normalize_display_path(&exe_path);
                let vm_cfg = VmConfig {
                    max_cold_bytes: 0,
                    ..VmConfig::default()
                };
                match run_jbc_bytes_with_std_host(
                    &exe_disp,
                    &jbc_bytes,
                    vm_cfg,
                    &WalMode::None,
                    true,
                ) {
                    Ok(code) => process::exit(code as i32),
                    Err(VmRunError::Diagnostics(diags)) => {
                        let catalog = MessageCatalog::builtin(default_locale);
                        print_diagnostics(&diags, "text", &catalog);
                        process::exit(1);
                    }
                    Err(VmRunError::Trap(trap_err)) => {
                        let catalog = MessageCatalog::builtin(default_locale);
                        eprintln!("{}", trap_err.format_text(&catalog));
                        process::exit(101);
                    }
                }
            }
            Ok(Some(EmbeddedPayload::JbcAndAot {
                jbc: jbc_bytes,
                aot: aot_bytes,
            })) => {
                let exe_disp = pkg::normalize_display_path(&exe_path);
                #[cfg(not(feature = "jit"))]
                {
                    let _ = (jbc_bytes, aot_bytes);
                    let diag = Diagnostic::error_key(
                        "E_AOT_INVALID",
                        "E_AOT_INVALID.msg",
                        &exe_disp,
                        Span::new(1, 1, 1),
                    )
                    .with_arg(
                        "detail",
                        "binary compiled without `jit` feature cannot execute JIAN_EAO_V1 AOT payload",
                    );
                    let catalog = MessageCatalog::builtin(default_locale);
                    print_diagnostics(&[diag], "text", &catalog);
                    process::exit(1);
                }
                #[cfg(feature = "jit")]
                {
                    let vm_cfg = VmConfig {
                        max_cold_bytes: 0,
                        ..VmConfig::default()
                    };
                    let res: Result<i64, VmRunError> = (|| {
                        let verified = jian::jbc_verify::verify_jbc_bytes(&exe_disp, &jbc_bytes)
                            .map_err(VmRunError::Diagnostics)?;
                        jian::validate_jbc_runnable_main(&exe_disp, &verified, true)
                            .map_err(VmRunError::Diagnostics)?;
                        let aot_eng =
                            jian_jit::AotEngine::load_verified(&verified, &jbc_bytes, &aot_bytes)
                                .map_err(|e| {
                                    VmRunError::Diagnostics(vec![Diagnostic::error_key(
                                        "E_AOT_INVALID",
                                        "E_AOT_INVALID.msg",
                                        &exe_disp,
                                        Span::new(1, 1, 1),
                                    )
                                    .with_arg("detail", e.to_string())])
                                })?;
                        let jbc_sha256 = jian::sha256::sha256_bytes(&jbc_bytes);
                        let mut std_host = StdHost::new();
                        run_verified_with_host_loop_and_tier1(
                            &exe_disp,
                            verified,
                            jbc_sha256,
                            vm_cfg,
                            &mut std_host,
                            &WalMode::None,
                            Some((
                                Box::new(aot_eng),
                                jian::jit_hook::ExecutionTier::JitEager,
                            )),
                        )
                    })();
                    match res {
                        Ok(code) => process::exit(code as i32),
                        Err(VmRunError::Diagnostics(diags)) => {
                            let catalog = MessageCatalog::builtin(default_locale);
                            print_diagnostics(&diags, "text", &catalog);
                            process::exit(1);
                        }
                        Err(VmRunError::Trap(trap_err)) => {
                            let catalog = MessageCatalog::builtin(default_locale);
                            eprintln!("{}", trap_err.format_text(&catalog));
                            process::exit(101);
                        }
                    }
                }
            }
            Ok(None) => {}
            Err(diag) => {
                let catalog = MessageCatalog::builtin(default_locale);
                print_diagnostics(&[*diag], "text", &catalog);
                process::exit(1);
            }
        }
    }

    let args: Vec<String> = env::args().skip(1).collect();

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

    // 预编译 `.jbc` 零冗余冷启动快路径（与默认 run 保持完全一致的栈与寄存器配额，仅免冷态区预分配与词典解析）
    if cmd == "run"
        && args.len() == 2
        && !args[1].starts_with('-')
        && args[1].ends_with(".jbc")
        && !Path::new(&args[1]).is_dir()
    {
        let file = &args[1];
        let bytes = match fs::read(file) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("failed to read '{file}': {e}");
                process::exit(1);
            }
        };
        let vm_cfg = VmConfig {
            max_cold_bytes: 0,
            ..VmConfig::default()
        };
        match run_jbc_bytes_with_std_host(file, &bytes, vm_cfg, &WalMode::None, true) {
            Ok(code) => process::exit(code as i32),
            Err(VmRunError::Diagnostics(diags)) => {
                let catalog = MessageCatalog::builtin(default_locale);
                print_diagnostics(&diags, "text", &catalog);
                process::exit(1);
            }
            Err(VmRunError::Trap(trap_err)) => {
                let catalog = MessageCatalog::builtin(default_locale);
                eprintln!("{}", trap_err.format_text(&catalog));
                process::exit(101);
            }
        }
    }

    let mut format = "text".to_string();
    let mut locale = default_locale;
    let mut locale_file: Option<String> = None;
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut target_package: Option<String> = None;
    let mut backend_raw: Option<String> = None;
    let mut emit_raw: Option<String> = None;
    let mut fuel_raw: Option<String> = None;
    let mut wal_record: Option<PathBuf> = None;
    let mut wal_replay: Option<PathBuf> = None;
    let mut build_exe = false;
    let mut build_aot = false;
    let mut no_cache = false;
    let mut offline = false;
    let mut frozen = false;
    let mut duplicates = false;
    let mut fmt_check = false;

    let missing_opt = |opt: &str, loc: Locale| -> ! {
        let cat = MessageCatalog::builtin(loc);
        eprintln!("{}", cat.render("ui.err_missing_opt_value", &[("opt", opt)]));
        process::exit(2);
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--format", locale);
                }
                format = args[i].clone();
            }
            "--backend" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--backend", locale);
                }
                backend_raw = Some(args[i].clone());
            }
            "--emit" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--emit", locale);
                }
                emit_raw = Some(args[i].clone());
            }
            "--fuel" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--fuel", locale);
                }
                fuel_raw = Some(args[i].clone());
            }
            "--wal-record" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--wal-record", locale);
                }
                wal_record = Some(PathBuf::from(&args[i]));
            }
            "--wal-replay" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--wal-replay", locale);
                }
                wal_replay = Some(PathBuf::from(&args[i]));
            }
            "--lang" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--lang", locale);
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
                    missing_opt("--locale-file", locale);
                }
                locale_file = Some(args[i].clone());
            }
            "-o" | "--out" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("-o", locale);
                }
                output = Some(args[i].clone());
            }
            "-p" | "--package" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("-p", locale);
                }
                target_package = Some(args[i].clone());
            }
            "--offline" => {
                offline = true;
            }
            "--exe" => {
                build_exe = true;
            }
            "--aot" => {
                build_aot = true;
            }
            "--no-cache" => {
                no_cache = true;
            }
            "--frozen" => {
                frozen = true;
            }
            "--duplicates" => {
                duplicates = true;
            }
            "--check" => {
                fmt_check = true;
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

    // 统一在加载多语言配置表后校验 CLI 选项，确保中英文错误提示 100% 本地化
    if build_aot && (cmd != "build" || !build_exe) {
        eprintln!("{}", catalog.render("ui.err_aot_build_only", &[]));
        process::exit(2);
    }
    if build_aot {
        #[cfg(not(feature = "jit"))]
        {
            eprintln!("{}", catalog.render("ui.err_aot_requires_jit", &[]));
            process::exit(2);
        }
    }
    let backend = match backend_raw.as_deref() {
        None => "vm",
        Some("vm") => "vm",
        Some("rust") => "rust",
        Some("jit") => {
            #[cfg(not(feature = "jit"))]
            {
                eprintln!("{}", catalog.render("ui.err_jit_feature_disabled", &[]));
                process::exit(2);
            }
            #[cfg(feature = "jit")]
            {
                "jit"
            }
        }
        Some("tiered") => {
            #[cfg(not(feature = "jit"))]
            {
                eprintln!("{}", catalog.render("ui.err_jit_feature_disabled", &[]));
                process::exit(2);
            }
            #[cfg(feature = "jit")]
            {
                "tiered"
            }
        }
        Some(other) => {
            eprintln!("{}", catalog.render("ui.err_invalid_backend", &[("val", other)]));
            process::exit(2);
        }
    };
    let emit_inferred = match emit_raw.as_deref() {
        None => {
            if output.as_deref().is_some_and(|o| o.ends_with(".jbc")) {
                "jbc"
            } else if output.as_deref().is_some_and(|o| o.ends_with(".jaot")) {
                "aot"
            } else if output
                .as_deref()
                .is_some_and(|o| o.ends_with(".o") || o.ends_with(".obj"))
            {
                "obj"
            } else {
                "rust"
            }
        }
        Some("rust") => "rust",
        Some("jbc") => "jbc",
        Some("aot") => "aot",
        Some("obj") => "obj",
        Some(other) => {
            eprintln!("{}", catalog.render("ui.err_invalid_emit", &[("val", other)]));
            process::exit(2);
        }
    };
    let emit = if emit_inferred == "aot" || emit_inferred == "obj" {
        #[cfg(not(feature = "jit"))]
        {
            eprintln!("{}", catalog.render("ui.err_aot_requires_jit", &[]));
            process::exit(2);
        }
        #[cfg(feature = "jit")]
        {
            emit_inferred
        }
    } else {
        emit_inferred
    };
    let fuel_limit = match fuel_raw.as_deref() {
        None => None,
        Some(raw) => match raw.parse::<u64>() {
            Ok(n) if n > 0 => Some(n),
            _ => {
                eprintln!("{}", catalog.render("ui.err_invalid_fuel", &[("val", raw)]));
                process::exit(2);
            }
        },
    };
    let wal_mode = match (wal_record, wal_replay) {
        (Some(_), Some(_)) => {
            eprintln!("{}", catalog.render("ui.err_wal_conflict", &[]));
            process::exit(2);
        }
        (Some(p), None) => WalMode::Record(p),
        (None, Some(p)) => WalMode::Replay(p),
        (None, None) => WalMode::None,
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

    if cmd == "fmt" {
        let target_str = input.unwrap_or_else(|| ".".to_string());
        let target_path = Path::new(&target_str);
        let files = collect_fmt_target_files(target_path);
        if files.is_empty() {
            eprintln!(
                "{}",
                catalog.render("ui.fmt_no_files", &[("path", target_str.as_str())])
            );
            process::exit(1);
        }
        let mut had_error = false;
        let mut dirty_files: Vec<String> = Vec::new();
        for fpath in &files {
            let disp = pkg::normalize_display_path(fpath);
            let Ok(src) = fs::read_to_string(fpath) else {
                eprintln!(
                    "{}",
                    catalog.render("ui.fmt_read_failed", &[("path", disp.as_str())])
                );
                had_error = true;
                continue;
            };
            match jian::fmt::format_source(&disp, &src) {
                Ok(formatted) => {
                    if formatted != src {
                        if fmt_check {
                            dirty_files.push(disp);
                        } else if let Err(e) = write_file_atomic(fpath, &formatted) {
                            let err_str = e.to_string();
                            eprintln!(
                                "{}",
                                catalog.render(
                                    "ui.fmt_write_failed",
                                    &[("path", disp.as_str()), ("err", err_str.as_str())],
                                )
                            );
                            had_error = true;
                        }
                    }
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    had_error = true;
                }
            }
        }
        if had_error {
            process::exit(1);
        }
        if fmt_check && !dirty_files.is_empty() {
            for df in &dirty_files {
                println!("{df}");
            }
            let count_str = dirty_files.len().to_string();
            eprintln!(
                "{}",
                catalog.render("ui.fmt_check_failed", &[("count", count_str.as_str())])
            );
            process::exit(1);
        }
        return;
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

    if cmd == "build" && (!build_exe || output.is_none()) {
        eprintln!("{}", catalog.render("ui.err_build_missing_exe_flag", &[]));
        process::exit(2);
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
        "build" => {
            let out_path = output.expect("checked above");
            let is_jbc_input = !project_mode && file.ends_with(".jbc");
            let compiled = if is_jbc_input {
                match fs::read(&file) {
                    Ok(b) => Ok((b, Vec::new())),
                    Err(e) => {
                        eprintln!("failed to read '{file}': {e}");
                        process::exit(1);
                    }
                }
            } else if project_mode {
                jian::compile_project_to_jbc_with_cache(path, &resolve_opts, "exe", !no_cache)
                    .map(|(b, w, _)| (b, w))
            } else {
                let src = match fs::read_to_string(&file) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to read '{file}': {e}");
                        process::exit(1);
                    }
                };
                jian::compile_to_jbc_with_cache(&file, &src, !no_cache).map(|(b, w, _)| (b, w))
            };
            match compiled {
                Ok((jbc_bytes, warnings)) => {
                    if format == "json" {
                        println!("{}", diagnostics_to_json_with_catalog(&warnings, &catalog));
                    } else {
                        for w in &warnings {
                            eprintln!("{}", w.format_text(&catalog));
                        }
                    }
                    let host_exe = match env::current_exe() {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("failed to locate current executable: {e}");
                            process::exit(1);
                        }
                    };
                    if build_aot {
                        #[cfg(feature = "jit")]
                        {
                            let verified = match jian::jbc_verify::verify_jbc_bytes(&file, &jbc_bytes) {
                                Ok(v) => v,
                                Err(diags) => {
                                    print_diagnostics(&diags, &format, &catalog);
                                    process::exit(1);
                                }
                            };
                            let aot_bytes =
                                match jian_jit::AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        let diag = Diagnostic::error_key(
                                            "E_JIT_COMPILE_FAILED",
                                            "E_JIT_COMPILE_FAILED.msg",
                                            &file,
                                            Span::new(1, 1, 1),
                                        )
                                        .with_arg("detail", e.to_string());
                                        print_diagnostics(&[diag], &format, &catalog);
                                        process::exit(1);
                                    }
                                };
                            if let Err(diags) = jian::exe_builder::build_single_file_exe_with_aot(
                                &host_exe,
                                &jbc_bytes,
                                &aot_bytes,
                                Path::new(&out_path),
                            ) {
                                print_diagnostics(&diags, &format, &catalog);
                                process::exit(1);
                            }
                            if format != "json" {
                                println!(
                                    "{}",
                                    catalog.render(
                                        "ui.exe_aot_built",
                                        &[("file", &file), ("out", &out_path)]
                                    )
                                );
                            }
                        }
                    } else {
                        if let Err(diags) = jian::exe_builder::build_single_file_exe(
                            &host_exe,
                            &jbc_bytes,
                            Path::new(&out_path),
                        ) {
                            print_diagnostics(&diags, &format, &catalog);
                            process::exit(1);
                        }
                        if format != "json" {
                            println!(
                                "{}",
                                catalog.render("ui.exe_built", &[("file", &file), ("out", &out_path)])
                            );
                        }
                    }
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
        }
        "compile" => {
            if emit == "aot" || emit == "obj" {
                let Some(out_path) = output else {
                    eprintln!("{}", catalog.render("ui.err_aot_output_required", &[]));
                    process::exit(2);
                };
                let is_jbc_input = !project_mode && file.ends_with(".jbc");
                let compiled = if is_jbc_input {
                    match fs::read(&file) {
                        Ok(b) => Ok((b, Vec::new())),
                        Err(e) => {
                            eprintln!("failed to read '{file}': {e}");
                            process::exit(1);
                        }
                    }
                } else if project_mode {
                    jian::compile_project_to_jbc_with_cache(path, &resolve_opts, "jbc", !no_cache)
                        .map(|(b, w, _)| (b, w))
                } else {
                    let src = match fs::read_to_string(&file) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("failed to read '{file}': {e}");
                            process::exit(1);
                        }
                    };
                    jian::compile_to_jbc_with_cache(&file, &src, !no_cache)
                        .map(|(b, w, _)| (b, w))
                };
                match compiled {
                    Ok((jbc_bytes, warnings)) => {
                        if format == "json" {
                            println!("{}", diagnostics_to_json_with_catalog(&warnings, &catalog));
                        } else {
                            for w in &warnings {
                                eprintln!("{}", w.format_text(&catalog));
                            }
                        }
                        #[cfg(feature = "jit")]
                        {
                            let verified =
                                match jian::jbc_verify::verify_jbc_bytes(&file, &jbc_bytes) {
                                    Ok(v) => v,
                                    Err(diags) => {
                                        print_diagnostics(&diags, &format, &catalog);
                                        process::exit(1);
                                    }
                                };
                            let out_res = if emit == "obj" {
                                jian_jit::AotCompiler::compile_module_to_object(&verified)
                            } else {
                                jian_jit::AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes)
                            };
                            match out_res {
                                Ok(artifact_bytes) => {
                                    if let Err(e) = fs::write(&out_path, artifact_bytes) {
                                        eprintln!("failed to write '{out_path}': {e}");
                                        process::exit(1);
                                    }
                                    if format != "json" {
                                        let key = if emit == "obj" {
                                            "ui.obj_compiled"
                                        } else {
                                            "ui.aot_compiled"
                                        };
                                        println!(
                                            "{}",
                                            catalog.render(
                                                key,
                                                &[("file", &file), ("out", &out_path)]
                                            )
                                        );
                                    }
                                }
                                Err(e) => {
                                    let diag = Diagnostic::error_key(
                                        "E_JIT_COMPILE_FAILED",
                                        "E_JIT_COMPILE_FAILED.msg",
                                        &file,
                                        Span::new(1, 1, 1),
                                    )
                                    .with_arg("detail", e.to_string());
                                    print_diagnostics(&[diag], &format, &catalog);
                                    process::exit(1);
                                }
                            }
                        }
                        #[cfg(not(feature = "jit"))]
                        {
                            let _ = (jbc_bytes, out_path);
                        }
                    }
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                }
            } else if emit == "jbc" {
                let Some(out_path) = output else {
                    eprintln!("{}", catalog.render("ui.err_jbc_output_required", &[]));
                    process::exit(2);
                };
                let compiled = if project_mode {
                    jian::compile_project_to_jbc_with_cache(path, &resolve_opts, "jbc", !no_cache)
                        .map(|(b, w, _)| (b, w))
                } else {
                    let src = match fs::read_to_string(&file) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("failed to read '{file}': {e}");
                            process::exit(1);
                        }
                    };
                    jian::compile_to_jbc_with_cache(&file, &src, !no_cache)
                        .map(|(b, w, _)| (b, w))
                };
                match compiled {
                    Ok((jbc_bytes, warnings)) => {
                        if format == "json" {
                            println!("{}", diagnostics_to_json_with_catalog(&warnings, &catalog));
                        } else {
                            for w in &warnings {
                                eprintln!("{}", w.format_text(&catalog));
                            }
                        }
                        if let Err(e) = fs::write(&out_path, jbc_bytes) {
                            eprintln!("failed to write '{out_path}': {e}");
                            process::exit(1);
                        }
                        if format != "json" {
                            println!(
                                "{}",
                                catalog.render(
                                    "ui.jbc_compiled",
                                    &[("file", &file), ("out", &out_path)]
                                )
                            );
                        }
                    }
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                }
            } else {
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
                                    catalog
                                        .render("ui.compiled", &[("file", &file), ("out", &out_path)])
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
        }
        "verify" => {
            let bytes = match fs::read(&file) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read '{file}': {e}");
                    process::exit(1);
                }
            };
            match jian::jbc_verify::verify_jbc_bytes(&file, &bytes) {
                Ok(_) => {
                    if format == "json" {
                        println!("{}", diagnostics_to_json_with_catalog(&[], &catalog));
                    } else {
                        println!("{}", catalog.render("ui.jbc_verify_ok", &[("file", &file)]));
                    }
                }
                Err(diags) => {
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }
        }
        "disasm" => {
            let bytes = match fs::read(&file) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("failed to read '{file}': {e}");
                    process::exit(1);
                }
            };
            match jian::jbc::decode_jbc(&file, &bytes) {
                Ok(m) => {
                    print!("{}", jian::jbc::disasm_module(&m));
                }
                Err(d) => {
                    print_diagnostics(&[*d], &format, &catalog);
                    process::exit(1);
                }
            }
        }
        "run" => {
            let is_jbc_input = !project_mode && file.ends_with(".jbc");
            if is_jbc_input || backend == "vm" || backend == "tiered" || backend == "jit" {
                let vm_cfg = VmConfig {
                    fuel_limit,
                    max_cold_bytes: 0,
                    ..VmConfig::default()
                };
                let run_jbc = |label: &str, bytes: &[u8]| -> Result<i64, VmRunError> {
                    #[cfg(feature = "jit")]
                    if backend == "jit" || backend == "tiered" {
                        let verified = jian::jbc_verify::verify_jbc_bytes(label, bytes)
                            .map_err(VmRunError::Diagnostics)?;
                        jian::validate_jbc_runnable_main(label, &verified, true)
                            .map_err(VmRunError::Diagnostics)?;
                        let (eng, tier) = if backend == "jit" {
                            let e = jian_jit::CraneliftJitEngine::compile_all_eager(&verified)
                                .map_err(|err| {
                                    VmRunError::Diagnostics(vec![Diagnostic::error_key(
                                        "E_JIT_COMPILE_FAILED",
                                        "E_JIT_COMPILE_FAILED.msg",
                                        label,
                                        Span::new(1, 1, 1),
                                    )
                                    .with_arg("detail", err.to_string())])
                                })?;
                            (e, jian::jit_hook::ExecutionTier::JitEager)
                        } else {
                            let e = jian_jit::CraneliftJitEngine::new_lazy(&verified).map_err(
                                |err| {
                                    VmRunError::Diagnostics(vec![Diagnostic::error_key(
                                        "E_JIT_COMPILE_FAILED",
                                        "E_JIT_COMPILE_FAILED.msg",
                                        label,
                                        Span::new(1, 1, 1),
                                    )
                                    .with_arg("detail", err.to_string())])
                                },
                            )?;
                            (
                                e,
                                jian::jit_hook::ExecutionTier::Tiered {
                                    hot_threshold: 32,
                                },
                            )
                        };
                        let jbc_sha256 = jian::sha256::sha256_bytes(bytes);
                        let mut std_host = StdHost::new();
                        return run_verified_with_host_loop_and_tier1(
                            label,
                            verified,
                            jbc_sha256,
                            vm_cfg.clone(),
                            &mut std_host,
                            &wal_mode,
                            Some((Box::new(eng), tier)),
                        );
                    }
                    run_jbc_bytes_with_std_host(label, bytes, vm_cfg.clone(), &wal_mode, true)
                };
                let res = if is_jbc_input {
                    let bytes = match fs::read(&file) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("failed to read '{file}': {e}");
                            process::exit(1);
                        }
                    };
                    run_jbc(&file, &bytes)
                } else if project_mode {
                    match jian::compile_project_to_jbc_with_cache(
                        path,
                        &resolve_opts,
                        "jbc",
                        !no_cache,
                    ) {
                        Ok((bytes, warnings, _)) => {
                            for w in &warnings {
                                eprintln!("{}", w.format_text(&catalog));
                            }
                            run_jbc(&file, &bytes)
                        }
                        Err(diags) => Err(VmRunError::Diagnostics(diags)),
                    }
                } else {
                    let src = match fs::read_to_string(&file) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("failed to read '{file}': {e}");
                            process::exit(1);
                        }
                    };
                    match jian::compile_to_jbc_with_cache(&file, &src, !no_cache) {
                        Ok((bytes, warnings, _)) => {
                            for w in &warnings {
                                eprintln!("{}", w.format_text(&catalog));
                            }
                            run_jbc(&file, &bytes)
                        }
                        Err(diags) => Err(VmRunError::Diagnostics(diags)),
                    }
                };
                match res {
                    Ok(code) => process::exit(code as i32),
                    Err(VmRunError::Diagnostics(diags)) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                    Err(VmRunError::Trap(trap_err)) => {
                        if format == "json" {
                            println!(
                                "{}",
                                diagnostics_to_json_with_catalog(
                                    &[trap_err.to_diagnostic()],
                                    &catalog
                                )
                            );
                        } else {
                            eprintln!("{}", trap_err.format_text(&catalog));
                        }
                        process::exit(101);
                    }
                }
            } else {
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
        }
        _ => {
            usage(&catalog);
            process::exit(2);
        }
    }
}

/// 递归收集 `jian fmt` 目标 `.jian` 文件（支持单文件、`Jian.toml` 所在目录或工程目录，自动跳过构建与隐藏目录）。
fn collect_fmt_target_files(target: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if target.is_file() {
        if target.file_name().and_then(|s| s.to_str()) == Some("Jian.toml") {
            let dir = target.parent().unwrap_or_else(|| Path::new("."));
            walk_jian_files(dir, &mut files);
        } else if target.extension().and_then(|s| s.to_str()) == Some("jian") {
            files.push(target.to_path_buf());
        }
    } else if target.is_dir() {
        walk_jian_files(target, &mut files);
    }
    files.sort();
    files
}

fn walk_jian_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for p in paths {
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with('.')
                || matches!(name, "target" | "vendor" | "node_modules")
            {
                continue;
            }
            walk_jian_files(&p, out);
        } else if meta.is_file() && p.extension().and_then(|s| s.to_str()) == Some("jian") {
            out.push(p);
        }
    }
}

/// 原子写回格式化结果：先写入同目录临时文件再覆盖重命名，失败时清理临时文件且绝不破坏原文件。
fn write_file_atomic(path: &Path, content: &str) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("source.jian");
    let tmp = parent.join(format!(".{fname}.{}.jianfmt.tmp", process::id()));
    fs::write(&tmp, content.as_bytes())?;
    if let Err(e) = fs::rename(&tmp, path) {
        // Windows 下若目标文件已存在，尝试移除旧文件后完成重命名，失败则清理临时文件
        let copy_res = fs::copy(&tmp, path).map(|_| ());
        let _ = fs::remove_file(&tmp);
        return copy_res.map_err(|_| e);
    }
    Ok(())
}
