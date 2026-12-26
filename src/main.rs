#![forbid(unsafe_code)]

use jian::diag::{diagnostics_to_json_with_catalog, Diagnostic, Span};
use jian::exe_pack::{EmbeddedHotfixConfig, EmbeddedPayload};
use jian::host::{run_jbc_bytes_with_std_host, run_vm_with_host_loop, WalMode};
use jian::i18n::{Locale, MessageCatalog};
use jian::pkg::{self, ResolveOptions};
use jian::vm::{Vm, VmConfig};
use jian::VmRunError;
use jian_vm::desktop_update::DesktopHotfixManager;
use jian_vm::ed25519::{ed25519_generate_seed, ed25519_public_key_from_seed};
use jian_vm::hotfix_pack::{
    check_hotfix_export_abi_and_shadowing, decode_and_verify_hotfix_pack, encode_hotfix_pack,
    validate_app_id, HotfixAbiPolicy, HotfixTrustPolicy, HOTFIX_PACK_MAGIC,
    MAX_HOTFIX_APP_ID_BYTES, MAX_HOTFIX_KEY_ID_BYTES,
};
use jian_vm::jbc::jbc_flags;
use jian_vm::layout::verify_cold_schema_entries;
use jian_vm::vm_hotfix::{PreparedHotfix, Tier1PrecompileFn};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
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

/// 将 32 字节密钥或公钥编码为标准 64 字符小写十六进制文本（末尾换行）。
fn encode_hex_32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(65);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s.push('\n');
    s
}

/// 解析 64 字符十六进制密钥/公钥文件（严格禁止在错误中回显私钥明文）。
fn parse_hex_32(raw: &str) -> Result<[u8; 32], String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 {
        return Err(format!(
            "expected 64 hex characters, found {}",
            trimmed.len()
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut out = [0u8; 32];
    for (idx, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let hi = (chunk[0] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex character at offset {}", idx * 2))?;
        let lo = (chunk[1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex character at offset {}", idx * 2 + 1))?;
        out[idx] = ((hi << 4) | lo) as u8;
    }
    Ok(out)
}

fn read_keyfile_32(
    path: &Path,
    catalog: &MessageCatalog,
    format: &str,
) -> Result<[u8; 32], ()> {
    let disp = pkg::normalize_display_path(path);
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            let detail = e.to_string();
            if format == "json" {
                let d = Diagnostic::error_key(
                    "E_HOTFIX_INVALID_PACK",
                    "E_HOTFIX_INVALID_PACK.msg",
                    &disp,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", detail);
                print_diagnostics(&[d], format, catalog);
            } else {
                eprintln!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_err_invalid_keyfile",
                        &[("path", &disp), ("detail", &detail)]
                    )
                );
            }
            return Err(());
        }
    };
    match parse_hex_32(&raw) {
        Ok(bytes) => Ok(bytes),
        Err(detail) => {
            if format == "json" {
                let d = Diagnostic::error_key(
                    "E_HOTFIX_INVALID_PACK",
                    "E_HOTFIX_INVALID_PACK.msg",
                    &disp,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", detail);
                print_diagnostics(&[d], format, catalog);
            } else {
                eprintln!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_err_invalid_keyfile",
                        &[("path", &disp), ("detail", &detail)]
                    )
                );
            }
            Err(())
        }
    }
}

/// 从 `.jhf` 字节流头部安全提取可选 `key_id`（仅作信任钥匙查表提示，签名仍由 Ed25519 强制护航）。
fn peek_hotfix_key_id_from_bytes(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 100 || bytes[0..12] != HOTFIX_PACK_MAGIC {
        return None;
    }
    let app_id_len = u16::from_le_bytes([bytes[94], bytes[95]]) as usize;
    if !(1..=MAX_HOTFIX_APP_ID_BYTES).contains(&app_id_len) {
        return None;
    }
    let key_id_off = 96usize.checked_add(app_id_len)?;
    if key_id_off.checked_add(2)? > bytes.len() {
        return None;
    }
    let key_id_len = u16::from_le_bytes([bytes[key_id_off], bytes[key_id_off + 1]]) as usize;
    if key_id_len > MAX_HOTFIX_KEY_ID_BYTES {
        return None;
    }
    let start = key_id_off + 2;
    let end = start.checked_add(key_id_len)?;
    if end > bytes.len() {
        return None;
    }
    std::str::from_utf8(&bytes[start..end])
        .ok()
        .map(str::to_string)
}

fn collect_trusted_keys_from_dir(dir: &Path, pubkey: [u8; 32]) -> Vec<(String, [u8; 32])> {
    let mut keys = vec![(String::new(), pubkey)];
    for name in ["slot_a.jhf", "slot_b.jhf"] {
        let p = dir.join(name);
        if let Ok(bytes) = fs::read(&p) {
            if let Some(kid) = peek_hotfix_key_id_from_bytes(&bytes) {
                if !kid.is_empty() && !keys.iter().any(|(k, _)| k == &kid) {
                    keys.push((kid, pubkey));
                }
            }
        }
    }
    keys
}

/// 统一执行包含可选磁盘暂存热更槽的 `Vm` 运行循环（覆盖 `main` / `async main` 与 `mark_healthy`）。
#[allow(clippy::too_many_arguments)]
fn execute_with_optional_startup_hotfix(
    label: &str,
    jbc_bytes: &[u8],
    aot_bytes: Option<&[u8]>,
    vm_cfg: VmConfig,
    wal_mode: &WalMode,
    hotfix_dir: Option<&Path>,
    trust_policy: &HotfixTrustPolicy,
    expected_app_id: Option<&str>,
    jit_backend: Option<&str>,
) -> Result<i64, VmRunError> {
    let verified_base =
        jian::jbc_verify::verify_jbc_bytes(label, jbc_bytes).map_err(VmRunError::Diagnostics)?;
    jian::validate_jbc_runnable_main(label, &verified_base, true)
        .map_err(VmRunError::Diagnostics)?;

    let mut vm = Vm::new(verified_base.clone(), vm_cfg)
        .map_err(|d| VmRunError::Diagnostics(vec![*d]))?;

    #[cfg(not(feature = "jit"))]
    {
        if aot_bytes.is_some() {
            return Err(VmRunError::Diagnostics(vec![Diagnostic::error_key(
                "E_AOT_INVALID",
                "E_AOT_INVALID.msg",
                label,
                Span::new(1, 1, 1),
            )
            .with_arg(
                "detail",
                "binary compiled without `jit` feature cannot execute AOT payload",
            )]));
        }
        let _ = jit_backend;
    }

    #[cfg(feature = "jit")]
    if let Some(aot) = aot_bytes {
        let aot_eng = jian_jit::AotEngine::load_verified(&verified_base, jbc_bytes, aot)
            .map_err(|e| {
                VmRunError::Diagnostics(vec![Diagnostic::error_key(
                    "E_AOT_INVALID",
                    "E_AOT_INVALID.msg",
                    label,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", e.to_string())])
            })?;
        vm.attach_tier1(
            Box::new(aot_eng),
            jian::jit_hook::ExecutionTier::JitEager,
        );
    } else if matches!(jit_backend, Some("jit") | Some("tiered")) {
        let (eng, tier) = if jit_backend == Some("jit") {
            let e = jian_jit::CraneliftJitEngine::compile_all_eager(&verified_base).map_err(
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
            (e, jian::jit_hook::ExecutionTier::JitEager)
        } else {
            let e = jian_jit::CraneliftJitEngine::new_lazy(&verified_base).map_err(|err| {
                VmRunError::Diagnostics(vec![Diagnostic::error_key(
                    "E_JIT_COMPILE_FAILED",
                    "E_JIT_COMPILE_FAILED.msg",
                    label,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", err.to_string())])
            })?;
            (
                e,
                jian::jit_hook::ExecutionTier::Tiered { hot_threshold: 32 },
            )
        };
        vm.attach_tier1(Box::new(eng), tier);
    }

    let mut mgr_and_startup: Option<(DesktopHotfixManager, jian_vm::desktop_update::DesktopStartupHotfix)> = None;
    if let Some(hf_dir) = hotfix_dir {
        let mgr = DesktopHotfixManager::new(hf_dir);
        let startup_opt = mgr
            .load_startup_hotfix(jbc_bytes, &verified_base, trust_policy, expected_app_id)
            .map_err(|detail| {
                VmRunError::Diagnostics(vec![Diagnostic::error_key(
                    "E_HOTFIX_INVALID_PACK",
                    "E_HOTFIX_INVALID_PACK.msg",
                    label,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", detail)])
            })?;
        if let Some(startup_hf) = startup_opt {
            if (startup_hf.decoded.verified.module().flags & jbc_flags::HAS_MAIN) != 0 {
                jian::validate_jbc_runnable_main(label, &startup_hf.decoded.verified, true)
                    .map_err(VmRunError::Diagnostics)?;
            }
            #[cfg(feature = "jit")]
            let precompile_fn: Option<Tier1PrecompileFn> =
                if aot_bytes.is_some() || jit_backend == Some("jit") {
                    Some(|m| {
                        jian_jit::CraneliftJitEngine::compile_all_eager(m)
                            .map(|e| Box::new(e) as Box<dyn jian::jit_hook::Tier1Engine>)
                            .map_err(|e| e.to_string())
                    })
                } else if jit_backend == Some("tiered") {
                    Some(|m| {
                        jian_jit::CraneliftJitEngine::new_lazy(m)
                            .map(|e| Box::new(e) as Box<dyn jian::jit_hook::Tier1Engine>)
                            .map_err(|e| e.to_string())
                    })
                } else {
                    None
                };
            #[cfg(not(feature = "jit"))]
            let precompile_fn: Option<Tier1PrecompileFn> = None;

            let prepared = PreparedHotfix::prepare(
                &startup_hf.jhf_bytes,
                trust_policy,
                expected_app_id,
                &verified_base,
                &HotfixAbiPolicy::Any,
                precompile_fn,
            )
            .map_err(|rej| VmRunError::Diagnostics(rej.to_diagnostics(label)))?;
            vm.commit_hotfix(prepared, 0)
                .map_err(|err| VmRunError::Diagnostics(err.to_diagnostics(label)))?;
            mgr_and_startup = Some((mgr, startup_hf));
        }
    }

    let jbc_sha256 = jian::sha256::sha256_bytes(jbc_bytes);
    let cold_schema_hash = verified_base.module().cold_schema_hash;
    let mut std_host = jian::host::StdHost::new();

    if let Some((mgr, startup_hf)) = mgr_and_startup {
        let mut mark_cb = || -> Result<(), String> {
            if startup_hf.needs_mark_healthy {
                mgr.mark_healthy(startup_hf.rev)?;
            }
            Ok(())
        };
        run_vm_with_host_loop(
            label,
            &mut vm,
            jbc_sha256,
            cold_schema_hash,
            &mut std_host,
            wal_mode,
            Some(&mut mark_cb),
        )
    } else {
        run_vm_with_host_loop(
            label,
            &mut vm,
            jbc_sha256,
            cold_schema_hash,
            &mut std_host,
            wal_mode,
            None,
        )
    }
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

    // 启动入口 O(1) 探测 `JIAN_EXE_V1` (52B)、`JIAN_EAO_V1` (60B) 与 `JIAN_EHC_V1` (68B) 尾标
    if let Ok(exe_path) = env::current_exe() {
        match jian::exe_pack::try_extract_embedded_bundle(&exe_path) {
            Ok(Some(bundle)) => {
                let exe_disp = pkg::normalize_display_path(&exe_path);
                let cli_args: Vec<String> = env::args().skip(1).collect();
                let mut format = "text".to_string();
                let mut locale = default_locale;
                let mut locale_file: Option<String> = None;
                let mut hotfix_dir: Option<PathBuf> = None;
                let mut cli_pubkey: Option<PathBuf> = None;
                let mut cli_app_id: Option<String> = None;
                let mut fuel_raw: Option<String> = None;

                let missing_boot_opt = |opt: &str, loc: Locale| -> ! {
                    let cat = MessageCatalog::builtin(loc);
                    eprintln!("{}", cat.render("ui.err_missing_opt_value", &[("opt", opt)]));
                    process::exit(2);
                };

                let mut idx = 0;
                while idx < cli_args.len() {
                    match cli_args[idx].as_str() {
                        "--hotfix-dir" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--hotfix-dir", locale);
                            }
                            hotfix_dir = Some(PathBuf::from(&cli_args[idx]));
                        }
                        "--hotfix-pubkey" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--hotfix-pubkey", locale);
                            }
                            cli_pubkey = Some(PathBuf::from(&cli_args[idx]));
                        }
                        "--app-id" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--app-id", locale);
                            }
                            cli_app_id = Some(cli_args[idx].clone());
                        }
                        "--fuel" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--fuel", locale);
                            }
                            fuel_raw = Some(cli_args[idx].clone());
                        }
                        "--lang" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--lang", locale);
                            }
                            if let Some(l) = Locale::parse(&cli_args[idx]) {
                                locale = l;
                            } else {
                                eprintln!("unsupported --lang '{}' (expected: zh | en)", cli_args[idx]);
                                process::exit(2);
                            }
                        }
                        "--locale-file" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--locale-file", locale);
                            }
                            locale_file = Some(cli_args[idx].clone());
                        }
                        "--format" => {
                            idx += 1;
                            if idx >= cli_args.len() {
                                missing_boot_opt("--format", locale);
                            }
                            format = cli_args[idx].clone();
                        }
                        _ => {}
                    }
                    idx += 1;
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

                // 内嵌公钥已焊死于单文件可执行体时，严禁通过 `--hotfix-pubkey` 覆写
                if bundle.hotfix.is_some() && cli_pubkey.is_some() {
                    if format == "json" {
                        let d = Diagnostic::error_key(
                            "E_HOTFIX_SIGNATURE_INVALID",
                            "E_HOTFIX_SIGNATURE_INVALID.msg",
                            &exe_disp,
                            Span::new(1, 1, 1),
                        )
                        .with_arg(
                            "detail",
                            catalog.render("ui.hotfix_err_pubkey_override", &[]),
                        );
                        print_diagnostics(&[d], &format, &catalog);
                    } else {
                        eprintln!("{}", catalog.render("ui.hotfix_err_pubkey_override", &[]));
                    }
                    process::exit(2);
                }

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

                let active_hf_dir = hotfix_dir.or_else(|| {
                    if bundle.hotfix.is_some() {
                        exe_path
                            .parent()
                            .map(|p| p.join("hotfix"))
                            .filter(|p| p.is_dir())
                    } else {
                        None
                    }
                });

                let (jbc_bytes, aot_bytes_opt) = match bundle.payload {
                    EmbeddedPayload::JbcOnly(jbc) => (jbc, None),
                    EmbeddedPayload::JbcAndAot { jbc, aot } => (jbc, Some(aot)),
                };

                let vm_cfg = VmConfig {
                    fuel_limit,
                    max_cold_bytes: 0,
                    ..VmConfig::default()
                };

                if active_hf_dir.is_none() && aot_bytes_opt.is_none() {
                    match run_jbc_bytes_with_std_host(
                        &exe_disp,
                        &jbc_bytes,
                        vm_cfg,
                        &WalMode::None,
                        true,
                    ) {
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
                }

                let (trust_policy, expected_app_id) = if let Some(ref cfg) = bundle.hotfix {
                    if let Some(ref app_override) = cli_app_id {
                        if app_override != &cfg.app_id {
                            let d = Diagnostic::error_key(
                                "E_HOTFIX_ABI_INCOMPATIBLE",
                                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                                &exe_disp,
                                Span::new(1, 1, 1),
                            )
                            .with_arg(
                                "detail",
                                format!(
                                    "--app-id '{app_override}' mismatches embedded '{}'",
                                    cfg.app_id
                                ),
                            );
                            print_diagnostics(&[d], &format, &catalog);
                            process::exit(1);
                        }
                    }
                    let keys = match active_hf_dir.as_deref() {
                        Some(dir) => collect_trusted_keys_from_dir(dir, cfg.pubkey),
                        None => vec![(String::new(), cfg.pubkey)],
                    };
                    (
                        HotfixTrustPolicy::RequireEd25519 { trusted_keys: keys },
                        Some(cfg.app_id.clone()),
                    )
                } else if let Some(ref pk_path) = cli_pubkey {
                    let Ok(pk) = read_keyfile_32(pk_path, &catalog, &format) else {
                        process::exit(1);
                    };
                    let keys = match active_hf_dir.as_deref() {
                        Some(dir) => collect_trusted_keys_from_dir(dir, pk),
                        None => vec![(String::new(), pk)],
                    };
                    (
                        HotfixTrustPolicy::RequireEd25519 { trusted_keys: keys },
                        cli_app_id.clone(),
                    )
                } else {
                    (
                        HotfixTrustPolicy::RequireEd25519 {
                            trusted_keys: Vec::new(),
                        },
                        cli_app_id.clone(),
                    )
                };

                match execute_with_optional_startup_hotfix(
                    &exe_disp,
                    &jbc_bytes,
                    aot_bytes_opt.as_deref(),
                    vm_cfg,
                    &WalMode::None,
                    active_hf_dir.as_deref(),
                    &trust_policy,
                    expected_app_id.as_deref(),
                    None,
                ) {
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
    if cmd == "hotfix" {
        handle_hotfix_command(&args[1..], default_locale);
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
    let mut hotfix_dir: Option<PathBuf> = None;
    let mut hotfix_pubkey: Option<PathBuf> = None;
    let mut app_id_opt: Option<String> = None;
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
            "--hotfix-dir" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--hotfix-dir", locale);
                }
                hotfix_dir = Some(PathBuf::from(&args[i]));
            }
            "--hotfix-pubkey" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--hotfix-pubkey", locale);
                }
                hotfix_pubkey = Some(PathBuf::from(&args[i]));
            }
            "--app-id" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--app-id", locale);
                }
                app_id_opt = Some(args[i].clone());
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
                    let embedded_hotfix_cfg = if let Some(ref pub_path) = hotfix_pubkey {
                        let Ok(pubkey) = read_keyfile_32(pub_path, &catalog, &format) else {
                            process::exit(1);
                        };
                        let inferred_app_id = if let Some(ref explicit) = app_id_opt {
                            explicit.clone()
                        } else if project_mode {
                            pkg::resolve_manifest_path(path)
                                .and_then(|mp| pkg::resolve_package_graph(&mp, &resolve_opts).ok())
                                .and_then(|g| {
                                    pkg::select_target_app(&g, resolve_opts.target_package.as_deref())
                                        .ok()
                                        .map(|pid| g.packages[pid].name.clone())
                                })
                                .unwrap_or_else(|| "app".to_string())
                        } else {
                            Path::new(&file)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or("app")
                                .to_string()
                        };
                        if let Err(detail) = validate_app_id(&inferred_app_id) {
                            let d = Diagnostic::error_key(
                                "E_HOTFIX_ABI_INCOMPATIBLE",
                                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                                &file,
                                Span::new(1, 1, 1),
                            )
                            .with_arg("detail", detail);
                            print_diagnostics(&[d], &format, &catalog);
                            process::exit(1);
                        }
                        Some(EmbeddedHotfixConfig {
                            pubkey,
                            app_id: inferred_app_id,
                        })
                    } else {
                        None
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
                            if let Err(diags) = jian::exe_builder::build_single_file_exe_with_aot_and_hotfix(
                                &host_exe,
                                &jbc_bytes,
                                &aot_bytes,
                                embedded_hotfix_cfg.as_ref(),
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
                        if let Err(diags) = jian::exe_builder::build_single_file_exe_with_hotfix(
                            &host_exe,
                            &jbc_bytes,
                            embedded_hotfix_cfg.as_ref(),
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
                let trust_policy = if let Some(ref pk_path) = hotfix_pubkey {
                    let Ok(pk) = read_keyfile_32(pk_path, &catalog, &format) else {
                        process::exit(1);
                    };
                    let keys = match hotfix_dir.as_deref() {
                        Some(dir) => collect_trusted_keys_from_dir(dir, pk),
                        None => vec![(String::new(), pk)],
                    };
                    HotfixTrustPolicy::RequireEd25519 { trusted_keys: keys }
                } else {
                    HotfixTrustPolicy::RequireEd25519 {
                        trusted_keys: Vec::new(),
                    }
                };
                let run_jbc = |label: &str, bytes: &[u8]| -> Result<i64, VmRunError> {
                    if hotfix_dir.is_some() || backend == "jit" || backend == "tiered" {
                        return execute_with_optional_startup_hotfix(
                            label,
                            bytes,
                            None,
                            vm_cfg.clone(),
                            &wal_mode,
                            hotfix_dir.as_deref(),
                            &trust_policy,
                            app_id_opt.as_deref(),
                            Some(backend),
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
    write_bytes_atomic(path, content.as_bytes())
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact.bin");
    let tmp = parent.join(format!(".{fname}.{}.tmp", process::id()));
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let copy_res = fs::copy(&tmp, path).map(|_| ());
        let _ = fs::remove_file(&tmp);
        return copy_res.map_err(|_| e);
    }
    Ok(())
}

fn write_keyfile_pair(
    key_path: &Path,
    pub_path: &Path,
    key_text: &str,
    pub_text: &str,
    force: bool,
) -> std::io::Result<()> {
    for p in [key_path, pub_path] {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
    }

    let mut key_opts = OpenOptions::new();
    key_opts.write(true);
    if force {
        key_opts.create(true).truncate(true);
    } else {
        key_opts.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        key_opts.mode(0o600);
    }
    let mut kf = key_opts.open(key_path)?;
    kf.write_all(key_text.as_bytes())?;
    kf.sync_all()?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(key_path, fs::Permissions::from_mode(0o600))?;
    }

    let mut pub_opts = OpenOptions::new();
    pub_opts.write(true);
    if force {
        pub_opts.create(true).truncate(true);
    } else {
        pub_opts.create_new(true);
    }
    let pub_res: std::io::Result<()> = (|| {
        let mut pf = pub_opts.open(pub_path)?;
        pf.write_all(pub_text.as_bytes())?;
        pf.sync_all()?;
        Ok(())
    })();
    if let Err(e) = pub_res {
        if !force {
            let _ = fs::remove_file(key_path);
        }
        return Err(e);
    }
    Ok(())
}

/// 处理 `jian hotfix keygen | build | verify` 子命令族。
fn handle_hotfix_command(args: &[String], default_locale: Locale) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    if args.is_empty() || matches!(sub, "-h" | "--help") {
        usage(&MessageCatalog::builtin(default_locale));
        if args.is_empty() {
            process::exit(2);
        }
        return;
    }

    let mut format = "text".to_string();
    let mut locale = default_locale;
    let mut locale_file: Option<String> = None;
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut target_package: Option<String> = None;
    let mut seed_file: Option<PathBuf> = None;
    let mut force = false;
    let mut rev_raw: Option<String> = None;
    let mut app_id_opt: Option<String> = None;
    let mut sign_key: Option<PathBuf> = None;
    let mut key_id_opt: Option<String> = None;
    let mut pubkey_file: Option<PathBuf> = None;
    let mut base_jbc: Option<PathBuf> = None;
    let mut allow_unsigned = false;
    let mut offline = false;
    let mut frozen = false;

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
            "--seed-file" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--seed-file", locale);
                }
                seed_file = Some(PathBuf::from(&args[i]));
            }
            "--force" => {
                force = true;
            }
            "--rev" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--rev", locale);
                }
                rev_raw = Some(args[i].clone());
            }
            "--app-id" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--app-id", locale);
                }
                app_id_opt = Some(args[i].clone());
            }
            "--sign-key" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--sign-key", locale);
                }
                sign_key = Some(PathBuf::from(&args[i]));
            }
            "--key-id" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--key-id", locale);
                }
                key_id_opt = Some(args[i].clone());
            }
            "--pubkey" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--pubkey", locale);
                }
                pubkey_file = Some(PathBuf::from(&args[i]));
            }
            "--base" => {
                i += 1;
                if i >= args.len() {
                    missing_opt("--base", locale);
                }
                base_jbc = Some(PathBuf::from(&args[i]));
            }
            "--allow-unsigned" => {
                allow_unsigned = true;
            }
            "--offline" => {
                offline = true;
            }
            "--frozen" => {
                frozen = true;
            }
            "-h" | "--help" => {
                usage(&MessageCatalog::builtin(locale));
                return;
            }
            other if other.starts_with('-') => {
                eprintln!("unknown option: {other}");
                process::exit(2);
            }
            pos => {
                input = Some(pos.to_string());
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

    match sub {
        "keygen" => {
            let Some(prefix) = output else {
                missing_opt("-o", locale);
            };
            let seed: [u8; 32] = if let Some(ref sp) = seed_file {
                let sdisp = pkg::normalize_display_path(sp);
                let raw_bytes = match fs::read(sp) {
                    Ok(b) => b,
                    Err(e) => {
                        let detail = e.to_string();
                        eprintln!(
                            "{}",
                            catalog.render(
                                "ui.hotfix_err_invalid_keyfile",
                                &[("path", &sdisp), ("detail", &detail)]
                            )
                        );
                        process::exit(1);
                    }
                };
                if raw_bytes.len() == 32 {
                    let mut arr = [0u8; 32];
                    arr.copy_from_slice(&raw_bytes);
                    arr
                } else if let Ok(txt) = std::str::from_utf8(&raw_bytes) {
                    match parse_hex_32(txt) {
                        Ok(arr) => arr,
                        Err(detail) => {
                            eprintln!(
                                "{}",
                                catalog.render(
                                    "ui.hotfix_err_invalid_keyfile",
                                    &[("path", &sdisp), ("detail", &detail)]
                                )
                            );
                            process::exit(1);
                        }
                    }
                } else {
                    eprintln!(
                        "{}",
                        catalog.render(
                            "ui.hotfix_err_invalid_keyfile",
                            &[
                                ("path", &sdisp),
                                ("detail", "seed file must be 32 raw bytes or 64 hex characters"),
                            ]
                        )
                    );
                    process::exit(1);
                }
            } else {
                match ed25519_generate_seed() {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to generate Ed25519 seed: {e}");
                        process::exit(1);
                    }
                }
            };

            let pubkey = ed25519_public_key_from_seed(&seed);
            let key_path = PathBuf::from(format!("{prefix}.key"));
            let pub_path = PathBuf::from(format!("{prefix}.pub"));
            let key_text = encode_hex_32(&seed);
            let pub_text = encode_hex_32(&pubkey);
            if let Err(e) = write_keyfile_pair(&key_path, &pub_path, &key_text, &pub_text, force) {
                let kdisp = pkg::normalize_display_path(&key_path);
                let detail = e.to_string();
                eprintln!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_err_invalid_keyfile",
                        &[("path", &kdisp), ("detail", &detail)]
                    )
                );
                process::exit(1);
            }
            let kdisp = pkg::normalize_display_path(&key_path);
            let pdisp = pkg::normalize_display_path(&pub_path);
            if format == "json" {
                println!("{}", diagnostics_to_json_with_catalog(&[], &catalog));
            } else {
                println!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_keygen_ok",
                        &[("key_path", &kdisp), ("pub_path", &pdisp)]
                    )
                );
            }
        }
        "build" => {
            let rev = match rev_raw.as_deref().and_then(|s| s.parse::<u64>().ok()) {
                Some(r) if r > 0 => r,
                _ => {
                    if format == "json" {
                        let d = Diagnostic::error_key(
                            "E_HOTFIX_INVALID_PACK",
                            "E_HOTFIX_INVALID_PACK.msg",
                            "<hotfix>",
                            Span::new(1, 1, 1),
                        )
                        .with_arg("detail", catalog.render("ui.hotfix_err_missing_rev", &[]));
                        print_diagnostics(&[d], &format, &catalog);
                    } else {
                        eprintln!("{}", catalog.render("ui.hotfix_err_missing_rev", &[]));
                    }
                    process::exit(2);
                }
            };
            let Some(file) = input else {
                usage(&catalog);
                process::exit(2);
            };
            let path = Path::new(&file);
            let project_mode = is_project_target(path);

            let resolve_opts = ResolveOptions {
                offline,
                frozen,
                cache_dir: None,
                target_package: target_package.clone(),
            };

            let (jbc_bytes, warnings, inferred_pkg_name) = if project_mode {
                let pkg_name = pkg::resolve_manifest_path(path)
                    .and_then(|mp| pkg::resolve_package_graph(&mp, &resolve_opts).ok())
                    .and_then(|g| {
                        pkg::select_target_hotfix(&g, target_package.as_deref())
                            .ok()
                            .map(|pid| g.packages[pid].name.clone())
                    });
                match jian::compile_hotfix_project_to_jbc(
                    path,
                    &resolve_opts,
                    target_package.as_deref(),
                ) {
                    Ok((bytes, warns)) => (bytes, warns, pkg_name),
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
                match jian::compile_hotfix_source_to_jbc(&file, &src) {
                    Ok((bytes, warns)) => (bytes, warns, None),
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                }
            };

            if format != "json" {
                for w in &warnings {
                    eprintln!("{}", w.format_text(&catalog));
                }
            }

            let app_id = app_id_opt
                .or(inferred_pkg_name.clone())
                .unwrap_or_else(|| {
                    Path::new(&file)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("hotfix")
                        .to_string()
                });
            if let Err(detail) = validate_app_id(&app_id) {
                let d = Diagnostic::error_key(
                    "E_HOTFIX_INVALID_PACK",
                    "E_HOTFIX_INVALID_PACK.msg",
                    &file,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", detail);
                print_diagnostics(&[d], &format, &catalog);
                process::exit(1);
            }

            let sign_seed = if let Some(ref kp) = sign_key {
                match read_keyfile_32(kp, &catalog, &format) {
                    Ok(s) => Some(s),
                    Err(()) => process::exit(1),
                }
            } else {
                None
            };
            let kid = key_id_opt.unwrap_or_default();
            let pack_bytes = match encode_hotfix_pack(
                rev,
                &app_id,
                &jbc_bytes,
                sign_seed.as_ref().map(|s| (s, kid.as_str())),
            ) {
                Ok(b) => b,
                Err(err) => {
                    let diags = err.to_diagnostics(&file);
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            };

            let out_path = output.unwrap_or_else(|| {
                if project_mode {
                    let base = inferred_pkg_name
                        .as_deref()
                        .unwrap_or("hotfix");
                    format!("{base}.jhf")
                } else {
                    pkg::normalize_display_path(&path.with_extension("jhf"))
                }
            });
            if let Err(e) = write_bytes_atomic(Path::new(&out_path), &pack_bytes) {
                eprintln!("failed to write '{out_path}': {e}");
                process::exit(1);
            }
            let rev_str = rev.to_string();
            if format == "json" {
                println!("{}", diagnostics_to_json_with_catalog(&warnings, &catalog));
            } else {
                println!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_build_ok",
                        &[("rev", &rev_str), ("out", &out_path)]
                    )
                );
            }
        }
        "verify" => {
            let Some(file) = input else {
                usage(&catalog);
                process::exit(2);
            };
            let jhf_bytes = match fs::read(&file) {
                Ok(b) => b,
                Err(e) => {
                    let d = Diagnostic::error_key(
                        "E_HOTFIX_INVALID_PACK",
                        "E_HOTFIX_INVALID_PACK.msg",
                        &file,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("detail", e.to_string());
                    print_diagnostics(&[d], &format, &catalog);
                    process::exit(1);
                }
            };

            let trust_policy = if let Some(ref pk_path) = pubkey_file {
                let Ok(pk) = read_keyfile_32(pk_path, &catalog, &format) else {
                    process::exit(1);
                };
                let kid = key_id_opt
                    .or_else(|| peek_hotfix_key_id_from_bytes(&jhf_bytes))
                    .unwrap_or_default();
                HotfixTrustPolicy::RequireEd25519 {
                    trusted_keys: vec![(kid, pk)],
                }
            } else if allow_unsigned {
                HotfixTrustPolicy::AllowUnsignedDev
            } else {
                HotfixTrustPolicy::RequireEd25519 {
                    trusted_keys: Vec::new(),
                }
            };

            let decoded = match decode_and_verify_hotfix_pack(
                &file,
                &jhf_bytes,
                &trust_policy,
                app_id_opt.as_deref(),
            ) {
                Ok(d) => d,
                Err(err) => {
                    let diags = err.to_diagnostics(&file);
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            };

            if let Some(ref base_path) = base_jbc {
                let base_disp = pkg::normalize_display_path(base_path);
                let base_bytes = match fs::read(base_path) {
                    Ok(b) => b,
                    Err(e) => {
                        let d = Diagnostic::error_key(
                            "E_HOTFIX_INVALID_PACK",
                            "E_HOTFIX_INVALID_PACK.msg",
                            &base_disp,
                            Span::new(1, 1, 1),
                        )
                        .with_arg("detail", e.to_string());
                        print_diagnostics(&[d], &format, &catalog);
                        process::exit(1);
                    }
                };
                let base_verified = match jian::jbc_verify::verify_jbc_bytes(&base_disp, &base_bytes)
                {
                    Ok(v) => v,
                    Err(diags) => {
                        print_diagnostics(&diags, &format, &catalog);
                        process::exit(1);
                    }
                };
                if let Err(mm) = verify_cold_schema_entries(
                    &base_verified.module().cold_schemas,
                    &decoded.verified.module().cold_schemas,
                ) {
                    let d = Diagnostic::error_key(
                        "E_VM_COLD_SCHEMA_MISMATCH",
                        "E_VM_COLD_SCHEMA_MISMATCH.msg",
                        &file,
                        Span::new(1, 1, 1),
                    )
                    .with_arg("state", mm.state_name)
                    .with_arg("expected", mm.expected_hex)
                    .with_arg("found", mm.found_hex);
                    print_diagnostics(&[d], &format, &catalog);
                    process::exit(1);
                }
                if let Err(err) = check_hotfix_export_abi_and_shadowing(
                    &base_verified,
                    &decoded.verified,
                    &HotfixAbiPolicy::Any,
                ) {
                    let diags = err.to_diagnostics(&file);
                    print_diagnostics(&diags, &format, &catalog);
                    process::exit(1);
                }
            }

            let rev_str = decoded.header.hotfix_rev.to_string();
            if format == "json" {
                println!("{}", diagnostics_to_json_with_catalog(&[], &catalog));
            } else {
                println!(
                    "{}",
                    catalog.render(
                        "ui.hotfix_verify_ok",
                        &[("path", &file), ("rev", &rev_str)]
                    )
                );
            }
        }
        _ => {
            usage(&catalog);
            process::exit(2);
        }
    }
}
