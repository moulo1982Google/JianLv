//! T6 性能对拍擂台轻量 CI 校验和一致性测试（T6-01 ~ T6-04）
//! 验证四道真实基准源码可无误编译为 `.jbc` 并通过 6 阶段强制 Verifier，
//! 且缩量版在 `jian-vm` Tier-0 与 `rustc` 原生后端输出完全一致的 `CHECKSUM=...`。

use jian::jbc_verify::verify_jbc_bytes;
use jian::vm::{CaptureHost, VmConfig};
use jian::{compile_to_jbc, compile_to_rust_bin, run_jbc_bytes_on_vm};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bench_path(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks")
        .join(file)
}

fn run_on_rust_backend(tag: &str, src: &str) -> (i32, String) {
    let (rs, _) = compile_to_rust_bin(&format!("{tag}.jian"), src)
        .unwrap_or_else(|diags| panic!("{tag}: compile_to_rust_bin 失败: {diags:#?}"));
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jian_t6_{}_{}_{}", tag, std::process::id(), id));
    std::fs::create_dir_all(&dir).expect("创建临时目录失败");
    let rs_path = dir.join("main.rs");
    let exe_path = dir.join(if cfg!(windows) { "main.exe" } else { "main" });
    std::fs::write(&rs_path, rs).expect("写出临时 Rust 源码失败");

    let status = Command::new("rustc")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("调用 rustc 失败");
    assert!(
        status.status.success(),
        "{tag}: rustc 编译失败:\n{}",
        String::from_utf8_lossy(&status.stderr)
    );

    let out = Command::new(&exe_path)
        .output()
        .expect("执行原生参照产物失败");
    let _ = std::fs::remove_dir_all(&dir);
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n"),
    )
}

fn run_on_vm_capture(tag: &str, src: &str) -> (i64, String) {
    let (bytes, _) = compile_to_jbc(&format!("{tag}.jian"), src)
        .unwrap_or_else(|diags| panic!("{tag}: compile_to_jbc 失败: {diags:#?}"));
    // 独立验证字节码安全合法性
    verify_jbc_bytes(&format!("{tag}.jbc"), &bytes)
        .unwrap_or_else(|diag| panic!("{tag}: verify_jbc_bytes 失败: {diag:#?}"));
    let mut host = CaptureHost::default();
    let code = run_jbc_bytes_on_vm(
        &format!("{tag}.jbc"),
        &bytes,
        VmConfig::default(),
        &mut host,
        true,
    )
    .unwrap_or_else(|err| panic!("{tag}: VM 运行失败: {err:#?}"));
    (code, host.stdout.replace("\r\n", "\n"))
}

fn extract_checksum(stdout: &str, label: &str) -> String {
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("CHECKSUM=") {
            assert!(
                !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()),
                "{label}: 非法 CHECKSUM 行: {line:?}"
            );
            return rest.to_string();
        }
    }
    panic!("{label}: 未找到 CHECKSUM= 输出，实际 stdout={stdout:?}");
}

#[test]
fn t6_01_bench_fixed_settlement_compiles_verifies_and_matches_rust() {
    let full_src = std::fs::read_to_string(bench_path("bench_fixed_settlement.jian"))
        .expect("读取 B1 .jian 源码失败");
    assert!(
        bench_path("bench_fixed_settlement.lua").is_file(),
        "缺少 B1 Lua 对照文件"
    );

    // 1. 满载原文件编译为 .jbc 并通过强制 Verifier
    let (full_jbc, _) = compile_to_jbc("bench_fixed_settlement.jian", &full_src)
        .expect("B1 满载版编译 .jbc 失败");
    verify_jbc_bytes("bench_fixed_settlement.jbc", &full_jbc).expect("B1 满载版 Verifier 失败");

    // 2. CI 缩量版（20,000 次迭代）双后端精确对拍
    let scaled_src = full_src.replace("run_settlement(2_000_000)", "run_settlement(20_000)");
    assert_ne!(scaled_src, full_src, "B1 缩量替换未生效");
    let (vm_code, vm_out) = run_on_vm_capture("b1_scaled", &scaled_src);
    let (rs_code, rs_out) = run_on_rust_backend("b1_scaled", &scaled_src);
    assert_eq!(vm_code, 0);
    assert_eq!(rs_code, 0);
    let ck_vm = extract_checksum(&vm_out, "B1 vm");
    let ck_rs = extract_checksum(&rs_out, "B1 rust");
    assert_eq!(ck_vm, ck_rs, "B1 VM 与 Rust 后端校验和不一致");
}

#[test]
fn t6_02_bench_sm_million_steps_compiles_verifies_and_matches_rust() {
    let full_src = std::fs::read_to_string(bench_path("bench_sm_million_steps.jian"))
        .expect("读取 B2 .jian 源码失败");
    assert!(
        bench_path("bench_sm_million_steps.lua").is_file(),
        "缺少 B2 Lua 对照文件"
    );

    // 1. 满载原文件编译为 .jbc 并通过强制 Verifier
    let (full_jbc, _) = compile_to_jbc("bench_sm_million_steps.jian", &full_src)
        .expect("B2 满载版编译 .jbc 失败");
    verify_jbc_bytes("bench_sm_million_steps.jbc", &full_jbc).expect("B2 满载版 Verifier 失败");

    // 2. CI 缩量版（10,000 次 .step()）双后端精确对拍
    let scaled_src = full_src.replace("run_sm_steps(1_000_000)", "run_sm_steps(10_000)");
    assert_ne!(scaled_src, full_src, "B2 缩量替换未生效");
    let (vm_code, vm_out) = run_on_vm_capture("b2_scaled", &scaled_src);
    let (rs_code, rs_out) = run_on_rust_backend("b2_scaled", &scaled_src);
    assert_eq!(vm_code, 0);
    assert_eq!(rs_code, 0);
    let ck_vm = extract_checksum(&vm_out, "B2 vm");
    let ck_rs = extract_checksum(&rs_out, "B2 rust");
    assert_eq!(ck_vm, ck_rs, "B2 VM 与 Rust 后端校验和不一致");
}

#[test]
fn t6_03_bench_array_struct_scan_compiles_verifies_and_matches_rust() {
    let full_src = std::fs::read_to_string(bench_path("bench_array_struct_scan.jian"))
        .expect("读取 B3 .jian 源码失败");
    assert!(
        bench_path("bench_array_struct_scan.lua").is_file(),
        "缺少 B3 Lua 对照文件"
    );

    // 1. 满载原文件编译为 .jbc 并通过强制 Verifier
    let (full_jbc, _) = compile_to_jbc("bench_array_struct_scan.jian", &full_src)
        .expect("B3 满载版编译 .jbc 失败");
    verify_jbc_bytes("bench_array_struct_scan.jbc", &full_jbc).expect("B3 满载版 Verifier 失败");

    // 2. CI 缩量版（10 轮 = 10,240 次扫描）双后端精确对拍
    let scaled_src = full_src.replace(
        "scan_desk(book.as_view(), 1000)",
        "scan_desk(book.as_view(), 10)",
    );
    assert_ne!(scaled_src, full_src, "B3 缩量替换未生效");
    let (vm_code, vm_out) = run_on_vm_capture("b3_scaled", &scaled_src);
    let (rs_code, rs_out) = run_on_rust_backend("b3_scaled", &scaled_src);
    assert_eq!(vm_code, 0);
    assert_eq!(rs_code, 0);
    let ck_vm = extract_checksum(&vm_out, "B3 vm");
    let ck_rs = extract_checksum(&rs_out, "B3 rust");
    assert_eq!(ck_vm, ck_rs, "B3 VM 与 Rust 后端校验和不一致");
}

#[test]
fn t6_04_bench_cold_start_and_harness_scripts_exist() {
    let full_src =
        std::fs::read_to_string(bench_path("bench_cold_start.jian")).expect("读取 B4 .jian 失败");
    assert!(bench_path("bench_cold_start.lua").is_file());
    assert!(bench_path("fetch_lua54.ps1").is_file());
    assert!(bench_path("fetch_lua54.sh").is_file());
    assert!(bench_path("run_benchmarks.ps1").is_file());
    assert!(bench_path("run_benchmarks.sh").is_file());

    let (vm_code, vm_out) = run_on_vm_capture("b4_cold", &full_src);
    let (rs_code, rs_out) = run_on_rust_backend("b4_cold", &full_src);
    assert_eq!(vm_code, 0);
    assert_eq!(rs_code, 0);
    assert_eq!(extract_checksum(&vm_out, "B4 vm"), "42");
    assert_eq!(extract_checksum(&rs_out, "B4 rust"), "42");
}
