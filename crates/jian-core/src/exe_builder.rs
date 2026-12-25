//! `jian build --exe` 单文件可执行体零依赖打包器（`JIAN_EXE_V1`）。
//!
//! 工作流程：
//! 1. 强制经 `verify_jbc_bytes` 与 `validate_jbc_runnable_main(..., true)` 校核载荷合法性与入口白名单效应；
//! 2. 规范化比对 `out_path` 与 `host_exe`，严禁覆写当前运行的宿主二进制；
//! 3. 对宿主二进制仅在旧尾标完整通过 SHA-256 校验时才剥离旧载荷（杜绝双尾标与误剥）；
//! 4. 通过同目录 `<name>.<pid>.<seq>.tmp` 原子落盘并 `rename`（Unix 自动设 `0o755`）。

use crate::diag::{Diagnostic, Span};
use crate::pkg::normalize_display_path;
use crate::validate_jbc_runnable_main;
use jian_vm::exe_pack::{
    encode_aot_trailer, encode_trailer, strip_verified_trailer_len, MAX_EMBEDDED_AOT_BYTES,
    MAX_EMBEDDED_JBC_BYTES, MIN_EMBEDDED_AOT_BYTES, MIN_EMBEDDED_JBC_BYTES,
};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::sha256::sha256_bytes;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static EXE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn pack_err(file: &str, detail: impl Into<String>) -> Vec<Diagnostic> {
    vec![Diagnostic::error_key(
        "E_EXE_PACK_INVALID",
        "E_EXE_PACK_INVALID.msg",
        file,
        Span::new(1, 1, 1),
    )
    .with_arg("detail", detail.into())]
}

/// 生成用于同文件判定的规范路径键（尽量解析符号链接并在 Windows 忽略 ASCII 大小写）。
fn canonical_compare_key(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let resolved = if let Ok(c) = fs::canonicalize(&abs) {
        c
    } else if let (Some(parent), Some(fname)) = (abs.parent(), abs.file_name()) {
        if let Ok(cp) = fs::canonicalize(parent) {
            cp.join(fname)
        } else {
            abs
        }
    } else {
        abs
    };
    let norm = normalize_display_path(&resolved);
    if cfg!(windows) {
        norm.to_ascii_lowercase()
    } else {
        norm
    }
}

/// 将已校验的 `.jbc` 字节流封装进宿主二进制，生成零外部依赖单文件可执行体。
pub fn build_single_file_exe(
    host_exe: &Path,
    jbc_bytes: &[u8],
    out_path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let out_disp = normalize_display_path(out_path);

    if jbc_bytes.len() < MIN_EMBEDDED_JBC_BYTES || jbc_bytes.len() > MAX_EMBEDDED_JBC_BYTES {
        return Err(pack_err(
            &out_disp,
            format!(
                "jbc payload size {} outside allowed range [{}, {}]",
                jbc_bytes.len(),
                MIN_EMBEDDED_JBC_BYTES,
                MAX_EMBEDDED_JBC_BYTES
            ),
        ));
    }

    // 打包前强制校验字节码与入口 `main` 及内置宿主白名单效应
    let verified = verify_jbc_bytes(&out_disp, jbc_bytes)?;
    validate_jbc_runnable_main(&out_disp, &verified, true)?;

    // 禁止输出路径覆盖当前运行宿主可执行文件
    if canonical_compare_key(host_exe) == canonical_compare_key(out_path) {
        return Err(pack_err(
            &out_disp,
            "output path must not overwrite the running host executable",
        ));
    }

    let host_bytes = fs::read(host_exe).map_err(|e| {
        pack_err(
            &out_disp,
            format!(
                "failed to read host executable '{}': {e}",
                normalize_display_path(host_exe)
            ),
        )
    })?;
    let clean_host_len = strip_verified_trailer_len(&host_bytes);
    let trailer = encode_trailer(jbc_bytes);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                pack_err(
                    &out_disp,
                    format!("failed to create output directory: {e}"),
                )
            })?;
        }
    }

    let seq = EXE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("jian_app");
    let tmp_name = format!("{base_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    let write_res: std::io::Result<()> = (|| {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::new(f);
        w.write_all(&host_bytes[..clean_host_len])?;
        w.write_all(jbc_bytes)?;
        w.write_all(&trailer)?;
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(pack_err(
            &out_disp,
            format!("failed to write temporary executable: {e}"),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&tmp_path);
            return Err(pack_err(
                &out_disp,
                format!("failed to set executable permissions: {e}"),
            ));
        }
    }

    if let Err(e) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(pack_err(
            &out_disp,
            format!("failed to finalize output executable: {e}"),
        ));
    }

    Ok(())
}

/// 将已校验 `.jbc` 与由根包经 `jian-jit` 预编译的 `JIAN_AOT_V1` 字节流封装进单文件可执行体（`JIAN_EXE_AOT_V1`）。
///
/// 保持 `jian-core` 零 `jian-jit` 依赖与 `#![forbid(unsafe_code)]`，在写盘前强制校验 `.jaot` 魔数、
/// 头部 `jbc_sha256` 绑定及尾部完整性摘要。
pub fn build_single_file_exe_with_aot(
    host_exe: &Path,
    jbc_bytes: &[u8],
    aot_bytes: &[u8],
    out_path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    const AOT_MAGIC: &[u8; 12] = b"JIAN_AOT_V1\0";
    let out_disp = normalize_display_path(out_path);

    if jbc_bytes.len() < MIN_EMBEDDED_JBC_BYTES || jbc_bytes.len() > MAX_EMBEDDED_JBC_BYTES {
        return Err(pack_err(
            &out_disp,
            format!(
                "jbc payload size {} outside allowed range [{}, {}]",
                jbc_bytes.len(),
                MIN_EMBEDDED_JBC_BYTES,
                MAX_EMBEDDED_JBC_BYTES
            ),
        ));
    }
    if aot_bytes.len() < MIN_EMBEDDED_AOT_BYTES || aot_bytes.len() > MAX_EMBEDDED_AOT_BYTES {
        return Err(pack_err(
            &out_disp,
            format!(
                "aot payload size {} outside allowed range [{}, {}]",
                aot_bytes.len(),
                MIN_EMBEDDED_AOT_BYTES,
                MAX_EMBEDDED_AOT_BYTES
            ),
        ));
    }
    if &aot_bytes[0..12] != AOT_MAGIC {
        return Err(pack_err(&out_disp, "aot payload missing JIAN_AOT_V1 magic"));
    }
    // 头部布局：12B magic + 4B abi_ver + 2B arch + 2B os + 32B jbc_sha256（位于 [20..52]）
    let jbc_digest = sha256_bytes(jbc_bytes);
    if aot_bytes[20..52] != jbc_digest {
        return Err(pack_err(
            &out_disp,
            "aot payload jbc_sha256 does not match embedded jbc",
        ));
    }
    let body_len = aot_bytes.len() - 32;
    if sha256_bytes(&aot_bytes[..body_len]) != aot_bytes[body_len..] {
        return Err(pack_err(
            &out_disp,
            "aot payload trailing SHA-256 mismatch",
        ));
    }

    // 打包前强制校验字节码与入口 `main` 及内置宿主白名单效应
    let verified = verify_jbc_bytes(&out_disp, jbc_bytes)?;
    validate_jbc_runnable_main(&out_disp, &verified, true)?;

    if canonical_compare_key(host_exe) == canonical_compare_key(out_path) {
        return Err(pack_err(
            &out_disp,
            "output path must not overwrite the running host executable",
        ));
    }

    let host_bytes = fs::read(host_exe).map_err(|e| {
        pack_err(
            &out_disp,
            format!(
                "failed to read host executable '{}': {e}",
                normalize_display_path(host_exe)
            ),
        )
    })?;
    let clean_host_len = strip_verified_trailer_len(&host_bytes);
    let trailer = encode_aot_trailer(jbc_bytes, aot_bytes);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                pack_err(
                    &out_disp,
                    format!("failed to create output directory: {e}"),
                )
            })?;
        }
    }

    let seq = EXE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("jian_app");
    let tmp_name = format!("{base_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    let write_res: std::io::Result<()> = (|| {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::new(f);
        w.write_all(&host_bytes[..clean_host_len])?;
        w.write_all(jbc_bytes)?;
        w.write_all(aot_bytes)?;
        w.write_all(&trailer)?;
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(pack_err(
            &out_disp,
            format!("failed to write temporary aot executable: {e}"),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&tmp_path);
            return Err(pack_err(
                &out_disp,
                format!("failed to set executable permissions: {e}"),
            ));
        }
    }

    if let Err(e) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(pack_err(
            &out_disp,
            format!("failed to finalize output aot executable: {e}"),
        ));
    }

    Ok(())
}
