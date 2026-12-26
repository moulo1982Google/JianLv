//! 单文件可执行体尾标编解码、启动探测与自重打包防误剥模块。
//!
//! 支持三种小端尾标格式：
//! 1. `JIAN_EXE_V1\0`（52B）：`[host] + [jbc] + [jbc_len(u64) + sha256(32) + magic(12)]`；
//! 2. `JIAN_EAO_V1\0`（60B）：`[host] + [jbc] + [aot] + [jbc_len(u64) + aot_len(u64) + sha256(32) + magic(12)]`；
//! 3. `JIAN_EHC_V1\0`（68B）：`[host] + [jbc] + [aot_if_any] + [cfg_bytes] + [jbc_len(u64) + aot_len(u64) + cfg_len(u32) + flags(u8) + reserved(3) + sha256(32) + magic(12)]`。
//!
//! 约束：
//! - 全程零 `unsafe`、零外部依赖；
//! - 启动探测先查 `file_len`，小于 52 字节立即返回 `Ok(None)`，绝不执行负偏移 `SeekFrom::End`；
//!   命中 `JIAN_EAO_V1\0` 但不足 60B、或命中 `JIAN_EHC_V1\0` 但不足 68B 时立即返回 `Err(E_EXE_PACK_INVALID)`；
//! - 自重打包剥离旧尾标时，仅在长度、魔数、载荷边界与 SHA-256 全部通过校验时才剥离，防止误剥常规二进制末尾偶发字节。

use crate::diag::{Diagnostic, Span};
use crate::jbc::JBC_HEADER_LEN;
use crate::sha256::{sha256_bytes, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// `JIAN_EXE_V1` 12 字节固定尾标魔数（仅内嵌 `.jbc`）。
pub const EXE_TRAILER_MAGIC: [u8; 12] = *b"JIAN_EXE_V1\0";
/// `JIAN_EXE_V1` 固定尾标字节长度：`8 (jbc_len) + 32 (jbc_sha256) + 12 (magic) = 52`。
pub const EXE_TRAILER_LEN: usize = 52;
/// `JIAN_EXE_AOT_V1` 12 字节固定尾标魔数（内嵌 `.jbc` + 预编译 `.jaot`）。
pub const EXE_AOT_TRAILER_MAGIC: [u8; 12] = *b"JIAN_EAO_V1\0";
/// `JIAN_EXE_AOT_V1` 固定尾标字节长度：`8 (jbc_len) + 8 (aot_len) + 32 (combined_sha256) + 12 (magic) = 60`。
pub const EXE_AOT_TRAILER_LEN: usize = 60;
/// `JIAN_EHC_V1` 12 字节固定尾标魔数（内嵌 `.jbc` + 可选 `.jaot` + 可选 `EmbeddedHotfixConfig`）。
pub const EXE_HOTFIX_CFG_MAGIC: [u8; 12] = *b"JIAN_EHC_V1\0";
/// `JIAN_EHC_V1` 固定尾标字节长度：`8 (jbc_len) + 8 (aot_len) + 4 (cfg_len) + 1 (flags) + 3 (reserved) + 32 (sha256) + 12 (magic) = 68`。
pub const EXE_HOTFIX_TRAILER_LEN: usize = 68;
/// 内嵌热更目标 `app_id` 最大 UTF-8 字节长度。
pub const MAX_HOTFIX_APP_ID_BYTES: usize = 128;
/// 嵌入式 `.jbc` 最小长度（等于 120 字节固定 `.jbc` 文件头）。
pub const MIN_EMBEDDED_JBC_BYTES: usize = JBC_HEADER_LEN;
/// 嵌入式 `.jbc` 最大允许长度（64 MiB 防 OOM 上限）。
pub const MAX_EMBEDDED_JBC_BYTES: usize = 64 * 1024 * 1024;
/// 嵌入式 `.jaot` 最小长度（固定头 + 尾校验不少于 128 字节）。
pub const MIN_EMBEDDED_AOT_BYTES: usize = 128;
/// 嵌入式 `.jaot` 最大允许长度（64 MiB 防 OOM 上限）。
pub const MAX_EMBEDDED_AOT_BYTES: usize = 64 * 1024 * 1024;

/// 单文件可执行体尾部嵌入载荷枚举（区分纯 `.jbc` 与 `.jbc + .jaot` 双载荷）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbeddedPayload {
    JbcOnly(Vec<u8>),
    JbcAndAot { jbc: Vec<u8>, aot: Vec<u8> },
}

/// 单文件可执行体切片视图版嵌入载荷枚举（零拷贝解析）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddedPayloadRef<'a> {
    JbcOnly(&'a [u8]),
    JbcAndAot { jbc: &'a [u8], aot: &'a [u8] },
}

/// 编译期焊死于单文件可执行体尾标中的只读热更信任配置。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedHotfixConfig {
    pub pubkey: [u8; 32],
    pub app_id: String,
}

/// 完整单文件可执行体嵌入包（包含核心执行载荷及可选热更信任配置）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedBundle {
    pub payload: EmbeddedPayload,
    pub hotfix: Option<EmbeddedHotfixConfig>,
}

/// 零拷贝切片视图版单文件可执行体嵌入包。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedBundleRef<'a> {
    pub payload: EmbeddedPayloadRef<'a>,
    pub hotfix: Option<EmbeddedHotfixConfig>,
}

fn exe_pack_err(file: &str, detail: impl Into<String>) -> Box<Diagnostic> {
    Box::new(
        Diagnostic::error_key(
            "E_EXE_PACK_INVALID",
            "E_EXE_PACK_INVALID.msg",
            file,
            Span::new(1, 1, 1),
        )
        .with_arg("detail", detail.into()),
    )
}

fn validate_cfg_app_id(app_id: &str) -> Result<(), String> {
    if app_id.is_empty() || app_id.len() > MAX_HOTFIX_APP_ID_BYTES {
        return Err(format!(
            "hotfix app_id length {} must be in 1..={}",
            app_id.len(),
            MAX_HOTFIX_APP_ID_BYTES
        ));
    }
    if app_id
        .as_bytes()
        .iter()
        .any(|&b| b == 0 || b == b'/' || b == b'\\')
    {
        return Err("hotfix app_id must not contain NUL, '/', or '\\'".to_string());
    }
    Ok(())
}

/// 将 `EmbeddedHotfixConfig` 编码为确定性小端字节块：`pubkey(32) + app_id_len(u16 LE) + app_id(UTF-8)`。
pub fn encode_hotfix_cfg_bytes(
    file_label: &str,
    cfg: &EmbeddedHotfixConfig,
) -> Result<Vec<u8>, Box<Diagnostic>> {
    if let Err(msg) = validate_cfg_app_id(&cfg.app_id) {
        return Err(exe_pack_err(file_label, msg));
    }
    let app_bytes = cfg.app_id.as_bytes();
    let mut out = Vec::with_capacity(34 + app_bytes.len());
    out.extend_from_slice(&cfg.pubkey);
    out.extend_from_slice(&(app_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(app_bytes);
    Ok(out)
}

fn decode_hotfix_cfg_bytes(
    file_label: &str,
    cfg_bytes: &[u8],
) -> Result<EmbeddedHotfixConfig, Box<Diagnostic>> {
    if cfg_bytes.len() < 35 || cfg_bytes.len() > 34 + MAX_HOTFIX_APP_ID_BYTES {
        return Err(exe_pack_err(
            file_label,
            format!("invalid embedded hotfix config length {}", cfg_bytes.len()),
        ));
    }
    let mut pubkey = [0u8; 32];
    pubkey.copy_from_slice(&cfg_bytes[0..32]);
    let app_id_len = u16::from_le_bytes([cfg_bytes[32], cfg_bytes[33]]) as usize;
    if !(1..=MAX_HOTFIX_APP_ID_BYTES).contains(&app_id_len) || 34 + app_id_len != cfg_bytes.len() {
        return Err(exe_pack_err(
            file_label,
            format!(
                "embedded hotfix config app_id_len={} mismatches cfg_len={}",
                app_id_len,
                cfg_bytes.len()
            ),
        ));
    }
    let app_id = std::str::from_utf8(&cfg_bytes[34..])
        .map_err(|_| exe_pack_err(file_label, "embedded hotfix app_id is not valid UTF-8"))?;
    if let Err(msg) = validate_cfg_app_id(app_id) {
        return Err(exe_pack_err(file_label, msg));
    }
    Ok(EmbeddedHotfixConfig {
        pubkey,
        app_id: app_id.to_string(),
    })
}

/// 根据 `.jbc` 载荷字节生成 52 字节小端 `JIAN_EXE_V1` 尾标。
pub fn encode_trailer(jbc_bytes: &[u8]) -> [u8; EXE_TRAILER_LEN] {
    let mut out = [0u8; EXE_TRAILER_LEN];
    out[0..8].copy_from_slice(&(jbc_bytes.len() as u64).to_le_bytes());
    out[8..40].copy_from_slice(&sha256_bytes(jbc_bytes));
    out[40..52].copy_from_slice(&EXE_TRAILER_MAGIC);
    out
}

/// 根据 `.jbc` 与 `.jaot` 双载荷字节生成 60 字节小端 `JIAN_EXE_AOT_V1` 尾标。
pub fn encode_aot_trailer(jbc_bytes: &[u8], aot_bytes: &[u8]) -> [u8; EXE_AOT_TRAILER_LEN] {
    let mut hasher = Sha256::new();
    hasher.update(jbc_bytes);
    hasher.update(aot_bytes);
    let digest = hasher.finalize();

    let mut out = [0u8; EXE_AOT_TRAILER_LEN];
    out[0..8].copy_from_slice(&(jbc_bytes.len() as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(aot_bytes.len() as u64).to_le_bytes());
    out[16..48].copy_from_slice(&digest);
    out[48..60].copy_from_slice(&EXE_AOT_TRAILER_MAGIC);
    out
}

/// 生成 `JIAN_EHC_V1\0` 68 字节固定尾标：覆盖 `jbc || aot_if_any || cfg_bytes`。
pub fn encode_hotfix_bundle_trailer(
    jbc_bytes: &[u8],
    aot_bytes: Option<&[u8]>,
    cfg_bytes: Option<&[u8]>,
) -> [u8; EXE_HOTFIX_TRAILER_LEN] {
    let aot = aot_bytes.unwrap_or(&[]);
    let cfg = cfg_bytes.unwrap_or(&[]);

    let mut hasher = Sha256::new();
    hasher.update(jbc_bytes);
    hasher.update(aot);
    hasher.update(cfg);
    let digest = hasher.finalize();

    let mut flags: u8 = 0;
    if !aot.is_empty() {
        flags |= 0b01;
    }
    if !cfg.is_empty() {
        flags |= 0b10;
    }

    let mut out = [0u8; EXE_HOTFIX_TRAILER_LEN];
    out[0..8].copy_from_slice(&(jbc_bytes.len() as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(aot.len() as u64).to_le_bytes());
    out[16..20].copy_from_slice(&(cfg.len() as u32).to_le_bytes());
    out[20] = flags;
    out[21..24].copy_from_slice(&[0u8; 3]);
    out[24..56].copy_from_slice(&digest);
    out[56..68].copy_from_slice(&EXE_HOTFIX_CFG_MAGIC);
    out
}

/// 将宿主纯净前缀、`.jbc`、可选 `.jaot` 与可选 `EmbeddedHotfixConfig` 打包为完整单文件可执行字节流。
pub fn pack_exe_with_bundle(
    file_label: &str,
    clean_host_bytes: &[u8],
    jbc_bytes: &[u8],
    aot_bytes: Option<&[u8]>,
    hotfix: Option<&EmbeddedHotfixConfig>,
) -> Result<Vec<u8>, Box<Diagnostic>> {
    if jbc_bytes.len() < MIN_EMBEDDED_JBC_BYTES || jbc_bytes.len() > MAX_EMBEDDED_JBC_BYTES {
        return Err(exe_pack_err(
            file_label,
            format!(
                "jbc payload size {} outside allowed range [{}, {}]",
                jbc_bytes.len(),
                MIN_EMBEDDED_JBC_BYTES,
                MAX_EMBEDDED_JBC_BYTES
            ),
        ));
    }
    if let Some(aot) = aot_bytes {
        if aot.len() < MIN_EMBEDDED_AOT_BYTES || aot.len() > MAX_EMBEDDED_AOT_BYTES {
            return Err(exe_pack_err(
                file_label,
                format!(
                    "aot payload size {} outside allowed range [{}, {}]",
                    aot.len(),
                    MIN_EMBEDDED_AOT_BYTES,
                    MAX_EMBEDDED_AOT_BYTES
                ),
            ));
        }
    }

    let cfg_bytes = match hotfix {
        Some(cfg) => Some(encode_hotfix_cfg_bytes(file_label, cfg)?),
        None => None,
    };

    let mut out = Vec::with_capacity(
        clean_host_bytes.len()
            + jbc_bytes.len()
            + aot_bytes.map_or(0, |a| a.len())
            + cfg_bytes.as_ref().map_or(0, |c| c.len())
            + EXE_HOTFIX_TRAILER_LEN,
    );
    out.extend_from_slice(clean_host_bytes);
    out.extend_from_slice(jbc_bytes);
    if let Some(aot) = aot_bytes {
        out.extend_from_slice(aot);
    }

    match (aot_bytes, cfg_bytes.as_deref()) {
        (_, Some(cfg)) => {
            out.extend_from_slice(cfg);
            let trailer = encode_hotfix_bundle_trailer(jbc_bytes, aot_bytes, Some(cfg));
            out.extend_from_slice(&trailer);
        }
        (Some(aot), None) => {
            out.extend_from_slice(&encode_aot_trailer(jbc_bytes, aot));
        }
        (None, None) => {
            out.extend_from_slice(&encode_trailer(jbc_bytes));
        }
    }
    Ok(out)
}

/// 校验 `JIAN_EXE_V1` 尾标载荷长度是否落入合法区间 `[120, min(64 MiB, total_len - 52)]`。
fn validate_trailer_payload_len(total_len: u64, jbc_len: u64) -> Option<usize> {
    let avail = total_len.checked_sub(EXE_TRAILER_LEN as u64)?;
    if jbc_len < MIN_EMBEDDED_JBC_BYTES as u64
        || jbc_len > MAX_EMBEDDED_JBC_BYTES as u64
        || jbc_len > avail
    {
        return None;
    }
    usize::try_from(jbc_len).ok()
}

/// 校验 `JIAN_EXE_AOT_V1` 双载荷长度是否合法且总和不超过 `total_len - 60`（防整数溢出与下溢）。
fn validate_aot_trailer_lens(
    total_len: u64,
    jbc_len: u64,
    aot_len: u64,
) -> Option<(usize, usize)> {
    let avail = total_len.checked_sub(EXE_AOT_TRAILER_LEN as u64)?;
    if jbc_len < MIN_EMBEDDED_JBC_BYTES as u64 || jbc_len > MAX_EMBEDDED_JBC_BYTES as u64 {
        return None;
    }
    if aot_len < MIN_EMBEDDED_AOT_BYTES as u64 || aot_len > MAX_EMBEDDED_AOT_BYTES as u64 {
        return None;
    }
    let combined = jbc_len.checked_add(aot_len)?;
    if combined > avail {
        return None;
    }
    Some((usize::try_from(jbc_len).ok()?, usize::try_from(aot_len).ok()?))
}

/// 校验 `JIAN_EHC_V1` 三段载荷长度与标志位，返回 `(jbc_len, aot_len, cfg_len)`。
fn validate_hotfix_bundle_lens(
    total_len: u64,
    jbc_len: u64,
    aot_len: u64,
    cfg_len: u32,
    flags: u8,
    reserved: &[u8],
) -> Result<(usize, usize, usize), String> {
    if reserved != [0u8; 3] {
        return Err("JIAN_EHC_V1 reserved bytes must be zero".to_string());
    }
    if (flags & !0b11) != 0 {
        return Err(format!("JIAN_EHC_V1 contains unknown flags 0x{flags:02x}"));
    }
    let has_aot = (flags & 0b01) != 0;
    let has_hotfix = (flags & 0b10) != 0;
    if has_aot != (aot_len > 0) {
        return Err(format!(
            "JIAN_EHC_V1 has_aot flag ({has_aot}) conflicts with aot_len ({aot_len})"
        ));
    }
    if has_hotfix != (cfg_len > 0) {
        return Err(format!(
            "JIAN_EHC_V1 has_hotfix flag ({has_hotfix}) conflicts with cfg_len ({cfg_len})"
        ));
    }

    let avail = total_len
        .checked_sub(EXE_HOTFIX_TRAILER_LEN as u64)
        .ok_or_else(|| "truncated JIAN_EHC_V1 trailer".to_string())?;
    if jbc_len < MIN_EMBEDDED_JBC_BYTES as u64 || jbc_len > MAX_EMBEDDED_JBC_BYTES as u64 {
        return Err(format!(
            "embedded jbc length {jbc_len} out of valid bounds (file size {total_len})"
        ));
    }
    if has_aot && (aot_len < MIN_EMBEDDED_AOT_BYTES as u64 || aot_len > MAX_EMBEDDED_AOT_BYTES as u64)
    {
        return Err(format!(
            "embedded aot length {aot_len} out of valid bounds (file size {total_len})"
        ));
    }
    if has_hotfix
        && (cfg_len < 35 || cfg_len > (34 + MAX_HOTFIX_APP_ID_BYTES) as u32)
    {
        return Err(format!(
            "embedded hotfix config length {cfg_len} out of valid bounds"
        ));
    }

    let combined = jbc_len
        .checked_add(aot_len)
        .and_then(|v| v.checked_add(cfg_len as u64))
        .ok_or_else(|| "embedded bundle lengths overflow u64".to_string())?;
    if combined > avail {
        return Err(format!(
            "embedded bundle total length {combined} exceeds available payload bytes {avail}"
        ));
    }

    let jbc_sz = usize::try_from(jbc_len).map_err(|_| "jbc_len overflows usize".to_string())?;
    let aot_sz = usize::try_from(aot_len).map_err(|_| "aot_len overflows usize".to_string())?;
    let cfg_sz = cfg_len as usize;
    Ok((jbc_sz, aot_sz, cfg_sz))
}

/// 从内存字节切片统一探测并验证 `JIAN_EXE_V1`、`JIAN_EAO_V1` 或 `JIAN_EHC_V1` 完整嵌入包。
///
/// 防下溢规则：
/// - `bytes.len() < 52` 立即返回 `Ok(None)`；
/// - 命中 `JIAN_EAO_V1\0` 但 `bytes.len() < 60` 立即返回 `Err(E_EXE_PACK_INVALID)`；
/// - 命中 `JIAN_EHC_V1\0` 但 `bytes.len() < 68` 立即返回 `Err(E_EXE_PACK_INVALID)`。
pub fn parse_embedded_bundle_from_slice<'a>(
    file_label: &str,
    bytes: &'a [u8],
) -> Result<Option<EmbeddedBundleRef<'a>>, Box<Diagnostic>> {
    if bytes.len() < EXE_TRAILER_LEN {
        return Ok(None);
    }
    let magic = &bytes[bytes.len() - 12..];
    if magic == EXE_TRAILER_MAGIC {
        let trailer = &bytes[bytes.len() - EXE_TRAILER_LEN..];
        let mut len_buf = [0u8; 8];
        len_buf.copy_from_slice(&trailer[0..8]);
        let jbc_len_u64 = u64::from_le_bytes(len_buf);
        let Some(jbc_len) = validate_trailer_payload_len(bytes.len() as u64, jbc_len_u64) else {
            return Err(exe_pack_err(
                file_label,
                format!(
                    "embedded jbc length {} out of valid bounds (file size {})",
                    jbc_len_u64,
                    bytes.len()
                ),
            ));
        };
        let payload_end = bytes.len() - EXE_TRAILER_LEN;
        let payload_start = payload_end - jbc_len;
        let payload = &bytes[payload_start..payload_end];
        if sha256_bytes(payload) != trailer[8..40] {
            return Err(exe_pack_err(
                file_label,
                "embedded jbc payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedBundleRef {
            payload: EmbeddedPayloadRef::JbcOnly(payload),
            hotfix: None,
        }));
    }
    if magic == EXE_AOT_TRAILER_MAGIC {
        if bytes.len() < EXE_AOT_TRAILER_LEN {
            return Err(exe_pack_err(
                file_label,
                format!(
                    "truncated JIAN_EAO_V1 trailer (file size {} < {})",
                    bytes.len(),
                    EXE_AOT_TRAILER_LEN
                ),
            ));
        }
        let trailer = &bytes[bytes.len() - EXE_AOT_TRAILER_LEN..];
        let mut jbc_len_buf = [0u8; 8];
        jbc_len_buf.copy_from_slice(&trailer[0..8]);
        let mut aot_len_buf = [0u8; 8];
        aot_len_buf.copy_from_slice(&trailer[8..16]);
        let jbc_len_u64 = u64::from_le_bytes(jbc_len_buf);
        let aot_len_u64 = u64::from_le_bytes(aot_len_buf);
        let Some((jbc_len, aot_len)) =
            validate_aot_trailer_lens(bytes.len() as u64, jbc_len_u64, aot_len_u64)
        else {
            return Err(exe_pack_err(
                file_label,
                format!(
                    "embedded aot payload lengths (jbc={}, aot={}) out of valid bounds (file size {})",
                    jbc_len_u64,
                    aot_len_u64,
                    bytes.len()
                ),
            ));
        };
        let payload_end = bytes.len() - EXE_AOT_TRAILER_LEN;
        let aot_start = payload_end - aot_len;
        let jbc_start = aot_start - jbc_len;
        let jbc = &bytes[jbc_start..aot_start];
        let aot = &bytes[aot_start..payload_end];
        let mut hasher = Sha256::new();
        hasher.update(jbc);
        hasher.update(aot);
        if hasher.finalize() != trailer[16..48] {
            return Err(exe_pack_err(
                file_label,
                "embedded jbc+aot payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedBundleRef {
            payload: EmbeddedPayloadRef::JbcAndAot { jbc, aot },
            hotfix: None,
        }));
    }
    if magic == EXE_HOTFIX_CFG_MAGIC {
        if bytes.len() < EXE_HOTFIX_TRAILER_LEN {
            return Err(exe_pack_err(
                file_label,
                format!(
                    "truncated JIAN_EHC_V1 trailer (file size {} < {})",
                    bytes.len(),
                    EXE_HOTFIX_TRAILER_LEN
                ),
            ));
        }
        let trailer = &bytes[bytes.len() - EXE_HOTFIX_TRAILER_LEN..];
        let mut jbc_len_buf = [0u8; 8];
        jbc_len_buf.copy_from_slice(&trailer[0..8]);
        let mut aot_len_buf = [0u8; 8];
        aot_len_buf.copy_from_slice(&trailer[8..16]);
        let mut cfg_len_buf = [0u8; 4];
        cfg_len_buf.copy_from_slice(&trailer[16..20]);
        let jbc_len_u64 = u64::from_le_bytes(jbc_len_buf);
        let aot_len_u64 = u64::from_le_bytes(aot_len_buf);
        let cfg_len_u32 = u32::from_le_bytes(cfg_len_buf);
        let flags = trailer[20];
        let reserved = &trailer[21..24];

        let (jbc_len, aot_len, cfg_len) = validate_hotfix_bundle_lens(
            bytes.len() as u64,
            jbc_len_u64,
            aot_len_u64,
            cfg_len_u32,
            flags,
            reserved,
        )
        .map_err(|msg| exe_pack_err(file_label, msg))?;

        let payload_end = bytes.len() - EXE_HOTFIX_TRAILER_LEN;
        let cfg_start = payload_end - cfg_len;
        let aot_start = cfg_start - aot_len;
        let jbc_start = aot_start - jbc_len;

        let jbc = &bytes[jbc_start..aot_start];
        let aot = &bytes[aot_start..cfg_start];
        let cfg_bytes = &bytes[cfg_start..payload_end];

        let mut hasher = Sha256::new();
        hasher.update(jbc);
        hasher.update(aot);
        hasher.update(cfg_bytes);
        if hasher.finalize() != trailer[24..56] {
            return Err(exe_pack_err(
                file_label,
                "embedded bundle payload SHA-256 mismatch",
            ));
        }

        let hotfix = if cfg_len > 0 {
            Some(decode_hotfix_cfg_bytes(file_label, cfg_bytes)?)
        } else {
            None
        };
        let payload = if aot_len > 0 {
            EmbeddedPayloadRef::JbcAndAot { jbc, aot }
        } else {
            EmbeddedPayloadRef::JbcOnly(jbc)
        };
        return Ok(Some(EmbeddedBundleRef { payload, hotfix }));
    }
    Ok(None)
}

/// 从内存字节切片探测并验证核心执行载荷（兼容 `JIAN_EXE_V1`、`JIAN_EAO_V1` 与 `JIAN_EHC_V1`）。
pub fn parse_embedded_payload_from_slice<'a>(
    file_label: &str,
    bytes: &'a [u8],
) -> Result<Option<EmbeddedPayloadRef<'a>>, Box<Diagnostic>> {
    Ok(parse_embedded_bundle_from_slice(file_label, bytes)?.map(|b| b.payload))
}

/// 兼容 Step 2B 接口：从内存切片仅探测并验证嵌入 `.jbc` 载荷。
pub fn parse_embedded_jbc_from_slice<'a>(
    file_label: &str,
    bytes: &'a [u8],
) -> Result<Option<&'a [u8]>, Box<Diagnostic>> {
    match parse_embedded_payload_from_slice(file_label, bytes)? {
        Some(EmbeddedPayloadRef::JbcOnly(jbc)) => Ok(Some(jbc)),
        Some(EmbeddedPayloadRef::JbcAndAot { jbc, .. }) => Ok(Some(jbc)),
        None => Ok(None),
    }
}

/// 在可执行文件启动入口执行 O(1) 尾部探测：支持 `JIAN_EXE_V1`、`JIAN_EAO_V1` 与 `JIAN_EHC_V1` 三种尾标并严格防下溢。
pub fn try_extract_embedded_bundle(
    exe_path: &Path,
) -> Result<Option<EmbeddedBundle>, Box<Diagnostic>> {
    let label = exe_path.to_string_lossy().replace('\\', "/");
    let mut f = File::open(exe_path)
        .map_err(|e| exe_pack_err(&label, format!("failed to open executable: {e}")))?;
    let file_len = f
        .metadata()
        .map_err(|e| exe_pack_err(&label, format!("failed to stat executable: {e}")))?
        .len();
    if file_len < EXE_TRAILER_LEN as u64 {
        return Ok(None);
    }

    // 先读取末尾 12 字节魔数，按尾标类型精确计算起始偏移，杜绝无符号下溢
    f.seek(SeekFrom::Start(file_len - 12))
        .map_err(|e| exe_pack_err(&label, format!("failed to seek trailer magic: {e}")))?;
    let mut magic = [0u8; 12];
    f.read_exact(&mut magic)
        .map_err(|e| exe_pack_err(&label, format!("failed to read trailer magic: {e}")))?;

    if magic == EXE_TRAILER_MAGIC {
        let trailer_pos = file_len - EXE_TRAILER_LEN as u64;
        f.seek(SeekFrom::Start(trailer_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek trailer: {e}")))?;
        let mut trailer = [0u8; EXE_TRAILER_LEN];
        f.read_exact(&mut trailer)
            .map_err(|e| exe_pack_err(&label, format!("failed to read trailer: {e}")))?;

        let mut len_buf = [0u8; 8];
        len_buf.copy_from_slice(&trailer[0..8]);
        let jbc_len_u64 = u64::from_le_bytes(len_buf);
        let Some(jbc_len) = validate_trailer_payload_len(file_len, jbc_len_u64) else {
            return Err(exe_pack_err(
                &label,
                format!(
                    "embedded jbc length {} out of valid bounds (file size {})",
                    jbc_len_u64, file_len
                ),
            ));
        };

        let payload_pos = trailer_pos - jbc_len_u64;
        f.seek(SeekFrom::Start(payload_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek payload: {e}")))?;
        let mut payload = vec![0u8; jbc_len];
        f.read_exact(&mut payload)
            .map_err(|e| exe_pack_err(&label, format!("failed to read payload: {e}")))?;

        if sha256_bytes(&payload) != trailer[8..40] {
            return Err(exe_pack_err(
                &label,
                "embedded jbc payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedBundle {
            payload: EmbeddedPayload::JbcOnly(payload),
            hotfix: None,
        }));
    }

    if magic == EXE_AOT_TRAILER_MAGIC {
        if file_len < EXE_AOT_TRAILER_LEN as u64 {
            return Err(exe_pack_err(
                &label,
                format!(
                    "truncated JIAN_EAO_V1 trailer (file size {} < {})",
                    file_len, EXE_AOT_TRAILER_LEN
                ),
            ));
        }
        let trailer_pos = file_len - EXE_AOT_TRAILER_LEN as u64;
        f.seek(SeekFrom::Start(trailer_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek aot trailer: {e}")))?;
        let mut trailer = [0u8; EXE_AOT_TRAILER_LEN];
        f.read_exact(&mut trailer)
            .map_err(|e| exe_pack_err(&label, format!("failed to read aot trailer: {e}")))?;

        let mut jbc_len_buf = [0u8; 8];
        jbc_len_buf.copy_from_slice(&trailer[0..8]);
        let mut aot_len_buf = [0u8; 8];
        aot_len_buf.copy_from_slice(&trailer[8..16]);
        let jbc_len_u64 = u64::from_le_bytes(jbc_len_buf);
        let aot_len_u64 = u64::from_le_bytes(aot_len_buf);
        let Some((jbc_len, aot_len)) =
            validate_aot_trailer_lens(file_len, jbc_len_u64, aot_len_u64)
        else {
            return Err(exe_pack_err(
                &label,
                format!(
                    "embedded aot payload lengths (jbc={}, aot={}) out of valid bounds (file size {})",
                    jbc_len_u64, aot_len_u64, file_len
                ),
            ));
        };

        let payload_pos = trailer_pos - (jbc_len_u64 + aot_len_u64);
        f.seek(SeekFrom::Start(payload_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek aot payload: {e}")))?;
        let mut jbc = vec![0u8; jbc_len];
        f.read_exact(&mut jbc)
            .map_err(|e| exe_pack_err(&label, format!("failed to read embedded jbc: {e}")))?;
        let mut aot = vec![0u8; aot_len];
        f.read_exact(&mut aot)
            .map_err(|e| exe_pack_err(&label, format!("failed to read embedded aot: {e}")))?;

        let mut hasher = Sha256::new();
        hasher.update(&jbc);
        hasher.update(&aot);
        if hasher.finalize() != trailer[16..48] {
            return Err(exe_pack_err(
                &label,
                "embedded jbc+aot payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedBundle {
            payload: EmbeddedPayload::JbcAndAot { jbc, aot },
            hotfix: None,
        }));
    }

    if magic == EXE_HOTFIX_CFG_MAGIC {
        if file_len < EXE_HOTFIX_TRAILER_LEN as u64 {
            return Err(exe_pack_err(
                &label,
                format!(
                    "truncated JIAN_EHC_V1 trailer (file size {} < {})",
                    file_len, EXE_HOTFIX_TRAILER_LEN
                ),
            ));
        }
        let trailer_pos = file_len - EXE_HOTFIX_TRAILER_LEN as u64;
        f.seek(SeekFrom::Start(trailer_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek bundle trailer: {e}")))?;
        let mut trailer = [0u8; EXE_HOTFIX_TRAILER_LEN];
        f.read_exact(&mut trailer)
            .map_err(|e| exe_pack_err(&label, format!("failed to read bundle trailer: {e}")))?;

        let mut jbc_len_buf = [0u8; 8];
        jbc_len_buf.copy_from_slice(&trailer[0..8]);
        let mut aot_len_buf = [0u8; 8];
        aot_len_buf.copy_from_slice(&trailer[8..16]);
        let mut cfg_len_buf = [0u8; 4];
        cfg_len_buf.copy_from_slice(&trailer[16..20]);
        let jbc_len_u64 = u64::from_le_bytes(jbc_len_buf);
        let aot_len_u64 = u64::from_le_bytes(aot_len_buf);
        let cfg_len_u32 = u32::from_le_bytes(cfg_len_buf);
        let flags = trailer[20];
        let reserved = &trailer[21..24];

        let (jbc_len, aot_len, cfg_len) = validate_hotfix_bundle_lens(
            file_len,
            jbc_len_u64,
            aot_len_u64,
            cfg_len_u32,
            flags,
            reserved,
        )
        .map_err(|msg| exe_pack_err(&label, msg))?;

        let total_payload_u64 = jbc_len_u64 + aot_len_u64 + (cfg_len_u32 as u64);
        let payload_pos = trailer_pos - total_payload_u64;
        f.seek(SeekFrom::Start(payload_pos))
            .map_err(|e| exe_pack_err(&label, format!("failed to seek bundle payload: {e}")))?;

        let mut jbc = vec![0u8; jbc_len];
        f.read_exact(&mut jbc)
            .map_err(|e| exe_pack_err(&label, format!("failed to read embedded jbc: {e}")))?;
        let mut aot = vec![0u8; aot_len];
        if aot_len > 0 {
            f.read_exact(&mut aot)
                .map_err(|e| exe_pack_err(&label, format!("failed to read embedded aot: {e}")))?;
        }
        let mut cfg_bytes = vec![0u8; cfg_len];
        if cfg_len > 0 {
            f.read_exact(&mut cfg_bytes).map_err(|e| {
                exe_pack_err(&label, format!("failed to read embedded hotfix config: {e}"))
            })?;
        }

        let mut hasher = Sha256::new();
        hasher.update(&jbc);
        hasher.update(&aot);
        hasher.update(&cfg_bytes);
        if hasher.finalize() != trailer[24..56] {
            return Err(exe_pack_err(
                &label,
                "embedded bundle payload SHA-256 mismatch",
            ));
        }

        let hotfix = if cfg_len > 0 {
            Some(decode_hotfix_cfg_bytes(&label, &cfg_bytes)?)
        } else {
            None
        };
        let payload = if aot_len > 0 {
            EmbeddedPayload::JbcAndAot { jbc, aot }
        } else {
            EmbeddedPayload::JbcOnly(jbc)
        };
        return Ok(Some(EmbeddedBundle { payload, hotfix }));
    }

    Ok(None)
}

/// 在可执行文件启动入口执行 O(1) 尾部探测：返回核心执行载荷（兼容 `JIAN_EXE_V1`、`JIAN_EAO_V1` 与 `JIAN_EHC_V1`）。
pub fn try_extract_embedded_payload(
    exe_path: &Path,
) -> Result<Option<EmbeddedPayload>, Box<Diagnostic>> {
    Ok(try_extract_embedded_bundle(exe_path)?.map(|b| b.payload))
}

/// 兼容 Step 2B 接口：启动入口仅提取嵌入 `.jbc`（若为 AOT 双载荷则返回其中的 `.jbc`）。
pub fn try_extract_embedded_jbc(exe_path: &Path) -> Result<Option<Vec<u8>>, Box<Diagnostic>> {
    match try_extract_embedded_payload(exe_path)? {
        Some(EmbeddedPayload::JbcOnly(jbc)) => Ok(Some(jbc)),
        Some(EmbeddedPayload::JbcAndAot { jbc, .. }) => Ok(Some(jbc)),
        None => Ok(None),
    }
}

/// 计算宿主二进制剥离已验证旧 `JIAN_EXE_V1` / `JIAN_EAO_V1` / `JIAN_EHC_V1` 尾标后的纯净前缀长度。
///
/// 仅当魔数、载荷长度区间与 SHA-256 全部通过校验时才剥离，防止误剥常规二进制末尾偶发字节。
pub fn strip_verified_trailer_len(host_bytes: &[u8]) -> usize {
    if host_bytes.len() < EXE_TRAILER_LEN + MIN_EMBEDDED_JBC_BYTES {
        return host_bytes.len();
    }
    match parse_embedded_bundle_from_slice("<host>", host_bytes) {
        Ok(Some(bundle)) => {
            let magic = &host_bytes[host_bytes.len() - 12..];
            let payload_len = match bundle.payload {
                EmbeddedPayloadRef::JbcOnly(jbc) => jbc.len(),
                EmbeddedPayloadRef::JbcAndAot { jbc, aot } => jbc.len() + aot.len(),
            };
            let (trailer_len, cfg_len) = if magic == EXE_HOTFIX_CFG_MAGIC {
                let c_len = bundle.hotfix.as_ref().map_or(0, |c| 34 + c.app_id.len());
                (EXE_HOTFIX_TRAILER_LEN, c_len)
            } else if magic == EXE_AOT_TRAILER_MAGIC {
                (EXE_AOT_TRAILER_LEN, 0)
            } else {
                (EXE_TRAILER_LEN, 0)
            };
            host_bytes.len() - trailer_len - payload_len - cfg_len
        }
        Ok(None) | Err(_) => host_bytes.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_test_file(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "jian_exe_pack_{tag}_{}_{}.bin",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn ehc_v1_roundtrip_jbc_and_aot_with_hotfix_cfg_and_strip() {
        let host = vec![0x90u8; 96];
        let jbc = vec![0x11u8; 160];
        let aot = vec![0x22u8; 200];
        let cfg = EmbeddedHotfixConfig {
            pubkey: [0x5au8; 32],
            app_id: "com.jian.desktop_demo".to_string(),
        };

        let packed_jbc_only =
            pack_exe_with_bundle("<test>", &host, &jbc, None, Some(&cfg)).unwrap();
        assert_eq!(strip_verified_trailer_len(&packed_jbc_only), host.len());
        let parsed = parse_embedded_bundle_from_slice("<test>", &packed_jbc_only)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.payload, EmbeddedPayloadRef::JbcOnly(&jbc));
        assert_eq!(parsed.hotfix, Some(cfg.clone()));

        let packed_aot =
            pack_exe_with_bundle("<test>", &host, &jbc, Some(&aot), Some(&cfg)).unwrap();
        assert_eq!(strip_verified_trailer_len(&packed_aot), host.len());
        let parsed_aot = parse_embedded_bundle_from_slice("<test>", &packed_aot)
            .unwrap()
            .unwrap();
        assert_eq!(
            parsed_aot.payload,
            EmbeddedPayloadRef::JbcAndAot {
                jbc: &jbc,
                aot: &aot
            }
        );
        assert_eq!(parsed_aot.hotfix, Some(cfg.clone()));

        // 文件路径读取验证
        let tmp = tmp_test_file("ehc_roundtrip");
        fs::write(&tmp, &packed_aot).unwrap();
        let disk_bundle = try_extract_embedded_bundle(&tmp).unwrap().unwrap();
        assert_eq!(
            disk_bundle,
            EmbeddedBundle {
                payload: EmbeddedPayload::JbcAndAot {
                    jbc: jbc.clone(),
                    aot: aot.clone()
                },
                hotfix: Some(cfg),
            }
        );
        assert_eq!(
            try_extract_embedded_payload(&tmp).unwrap(),
            Some(EmbeddedPayload::JbcAndAot { jbc, aot })
        );
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn ehc_v1_rejects_truncation_52_to_67_and_bad_invariants() {
        // 52..=67B 命中 JIAN_EHC_V1\0 必返回 Err(E_EXE_PACK_INVALID) 且绝不下溢
        for len in 52usize..=67 {
            let mut buf = vec![0u8; len];
            buf[len - 12..].copy_from_slice(&EXE_HOTFIX_CFG_MAGIC);
            let err = parse_embedded_bundle_from_slice("<trunc>", &buf).unwrap_err();
            assert_eq!(err.code, "E_EXE_PACK_INVALID");
            assert_eq!(strip_verified_trailer_len(&buf), buf.len());
        }

        // 合法基线包篡改 reserved / flags / app_id 含斜杠均被拒
        let host = vec![0x77u8; 64];
        let jbc = vec![0x33u8; 150];
        let cfg = EmbeddedHotfixConfig {
            pubkey: [0x12u8; 32],
            app_id: "orders_svc".to_string(),
        };
        let mut packed = pack_exe_with_bundle("<test>", &host, &jbc, None, Some(&cfg)).unwrap();

        // 篡改 reserved 非零
        let mut bad_res = packed.clone();
        let t_off = bad_res.len() - EXE_HOTFIX_TRAILER_LEN;
        bad_res[t_off + 21] = 1;
        assert_eq!(
            parse_embedded_bundle_from_slice("<bad_res>", &bad_res)
                .unwrap_err()
                .code,
            "E_EXE_PACK_INVALID"
        );

        // 篡改未知 flags bit2
        let mut bad_flags = packed.clone();
        bad_flags[t_off + 20] |= 0b100;
        assert_eq!(
            parse_embedded_bundle_from_slice("<bad_flags>", &bad_flags)
                .unwrap_err()
                .code,
            "E_EXE_PACK_INVALID"
        );

        // 篡改 has_aot=1 但 aot_len==0
        let mut bad_aot_flag = packed.clone();
        bad_aot_flag[t_off + 20] |= 0b01;
        assert_eq!(
            parse_embedded_bundle_from_slice("<bad_aot_flag>", &bad_aot_flag)
                .unwrap_err()
                .code,
            "E_EXE_PACK_INVALID"
        );

        // 篡改载荷任一字节触发 SHA-256 失配
        packed[host.len() + 5] ^= 0xff;
        assert_eq!(
            parse_embedded_bundle_from_slice("<bad_sha>", &packed)
                .unwrap_err()
                .code,
            "E_EXE_PACK_INVALID"
        );

        // 非法 app_id（含 '/' 或 '\' 或空）在编码阶段即被拒绝
        for bad_app in ["", "a/b", "a\\b", "a\0b"] {
            let bad_cfg = EmbeddedHotfixConfig {
                pubkey: [0u8; 32],
                app_id: bad_app.to_string(),
            };
            assert_eq!(
                encode_hotfix_cfg_bytes("<bad_app>", &bad_cfg)
                    .unwrap_err()
                    .code,
                "E_EXE_PACK_INVALID"
            );
        }
    }
}
