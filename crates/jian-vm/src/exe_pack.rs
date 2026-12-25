//! 单文件可执行体 `JIAN_EXE_V1` 52 字节尾标编解码、启动探测与自重打包防误剥模块。
//!
//! 物理布局（全部采用小端字节序）：
//! `[纯净宿主二进制] + [.jbc 字节流 (jbc_len)] + [jbc_len: u64 (8B)] + [jbc_sha256: [u8; 32] (32B)] + [magic: *b"JIAN_EXE_V1\0" (12B)]`
//!
//! 约束：
//! - 全程零 `unsafe`、零外部依赖；
//! - 启动探测先查 `file_len`，小于 52 字节立即返回 `Ok(None)`，绝不执行负偏移 `SeekFrom::End`；
//! - 自重打包剥离旧尾标时，仅在长度、魔数、载荷边界与 SHA-256 全部通过校验时才剥离，防止误剥常规二进制末尾偶发字节。

use crate::diag::{Diagnostic, Span};
use crate::jbc::JBC_HEADER_LEN;
use crate::sha256::sha256_bytes;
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
    let mut hasher = crate::sha256::Sha256::new();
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

/// 从内存字节切片统一探测并验证 `JIAN_EXE_V1` 或 `JIAN_EXE_AOT_V1` 嵌入载荷。
///
/// 防下溢规则（Step 3A §5.3）：
/// - `bytes.len() < 52` 立即返回 `Ok(None)`；
/// - 先检末尾 12B 魔数；命中 `JIAN_EAO_V1\0` 但 `bytes.len() < 60` 立即返回 `Err(E_EXE_PACK_INVALID)`。
pub fn parse_embedded_payload_from_slice<'a>(
    file_label: &str,
    bytes: &'a [u8],
) -> Result<Option<EmbeddedPayloadRef<'a>>, Box<Diagnostic>> {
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
        return Ok(Some(EmbeddedPayloadRef::JbcOnly(payload)));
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
        let mut hasher = crate::sha256::Sha256::new();
        hasher.update(jbc);
        hasher.update(aot);
        if hasher.finalize() != trailer[16..48] {
            return Err(exe_pack_err(
                file_label,
                "embedded jbc+aot payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedPayloadRef::JbcAndAot { jbc, aot }));
    }
    Ok(None)
}

/// 兼容 Step 2B 接口：从内存切片仅探测并验证 `JIAN_EXE_V1` `.jbc` 载荷。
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

/// 在可执行文件启动入口执行 O(1) 尾部探测：支持 `JIAN_EXE_V1` 与 `JIAN_EXE_AOT_V1` 双尾标且严防 52..=59B 下溢。
pub fn try_extract_embedded_payload(
    exe_path: &Path,
) -> Result<Option<EmbeddedPayload>, Box<Diagnostic>> {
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

    // 先读取末尾 12 字节魔数，按尾标类型精确计算起始偏移，杜绝 52..=59B 无符号下溢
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
        return Ok(Some(EmbeddedPayload::JbcOnly(payload)));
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

        let mut hasher = crate::sha256::Sha256::new();
        hasher.update(&jbc);
        hasher.update(&aot);
        if hasher.finalize() != trailer[16..48] {
            return Err(exe_pack_err(
                &label,
                "embedded jbc+aot payload SHA-256 mismatch",
            ));
        }
        return Ok(Some(EmbeddedPayload::JbcAndAot { jbc, aot }));
    }

    Ok(None)
}

/// 兼容 Step 2B 接口：启动入口仅提取嵌入 `.jbc`（若为 AOT 双载荷则返回其中的 `.jbc`）。
pub fn try_extract_embedded_jbc(exe_path: &Path) -> Result<Option<Vec<u8>>, Box<Diagnostic>> {
    match try_extract_embedded_payload(exe_path)? {
        Some(EmbeddedPayload::JbcOnly(jbc)) => Ok(Some(jbc)),
        Some(EmbeddedPayload::JbcAndAot { jbc, .. }) => Ok(Some(jbc)),
        None => Ok(None),
    }
}

/// 计算宿主二进制剥离已验证旧 `JIAN_EXE_V1` / `JIAN_EXE_AOT_V1` 尾标后的纯净前缀长度。
///
/// 仅当魔数、载荷长度区间与 SHA-256 全部通过校验时才剥离，防止误剥常规二进制末尾偶发字节。
pub fn strip_verified_trailer_len(host_bytes: &[u8]) -> usize {
    if host_bytes.len() < EXE_TRAILER_LEN + MIN_EMBEDDED_JBC_BYTES {
        return host_bytes.len();
    }
    match parse_embedded_payload_from_slice("<host>", host_bytes) {
        Ok(Some(EmbeddedPayloadRef::JbcOnly(payload))) => {
            host_bytes.len() - EXE_TRAILER_LEN - payload.len()
        }
        Ok(Some(EmbeddedPayloadRef::JbcAndAot { jbc, aot })) => {
            host_bytes.len() - EXE_AOT_TRAILER_LEN - jbc.len() - aot.len()
        }
        Ok(None) | Err(_) => host_bytes.len(),
    }
}
