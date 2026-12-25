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

/// `JIAN_EXE_V1` 12 字节固定尾标魔数。
pub const EXE_TRAILER_MAGIC: [u8; 12] = *b"JIAN_EXE_V1\0";
/// 固定尾标字节长度：`8 (jbc_len) + 32 (jbc_sha256) + 12 (magic) = 52`。
pub const EXE_TRAILER_LEN: usize = 52;
/// 嵌入式 `.jbc` 最小长度（等于 120 字节固定 `.jbc` 文件头）。
pub const MIN_EMBEDDED_JBC_BYTES: usize = JBC_HEADER_LEN;
/// 嵌入式 `.jbc` 最大允许长度（64 MiB 防 OOM 上限）。
pub const MAX_EMBEDDED_JBC_BYTES: usize = 64 * 1024 * 1024;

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

/// 校验尾标载荷长度是否落入合法区间 `[120, min(64 MiB, total_len - 52)]`。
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

/// 从内存字节切片探测并验证 `JIAN_EXE_V1` 内嵌 `.jbc` 载荷。
///
/// - 长度小于 52 字节或尾标魔数不匹配时返回 `Ok(None)`（普通可执行文件）；
/// - 命中魔数但长度越界或 SHA-256 失配时严格返回 `Err(E_EXE_PACK_INVALID)`。
pub fn parse_embedded_jbc_from_slice<'a>(
    file_label: &str,
    bytes: &'a [u8],
) -> Result<Option<&'a [u8]>, Box<Diagnostic>> {
    if bytes.len() < EXE_TRAILER_LEN {
        return Ok(None);
    }
    let trailer = &bytes[bytes.len() - EXE_TRAILER_LEN..];
    if trailer[40..52] != EXE_TRAILER_MAGIC {
        return Ok(None);
    }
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
    Ok(Some(payload))
}

/// 在可执行文件启动入口执行 O(1) 尾部探测：
/// 仅先读取末尾 52 字节，无魔数直接返回 `Ok(None)`；命中魔数后完整校核长度与 SHA-256。
pub fn try_extract_embedded_jbc(exe_path: &Path) -> Result<Option<Vec<u8>>, Box<Diagnostic>> {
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
    let trailer_pos = file_len - EXE_TRAILER_LEN as u64;
    f.seek(SeekFrom::Start(trailer_pos))
        .map_err(|e| exe_pack_err(&label, format!("failed to seek trailer: {e}")))?;
    let mut trailer = [0u8; EXE_TRAILER_LEN];
    f.read_exact(&mut trailer)
        .map_err(|e| exe_pack_err(&label, format!("failed to read trailer: {e}")))?;
    if trailer[40..52] != EXE_TRAILER_MAGIC {
        return Ok(None);
    }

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
    Ok(Some(payload))
}

/// 计算宿主二进制剥离已验证旧 `JIAN_EXE_V1` 尾标后的纯净前缀长度。
///
/// 仅当同时满足：总长度 `>= 52 + 120`、魔数匹配、`120 <= jbc_len <= len - 52 && <= 64 MiB`、
/// 且旧载荷 `sha256 == jbc_sha256` 时才剥离，否则原样返回 `host_bytes.len()` 防止误剥。
pub fn strip_verified_trailer_len(host_bytes: &[u8]) -> usize {
    if host_bytes.len() < EXE_TRAILER_LEN + MIN_EMBEDDED_JBC_BYTES {
        return host_bytes.len();
    }
    match parse_embedded_jbc_from_slice("<host>", host_bytes) {
        Ok(Some(payload)) => host_bytes.len() - EXE_TRAILER_LEN - payload.len(),
        Ok(None) | Err(_) => host_bytes.len(),
    }
}
