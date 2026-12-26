//! `JIAN_AOT_V1` 确定性密封产物编解码与完整性校验（Step 3A §5.2，纯安全零 `unsafe`、Miri 洁净）。
//!
//! 线格式全部采用小端序，每个变长表均有显式计数帧定界，末尾携带覆盖全部前序字节的 FIPS 180-4 SHA-256。

use crate::JitCompileError;
use jian_vm::jit_hook::NativePcSpan;
use jian_vm::sha256::sha256_bytes;

pub const JIAN_AOT_MAGIC: [u8; 12] = *b"JIAN_AOT_V1\0";
/// 当前 AOT 运行时 ABI 版本号（v2：Step 3B `JitRtTable` 扩展至 17 槽）。
pub const JIAN_AOT_ABI_VERSION: u32 = 2;
pub const MIN_AOT_OBJ_BYTES: usize = 64;
pub const MAX_AOT_OBJ_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_AOT_TOTAL_BYTES: usize = 128 * 1024 * 1024;
pub const MAX_AOT_SPANS_PER_FN: usize = 262_144;

/// AOT 目标处理器架构枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum AotTargetArch {
    X86_64 = 1,
    Aarch64 = 2,
}

impl AotTargetArch {
    pub const fn host() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            Some(Self::X86_64)
        }
        #[cfg(target_arch = "aarch64")]
        {
            Some(Self::Aarch64)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            None
        }
    }

    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::X86_64),
            2 => Some(Self::Aarch64),
            _ => None,
        }
    }
}

/// AOT 目标操作系统枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum AotTargetOs {
    Windows = 1,
    Linux = 2,
    Macos = 3,
}

impl AotTargetOs {
    pub const fn host() -> Option<Self> {
        #[cfg(target_os = "windows")]
        {
            Some(Self::Windows)
        }
        #[cfg(target_os = "linux")]
        {
            Some(Self::Linux)
        }
        #[cfg(target_os = "macos")]
        {
            Some(Self::Macos)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
        {
            None
        }
    }

    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::Windows),
            2 => Some(Self::Linux),
            3 => Some(Self::Macos),
            _ => None,
        }
    }
}

/// `JIAN_AOT_V1` 中单个已编译原生函数的元数据与硬件 SourceMap 记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledFnRecord {
    pub fn_id: u32,
    pub is_coro: bool,
    pub sym_name: String,
    /// 该函数编译后原生机器码字节长度（Windows COFF 符号无尺寸，以此为唯一真源）。
    pub code_len: u32,
    pub spans: Vec<NativePcSpan>,
}

/// 解码后的 `JIAN_AOT_V1` 容器结构。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AotArtifact {
    pub abi_version: u32,
    pub target_arch: AotTargetArch,
    pub target_os: AotTargetOs,
    pub jbc_sha256: [u8; 32],
    pub cold_schema_hash: [u8; 32],
    pub export_abi_hash: [u8; 32],
    pub fn_count: u32,
    pub compiled_fns: Vec<CompiledFnRecord>,
    pub obj_bytes: Vec<u8>,
}

fn validate_compiled_records(
    fn_count: u32,
    compiled_fns: &[CompiledFnRecord],
) -> Result<(), JitCompileError> {
    if compiled_fns.len() > fn_count as usize {
        return Err(JitCompileError::AotInvalid(format!(
            "compiled_fn_count ({}) exceeds module fn_count ({fn_count})",
            compiled_fns.len()
        )));
    }
    let mut prev_fn_id: Option<u32> = None;
    for rec in compiled_fns {
        if rec.fn_id >= fn_count {
            return Err(JitCompileError::AotInvalid(format!(
                "compiled fn_id {} out of range (fn_count={fn_count})",
                rec.fn_id
            )));
        }
        if let Some(prev) = prev_fn_id {
            if rec.fn_id <= prev {
                return Err(JitCompileError::AotInvalid(format!(
                    "compiled_fns not strictly ascending: prev={prev}, cur={}",
                    rec.fn_id
                )));
            }
        }
        prev_fn_id = Some(rec.fn_id);

        if rec.sym_name.is_empty() || rec.sym_name.len() > u16::MAX as usize {
            return Err(JitCompileError::AotInvalid(format!(
                "invalid symbol name length for fn_id={}",
                rec.fn_id
            )));
        }
        if rec.code_len == 0 {
            return Err(JitCompileError::AotInvalid(format!(
                "zero code_len for fn_id={}",
                rec.fn_id
            )));
        }
        if rec.spans.len() > MAX_AOT_SPANS_PER_FN {
            return Err(JitCompileError::AotInvalid(format!(
                "too many sourcemap spans ({}) for fn_id={}",
                rec.spans.len(),
                rec.fn_id
            )));
        }
        let mut prev_end = 0u32;
        for sp in &rec.spans {
            if sp.native_start >= sp.native_end
                || sp.native_end > rec.code_len
                || sp.native_start < prev_end
            {
                return Err(JitCompileError::AotInvalid(format!(
                    "invalid or overlapping sourcemap span [{}, {}) in fn_id={} (code_len={})",
                    sp.native_start, sp.native_end, rec.fn_id, rec.code_len
                )));
            }
            prev_end = sp.native_end;
        }
    }
    Ok(())
}

/// 将 `AotArtifact` 确定性编码为 `JIAN_AOT_V1` 密封字节流（末尾附 SHA-256）。
pub fn encode_aot_artifact(art: &AotArtifact) -> Result<Vec<u8>, JitCompileError> {
    if art.abi_version != JIAN_AOT_ABI_VERSION {
        return Err(JitCompileError::AotInvalid(format!(
            "unsupported abi_version {}",
            art.abi_version
        )));
    }
    validate_compiled_records(art.fn_count, &art.compiled_fns)?;
    if art.obj_bytes.len() < MIN_AOT_OBJ_BYTES || art.obj_bytes.len() > MAX_AOT_OBJ_BYTES {
        return Err(JitCompileError::AotInvalid(format!(
            "object size {} outside [{MIN_AOT_OBJ_BYTES}, {MAX_AOT_OBJ_BYTES}]",
            art.obj_bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(256 + art.obj_bytes.len());
    out.extend_from_slice(&JIAN_AOT_MAGIC);
    out.extend_from_slice(&art.abi_version.to_le_bytes());
    out.extend_from_slice(&(art.target_arch as u16).to_le_bytes());
    out.extend_from_slice(&(art.target_os as u16).to_le_bytes());
    out.extend_from_slice(&art.jbc_sha256);
    out.extend_from_slice(&art.cold_schema_hash);
    out.extend_from_slice(&art.export_abi_hash);
    out.extend_from_slice(&art.fn_count.to_le_bytes());
    out.extend_from_slice(&(art.compiled_fns.len() as u32).to_le_bytes());

    for rec in &art.compiled_fns {
        out.extend_from_slice(&rec.fn_id.to_le_bytes());
        out.push(u8::from(rec.is_coro));
        let sym_b = rec.sym_name.as_bytes();
        out.extend_from_slice(&(sym_b.len() as u16).to_le_bytes());
        out.extend_from_slice(sym_b);
        out.extend_from_slice(&rec.code_len.to_le_bytes());
        out.extend_from_slice(&(rec.spans.len() as u32).to_le_bytes());
        for sp in &rec.spans {
            out.extend_from_slice(&sp.native_start.to_le_bytes());
            out.extend_from_slice(&sp.native_end.to_le_bytes());
            out.extend_from_slice(&sp.jbc_pc.to_le_bytes());
            out.extend_from_slice(&sp.source_line.to_le_bytes());
        }
    }

    out.extend_from_slice(&(art.obj_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&art.obj_bytes);

    let digest = sha256_bytes(&out);
    out.extend_from_slice(&digest);
    if out.len() > MAX_AOT_TOTAL_BYTES {
        return Err(JitCompileError::AotInvalid(format!(
            "encoded AOT artifact exceeds max size ({MAX_AOT_TOTAL_BYTES} bytes)"
        )));
    }
    Ok(out)
}

/// 严格解码并校验 `JIAN_AOT_V1` 密封字节流（先验 SHA-256，再逐字段做边界与排序检查）。
pub fn decode_aot_artifact(bytes: &[u8]) -> Result<AotArtifact, JitCompileError> {
    const MIN_LEN: usize = 12 + 4 + 2 + 2 + 32 + 32 + 32 + 4 + 4 + 8 + 32;
    if bytes.len() < MIN_LEN || bytes.len() > MAX_AOT_TOTAL_BYTES {
        return Err(JitCompileError::AotInvalid(format!(
            "AOT artifact size {} outside valid range",
            bytes.len()
        )));
    }
    let payload_len = bytes.len() - 32;
    let payload = &bytes[..payload_len];
    let expected_sha = &bytes[payload_len..];
    let actual_sha = sha256_bytes(payload);
    if actual_sha.as_slice() != expected_sha {
        return Err(JitCompileError::AotInvalid(
            "AOT payload SHA-256 mismatch".to_string(),
        ));
    }

    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Result<&[u8], JitCompileError> {
        let end = pos
            .checked_add(n)
            .ok_or_else(|| JitCompileError::AotInvalid("AOT cursor overflow".to_string()))?;
        if end > payload.len() {
            return Err(JitCompileError::AotInvalid(
                "truncated AOT payload".to_string(),
            ));
        }
        let s = &payload[*pos..end];
        *pos = end;
        Ok(s)
    };

    let magic = take(&mut pos, 12)?;
    if magic != JIAN_AOT_MAGIC {
        return Err(JitCompileError::AotInvalid(
            "invalid JIAN_AOT_V1 magic".to_string(),
        ));
    }
    let abi_version = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
    if abi_version != JIAN_AOT_ABI_VERSION {
        return Err(JitCompileError::AotInvalid(format!(
            "incompatible AOT abi_version {abi_version} (expected {JIAN_AOT_ABI_VERSION})"
        )));
    }
    let arch_raw = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
    let target_arch = AotTargetArch::from_u16(arch_raw)
        .ok_or_else(|| JitCompileError::AotInvalid(format!("unknown target_arch {arch_raw}")))?;
    let os_raw = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
    let target_os = AotTargetOs::from_u16(os_raw)
        .ok_or_else(|| JitCompileError::AotInvalid(format!("unknown target_os {os_raw}")))?;

    let mut jbc_sha256 = [0u8; 32];
    jbc_sha256.copy_from_slice(take(&mut pos, 32)?);
    let mut cold_schema_hash = [0u8; 32];
    cold_schema_hash.copy_from_slice(take(&mut pos, 32)?);
    let mut export_abi_hash = [0u8; 32];
    export_abi_hash.copy_from_slice(take(&mut pos, 32)?);

    let fn_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
    let compiled_fn_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
    if compiled_fn_count > fn_count {
        return Err(JitCompileError::AotInvalid(format!(
            "compiled_fn_count ({compiled_fn_count}) exceeds fn_count ({fn_count})"
        )));
    }
    // 防止恶意的超大计数导致分配 OOM：每条记录最少占 15 字节
    let min_records_bytes = (compiled_fn_count as usize)
        .checked_mul(15)
        .ok_or_else(|| JitCompileError::AotInvalid("compiled_fn_count overflow".to_string()))?;
    if pos + min_records_bytes > payload.len() {
        return Err(JitCompileError::AotInvalid(
            "compiled_fn_count exceeds remaining payload".to_string(),
        ));
    }

    let mut compiled_fns = Vec::with_capacity(compiled_fn_count as usize);
    for _ in 0..compiled_fn_count {
        let fn_id = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        let is_coro_byte = take(&mut pos, 1)?[0];
        let is_coro = match is_coro_byte {
            0 => false,
            1 => true,
            other => {
                return Err(JitCompileError::AotInvalid(format!(
                    "invalid is_coro flag {other} for fn_id={fn_id}"
                )));
            }
        };
        let sym_len = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap()) as usize;
        if sym_len == 0 {
            return Err(JitCompileError::AotInvalid(format!(
                "empty symbol name for fn_id={fn_id}"
            )));
        }
        let sym_bytes = take(&mut pos, sym_len)?;
        let sym_name = std::str::from_utf8(sym_bytes)
            .map_err(|_| JitCompileError::AotInvalid("non-UTF-8 symbol name".to_string()))?
            .to_string();
        let code_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
        let span_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        if span_count > MAX_AOT_SPANS_PER_FN {
            return Err(JitCompileError::AotInvalid(format!(
                "span_count {span_count} exceeds limit"
            )));
        }
        let min_span_bytes = span_count
            .checked_mul(16)
            .ok_or_else(|| JitCompileError::AotInvalid("span_count overflow".to_string()))?;
        if pos + min_span_bytes > payload.len() {
            return Err(JitCompileError::AotInvalid(
                "truncated sourcemap spans".to_string(),
            ));
        }
        let mut spans = Vec::with_capacity(span_count);
        for _ in 0..span_count {
            let native_start = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let native_end = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let jbc_pc = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let source_line = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            spans.push(NativePcSpan {
                native_start,
                native_end,
                jbc_pc,
                source_line,
            });
        }
        compiled_fns.push(CompiledFnRecord {
            fn_id,
            is_coro,
            sym_name,
            code_len,
            spans,
        });
    }

    validate_compiled_records(fn_count, &compiled_fns)?;

    let obj_len_u64 = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap());
    let obj_len = usize::try_from(obj_len_u64)
        .map_err(|_| JitCompileError::AotInvalid("obj_len overflow".to_string()))?;
    if !(MIN_AOT_OBJ_BYTES..=MAX_AOT_OBJ_BYTES).contains(&obj_len) {
        return Err(JitCompileError::AotInvalid(format!(
            "obj_len {obj_len} outside [{MIN_AOT_OBJ_BYTES}, {MAX_AOT_OBJ_BYTES}]"
        )));
    }
    let obj_bytes = take(&mut pos, obj_len)?.to_vec();
    if pos != payload.len() {
        return Err(JitCompileError::AotInvalid(format!(
            "unexpected {} trailing bytes in AOT payload",
            payload.len() - pos
        )));
    }

    Ok(AotArtifact {
        abi_version,
        target_arch,
        target_os,
        jbc_sha256,
        cold_schema_hash,
        export_abi_hash,
        fn_count,
        compiled_fns,
        obj_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_artifact() -> AotArtifact {
        AotArtifact {
            abi_version: JIAN_AOT_ABI_VERSION,
            target_arch: AotTargetArch::X86_64,
            target_os: AotTargetOs::Linux,
            jbc_sha256: [0x11; 32],
            cold_schema_hash: [0x22; 32],
            export_abi_hash: [0x33; 32],
            fn_count: 3,
            compiled_fns: vec![
                CompiledFnRecord {
                    fn_id: 0,
                    is_coro: false,
                    sym_name: "jian_aot_f0".to_string(),
                    code_len: 64,
                    spans: vec![
                        NativePcSpan {
                            native_start: 4,
                            native_end: 20,
                            jbc_pc: 0,
                            source_line: 10,
                        },
                        NativePcSpan {
                            native_start: 20,
                            native_end: 60,
                            jbc_pc: 1,
                            source_line: 11,
                        },
                    ],
                },
                CompiledFnRecord {
                    fn_id: 2,
                    is_coro: true,
                    sym_name: "jian_aot_f2".to_string(),
                    code_len: 32,
                    spans: Vec::new(),
                },
            ],
            obj_bytes: vec![0x7F; 128],
        }
    }

    #[test]
    fn aot_format_roundtrip_and_tamper_rejection() {
        let art = sample_artifact();
        let encoded = encode_aot_artifact(&art).expect("encode");
        let decoded = decode_aot_artifact(&encoded).expect("decode");
        assert_eq!(art, decoded);

        // 翻转任意 1 bit 必被 SHA-256 拒绝
        let mut flipped = encoded.clone();
        flipped[20] ^= 0x01;
        assert!(decode_aot_artifact(&flipped).is_err());

        // 篡改 abi_version 并重算合法尾部 SHA-256 仍被拒绝
        let mut bad_abi = encoded.clone();
        bad_abi[12..16].copy_from_slice(&99u32.to_le_bytes());
        let len = bad_abi.len() - 32;
        let digest = sha256_bytes(&bad_abi[..len]);
        bad_abi[len..].copy_from_slice(&digest);
        assert!(decode_aot_artifact(&bad_abi).is_err());

        // 追加尾部垃圾并重算 SHA-256 仍被拒绝
        let mut extra = encoded[..encoded.len() - 32].to_vec();
        extra.push(0xAA);
        let d2 = sha256_bytes(&extra);
        extra.extend_from_slice(&d2);
        assert!(decode_aot_artifact(&extra).is_err());
    }

    #[test]
    fn aot_format_rejects_duplicate_fn_id_and_bad_spans() {
        let mut dup = sample_artifact();
        dup.compiled_fns[1].fn_id = 0;
        assert!(encode_aot_artifact(&dup).is_err());

        let mut bad_span = sample_artifact();
        bad_span.compiled_fns[0].spans[1].native_start = 10; // 与前一项 [4, 20) 重叠
        assert!(encode_aot_artifact(&bad_span).is_err());

        let mut oob_fn = sample_artifact();
        oob_fn.compiled_fns[1].fn_id = 3; // >= fn_count
        assert!(encode_aot_artifact(&oob_fn).is_err());
    }
}
