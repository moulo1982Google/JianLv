//! `JIAN_HTF_V1`（`.jhf`）确定性热更包编解码、域分离 Ed25519 签名与防跨服务重放校验模块。
//!
//! 线格式（全部小端字节序，末尾 32 字节 SHA-256 覆盖全部前序字节）：
//! - `magic`: `*b"JIAN_HTF_V1\0"` (12B)
//! - `format_ver`: `u32` (= 1)
//! - `hotfix_rev`: `u64` (>= 1，严格单调递增)
//! - `min_host_abi`: `u32` (= 1)
//! - `pack_cold_table_hash`: `[u8; 32]`（强绑内嵌 `.jbc` 的 `cold_schema_hash`）
//! - `pack_export_abi_hash`: `[u8; 32]`（强绑内嵌 `.jbc` 的 `export_abi_hash`）
//! - `sig_alg`: `u8` (`0 = UnsignedDev`, `1 = Ed25519`)
//! - `flags`: `u8` (必须为 0)
//! - `app_id_len`: `u16` (`1..=128`) + `target_app_id`: UTF-8（禁 NUL / `/` / `\`）
//! - `key_id_len`: `u16` (`<= 128`) + `key_id`: UTF-8
//! - `signature`: `[u8; 64]`（`sig_alg == 0` 时必须全零）
//! - `jbc_len`: `u64` + `jbc_bytes`（必须置位 `jbc_flags::HOTFIX_PACK`）
//! - `trailing_sha256`: `[u8; 32]`

use crate::abi::ModuleKind;
use crate::diag::{Diagnostic, Span};
use crate::ed25519::{ed25519_sign, ed25519_verify};
use crate::exe_pack::{MAX_EMBEDDED_JBC_BYTES, MIN_EMBEDDED_JBC_BYTES};
use crate::jbc::{fn_flags, jbc_flags, RegTy};
use crate::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use crate::layout::{compute_cold_schema_hash, TypeLayout};
use crate::sha256::sha256_bytes;
use std::collections::HashMap;
use std::fmt;

/// `.jhf` 热更包 12 字节固定魔数。
pub const HOTFIX_PACK_MAGIC: [u8; 12] = *b"JIAN_HTF_V1\0";
/// 域分离 Ed25519 签名前缀（防止跨协议签名混淆）。
pub const HOTFIX_SIG_DOMAIN: &[u8; 16] = b"JIAN_HTF_V1_SIG\0";
/// 当前热更包格式版本。
pub const HOTFIX_PACK_FORMAT_VER: u32 = 1;
/// 当前宿主运行时 ABI 版本。
pub const CURRENT_HOST_ABI: u32 = 1;
/// 签名算法：仅限显式开发/测试的未签名模式。
pub const HOTFIX_SIG_ALG_UNSIGNED: u8 = 0;
/// 签名算法：严格无余因子 Ed25519。
pub const HOTFIX_SIG_ALG_ED25519: u8 = 1;
/// `.jhf` 最大允许包体积（64 MiB + 4 KiB 头部余量）。
pub const MAX_HOTFIX_PACK_BYTES: usize = 64 * 1024 * 1024 + 4096;
/// `target_app_id` 最大 UTF-8 字节长度。
pub const MAX_HOTFIX_APP_ID_BYTES: usize = 128;
/// `key_id` 最大 UTF-8 字节长度。
pub const MAX_HOTFIX_KEY_ID_BYTES: usize = 128;

// 固定头长度（不含变长 app_id/key_id 与载荷）：12+4+8+4+32+32+1+1+2 + 2 + 64 + 8 + 32 = 202
const MIN_HOTFIX_PACK_FIXED_BYTES: usize = 202;

/// 热更包信任策略（生产默认强制 `RequireEd25519`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotfixTrustPolicy {
    /// 生产默认策略：必须携带合法 Ed25519 签名且匹配受信任公钥表。
    RequireEd25519 {
        trusted_keys: Vec<(String, [u8; 32])>,
    },
    /// 仅限开发/测试模式放行 `sig_alg == 0` 的全零未签名包。
    AllowUnsignedDev,
}

/// 解析后的 `.jhf` 热更包头部元数据。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotfixPackHeader {
    pub format_ver: u32,
    pub hotfix_rev: u64,
    pub min_host_abi: u32,
    pub pack_cold_table_hash: [u8; 32],
    pub pack_export_abi_hash: [u8; 32],
    pub sig_alg: u8,
    pub flags: u8,
    pub target_app_id: String,
    pub key_id: String,
    pub signature: [u8; 64],
}

/// 已完成解包、验签及 6 阶段 `.jbc` 校验的热更包产物。
#[derive(Clone, Debug)]
pub struct DecodedHotfixPack {
    pub header: HotfixPackHeader,
    pub jbc_bytes: Vec<u8>,
    pub jbc_sha256: [u8; 32],
    pub verified: VerifiedModule,
}

/// `.jhf` 编解码、验签与兼容闸门错误类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotfixPackError {
    InvalidPack(String),
    SignatureInvalid(String),
    AbiIncompatible(String),
    VersionDowngrade { highest_seen: u64, found: u64 },
    ShadowsColdFn(String),
    Io(String),
    VerifyFailed(Vec<Diagnostic>),
}

impl HotfixPackError {
    /// 映射为对应规范双语诊断码。
    pub fn diag_code(&self) -> &'static str {
        match self {
            Self::InvalidPack(_) | Self::Io(_) => "E_HOTFIX_INVALID_PACK",
            Self::SignatureInvalid(_) => "E_HOTFIX_SIGNATURE_INVALID",
            Self::AbiIncompatible(_) => "E_HOTFIX_ABI_INCOMPATIBLE",
            Self::VersionDowngrade { .. } => "E_HOTFIX_VERSION_DOWNGRADE",
            Self::ShadowsColdFn(_) => "E_HOTFIX_SHADOWS_COLD_FN",
            Self::VerifyFailed(diags) => diags
                .first()
                .map_or("E_HOTFIX_INVALID_PACK", |d| d.code),
        }
    }

    /// 转换为标准结构化 `Diagnostic` 列表（无硬编码自然语言用户文案）。
    pub fn to_diagnostics(&self, file: &str) -> Vec<Diagnostic> {
        let span = Span::new(1, 1, 1);
        match self {
            Self::InvalidPack(detail) | Self::Io(detail) => vec![Diagnostic::error_key(
                "E_HOTFIX_INVALID_PACK",
                "E_HOTFIX_INVALID_PACK.msg",
                file,
                span,
            )
            .with_arg("detail", detail.clone())],
            Self::SignatureInvalid(detail) => vec![Diagnostic::error_key(
                "E_HOTFIX_SIGNATURE_INVALID",
                "E_HOTFIX_SIGNATURE_INVALID.msg",
                file,
                span,
            )
            .with_arg("detail", detail.clone())],
            Self::AbiIncompatible(detail) => vec![Diagnostic::error_key(
                "E_HOTFIX_ABI_INCOMPATIBLE",
                "E_HOTFIX_ABI_INCOMPATIBLE.msg",
                file,
                span,
            )
            .with_arg("detail", detail.clone())],
            Self::VersionDowngrade {
                highest_seen,
                found,
            } => vec![Diagnostic::error_key(
                "E_HOTFIX_VERSION_DOWNGRADE",
                "E_HOTFIX_VERSION_DOWNGRADE.msg",
                file,
                span,
            )
            .with_arg("highest", highest_seen.to_string())
            .with_arg("found", found.to_string())],
            Self::ShadowsColdFn(name) => vec![Diagnostic::error_key(
                "E_HOTFIX_SHADOWS_COLD_FN",
                "E_HOTFIX_SHADOWS_COLD_FN.msg",
                file,
                span,
            )
            .with_arg("name", name.clone())],
            Self::VerifyFailed(diags) => diags.clone(),
        }
    }
}

impl fmt::Display for HotfixPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPack(d) => write!(f, "E_HOTFIX_INVALID_PACK: {d}"),
            Self::SignatureInvalid(d) => write!(f, "E_HOTFIX_SIGNATURE_INVALID: {d}"),
            Self::AbiIncompatible(d) => write!(f, "E_HOTFIX_ABI_INCOMPATIBLE: {d}"),
            Self::VersionDowngrade {
                highest_seen,
                found,
            } => write!(
                f,
                "E_HOTFIX_VERSION_DOWNGRADE: rev {found} <= highest_seen {highest_seen}"
            ),
            Self::ShadowsColdFn(name) => {
                write!(f, "E_HOTFIX_SHADOWS_COLD_FN: '{name}'")
            }
            Self::Io(d) => write!(f, "E_HOTFIX_INVALID_PACK (io): {d}"),
            Self::VerifyFailed(diags) => {
                let first = diags.first().map_or("verify failed", |d| d.code);
                write!(f, "VerifyFailed({first}, count={})", diags.len())
            }
        }
    }
}

impl std::error::Error for HotfixPackError {}

/// 热更包对外导出函数 ABI 签名契约。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSigSpec {
    pub name: String,
    pub param_reg_tys: Vec<RegTy>,
    pub has_sret: bool,
    pub is_async: bool,
    pub ret_reg_ty: RegTy,
}

/// 热更导出函数 ABI 兼容性策略。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotfixAbiPolicy {
    /// 仅校验遮蔽与冷态兼容，不限制导出函数集合。
    Any,
    /// 强制要求热更包包含指定导出函数及逐项签名。
    RequiredExports(Vec<ExportSigSpec>),
    /// 强制要求热更包匹配基线模块中全部公开（非 `__hotfix_priv$`）热更导出函数签名。
    MatchBaseHotfixExports,
}

/// 校验目标应用/服务身份标识 `app_id`：必须为 `1..=128B` 合法 UTF-8 且不含 NUL、`/`、`\`。
pub fn validate_app_id(app_id: &str) -> Result<(), String> {
    if app_id.is_empty() || app_id.len() > MAX_HOTFIX_APP_ID_BYTES {
        return Err(format!(
            "target_app_id length {} must be within 1..={}",
            app_id.len(),
            MAX_HOTFIX_APP_ID_BYTES
        ));
    }
    if app_id
        .as_bytes()
        .iter()
        .any(|&b| b == 0 || b == b'/' || b == b'\\')
    {
        return Err("target_app_id must not contain NUL, '/', or '\\'".to_string());
    }
    Ok(())
}

/// 内部热更私有函数统一合成前缀（不对外导出、不参与冷态遮蔽检查）。
pub const HOTFIX_PRIV_PREFIX: &str = "__hotfix_priv$";

/// 构造域分离 Ed25519 签名输入载荷：`HOTFIX_SIG_DOMAIN || header[0..98+A+K] || jbc_len_le8 || sha256(jbc_bytes)`。
fn build_signing_input(
    header_prefix: &[u8],
    jbc_len: u64,
    jbc_sha256: &[u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HOTFIX_SIG_DOMAIN.len() + header_prefix.len() + 8 + 32);
    out.extend_from_slice(HOTFIX_SIG_DOMAIN);
    out.extend_from_slice(header_prefix);
    out.extend_from_slice(&jbc_len.to_le_bytes());
    out.extend_from_slice(jbc_sha256);
    out
}

/// 将已校验 `.jbc`（必须置位 `HOTFIX_PACK`）打包编码为确定性 `.jhf`（`JIAN_HTF_V1`）字节流。
pub fn encode_hotfix_pack(
    hotfix_rev: u64,
    target_app_id: &str,
    jbc_bytes: &[u8],
    signing_key: Option<(&[u8; 32], &str)>,
) -> Result<Vec<u8>, HotfixPackError> {
    if hotfix_rev == 0 {
        return Err(HotfixPackError::InvalidPack(
            "hotfix_rev must be >= 1".to_string(),
        ));
    }
    validate_app_id(target_app_id).map_err(HotfixPackError::InvalidPack)?;

    if jbc_bytes.len() < MIN_EMBEDDED_JBC_BYTES || jbc_bytes.len() > MAX_EMBEDDED_JBC_BYTES {
        return Err(HotfixPackError::InvalidPack(format!(
            "embedded jbc length {} outside [{}, {}]",
            jbc_bytes.len(),
            MIN_EMBEDDED_JBC_BYTES,
            MAX_EMBEDDED_JBC_BYTES
        )));
    }

    let verified = verify_jbc_bytes("<hotfix_encode>", jbc_bytes)
        .map_err(HotfixPackError::VerifyFailed)?;
    let module = verified.module();
    if (module.flags & jbc_flags::HOTFIX_PACK) == 0 {
        return Err(HotfixPackError::InvalidPack(
            "input .jbc does not have jbc_flags::HOTFIX_PACK set".to_string(),
        ));
    }

    let (sig_alg, key_id_str) = match signing_key {
        None => (HOTFIX_SIG_ALG_UNSIGNED, ""),
        Some((_, kid)) => {
            if kid.len() > MAX_HOTFIX_KEY_ID_BYTES {
                return Err(HotfixPackError::InvalidPack(format!(
                    "key_id length {} exceeds max {}",
                    kid.len(),
                    MAX_HOTFIX_KEY_ID_BYTES
                )));
            }
            (HOTFIX_SIG_ALG_ED25519, kid)
        }
    };

    let app_bytes = target_app_id.as_bytes();
    let key_id_bytes = key_id_str.as_bytes();
    let header_prefix_len = 98 + app_bytes.len() + key_id_bytes.len();
    let total_len = header_prefix_len + 64 + 8 + jbc_bytes.len() + 32;
    if total_len > MAX_HOTFIX_PACK_BYTES {
        return Err(HotfixPackError::InvalidPack(format!(
            "hotfix pack size {} exceeds max {}",
            total_len, MAX_HOTFIX_PACK_BYTES
        )));
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&HOTFIX_PACK_MAGIC);
    out.extend_from_slice(&HOTFIX_PACK_FORMAT_VER.to_le_bytes());
    out.extend_from_slice(&hotfix_rev.to_le_bytes());
    out.extend_from_slice(&CURRENT_HOST_ABI.to_le_bytes());
    out.extend_from_slice(&module.cold_schema_hash);
    out.extend_from_slice(&module.export_abi_hash);
    out.push(sig_alg);
    out.push(0u8); // flags 必须为 0
    out.extend_from_slice(&(app_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(app_bytes);
    out.extend_from_slice(&(key_id_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(key_id_bytes);

    debug_assert_eq!(out.len(), header_prefix_len);

    let jbc_len_u64 = jbc_bytes.len() as u64;
    let jbc_sha256 = sha256_bytes(jbc_bytes);
    let signature = match signing_key {
        None => [0u8; 64],
        Some((seed, _)) => {
            let msg = build_signing_input(&out[..header_prefix_len], jbc_len_u64, &jbc_sha256);
            ed25519_sign(seed, &msg)
        }
    };

    out.extend_from_slice(&signature);
    out.extend_from_slice(&jbc_len_u64.to_le_bytes());
    out.extend_from_slice(jbc_bytes);

    let trailing = sha256_bytes(&out);
    out.extend_from_slice(&trailing);
    Ok(out)
}

/// 解码、完整性核验、防跨服务校验、严格 Ed25519 验签并执行 6 阶段 `.jbc` 校验。
pub fn decode_and_verify_hotfix_pack(
    file_label: &str,
    pack_bytes: &[u8],
    trust_policy: &HotfixTrustPolicy,
    expected_app_id: Option<&str>,
) -> Result<DecodedHotfixPack, HotfixPackError> {
    if pack_bytes.len() > MAX_HOTFIX_PACK_BYTES {
        return Err(HotfixPackError::InvalidPack(format!(
            "hotfix pack size {} exceeds limit {}",
            pack_bytes.len(),
            MAX_HOTFIX_PACK_BYTES
        )));
    }
    if pack_bytes.len() < MIN_HOTFIX_PACK_FIXED_BYTES + 1 + MIN_EMBEDDED_JBC_BYTES {
        return Err(HotfixPackError::InvalidPack(format!(
            "hotfix pack size {} smaller than minimum valid length",
            pack_bytes.len()
        )));
    }
    if pack_bytes[0..12] != HOTFIX_PACK_MAGIC {
        return Err(HotfixPackError::InvalidPack(
            "missing JIAN_HTF_V1 magic".to_string(),
        ));
    }

    let body_len = pack_bytes.len() - 32;
    if sha256_bytes(&pack_bytes[..body_len]) != pack_bytes[body_len..] {
        return Err(HotfixPackError::InvalidPack(
            "hotfix pack trailing SHA-256 mismatch".to_string(),
        ));
    }

    let body = &pack_bytes[..body_len];
    let format_ver = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
    if format_ver != HOTFIX_PACK_FORMAT_VER {
        return Err(HotfixPackError::InvalidPack(format!(
            "unsupported hotfix format_ver {format_ver}"
        )));
    }
    let hotfix_rev = u64::from_le_bytes([
        body[16], body[17], body[18], body[19], body[20], body[21], body[22], body[23],
    ]);
    if hotfix_rev == 0 {
        return Err(HotfixPackError::InvalidPack(
            "hotfix_rev must be >= 1".to_string(),
        ));
    }
    let min_host_abi = u32::from_le_bytes([body[24], body[25], body[26], body[27]]);
    if min_host_abi == 0 || min_host_abi > CURRENT_HOST_ABI {
        return Err(HotfixPackError::AbiIncompatible(format!(
            "hotfix min_host_abi={min_host_abi} incompatible with host ABI {CURRENT_HOST_ABI}"
        )));
    }

    let mut pack_cold_table_hash = [0u8; 32];
    pack_cold_table_hash.copy_from_slice(&body[28..60]);
    let mut pack_export_abi_hash = [0u8; 32];
    pack_export_abi_hash.copy_from_slice(&body[60..92]);

    let sig_alg = body[92];
    if sig_alg != HOTFIX_SIG_ALG_UNSIGNED && sig_alg != HOTFIX_SIG_ALG_ED25519 {
        return Err(HotfixPackError::InvalidPack(format!(
            "unknown sig_alg {sig_alg}"
        )));
    }
    let flags = body[93];
    if flags != 0 {
        return Err(HotfixPackError::InvalidPack(format!(
            "non-zero reserved flags 0x{flags:02x}"
        )));
    }

    let app_id_len = u16::from_le_bytes([body[94], body[95]]) as usize;
    if !(1..=MAX_HOTFIX_APP_ID_BYTES).contains(&app_id_len) {
        return Err(HotfixPackError::InvalidPack(format!(
            "app_id_len {app_id_len} outside 1..={MAX_HOTFIX_APP_ID_BYTES}"
        )));
    }

    let mut pos = 96usize;
    if pos + app_id_len + 2 > body_len {
        return Err(HotfixPackError::InvalidPack(
            "truncated target_app_id".to_string(),
        ));
    }
    let target_app_id = std::str::from_utf8(&body[pos..pos + app_id_len])
        .map_err(|_| HotfixPackError::InvalidPack("target_app_id is not valid UTF-8".to_string()))?
        .to_string();
    validate_app_id(&target_app_id).map_err(HotfixPackError::InvalidPack)?;
    pos += app_id_len;

    let key_id_len = u16::from_le_bytes([body[pos], body[pos + 1]]) as usize;
    pos += 2;
    if key_id_len > MAX_HOTFIX_KEY_ID_BYTES {
        return Err(HotfixPackError::InvalidPack(format!(
            "key_id_len {key_id_len} exceeds {MAX_HOTFIX_KEY_ID_BYTES}"
        )));
    }
    if pos + key_id_len + 64 + 8 > body_len {
        return Err(HotfixPackError::InvalidPack(
            "truncated key_id or signature header".to_string(),
        ));
    }
    let key_id = std::str::from_utf8(&body[pos..pos + key_id_len])
        .map_err(|_| HotfixPackError::InvalidPack("key_id is not valid UTF-8".to_string()))?
        .to_string();
    pos += key_id_len;

    let signed_header_end = pos;
    let mut signature = [0u8; 64];
    signature.copy_from_slice(&body[pos..pos + 64]);
    pos += 64;

    let jbc_len_u64 = u64::from_le_bytes([
        body[pos],
        body[pos + 1],
        body[pos + 2],
        body[pos + 3],
        body[pos + 4],
        body[pos + 5],
        body[pos + 6],
        body[pos + 7],
    ]);
    pos += 8;

    if jbc_len_u64 < MIN_EMBEDDED_JBC_BYTES as u64 || jbc_len_u64 > MAX_EMBEDDED_JBC_BYTES as u64
    {
        return Err(HotfixPackError::InvalidPack(format!(
            "embedded jbc_len {jbc_len_u64} outside [{MIN_EMBEDDED_JBC_BYTES}, {MAX_EMBEDDED_JBC_BYTES}]"
        )));
    }
    let jbc_len = usize::try_from(jbc_len_u64)
        .map_err(|_| HotfixPackError::InvalidPack("jbc_len overflows usize".to_string()))?;
    if body_len - pos != jbc_len {
        return Err(HotfixPackError::InvalidPack(format!(
            "jbc payload length mismatch: header={jbc_len}, actual={}",
            body_len - pos
        )));
    }

    let jbc_bytes = body[pos..body_len].to_vec();
    let jbc_sha256 = sha256_bytes(&jbc_bytes);

    // 跨服务防重放绑定校核（在验签前或同步拒绝不匹配目标服务）
    if let Some(exp) = expected_app_id {
        if target_app_id != exp {
            return Err(HotfixPackError::AbiIncompatible(format!(
                "target_app_id '{target_app_id}' does not match expected '{exp}'"
            )));
        }
    }

    // 信任策略与严格无余因子 Ed25519 验签（必须先于字节码解码与 Verifier 执行）
    match trust_policy {
        HotfixTrustPolicy::RequireEd25519 { trusted_keys } => {
            if sig_alg != HOTFIX_SIG_ALG_ED25519 {
                return Err(HotfixPackError::SignatureInvalid(
                    "unsigned hotfix pack rejected under RequireEd25519 policy".to_string(),
                ));
            }
            if trusted_keys.is_empty() {
                return Err(HotfixPackError::SignatureInvalid(
                    "trusted_keys list is empty".to_string(),
                ));
            }
            let sig_msg =
                build_signing_input(&body[..signed_header_end], jbc_len_u64, &jbc_sha256);
            let verified_sig = if !key_id.is_empty() {
                trusted_keys
                    .iter()
                    .any(|(kid, pk)| kid == &key_id && ed25519_verify(pk, &sig_msg, &signature))
            } else {
                trusted_keys
                    .iter()
                    .any(|(_, pk)| ed25519_verify(pk, &sig_msg, &signature))
            };
            if !verified_sig {
                return Err(HotfixPackError::SignatureInvalid(
                    "Ed25519 signature verification failed".to_string(),
                ));
            }
        }
        HotfixTrustPolicy::AllowUnsignedDev => {
            if sig_alg == HOTFIX_SIG_ALG_UNSIGNED && signature != [0u8; 64] {
                return Err(HotfixPackError::SignatureInvalid(
                    "unsigned hotfix pack must carry all-zero signature".to_string(),
                ));
            }
        }
    }

    // 6 阶段 `.jbc` 校验与包头双指纹核验
    let verified = verify_jbc_bytes(file_label, &jbc_bytes)
        .map_err(HotfixPackError::VerifyFailed)?;
    let module = verified.module();
    if (module.flags & jbc_flags::HOTFIX_PACK) == 0 {
        return Err(HotfixPackError::InvalidPack(
            "embedded .jbc missing jbc_flags::HOTFIX_PACK".to_string(),
        ));
    }
    if module.cold_schema_hash != pack_cold_table_hash {
        return Err(HotfixPackError::InvalidPack(
            "pack_cold_table_hash mismatch with embedded .jbc".to_string(),
        ));
    }
    if module.export_abi_hash != pack_export_abi_hash {
        return Err(HotfixPackError::InvalidPack(
            "pack_export_abi_hash mismatch with embedded .jbc".to_string(),
        ));
    }

    Ok(DecodedHotfixPack {
        header: HotfixPackHeader {
            format_ver,
            hotfix_rev,
            min_host_abi,
            pack_cold_table_hash,
            pack_export_abi_hash,
            sig_alg,
            flags,
            target_app_id,
            key_id,
            signature,
        },
        jbc_bytes,
        jbc_sha256,
        verified,
    })
}

/// 跨模块结构化 `RegTy` 等价比较：对携带 `LayoutId` 的类型按结构指纹比较，免疫 `LayoutId` 重排。
fn reg_ty_structurally_matches(
    lhs_layouts: &[TypeLayout],
    lhs: RegTy,
    rhs_layouts: &[TypeLayout],
    rhs: RegTy,
) -> bool {
    match (lhs, rhs) {
        (RegTy::MutPtr(l1), RegTy::MutPtr(l2))
        | (RegTy::ConstPtr(l1), RegTy::ConstPtr(l2))
        | (RegTy::StateView(l1), RegTy::StateView(l2))
        | (RegTy::Slice(l1), RegTy::Slice(l2))
        | (RegTy::OptSlice(l1), RegTy::OptSlice(l2))
        | (RegTy::HotHandle(l1), RegTy::HotHandle(l2)) => {
            if l1 == l2
                && lhs_layouts.get(l1 as usize).map(|l| &l.canonical_name)
                    == rhs_layouts.get(l2 as usize).map(|l| &l.canonical_name)
            {
                return true;
            }
            match (
                compute_cold_schema_hash(lhs_layouts, l1),
                compute_cold_schema_hash(rhs_layouts, l2),
            ) {
                (Ok(h1), Ok(h2)) => h1 == h2,
                _ => false,
            }
        }
        _ => lhs == rhs,
    }
}

/// 校核热更包导出函数与基线模块的非遮蔽约束及导出 ABI 契约（供 `desktop_update` 与 `vm_hotfix` 共用）。
pub fn check_hotfix_export_abi_and_shadowing(
    base_module: &VerifiedModule,
    hotfix_module: &VerifiedModule,
    abi_policy: &HotfixAbiPolicy,
) -> Result<(), HotfixPackError> {
    let base = base_module.module();
    let hf = hotfix_module.module();

    // 1. 基线中所有非 Hotfix（Normal / State）函数名称表
    let mut base_cold_names: HashMap<&str, ModuleKind> = HashMap::new();
    for f in &base.functions {
        if f.module_kind != ModuleKind::Hotfix {
            base_cold_names.insert(f.name.as_str(), f.module_kind);
        }
    }

    // 2. 收集热更包所有公开导出函数（排除 `__hotfix_priv$` 内部私有辅助函数）
    let mut hf_exports: HashMap<&str, &crate::jbc::JbcFunc> = HashMap::new();
    for f in &hf.functions {
        if f.name.starts_with(HOTFIX_PRIV_PREFIX) {
            continue;
        }
        if base_cold_names.contains_key(f.name.as_str()) {
            return Err(HotfixPackError::ShadowsColdFn(f.name.clone()));
        }
        hf_exports.insert(f.name.as_str(), f);
    }

    // 3. 按策略校验导出签名
    match abi_policy {
        HotfixAbiPolicy::Any => Ok(()),
        HotfixAbiPolicy::RequiredExports(specs) => {
            for spec in specs {
                let Some(&hf_fn) = hf_exports.get(spec.name.as_str()) else {
                    return Err(HotfixPackError::AbiIncompatible(format!(
                        "missing required hotfix export '{}'",
                        spec.name
                    )));
                };
                let actual_params =
                    &hf_fn.reg_types[..(hf_fn.param_reg_slots as usize).min(hf_fn.reg_types.len())];
                let actual_is_async = (hf_fn.fn_flags & fn_flags::IS_ASYNC) != 0;
                if actual_params != spec.param_reg_tys.as_slice()
                    || hf_fn.has_sret != spec.has_sret
                    || actual_is_async != spec.is_async
                    || hf_fn.ret_reg_ty != spec.ret_reg_ty
                {
                    return Err(HotfixPackError::AbiIncompatible(format!(
                        "signature mismatch on export '{}'",
                        spec.name
                    )));
                }
            }
            Ok(())
        }
        HotfixAbiPolicy::MatchBaseHotfixExports => {
            for base_fn in &base.functions {
                if base_fn.module_kind != ModuleKind::Hotfix
                    || base_fn.name.starts_with(HOTFIX_PRIV_PREFIX)
                {
                    continue;
                }
                let Some(&hf_fn) = hf_exports.get(base_fn.name.as_str()) else {
                    return Err(HotfixPackError::AbiIncompatible(format!(
                        "missing base hotfix export '{}'",
                        base_fn.name
                    )));
                };
                let base_params = &base_fn.reg_types
                    [..(base_fn.param_reg_slots as usize).min(base_fn.reg_types.len())];
                let hf_params =
                    &hf_fn.reg_types[..(hf_fn.param_reg_slots as usize).min(hf_fn.reg_types.len())];
                let base_async = (base_fn.fn_flags & fn_flags::IS_ASYNC) != 0;
                let hf_async = (hf_fn.fn_flags & fn_flags::IS_ASYNC) != 0;

                let params_match = base_params.len() == hf_params.len()
                    && base_params.iter().zip(hf_params.iter()).all(|(&bp, &hp)| {
                        reg_ty_structurally_matches(&base.layouts, bp, &hf.layouts, hp)
                    });
                let ret_match = reg_ty_structurally_matches(
                    &base.layouts,
                    base_fn.ret_reg_ty,
                    &hf.layouts,
                    hf_fn.ret_reg_ty,
                );
                if !params_match
                    || base_fn.has_sret != hf_fn.has_sret
                    || base_async != hf_async
                    || !ret_match
                {
                    return Err(HotfixPackError::AbiIncompatible(format!(
                        "signature mismatch on base hotfix export '{}'",
                        base_fn.name
                    )));
                }
            }
            Ok(())
        }
    }
}
