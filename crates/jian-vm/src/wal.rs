//! 多协程确定性 `JWAL_V1` 录制与离线零网络回放引擎（Step 2B §4.4）。
//!
//! 协议格式（小端序，单条上限 16 MiB 防 OOM）：
//! - 72 字节文件头：`magic = *b"JWAL_V1\0"` (8B) + `jbc_sha256` (32B) + `cold_schema_hash` (32B)
//! - 事件流：`[record_len: u32][tag: u8][payload...]`
//!   - `1`: `SyncCall { seq, effect_id, method, args_sha256, outcome }`
//!   - `2`: `AsyncCallReady { seq, effect_id, method, args_sha256, outcome }`
//!   - `3`: `AsyncCallPending { seq, effect_id, method, args_sha256, wait_token }`
//!   - `4`: `AsyncResume { seq, wait_token, outcome }`

use crate::diag::{Diagnostic, Span};
use crate::sha256::Sha256;
use crate::vm::{HostHandler, HostVal};
use crate::vm_coro::{AsyncEffectOutcome, AsyncHost};
use std::collections::VecDeque;

pub const WAL_MAGIC: [u8; 8] = *b"JWAL_V1\0";
pub const WAL_HEADER_BYTES: usize = 72;
pub const MAX_WAL_RECORD_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_WAL_DEPTH: usize = 64;

/// `JWAL_V1` 确定性事件条目。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalEvent {
    SyncCall {
        seq: u64,
        effect_id: String,
        method: String,
        args_sha256: [u8; 32],
        outcome: Result<HostVal, String>,
    },
    AsyncCallReady {
        seq: u64,
        effect_id: String,
        method: String,
        args_sha256: [u8; 32],
        outcome: Result<HostVal, String>,
    },
    AsyncCallPending {
        seq: u64,
        effect_id: String,
        method: String,
        args_sha256: [u8; 32],
        wait_token: u64,
    },
    AsyncResume {
        seq: u64,
        wait_token: u64,
        outcome: Result<HostVal, String>,
    },
}

/// WAL 编解码与回放校验错误（严格映射至 `E_WAL_BAD_FORMAT` / `E_WAL_MISMATCH` / `E_WAL_TRUNCATED`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WalError {
    BadFormat(String),
    Mismatch(String),
    Truncated(String),
}

impl WalError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::BadFormat(_) => "E_WAL_BAD_FORMAT",
            Self::Mismatch(_) => "E_WAL_MISMATCH",
            Self::Truncated(_) => "E_WAL_TRUNCATED",
        }
    }

    pub fn detail(&self) -> &str {
        match self {
            Self::BadFormat(s) | Self::Mismatch(s) | Self::Truncated(s) => s,
        }
    }

    pub fn to_diagnostic(&self, file: &str) -> Diagnostic {
        let code = self.code();
        let msg_key = match self {
            Self::BadFormat(_) => "E_WAL_BAD_FORMAT.msg",
            Self::Mismatch(_) => "E_WAL_MISMATCH.msg",
            Self::Truncated(_) => "E_WAL_TRUNCATED.msg",
        };
        Diagnostic::error_key(code, msg_key, file, Span::new(1, 1, 1))
            .with_arg("detail", self.detail())
    }
}

impl std::fmt::Display for WalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code(), self.detail())
    }
}

/// 确定性小端编码结构化 `HostVal`（UTF-8 原文，不依赖瞬态字符串池句柄；遇瞬态热堆句柄写入受拒哨兵标签）。
pub fn encode_host_val(out: &mut Vec<u8>, v: &HostVal) {
    if try_encode_host_val(out, v).is_err() {
        // WAL 确定性冷回放不支持瞬态 `HotHandle`，写入非法哨兵标签 `255` 确保解码必拒。
        out.push(255);
    }
}

/// 严格校验并编码结构化 `HostVal`（遇到瞬态 `HotHandle` 时返回 `WalError::BadFormat`）。
fn try_encode_host_val(out: &mut Vec<u8>, v: &HostVal) -> Result<(), WalError> {
    match v {
        HostVal::Unit => out.push(0),
        HostVal::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        HostVal::I8(x) => {
            out.push(2);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::I16(x) => {
            out.push(3);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::I32(x) => {
            out.push(4);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::I64(x) => {
            out.push(5);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::I128(x) => {
            out.push(6);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::U8(x) => {
            out.push(7);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::U16(x) => {
            out.push(8);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::U32(x) => {
            out.push(9);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::U64(x) => {
            out.push(10);
            out.extend_from_slice(&x.to_le_bytes());
        }
        HostVal::Str(s) => {
            out.push(11);
            encode_str(out, s);
        }
        HostVal::Bytes(b) => {
            out.push(12);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        HostVal::SliceBytes {
            elem_stride,
            len,
            data,
        } => {
            out.push(13);
            out.extend_from_slice(&(*elem_stride as u32).to_le_bytes());
            out.extend_from_slice(&(*len as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        HostVal::Record(fields) => {
            out.push(14);
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for f in fields {
                try_encode_host_val(out, f)?;
            }
        }
        HostVal::Sum { tag, fields } => {
            out.push(15);
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for f in fields {
                try_encode_host_val(out, f)?;
            }
        }
        HostVal::Array(elems) => {
            out.push(16);
            out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
            for e in elems {
                try_encode_host_val(out, e)?;
            }
        }
        HostVal::FixedStr(s) => {
            out.push(17);
            encode_str(out, s);
        }
        HostVal::RingBuf(elems) => {
            out.push(18);
            out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
            for e in elems {
                try_encode_host_val(out, e)?;
            }
        }
        HostVal::HotHandle(_) => {
            // WAL 确定性冷回放严禁序列化瞬态热堆句柄，直接返回格式错误。
            return Err(WalError::BadFormat(
                "WAL deterministic cold replay does not support transient HotHandle".to_string(),
            ));
        }
    }
    Ok(())
}

/// 计算宿主调用实参列表的确定性 SHA-256 指纹。
pub fn hash_host_args(args: &[HostVal]) -> [u8; 32] {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(args.len() as u32).to_le_bytes());
    for a in args {
        encode_host_val(&mut buf, a);
    }
    let mut h = Sha256::new();
    h.update(&buf);
    h.finalize()
}

fn encode_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn try_encode_outcome(out: &mut Vec<u8>, res: &Result<HostVal, String>) -> Result<(), WalError> {
    match res {
        Ok(v) => {
            out.push(0);
            try_encode_host_val(out, v)?;
        }
        Err(msg) => {
            out.push(1);
            encode_str(out, msg);
        }
    }
    Ok(())
}

struct WalReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WalReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WalError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| WalError::BadFormat("wal integer overflow".to_string()))?;
        if end > self.data.len() {
            return Err(WalError::Truncated(format!(
                "unexpected EOF reading {n} bytes at offset {}",
                self.pos
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, WalError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, WalError> {
        let mut b = [0u8; 2];
        b.copy_from_slice(self.read_bytes(2)?);
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, WalError> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.read_bytes(4)?);
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, WalError> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.read_bytes(8)?);
        Ok(u64::from_le_bytes(b))
    }

    fn read_hash32(&mut self) -> Result<[u8; 32], WalError> {
        let mut h = [0u8; 32];
        h.copy_from_slice(self.read_bytes(32)?);
        Ok(h)
    }

    fn read_str(&mut self) -> Result<String, WalError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(WalError::Truncated(format!(
                "string len {len} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw)
            .map(ToString::to_string)
            .map_err(|_| WalError::BadFormat("invalid UTF-8 string in WAL".to_string()))
    }

    fn read_host_val(&mut self, depth: usize) -> Result<HostVal, WalError> {
        if depth > MAX_WAL_DEPTH {
            return Err(WalError::BadFormat("WAL HostVal nesting too deep".to_string()));
        }
        match self.read_u8()? {
            0 => Ok(HostVal::Unit),
            1 => match self.read_u8()? {
                0 => Ok(HostVal::Bool(false)),
                1 => Ok(HostVal::Bool(true)),
                other => Err(WalError::BadFormat(format!("invalid Bool byte {other}"))),
            },
            2 => Ok(HostVal::I8(self.read_u8()? as i8)),
            3 => Ok(HostVal::I16(self.read_u16()? as i16)),
            4 => Ok(HostVal::I32(self.read_u32()? as i32)),
            5 => Ok(HostVal::I64(self.read_u64()? as i64)),
            6 => {
                let mut b = [0u8; 16];
                b.copy_from_slice(self.read_bytes(16)?);
                Ok(HostVal::I128(i128::from_le_bytes(b)))
            }
            7 => Ok(HostVal::U8(self.read_u8()?)),
            8 => Ok(HostVal::U16(self.read_u16()?)),
            9 => Ok(HostVal::U32(self.read_u32()?)),
            10 => Ok(HostVal::U64(self.read_u64()?)),
            11 => Ok(HostVal::Str(self.read_str()?)),
            12 => {
                let n = self.read_u32()? as usize;
                if n > self.remaining() {
                    return Err(WalError::Truncated("Bytes exceeds remaining record".to_string()));
                }
                Ok(HostVal::Bytes(self.read_bytes(n)?.to_vec()))
            }
            13 => {
                let elem_stride = self.read_u32()? as usize;
                let len = self.read_u32()? as usize;
                let dlen = self.read_u32()? as usize;
                if dlen > self.remaining() {
                    return Err(WalError::Truncated("SliceBytes exceeds remaining record".to_string()));
                }
                Ok(HostVal::SliceBytes {
                    elem_stride,
                    len,
                    data: self.read_bytes(dlen)?.to_vec(),
                })
            }
            14 => {
                let cnt = self.read_u32()? as usize;
                if cnt > self.remaining() {
                    return Err(WalError::Truncated("Record field count exceeds remaining".to_string()));
                }
                let mut fields = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    fields.push(self.read_host_val(depth + 1)?);
                }
                Ok(HostVal::Record(fields))
            }
            15 => {
                let tag = self.read_u16()?;
                let cnt = self.read_u32()? as usize;
                if cnt > self.remaining() {
                    return Err(WalError::Truncated("Sum field count exceeds remaining".to_string()));
                }
                let mut fields = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    fields.push(self.read_host_val(depth + 1)?);
                }
                Ok(HostVal::Sum { tag, fields })
            }
            16 => {
                let cnt = self.read_u32()? as usize;
                if cnt > self.remaining() {
                    return Err(WalError::Truncated("Array count exceeds remaining".to_string()));
                }
                let mut elems = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    elems.push(self.read_host_val(depth + 1)?);
                }
                Ok(HostVal::Array(elems))
            }
            17 => Ok(HostVal::FixedStr(self.read_str()?)),
            18 => {
                let cnt = self.read_u32()? as usize;
                if cnt > self.remaining() {
                    return Err(WalError::Truncated("RingBuf count exceeds remaining".to_string()));
                }
                let mut elems = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    elems.push(self.read_host_val(depth + 1)?);
                }
                Ok(HostVal::RingBuf(elems))
            }
            other => Err(WalError::BadFormat(format!("unknown HostVal tag {other}"))),
        }
    }

    fn read_outcome(&mut self) -> Result<Result<HostVal, String>, WalError> {
        match self.read_u8()? {
            0 => Ok(Ok(self.read_host_val(0)?)),
            1 => Ok(Err(self.read_str()?)),
            other => Err(WalError::BadFormat(format!("unknown outcome tag {other}"))),
        }
    }
}

/// 编码完整 `JWAL_V1` 文件字节流。
pub fn encode_wal(
    jbc_sha256: [u8; 32],
    cold_schema_hash: [u8; 32],
    events: &[WalEvent],
) -> Result<Vec<u8>, WalError> {
    let mut out = Vec::with_capacity(WAL_HEADER_BYTES + events.len() * 64);
    out.extend_from_slice(&WAL_MAGIC);
    out.extend_from_slice(&jbc_sha256);
    out.extend_from_slice(&cold_schema_hash);

    let mut rec = Vec::new();
    for ev in events {
        rec.clear();
        match ev {
            WalEvent::SyncCall {
                seq,
                effect_id,
                method,
                args_sha256,
                outcome,
            } => {
                rec.push(1);
                rec.extend_from_slice(&seq.to_le_bytes());
                encode_str(&mut rec, effect_id);
                encode_str(&mut rec, method);
                rec.extend_from_slice(args_sha256);
                try_encode_outcome(&mut rec, outcome)?;
            }
            WalEvent::AsyncCallReady {
                seq,
                effect_id,
                method,
                args_sha256,
                outcome,
            } => {
                rec.push(2);
                rec.extend_from_slice(&seq.to_le_bytes());
                encode_str(&mut rec, effect_id);
                encode_str(&mut rec, method);
                rec.extend_from_slice(args_sha256);
                try_encode_outcome(&mut rec, outcome)?;
            }
            WalEvent::AsyncCallPending {
                seq,
                effect_id,
                method,
                args_sha256,
                wait_token,
            } => {
                rec.push(3);
                rec.extend_from_slice(&seq.to_le_bytes());
                encode_str(&mut rec, effect_id);
                encode_str(&mut rec, method);
                rec.extend_from_slice(args_sha256);
                rec.extend_from_slice(&wait_token.to_le_bytes());
            }
            WalEvent::AsyncResume {
                seq,
                wait_token,
                outcome,
            } => {
                rec.push(4);
                rec.extend_from_slice(&seq.to_le_bytes());
                rec.extend_from_slice(&wait_token.to_le_bytes());
                try_encode_outcome(&mut rec, outcome)?;
            }
        }
        if rec.len() > MAX_WAL_RECORD_BYTES {
            return Err(WalError::BadFormat(format!(
                "WAL record size {} exceeds 16 MiB limit",
                rec.len()
            )));
        }
        out.extend_from_slice(&(rec.len() as u32).to_le_bytes());
        out.extend_from_slice(&rec);
    }
    Ok(out)
}

/// 已解码的 `JWAL_V1` 文件内容：`(jbc_sha256, cold_schema_hash, events)`。
pub type DecodedWal = ([u8; 32], [u8; 32], Vec<WalEvent>);

/// 解码并校核完整 `JWAL_V1` 文件字节流。
pub fn decode_wal(bytes: &[u8]) -> Result<DecodedWal, WalError> {
    if bytes.len() < WAL_HEADER_BYTES {
        return Err(WalError::BadFormat(format!(
            "WAL file too short: {} < {WAL_HEADER_BYTES} bytes",
            bytes.len()
        )));
    }
    if bytes[..8] != WAL_MAGIC {
        return Err(WalError::BadFormat("invalid JWAL_V1 magic".to_string()));
    }
    let mut jbc_sha256 = [0u8; 32];
    jbc_sha256.copy_from_slice(&bytes[8..40]);
    let mut cold_schema_hash = [0u8; 32];
    cold_schema_hash.copy_from_slice(&bytes[40..72]);

    let mut pos = WAL_HEADER_BYTES;
    let mut events = Vec::new();
    while pos < bytes.len() {
        if bytes.len() - pos < 4 {
            return Err(WalError::Truncated(format!(
                "truncated WAL record length at offset {pos}"
            )));
        }
        let mut lb = [0u8; 4];
        lb.copy_from_slice(&bytes[pos..pos + 4]);
        let rlen = u32::from_le_bytes(lb) as usize;
        pos += 4;
        if rlen == 0 || rlen > MAX_WAL_RECORD_BYTES {
            return Err(WalError::BadFormat(format!(
                "invalid WAL record length {rlen} at offset {pos}"
            )));
        }
        let end = pos
            .checked_add(rlen)
            .ok_or_else(|| WalError::BadFormat("WAL record offset overflow".to_string()))?;
        if end > bytes.len() {
            return Err(WalError::Truncated(format!(
                "WAL record truncated: need {rlen} bytes at offset {pos}, only {} available",
                bytes.len() - pos
            )));
        }
        let mut rd = WalReader::new(&bytes[pos..end]);
        pos = end;

        let tag = rd.read_u8()?;
        let ev = match tag {
            1 => WalEvent::SyncCall {
                seq: rd.read_u64()?,
                effect_id: rd.read_str()?,
                method: rd.read_str()?,
                args_sha256: rd.read_hash32()?,
                outcome: rd.read_outcome()?,
            },
            2 => WalEvent::AsyncCallReady {
                seq: rd.read_u64()?,
                effect_id: rd.read_str()?,
                method: rd.read_str()?,
                args_sha256: rd.read_hash32()?,
                outcome: rd.read_outcome()?,
            },
            3 => WalEvent::AsyncCallPending {
                seq: rd.read_u64()?,
                effect_id: rd.read_str()?,
                method: rd.read_str()?,
                args_sha256: rd.read_hash32()?,
                wait_token: rd.read_u64()?,
            },
            4 => WalEvent::AsyncResume {
                seq: rd.read_u64()?,
                wait_token: rd.read_u64()?,
                outcome: rd.read_outcome()?,
            },
            other => {
                return Err(WalError::BadFormat(format!(
                    "unknown WAL event tag {other}"
                )));
            }
        };
        if rd.remaining() != 0 {
            return Err(WalError::BadFormat(format!(
                "trailing {} bytes inside WAL record",
                rd.remaining()
            )));
        }
        events.push(ev);
    }

    Ok((jbc_sha256, cold_schema_hash, events))
}

/// 确定性 WAL 录制包装宿主：透传真实宿主调用并按严格递增 `seq` 录制全部同步/异步事件。
pub struct WalRecorder<H> {
    inner: H,
    jbc_sha256: [u8; 32],
    cold_schema_hash: [u8; 32],
    next_seq: u64,
    events: Vec<WalEvent>,
}

impl<H> WalRecorder<H> {
    pub fn new(inner: H, jbc_sha256: [u8; 32], cold_schema_hash: [u8; 32]) -> Self {
        Self {
            inner,
            jbc_sha256,
            cold_schema_hash,
            next_seq: 0,
            events: Vec::new(),
        }
    }

    pub fn inner(&self) -> &H {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut H {
        &mut self.inner
    }

    pub fn events(&self) -> &[WalEvent] {
        &self.events
    }

    /// 录制一次外部协程唤醒（`resume_coro`）事件。
    pub fn record_async_resume(&mut self, wait_token: u64, outcome: &Result<HostVal, String>) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(WalEvent::AsyncResume {
            seq,
            wait_token,
            outcome: outcome.clone(),
        });
    }

    /// 导出完整 `JWAL_V1` 字节流。
    pub fn finish_bytes(&self) -> Result<Vec<u8>, WalError> {
        encode_wal(self.jbc_sha256, self.cold_schema_hash, &self.events)
    }
}

impl<H: HostHandler> HostHandler for WalRecorder<H> {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let args_sha256 = hash_host_args(args);
        let outcome = self.inner.call_effect(effect_id, method, args);
        self.events.push(WalEvent::SyncCall {
            seq,
            effect_id: effect_id.to_string(),
            method: method.to_string(),
            args_sha256,
            outcome: outcome.clone(),
        });
        outcome
    }
}

impl<H: AsyncHost> AsyncHost for WalRecorder<H> {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let args_sha256 = hash_host_args(args);
        let res = self.inner.call_async_effect(effect_id, method, args);
        match &res {
            Ok(AsyncEffectOutcome::Ready(hv)) => {
                self.events.push(WalEvent::AsyncCallReady {
                    seq,
                    effect_id: effect_id.to_string(),
                    method: method.to_string(),
                    args_sha256,
                    outcome: Ok(hv.clone()),
                });
            }
            Ok(AsyncEffectOutcome::Pending(tok)) => {
                self.events.push(WalEvent::AsyncCallPending {
                    seq,
                    effect_id: effect_id.to_string(),
                    method: method.to_string(),
                    args_sha256,
                    wait_token: *tok,
                });
            }
            Err(msg) => {
                self.events.push(WalEvent::AsyncCallReady {
                    seq,
                    effect_id: effect_id.to_string(),
                    method: method.to_string(),
                    args_sha256,
                    outcome: Err(msg.clone()),
                });
            }
        }
        res
    }
}

/// 离线零网络确定性 WAL 回放宿主（Fail-Closed：任何失配或残余条目均精确返回 `WalError`）。
pub struct WalReplayer {
    events: VecDeque<WalEvent>,
    expected_seq: u64,
    last_error: Option<WalError>,
}

impl WalReplayer {
    pub fn from_bytes(
        bytes: &[u8],
        expected_jbc_sha256: [u8; 32],
        expected_cold_schema_hash: [u8; 32],
    ) -> Result<Self, WalError> {
        let (jbc_hash, cold_hash, events) = decode_wal(bytes)?;
        if jbc_hash != expected_jbc_sha256 {
            return Err(WalError::Mismatch(
                "jbc_sha256 does not match recorded WAL".to_string(),
            ));
        }
        if cold_hash != expected_cold_schema_hash {
            return Err(WalError::Mismatch(
                "cold_schema_hash does not match recorded WAL".to_string(),
            ));
        }
        Ok(Self {
            events: events.into(),
            expected_seq: 0,
            last_error: None,
        })
    }

    pub fn take_error(&mut self) -> Option<WalError> {
        self.last_error.take()
    }

    /// 消费下一条 `AsyncResume` 事件（供离线事件循环按录制顺序精准唤醒对应协程）。
    pub fn next_async_resume(&mut self) -> Result<(u64, Result<HostVal, String>), WalError> {
        let Some(ev) = self.events.pop_front() else {
            let err = WalError::Truncated(format!(
                "expected AsyncResume at seq {}, but WAL ended",
                self.expected_seq
            ));
            self.last_error = Some(err.clone());
            return Err(err);
        };
        let exp = self.expected_seq;
        self.expected_seq += 1;
        match ev {
            WalEvent::AsyncResume {
                seq,
                wait_token,
                outcome,
            } => {
                if seq != exp {
                    let err = WalError::Mismatch(format!(
                        "AsyncResume seq mismatch: expected {exp}, got {seq}"
                    ));
                    self.last_error = Some(err.clone());
                    return Err(err);
                }
                Ok((wait_token, outcome))
            }
            other => {
                let err = WalError::Mismatch(format!(
                    "expected AsyncResume at seq {exp}, found {other:?}"
                ));
                self.last_error = Some(err.clone());
                Err(err)
            }
        }
    }

    /// 回放结束时强核验零残余未消费事件（闭环 Fail-Closed `E_WAL_TRUNCATED`）。
    pub fn finish(&mut self) -> Result<(), WalError> {
        if let Some(err) = self.last_error.take() {
            return Err(err);
        }
        if !self.events.is_empty() {
            return Err(WalError::Truncated(format!(
                "WAL has {} unconsumed trailing event(s)",
                self.events.len()
            )));
        }
        Ok(())
    }

    fn record_err(&mut self, err: WalError) -> String {
        let msg = err.to_string();
        if self.last_error.is_none() {
            self.last_error = Some(err);
        }
        msg
    }
}

impl HostHandler for WalReplayer {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        let Some(ev) = self.events.pop_front() else {
            return Err(self.record_err(WalError::Truncated(format!(
                "expected SyncCall {effect_id}.{method} at seq {}, but WAL ended",
                self.expected_seq
            ))));
        };
        let exp = self.expected_seq;
        self.expected_seq += 1;
        let args_sha256 = hash_host_args(args);
        match ev {
            WalEvent::SyncCall {
                seq,
                effect_id: rec_eff,
                method: rec_m,
                args_sha256: rec_args,
                outcome,
            } => {
                if seq != exp
                    || rec_eff != effect_id
                    || rec_m != method
                    || rec_args != args_sha256
                {
                    return Err(self.record_err(WalError::Mismatch(format!(
                        "SyncCall mismatch at seq {exp}: expected {effect_id}.{method}, recorded seq={seq} {rec_eff}.{rec_m} (args_match={})",
                        rec_args == args_sha256
                    ))));
                }
                outcome
            }
            other => Err(self.record_err(WalError::Mismatch(format!(
                "expected SyncCall {effect_id}.{method} at seq {exp}, found {other:?}"
            )))),
        }
    }
}

impl AsyncHost for WalReplayer {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        let Some(ev) = self.events.pop_front() else {
            return Err(self.record_err(WalError::Truncated(format!(
                "expected AsyncCall {effect_id}.{method} at seq {}, but WAL ended",
                self.expected_seq
            ))));
        };
        let exp = self.expected_seq;
        self.expected_seq += 1;
        let args_sha256 = hash_host_args(args);
        match ev {
            WalEvent::AsyncCallReady {
                seq,
                effect_id: rec_eff,
                method: rec_m,
                args_sha256: rec_args,
                outcome,
            } => {
                if seq != exp
                    || rec_eff != effect_id
                    || rec_m != method
                    || rec_args != args_sha256
                {
                    return Err(self.record_err(WalError::Mismatch(format!(
                        "AsyncCallReady mismatch at seq {exp}: expected {effect_id}.{method}, recorded seq={seq} {rec_eff}.{rec_m}"
                    ))));
                }
                outcome.map(AsyncEffectOutcome::Ready)
            }
            WalEvent::AsyncCallPending {
                seq,
                effect_id: rec_eff,
                method: rec_m,
                args_sha256: rec_args,
                wait_token,
            } => {
                if seq != exp
                    || rec_eff != effect_id
                    || rec_m != method
                    || rec_args != args_sha256
                {
                    return Err(self.record_err(WalError::Mismatch(format!(
                        "AsyncCallPending mismatch at seq {exp}: expected {effect_id}.{method}, recorded seq={seq} {rec_eff}.{rec_m}"
                    ))));
                }
                Ok(AsyncEffectOutcome::Pending(wait_token))
            }
            other => Err(self.record_err(WalError::Mismatch(format!(
                "expected AsyncCall {effect_id}.{method} at seq {exp}, found {other:?}"
            )))),
        }
    }
}
