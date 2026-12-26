//! 桌面单文件 `.exe` 双槽分级热更新管理器（3 态防变砖状态机 + 并发启动锁 + 整包升级自清理）。
//!
//! 磁盘目录布局（`<hotfix_dir>`）：
//! - `state.meta`（104B 定长，`JIAN_DHS_V1\0` + 末尾 SHA-256）；
//! - `slot_a.jhf` / `slot_b.jhf`（双热更槽）；
//! - `hotfix.lock`（基于 `OpenOptions::create_new` 的排他操作锁，支持死锁/超时陈旧锁清理）；
//! - `trial.owner`（试启动进程 PID 标记，防双实例并发启动时误触发假回滚）。

use crate::hotfix_pack::{
    check_hotfix_export_abi_and_shadowing, decode_and_verify_hotfix_pack, DecodedHotfixPack,
    HotfixAbiPolicy, HotfixPackError, HotfixTrustPolicy,
};
use crate::jbc_verify::VerifiedModule;
use crate::layout::verify_cold_schema_entries;
use crate::sha256::sha256_bytes;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// 桌面热更元数据文件魔数。
pub const DESKTOP_STATE_MAGIC: [u8; 12] = *b"JIAN_DHS_V1\0";
/// `state.meta` 固定字节长度：`12(magic) + 1 + 1 + 1 + 1 + 8 + 8 + 8 + 32 + 32(sha256) = 104`。
const DESKTOP_STATE_META_LEN: usize = 104;
const LOCK_STALE_MS: u128 = 30_000;
const LOCK_TIMEOUT_MS: u64 = 2_000;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// 桌面端热更 3 态防变砖健康状态机。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DesktopHealthState {
    Healthy = 0,
    StagedPendingFirstBoot = 1,
    TrialBootInProgress = 2,
}

impl DesktopHealthState {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Healthy),
            1 => Some(Self::StagedPendingFirstBoot),
            2 => Some(Self::TrialBootInProgress),
            _ => None,
        }
    }
}

/// 持久化于 `<hotfix_dir>/state.meta` 的确定性状态记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DesktopStateMeta {
    pub active_slot: u8,
    pub prev_slot: u8,
    pub health_state: DesktopHealthState,
    pub active_rev: u64,
    pub prev_rev: u64,
    pub highest_seen_rev: u64,
    pub base_jbc_sha256: [u8; 32],
}

impl DesktopStateMeta {
    fn baseline(base_jbc_sha256: [u8; 32]) -> Self {
        Self {
            active_slot: 0,
            prev_slot: 0,
            health_state: DesktopHealthState::Healthy,
            active_rev: 0,
            prev_rev: 0,
            highest_seen_rev: 0,
            base_jbc_sha256,
        }
    }

    fn encode(&self) -> [u8; DESKTOP_STATE_META_LEN] {
        let mut buf = [0u8; DESKTOP_STATE_META_LEN];
        buf[0..12].copy_from_slice(&DESKTOP_STATE_MAGIC);
        buf[12] = self.active_slot;
        buf[13] = self.prev_slot;
        buf[14] = self.health_state as u8;
        buf[15] = 0;
        buf[16..24].copy_from_slice(&self.active_rev.to_le_bytes());
        buf[24..32].copy_from_slice(&self.prev_rev.to_le_bytes());
        buf[32..40].copy_from_slice(&self.highest_seen_rev.to_le_bytes());
        buf[40..72].copy_from_slice(&self.base_jbc_sha256);
        let digest = sha256_bytes(&buf[..72]);
        buf[72..104].copy_from_slice(&digest);
        buf
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != DESKTOP_STATE_META_LEN {
            return Err(format!(
                "invalid state.meta length {} != {}",
                bytes.len(),
                DESKTOP_STATE_META_LEN
            ));
        }
        if bytes[0..12] != DESKTOP_STATE_MAGIC {
            return Err("invalid state.meta magic".to_string());
        }
        if sha256_bytes(&bytes[..72]) != bytes[72..104] {
            return Err("state.meta trailing SHA-256 mismatch".to_string());
        }
        let active_slot = bytes[12];
        let prev_slot = bytes[13];
        if active_slot > 2 || prev_slot > 2 {
            return Err("state.meta slot index out of range 0..=2".to_string());
        }
        let health_state = DesktopHealthState::from_u8(bytes[14])
            .ok_or_else(|| format!("invalid health_state {}", bytes[14]))?;
        if bytes[15] != 0 {
            return Err("state.meta reserved byte must be zero".to_string());
        }
        let active_rev = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let prev_rev = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let highest_seen_rev = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        if (active_slot == 0) != (active_rev == 0) || (prev_slot == 0) != (prev_rev == 0) {
            return Err("state.meta slot/rev invariant mismatch".to_string());
        }
        if highest_seen_rev < active_rev || highest_seen_rev < prev_rev {
            return Err("state.meta highest_seen_rev invariant mismatch".to_string());
        }
        let mut base_jbc_sha256 = [0u8; 32];
        base_jbc_sha256.copy_from_slice(&bytes[40..72]);
        Ok(Self {
            active_slot,
            prev_slot,
            health_state,
            active_rev,
            prev_rev,
            highest_seen_rev,
            base_jbc_sha256,
        })
    }
}

/// 暂存新热更包的结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DesktopApplyOutcome {
    Staged { slot: u8, rev: u64 },
    RequiresFullUpgrade {
        state_name: String,
        expected_hex: String,
        found_hex: String,
    },
}

/// 启动阶段成功加载的桌面端热更载荷。
#[derive(Clone, Debug)]
pub struct DesktopStartupHotfix {
    pub slot: u8,
    pub rev: u64,
    pub jhf_bytes: Vec<u8>,
    pub decoded: DecodedHotfixPack,
    pub needs_mark_healthy: bool,
}

/// 桌面单文件 `.exe` 双槽热更新管理器。
#[derive(Clone, Debug)]
pub struct DesktopHotfixManager {
    root_dir: PathBuf,
}

struct HotfixLockGuard {
    lock_path: PathBuf,
}

impl Drop for HotfixLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn now_epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        if Path::new("/proc").exists() {
            return Path::new(&format!("/proc/{pid}")).exists();
        }
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        let Ok(out) = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
        else {
            return false;
        };
        if !out.status.success() {
            return false;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        stdout.contains(&format!("\"{pid}\""))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn sync_parent_dir(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(d) = fs::File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

fn atomic_write_file(target: &Path, data: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| "target path missing parent directory".to_string())?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;

    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hotfix_file");
    let tmp_path = parent.join(format!("{fname}.tmp.{}.{seq}", std::process::id()));

    {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file '{}': {e}", tmp_path.display()))?;
        if let Err(e) = f.write_all(data) {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to write temp file: {e}"));
        }
        if let Err(e) = f.flush() {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to flush temp file: {e}"));
        }
        if let Err(e) = f.sync_all() {
            drop(f);
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to sync temp file: {e}"));
        }
    }

    if let Err(e) = fs::rename(&tmp_path, target) {
        if e.kind() == ErrorKind::PermissionDenied {
            thread::sleep(Duration::from_millis(5));
            if fs::rename(&tmp_path, target).is_ok() {
                sync_parent_dir(parent);
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to rename '{}' -> '{}': {e}",
            tmp_path.display(),
            target.display()
        ));
    }

    sync_parent_dir(parent);
    Ok(())
}

impl DesktopHotfixManager {
    /// 以指定热更状态目录创建桌面热更新管理器。
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    fn state_meta_path(&self) -> PathBuf {
        self.root_dir.join("state.meta")
    }

    fn lock_path(&self) -> PathBuf {
        self.root_dir.join("hotfix.lock")
    }

    fn trial_owner_path(&self) -> PathBuf {
        self.root_dir.join("trial.owner")
    }

    fn slot_path(&self, slot: u8) -> Option<PathBuf> {
        match slot {
            1 => Some(self.root_dir.join("slot_a.jhf")),
            2 => Some(self.root_dir.join("slot_b.jhf")),
            _ => None,
        }
    }

    fn acquire_lock(&self) -> Result<HotfixLockGuard, String> {
        fs::create_dir_all(&self.root_dir)
            .map_err(|e| format!("failed to create hotfix dir: {e}"))?;
        let lock_path = self.lock_path();
        let start = SystemTime::now();

        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let body = format!("pid={}\nts_ms={}\n", std::process::id(), now_epoch_ms());
                    let _ = f.write_all(body.as_bytes());
                    let _ = f.sync_all();
                    return Ok(HotfixLockGuard { lock_path });
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if self.try_clear_stale_lock(&lock_path) {
                        continue;
                    }
                    let elapsed = start.elapsed().unwrap_or_default().as_millis();
                    if elapsed >= LOCK_TIMEOUT_MS as u128 {
                        return Err("timed out waiting for hotfix.lock".to_string());
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    return Err(format!("failed to create hotfix.lock: {e}"));
                }
            }
        }
    }

    fn try_clear_stale_lock(&self, lock_path: &Path) -> bool {
        let Ok(content) = fs::read_to_string(lock_path) else {
            return false;
        };
        let mut pid: Option<u32> = None;
        let mut ts_ms: Option<u128> = None;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("pid=") {
                pid = rest.trim().parse().ok();
            } else if let Some(rest) = line.strip_prefix("ts_ms=") {
                ts_ms = rest.trim().parse().ok();
            }
        }
        let now = now_epoch_ms();
        let expired = ts_ms.is_some_and(|t| now.saturating_sub(t) > LOCK_STALE_MS);
        let dead_owner = pid.is_some_and(|p| p != std::process::id() && !is_pid_alive(p));
        if expired || dead_owner {
            let _ = fs::remove_file(lock_path);
            return true;
        }
        false
    }

    fn write_trial_owner(&self) -> Result<(), String> {
        let payload = format!("{}\n{}\n", std::process::id(), now_epoch_ms());
        atomic_write_file(&self.trial_owner_path(), payload.as_bytes())
    }

    fn read_live_trial_owner(&self) -> Option<u32> {
        let content = fs::read_to_string(self.trial_owner_path()).ok()?;
        let pid: u32 = content.lines().next()?.trim().parse().ok()?;
        if pid != std::process::id() && is_pid_alive(pid) {
            Some(pid)
        } else {
            None
        }
    }

    fn clear_all_slots_and_reset(&self, base_sha: [u8; 32]) -> Result<DesktopStateMeta, String> {
        for s in [1u8, 2u8] {
            if let Some(p) = self.slot_path(s) {
                let _ = fs::remove_file(p);
            }
        }
        let _ = fs::remove_file(self.trial_owner_path());
        let meta = DesktopStateMeta::baseline(base_sha);
        atomic_write_file(&self.state_meta_path(), &meta.encode())?;
        Ok(meta)
    }

    fn read_state_meta_raw(&self) -> Result<Option<DesktopStateMeta>, String> {
        let p = self.state_meta_path();
        match fs::read(&p) {
            Ok(bytes) => DesktopStateMeta::decode(&bytes).map(Some),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("failed to read state.meta: {e}")),
        }
    }

    /// 读取当前磁盘 `state.meta` 快照（若不存在返回 `Ok(None)`）。
    pub fn state_meta(&self) -> Result<Option<DesktopStateMeta>, String> {
        self.read_state_meta_raw()
    }

    fn load_and_verify_slot(
        &self,
        slot: u8,
        rev: u64,
        base_verified: &VerifiedModule,
        trust_policy: &HotfixTrustPolicy,
        expected_app_id: Option<&str>,
        needs_mark_healthy: bool,
    ) -> Result<DesktopStartupHotfix, String> {
        let Some(slot_path) = self.slot_path(slot) else {
            return Err(format!("invalid slot index {slot}"));
        };
        let jhf_bytes = fs::read(&slot_path)
            .map_err(|e| format!("failed to read slot {slot} file: {e}"))?;
        let label = slot_path.to_string_lossy().replace('\\', "/");
        let decoded =
            decode_and_verify_hotfix_pack(&label, &jhf_bytes, trust_policy, expected_app_id)
                .map_err(|e| format!("slot {slot} verification failed: {e}"))?;
        if decoded.header.hotfix_rev != rev {
            return Err(format!(
                "slot {slot} rev {} mismatches state.meta active_rev {rev}",
                decoded.header.hotfix_rev
            ));
        }
        verify_cold_schema_entries(
            &base_verified.module().cold_schemas,
            &decoded.verified.module().cold_schemas,
        )
        .map_err(|mm| {
            format!(
                "slot {slot} cold schema mismatch on '{}': expected {}, found {}",
                mm.state_name, mm.expected_hex, mm.found_hex
            )
        })?;
        Ok(DesktopStartupHotfix {
            slot,
            rev,
            jhf_bytes,
            decoded,
            needs_mark_healthy,
        })
    }

    /// 启动阶段加载并执行防变砖状态机检查：
    /// - 整包升级（`base_jbc_sha256` 变更）或 `state.meta` 损坏时自动清空旧槽回基线；
    /// - `StagedPendingFirstBoot (1)` -> 推进为 `TrialBootInProgress (2)` 并返回热更包；
    /// - `TrialBootInProgress (2)` -> 若另一存活实例正在试启动则只读加载已健康回退槽，否则执行崩溃回滚。
    pub fn load_startup_hotfix(
        &self,
        base_jbc_bytes: &[u8],
        base_verified: &VerifiedModule,
        trust_policy: &HotfixTrustPolicy,
        expected_app_id: Option<&str>,
    ) -> Result<Option<DesktopStartupHotfix>, String> {
        if !self.state_meta_path().exists() {
            return Ok(None);
        }

        let _lock = self.acquire_lock()?;
        let base_sha = sha256_bytes(base_jbc_bytes);

        let mut state = match self.read_state_meta_raw() {
            Ok(Some(s)) if s.base_jbc_sha256 == base_sha => s,
            Ok(Some(_)) | Err(_) => {
                // 整包升级或 state.meta 损坏：自动清理全部旧槽重置回内嵌基线
                self.clear_all_slots_and_reset(base_sha)?;
                return Ok(None);
            }
            Ok(None) => return Ok(None),
        };

        match state.health_state {
            DesktopHealthState::StagedPendingFirstBoot => {
                let target_slot = state.active_slot;
                let target_rev = state.active_rev;
                self.write_trial_owner()?;
                state.health_state = DesktopHealthState::TrialBootInProgress;
                atomic_write_file(&self.state_meta_path(), &state.encode())?;

                match self.load_and_verify_slot(
                    target_slot,
                    target_rev,
                    base_verified,
                    trust_policy,
                    expected_app_id,
                    true,
                ) {
                    Ok(loaded) => Ok(Some(loaded)),
                    Err(_) => {
                        // 首帧前读槽/验签即失败：回滚至 prev_slot（保留 highest_seen_rev）
                        let _ = self.rollback_active_slot(&mut state, target_slot);
                        if state.active_slot == 0 {
                            return Ok(None);
                        }
                        Ok(self
                            .load_and_verify_slot(
                                state.active_slot,
                                state.active_rev,
                                base_verified,
                                trust_policy,
                                expected_app_id,
                                false,
                            )
                            .ok())
                    }
                }
            }
            DesktopHealthState::TrialBootInProgress => {
                if self.read_live_trial_owner().is_some() {
                    // 另一存活实例正在试启动：不误触发崩溃回滚，只读降级加载已健康回退槽
                    if state.prev_slot == 0 {
                        return Ok(None);
                    }
                    return Ok(self
                        .load_and_verify_slot(
                            state.prev_slot,
                            state.prev_rev,
                            base_verified,
                            trust_policy,
                            expected_app_id,
                            false,
                        )
                        .ok());
                }

                // 前次试启动未抵达 mark_healthy() 即崩溃/陷阱：回滚并保留 highest_seen_rev
                let failed_slot = state.active_slot;
                self.rollback_active_slot(&mut state, failed_slot)?;
                if state.active_slot == 0 {
                    return Ok(None);
                }
                match self.load_and_verify_slot(
                    state.active_slot,
                    state.active_rev,
                    base_verified,
                    trust_policy,
                    expected_app_id,
                    false,
                ) {
                    Ok(loaded) => Ok(Some(loaded)),
                    Err(_) => {
                        self.clear_all_slots_and_reset(base_sha)?;
                        Ok(None)
                    }
                }
            }
            DesktopHealthState::Healthy => {
                if state.active_slot == 0 {
                    return Ok(None);
                }
                match self.load_and_verify_slot(
                    state.active_slot,
                    state.active_rev,
                    base_verified,
                    trust_policy,
                    expected_app_id,
                    false,
                ) {
                    Ok(loaded) => Ok(Some(loaded)),
                    Err(_) => {
                        let bad_slot = state.active_slot;
                        let _ = self.rollback_active_slot(&mut state, bad_slot);
                        if state.active_slot == 0 {
                            return Ok(None);
                        }
                        match self.load_and_verify_slot(
                            state.active_slot,
                            state.active_rev,
                            base_verified,
                            trust_policy,
                            expected_app_id,
                            false,
                        ) {
                            Ok(prev_loaded) => Ok(Some(prev_loaded)),
                            Err(_) => {
                                self.clear_all_slots_and_reset(base_sha)?;
                                Ok(None)
                            }
                        }
                    }
                }
            }
        }
    }

    fn rollback_active_slot(
        &self,
        state: &mut DesktopStateMeta,
        failed_slot: u8,
    ) -> Result<(), String> {
        state.active_slot = state.prev_slot;
        state.active_rev = state.prev_rev;
        state.prev_slot = 0;
        state.prev_rev = 0;
        state.health_state = DesktopHealthState::Healthy;
        if let Some(p) = self.slot_path(failed_slot) {
            if failed_slot != state.active_slot {
                let _ = fs::remove_file(p);
            }
        }
        let _ = fs::remove_file(self.trial_owner_path());
        atomic_write_file(&self.state_meta_path(), &state.encode())
    }

    /// 校验、查冷态兼容性并在另一安全槽位原子落盘暂存 `.jhf` 热更包。
    pub fn stage_and_activate(
        &self,
        jhf_bytes: &[u8],
        trust_policy: &HotfixTrustPolicy,
        expected_app_id: Option<&str>,
        base_verified: &VerifiedModule,
        base_jbc_bytes: &[u8],
        abi_policy: &HotfixAbiPolicy,
    ) -> Result<DesktopApplyOutcome, HotfixPackError> {
        let decoded = decode_and_verify_hotfix_pack(
            "<staged_hotfix.jhf>",
            jhf_bytes,
            trust_policy,
            expected_app_id,
        )?;

        if let Err(mm) = verify_cold_schema_entries(
            &base_verified.module().cold_schemas,
            &decoded.verified.module().cold_schemas,
        ) {
            return Ok(DesktopApplyOutcome::RequiresFullUpgrade {
                state_name: mm.state_name,
                expected_hex: mm.expected_hex,
                found_hex: mm.found_hex,
            });
        }

        check_hotfix_export_abi_and_shadowing(base_verified, &decoded.verified, abi_policy)?;

        let _lock = self.acquire_lock().map_err(HotfixPackError::Io)?;
        let base_sha = sha256_bytes(base_jbc_bytes);

        let state = match self.read_state_meta_raw() {
            Ok(Some(s)) if s.base_jbc_sha256 == base_sha => s,
            Ok(Some(_)) | Err(_) => self
                .clear_all_slots_and_reset(base_sha)
                .map_err(HotfixPackError::Io)?,
            Ok(None) => DesktopStateMeta::baseline(base_sha),
        };

        let new_rev = decoded.header.hotfix_rev;
        if new_rev <= state.highest_seen_rev {
            return Err(HotfixPackError::VersionDowngrade {
                highest_seen: state.highest_seen_rev,
                found: new_rev,
            });
        }

        // 未验证槽保护：仅当当前处于 Healthy 时推进 prev_slot，否则严格保留原已验证健康的 prev_slot
        let (new_prev_slot, new_prev_rev) = if state.health_state == DesktopHealthState::Healthy {
            (state.active_slot, state.active_rev)
        } else {
            (state.prev_slot, state.prev_rev)
        };

        let target_slot: u8 = if new_prev_slot == 1 { 2 } else { 1 };
        let slot_path = self
            .slot_path(target_slot)
            .ok_or_else(|| HotfixPackError::Io("invalid target slot".to_string()))?;

        atomic_write_file(&slot_path, jhf_bytes).map_err(HotfixPackError::Io)?;
        let _ = fs::remove_file(self.trial_owner_path());

        let new_meta = DesktopStateMeta {
            active_slot: target_slot,
            prev_slot: new_prev_slot,
            health_state: DesktopHealthState::StagedPendingFirstBoot,
            active_rev: new_rev,
            prev_rev: new_prev_rev,
            highest_seen_rev: new_rev,
            base_jbc_sha256: base_sha,
        };
        atomic_write_file(&self.state_meta_path(), &new_meta.encode())
            .map_err(HotfixPackError::Io)?;

        Ok(DesktopApplyOutcome::Staged {
            slot: target_slot,
            rev: new_rev,
        })
    }

    /// 试启动首帧健康检查通过后原子将 `health_state` 置为 `Healthy (0)`。
    pub fn mark_healthy(&self, expected_rev: u64) -> Result<(), String> {
        let _lock = self.acquire_lock()?;
        let mut state = self
            .read_state_meta_raw()?
            .ok_or_else(|| "cannot mark_healthy: state.meta missing".to_string())?;
        if state.active_rev != expected_rev {
            return Err(format!(
                "cannot mark_healthy: active_rev {} mismatches expected {}",
                state.active_rev, expected_rev
            ));
        }
        if state.health_state != DesktopHealthState::Healthy {
            state.health_state = DesktopHealthState::Healthy;
            atomic_write_file(&self.state_meta_path(), &state.encode())?;
        }
        let _ = fs::remove_file(self.trial_owner_path());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{IntWidth, ModuleKind};
    use crate::ed25519::{ed25519_generate_seed, ed25519_public_key_from_seed};
    use crate::hotfix_pack::encode_hotfix_pack;
    use crate::jbc::{
        enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, JbcFunc, JbcModule, Opcode, RegTy,
        JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
    };
    use crate::jbc_verify::verify_module;
    use crate::layout::{
        compute_cold_schema_hash, compute_cold_table_hash, layout_flags, ColdSchemaEntry,
        ColdSchemaRole, FieldDesc, LayoutKind, TypeLayout,
    };

    fn tmp_dir(tag: &str) -> PathBuf {
        let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "jian_desktop_upd_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn build_base_and_hotfix(
        cold_field_name: &str,
        hf_cold_field_name: &str,
        ret_val: i32,
    ) -> (Vec<u8>, VerifiedModule, Vec<u8>) {
        let i64_layout = TypeLayout {
            canonical_name: "I64".to_string(),
            kind: LayoutKind::Int(IntWidth::I64),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
        };
        let base_state = TypeLayout {
            canonical_name: "app_state@1::AppCfg".to_string(),
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: cold_field_name.to_string(),
                    layout_id: 0,
                    offset: 0,
                    refinement: None,
                }],
            },
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ | layout_flags::CONTAINS_STATE_OR_SM,
        };
        let base_layouts = vec![i64_layout.clone(), base_state];
        let base_hash = compute_cold_schema_hash(&base_layouts, 1).unwrap();
        let base_schemas = vec![ColdSchemaEntry {
            canonical_name: "app_state@1::AppCfg".to_string(),
            role: ColdSchemaRole::DefinedColdState,
            layout_id: 1,
            size: 8,
            align: 8,
            schema_hash: base_hash,
        }];
        let base_mod = JbcModule {
            format_major: JBC_FORMAT_MAJOR,
            format_minor: JBC_FORMAT_MINOR,
            flags: jbc_flags::HAS_MAIN,
            entry_fn_id: 0,
            cold_schema_hash: compute_cold_table_hash(&base_schemas),
            export_abi_hash: [0u8; 32],
            string_pool: vec![String::new()],
            const64: Vec::new(),
            const128: Vec::new(),
            jump_tables: Vec::new(),
            layouts: base_layouts,
            cold_schemas: base_schemas,
            effects: Vec::new(),
            effect_call_sites: Vec::new(),
            effect_handlers: Vec::new(),
            functions: vec![JbcFunc {
                name: "main".to_string(),
                file: "app.jian".to_string(),
                module_kind: ModuleKind::Normal,
                fn_flags: 0,
                param_reg_slots: 0,
                has_sret: false,
                ret_reg_ty: RegTy::I64,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: vec![RegTy::I64],
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: vec![
                    enc_ri(Opcode::ConstI32Sign, 0, 0, 100),
                    enc_rrr(Opcode::Ret, 0, 0, 0, 0),
                ],
                line_table: Vec::new(),
            }],
        };
        let base_jbc = encode_jbc(&base_mod).unwrap();
        let base_verified = verify_module("base.jbc", base_mod).unwrap();

        let hf_state = TypeLayout {
            canonical_name: "app_state@1::AppCfg".to_string(),
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: hf_cold_field_name.to_string(),
                    layout_id: 0,
                    offset: 0,
                    refinement: None,
                }],
            },
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ | layout_flags::CONTAINS_STATE_OR_SM,
        };
        let hf_layouts = vec![i64_layout, hf_state];
        let hf_hash = compute_cold_schema_hash(&hf_layouts, 1).unwrap();
        let hf_schemas = vec![ColdSchemaEntry {
            canonical_name: "app_state@1::AppCfg".to_string(),
            role: ColdSchemaRole::RequiredByHotfix,
            layout_id: 1,
            size: 8,
            align: 8,
            schema_hash: hf_hash,
        }];
        let hf_mod = JbcModule {
            format_major: JBC_FORMAT_MAJOR,
            format_minor: JBC_FORMAT_MINOR,
            flags: jbc_flags::HOTFIX_PACK,
            entry_fn_id: u32::MAX,
            cold_schema_hash: compute_cold_table_hash(&hf_schemas),
            export_abi_hash: [0u8; 32],
            string_pool: vec![String::new()],
            const64: Vec::new(),
            const128: Vec::new(),
            jump_tables: Vec::new(),
            layouts: hf_layouts,
            cold_schemas: hf_schemas,
            effects: Vec::new(),
            effect_call_sites: Vec::new(),
            effect_handlers: Vec::new(),
            functions: vec![JbcFunc {
                name: "hot_tick".to_string(),
                file: "hf.jian".to_string(),
                module_kind: ModuleKind::Hotfix,
                fn_flags: fn_flags::IS_HOTFIX,
                param_reg_slots: 0,
                has_sret: false,
                ret_reg_ty: RegTy::I64,
                sret_layout_id: 0,
                frame_mem_bytes: 0,
                frame_slots: Vec::new(),
                reg_types: vec![RegTy::I64],
                required_effects: Vec::new(),
                reads_states: Vec::new(),
                code: vec![
                    enc_ri(Opcode::ConstI32Sign, 0, 0, ret_val as u32),
                    enc_rrr(Opcode::Ret, 0, 0, 0, 0),
                ],
                line_table: Vec::new(),
            }],
        };
        let hf_jbc = encode_jbc(&hf_mod).unwrap();
        (base_jbc, base_verified, hf_jbc)
    }

    #[test]
    fn three_state_lifecycle_double_stage_full_upgrade_and_crash_rollback() {
        let dir = tmp_dir("lifecycle");
        let mgr = DesktopHotfixManager::new(&dir);
        let seed = ed25519_generate_seed().unwrap();
        let pk = ed25519_public_key_from_seed(&seed);
        let policy = HotfixTrustPolicy::RequireEd25519 {
            trusted_keys: vec![("k1".to_string(), pk)],
        };

        let (base_jbc, base_verified, hf_jbc) = build_base_and_hotfix("ver", "ver", 200);
        let jhf_v1 =
            encode_hotfix_pack(1, "desktop_demo", &hf_jbc, Some((&seed, "k1"))).unwrap();
        let jhf_v2 =
            encode_hotfix_pack(2, "desktop_demo", &hf_jbc, Some((&seed, "k1"))).unwrap();
        let jhf_v3 =
            encode_hotfix_pack(3, "desktop_demo", &hf_jbc, Some((&seed, "k1"))).unwrap();

        // 1. 暂存 v1 -> 启动试运行 (1 -> 2) -> mark_healthy (2 -> 0)
        assert_eq!(
            mgr.stage_and_activate(
                &jhf_v1,
                &policy,
                Some("desktop_demo"),
                &base_verified,
                &base_jbc,
                &HotfixAbiPolicy::Any,
            )
            .unwrap(),
            DesktopApplyOutcome::Staged { slot: 1, rev: 1 }
        );
        let boot1 = mgr
            .load_startup_hotfix(&base_jbc, &base_verified, &policy, Some("desktop_demo"))
            .unwrap()
            .unwrap();
        assert_eq!(boot1.rev, 1);
        assert!(boot1.needs_mark_healthy);
        assert_eq!(
            mgr.state_meta().unwrap().unwrap().health_state,
            DesktopHealthState::TrialBootInProgress
        );
        mgr.mark_healthy(1).unwrap();
        assert_eq!(
            mgr.state_meta().unwrap().unwrap().health_state,
            DesktopHealthState::Healthy
        );

        // 2. 连续两次 stage_and_activate（v2 后不重启立即再 stage v3）必须保留 prev_slot == 1（rev 1）不变
        assert_eq!(
            mgr.stage_and_activate(
                &jhf_v2,
                &policy,
                Some("desktop_demo"),
                &base_verified,
                &base_jbc,
                &HotfixAbiPolicy::Any,
            )
            .unwrap(),
            DesktopApplyOutcome::Staged { slot: 2, rev: 2 }
        );
        assert_eq!(
            mgr.stage_and_activate(
                &jhf_v3,
                &policy,
                Some("desktop_demo"),
                &base_verified,
                &base_jbc,
                &HotfixAbiPolicy::Any,
            )
            .unwrap(),
            DesktopApplyOutcome::Staged { slot: 2, rev: 3 }
        );
        let meta_after_double = mgr.state_meta().unwrap().unwrap();
        assert_eq!(meta_after_double.prev_slot, 1);
        assert_eq!(meta_after_double.prev_rev, 1);
        assert_eq!(meta_after_double.active_slot, 2);
        assert_eq!(meta_after_double.active_rev, 3);

        // 3. 启动 v3 进入 TrialBootInProgress 但模拟崩溃（不调 mark_healthy）-> 下次启动自动回滚至 rev 1 且封禁 <= 3
        let boot3 = mgr
            .load_startup_hotfix(&base_jbc, &base_verified, &policy, Some("desktop_demo"))
            .unwrap()
            .unwrap();
        assert_eq!(boot3.rev, 3);
        assert!(boot3.needs_mark_healthy);

        let boot_recovered = mgr
            .load_startup_hotfix(&base_jbc, &base_verified, &policy, Some("desktop_demo"))
            .unwrap()
            .unwrap();
        assert_eq!(boot_recovered.rev, 1);
        assert!(!boot_recovered.needs_mark_healthy);
        let meta_rec = mgr.state_meta().unwrap().unwrap();
        assert_eq!(meta_rec.highest_seen_rev, 3);

        // 4. 故障版本 rev 3 禁止被再次下发重放
        assert!(matches!(
            mgr.stage_and_activate(
                &jhf_v3,
                &policy,
                Some("desktop_demo"),
                &base_verified,
                &base_jbc,
                &HotfixAbiPolicy::Any,
            ),
            Err(HotfixPackError::VersionDowngrade {
                highest_seen: 3,
                found: 3
            })
        ));

        // 5. 冷态 Schema 变更返回 RequiresFullUpgrade 且不动盘
        let (_, _, bad_cold_hf_jbc) = build_base_and_hotfix("ver", "ver_changed", 999);
        let jhf_bad_cold =
            encode_hotfix_pack(4, "desktop_demo", &bad_cold_hf_jbc, Some((&seed, "k1"))).unwrap();
        assert!(matches!(
            mgr.stage_and_activate(
                &jhf_bad_cold,
                &policy,
                Some("desktop_demo"),
                &base_verified,
                &base_jbc,
                &HotfixAbiPolicy::Any,
            )
            .unwrap(),
            DesktopApplyOutcome::RequiresFullUpgrade { .. }
        ));

        // 6. 整包 .exe 基线升级（base_jbc 字节改变）自动清旧槽回基线
        let (new_base_jbc, new_base_verified, _) =
            build_base_and_hotfix("ver_v2", "ver_v2", 300);
        assert!(mgr
            .load_startup_hotfix(&new_base_jbc, &new_base_verified, &policy, Some("desktop_demo"))
            .unwrap()
            .is_none());
        assert_eq!(mgr.state_meta().unwrap().unwrap().active_slot, 0);
        assert!(!dir.join("slot_a.jhf").exists());
        assert!(!dir.join("slot_b.jhf").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
