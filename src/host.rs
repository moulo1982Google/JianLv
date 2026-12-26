//! 简律 (Jian) 纯 Rust 标准库宿主运行时（`StdHost`）与单线程 `HostLoop` 异步驱动器。
//!
//! 严格 `#![forbid(unsafe_code)]` 且零外部依赖，完整提供：
//! - `Console`、`std::host::Clock`、`std::host::Log`、`std::host::Timer`、`std::host::Process`、`std::host::Http`、`std::host::Fs`；
//! - 有界安全配额：`MAX_TIMERS = 4096`、`MAX_HTTP_SERVERS = 16`、`MAX_INFLIGHT_HTTP_REQS = 256`、`MAX_DETACHED_CHILDREN = 256`、
//!   请求头上限 `16 KiB`、请求体上限 `8 MiB`、单请求读写总截止时间 `10s`（防 Slowloris 与慢速写锁死）、状态码 `100..=599`；
//! - `std::host::Fs` 定位为冷层授信宿主能力（受 `#![forbid(unsafe_code)]` 与零外部依赖约束，纯跨平台 `std` 无 `O_NOFOLLOW`，
//!   采用逐段 `symlink_metadata` 校验拒绝末端及中间父目录软链/Junction，但本地并发极短 TOCTOU 窗口不可完全消除，并非不可信多租户沙盒）；
//! - 统一驱动 `jian run`、`.jbc` 快路径与 `JIAN_EXE_V1` 单文件可执行体，并原生支持 `JWAL_V1` 录制与离线回放。

use jian_core::std_host::{
    KEY_CLOCK, KEY_CONSOLE, KEY_FS, KEY_HTTP, KEY_LOG, KEY_PROCESS, KEY_TIMER,
};
use jian_core::{validate_jbc_runnable_main, VmRunError};
use jian_vm::derive_codec::MAX_SINGLE_STR_BYTES;
use jian_vm::diag::{Diagnostic, Span};
use jian_vm::jbc::fn_flags;
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::{ExecutionTier, Tier1Engine};
use jian_vm::sha256::{sha256_bytes, Sha256};
use jian_vm::vm::{HostHandler, HostVal, Vm, VmConfig, VmHotHeapMode};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroStep};
use jian_vm::wal::{WalError, WalRecorder, WalReplayer};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MAX_TIMERS: usize = 4_096;
pub const MAX_HTTP_SERVERS: usize = 16;
pub const MAX_INFLIGHT_HTTP_REQS: usize = 256;
pub const MAX_DETACHED_CHILDREN: usize = 256;
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_FS_STREAM_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_FS_LIST_ENTRIES: usize = 65_536;
pub const MAX_FS_HEAD_HEX_BYTES: u64 = 65_536;
pub const HTTP_REQ_DEADLINE: Duration = Duration::from_secs(10);

static FS_ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// WAL 运行模式（无 / 录制到文件 / 从文件离线零网络回放）。
#[derive(Clone, Debug, Default)]
pub enum WalMode {
    #[default]
    None,
    Record(PathBuf),
    Replay(PathBuf),
}

enum WaitKind {
    Timer,
    HttpAccept { server_id: u64 },
}

struct InflightReq {
    server_id: u64,
    stream: TcpStream,
}

struct DetachedChildren(Vec<Child>);

impl DetachedChildren {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn reap(&mut self) {
        self.0
            .retain_mut(|child| matches!(child.try_wait(), Ok(None)));
    }
}

impl Drop for DetachedChildren {
    fn drop(&mut self) {
        self.reap();
    }
}

/// 纯 Rust 标准库内置宿主（零外部依赖，惰性零堆预分配）。
pub struct StdHost {
    start_instant: Instant,
    next_timer_id: u64,
    timer_heap: BinaryHeap<Reverse<(Instant, u64, u64)>>,
    active_timers: HashSet<u64>,
    next_server_id: u64,
    http_servers: HashMap<u64, TcpListener>,
    next_req_id: u64,
    inflight_reqs: HashMap<u64, InflightReq>,
    next_wait_token: u64,
    pending_waits: HashMap<u64, WaitKind>,
    /// 记录通过 `Process.spawn_detached` 拉起的后台子进程，定期及析构时非阻塞 `try_wait` 收割防 Unix `<defunct>` 僵尸进程。
    detached_children: DetachedChildren,
    /// 可选输出捕获缓冲区（供测试断言，生产 CLI 传 `None` 直写 stdout/stderr）。
    pub captured_stdout: Option<String>,
    pub captured_stderr: Option<String>,
}

impl Default for StdHost {
    fn default() -> Self {
        Self::new()
    }
}

impl StdHost {
    pub fn new() -> Self {
        Self {
            start_instant: Instant::now(),
            next_timer_id: 1,
            timer_heap: BinaryHeap::new(),
            active_timers: HashSet::new(),
            next_server_id: 1,
            http_servers: HashMap::new(),
            next_req_id: 1,
            inflight_reqs: HashMap::new(),
            next_wait_token: 1,
            pending_waits: HashMap::new(),
            detached_children: DetachedChildren::new(),
            captured_stdout: None,
            captured_stderr: None,
        }
    }

    fn reap_detached_children(&mut self) {
        self.detached_children.reap();
    }

    pub fn new_capturing() -> Self {
        let mut h = Self::new();
        h.captured_stdout = Some(String::new());
        h.captured_stderr = Some(String::new());
        h
    }

    fn alloc_wait_token(&mut self, kind: WaitKind) -> u64 {
        let tok = self.next_wait_token;
        self.next_wait_token += 1;
        self.pending_waits.insert(tok, kind);
        tok
    }

    fn ok_result(v: HostVal) -> HostVal {
        HostVal::Sum {
            tag: 0,
            fields: vec![v],
        }
    }

    fn err_result(msg: impl Into<String>) -> HostVal {
        HostVal::Sum {
            tag: 1,
            fields: vec![HostVal::Str(msg.into())],
        }
    }

    fn pop_cancelled_timers(&mut self) {
        while let Some(Reverse((_, tid, _))) = self.timer_heap.peek() {
            if !self.active_timers.contains(tid) {
                self.timer_heap.pop();
            } else {
                break;
            }
        }
    }

    fn try_accept_http(&mut self, server_id: u64) -> Option<HostVal> {
        let Some(listener) = self.http_servers.get(&server_id) else {
            return Some(Self::err_result(format!("unknown http server #{server_id}")));
        };
        if self.inflight_reqs.len() >= MAX_INFLIGHT_HTTP_REQS {
            return Some(Self::err_result("too many in-flight HTTP requests"));
        }
        match listener.accept() {
            Ok((mut stream, _)) => match read_http_request(&mut stream) {
                Ok((method, path, body)) => {
                    let req_id = self.next_req_id;
                    self.next_req_id += 1;
                    self.inflight_reqs.insert(
                        req_id,
                        InflightReq { server_id, stream },
                    );
                    Some(Self::ok_result(HostVal::Record(vec![
                        HostVal::U64(req_id),
                        HostVal::Str(method),
                        HostVal::Str(path),
                        HostVal::Str(body),
                    ])))
                }
                Err(msg) => {
                    // 协议违约或超限连接主动回 400/431/413 并关闭，向业务返回可读 Err
                    let _ = write_http_response(&mut stream, 400, "Bad Request");
                    Some(Self::err_result(msg))
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => None,
            Err(e) => Some(Self::err_result(format!("http accept failed: {e}"))),
        }
    }

    /// 单线程事件循环阻塞轮询指定 `wait_token` 直至就绪。
    pub fn wait_for_token(&mut self, wait_token: u64) -> Result<HostVal, String> {
        let Some(kind) = self.pending_waits.remove(&wait_token) else {
            return Err(format!("unknown wait_token {wait_token}"));
        };
        match kind {
            WaitKind::Timer => loop {
                self.reap_detached_children();
                self.pop_cancelled_timers();
                let Some(Reverse((deadline, tid, user_tok))) = self.timer_heap.peek().copied()
                else {
                    return Ok(Self::err_result("no active timers"));
                };
                let now = Instant::now();
                if now >= deadline {
                    self.timer_heap.pop();
                    self.active_timers.remove(&tid);
                    return Ok(Self::ok_result(HostVal::U64(user_tok)));
                }
                let rem = deadline.saturating_duration_since(now);
                thread::sleep(rem.min(Duration::from_millis(5)));
            },
            WaitKind::HttpAccept { server_id } => loop {
                self.reap_detached_children();
                if let Some(res) = self.try_accept_http(server_id) {
                    return Ok(res);
                }
                thread::sleep(Duration::from_millis(1));
            },
        }
    }
}

impl HostHandler for StdHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        match (effect_id, method) {
            (KEY_CONSOLE, "println") => {
                let HostVal::Str(s) = args.first().ok_or("Console.println missing arg")? else {
                    return Err("Console.println arg must be Str".to_string());
                };
                if let Some(ref mut buf) = self.captured_stdout {
                    buf.push_str(s);
                    buf.push('\n');
                } else {
                    println!("{s}");
                }
                Ok(HostVal::I64(0))
            }
            (KEY_CONSOLE, "print") => {
                let HostVal::Str(s) = args.first().ok_or("Console.print missing arg")? else {
                    return Err("Console.print arg must be Str".to_string());
                };
                if let Some(ref mut buf) = self.captured_stdout {
                    buf.push_str(s);
                } else {
                    print!("{s}");
                }
                Ok(HostVal::I64(0))
            }
            (KEY_CLOCK, "now_ms") => {
                let ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis() as i64)
                    .unwrap_or(0);
                Ok(HostVal::I64(ms))
            }
            (KEY_CLOCK, "monotonic_ns") => {
                let ns = self.start_instant.elapsed().as_nanos() as u64;
                Ok(HostVal::U64(ns))
            }
            (KEY_LOG, level @ ("info" | "warn" | "error")) => {
                let HostVal::Str(s) = args.first().ok_or("Log missing arg")? else {
                    return Err("Log arg must be Str".to_string());
                };
                let tag = level.to_ascii_uppercase();
                if let Some(ref mut buf) = self.captured_stderr {
                    buf.push_str(&format!("[{tag}] {s}\n"));
                } else {
                    eprintln!("[{tag}] {s}");
                }
                Ok(HostVal::Unit)
            }
            (KEY_TIMER, "schedule_ms") => {
                let [HostVal::U64(delay_ms), HostVal::U64(token)] = args else {
                    return Err("Timer.schedule_ms expects (U64, U64)".to_string());
                };
                self.pop_cancelled_timers();
                if self.active_timers.len() >= MAX_TIMERS {
                    return Err(format!("timer queue limit exceeded (max {MAX_TIMERS})"));
                }
                let tid = self.next_timer_id;
                self.next_timer_id += 1;
                let deadline = Instant::now() + Duration::from_millis(*delay_ms);
                self.active_timers.insert(tid);
                self.timer_heap.push(Reverse((deadline, tid, *token)));
                Ok(HostVal::U64(tid))
            }
            (KEY_TIMER, "cancel") => {
                let [HostVal::U64(tid)] = args else {
                    return Err("Timer.cancel expects (U64)".to_string());
                };
                Ok(HostVal::Bool(self.active_timers.remove(tid)))
            }
            (KEY_PROCESS, "spawn") => {
                let [HostVal::Str(cmd), HostVal::Str(arg)] = args else {
                    return Err("Process.spawn expects (Str, Str)".to_string());
                };
                if cmd.is_empty() {
                    return Ok(Self::err_result("process command cannot be empty"));
                }
                let mut command = Command::new(cmd);
                if !arg.is_empty() {
                    command.arg(arg);
                }
                match command.status() {
                    Ok(st) => Ok(Self::ok_result(HostVal::I64(
                        st.code().map(i64::from).unwrap_or(-1),
                    ))),
                    Err(e) => Ok(Self::err_result(format!("process spawn failed: {e}"))),
                }
            }
            (KEY_PROCESS, "spawn_detached") => {
                let [HostVal::Str(cmd), HostVal::Str(arg)] = args else {
                    return Err("Process.spawn_detached expects (Str, Str)".to_string());
                };
                self.reap_detached_children();
                if self.detached_children.0.len() >= MAX_DETACHED_CHILDREN {
                    return Ok(Self::err_result(format!(
                        "max detached child processes ({MAX_DETACHED_CHILDREN}) exceeded"
                    )));
                }
                if cmd.is_empty() {
                    return Ok(Self::err_result("process command cannot be empty"));
                }
                let mut command = Command::new(cmd);
                if !arg.is_empty() {
                    command.arg(arg);
                }
                command
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                match command.spawn() {
                    Ok(child) => {
                        let pid = child.id() as i64;
                        self.detached_children.0.push(child);
                        Ok(Self::ok_result(HostVal::I64(pid)))
                    }
                    Err(e) => Ok(Self::err_result(format!("process spawn_detached failed: {e}"))),
                }
            }
            (KEY_HTTP, "bind") => {
                let [HostVal::Str(addr)] = args else {
                    return Err("Http.bind expects (Str)".to_string());
                };
                if self.http_servers.len() >= MAX_HTTP_SERVERS {
                    return Ok(Self::err_result(format!(
                        "max HTTP servers ({MAX_HTTP_SERVERS}) exceeded"
                    )));
                }
                match TcpListener::bind(addr) {
                    Ok(listener) => {
                        if let Err(e) = listener.set_nonblocking(true) {
                            return Ok(Self::err_result(format!("set_nonblocking failed: {e}")));
                        }
                        let sid = self.next_server_id;
                        self.next_server_id += 1;
                        self.http_servers.insert(sid, listener);
                        Ok(Self::ok_result(HostVal::U64(sid)))
                    }
                    Err(e) => Ok(Self::err_result(format!("http bind '{addr}' failed: {e}"))),
                }
            }
            (KEY_HTTP, "local_port") => {
                let [HostVal::U64(sid)] = args else {
                    return Err("Http.local_port expects (U64)".to_string());
                };
                let Some(listener) = self.http_servers.get(sid) else {
                    return Ok(Self::err_result(format!("unknown http server #{sid}")));
                };
                match listener.local_addr() {
                    Ok(addr) => Ok(Self::ok_result(HostVal::U16(addr.port()))),
                    Err(e) => Ok(Self::err_result(format!("local_addr failed: {e}"))),
                }
            }
            (KEY_HTTP, "respond") => {
                let [HostVal::U64(req_id), HostVal::U16(status), HostVal::Str(body)] = args else {
                    return Err("Http.respond expects (U64, U16, Str)".to_string());
                };
                if !(100..=599).contains(status) {
                    return Ok(Self::err_result(format!(
                        "invalid HTTP status code {status} (must be 100..=599)"
                    )));
                }
                let Some(mut inflight) = self.inflight_reqs.remove(req_id) else {
                    return Ok(Self::err_result(format!("unknown http request #{req_id}")));
                };
                match write_http_response_with_type(
                    &mut inflight.stream,
                    *status,
                    "text/plain; charset=utf-8",
                    body,
                ) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(format!("http respond failed: {e}"))),
                }
            }
            (KEY_HTTP, "respond_with_type") => {
                let [HostVal::U64(req_id), HostVal::U16(status), HostVal::Str(ct), HostVal::Str(body)] =
                    args
                else {
                    return Err("Http.respond_with_type expects (U64, U16, Str, Str)".to_string());
                };
                if !(100..=599).contains(status) {
                    return Ok(Self::err_result(format!(
                        "invalid HTTP status code {status} (must be 100..=599)"
                    )));
                }
                if let Err(msg) = validate_http_content_type(ct) {
                    return Ok(Self::err_result(msg));
                }
                let Some(mut inflight) = self.inflight_reqs.remove(req_id) else {
                    return Ok(Self::err_result(format!("unknown http request #{req_id}")));
                };
                match write_http_response_with_type(&mut inflight.stream, *status, ct, body) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(format!("http respond_with_type failed: {e}"))),
                }
            }
            (KEY_HTTP, "close") => {
                let [HostVal::U64(sid)] = args else {
                    return Err("Http.close expects (U64)".to_string());
                };
                self.http_servers.remove(sid);
                self.inflight_reqs.retain(|_, req| req.server_id != *sid);
                Ok(HostVal::Unit)
            }
            (KEY_FS, "read_text") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.read_text expects (Str)".to_string());
                };
                match fs_read_text_checked(Path::new(path)) {
                    Ok(s) => Ok(Self::ok_result(HostVal::Str(s))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "write_text_atomic") => {
                let [HostVal::Str(path), HostVal::Str(contents)] = args else {
                    return Err("Fs.write_text_atomic expects (Str, Str)".to_string());
                };
                match fs_write_text_atomic_checked(Path::new(path), contents) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "exists") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.exists expects (Str)".to_string());
                };
                let p = Path::new(path);
                let ok = fs_reject_symlinks_in_path(p).is_ok()
                    && fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink());
                Ok(HostVal::Bool(ok))
            }
            (KEY_FS, "is_dir") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.is_dir expects (Str)".to_string());
                };
                let p = Path::new(path);
                let ok = fs_reject_symlinks_in_path(p).is_ok()
                    && fs::symlink_metadata(p)
                        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
                Ok(HostVal::Bool(ok))
            }
            (KEY_FS, "mkdir_all") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.mkdir_all expects (Str)".to_string());
                };
                let p = Path::new(path);
                if let Err(e) = fs_reject_symlinks_in_path(p) {
                    return Ok(Self::err_result(e));
                }
                match fs::create_dir_all(p) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(format!("mkdir_all failed: {e}"))),
                }
            }
            (KEY_FS, "rename") => {
                let [HostVal::Str(from), HostVal::Str(to)] = args else {
                    return Err("Fs.rename expects (Str, Str)".to_string());
                };
                match fs_rename_checked(Path::new(from), Path::new(to)) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "remove_file") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.remove_file expects (Str)".to_string());
                };
                match fs_remove_file_checked(Path::new(path)) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "list_dir") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.list_dir expects (Str)".to_string());
                };
                match fs_list_dir_json(Path::new(path)) {
                    Ok(json) => Ok(Self::ok_result(HostVal::Str(json))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "file_size") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.file_size expects (Str)".to_string());
                };
                match fs_regular_file_meta(Path::new(path)) {
                    Ok(meta) => Ok(Self::ok_result(HostVal::U64(meta.len()))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "mtime_ms") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.mtime_ms expects (Str)".to_string());
                };
                match fs_regular_file_meta(Path::new(path)).and_then(|m| {
                    let mod_t = m.modified().map_err(|e| format!("mtime failed: {e}"))?;
                    match mod_t.duration_since(UNIX_EPOCH) {
                        Ok(d) => i64::try_from(d.as_millis())
                            .map_err(|_| "mtime overflows i64 milliseconds".to_string()),
                        Err(err) => i64::try_from(err.duration().as_millis())
                            .ok()
                            .and_then(|v| v.checked_neg())
                            .ok_or_else(|| "mtime underflows i64 milliseconds".to_string()),
                    }
                }) {
                    Ok(ms) => Ok(Self::ok_result(HostVal::I64(ms))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "sha256") => {
                let [HostVal::Str(path)] = args else {
                    return Err("Fs.sha256 expects (Str)".to_string());
                };
                match fs_sha256_streaming(Path::new(path)) {
                    Ok(hex) => Ok(Self::ok_result(HostVal::Str(hex))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "read_head_hex") => {
                let [HostVal::Str(path), HostVal::U64(max_bytes)] = args else {
                    return Err("Fs.read_head_hex expects (Str, U64)".to_string());
                };
                match fs_read_head_hex(Path::new(path), *max_bytes) {
                    Ok(hex) => Ok(Self::ok_result(HostVal::Str(hex))),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            (KEY_FS, "cwd") => match std::env::current_dir() {
                Ok(p) => Ok(Self::ok_result(HostVal::Str(clean_display_path(&p)))),
                Err(e) => Ok(Self::err_result(format!("cwd failed: {e}"))),
            },
            (KEY_FS, "respond_http_file") => {
                let [HostVal::U64(req_id), HostVal::U16(status), HostVal::Str(ct), HostVal::Str(path)] =
                    args
                else {
                    return Err("Fs.respond_http_file expects (U64, U16, Str, Str)".to_string());
                };
                // 严格六步顺序：前置校验任一失败绝不消费 `req_id`
                if !(100..=599).contains(status) {
                    return Ok(Self::err_result(format!(
                        "invalid HTTP status code {status} (must be 100..=599)"
                    )));
                }
                if let Err(msg) = validate_http_content_type(ct) {
                    return Ok(Self::err_result(msg));
                }
                if !self.inflight_reqs.contains_key(req_id) {
                    return Ok(Self::err_result(format!("unknown http request #{req_id}")));
                }
                let (mut file, expected_len) =
                    match fs_open_regular_file(Path::new(path), MAX_FS_STREAM_BYTES) {
                        Ok(v) => v,
                        Err(e) => return Ok(Self::err_result(e)),
                    };
                let Some(mut inflight) = self.inflight_reqs.remove(req_id) else {
                    return Ok(Self::err_result(format!("unknown http request #{req_id}")));
                };
                match stream_http_file_response(
                    &mut inflight.stream,
                    *status,
                    ct,
                    &mut file,
                    expected_len,
                ) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(e)),
                }
            }
            _ => Err(format!("unsupported std host effect {effect_id}.{method}")),
        }
    }
}

impl AsyncHost for StdHost {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        match (effect_id, method) {
            (KEY_TIMER, "next_expired") => {
                self.pop_cancelled_timers();
                let Some(Reverse((deadline, tid, user_tok))) = self.timer_heap.peek().copied()
                else {
                    return Ok(AsyncEffectOutcome::Ready(Self::err_result(
                        "no active timers",
                    )));
                };
                if Instant::now() >= deadline {
                    self.timer_heap.pop();
                    self.active_timers.remove(&tid);
                    Ok(AsyncEffectOutcome::Ready(Self::ok_result(HostVal::U64(
                        user_tok,
                    ))))
                } else {
                    let wt = self.alloc_wait_token(WaitKind::Timer);
                    Ok(AsyncEffectOutcome::Pending(wt))
                }
            }
            (KEY_HTTP, "next_req") => {
                let [HostVal::U64(sid)] = args else {
                    return Err("Http.next_req expects (U64)".to_string());
                };
                if let Some(res) = self.try_accept_http(*sid) {
                    Ok(AsyncEffectOutcome::Ready(res))
                } else {
                    let wt = self.alloc_wait_token(WaitKind::HttpAccept { server_id: *sid });
                    Ok(AsyncEffectOutcome::Pending(wt))
                }
            }
            _ => Err(format!(
                "unsupported async std host effect {effect_id}.{method}"
            )),
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// 纯 Rust 标准库 HTTP/1.1 请求解析器（硬检 16 KiB 请求头、8 MiB 请求体与 10s 总截止时间防 Slowloris）。
fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let deadline = Instant::now() + HTTP_REQ_DEADLINE;
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(HTTP_REQ_DEADLINE));

    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 16_384];
    let header_end;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err("HTTP request timed out".to_string());
        }
        let _ = stream.set_read_timeout(Some(deadline.saturating_duration_since(now)));
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("HTTP read error: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF while reading HTTP headers".to_string());
        }
        raw.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_header_end(&raw) {
            if pos > MAX_HTTP_HEADER_BYTES {
                return Err(format!(
                    "HTTP headers exceed {MAX_HTTP_HEADER_BYTES} bytes"
                ));
            }
            header_end = pos;
            break;
        }
        if raw.len() > MAX_HTTP_HEADER_BYTES + 4 {
            return Err(format!(
                "HTTP headers exceed {MAX_HTTP_HEADER_BYTES} bytes"
            ));
        }
    }

    let header_str = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| "HTTP headers contain invalid UTF-8".to_string())?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next().ok_or("missing HTTP request line")?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or("missing HTTP method")?
        .to_string();
    let path = parts
        .next()
        .ok_or("missing HTTP path")?
        .to_string();
    let _version = parts.next().ok_or("missing HTTP version")?;

    let mut content_len: usize = 0;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length header".to_string())?;
                if content_len > MAX_HTTP_BODY_BYTES {
                    return Err(format!(
                        "HTTP body exceeds {MAX_HTTP_BODY_BYTES} bytes"
                    ));
                }
            }
        }
    }

    let body_start = header_end + 4;
    // 禁止按未授信 Content-Length 一次性预分配 8 MiB，按 64 KiB 封顶随实收字节自然增长
    let mut body_bytes = Vec::with_capacity(content_len.min(65_536));
    if raw.len() > body_start {
        let already = &raw[body_start..];
        let take = already.len().min(content_len);
        body_bytes.extend_from_slice(&already[..take]);
    }
    while body_bytes.len() < content_len {
        let now = Instant::now();
        if now >= deadline {
            return Err("HTTP body timed out".to_string());
        }
        let _ = stream.set_read_timeout(Some(deadline.saturating_duration_since(now)));
        let need = content_len - body_bytes.len();
        let cap = need.min(chunk.len());
        let n = stream
            .read(&mut chunk[..cap])
            .map_err(|e| format!("HTTP body read error: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF while reading HTTP body".to_string());
        }
        body_bytes.extend_from_slice(&chunk[..n]);
    }

    let body = String::from_utf8(body_bytes)
        .map_err(|_| "HTTP body is not valid UTF-8".to_string())?;
    Ok((method, path, body))
}

fn http_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Status",
    }
}

fn validate_http_content_type(ct: &str) -> Result<(), String> {
    if ct.is_empty() {
        return Err("HTTP Content-Type cannot be empty".to_string());
    }
    if ct.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err("HTTP Content-Type contains forbidden control characters".to_string());
    }
    Ok(())
}

fn write_all_with_deadline(
    stream: &mut TcpStream,
    mut data: &[u8],
    deadline: Instant,
) -> std::io::Result<()> {
    while !data.is_empty() {
        let now = Instant::now();
        if now >= deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "HTTP response write timed out",
            ));
        }
        let _ = stream.set_write_timeout(Some(deadline.saturating_duration_since(now)));
        match stream.write(data) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write whole HTTP response buffer",
                ));
            }
            Ok(n) => data = &data[n..],
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_http_response_with_type(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let deadline = Instant::now() + HTTP_REQ_DEADLINE;
    let reason = http_reason(status);
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    write_all_with_deadline(stream, resp.as_bytes(), deadline)?;
    stream.flush()
}

fn write_http_response(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    write_http_response_with_type(stream, status, "text/plain; charset=utf-8", body)
}

fn stream_http_file_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    file: &mut File,
    expected_len: u64,
) -> Result<(), String> {
    let deadline = Instant::now() + HTTP_REQ_DEADLINE;
    let reason = http_reason(status);
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {expected_len}\r\nConnection: close\r\n\r\n"
    );
    write_all_with_deadline(stream, header.as_bytes(), deadline)
        .map_err(|e| format!("http file header write failed: {e}"))?;
    let mut limited = file.take(expected_len);
    let mut buf = [0u8; 65_536];
    let mut written: u64 = 0;
    loop {
        let n = limited
            .read(&mut buf)
            .map_err(|e| format!("http file read failed: {e}"))?;
        if n == 0 {
            break;
        }
        write_all_with_deadline(stream, &buf[..n], deadline)
            .map_err(|e| format!("http file body write failed: {e}"))?;
        written += n as u64;
    }
    if written != expected_len {
        return Err(format!(
            "http file truncated during streaming (wrote {written} of {expected_len} bytes)"
        ));
    }
    stream
        .flush()
        .map_err(|e| format!("http file flush failed: {e}"))
}

fn clean_display_path(p: &Path) -> String {
    let raw = p.to_string_lossy();
    if let Some(unc) = raw.strip_prefix("\\\\?\\UNC\\") {
        format!("\\\\{unc}")
    } else if let Some(stripped) = raw.strip_prefix("\\\\?\\") {
        stripped.to_string()
    } else {
        raw.into_owned()
    }
}

/// 逐段检查路径的每个祖先目录与末端组件是否为符号链接 / NTFS Junction，防止中间父目录软链穿透。
fn fs_reject_symlinks_in_path(path: &Path) -> Result<(), String> {
    use std::path::Component;
    if path.as_os_str().is_empty() {
        return Err("path cannot be empty".to_string());
    }
    let mut cur = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(comp.as_os_str()),
            Component::CurDir => {
                if cur.as_os_str().is_empty() {
                    cur.push(".");
                }
            }
            Component::ParentDir => cur.push(".."),
            Component::Normal(seg) => {
                cur.push(seg);
                // macOS 系统根路径 `/tmp`、`/var`、`/etc` 默认指向 `/private/*`，仅豁免这三个 OS 顶层别名
                #[cfg(target_os = "macos")]
                if cur == Path::new("/tmp")
                    || cur == Path::new("/var")
                    || cur == Path::new("/etc")
                {
                    continue;
                }
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err("symlink access is forbidden".to_string());
                        }
                    }
                    // 严禁提前 break：Windows Win32 词法折叠 `nonexistent/../link_dir` 会跳过不存在段直达软链/Junction
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(format!("stat failed: {e}")),
                }
            }
        }
    }
    Ok(())
}

fn fs_rename_checked(from: &Path, to: &Path) -> Result<(), String> {
    fs_reject_symlinks_in_path(from)?;
    fs_reject_symlinks_in_path(to)?;
    let fm = fs::symlink_metadata(from).map_err(|e| format!("rename source stat failed: {e}"))?;
    if fm.file_type().is_symlink() {
        return Err("symlink access is forbidden".to_string());
    }
    if let Ok(tm) = fs::symlink_metadata(to) {
        if tm.file_type().is_symlink() {
            return Err("refusing to overwrite symlink".to_string());
        }
        if tm.is_dir() {
            return Err("refusing to overwrite directory".to_string());
        }
    }
    fs::rename(from, to).map_err(|e| format!("rename failed: {e}"))
}

fn fs_remove_file_checked(path: &Path) -> Result<(), String> {
    fs_reject_symlinks_in_path(path)?;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("remove_file stat failed: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err("symlink access is forbidden".to_string());
    }
    if !meta.is_file() {
        return Err("path is not a regular file".to_string());
    }
    fs::remove_file(path).map_err(|e| format!("remove_file failed: {e}"))
}

fn fs_regular_file_meta(path: &Path) -> Result<fs::Metadata, String> {
    fs_reject_symlinks_in_path(path)?;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("stat failed: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err("symlink access is forbidden".to_string());
    }
    if !meta.is_file() {
        return Err("path is not a regular file".to_string());
    }
    Ok(meta)
}

fn fs_open_regular_file(path: &Path, max_bytes: u64) -> Result<(File, u64), String> {
    fs_reject_symlinks_in_path(path)?;
    let sym = fs::symlink_metadata(path).map_err(|e| format!("stat failed: {e}"))?;
    if sym.file_type().is_symlink() {
        return Err("symlink access is forbidden".to_string());
    }
    if !sym.is_file() {
        return Err("path is not a regular file".to_string());
    }
    let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("fstat failed: {e}"))?;
    if !meta.is_file() {
        return Err("path is not a regular file".to_string());
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "file size {} exceeds limit {max_bytes}",
            meta.len()
        ));
    }
    Ok((file, meta.len()))
}

fn fs_read_text_checked(path: &Path) -> Result<String, String> {
    let limit = MAX_SINGLE_STR_BYTES as u64;
    let (file, _) = fs_open_regular_file(path, limit)?;
    let mut buf = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read_text failed: {e}"))?;
    if buf.len() > MAX_SINGLE_STR_BYTES {
        return Err(format!(
            "file size exceeds single-string limit {MAX_SINGLE_STR_BYTES}"
        ));
    }
    String::from_utf8(buf).map_err(|_| "file is not valid UTF-8".to_string())
}

fn fs_write_text_atomic_checked(path: &Path, contents: &str) -> Result<(), String> {
    fs_reject_symlinks_in_path(path)?;
    if contents.len() > MAX_SINGLE_STR_BYTES {
        return Err(format!(
            "content length {} exceeds single-string limit {MAX_SINGLE_STR_BYTES}",
            contents.len()
        ));
    }
    if let Ok(existing) = fs::symlink_metadata(path) {
        if existing.file_type().is_symlink() {
            return Err("refusing to overwrite symlink".to_string());
        }
        if !existing.is_file() {
            return Err("target path is not a regular file".to_string());
        }
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();
    let mut tmp_path = None;
    let mut tmp_file = None;
    for _ in 0..64 {
        let seq = FS_ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".jian-tmp-{pid}-{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => {
                tmp_path = Some(cand);
                tmp_file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file failed: {e}")),
        }
    }
    let (tmp_path, mut tmp_file) = match (tmp_path, tmp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => return Err("failed to allocate unique temp file".to_string()),
    };
    let write_res = tmp_file
        .write_all(contents.as_bytes())
        .and_then(|_| tmp_file.sync_all());
    drop(tmp_file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write_text_atomic failed: {e}"));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("atomic rename failed: {e}"));
    }
    Ok(())
}

/// 将字符串按严格 RFC 8259 转义为 JSON 字符串字面量（含首尾双引号）并实施总字节上限防护。
pub fn escape_json_str_bounded(s: &str, out: &mut String, max_len: usize) -> Result<(), String> {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
        if out.len() > max_len {
            return Err(format!(
                "list_dir JSON output exceeds single-string limit {max_len}"
            ));
        }
    }
    out.push('"');
    if out.len() > max_len {
        return Err(format!(
            "list_dir JSON output exceeds single-string limit {max_len}"
        ));
    }
    Ok(())
}

fn fs_list_dir_json(path: &Path) -> Result<String, String> {
    fs_reject_symlinks_in_path(path)?;
    let meta = fs::symlink_metadata(path).map_err(|e| format!("stat dir failed: {e}"))?;
    if meta.file_type().is_symlink() {
        return Err("symlink directory access is forbidden".to_string());
    }
    if !meta.is_dir() {
        return Err("path is not a directory".to_string());
    }
    let mut names: Vec<String> = Vec::new();
    for entry_res in fs::read_dir(path).map_err(|e| format!("read_dir failed: {e}"))? {
        let entry = entry_res.map_err(|e| format!("read_dir entry failed: {e}"))?;
        let ft = entry
            .file_type()
            .map_err(|e| format!("read_dir file_type failed: {e}"))?;
        if ft.is_symlink() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if names.len() >= MAX_FS_LIST_ENTRIES {
            return Err(format!(
                "directory entry count exceeds limit {MAX_FS_LIST_ENTRIES}"
            ));
        }
        names.push(name);
    }
    names.sort();
    let mut out = String::from("[");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        escape_json_str_bounded(name, &mut out, MAX_SINGLE_STR_BYTES - 1)?;
    }
    out.push(']');
    if out.len() > MAX_SINGLE_STR_BYTES {
        return Err(format!(
            "list_dir JSON output exceeds single-string limit {MAX_SINGLE_STR_BYTES}"
        ));
    }
    Ok(out)
}

fn fs_sha256_streaming(path: &Path) -> Result<String, String> {
    let (file, _) = fs_open_regular_file(path, MAX_FS_STREAM_BYTES)?;
    let mut limited = file.take(MAX_FS_STREAM_BYTES + 1);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut total: u64 = 0;
    loop {
        let n = limited
            .read(&mut buf)
            .map_err(|e| format!("sha256 read failed: {e}"))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        if total > MAX_FS_STREAM_BYTES {
            return Err(format!(
                "file size exceeds sha256 limit {MAX_FS_STREAM_BYTES}"
            ));
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

fn fs_read_head_hex(path: &Path, max_bytes: u64) -> Result<String, String> {
    let (file, _) = fs_open_regular_file(path, u64::MAX)?;
    let cap = max_bytes.min(MAX_FS_HEAD_HEX_BYTES);
    let mut buf = Vec::with_capacity((cap as usize).min(4096));
    file.take(cap)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read_head_hex failed: {e}"))?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(buf.len() * 2);
    for &b in &buf {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(out)
}

/// 按入口是否常驻异步生成统一 CLI 默认 `VmConfig`（`IS_ASYNC` 自动启用有界 `IncrementalGc`，绝不静默篡改已构造的 `Vm`）。
pub fn default_cli_vm_config(verified: &VerifiedModule, fuel_limit: Option<u64>) -> VmConfig {
    let m = verified.module();
    let entry_is_async = m.entry_fn_id != u32::MAX
        && m.functions
            .get(m.entry_fn_id as usize)
            .is_some_and(|f| (f.fn_flags & fn_flags::IS_ASYNC) != 0);
    let hot_heap_mode = if entry_is_async {
        VmHotHeapMode::IncrementalGc {
            max_step_us: 200,
            alloc_trigger_bytes: 256 * 1024,
        }
    } else {
        VmHotHeapMode::CallArena
    };
    VmConfig {
        fuel_limit,
        max_cold_bytes: 0,
        hot_heap_mode,
        ..VmConfig::default()
    }
}

/// 以 CLI 默认配置（异步入口自动 `IncrementalGc`、同步入口 `CallArena`）校验并运行 `.jbc`。
pub fn run_jbc_bytes_with_cli_defaults(
    file: &str,
    jbc_bytes: &[u8],
    fuel_limit: Option<u64>,
    wal_mode: &WalMode,
    strict_std_host_only: bool,
) -> Result<i64, VmRunError> {
    let verified = verify_jbc_bytes(file, jbc_bytes).map_err(VmRunError::Diagnostics)?;
    validate_jbc_runnable_main(file, &verified, strict_std_host_only)
        .map_err(VmRunError::Diagnostics)?;
    let config = default_cli_vm_config(&verified, fuel_limit);
    let jbc_sha256 = sha256_bytes(jbc_bytes);
    let mut std_host = StdHost::new();
    run_verified_with_host_loop_and_tier1(
        file,
        verified,
        jbc_sha256,
        config,
        &mut std_host,
        wal_mode,
        None,
    )
}

/// 在单线程 `HostLoop` 上以标准宿主（及可选 `JWAL_V1` 录制/离线回放）运行已校验 `.jbc` 字节流。
pub fn run_jbc_bytes_with_std_host(
    file: &str,
    jbc_bytes: &[u8],
    config: VmConfig,
    wal_mode: &WalMode,
    strict_std_host_only: bool,
) -> Result<i64, VmRunError> {
    run_jbc_bytes_with_std_host_and_tier1(
        file,
        jbc_bytes,
        config,
        wal_mode,
        strict_std_host_only,
        None,
    )
}

/// 在单线程 `HostLoop` 上以标准宿主、可选 `Tier1Engine`（实时 JIT 或 AOT）与 `JWAL_V1` 录制/回放运行 `.jbc`。
pub fn run_jbc_bytes_with_std_host_and_tier1(
    file: &str,
    jbc_bytes: &[u8],
    config: VmConfig,
    wal_mode: &WalMode,
    strict_std_host_only: bool,
    tier1: Option<(Box<dyn Tier1Engine>, ExecutionTier)>,
) -> Result<i64, VmRunError> {
    let verified = verify_jbc_bytes(file, jbc_bytes).map_err(VmRunError::Diagnostics)?;
    validate_jbc_runnable_main(file, &verified, strict_std_host_only)
        .map_err(VmRunError::Diagnostics)?;
    let jbc_sha256 = sha256_bytes(jbc_bytes);
    let mut std_host = StdHost::new();
    run_verified_with_host_loop_and_tier1(
        file,
        verified,
        jbc_sha256,
        config,
        &mut std_host,
        wal_mode,
        tier1,
    )
}

/// 允许调用方注入自定义 `StdHost`（例如捕获输出）并执行统一同步/异步 `HostLoop` 与 WAL 录制/回放。
pub fn run_verified_with_host_loop(
    file: &str,
    verified: VerifiedModule,
    jbc_sha256: [u8; 32],
    config: VmConfig,
    std_host: &mut StdHost,
    wal_mode: &WalMode,
) -> Result<i64, VmRunError> {
    run_verified_with_host_loop_and_tier1(
        file,
        verified,
        jbc_sha256,
        config,
        std_host,
        wal_mode,
        None,
    )
}

/// 允许调用方同时注入自定义 `StdHost` 与可选 `Tier1Engine`（JIT/AOT），统一复用同步/异步 `HostLoop` 与 WAL。
pub fn run_verified_with_host_loop_and_tier1(
    file: &str,
    verified: VerifiedModule,
    jbc_sha256: [u8; 32],
    config: VmConfig,
    std_host: &mut StdHost,
    wal_mode: &WalMode,
    tier1: Option<(Box<dyn Tier1Engine>, ExecutionTier)>,
) -> Result<i64, VmRunError> {
    let cold_schema_hash = verified.module().cold_schema_hash;
    let mut vm = Vm::new(verified, config).map_err(|d| VmRunError::Diagnostics(vec![*d]))?;
    if let Some((engine, tier)) = tier1 {
        vm.attach_tier1(engine, tier);
    }
    run_vm_with_host_loop(
        file,
        &mut vm,
        jbc_sha256,
        cold_schema_hash,
        std_host,
        wal_mode,
        None,
    )
}

/// 在已配置（含可选已提交热更槽）的 `Vm` 实例上执行统一同步/异步 `HostLoop` 与可选健康就绪回调。
pub fn run_vm_with_host_loop(
    file: &str,
    vm: &mut Vm,
    jbc_sha256: [u8; 32],
    cold_schema_hash: [u8; 32],
    std_host: &mut StdHost,
    wal_mode: &WalMode,
    mut on_healthy: Option<&mut dyn FnMut() -> Result<(), String>>,
) -> Result<i64, VmRunError> {
    let entry_is_async = vm.main_is_async();

    let notify_healthy = |cb_opt: &mut Option<&mut dyn FnMut() -> Result<(), String>>| -> Result<(), VmRunError> {
        if let Some(cb) = cb_opt.as_deref_mut() {
            cb().map_err(|msg| {
                VmRunError::Diagnostics(vec![Diagnostic::error_key(
                    "E_HOTFIX_INVALID_PACK",
                    "E_HOTFIX_INVALID_PACK.msg",
                    file,
                    Span::new(1, 1, 1),
                )
                .with_arg("detail", msg)])
            })?;
        }
        Ok(())
    };

    match wal_mode {
        WalMode::None => {
            if !entry_is_async {
                let code = vm.run_main(std_host).map_err(VmRunError::Trap)?;
                notify_healthy(&mut on_healthy)?;
                return Ok(code);
            }
            let mut step = vm.spawn_main_coro(std_host).map_err(VmRunError::Trap)?;
            let mut marked = false;
            loop {
                match step {
                    CoroStep::Ready(HostVal::I64(code)) => {
                        if !marked {
                            notify_healthy(&mut on_healthy)?;
                        }
                        return Ok(code);
                    }
                    CoroStep::Ready(other) => {
                        return Err(VmRunError::Diagnostics(vec![Diagnostic::error_key(
                            "E_INVALID_MAIN",
                            "E_INVALID_MAIN.msg",
                            file,
                            Span::new(1, 1, 1),
                        )
                        .with_arg("detail", format!("{other:?}"))]));
                    }
                    CoroStep::Pending { coro, wait_token } => {
                        if !marked {
                            notify_healthy(&mut on_healthy)?;
                            marked = true;
                        }
                        let outcome = std_host.wait_for_token(wait_token);
                        step = vm
                            .resume_coro(coro, outcome, std_host)
                            .map_err(VmRunError::Trap)?;
                    }
                }
            }
        }
        WalMode::Record(wal_path) => {
            let mut recorder = WalRecorder::new(std_host, jbc_sha256, cold_schema_hash);
            let exit_code = if !entry_is_async {
                let code = vm.run_main(&mut recorder).map_err(VmRunError::Trap)?;
                notify_healthy(&mut on_healthy)?;
                code
            } else {
                let mut step = vm
                    .spawn_main_coro(&mut recorder)
                    .map_err(VmRunError::Trap)?;
                let mut marked = false;
                loop {
                    match step {
                        CoroStep::Ready(HostVal::I64(code)) => {
                            if !marked {
                                notify_healthy(&mut on_healthy)?;
                            }
                            break code;
                        }
                        CoroStep::Ready(_) => {
                            return Err(VmRunError::Diagnostics(vec![Diagnostic::error_key(
                                "E_INVALID_MAIN",
                                "E_INVALID_MAIN.msg",
                                file,
                                Span::new(1, 1, 1),
                            )]));
                        }
                        CoroStep::Pending { coro, wait_token } => {
                            if !marked {
                                notify_healthy(&mut on_healthy)?;
                                marked = true;
                            }
                            let outcome = recorder.inner_mut().wait_for_token(wait_token);
                            recorder.record_async_resume(wait_token, &outcome);
                            step = vm
                                .resume_coro(coro, outcome, &mut recorder)
                                .map_err(VmRunError::Trap)?;
                        }
                    }
                }
            };
            let wal_bytes = recorder
                .finish_bytes()
                .map_err(|e| VmRunError::Diagnostics(vec![e.to_diagnostic(file)]))?;
            fs::write(wal_path, wal_bytes).map_err(|e| {
                VmRunError::Diagnostics(vec![WalError::BadFormat(format!(
                    "failed to write WAL '{}': {e}",
                    wal_path.display()
                ))
                .to_diagnostic(file)])
            })?;
            Ok(exit_code)
        }
        WalMode::Replay(wal_path) => {
            let wal_disp = wal_path.display().to_string();
            let raw = fs::read(wal_path).map_err(|e| {
                VmRunError::Diagnostics(vec![WalError::BadFormat(format!(
                    "failed to read WAL '{wal_disp}': {e}"
                ))
                .to_diagnostic(&wal_disp)])
            })?;
            let mut replayer = WalReplayer::from_bytes(&raw, jbc_sha256, cold_schema_hash)
                .map_err(|e| VmRunError::Diagnostics(vec![e.to_diagnostic(&wal_disp)]))?;
            let exit_code = if !entry_is_async {
                match vm.run_main(&mut replayer) {
                    Ok(code) => {
                        notify_healthy(&mut on_healthy)?;
                        code
                    }
                    Err(trap) => {
                        if let Some(we) = replayer.take_error() {
                            return Err(VmRunError::Diagnostics(vec![we.to_diagnostic(&wal_disp)]));
                        }
                        return Err(VmRunError::Trap(trap));
                    }
                }
            } else {
                let mut step = match vm.spawn_main_coro(&mut replayer) {
                    Ok(s) => s,
                    Err(trap) => {
                        if let Some(we) = replayer.take_error() {
                            return Err(VmRunError::Diagnostics(vec![we.to_diagnostic(&wal_disp)]));
                        }
                        return Err(VmRunError::Trap(trap));
                    }
                };
                let mut marked = false;
                loop {
                    match step {
                        CoroStep::Ready(HostVal::I64(code)) => {
                            if !marked {
                                notify_healthy(&mut on_healthy)?;
                            }
                            break code;
                        }
                        CoroStep::Ready(_) => {
                            return Err(VmRunError::Diagnostics(vec![Diagnostic::error_key(
                                "E_INVALID_MAIN",
                                "E_INVALID_MAIN.msg",
                                file,
                                Span::new(1, 1, 1),
                            )]));
                        }
                        CoroStep::Pending { coro, wait_token } => {
                            if !marked {
                                notify_healthy(&mut on_healthy)?;
                                marked = true;
                            }
                            let (rec_tok, outcome) = replayer
                                .next_async_resume()
                                .map_err(|e| VmRunError::Diagnostics(vec![e.to_diagnostic(&wal_disp)]))?;
                            if rec_tok != wait_token {
                                let err = WalError::Mismatch(format!(
                                    "wait_token mismatch: expected {wait_token}, recorded {rec_tok}"
                                ));
                                return Err(VmRunError::Diagnostics(vec![err.to_diagnostic(&wal_disp)]));
                            }
                            step = match vm.resume_coro(coro, outcome, &mut replayer) {
                                Ok(s) => s,
                                Err(trap) => {
                                    if let Some(we) = replayer.take_error() {
                                        return Err(VmRunError::Diagnostics(vec![
                                            we.to_diagnostic(&wal_disp),
                                        ]));
                                    }
                                    return Err(VmRunError::Trap(trap));
                                }
                            };
                        }
                    }
                }
            };
            replayer
                .finish()
                .map_err(|e| VmRunError::Diagnostics(vec![e.to_diagnostic(&wal_disp)]))?;
            Ok(exit_code)
        }
    }
}
