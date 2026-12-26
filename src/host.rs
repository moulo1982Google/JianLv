//! 简律 (Jian) Step 2B 纯 Rust 标准库宿主运行时（`StdHost`）与单线程 `HostLoop` 异步驱动器。
//!
//! 严格 `#![forbid(unsafe_code)]` 且零外部依赖，完整提供：
//! - `Console`、`std::host::Clock`、`std::host::Log`、`std::host::Timer`、`std::host::Process`、`std::host::Http`；
//! - 有界安全配额：`MAX_TIMERS = 4096`、`MAX_HTTP_SERVERS = 16`、`MAX_INFLIGHT_HTTP_REQS = 256`、
//!   请求头上限 `16 KiB`、请求体上限 `1 MiB`、单请求总截止时间 `10s`（防 Slowloris）、状态码 `100..=599`；
//! - 统一驱动 `jian run`、`.jbc` 快路径与 `JIAN_EXE_V1` 单文件可执行体，并原生支持 `JWAL_V1` 录制与离线回放。

use jian_core::std_host::{
    KEY_CLOCK, KEY_CONSOLE, KEY_HTTP, KEY_LOG, KEY_PROCESS, KEY_TIMER,
};
use jian_core::{validate_jbc_runnable_main, VmRunError};
use jian_vm::diag::{Diagnostic, Span};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::{ExecutionTier, Tier1Engine};
use jian_vm::sha256::sha256_bytes;
use jian_vm::vm::{HostHandler, HostVal, Vm, VmConfig};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroStep};
use jian_vm::wal::{WalError, WalRecorder, WalReplayer};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MAX_TIMERS: usize = 4_096;
pub const MAX_HTTP_SERVERS: usize = 16;
pub const MAX_INFLIGHT_HTTP_REQS: usize = 256;
pub const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_HTTP_BODY_BYTES: usize = 1024 * 1024;
pub const HTTP_REQ_DEADLINE: Duration = Duration::from_secs(10);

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
            captured_stdout: None,
            captured_stderr: None,
        }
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
                match write_http_response(&mut inflight.stream, *status, body) {
                    Ok(()) => Ok(Self::ok_result(HostVal::Unit)),
                    Err(e) => Ok(Self::err_result(format!("http respond failed: {e}"))),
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

/// 纯 Rust 标准库 HTTP/1.1 请求解析器（硬检 16 KiB 请求头、1 MiB 请求体与 10s 总截止时间防 Slowloris）。
fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let deadline = Instant::now() + HTTP_REQ_DEADLINE;
    let _ = stream.set_nonblocking(false);

    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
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
    let mut body_bytes = Vec::with_capacity(content_len);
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

fn write_http_response(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = http_reason(status);
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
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
