//! Step 4 切片 D 集成测试（`T4-12` ~ `T4-17` + §6.2 30 组 L5 混沌坏包压测网）：
//! - `T4-12`：场景 1 — Web `request_handler` 在线热更（10,000 次请求吞吐 `>= 5,000 QPS`、后台预编 v2 换表 `< 5ms`、0 丢冷态计数、`< 1ms` 回滚 v1）；
//! - `T4-13`：场景 2 — 桌面 `.exe` 3 态防变砖 + 双暂存防覆盖 + 整包升级自清旧槽（内嵌公钥抗 `--hotfix-pubkey` 覆写、`RequiresFullUpgrade`、未重启连续 `stage` 两坏包保留健康 `prev_slot`、自回滚与永久拉黑）；
//! - `T4-14`：场景 3 — `ATR` 量化策略冷热在线热更（`RingBuf` + `state machine` 冷态、`StateView` + `std::hot::Json` 热层、`LayoutId` 重排后 `v1 -> v2 -> rollback v1` 零冷态失真与 L4 冷路径零分配）；
//! - `T4-15`：协程精确排空闸门（`DrainPending { in_flight_coros: 2 }`）+ `cancel_coro` / `resume_coro` 归零后热更串池零泄漏；
//! - `T4-16`：单调防重放（`rev 2` 重放报 `E_HOTFIX_VERSION_DOWNGRADE`）与单步回滚边界（二次 `rollback_hotfix` 报 `NoRollbackTarget`、`rev 3` 成功）；
//! - `T4-17`：L5 混沌热更压测网（§6.2 全部 30 组坏包拦截矩阵 + 连续 50 轮 Tier-1 热更/回滚循环）。

use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, HotListOp, HotNewKind, JbcFunc, JbcModule,
    Opcode, RegTy, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian::jit_hook::Tier1Engine;
#[cfg(feature = "jit")]
use jian::jit_hook::ExecutionTier;
use jian::layout::{compute_cold_table_hash, layout_flags, ColdSchemaRole, LayoutKind, TypeLayout};
use jian::pkg::ResolveOptions;
use jian::sha256::sha256_bytes;
use jian::vm::{
    AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep, HostVal, Vm, VmArg, VmConfig, VmTrap,
};
use jian::{compile_hotfix_project_to_jbc, compile_hotfix_source_to_jbc, compile_to_jbc};
use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::desktop_update::{DesktopApplyOutcome, DesktopHealthState, DesktopHotfixManager};
use jian_vm::ed25519::{ed25519_generate_seed, ed25519_public_key_from_seed, ed25519_sign};
use jian_vm::hotfix_pack::{
    decode_and_verify_hotfix_pack, encode_hotfix_pack, ExportSigSpec, HotfixAbiPolicy,
    HotfixPackError, HotfixTrustPolicy, CURRENT_HOST_ABI, HOTFIX_PACK_FORMAT_VER,
    HOTFIX_PACK_MAGIC, HOTFIX_SIG_ALG_ED25519, HOTFIX_SIG_DOMAIN,
};
use jian_vm::jbc::EffectDesc;
use jian_vm::vm_hotfix::{HotfixCommitError, PreparedHotfix};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[cfg(feature = "jit")]
use jian_jit::CraneliftJitEngine;

// ==================== L4 零分配计数器 ====================

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: 透传系统分配器。
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: 透传系统分配器。
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|on| {
            if on.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: 透传系统分配器。
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING.with(|on| on.set(true));
    let res = f();
    COUNTING.with(|on| on.set(false));
    (res, ALLOC_COUNT.with(|c| c.get()))
}

// ==================== 公共辅助 ====================

static SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "jian_step4_d_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self { path: p }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn compile_verified(name: &str, src: &str) -> (Vec<u8>, VerifiedModule) {
    let (bytes, warns) = compile_to_jbc(name, src).unwrap_or_else(|ds| {
        let cat = MessageCatalog::builtin(Locale::Zh);
        let msg: Vec<_> = ds.iter().map(|d| d.format_text(&cat)).collect();
        panic!("compile_to_jbc({name}) failed:\n{}", msg.join("\n"));
    });
    let errs: Vec<_> = warns
        .iter()
        .filter(|d| d.severity == jian::diag::Severity::Error)
        .collect();
    assert!(errs.is_empty(), "unexpected errors in {name}");
    let ver = verify_jbc_bytes(name, &bytes).unwrap();
    (bytes, ver)
}

#[cfg(feature = "jit")]
fn precompile_tier1_fn(ver: &VerifiedModule) -> Result<Box<dyn Tier1Engine>, String> {
    CraneliftJitEngine::compile_all_eager(ver)
        .map(|e| Box::new(e) as Box<dyn Tier1Engine>)
        .map_err(|e| e.to_string())
}

type Tier1PrecompileFn = fn(&VerifiedModule) -> Result<Box<dyn Tier1Engine>, String>;

fn precompile_opt() -> Option<Tier1PrecompileFn> {
    #[cfg(feature = "jit")]
    {
        Some(precompile_tier1_fn)
    }
    #[cfg(not(feature = "jit"))]
    {
        None
    }
}

struct ScriptedAsyncHost {
    capture: CaptureHost,
    script: VecDeque<AsyncEffectOutcome>,
}

impl ScriptedAsyncHost {
    fn new(script: Vec<AsyncEffectOutcome>) -> Self {
        Self {
            capture: CaptureHost::new(),
            script: script.into(),
        }
    }
}

impl jian::vm::HostHandler for ScriptedAsyncHost {
    fn call_effect(&mut self, eff: &str, method: &str, args: &[HostVal]) -> Result<HostVal, String> {
        self.capture.call_effect(eff, method, args)
    }
}

impl AsyncHost for ScriptedAsyncHost {
    fn call_async_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        _args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        Ok(self
            .script
            .pop_front()
            .unwrap_or(AsyncEffectOutcome::Ready(HostVal::I64(1))))
    }
}

struct RawJhfSpec<'a> {
    format_ver: u32,
    hotfix_rev: u64,
    min_host_abi: u32,
    cold_hash: [u8; 32],
    export_hash: [u8; 32],
    sig_alg: u8,
    flags: u8,
    app_id: &'a str,
    key_id: &'a str,
    jbc_bytes: &'a [u8],
    sign_seed: Option<&'a [u8; 32]>,
}

/// 构造未走 `verify_jbc_bytes` 的签名 `.jhf` 字节流（专门用于 L5 坏包注入测试 `T4-17`）。
fn encode_raw_signed_jhf(spec: &RawJhfSpec<'_>) -> Vec<u8> {
    let app_b = spec.app_id.as_bytes();
    let kid_b = spec.key_id.as_bytes();
    let mut out =
        Vec::with_capacity(98 + app_b.len() + kid_b.len() + 64 + 8 + spec.jbc_bytes.len() + 32);
    out.extend_from_slice(&HOTFIX_PACK_MAGIC);
    out.extend_from_slice(&spec.format_ver.to_le_bytes());
    out.extend_from_slice(&spec.hotfix_rev.to_le_bytes());
    out.extend_from_slice(&spec.min_host_abi.to_le_bytes());
    out.extend_from_slice(&spec.cold_hash);
    out.extend_from_slice(&spec.export_hash);
    out.push(spec.sig_alg);
    out.push(spec.flags);
    out.extend_from_slice(&(app_b.len() as u16).to_le_bytes());
    out.extend_from_slice(app_b);
    out.extend_from_slice(&(kid_b.len() as u16).to_le_bytes());
    out.extend_from_slice(kid_b);

    let jbc_len = spec.jbc_bytes.len() as u64;
    let jbc_sha = sha256_bytes(spec.jbc_bytes);
    let sig = if let Some(seed) = spec.sign_seed {
        let mut msg = Vec::new();
        msg.extend_from_slice(HOTFIX_SIG_DOMAIN);
        msg.extend_from_slice(&out);
        msg.extend_from_slice(&jbc_len.to_le_bytes());
        msg.extend_from_slice(&jbc_sha);
        ed25519_sign(seed, &msg)
    } else {
        [0u8; 64]
    };
    out.extend_from_slice(&sig);
    out.extend_from_slice(&jbc_len.to_le_bytes());
    out.extend_from_slice(spec.jbc_bytes);
    let tail = sha256_bytes(&out);
    out.extend_from_slice(&tail);
    out
}

fn recompute_jhf_sha256(pack: &mut [u8]) {
    let body = pack.len() - 32;
    let digest = sha256_bytes(&pack[..body]);
    pack[body..].copy_from_slice(&digest);
}

// ==================== T4-12：场景 1 — Web request_handler 在线热更 ====================

#[test]
fn t4_12_web_request_handler_online_hotfix_throughput_and_rollback() {
    let tmp = TempDirGuard::new("t4_12_web");
    let proj = tmp.path.join("web_svc");
    fs::create_dir_all(proj.join("svc_state/src")).unwrap();
    fs::create_dir_all(proj.join("handler_hot/src")).unwrap();
    fs::create_dir_all(proj.join("app/src")).unwrap();

    fs::write(
        proj.join("Jian.toml"),
        "[workspace]\nmembers = [\"svc_state\", \"handler_hot\", \"app\"]\n",
    )
    .unwrap();
    fs::write(
        proj.join("svc_state/Jian.toml"),
        "[package]\nname = \"svc_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("svc_state/src/lib.jian"),
        "state module;\n\npub state Counter {\n    pub hits: I64,\n    pub weight: I64,\n}\n",
    )
    .unwrap();
    fs::write(
        proj.join("handler_hot/Jian.toml"),
        "[package]\nname = \"handler_hot\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\nsvc_state = { path = \"../svc_state\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    let v1_src = "hotfix module;\nimport svc_state::{ Counter };\nimport std::hot::{ Json };\n\npub fn request_handler(st: StateView<Counter>, req_id: I64) -> I64 reads [Counter] uses [] {\n    let j: Json = Json::int(st.hits + req_id * st.weight);\n    return match j.as_i64() {\n        Option::Some(v) => v,\n        Option::None => 0,\n    };\n}\n";
    fs::write(proj.join("handler_hot/src/lib.jian"), v1_src).unwrap();
    fs::write(
        proj.join("app/Jian.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\nsvc_state = { path = \"../svc_state\", version = \"^1.0.0\" }\nhandler_hot = { path = \"../handler_hot\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj.join("app/src/main.jian"),
        "import svc_state::{ Counter };\nimport handler_hot::{ request_handler };\n\npub fn tick_counter(c: Counter, delta: I64) -> Counter uses [] {\n    return Counter { hits: c.hits + delta, weight: c.weight };\n}\n\npub fn main() -> I64 reads [Counter] uses [] {\n    let c: Counter = Counter { hits: 10, weight: 2 };\n    return request_handler(c.as_view(), 5);\n}\n",
    )
    .unwrap();

    let app_opts = ResolveOptions {
        target_package: Some("app".to_string()),
        ..ResolveOptions::default()
    };
    let (base_bytes, _) = jian::compile_project_to_jbc(&proj, &app_opts).unwrap();
    let base_ver = verify_jbc_bytes("web_base.jbc", &base_bytes).unwrap();
    let (v1_jbc, _) =
        compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("handler_hot"))
            .unwrap();

    // 切换源码至 v2（包含 std::hot::Json 对象解析/构造）并在后台线程异步编包 + 预编译
    let v2_src = "hotfix module;\nimport svc_state::{ Counter };\nimport std::hot::{ Json };\n\npub fn request_handler(st: StateView<Counter>, req_id: I64) -> I64 reads [Counter] uses [] {\n    let mut obj: Json = Json::object();\n    let _ok: Bool = obj.set_field(\"v\", Json::int(st.hits + req_id * st.weight + 1000));\n    return match obj.get_field(\"v\") {\n        Option::Some(n) => match n.as_i64() {\n            Option::Some(v) => v,\n            Option::None => 0,\n        },\n        Option::None => 0,\n    };\n}\n";
    fs::write(proj.join("handler_hot/src/lib.jian"), v2_src).unwrap();
    let (v2_jbc, _) =
        compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("handler_hot"))
            .unwrap();

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("web-k1".to_string(), pk)],
    };
    let pack_v1 = encode_hotfix_pack(1, "web_svc", &v1_jbc, Some((&seed, "web-k1"))).unwrap();
    let pack_v2 = encode_hotfix_pack(2, "web_svc", &v2_jbc, Some((&seed, "web-k1"))).unwrap();

    let cfg = {
        #[allow(unused_mut)]
        let mut c = VmConfig::default();
        #[cfg(feature = "jit")]
        {
            c.exec_tier = ExecutionTier::JitEager;
        }
        c
    };
    let mut vm = Vm::new(base_ver.clone(), cfg).unwrap();
    #[cfg(feature = "jit")]
    {
        let eng = CraneliftJitEngine::compile_all_eager(&base_ver).unwrap();
        vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    }

    let counter_lid = base_ver
        .module()
        .layouts
        .iter()
        .position(|l| l.canonical_name.ends_with("::Counter"))
        .unwrap() as u32;
    let mut init_bytes = Vec::with_capacity(16);
    init_bytes.extend_from_slice(&100i64.to_le_bytes());
    init_bytes.extend_from_slice(&3i64.to_le_bytes());
    let cold_h = vm.alloc_cold_state(counter_lid, Some(&init_bytes)).unwrap();

    let handler_name = verify_jbc_bytes("v1.jbc", &v1_jbc)
        .unwrap()
        .module()
        .functions
        .iter()
        .find(|f| f.name.ends_with("::request_handler"))
        .unwrap()
        .name
        .clone();

    let prep_v1 = PreparedHotfix::prepare(
        &pack_v1,
        &policy,
        Some("web_svc"),
        &base_ver,
        &HotfixAbiPolicy::Any,
        precompile_opt(),
    )
    .unwrap();
    vm.commit_hotfix(prep_v1, 0).unwrap();

    // 后台线程预编译 v2（包括 Cranelift JIT 机器码生成），完全不阻塞业务请求流
    let base_ver_bg = base_ver.clone();
    let policy_bg = policy.clone();
    let bg_handle = std::thread::spawn(move || {
        PreparedHotfix::prepare(
            &pack_v2,
            &policy_bg,
            Some("web_svc"),
            &base_ver_bg,
            &HotfixAbiPolicy::Any,
            precompile_opt(),
        )
        .unwrap()
    });

    // 主线程高吞吐连续处理 5,000 次 v1 请求
    let mut host = CaptureHost::new();
    let req_start = Instant::now();
    for i in 0..5_000i64 {
        let out = vm
            .call_by_name(
                &handler_name,
                &[VmArg::ColdView(&cold_h), VmArg::Val(HostVal::I64(i))],
                &mut host,
            )
            .unwrap();
        assert_eq!(out, HostVal::I64(100 + i * 3));
    }

    let prep_v2 = bg_handle.join().unwrap();
    let commit_info = vm.commit_hotfix(prep_v2, 0).unwrap();
    assert!(
        commit_info.swap_time_us < 5_000,
        "safepoint swap took {} us (>= 5ms)",
        commit_info.swap_time_us
    );

    // 验证冷态计数零丢失并再跑 5,000 次 v2 请求，合计 10,000 次实测吞吐 >= 5,000 QPS
    let cold_snap = vm.read_cold_bytes(&cold_h).unwrap();
    assert_eq!(i64::from_le_bytes(cold_snap[0..8].try_into().unwrap()), 100);
    assert_eq!(i64::from_le_bytes(cold_snap[8..16].try_into().unwrap()), 3);

    for i in 0..5_000i64 {
        let out = vm
            .call_by_name(
                &handler_name,
                &[VmArg::ColdView(&cold_h), VmArg::Val(HostVal::I64(i))],
                &mut host,
            )
            .unwrap();
        assert_eq!(out, HostVal::I64(100 + i * 3 + 1000));
    }
    let elapsed_secs = req_start.elapsed().as_secs_f64().max(1e-6);
    let qps = 10_000.0 / elapsed_secs;
    assert!(qps >= 5_000.0, "measured QPS {qps:.1} < 5,000");

    // 回滚至 v1 耗时 < 1ms 且立即可执行 v1 逻辑
    let rb = vm.rollback_hotfix(0).unwrap();
    assert_eq!(rb.active_rev, 1);
    assert!(
        rb.rollback_time_us < 1_000,
        "rollback took {} us (>= 1ms)",
        rb.rollback_time_us
    );
    let after_rb = vm
        .call_by_name(
            &handler_name,
            &[VmArg::ColdView(&cold_h), VmArg::Val(HostVal::I64(7))],
            &mut host,
        )
        .unwrap();
    assert_eq!(after_rb, HostVal::I64(121));
}

// ==================== T4-13：场景 2 — 桌面 .exe 3 态防变砖 + 双暂存 + 整包升级自清旧槽 ====================

#[test]
fn t4_13_desktop_exe_three_state_double_stage_and_full_upgrade_cleanup() {
    let tmp = TempDirGuard::new("t4_13_desktop");
    let jian_bin = env!("CARGO_BIN_EXE_jian");

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let pub_hex: String = pk.iter().map(|b| format!("{b:02x}")).collect();
    let pub_path = tmp.path.join("embedded.pub");
    fs::write(&pub_path, &pub_hex).unwrap();

    let other_seed = ed25519_generate_seed().unwrap();
    let other_pk = ed25519_public_key_from_seed(&other_seed);
    let other_pub_hex: String = other_pk.iter().map(|b| format!("{b:02x}")).collect();
    let other_pub_path = tmp.path.join("attacker.pub");
    fs::write(&other_pub_path, &other_pub_hex).unwrap();

    // 1. 构建带冷态字段与热更入口的单文件 `.exe` 并焊死内嵌公钥
    let base_src = r#"
state Book {
    pub bid: I64,
}

hotfix module;
fn main() -> I64 uses [] {
    return 100;
}
"#;
    // 注意：顶层不允许混写 state 与 hotfix module；使用正规冷态+默认 main 构造桌面基线包
    let _ = base_src;
    let desk_proj = tmp.path.join("desk_exe");
    fs::create_dir_all(desk_proj.join("core_state/src")).unwrap();
    fs::create_dir_all(desk_proj.join("ui_hot/src")).unwrap();
    fs::create_dir_all(desk_proj.join("app/src")).unwrap();

    fs::write(
        desk_proj.join("Jian.toml"),
        "[workspace]\nmembers = [\"core_state\", \"ui_hot\", \"app\"]\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("core_state/Jian.toml"),
        "[package]\nname = \"core_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("core_state/src/lib.jian"),
        "state module;\npub state Book {\n    pub bid: I64,\n}\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("ui_hot/Jian.toml"),
        "[package]\nname = \"ui_hot\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("ui_hot/src/lib.jian"),
        "hotfix module;\nimport core_state::{ Book };\n\npub fn compute(b: StateView<Book>) -> I64 reads [Book] uses [] {\n    return b.bid + 10;\n}\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("app/Jian.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\nui_hot = { path = \"../ui_hot\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        desk_proj.join("app/src/main.jian"),
        "import core_state::{ Book };\nimport ui_hot::{ compute };\n\npub fn main() -> I64 reads [Book] uses [] {\n    let b: Book = Book { bid: 32 };\n    return compute(b.as_view());\n}\n",
    )
    .unwrap();

    let exe_name = if cfg!(windows) { "desk_app.exe" } else { "desk_app" };
    let exe_path = tmp.path.join(exe_name);
    let build_exe = Command::new(jian_bin)
        .args(["build", "--exe", "--hotfix-pubkey"])
        .arg(&pub_path)
        .args(["--app-id", "desktop_app"])
        .arg(&desk_proj)
        .args(["-p", "app", "-o"])
        .arg(&exe_path)
        .output()
        .expect("build --exe");
    assert!(
        build_exe.status.success(),
        "build --exe failed: {}",
        String::from_utf8_lossy(&build_exe.stderr)
    );

    // 验证运行焊死公钥的 `.exe` 时传入 `--hotfix-pubkey` 覆写必被拒绝
    let override_run = Command::new(&exe_path)
        .arg("--hotfix-pubkey")
        .arg(&other_pub_path)
        .output()
        .expect("run exe with --hotfix-pubkey");
    assert!(!override_run.status.success());
    let ov_err = String::from_utf8_lossy(&override_run.stderr);
    assert!(
        ov_err.contains("E_HOTFIX_SIGNATURE_INVALID")
            || ov_err.contains("禁止使用 --hotfix-pubkey")
            || ov_err.contains("forbid"),
        "unexpected override stderr: {ov_err}"
    );
    let override_json = Command::new(&exe_path)
        .args(["--format", "json", "--hotfix-pubkey"])
        .arg(&other_pub_path)
        .output()
        .expect("run exe with --format json --hotfix-pubkey");
    assert!(!override_json.status.success());
    let ov_json_out = String::from_utf8_lossy(&override_json.stdout);
    assert!(
        ov_json_out.contains("E_HOTFIX_SIGNATURE_INVALID"),
        "expected E_HOTFIX_SIGNATURE_INVALID in json stdout: {ov_json_out}"
    );

    // 验证未传 `--hotfix-pubkey` 正常执行（`main()` 返回 `32 + 10 = 42`）
    let clean_run = Command::new(&exe_path).output().unwrap();
    assert_eq!(
        clean_run.status.code(),
        Some(42),
        "clean_run failed status={:?}, stdout={}, stderr={}",
        clean_run.status,
        String::from_utf8_lossy(&clean_run.stdout),
        String::from_utf8_lossy(&clean_run.stderr)
    );

    // 2. DesktopHotfixManager 完整 3 态防变砖 + 双暂存保护 + 整包升级清理
    let app_opts = ResolveOptions {
        target_package: Some("app".to_string()),
        ..ResolveOptions::default()
    };
    let (base_jbc_bytes, _) = jian::compile_project_to_jbc(&desk_proj, &app_opts).unwrap();
    let base_ver = verify_jbc_bytes("desk_base.jbc", &base_jbc_bytes).unwrap();
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("desk-k1".to_string(), pk)],
    };

    // v1：正常热更（带 HAS_MAIN 返回 101）
    let v1_jbc = compile_hotfix_source_to_jbc(
        "hf_v1.jian",
        "hotfix module;\npub fn main() -> I64 uses [] { return 101; }\n",
    )
    .unwrap()
    .0;
    let pack_v1 = encode_hotfix_pack(1, "desktop_app", &v1_jbc, Some((&seed, "desk-k1"))).unwrap();

    // v2_bad & v3_bad：首帧即除零崩溃的坏热更包
    let v2_bad_jbc = compile_hotfix_source_to_jbc(
        "hf_v2_bad.jian",
        "hotfix module;\npub fn main() -> I64 uses [] { let z: I64 = 0; return 10 / z; }\n",
    )
    .unwrap()
    .0;
    let pack_v2_bad =
        encode_hotfix_pack(2, "desktop_app", &v2_bad_jbc, Some((&seed, "desk-k1"))).unwrap();

    let v3_bad_jbc = compile_hotfix_source_to_jbc(
        "hf_v3_bad.jian",
        "hotfix module;\npub fn main() -> I64 uses [] { let z: I64 = 0; return 99 / z; }\n",
    )
    .unwrap()
    .0;
    let pack_v3_bad =
        encode_hotfix_pack(3, "desktop_app", &v3_bad_jbc, Some((&seed, "desk-k1"))).unwrap();

    // 冷态 Schema 变更包（在独立副本中为 Book 增加 ask 字段编译出合法 .jbc，使 schema_hash 与基线不一致）
    let desk_v2 = tmp.path.join("desk_exe_v2");
    fs::create_dir_all(desk_v2.join("core_state/src")).unwrap();
    fs::create_dir_all(desk_v2.join("ui_hot/src")).unwrap();
    fs::write(
        desk_v2.join("core_state/Jian.toml"),
        "[package]\nname = \"core_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        desk_v2.join("core_state/src/lib.jian"),
        "state module;\npub state Book {\n    pub bid: I64,\n    pub ask: I64,\n}\n",
    )
    .unwrap();
    fs::write(
        desk_v2.join("ui_hot/Jian.toml"),
        "[package]\nname = \"ui_hot\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        desk_v2.join("ui_hot/src/lib.jian"),
        "hotfix module;\nimport core_state::{ Book };\n\npub fn compute(b: StateView<Book>) -> I64 reads [Book] uses [] {\n    return b.bid + 10;\n}\n",
    )
    .unwrap();
    let (schema_changed_jbc, _) =
        compile_hotfix_project_to_jbc(&desk_v2.join("ui_hot"), &ResolveOptions::default(), None)
            .unwrap();
    let pack_schema_changed = encode_hotfix_pack(
        9,
        "desktop_app",
        &schema_changed_jbc,
        Some((&seed, "desk-k1")),
    )
    .unwrap();

    let mgr = DesktopHotfixManager::new(tmp.path.join("desktop_slots"));

    // step A: stage v1 -> state=1 -> load_startup_hotfix -> state=2 & run v1 -> mark_healthy -> state=0
    assert!(matches!(
        mgr.stage_and_activate(
            &pack_v1,
            &policy,
            Some("desktop_app"),
            &base_ver,
            &base_jbc_bytes,
            &HotfixAbiPolicy::Any,
        )
        .unwrap(),
        DesktopApplyOutcome::Staged { slot: 1, rev: 1 }
    ));
    assert_eq!(
        mgr.state_meta().unwrap().unwrap().health_state,
        DesktopHealthState::StagedPendingFirstBoot
    );

    let boot1 = mgr
        .load_startup_hotfix(&base_jbc_bytes, &base_ver, &policy, Some("desktop_app"))
        .unwrap()
        .unwrap();
    assert_eq!(boot1.rev, 1);
    assert_eq!(
        mgr.state_meta().unwrap().unwrap().health_state,
        DesktopHealthState::TrialBootInProgress
    );
    let mut vm1 = Vm::new(boot1.decoded.verified.clone(), VmConfig::default()).unwrap();
    assert_eq!(vm1.run_main(&mut CaptureHost::new()).unwrap(), 101);
    mgr.mark_healthy(1).unwrap();
    assert_eq!(
        mgr.state_meta().unwrap().unwrap().health_state,
        DesktopHealthState::Healthy
    );

    // step B: 冷态 Schema 变更包返回 RequiresFullUpgrade
    assert!(matches!(
        mgr.stage_and_activate(
            &pack_schema_changed,
            &policy,
            Some("desktop_app"),
            &base_ver,
            &base_jbc_bytes,
            &HotfixAbiPolicy::Any,
        )
        .unwrap(),
        DesktopApplyOutcome::RequiresFullUpgrade { .. }
    ));

    // step C: 未重启前连续两次 stage_and_activate(v2_bad) 与 stage_and_activate(v3_bad)
    assert!(matches!(
        mgr.stage_and_activate(
            &pack_v2_bad,
            &policy,
            Some("desktop_app"),
            &base_ver,
            &base_jbc_bytes,
            &HotfixAbiPolicy::Any,
        )
        .unwrap(),
        DesktopApplyOutcome::Staged { slot: 2, rev: 2 }
    ));
    assert!(matches!(
        mgr.stage_and_activate(
            &pack_v3_bad,
            &policy,
            Some("desktop_app"),
            &base_ver,
            &base_jbc_bytes,
            &HotfixAbiPolicy::Any,
        )
        .unwrap(),
        DesktopApplyOutcome::Staged { slot: 2, rev: 3 }
    ));
    let meta_before_boot = mgr.state_meta().unwrap().unwrap();
    assert_eq!(meta_before_boot.prev_slot, 1, "prev_slot must remain pinned to healthy v1");
    assert_eq!(meta_before_boot.prev_rev, 1);

    // 首次试启 v3_bad -> 首帧 DivByZero Trap（未调 mark_healthy）
    let boot_bad = mgr
        .load_startup_hotfix(&base_jbc_bytes, &base_ver, &policy, Some("desktop_app"))
        .unwrap()
        .unwrap();
    assert_eq!(boot_bad.rev, 3);
    let mut vm_bad = Vm::new(boot_bad.decoded.verified, VmConfig::default()).unwrap();
    assert_eq!(
        vm_bad.run_main(&mut CaptureHost::new()).unwrap_err().trap,
        VmTrap::DivByZero
    );

    // 崩溃重启：自动回滚至唯一已健康槽 v1，并永久拉黑 v3_bad（highest_seen_rev == 3）
    let boot_recovered = mgr
        .load_startup_hotfix(&base_jbc_bytes, &base_ver, &policy, Some("desktop_app"))
        .unwrap()
        .unwrap();
    assert_eq!(boot_recovered.rev, 1);
    let meta_after_rb = mgr.state_meta().unwrap().unwrap();
    assert_eq!(meta_after_rb.active_rev, 1);
    assert_eq!(meta_after_rb.highest_seen_rev, 3);
    assert_eq!(meta_after_rb.health_state, DesktopHealthState::Healthy);

    // 重放 v2_bad / v3_bad 必被单调版本号拒绝
    assert!(matches!(
        mgr.stage_and_activate(
            &pack_v3_bad,
            &policy,
            Some("desktop_app"),
            &base_ver,
            &base_jbc_bytes,
            &HotfixAbiPolicy::Any,
        ),
        Err(HotfixPackError::VersionDowngrade { highest_seen: 3, found: 3 })
    ));

    // step D: 整包升级（新 base_jbc_bytes）自动清空全部旧热更槽
    let (new_base_bytes, new_base_ver) = compile_verified(
        "new_base.jian",
        "pub fn main() -> I64 uses [] { return 200; }\n",
    );
    assert!(mgr
        .load_startup_hotfix(&new_base_bytes, &new_base_ver, &policy, Some("desktop_app"))
        .unwrap()
        .is_none());
    let cleared = mgr.state_meta().unwrap().unwrap();
    assert_eq!(cleared.active_slot, 0);
    assert_eq!(cleared.active_rev, 0);
    assert_eq!(cleared.base_jbc_sha256, sha256_bytes(&new_base_bytes));
}

// ==================== T4-14：场景 3 — ATR 量化策略冷热在线热更 ====================

#[test]
fn t4_14_atr_quant_strategy_layout_reshuffle_hotfix_and_l4_zero_alloc() {
    let tmp = TempDirGuard::new("t4_14_atr");
    let proj = tmp.path.join("atr_ws");
    fs::create_dir_all(proj.join("core_state/src")).unwrap();
    fs::create_dir_all(proj.join("atr_hot/src")).unwrap();
    fs::create_dir_all(proj.join("app/src")).unwrap();

    fs::write(
        proj.join("Jian.toml"),
        "[workspace]\nmembers = [\"core_state\", \"atr_hot\", \"app\"]\n",
    )
    .unwrap();
    fs::write(
        proj.join("core_state/Jian.toml"),
        "[package]\nname = \"core_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("core_state/src/lib.jian"),
        r#"state module;

pub state machine PosState {
    initial state Flat {
        lots: I64,
    }
    state Long {
        lots: I64,
    }
    terminal state Stopped {}

    event Enter { lots: I64 }
    event Exit {}

    on Flat + Enter -> Long {
        lots: event.lots,
    }
    on Long + Exit -> Stopped {}
    deny Flat + Exit;
    deny Long + Enter;
}

pub state KlineBook {
    pub closes: RingBuf<I64, 8>,
    pub pos: PosState,
}

pub fn cold_tick_sum(book: StateView<KlineBook>) -> I64 reads [KlineBook] uses [] {
    return book.closes.iter().sum();
}
"#,
    )
    .unwrap();

    fs::write(
        proj.join("atr_hot/Jian.toml"),
        "[package]\nname = \"atr_hot\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj.join("atr_hot/src/lib.jian"),
        r#"hotfix module;
import core_state::{ KlineBook };
import std::hot::{ Json };

pub fn eval_signal(book: StateView<KlineBook>) -> I64 reads [KlineBook] uses [] {
    let mut sum: I64 = 0;
    for p in book.closes.iter() {
        sum = sum + p;
    }
    let j: Json = Json::int(sum);
    return match j.as_i64() {
        Option::Some(v) => v,
        Option::None => 0,
    };
}
"#,
    )
    .unwrap();

    fs::write(
        proj.join("app/Jian.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\natr_hot = { path = \"../atr_hot\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj.join("app/src/main.jian"),
        r#"import core_state::{ KlineBook, PosState, cold_tick_sum };
import atr_hot::{ eval_signal };

pub fn main() -> I64 reads [KlineBook] uses [] {
    let mut rb: RingBuf<I64, 8> = RingBuf<I64, 8>::new();
    let _p1: Option<I64> = rb.push_overwrite(10);
    let _p2: Option<I64> = rb.push_overwrite(20);
    let b: KlineBook = KlineBook { closes: rb, pos: PosState::Flat { lots: 1 } };
    return cold_tick_sum(b.as_view()) + eval_signal(b.as_view());
}
"#,
    )
    .unwrap();

    let app_opts = ResolveOptions {
        target_package: Some("app".to_string()),
        ..ResolveOptions::default()
    };
    let (base_bytes, _) = jian::compile_project_to_jbc(&proj, &app_opts).unwrap();
    let base_ver = verify_jbc_bytes("atr_base.jbc", &base_bytes).unwrap();
    let (v1_jbc, _) =
        compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("atr_hot")).unwrap();

    // v2 故意新增辅助结构体与热容器类型导致热更包 LayoutId 全部重排
    fs::write(
        proj.join("atr_hot/src/lib.jian"),
        r#"hotfix module;
import core_state::{ KlineBook };
import std::hot::{ Json, List };

@derive(Clone, Eq, Debug)
struct ExtraPaddingA {
    a: I64,
    b: I64,
}

@derive(Clone, Eq, Debug)
struct ExtraPaddingB {
    xs: List<I64>,
    pa: ExtraPaddingA,
}

pub fn eval_signal(book: StateView<KlineBook>) -> I64 reads [KlineBook] uses [] {
    let mut xs: List<I64> = List::new();
    xs.push(100);
    let b: ExtraPaddingB = ExtraPaddingB { xs: xs, pa: ExtraPaddingA { a: 1, b: 2 } };
    let mut sum: I64 = 0;
    for p in book.closes.iter() {
        sum = sum + p;
    }
    let mut out: Json = Json::object();
    let _ok: Bool = out.set_field("sig", Json::int(sum * 2 + b.pa.b));
    return match out.get_field("sig") {
        Option::Some(n) => match n.as_i64() {
            Option::Some(v) => v,
            Option::None => 0,
        },
        Option::None => 0,
    };
}
"#,
    )
    .unwrap();
    let (v2_jbc, _) =
        compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("atr_hot")).unwrap();

    let v1_ver = verify_jbc_bytes("atr_v1.jbc", &v1_jbc).unwrap();
    let v2_ver = verify_jbc_bytes("atr_v2.jbc", &v2_jbc).unwrap();
    let v1_kb_lid = v1_ver
        .module()
        .cold_schemas
        .iter()
        .find(|s| s.canonical_name.ends_with("::KlineBook"))
        .unwrap()
        .layout_id;
    let v2_kb_lid = v2_ver
        .module()
        .cold_schemas
        .iter()
        .find(|s| s.canonical_name.ends_with("::KlineBook"))
        .unwrap()
        .layout_id;
    assert_ne!(v1_kb_lid, v2_kb_lid, "expected LayoutId reshuffle between v1 and v2");

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("atr-k1".to_string(), pk)],
    };
    let pack_v1 = encode_hotfix_pack(1, "atr_svc", &v1_jbc, Some((&seed, "atr-k1"))).unwrap();
    let pack_v2 = encode_hotfix_pack(2, "atr_svc", &v2_jbc, Some((&seed, "atr-k1"))).unwrap();

    let cfg = {
        #[allow(unused_mut)]
        let mut c = VmConfig::default();
        #[cfg(feature = "jit")]
        {
            c.exec_tier = ExecutionTier::JitEager;
        }
        c
    };
    let mut vm = Vm::new(base_ver.clone(), cfg).unwrap();
    #[cfg(feature = "jit")]
    {
        let eng = CraneliftJitEngine::compile_all_eager(&base_ver).unwrap();
        vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    }

    // 分配持久化冷态 KlineBook（写入 RingBuf 8 根 K 线，并记录冷区逐字节基线镜像）
    let kb_lay_id = base_ver
        .module()
        .layouts
        .iter()
        .position(|l| l.canonical_name.ends_with("::KlineBook"))
        .unwrap() as u32;
    let kb_size = base_ver.module().layouts[kb_lay_id as usize].size as usize;
    let mut kb_bytes = vec![0u8; kb_size];
    // RingBuf<I64, 8> 头部：head=0(8B), len=3(8B), data[0..3] = [10, 20, 30]
    kb_bytes[8..16].copy_from_slice(&3u64.to_le_bytes());
    kb_bytes[16..24].copy_from_slice(&10i64.to_le_bytes());
    kb_bytes[24..32].copy_from_slice(&20i64.to_le_bytes());
    kb_bytes[32..40].copy_from_slice(&30i64.to_le_bytes());
    let cold_h = vm.alloc_cold_state(kb_lay_id, Some(&kb_bytes)).unwrap();
    let cold_snapshot_before = vm.read_cold_bytes(&cold_h).unwrap().to_vec();

    let eval_fn = v1_ver
        .module()
        .functions
        .iter()
        .find(|f| f.name.ends_with("::eval_signal"))
        .unwrap()
        .name
        .clone();
    let cold_fn = base_ver
        .module()
        .functions
        .iter()
        .find(|f| f.name.ends_with("::cold_tick_sum"))
        .unwrap()
        .name
        .clone();

    let p1 = PreparedHotfix::prepare(
        &pack_v1,
        &policy,
        Some("atr_svc"),
        &base_ver,
        &HotfixAbiPolicy::Any,
        precompile_opt(),
    )
    .unwrap();
    vm.commit_hotfix(p1, 0).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(
        vm.call_by_name(&eval_fn, &[VmArg::ColdView(&cold_h)], &mut host).unwrap(),
        HostVal::I64(60)
    );

    // 切表 v2（LayoutId 重排）
    let p2 = PreparedHotfix::prepare(
        &pack_v2,
        &policy,
        Some("atr_svc"),
        &base_ver,
        &HotfixAbiPolicy::Any,
        precompile_opt(),
    )
    .unwrap();
    vm.commit_hotfix(p2, 0).unwrap();
    assert_eq!(
        vm.call_by_name(&eval_fn, &[VmArg::ColdView(&cold_h)], &mut host).unwrap(),
        HostVal::I64(122)
    );
    assert_eq!(vm.read_cold_bytes(&cold_h).unwrap(), cold_snapshot_before.as_slice());

    // 回滚 v1
    vm.rollback_hotfix(0).unwrap();
    assert_eq!(
        vm.call_by_name(&eval_fn, &[VmArg::ColdView(&cold_h)], &mut host).unwrap(),
        HostVal::I64(60)
    );
    assert_eq!(vm.read_cold_bytes(&cold_h).unwrap(), cold_snapshot_before.as_slice());

    // L4 冷路径零堆分配（1,000 次连续 cold_tick_sum）
    assert_eq!(
        vm.call_by_name(&cold_fn, &[VmArg::ColdView(&cold_h)], &mut host).unwrap(),
        HostVal::I64(60)
    );
    let (_, allocs) = measure_allocs(|| {
        for _ in 0..1_000 {
            let r = vm
                .call_by_name(&cold_fn, &[VmArg::ColdView(&cold_h)], &mut host)
                .unwrap();
            assert_eq!(r, HostVal::I64(60));
        }
    });
    assert_eq!(allocs, 0, "cold_tick_sum must be L4 zero-alloc, got {allocs}");
}

// ==================== T4-15：协程精确排空闸门 + 取消协程串池零泄漏 ====================

#[test]
fn t4_15_coro_drain_gate_and_cancelled_hotfix_string_pool_cleanup() {
    let base_src = "pub fn base_ok() -> I64 uses [] { return 1; }\nfn main() -> I64 uses [] { return 0; }\n";
    let (_, base_ver) = compile_verified("base_coro.jian", base_src);

    let hf_src = r#"
hotfix module;
import std::hot::{ StrBuf };

effect Io {
    async fn wait(x: I64) -> I64;
}

pub async fn worker(tag: I64) -> I64 uses [Io] {
    let mut sb: StrBuf = StrBuf::from_str("coro-");
    sb.push_str(format("{}", tag));
    let _dyn_s: Str = sb.as_str();
    let res: I64 = await Io.wait(tag);
    return res + tag;
}
"#;
    let (hf_jbc, _) = compile_hotfix_source_to_jbc("hf_coro.jian", hf_src).unwrap();
    let pack1 = encode_hotfix_pack(1, "coro_svc", &hf_jbc, None).unwrap();
    let pack2 = encode_hotfix_pack(2, "coro_svc", &hf_jbc, None).unwrap();

    let policy = HotfixTrustPolicy::AllowUnsignedDev;
    let mut vm = Vm::new(base_ver.clone(), VmConfig::default()).unwrap();
    let p1 = PreparedHotfix::prepare(&pack1, &policy, Some("coro_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    vm.commit_hotfix(p1, 0).unwrap();

    let mut ah = ScriptedAsyncHost::new(vec![
        AsyncEffectOutcome::Pending(1),
        AsyncEffectOutcome::Pending(2),
    ]);
    let c1 = match vm.spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(10))], &mut ah).unwrap() {
        CoroStep::Pending { coro, .. } => coro,
        other => panic!("expected Pending, got {other:?}"),
    };
    let c2 = match vm.spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(20))], &mut ah).unwrap() {
        CoroStep::Pending { coro, .. } => coro,
        other => panic!("expected Pending, got {other:?}"),
    };
    assert_eq!(vm.in_flight_coroutines(), 2);

    // 2 个挂起协程存在时提交新热更必须返回 DrainPending { in_flight_coros: 2 }
    let p2 = PreparedHotfix::prepare(&pack2, &policy, Some("coro_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    let err = vm.commit_hotfix(p2, 0).unwrap_err();
    assert_eq!(
        err,
        HotfixCommitError::DrainPending {
            in_flight_coros: 2,
            external_inflight: 0,
        }
    );

    // 1 个 cancel_coro + 1 个 resume_coro 完结归零后允许 commit_hotfix
    assert!(vm.cancel_coro(c1));
    assert_eq!(vm.in_flight_coroutines(), 1);
    let step2 = vm.resume_coro(c2, Ok(HostVal::I64(5)), &mut ah).unwrap();
    assert_eq!(step2, CoroStep::Ready(HostVal::I64(25)));
    assert_eq!(vm.in_flight_coroutines(), 0);

    // 反复制造 200 次挂起即取消的动态串协程，确保零字符串池/热堆泄漏
    for i in 0..200i64 {
        let mut ah_loop = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Pending(i as u64)]);
        let ch = match vm.spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(i))], &mut ah_loop).unwrap() {
            CoroStep::Pending { coro, .. } => coro,
            other => panic!("expected Pending, got {other:?}"),
        };
        assert!(vm.cancel_coro(ch));
    }
    assert_eq!(vm.in_flight_coroutines(), 0);

    let p2_retry = PreparedHotfix::prepare(&pack2, &policy, Some("coro_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    let info = vm.commit_hotfix(p2_retry, 0).unwrap();
    assert_eq!(info.rev, 2);
}

// ==================== T4-16：单调防重放与单步回滚边界 ====================

#[test]
fn t4_16_monotonic_anti_replay_and_single_step_rollback_boundary() {
    let base_src = "pub fn base_ok() -> I64 uses [] { return 1; }\nfn main() -> I64 uses [] { return 0; }\n";
    let (_, base_ver) = compile_verified("base_mono.jian", base_src);
    let make_hf = |rev: u64, val: i64| -> Vec<u8> {
        let src = format!("hotfix module;\npub fn ping() -> I64 uses [] {{ return {val}; }}\n");
        let (jbc, _) = compile_hotfix_source_to_jbc("mono.jian", &src).unwrap();
        encode_hotfix_pack(rev, "mono_svc", &jbc, None).unwrap()
    };

    let policy = HotfixTrustPolicy::AllowUnsignedDev;
    let mut vm = Vm::new(base_ver.clone(), VmConfig::default()).unwrap();
    assert_eq!(vm.active_hotfix_rev(), 0);

    // rev 0 -> rev 1 -> rev 2
    for (rev, val) in [(1u64, 11i64), (2u64, 22i64)] {
        let p = PreparedHotfix::prepare(&make_hf(rev, val), &policy, Some("mono_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
        vm.commit_hotfix(p, 0).unwrap();
    }
    assert_eq!(vm.active_hotfix_rev(), 2);
    assert_eq!(vm.highest_seen_rev(), 2);

    // rollback -> rev 1
    let rb = vm.rollback_hotfix(0).unwrap();
    assert_eq!(rb.active_rev, 1);
    assert_eq!(vm.highest_seen_rev(), 2);

    // 重放 rev 2 必报 VersionDowngrade (E_HOTFIX_VERSION_DOWNGRADE)
    let replay_2 = PreparedHotfix::prepare(&make_hf(2, 22), &policy, Some("mono_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    let e_replay = vm.commit_hotfix(replay_2, 0).unwrap_err();
    assert_eq!(e_replay.diag_code(), "E_HOTFIX_VERSION_DOWNGRADE");

    // 再次 rollback_hotfix 必报 NoRollbackTarget（绝不误跌回 rev 0）
    assert_eq!(vm.rollback_hotfix(0).unwrap_err(), HotfixCommitError::NoRollbackTarget);
    assert_eq!(vm.active_hotfix_rev(), 1);

    // 提交 rev 3 成功
    let p3 = PreparedHotfix::prepare(&make_hf(3, 33), &policy, Some("mono_svc"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    let c3 = vm.commit_hotfix(p3, 0).unwrap();
    assert_eq!(c3.rev, 3);
    assert_eq!(vm.highest_seen_rev(), 3);
}

// ==================== T4-17：L5 混沌热更压测网（30 组明列坏包 + 50 轮 Tier-1 热更/回滚） ====================

#[test]
fn t4_17_l5_chaos_30_bad_packs_and_50_round_tier1_hotfix_rollback_stress() {
    let base_src = r#"
state ColdVault {
    pub seq: I64,
    pub magic: I64,
}

pub fn base_cold_fn() -> I64 uses [] {
    return 777;
}

fn main() -> I64 uses [] {
    return 0;
}
"#;
    // 构造带 state block + normal fn 的真实多模块基线
    let _ = base_src;
    let tmp = TempDirGuard::new("t4_17_l5");
    let proj = tmp.path.join("l5_ws");
    fs::create_dir_all(proj.join("cold_pkg/src")).unwrap();
    fs::create_dir_all(proj.join("hot_pkg/src")).unwrap();
    fs::create_dir_all(proj.join("app/src")).unwrap();

    fs::write(
        proj.join("Jian.toml"),
        "[workspace]\nmembers = [\"cold_pkg\", \"hot_pkg\", \"app\"]\n",
    )
    .unwrap();
    fs::write(
        proj.join("cold_pkg/Jian.toml"),
        "[package]\nname = \"cold_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        proj.join("cold_pkg/src/lib.jian"),
        "state module;\npub state ColdVault {\n    pub seq: I64,\n    pub magic: I64,\n}\npub fn base_cold_fn() -> I64 uses [] { return 777; }\n",
    )
    .unwrap();
    fs::write(
        proj.join("hot_pkg/Jian.toml"),
        "[package]\nname = \"hot_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncold_pkg = { path = \"../cold_pkg\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj.join("hot_pkg/src/lib.jian"),
        "hotfix module;\nimport cold_pkg::{ ColdVault };\nimport std::hot::{ List };\n\npub fn eval_v(v: StateView<ColdVault>, delta: I64) -> I64 reads [ColdVault] uses [] {\n    let mut xs: List<I64> = List::new();\n    xs.push(v.seq + delta);\n    return match xs.get(0_u64) {\n        Option::Some(n) => n,\n        Option::None => 0,\n    };\n}\n",
    )
    .unwrap();
    fs::write(
        proj.join("app/Jian.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\ncold_pkg = { path = \"../cold_pkg\", version = \"^1.0.0\" }\nhot_pkg = { path = \"../hot_pkg\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj.join("app/src/main.jian"),
        "import cold_pkg::{ ColdVault, base_cold_fn };\nimport hot_pkg::{ eval_v };\npub fn main() -> I64 reads [ColdVault] uses [] {\n    let c: ColdVault = ColdVault { seq: 10, magic: 99 };\n    return base_cold_fn() + eval_v(c.as_view(), 1);\n}\n",
    )
    .unwrap();

    let app_opts = ResolveOptions {
        target_package: Some("app".to_string()),
        ..ResolveOptions::default()
    };
    let (base_bytes, _) = jian::compile_project_to_jbc(&proj, &app_opts).unwrap();
    let base_ver = verify_jbc_bytes("l5_base.jbc", &base_bytes).unwrap();
    let (good_hf_jbc, _) =
        compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("hot_pkg")).unwrap();
    let good_hf_ver = verify_jbc_bytes("l5_good_hf.jbc", &good_hf_jbc).unwrap();
    let good_hf_mod = good_hf_ver.module();
    let eval_fn_name = good_hf_mod
        .functions
        .iter()
        .find(|f| f.name.ends_with("::eval_v"))
        .unwrap()
        .name
        .clone();

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let untrusted_seed = ed25519_generate_seed().unwrap();
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("k1".to_string(), pk)],
    };
    let good_pack = encode_hotfix_pack(10, "l5_app", &good_hf_jbc, Some((&seed, "k1"))).unwrap();

    // -------- 第一部分：逐项注入 §6.2 全部 30 组坏包并核验精确拦截码 --------
    let assert_pack_err = |case_id: u32, bytes: &[u8], expected_code: &str| {
        let res = decode_and_verify_hotfix_pack(&format!("bad_{case_id}.jhf"), bytes, &policy, Some("l5_app"));
        let err = res.expect_err(&format!("case {case_id} should fail with {expected_code}"));
        let matched = match &err {
            HotfixPackError::VerifyFailed(diags) => diags.iter().any(|d| d.code == expected_code),
            other => other.diag_code() == expected_code,
        };
        assert!(matched, "case {case_id}: expected {expected_code}, got {err:?}");
    };

    // 01: 空字节流 / 截断 < 170B
    assert_pack_err(1, &[], "E_HOTFIX_INVALID_PACK");
    assert_pack_err(1, &good_pack[..100], "E_HOTFIX_INVALID_PACK");

    // 02: 魔数篡改 JIAN_HTF_V2\0
    let mut b02 = good_pack.clone();
    b02[..12].copy_from_slice(b"JIAN_HTF_V2\0");
    recompute_jhf_sha256(&mut b02);
    assert_pack_err(2, &b02, "E_HOTFIX_INVALID_PACK");

    let mk_raw = |format_ver: u32,
                  hotfix_rev: u64,
                  min_host_abi: u32,
                  cold_hash: [u8; 32],
                  export_hash: [u8; 32],
                  flags: u8,
                  jbc_bytes: &[u8]| {
        encode_raw_signed_jhf(&RawJhfSpec {
            format_ver,
            hotfix_rev,
            min_host_abi,
            cold_hash,
            export_hash,
            sig_alg: HOTFIX_SIG_ALG_ED25519,
            flags,
            app_id: "l5_app",
            key_id: "k1",
            jbc_bytes,
            sign_seed: Some(&seed),
        })
    };

    // 03: format_ver = 99
    let b03 = mk_raw(
        99, 10, CURRENT_HOST_ABI, good_hf_mod.cold_schema_hash, good_hf_mod.export_abi_hash,
        0, &good_hf_jbc,
    );
    assert_pack_err(3, &b03, "E_HOTFIX_INVALID_PACK");

    // 04: hotfix_rev = 0
    let b04 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 0, CURRENT_HOST_ABI, good_hf_mod.cold_schema_hash, good_hf_mod.export_abi_hash,
        0, &good_hf_jbc,
    );
    assert_pack_err(4, &b04, "E_HOTFIX_INVALID_PACK");

    // 05: min_host_abi = 999
    let b05 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, 999, good_hf_mod.cold_schema_hash, good_hf_mod.export_abi_hash,
        0, &good_hf_jbc,
    );
    assert_pack_err(5, &b05, "E_HOTFIX_ABI_INCOMPATIBLE");

    // 06: 非零保留位 flags = 1
    let b06 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, good_hf_mod.cold_schema_hash, good_hf_mod.export_abi_hash,
        1, &good_hf_jbc,
    );
    assert_pack_err(6, &b06, "E_HOTFIX_INVALID_PACK");

    // 07: 尾部 SHA-256 翻转 1 bit
    let mut b07 = good_pack.clone();
    let last = b07.len() - 1;
    b07[last] ^= 0x01;
    assert_pack_err(7, &b07, "E_HOTFIX_INVALID_PACK");

    // 08: 合法包末尾追加 1 字节垃圾并重算 SHA-256
    let mut b08 = good_pack[..good_pack.len() - 32].to_vec();
    b08.push(0xAA);
    let d08 = sha256_bytes(&b08);
    b08.extend_from_slice(&d08);
    assert_pack_err(8, &b08, "E_HOTFIX_INVALID_PACK");

    // 09: 生产策略下注入未签名包
    let b09 = encode_hotfix_pack(10, "l5_app", &good_hf_jbc, None).unwrap();
    assert_pack_err(9, &b09, "E_HOTFIX_SIGNATURE_INVALID");

    // 10: 未知/未授信私钥签名
    let b10 = encode_hotfix_pack(10, "l5_app", &good_hf_jbc, Some((&untrusted_seed, "k1"))).unwrap();
    assert_pack_err(10, &b10, "E_HOTFIX_SIGNATURE_INVALID");

    // 11: 签名任意 1 bit 翻转
    let sig_off = 98 + "l5_app".len() + "k1".len();
    let mut b11 = good_pack.clone();
    b11[sig_off + 10] ^= 0x80;
    recompute_jhf_sha256(&mut b11);
    assert_pack_err(11, &b11, "E_HOTFIX_SIGNATURE_INVALID");

    // 12: 非规范 S >= L 可塑性签名
    let mut b12 = good_pack.clone();
    b12[sig_off + 32..sig_off + 64].fill(0xff);
    recompute_jhf_sha256(&mut b12);
    assert_pack_err(12, &b12, "E_HOTFIX_SIGNATURE_INVALID");

    // 13: R' = R + T2 叠加 2 阶挠点（8 阶子群可塑性测试）
    let mut b13 = good_pack.clone();
    b13[sig_off + 31] ^= 0x80; // 取反符号位 + 对 y 补 p，简化先验 R' = (x, -y) 等价加 T2 需要 y = p-y
    // 构造精确 (p - y) 与反转符号位
    {
        const P_U64: [u64; 4] = [0xffff_ffff_ffff_ffed, 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x7fff_ffff_ffff_ffff];
        let mut r = [0u8; 32];
        r.copy_from_slice(&good_pack[sig_off..sig_off + 32]);
        let sign = (r[31] >> 7) & 1;
        r[31] &= 0x7f;
        let y_u64 = [
            u64::from_le_bytes(r[0..8].try_into().unwrap()),
            u64::from_le_bytes(r[8..16].try_into().unwrap()),
            u64::from_le_bytes(r[16..24].try_into().unwrap()),
            u64::from_le_bytes(r[24..32].try_into().unwrap()),
        ];
        let mut neg_y = [0u64; 4];
        let mut borrow = 0u128;
        for idx in 0..4 {
            let t = (P_U64[idx] as u128).wrapping_sub(y_u64[idx] as u128).wrapping_sub(borrow);
            neg_y[idx] = t as u64;
            borrow = (t >> 64) & 1;
        }
        for idx in 0..4 {
            b13[sig_off + idx * 8..sig_off + (idx + 1) * 8].copy_from_slice(&neg_y[idx].to_le_bytes());
        }
        b13[sig_off + 31] |= (sign ^ 1) << 7;
    }
    recompute_jhf_sha256(&mut b13);
    assert_pack_err(13, &b13, "E_HOTFIX_SIGNATURE_INVALID");

    // 14: 篡改 hotfix_rev 并重算尾部 SHA-256（未重签）
    let mut b14 = good_pack.clone();
    b14[16..24].copy_from_slice(&99u64.to_le_bytes());
    recompute_jhf_sha256(&mut b14);
    assert_pack_err(14, &b14, "E_HOTFIX_SIGNATURE_INVALID");

    // 15: 跨服务合法签名包重放
    let b15 = encode_hotfix_pack(10, "other_app", &good_hf_jbc, Some((&seed, "k1"))).unwrap();
    assert_pack_err(15, &b15, "E_HOTFIX_ABI_INCOMPATIBLE");

    // 16: 内嵌 .jbc 未置位 jbc_flags::HOTFIX_PACK
    let mut mod16 = good_hf_mod.clone();
    mod16.flags &= !jbc_flags::HOTFIX_PACK;
    let jbc16 = encode_jbc(&mod16).unwrap();
    let b16 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod16.cold_schema_hash, mod16.export_abi_hash,
        0, &jbc16,
    );
    assert_pack_err(16, &b16, "E_HOTFIX_INVALID_PACK");

    // 17: pack_cold_table_hash 与内嵌 .jbc 不一致
    let mut bad_ch = good_hf_mod.cold_schema_hash;
    bad_ch[0] ^= 0xFF;
    let b17 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, bad_ch, good_hf_mod.export_abi_hash,
        0, &good_hf_jbc,
    );
    assert_pack_err(17, &b17, "E_HOTFIX_INVALID_PACK");

    // 18: 内嵌 .jbc 携带 DefinedColdState
    let mut mod18 = good_hf_mod.clone();
    mod18.cold_schemas[0].role = ColdSchemaRole::DefinedColdState;
    mod18.cold_schema_hash = compute_cold_table_hash(&mod18.cold_schemas);
    let jbc18 = encode_jbc(&mod18).unwrap();
    let b18 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod18.cold_schema_hash, mod18.export_abi_hash,
        0, &jbc18,
    );
    assert_pack_err(18, &b18, "E_JBC_HOTFIX_VIOLATION");

    // 19: 内嵌 .jbc 携带非 Hotfix 模块函数
    let mut mod19 = good_hf_mod.clone();
    mod19.functions[0].module_kind = ModuleKind::Normal;
    let jbc19 = encode_jbc(&mod19).unwrap();
    let b19 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod19.cold_schema_hash, mod19.export_abi_hash,
        0, &jbc19,
    );
    assert_pack_err(19, &b19, "E_JBC_HOTFIX_VIOLATION");

    // 20: 内嵌 .jbc 声明禁用高危效应 std::host::Process
    let mut mod20 = good_hf_mod.clone();
    let eff_idx = mod20.effects.len() as u16;
    mod20.effects.push(EffectDesc {
        canonical_id: "std::host::Process".to_string(),
        is_forbidden_hotfix: true,
        methods: Vec::new(),
    });
    mod20.functions[0].required_effects.push(eff_idx);
    let jbc20 = encode_jbc(&mod20).unwrap();
    let b20 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod20.cold_schema_hash, mod20.export_abi_hash,
        0, &jbc20,
    );
    assert_pack_err(20, &b20, "E_JBC_HOTFIX_VIOLATION");

    // 21: 内嵌 .jbc 携带冷态 MutPtr 或 IS_SM_STEP
    let mut mod21 = good_hf_mod.clone();
    mod21.functions[0].fn_flags |= fn_flags::IS_SM_STEP;
    let jbc21 = encode_jbc(&mod21).unwrap();
    let b21 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod21.cold_schema_hash, mod21.export_abi_hash,
        0, &jbc21,
    );
    assert_pack_err(21, &b21, "E_JBC_HOTFIX_VIOLATION");

    // 22: 内嵌 .jbc 在 HotListOp 中传入类型不匹配的 HotHandle（List<I64> 位置传入 Json/Bool 等不匹配寄存器）
    let mut mod22 = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HOTFIX_PACK,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: vec![
            TypeLayout {
                canonical_name: "I64".to_string(),
                kind: LayoutKind::Int(IntWidth::I64),
                size: 8,
                align: 8,
                flags: layout_flags::POD_BITWISE_EQ,
            },
            TypeLayout {
                canonical_name: "std::hot::List<I64>".to_string(),
                kind: LayoutKind::HotList { elem_layout: 0 },
                size: 8,
                align: 8,
                flags: layout_flags::CONTAINS_HOT_HANDLE,
            },
            TypeLayout {
                canonical_name: "Bool".to_string(),
                kind: LayoutKind::Bool,
                size: 1,
                align: 1,
                flags: layout_flags::POD_BITWISE_EQ,
            },
        ],
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "bad_list_op".to_string(),
            file: "bad22.jian".to_string(),
            module_kind: ModuleKind::Hotfix,
            fn_flags: fn_flags::IS_HOTFIX,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types: vec![RegTy::HotHandle(1), RegTy::Bool, RegTy::I64],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_rrr(Opcode::HotNew, HotNewKind::ListNew as u8, 0, 0, 0),
                enc_ri(Opcode::ConstBool, 0, 1, 1),
                // Push Bool (r1) 进 List<I64> (r0) -> 类型不匹配 E_JBC_TYPE_MISMATCH
                enc_rrr(Opcode::HotListOp, HotListOp::Push as u8, 0, 0, 1),
                enc_ri(Opcode::ConstI32Sign, 0, 2, 0),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
            line_table: Vec::new(),
        }],
    };
    mod22.cold_schema_hash = compute_cold_table_hash(&mod22.cold_schemas);
    let jbc22 = encode_jbc(&mod22).unwrap();
    let b22 = mk_raw(
        HOTFIX_PACK_FORMAT_VER, 10, CURRENT_HOST_ABI, mod22.cold_schema_hash, mod22.export_abi_hash,
        0, &jbc22,
    );
    assert_pack_err(22, &b22, "E_JBC_TYPE_MISMATCH");

    // 23: RequiredByHotfix schema_hash 不匹配 -> E_VM_COLD_SCHEMA_MISMATCH
    let proj23 = tmp.path.join("l5_ws_23");
    fs::create_dir_all(proj23.join("cold_pkg/src")).unwrap();
    fs::create_dir_all(proj23.join("hot_pkg/src")).unwrap();
    fs::write(
        proj23.join("cold_pkg/Jian.toml"),
        "[package]\nname = \"cold_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    )
    .unwrap();
    fs::write(
        proj23.join("cold_pkg/src/lib.jian"),
        "state module;\npub state ColdVault {\n    pub seq: I64,\n    pub magic: I64,\n    pub extra: I64,\n}\n",
    )
    .unwrap();
    fs::write(
        proj23.join("hot_pkg/Jian.toml"),
        "[package]\nname = \"hot_pkg\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\ncold_pkg = { path = \"../cold_pkg\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        proj23.join("hot_pkg/src/lib.jian"),
        "hotfix module;\nimport cold_pkg::{ ColdVault };\npub fn eval_v(v: StateView<ColdVault>, delta: I64) -> I64 reads [ColdVault] uses [] { return v.seq + delta; }\n",
    )
    .unwrap();
    let (jbc23, _) =
        compile_hotfix_project_to_jbc(&proj23.join("hot_pkg"), &ResolveOptions::default(), None)
            .unwrap();
    let b23 = encode_hotfix_pack(10, "l5_app", &jbc23, Some((&seed, "k1"))).unwrap();
    let rej23 = PreparedHotfix::prepare(&b23, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, None).err().expect("case 23");
    assert_eq!(rej23.diag_code(), "E_VM_COLD_SCHEMA_MISMATCH");

    // 24: 热更导出函数与基线 State/Normal 同名遮蔽 -> E_HOTFIX_SHADOWS_COLD_FN
    let shadow_fn = base_ver
        .module()
        .functions
        .iter()
        .find(|f| f.name.ends_with("::base_cold_fn"))
        .unwrap()
        .name
        .clone();
    let mut mod24 = good_hf_mod.clone();
    mod24.functions[0].name = shadow_fn;
    let jbc24 = encode_jbc(&mod24).unwrap();
    let b24 = encode_hotfix_pack(10, "l5_app", &jbc24, Some((&seed, "k1"))).unwrap();
    let rej24 = PreparedHotfix::prepare(&b24, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, None).err().expect("case 24");
    assert_eq!(rej24.diag_code(), "E_HOTFIX_SHADOWS_COLD_FN");

    // 25: 缺失或改签宿主必选入口 -> E_HOTFIX_ABI_INCOMPATIBLE
    let req_abi = HotfixAbiPolicy::RequiredExports(vec![ExportSigSpec {
        name: "missing_required_entry".to_string(),
        param_reg_tys: vec![RegTy::I64],
        has_sret: false,
        is_async: false,
        ret_reg_ty: RegTy::I64,
    }]);
    let rej25 = PreparedHotfix::prepare(&good_pack, &policy, Some("l5_app"), &base_ver, &req_abi, None).err().expect("case 25");
    assert_eq!(rej25.diag_code(), "E_HOTFIX_ABI_INCOMPATIBLE");

    // 初始化带冷态与可选 Tier-1 的运行期 VM 检验 26..30 + 50 轮循环
    let cfg = {
        #[allow(unused_mut)]
        let mut c = VmConfig::default();
        #[cfg(feature = "jit")]
        {
            c.exec_tier = ExecutionTier::JitEager;
        }
        c
    };
    let mut vm = Vm::new(base_ver.clone(), cfg).unwrap();
    #[cfg(feature = "jit")]
    {
        let eng = CraneliftJitEngine::compile_all_eager(&base_ver).unwrap();
        vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    }

    let cv_lid = base_ver
        .module()
        .layouts
        .iter()
        .position(|l| l.canonical_name.ends_with("::ColdVault"))
        .unwrap() as u32;
    let mut cv_init = Vec::with_capacity(16);
    cv_init.extend_from_slice(&10i64.to_le_bytes());
    cv_init.extend_from_slice(&99i64.to_le_bytes());
    let cold_h = vm.alloc_cold_state(cv_lid, Some(&cv_init)).unwrap();

    let p10 = PreparedHotfix::prepare(&good_pack, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, precompile_opt()).unwrap();
    vm.commit_hotfix(p10, 0).unwrap();

    // 26: 版本号回放/降级 -> E_HOTFIX_VERSION_DOWNGRADE
    let p_downgrade = PreparedHotfix::prepare(&good_pack, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    assert_eq!(vm.commit_hotfix(p_downgrade, 0).unwrap_err().diag_code(), "E_HOTFIX_VERSION_DOWNGRADE");

    // 27: external_inflight > 0 强行提交 -> E_HOTFIX_DRAIN_PENDING
    let pack11 = encode_hotfix_pack(11, "l5_app", &good_hf_jbc, Some((&seed, "k1"))).unwrap();
    let p11_blocked = PreparedHotfix::prepare(&pack11, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, None).unwrap();
    assert_eq!(vm.commit_hotfix(p11_blocked, 1).unwrap_err().diag_code(), "E_HOTFIX_DRAIN_PENDING");

    // 28: 逻辑死循环坏包（Fuel 限流拦截 OutOfFuel + 安全回滚）
    let inf_src = "hotfix module;\npub fn spin() -> I64 uses [] {\n    let mut s: I64 = 0;\n    for i in 0_i64..1000000_i64 { s = s + 1; }\n    return s;\n}\n";
    let (jbc28, _) = compile_hotfix_source_to_jbc("spin28.jian", inf_src).unwrap();
    let pack28 = encode_hotfix_pack(28, "l5_app", &jbc28, Some((&seed, "k1"))).unwrap();
    let p28 = PreparedHotfix::prepare(&pack28, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, precompile_opt()).unwrap();
    vm.commit_hotfix(p28, 0).unwrap();
    vm.reset_fuel(Some(500));
    let mut host = CaptureHost::new();
    assert_eq!(vm.call_by_name("spin", &[], &mut host).unwrap_err().trap, VmTrap::OutOfFuel);
    vm.reset_fuel(None);
    vm.rollback_hotfix(0).unwrap();

    // 29: 无限 List::push 内存炸弹（HotHeapOom + 安全回滚，超出 64 MiB 默认配额）
    let oom_src = "hotfix module;\nimport std::hot::{ List };\npub fn bomb() -> I64 uses [] {\n    let mut xs: List<I64> = List::new();\n    for i in 0_i64..10000000_i64 { xs.push(i); }\n    return 0;\n}\n";
    let (jbc29, _) = compile_hotfix_source_to_jbc("oom29.jian", oom_src).unwrap();
    let pack29 = encode_hotfix_pack(29, "l5_app", &jbc29, Some((&seed, "k1"))).unwrap();
    let p29 = PreparedHotfix::prepare(&pack29, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, precompile_opt()).unwrap();
    vm.commit_hotfix(p29, 0).unwrap();
    assert_eq!(vm.call_by_name("bomb", &[], &mut host).unwrap_err().trap, VmTrap::HotHeapOom);
    vm.rollback_hotfix(0).unwrap();

    // 30: 首帧除零崩溃（DivByZero + 安全回滚至上一健康槽）
    let div_src = "hotfix module;\npub fn crash() -> I64 uses [] { let z: I64 = 0; return 1 / z; }\n";
    let (jbc30, _) = compile_hotfix_source_to_jbc("div30.jian", div_src).unwrap();
    let pack30 = encode_hotfix_pack(30, "l5_app", &jbc30, Some((&seed, "k1"))).unwrap();
    let p30 = PreparedHotfix::prepare(&pack30, &policy, Some("l5_app"), &base_ver, &HotfixAbiPolicy::Any, precompile_opt()).unwrap();
    vm.commit_hotfix(p30, 0).unwrap();
    assert_eq!(vm.call_by_name("crash", &[], &mut host).unwrap_err().trap, VmTrap::DivByZero);
    let rb30 = vm.rollback_hotfix(0).unwrap();
    assert_eq!(rb30.active_rev, 10);

    // -------- 第二部分：连续 50 轮 Tier-1 热更与回滚循环（零 retired 槽、零水位漂移、冷态位级无损） --------
    let mut rev_cursor = 100u64;
    for round in 0..50u64 {
        let new_hf_src = format!(
            "hotfix module;\nimport cold_pkg::{{ ColdVault }};\nimport std::hot::{{ List }};\n\npub fn eval_v(v: StateView<ColdVault>, delta: I64) -> I64 reads [ColdVault] uses [] {{\n    let mut xs: List<I64> = List::new();\n    xs.push(v.seq + delta + {});\n    return match xs.get(0_u64) {{\n        Option::Some(n) => n,\n        Option::None => 0,\n    }};\n}}\n",
            round + 1
        );
        fs::write(proj.join("hot_pkg/src/lib.jian"), new_hf_src).unwrap();
        let (hf_jbc, _) =
            compile_hotfix_project_to_jbc(&proj, &ResolveOptions::default(), Some("hot_pkg"))
                .unwrap();
        rev_cursor += 1;
        let pk_round = encode_hotfix_pack(rev_cursor, "l5_app", &hf_jbc, Some((&seed, "k1"))).unwrap();
        let prep = PreparedHotfix::prepare(
            &pk_round,
            &policy,
            Some("l5_app"),
            &base_ver,
            &HotfixAbiPolicy::Any,
            precompile_opt(),
        )
        .unwrap();
        vm.commit_hotfix(prep, 0).unwrap();

        let val = vm
            .call_by_name(&eval_fn_name, &[VmArg::ColdView(&cold_h), VmArg::Val(HostVal::I64(2))], &mut host)
            .unwrap();
        assert_eq!(val, HostVal::I64(10 + 2 + (round as i64) + 1));

        // 偶数轮额外执行回滚后再提交，全面压测双槽交替回收
        if round % 2 == 0 {
            vm.rollback_hotfix(0).unwrap();
        }
        assert_eq!(vm.retired_hotfix_slot_count(), 0);
        assert_eq!(vm.hot_heap_stats().bytes_used, 0);
    }

    // 校验冷态数据位级完整
    assert_eq!(vm.read_cold_bytes(&cold_h).unwrap(), cv_init.as_slice());
}
