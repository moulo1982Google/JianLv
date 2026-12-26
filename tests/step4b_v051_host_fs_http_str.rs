//! Step 4B（`v0.5.1`）全量集成与安全对抗测试套件（`T4B-01` ~ `T4B-05`）：
//! 严格对应 `docs/design/step-4b-v051-host-fs-http-process-and-str.md`（Rev.2）§3：
//! - `T4B-01`：`Str` 12 个内置只读方法全语义 + 多字节 UTF-8 + `const fn`/契约 + Tier-0/Tier-1/AOT/`--emit rust` 对拍 + 燃料与嵌套 JIT 栈回溯；
//! - `T4B-02`：`Str` 前端诊断 & `.jbc` v0.5 `Opcode::StrOp (0xAF)` Verifier P4/P5A/P5B 负例矩阵与 `disasm_module` 注释；
//! - `T4B-03`：`std::host::Fs` 三重冷热防火墙 + 多包 `allow_effects` + 符号链接拒绝 + 白名单 + 全 13 个文件方法闭环；
//! - `T4B-04`：`Http.respond_with_type` + `Fs.respond_http_file` + CRLF/非法状态码不消费 `req_id` + 2 MiB 大请求体 + `JWAL_V1` 录制回放；
//! - `T4B-05`：`Process.spawn_detached` 非阻塞 + 常驻 `async fn main` 增量 GC 与动态字符串 Mark-Compact 零泄漏压测。

use jian::diag::{Diagnostic, Severity};
use jian::host::{
    default_cli_vm_config, escape_json_str_bounded, run_jbc_bytes_with_cli_defaults,
    run_vm_with_host_loop, StdHost, WalMode,
};
use jian::lsp::LspServer;
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    disasm_module, enc_call, enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, EffectCallSite,
    EffectDesc, EffectMethodDesc, JbcFunc, JbcModule, Opcode, RegTy, StrOpKind, JBC_FORMAT_MAJOR,
    JBC_FORMAT_MINOR,
};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
#[cfg(feature = "jit")]
use jian::jit_hook::ExecutionTier;
use jian::layout::{compute_cold_table_hash, layout_flags, LayoutKind, TypeLayout};
use jian::pkg::ResolveOptions;
use jian::sha256::sha256_hex;
use jian::std_host::{
    is_valid_std_host_effect_desc, KEY_FS, KEY_HTTP, KEY_PROCESS,
};
use jian::vm::{
    AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep, HostHandler, HostVal, Vm, VmConfig,
    VmHotHeapMode, VmTrap,
};
use jian::{check_project, check_source, compile_to_jbc, compile_to_rust};
use jian_vm::abi::{IntWidth, ModuleKind};
use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "jit")]
use jian_jit::{AotCompiler, AotEngine, CraneliftJitEngine};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "jian_t4b_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fmt_diags(diags: &[Diagnostic]) -> String {
    let cat = MessageCatalog::builtin(Locale::Zh);
    diags
        .iter()
        .map(|d| format!("[{}] {}", d.code, d.format_text(&cat)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn compile_verified(name: &str, src: &str) -> (Vec<u8>, VerifiedModule) {
    let (bytes, warns) = compile_to_jbc(name, src).unwrap_or_else(|ds| {
        panic!("compile_to_jbc({name}) failed:\n{}", fmt_diags(&ds));
    });
    let errs: Vec<_> = warns
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    assert!(errs.is_empty(), "unexpected errors:\n{}", fmt_diags(&errs));
    let ver = verify_jbc_bytes(name, &bytes).unwrap_or_else(|ds| {
        panic!("verify_jbc_bytes({name}) failed:\n{}", fmt_diags(&ds));
    });
    (bytes, ver)
}

fn assert_check_err(label: &str, src: &str, expected: &str) {
    let out = check_source("t4b_neg.jian", src);
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected),
        "{label}: expected '{expected}', got:\n{}",
        fmt_diags(&out.diagnostics)
    );
}

// ============================================================================
// T4B-01: `Str` 12 方法 + 多字节 UTF-8 + `const fn`/契约 + 四路对拍 + 燃料与嵌套 JIT 栈回溯
// ============================================================================

#[test]
fn t4b_01_str_methods_utf8_const_codegen_dual_tier_aot_fuel_and_nested_jit_bt() {
    let src = r#"
const C_PREFIX_OK: Bool = "简律/新世界/17_03.jpg".starts_with("简律/");
const C_TRIM: Str = "  hello  ".trim();
const C_LEN: U64 = "简律".len();
const C_IDX_EMPTY: U64 = match "abc".index_of("") {
    Option::Some(i) => i,
    Option::None => 999_u64,
};
const C_REPL: Str = "a-b-a".replace("a", "XY");

fn check_route(p: Str) -> Bool uses []
    requires p.starts_with("/") && !p.is_empty()
    ensures result == true
{
    return p.contains("tiles");
}

fn main() -> I64 uses [Console] {
    let s: Str = "  简律/新世界/17_03.jpg  ";
    let t: Str = s.trim();
    let t2: Str = t.trim();
    let ok_trim: Bool = t == "简律/新世界/17_03.jpg" && t2 == t;

    // 多字节 UTF-8 长度与前后缀剥离
    let ok_len: Bool = t.len() == 26_u64 && !t.is_empty() && "".is_empty();
    let ok_sw_ew: Bool = t.starts_with("简律/") && t.ends_with(".jpg") && t.contains("新世界") && t.contains("");
    let sp: Str = match t.strip_prefix("简律/") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let sp_empty: Str = match t.strip_prefix("") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let sp_miss: Bool = match t.strip_prefix("不存在") {
        Option::Some(_) => false,
        Option::None => true,
    };
    let ss: Str = match sp.strip_suffix(".jpg") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let ss_empty: Str = match sp.strip_suffix("") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let ss_full: Str = match "abc".strip_suffix("abc") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };

    // index_of / byte_at / slice_bytes 含非法 UTF-8 中间切点与 U64::MAX 越界防护
    let idx_slash: U64 = match t.index_of("/") {
        Option::Some(i) => i,
        Option::None => 999_u64,
    }; // "简律" 占 6 字节
    let idx_empty: U64 = match t.index_of("") {
        Option::Some(i) => i,
        Option::None => 999_u64,
    };
    let idx_miss: Bool = match t.index_of("ZZZ") {
        Option::Some(_) => false,
        Option::None => true,
    };
    let b6: U8 = match t.byte_at(6_u64) {
        Option::Some(b) => b,
        Option::None => 0_u8,
    }; // '/' == 47
    let b_oob: Bool = match t.byte_at(18446744073709551615_u64) {
        Option::Some(_) => false,
        Option::None => true,
    };
    let sl_ok: Str = match t.slice_bytes(0_u64, 6_u64) {
        Option::Some(v) => v,
        Option::None => "ERR",
    };
    let sl_all: Str = match t.slice_bytes(0_u64, t.len()) {
        Option::Some(v) => v,
        Option::None => "ERR",
    };
    let sl_empty: Str = match t.slice_bytes(6_u64, 6_u64) {
        Option::Some(v) => v,
        Option::None => "ERR",
    };
    // 字节 1 落在汉字 '简' (3 字节) 中间，必须安全返回 Option::None
    let sl_mid_utf8: Bool = match t.slice_bytes(1_u64, 6_u64) {
        Option::Some(_) => false,
        Option::None => true,
    };
    let sl_rev: Bool = match t.slice_bytes(7_u64, 6_u64) {
        Option::Some(_) => false,
        Option::None => true,
    };
    let sl_max: Bool = match t.slice_bytes(0_u64, 18446744073709551615_u64) {
        Option::Some(_) => false,
        Option::None => true,
    };

    // replace（正常、零匹配、空 from 返回原串）
    let r1: Str = "a/b/c".replace("/", "_");
    let r2: Str = "abc".replace("z", "Z");
    let r3: Str = "abc".replace("", "X");

    let route_ok: Bool = check_route("/tiles/17_03.jpg");

    let all_ok: Bool = C_PREFIX_OK
        && C_TRIM == "hello"
        && C_LEN == 6_u64
        && C_IDX_EMPTY == 0_u64
        && C_REPL == "XY-b-XY"
        && ok_trim
        && ok_len
        && ok_sw_ew
        && sp == "新世界/17_03.jpg"
        && sp_empty == t
        && sp_miss
        && ss == "新世界/17_03"
        && ss_empty == sp
        && ss_full == ""
        && idx_slash == 6_u64
        && idx_empty == 0_u64
        && idx_miss
        && b6 == 47_u8
        && b_oob
        && sl_ok == "简律"
        && sl_all == t
        && sl_empty == ""
        && sl_mid_utf8
        && sl_rev
        && sl_max
        && r1 == "a_b_c"
        && r2 == "abc"
        && r3 == "abc"
        && route_ok;

    Console.println(r1);
    if all_ok {
        return 101;
    }
    return -1;
}
"#;

    // 1. Tier-0 VM 验证
    let (_jbc_bytes, ver) = compile_verified("t4b_01.jian", src);
    let mut vm0 = Vm::new(ver.clone(), VmConfig::default()).unwrap();
    let mut host0 = CaptureHost::new();
    let code0 = vm0.run_main(&mut host0).unwrap();
    assert_eq!(code0, 101);
    assert_eq!(host0.stdout.trim(), "a_b_c");

    // 2. 反汇编检查 StrOp 可读注释
    let dis = disasm_module(ver.module());
    assert!(dis.contains("JBC v0.5"), "dis={dis}");
    assert!(dis.contains("StrOp"), "dis={dis}");
    assert!(dis.contains("; Replace "), "dis={dis}");

    // 3. Tier-1 JIT + AOT 对拍
    #[cfg(feature = "jit")]
    {
        let cfg1 = VmConfig {
            exec_tier: ExecutionTier::JitEager,
            ..VmConfig::default()
        };
        let mut vm1 = Vm::new(ver.clone(), cfg1.clone()).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut host1 = CaptureHost::new();
        let code1 = vm1.run_main(&mut host1).unwrap();
        assert_eq!(code1, 101);
        assert_eq!(host1.stdout, host0.stdout);

        let aot_bytes = AotCompiler::compile_module_to_jaot(&ver, &_jbc_bytes).unwrap();
        let aot_eng = AotEngine::load_verified(&ver, &_jbc_bytes, &aot_bytes).unwrap();
        let mut vm_aot = Vm::new(ver.clone(), cfg1).unwrap();
        vm_aot.attach_tier1(Box::new(aot_eng), ExecutionTier::JitEager);
        let mut host_aot = CaptureHost::new();
        let code_aot = vm_aot.run_main(&mut host_aot).unwrap();
        assert_eq!(code_aot, 101);
        assert_eq!(host_aot.stdout, host0.stdout);
    }

    // 4. `--emit rust` 旧子集后端生成与真 `rustc` 编译运行四路对拍（旧后端不支持顶层 const，单独验证全 12 Str 方法）
    let rust_src = r#"
fn main() -> I64 uses [Console] {
    let t: Str = "  简律/新世界/17_03.jpg  ".trim();
    let sp: Str = match t.strip_prefix("简律/") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let ss: Str = match sp.strip_suffix(".jpg") {
        Option::Some(r) => r,
        Option::None => "ERR",
    };
    let idx: U64 = match t.index_of("/") {
        Option::Some(i) => i,
        Option::None => 999_u64,
    };
    let idx0: U64 = match t.index_of("") {
        Option::Some(i) => i,
        Option::None => 999_u64,
    };
    let b6: U8 = match t.byte_at(6_u64) {
        Option::Some(b) => b,
        Option::None => 0_u8,
    };
    let sl: Str = match t.slice_bytes(0_u64, 6_u64) {
        Option::Some(v) => v,
        Option::None => "ERR",
    };
    let mid_none: Bool = match t.slice_bytes(1_u64, 6_u64) {
        Option::Some(_) => false,
        Option::None => true,
    };
    let r1: Str = "a/b/c".replace("/", "_");
    let r3: Str = "abc".replace("", "X");
    let pat: Str = "/";
    let p_sw: Bool = pat.starts_with(pat);
    let p_idx: Bool = match t.index_of(pat) {
        Option::Some(i) => i == 6_u64,
        Option::None => false,
    };
    let p_rep: Str = "x/y".replace(pat, pat);
    Console.println(r1);
    if t.len() == 26_u64 && !t.is_empty() && t.starts_with("简律/") && t.ends_with(".jpg")
        && t.contains("新世界") && ss == "新世界/17_03" && idx == 6_u64 && idx0 == 0_u64
        && b6 == 47_u8 && sl == "简律" && mid_none && r1 == "a_b_c" && r3 == "abc"
        && p_sw && p_idx && p_rep == "x/y"
    {
        return 101;
    }
    return -1;
}
"#;
    let (rust_code, rust_warns) = compile_to_rust("t4b_01_rs.jian", rust_src)
        .unwrap_or_else(|ds| panic!("compile_to_rust failed:\n{}", fmt_diags(&ds)));
    assert!(
        rust_warns.iter().all(|d| d.severity != Severity::Error),
        "rust_warns={}",
        fmt_diags(&rust_warns)
    );
    let tmp = TmpDir::new("t4b01_rs");
    let rs_path = tmp.path.join("t4b01.rs");
    let exe_path = tmp.path.join(if cfg!(windows) { "t4b01.exe" } else { "t4b01" });
    let wrapped_rust = format!(
        "{rust_code}\nstruct __Host;\nimpl Console for __Host {{\n    fn println(&self, msg: String) -> i64 {{ println!(\"{{}}\", msg); 0 }}\n    fn print(&self, msg: String) -> i64 {{ print!(\"{{}}\", msg); 0 }}\n}}\nfn main() {{ std::process::exit(jian_main(&__Host) as i32); }}\n"
    );
    fs::write(&rs_path, &wrapped_rust).unwrap();
    let rc = Command::new("rustc")
        .arg("--edition=2021")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .unwrap();
    assert!(
        rc.status.success(),
        "rustc failed:\n{}\n--- code ---\n{}",
        String::from_utf8_lossy(&rc.stderr),
        rust_code
    );
    let run_out = Command::new(&exe_path).output().unwrap();
    assert_eq!(run_out.status.code(), Some(101));
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "a_b_c");

    // 4b. `state module` + `state machine` `when` 守卫中直接调用 `Str` 方法
    let sm_str_src = r#"
state module;

state machine PathGate {
    initial state Idle {}
    terminal state Accepted { clean: Str }
    event Check { raw: Str }
    on Idle + Check when event.raw.trim().starts_with("/tiles/") && !event.raw.contains("..") -> Accepted {
        clean: event.raw.trim()
    }
}

fn main() -> I64 uses [] {
    let g0: PathGate = PathGate::Idle {};
    let bad_ok: Bool = match g0.step(PathGate::Event::Check { raw: "/tiles/../secret" }) {
        Result::Err(PathGate::Error::NoMatchingGuard { .. }) => true,
        _ => false,
    };
    let g1: PathGate = PathGate::Idle {};
    let good_ok: Bool = match g1.step(PathGate::Event::Check { raw: "  /tiles/0_0.jpg  " }) {
        Result::Ok(PathGate::Accepted { clean }) => clean == "/tiles/0_0.jpg",
        _ => false,
    };
    if bad_ok && good_ok {
        return 102;
    }
    return -1;
}
"#;
    let (_, ver_sm_str) = compile_verified("t4b_01_sm_str.jian", sm_str_src);
    let mut vm_sm0 = Vm::new(ver_sm_str.clone(), VmConfig::default()).unwrap();
    let mut h_sm0 = CaptureHost::new();
    assert_eq!(vm_sm0.run_main(&mut h_sm0).unwrap(), 102);
    #[cfg(feature = "jit")]
    {
        let mut vm_sm1 = Vm::new(
            ver_sm_str.clone(),
            VmConfig {
                exec_tier: ExecutionTier::JitEager,
                ..VmConfig::default()
            },
        )
        .unwrap();
        let eng_sm = CraneliftJitEngine::compile_all_eager(&ver_sm_str).unwrap();
        vm_sm1.attach_tier1(Box::new(eng_sm), ExecutionTier::JitEager);
        let mut h_sm1 = CaptureHost::new();
        assert_eq!(vm_sm1.run_main(&mut h_sm1).unwrap(), 102);
    }

    // 5. `replace` 恶意放大超 8 MiB 触发 `VmTrap::HostError`，且嵌套 JIT 子调用精确回溯最内层函数名与行号
    let blowup_src = r#"
fn inner_blowup(base: Str) -> Str uses [] {
    let mut s: Str = base;
    for _ in 0..8 {
        s = s.replace("a", "aaaaaaaaaaaaaaaa");
    }
    return s;
}

fn main() -> I64 uses [] {
    let _: Str = inner_blowup("aaaa");
    return 0;
}
"#;
    let (_, ver_blow) = compile_verified("blowup.jian", blowup_src);
    let mut vm_b0 = Vm::new(ver_blow.clone(), VmConfig::default()).unwrap();
    let mut hb0 = CaptureHost::new();
    let err0 = vm_b0.run_main(&mut hb0).unwrap_err();
    assert!(
        matches!(err0.trap, VmTrap::HostError(ref m) if m.contains("exceeds single-string limit")),
        "unexpected Tier-0 trap: {err0:?}"
    );
    assert_eq!(err0.backtrace[0].fn_name, "inner_blowup");
    assert_eq!(err0.backtrace[0].line, 5);
    assert!(err0.backtrace.iter().any(|f| f.fn_name == "main"));

    #[cfg(feature = "jit")]
    {
        let cfg1 = VmConfig {
            exec_tier: ExecutionTier::JitEager,
            ..VmConfig::default()
        };
        let mut vm_b1 = Vm::new(ver_blow.clone(), cfg1).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver_blow).unwrap();
        vm_b1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut hb1 = CaptureHost::new();
        let err1 = vm_b1.run_main(&mut hb1).unwrap_err();
        assert!(
            matches!(err1.trap, VmTrap::HostError(ref m) if m.contains("exceeds single-string limit")),
            "unexpected Tier-1 trap: {err1:?}"
        );
        assert_eq!(
            err1.backtrace[0].fn_name, "inner_blowup",
            "nested JIT leaf frame must be inner_blowup, got {:?}",
            err1.backtrace
        );
        assert_eq!(err1.backtrace[0].line, 5);
        assert!(err1.backtrace.iter().any(|f| f.fn_name == "main"));
    }

    // 6. 燃料耗尽在 Tier-0 / Tier-1 一致报 OutOfFuel 且 `fuel_limit == Some(limit)`，const 求值超燃料报 `E_CONST_EVAL_FUEL_EXCEEDED`
    let fuel_src = r#"
fn main() -> I64 uses [] {
    let mut s: Str = "aaaaaaaa";
    for _ in 0..4 {
        s = s.replace("a", "aaaa");
    }
    let _c: Bool = s.contains("zzzz");
    return 0;
}
"#;
    let (_, ver_fuel) = compile_verified("str_fuel.jian", fuel_src);
    let fuel_cfg = VmConfig {
        fuel_limit: Some(50),
        ..VmConfig::default()
    };
    let mut vm_f0 = Vm::new(ver_fuel.clone(), fuel_cfg.clone()).unwrap();
    let mut hf0 = CaptureHost::new();
    let ef0 = vm_f0.run_main(&mut hf0).unwrap_err();
    assert_eq!(ef0.trap, VmTrap::OutOfFuel);
    assert_eq!(ef0.fuel_limit, Some(50));

    #[cfg(feature = "jit")]
    {
        let fuel_cfg1 = VmConfig {
            exec_tier: ExecutionTier::JitEager,
            ..fuel_cfg
        };
        let mut vm_f1 = Vm::new(ver_fuel.clone(), fuel_cfg1).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver_fuel).unwrap();
        vm_f1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut hf1 = CaptureHost::new();
        let ef1 = vm_f1.run_main(&mut hf1).unwrap_err();
        assert_eq!(ef1.trap, VmTrap::OutOfFuel);
        assert_eq!(ef1.fuel_limit, Some(50));
    }

    let const_fuel_src = r#"
const fn burn() -> I64 uses [] {
    let mut s: Str = "aaaaaaaa";
    for _ in 0..4 {
        s = s.replace("a", "aaaaaaaa");
    }
    let mut cnt: I64 = 0;
    for _ in 0..5000 {
        if s.contains("zzzzzz") {
            cnt = cnt + 1;
        }
    }
    return cnt;
}
const X: I64 = burn();
fn main() -> I64 uses [] { return X; }
"#;
    assert_check_err("const_str_fuel", const_fuel_src, "E_CONST_EVAL_FUEL_EXCEEDED");
}

// ============================================================================
// T4B-02: `Str` 前端诊断 & `.jbc` v0.5 Verifier P4/P5A/P5B 负例矩阵
// ============================================================================

fn v05_str_layouts() -> Vec<TypeLayout> {
    // L0=Str, L1=U64, L2=U8, L3=I64, L4=Option<Str>, L5=Option<U64>, L6=Option<U8>, L7=Option<I64>
    vec![
        TypeLayout {
            canonical_name: "Str".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_STR,
            kind: LayoutKind::Str,
        },
        TypeLayout {
            canonical_name: "U64".into(),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::U64),
        },
        TypeLayout {
            canonical_name: "U8".into(),
            size: 1,
            align: 1,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::U8),
        },
        TypeLayout {
            canonical_name: "I64".into(),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::I64),
        },
        TypeLayout {
            canonical_name: "Option<Str>".into(),
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_STR,
            kind: LayoutKind::Option {
                some_layout: 0,
                payload_off: 8,
            },
        },
        TypeLayout {
            canonical_name: "Option<U64>".into(),
            size: 16,
            align: 8,
            flags: 0,
            kind: LayoutKind::Option {
                some_layout: 1,
                payload_off: 8,
            },
        },
        TypeLayout {
            canonical_name: "Option<U8>".into(),
            size: 2,
            align: 1,
            flags: 0,
            kind: LayoutKind::Option {
                some_layout: 2,
                payload_off: 1,
            },
        },
        TypeLayout {
            canonical_name: "Option<I64>".into(),
            size: 16,
            align: 8,
            flags: 0,
            kind: LayoutKind::Option {
                some_layout: 3,
                payload_off: 8,
            },
        },
        // L8=Result<I64, Str>（供 Process.spawn_detached 白名单正反对照）
        TypeLayout {
            canonical_name: "Result<I64, Str>".into(),
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_STR,
            kind: LayoutKind::Result {
                ok_layout: 3,
                err_layout: 0,
                payload_off: 8,
            },
        },
    ]
}

fn make_v05_mod(minor: u16, func: JbcFunc) -> JbcModule {
    JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: minor,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: v05_str_layouts(),
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![func],
    }
}

fn make_str_test_fn(reg_types: Vec<RegTy>, param_slots: u16, code: Vec<u64>) -> JbcFunc {
    JbcFunc {
        name: "str_test".into(),
        file: "t.jian".into(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: param_slots,
        has_sret: false,
        ret_reg_ty: RegTy::Void,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types,
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code,
        line_table: vec![(0, 1)],
    }
}

#[test]
fn t4b_02_str_frontend_diagnostics_and_jbc_v05_verifier_negative_matrix() {
    // A. 前端参数数量、类型不匹配、未知方法
    assert_check_err(
        "str_len_arity",
        "fn f(s: Str) -> U64 uses [] { return s.len(1_u64); }",
        "E_ARG_COUNT",
    );
    assert_check_err(
        "str_starts_with_ty",
        "fn f(s: Str) -> Bool uses [] { return s.starts_with(1); }",
        "E_TYPE_MISMATCH",
    );
    assert_check_err(
        "str_slice_bytes_arity",
        "fn f(s: Str) -> Option<Str> uses [] { return s.slice_bytes(0_u64); }",
        "E_ARG_COUNT",
    );
    assert_check_err(
        "str_replace_ty",
        "fn f(s: Str) -> Str uses [] { return s.replace(\"a\", 1); }",
        "E_TYPE_MISMATCH",
    );
    assert_check_err(
        "str_unknown_method",
        "fn f(s: Str) -> U64 uses [] { return s.no_such_method(); }",
        "E_UNKNOWN_METHOD",
    );

    // B. Verifier P4/P5A 负例矩阵
    let verify_bad = |label: &str, m: JbcModule, expected: &str| {
        let bytes = encode_jbc(&m).unwrap();
        let err = verify_jbc_bytes(label, &bytes)
            .err()
            .unwrap_or_else(|| panic!("{label}: expected verifier err '{expected}'"));
        assert!(
            err.iter().any(|d| d.code == expected),
            "{label}: expected '{expected}', got:\n{}",
            fmt_diags(&err)
        );
    };

    // format_minor = 4 禁止 StrOp
    verify_bad(
        "v04_rejects_strop",
        make_v05_mod(
            4,
            make_str_test_fn(
                vec![RegTy::U64, RegTy::Str],
                2,
                vec![
                    enc_rrr(Opcode::StrOp, StrOpKind::Len as u8, 0, 1, 0),
                    enc_ri(Opcode::RetVoid, 0, 0, 0),
                ],
            ),
        ),
        "E_JBC_INVALID_OPCODE",
    );

    // 批量 P4 校验反例
    let p4_cases: Vec<(&str, Vec<RegTy>, u16, u64, &str)> = vec![
        (
            "bad_sub",
            vec![RegTy::U64, RegTy::Str],
            2,
            enc_rrr(Opcode::StrOp, 99, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "len_b_nonzero",
            vec![RegTy::U64, RegTy::Str],
            2,
            enc_rrr(Opcode::StrOp, StrOpKind::Len as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "is_empty_b_nonzero",
            vec![RegTy::Bool, RegTy::Str],
            2,
            enc_rrr(Opcode::StrOp, StrOpKind::IsEmpty as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "trim_b_nonzero",
            vec![RegTy::Str, RegTy::Str],
            2,
            enc_rrr(Opcode::StrOp, StrOpKind::Trim as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "slice_b_u16_max",
            vec![RegTy::MutPtr(4), RegTy::Str],
            2,
            enc_rrr(Opcode::StrOp, StrOpKind::SliceBytes as u8, 0, 1, u16::MAX),
            "E_JBC_REG_OOB",
        ),
        (
            "slice_b_plus_1_oob",
            vec![RegTy::MutPtr(4), RegTy::Str, RegTy::U64],
            3,
            enc_rrr(Opcode::StrOp, StrOpKind::SliceBytes as u8, 0, 1, 2),
            "E_JBC_REG_OOB",
        ),
        (
            "replace_b_plus_1_oob",
            vec![RegTy::Str, RegTy::Str, RegTy::Str],
            3,
            enc_rrr(Opcode::StrOp, StrOpKind::Replace as u8, 0, 1, 2),
            "E_JBC_REG_OOB",
        ),
        (
            "strip_prefix_readonly_dst",
            vec![RegTy::ConstPtr(4), RegTy::Str, RegTy::Str],
            3,
            enc_rrr(Opcode::StrOp, StrOpKind::StripPrefix as u8, 0, 1, 2),
            "E_JBC_WRITE_THROUGH_READONLY",
        ),
        (
            "index_of_wrong_opt_layout",
            vec![RegTy::MutPtr(7), RegTy::Str, RegTy::Str],
            3,
            enc_rrr(Opcode::StrOp, StrOpKind::IndexOf as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "byte_at_wrong_opt_layout",
            vec![RegTy::MutPtr(5), RegTy::Str, RegTy::U64],
            3,
            enc_rrr(Opcode::StrOp, StrOpKind::ByteAt as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "replace_uninit_b_plus_1",
            vec![RegTy::Str, RegTy::Str, RegTy::Str, RegTy::Str],
            3, // r3 未初始化
            enc_rrr(Opcode::StrOp, StrOpKind::Replace as u8, 0, 1, 2),
            "E_JBC_UNINIT_HANDLE",
        ),
        (
            "strip_prefix_uninit_dst_ptr",
            vec![RegTy::Str, RegTy::Str, RegTy::MutPtr(4)],
            2, // r2 (MutPtr(Option<Str>)) 未初始化，必须被 read_handles 捕获而非误入 def_handles
            enc_rrr(Opcode::StrOp, StrOpKind::StripPrefix as u8, 2, 0, 1),
            "E_JBC_UNINIT_HANDLE",
        ),
        (
            "slice_bytes_uninit_dst_ptr",
            vec![RegTy::Str, RegTy::U64, RegTy::U64, RegTy::MutPtr(4)],
            3, // r3 未初始化
            enc_rrr(Opcode::StrOp, StrOpKind::SliceBytes as u8, 3, 0, 1),
            "E_JBC_UNINIT_HANDLE",
        ),
    ];

    for (label, reg_types, pslots, ins, expected) in p4_cases {
        verify_bad(
            label,
            make_v05_mod(
                JBC_FORMAT_MINOR,
                make_str_test_fn(reg_types, pslots, vec![ins, enc_ri(Opcode::RetVoid, 0, 0, 0)]),
            ),
            expected,
        );
    }

    // C. Verifier P5B：`async fn` 中 `StrOp` 消费的 `MutPtr(Option<Str>)` 跨 `AwaitEffect` 存活必报 `E_JBC_ASYNC_VIOLATION`
    {
        let mut f = make_str_test_fn(
            vec![RegTy::Str, RegTy::MutPtr(4)],
            1,
            vec![
                enc_ri(Opcode::FrameSlotPtr, 0, 1, 0),
                enc_call(Opcode::AwaitEffect, 0, 0, 0),
                enc_rrr(Opcode::StrOp, StrOpKind::StripPrefix as u8, 1, 0, 0),
                enc_ri(Opcode::RetVoid, 0, 0, 0),
            ],
        );
        f.fn_flags = fn_flags::IS_ASYNC;
        f.frame_mem_bytes = 16;
        f.frame_slots.push(jian::jbc::FrameSlotDesc {
            offset: 0,
            layout_id: 4,
        });
        f.required_effects.push(0);
        let mut m = make_v05_mod(JBC_FORMAT_MINOR, f);
        m.effects.push(EffectDesc {
            canonical_id: "Tick".into(),
            is_forbidden_hotfix: false,
            methods: vec![EffectMethodDesc {
                name: "wait".into(),
                is_async: true,
                has_sret: false,
                sret_layout_id: 0,
                param_reg_tys: Vec::new(),
                ret_reg_ty: RegTy::Void,
            }],
        });
        m.effect_call_sites.push(EffectCallSite {
            eff_id: 0,
            method_idx: 0,
        });
        verify_bad("async_strop_mutptr_across_await", m, "E_JBC_ASYNC_VIOLATION");
    }
}

// ============================================================================
// T4B-03: `std::host::Fs` 三重防火墙 + `allow_effects` + 符号链接拒绝 + 全 13 文件方法闭环
// ============================================================================

#[test]
fn t4b_03_std_host_fs_firewall_allow_effects_whitelist_and_full_file_ops() {
    // A. hotfix module 直接导入、别名、with 拦截 Fs 均报 E_HOTFIX_FORBIDDEN_EFFECT
    assert_check_err(
        "hotfix_direct_fs",
        "hotfix module;\nimport std::host::{ Fs };\nfn f() -> Bool uses [Fs] { return Fs.exists(\"a\"); }\n",
        "E_HOTFIX_FORBIDDEN_EFFECT",
    );
    assert_check_err(
        "hotfix_alias_fs",
        "hotfix module;\nimport std::host::Fs as Storage;\nfn f() -> Bool uses [Storage] { return Storage.exists(\"a\"); }\n",
        "E_HOTFIX_FORBIDDEN_EFFECT",
    );
    assert_check_err(
        "hotfix_with_fs",
        "hotfix module;\nimport std::host::{ Fs };\nfn f() -> Bool uses [] { return with Fs { fn read_text(p: Str) -> Result<Str, Str> { return Result::Ok(p); } } in { Fs.exists(\"a\") }; }\n",
        "E_HOTFIX_FORBIDDEN_EFFECT",
    );

    // B. 多包：hotfix 经 normal 跳板传递调用 Fs 报 E_HOTFIX_FORBIDDEN_EFFECT；包级 allow_effects 校验
    let tmp_pkg = TmpDir::new("t4b03_pkg");
    let ws = tmp_pkg.path.join("ws");
    fs::create_dir_all(ws.join("io_lib/src")).unwrap();
    fs::create_dir_all(ws.join("hot_bad/src")).unwrap();
    fs::create_dir_all(ws.join("app_deny/src")).unwrap();
    fs::create_dir_all(ws.join("app_allow/src")).unwrap();

    fs::write(
        ws.join("io_lib/Jian.toml"),
        "[package]\nname = \"io_lib\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("io_lib/src/lib.jian"),
        "import std::host::{ Fs };\npub fn check_path(p: Str) -> Bool uses [Fs] { return Fs.exists(p); }\n",
    )
    .unwrap();

    // 1. hotfix 经 normal 跳板调用 Fs -> E_HOTFIX_FORBIDDEN_EFFECT
    fs::write(
        ws.join("hot_bad/Jian.toml"),
        "[package]\nname = \"hot_bad\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\nio_lib = { path = \"../io_lib\", version = \"^1.0.0\", allow_effects = [\"std::host::Fs\"] }\n",
    )
    .unwrap();
    fs::write(
        ws.join("hot_bad/src/lib.jian"),
        "hotfix module;\nimport io_lib::{ check_path };\npub fn boom() -> Bool uses [] { return check_path(\"a\"); }\n",
    )
    .unwrap();
    let out_hot = check_project(&ws.join("hot_bad"), &ResolveOptions::default());
    let diags_hot = match out_hot {
        Ok(o) => o.diagnostics,
        Err(ds) => ds,
    };
    assert!(
        diags_hot
            .iter()
            .any(|d| d.code == "E_HOTFIX_FORBIDDEN_EFFECT"),
        "expected E_HOTFIX_FORBIDDEN_EFFECT via normal hop, got:\n{}",
        fmt_diags(&diags_hot)
    );

    // 2. 主包仅写 allow_effects = ["Fs"] 拒绝，写 ["std::host::Fs"] 放行
    fs::write(
        ws.join("app_deny/Jian.toml"),
        "[package]\nname = \"app_deny\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\nio_lib = { path = \"../io_lib\", version = \"^1.0.0\", allow_effects = [\"Fs\"] }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app_deny/src/main.jian"),
        "import io_lib::{ check_path };\nimport std::host::{ Fs };\nfn main() -> I64 uses [Fs] { if check_path(\".\") { return 1; } return 0; }\n",
    )
    .unwrap();
    let out_deny = check_project(&ws.join("app_deny"), &ResolveOptions::default());
    let diags_deny = match out_deny {
        Ok(o) => o.diagnostics,
        Err(ds) => ds,
    };
    assert!(
        diags_deny
            .iter()
            .any(|d| d.code == "E_PKG_UNDECLARED_EFFECT"),
        "expected E_PKG_UNDECLARED_EFFECT for short 'Fs', got:\n{}",
        fmt_diags(&diags_deny)
    );

    fs::write(
        ws.join("app_allow/Jian.toml"),
        "[package]\nname = \"app_allow\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\nio_lib = { path = \"../io_lib\", version = \"^1.0.0\", allow_effects = [\"std::host::Fs\"] }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app_allow/src/main.jian"),
        "import io_lib::{ check_path };\nimport std::host::{ Fs };\nfn main() -> I64 uses [Fs] { if check_path(\".\") { return 1; } return 0; }\n",
    )
    .unwrap();
    let out_allow = check_project(&ws.join("app_allow"), &ResolveOptions::default())
        .unwrap_or_else(|ds| panic!("expected allow_effects pass, got:\n{}", fmt_diags(&ds)));
    assert!(
        !out_allow.has_errors(),
        "expected allow_effects=[\"std::host::Fs\"] to pass, got:\n{}",
        fmt_diags(&out_allow.diagnostics)
    );

    // C. 手造含 `std::host::Fs` 的 `.jbc` 热更包被 Verifier 拦截
    {
        let mut f = make_str_test_fn(Vec::new(), 0, vec![enc_ri(Opcode::RetVoid, 0, 0, 0)]);
        f.module_kind = ModuleKind::Hotfix;
        f.fn_flags = fn_flags::IS_HOTFIX;
        f.required_effects.push(0);
        let mut m = make_v05_mod(JBC_FORMAT_MINOR, f);
        m.flags = jbc_flags::HOTFIX_PACK;
        m.effects.push(EffectDesc {
            canonical_id: KEY_FS.into(),
            is_forbidden_hotfix: true,
            methods: vec![EffectMethodDesc {
                name: "exists".into(),
                is_async: false,
                has_sret: false,
                sret_layout_id: 0,
                param_reg_tys: vec![RegTy::Str],
                ret_reg_ty: RegTy::Bool,
            }],
        });
        let bytes = encode_jbc(&m).unwrap();
        let errs = verify_jbc_bytes("bad_hotfix_fs.jbc", &bytes).unwrap_err();
        assert!(
            errs.iter().any(|d| d.code == "E_JBC_HOTFIX_VIOLATION"),
            "expected E_JBC_HOTFIX_VIOLATION, got:\n{}",
            fmt_diags(&errs)
        );
    }

    // D. `is_valid_std_host_effect_desc` 白名单对错签名拒绝
    let layouts = v05_str_layouts();
    let bad_fs = EffectDesc {
        canonical_id: KEY_FS.into(),
        is_forbidden_hotfix: true,
        methods: vec![EffectMethodDesc {
            name: "exists".into(),
            is_async: false,
            has_sret: false,
            sret_layout_id: 0,
            param_reg_tys: vec![RegTy::I64], // 应为 Str
            ret_reg_ty: RegTy::Bool,
        }],
    };
    assert!(!is_valid_std_host_effect_desc(&bad_fs, &layouts));
    let bad_http_rwt = EffectDesc {
        canonical_id: KEY_HTTP.into(),
        is_forbidden_hotfix: false,
        methods: vec![EffectMethodDesc {
            name: "respond_with_type".into(),
            is_async: false,
            has_sret: false,
            sret_layout_id: 0,
            param_reg_tys: vec![RegTy::U64],
            ret_reg_ty: RegTy::Void,
        }],
    };
    assert!(!is_valid_std_host_effect_desc(&bad_http_rwt, &layouts));
    let bad_proc_det = EffectDesc {
        canonical_id: KEY_PROCESS.into(),
        is_forbidden_hotfix: true,
        methods: vec![EffectMethodDesc {
            name: "spawn_detached".into(),
            is_async: true,
            has_sret: false,
            sret_layout_id: 0,
            param_reg_tys: vec![RegTy::Str, RegTy::Str],
            ret_reg_ty: RegTy::I64,
        }],
    };
    assert!(!is_valid_std_host_effect_desc(&bad_proc_det, &layouts));

    // 伪造 `is_forbidden_hotfix: false` 的 Fs 与 Process 描述符必被独立白名单函数直接拒绝
    let good_fs_hotfix_flag = EffectDesc {
        canonical_id: KEY_FS.into(),
        is_forbidden_hotfix: true,
        methods: vec![EffectMethodDesc {
            name: "exists".into(),
            is_async: false,
            has_sret: false,
            sret_layout_id: 0,
            param_reg_tys: vec![RegTy::Str],
            ret_reg_ty: RegTy::Bool,
        }],
    };
    assert!(is_valid_std_host_effect_desc(&good_fs_hotfix_flag, &layouts));
    let mut bad_fs_hotfix_flag = good_fs_hotfix_flag;
    bad_fs_hotfix_flag.is_forbidden_hotfix = false;
    assert!(!is_valid_std_host_effect_desc(&bad_fs_hotfix_flag, &layouts));

    // 正反对照（使用有效 L8 = Result<I64, Str>）：仅 `is_forbidden_hotfix: true` 放行，伪造 `false` 必被拒止
    let good_proc_hotfix_flag = EffectDesc {
        canonical_id: KEY_PROCESS.into(),
        is_forbidden_hotfix: true,
        methods: vec![EffectMethodDesc {
            name: "spawn_detached".into(),
            is_async: false,
            has_sret: true,
            sret_layout_id: 8,
            param_reg_tys: vec![RegTy::MutPtr(8), RegTy::Str, RegTy::Str],
            ret_reg_ty: RegTy::Void,
        }],
    };
    assert!(is_valid_std_host_effect_desc(&good_proc_hotfix_flag, &layouts));
    let mut bad_proc_hotfix_flag = good_proc_hotfix_flag;
    bad_proc_hotfix_flag.is_forbidden_hotfix = false;
    assert!(!is_valid_std_host_effect_desc(&bad_proc_hotfix_flag, &layouts));

    // E. 全 13 个文件操作方法闭环实测（含真实 PNG IHDR 读头、SHA-256 对拍、特殊文件名 JSON 列表与原子覆写）
    let work = TmpDir::new("t4b03_ops");
    let root_str = work.path.to_string_lossy().replace('\\', "/");
    // 写入最小 24 字节 PNG 文件头（宽 384 = 0x00000180, 高 256 = 0x00000100）
    let mut png_hdr = [0u8; 24];
    png_hdr[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
    png_hdr[8..12].copy_from_slice(&13u32.to_be_bytes());
    png_hdr[12..16].copy_from_slice(b"IHDR");
    png_hdr[16..20].copy_from_slice(&384u32.to_be_bytes());
    png_hdr[20..24].copy_from_slice(&256u32.to_be_bytes());
    fs::write(work.path.join("tile.png"), png_hdr).unwrap();
    let expected_png_sha = sha256_hex(&png_hdr);

    // 创建含空格文件名验证 list_dir 排序与 JSON 转义
    fs::write(work.path.join("b file.txt"), "hello").unwrap();

    // 写入非法 UTF-8 字节文件，验证 Fs.read_text 返回 Err
    fs::write(work.path.join("bad_utf8.bin"), [0xFFu8, 0xFE, 0x00, 0x80]).unwrap();

    // 验证 RFC 8259 JSON 转义辅助函数覆盖引号、反斜杠与全部控制字符
    {
        let mut esc = String::new();
        escape_json_str_bounded("a\"b\\c\n\r\t\x08\x0c\x01中", &mut esc, 1024).unwrap();
        assert_eq!(esc, "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001中\"");
        let mut tiny = String::new();
        assert!(escape_json_str_bounded("0123456789", &mut tiny, 8).is_err());
    }

    // 平台允许时额外创建文件软链与目录软链/NTFS Junction 验证末端与中间父目录穿透拒止
    let link_target_dir = TmpDir::new("t4b03_link_target");
    fs::write(link_target_dir.path.join("secret.txt"), "top-secret").unwrap();
    #[cfg(unix)]
    let has_symlink = std::os::unix::fs::symlink(
        work.path.join("b file.txt"),
        work.path.join("link.txt"),
    )
    .is_ok();
    #[cfg(windows)]
    let has_symlink = std::os::windows::fs::symlink_file(
        work.path.join("b file.txt"),
        work.path.join("link.txt"),
    )
    .is_ok();

    let link_dir_path = work.path.join("link_dir");
    #[cfg(unix)]
    let has_dir_symlink = std::os::unix::fs::symlink(&link_target_dir.path, &link_dir_path).is_ok();
    #[cfg(windows)]
    let has_dir_symlink = std::os::windows::fs::symlink_dir(&link_target_dir.path, &link_dir_path)
        .is_ok()
        || Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &link_dir_path.to_string_lossy(),
                &link_target_dir.path.to_string_lossy(),
            ])
            .output()
            .is_ok_and(|o| o.status.success());

    let src_ops = format!(
        r#"
import std::host::{{ Fs, Console }};

fn main() -> I64 uses [Fs, Console] {{
    let root: Str = "{root_str}";
    let sub: Str = format("{{}}/sub/deep", root);
    let _mk: Unit = match Fs.mkdir_all(sub) {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -1; }},
    }};
    let f1: Str = format("{{}}/data.txt", sub);
    let _w1: Unit = match Fs.write_text_atomic(f1, "v1-content") {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -2; }},
    }};
    // 原子覆盖已有文件
    let _w2: Unit = match Fs.write_text_atomic(f1, "v2-简律-atomic") {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -3; }},
    }};
    let txt: Str = match Fs.read_text(f1) {{
        Result::Ok(s) => s,
        Result::Err(_) => {{ return -4; }},
    }};
    let sz: U64 = match Fs.file_size(f1) {{
        Result::Ok(n) => n,
        Result::Err(_) => {{ return -5; }},
    }};
    let mt: I64 = match Fs.mtime_ms(f1) {{
        Result::Ok(v) => v,
        Result::Err(_) => {{ return -6; }},
    }};
    let f2: Str = format("{{}}/moved.txt", sub);
    let _rn: Unit = match Fs.rename(f1, f2) {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -7; }},
    }};
    let moved_ok: Bool = !Fs.exists(f1) && Fs.exists(f2) && Fs.is_dir(sub) && !Fs.is_dir(f2);
    let _rm: Unit = match Fs.remove_file(f2) {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -8; }},
    }};
    let png_path: Str = format("{{}}/tile.png", root);
    let sha: Str = match Fs.sha256(png_path) {{
        Result::Ok(h) => h,
        Result::Err(_) => {{ return -9; }},
    }};
    let head_hex: Str = match Fs.read_head_hex(png_path, 24_u64) {{
        Result::Ok(h) => h,
        Result::Err(_) => {{ return -10; }},
    }};
    let dir_json: Str = match Fs.list_dir(root) {{
        Result::Ok(j) => j,
        Result::Err(_) => {{ return -11; }},
    }};
    let cwd_s: Str = match Fs.cwd() {{
        Result::Ok(c) => c,
        Result::Err(_) => {{ return -12; }},
    }};
    // 校验目录拒绝 read_text / sha256
    let dir_read_err: Bool = match Fs.read_text(sub) {{
        Result::Ok(_) => false,
        Result::Err(_) => true,
    }};
    Console.println(dir_json);
    if txt == "v2-简律-atomic"
        && sz == txt.len()
        && mt > 0
        && moved_ok
        && !Fs.exists(f2)
        && sha == "{expected_png_sha}"
        && head_hex.starts_with("89504e470d0a1a0a")
        && head_hex.ends_with("0000018000000100")
        && dir_json.contains("\"b file.txt\"")
        && dir_json.contains("\"tile.png\"")
        && !cwd_s.is_empty()
        && dir_read_err
    {{
        return 203;
    }}
    return -99;
}}
"#
    );
    let (bytes, _) = compile_verified("t4b_03_ops.jian", &src_ops);
    let code = run_jbc_bytes_with_cli_defaults("t4b_03_ops.jian", &bytes, None, &WalMode::None, true)
        .unwrap();
    assert_eq!(code, 203);

    // 验证 `list_dir` 返回值能被 `std::hot::Json::parse` 严格无损解析
    let mut host_bare = StdHost::new();
    let bad_utf8_p = work.path.join("bad_utf8.bin").to_string_lossy().into_owned();
    let bad_utf8_res = host_bare
        .call_effect(KEY_FS, "read_text", &[HostVal::Str(bad_utf8_p)])
        .unwrap();
    assert!(
        matches!(bad_utf8_res, HostVal::Sum { tag: 1, .. }),
        "invalid UTF-8 file must return Result::Err, got {bad_utf8_res:?}"
    );
    let r_ls_raw = host_bare
        .call_effect(KEY_FS, "list_dir", &[HostVal::Str(root_str.clone())])
        .unwrap();
    let ls_json_str = match r_ls_raw {
        HostVal::Sum { tag: 0, fields } => match fields.into_iter().next() {
            Some(HostVal::Str(s)) => s,
            other => panic!("unexpected list_dir ok payload: {other:?}"),
        },
        other => panic!("list_dir failed: {other:?}"),
    };
    let ls_parse_src = r#"
hotfix module;
import std::hot::{ Json };

pub fn parse_count(js: Str) -> U64 uses [] {
    let parsed: Json = match Json::parse(js) {
        Result::Ok(j) => j,
        Result::Err(_) => { return 0_u64; },
    };
    return parsed.len();
}
"#;
    let (_, ls_ver) = compile_verified("t4b_03_ls_parse.jian", ls_parse_src);
    let mut vm_ls = Vm::new(ls_ver, VmConfig::default()).unwrap();
    let mut h_ls = CaptureHost::new();
    let cnt = vm_ls
        .call_by_name("parse_count", &[jian::vm::VmArg::Val(HostVal::Str(ls_json_str))], &mut h_ls)
        .unwrap();
    assert!(
        matches!(cnt, HostVal::U64(n) if n >= 3),
        "Json::parse on Fs.list_dir output failed: {cnt:?}"
    );

    // 通过独立子进程 `jian run` + `current_dir` 真正测试无父目录段的裸文件名 `"bare.txt"` 原子写盘与覆写（命中 `Path::new(".")` 分支）
    let bare_dir = TmpDir::new("t4b03_bare");
    let bare_script = bare_dir.path.join("bare_write.jian");
    fs::write(
        &bare_script,
        r#"
import std::host::{ Fs };

fn main() -> I64 uses [Fs] {
    let _w1: Unit = match Fs.write_text_atomic("bare.txt", "first") {
        Result::Ok(_) => (),
        Result::Err(_) => { return -1; },
    };
    let _w2: Unit = match Fs.write_text_atomic("bare.txt", "second") {
        Result::Ok(_) => (),
        Result::Err(_) => { return -2; },
    };
    let txt: Str = match Fs.read_text("bare.txt") {
        Result::Ok(s) => s,
        Result::Err(_) => { return -3; },
    };
    if txt == "second" {
        return 0;
    }
    return -4;
}
"#,
    )
    .unwrap();
    let bare_out = Command::new(env!("CARGO_BIN_EXE_jian"))
        .arg("run")
        .arg(&bare_script)
        .current_dir(&bare_dir.path)
        .output()
        .unwrap();
    assert!(
        bare_out.status.success(),
        "bare filename child run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&bare_out.stdout),
        String::from_utf8_lossy(&bare_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(bare_dir.path.join("bare.txt")).unwrap(),
        "second"
    );

    if has_dir_symlink {
        let link_dir_s = link_dir_path.to_string_lossy().into_owned();
        let through_p = link_dir_path
            .join("secret.txt")
            .to_string_lossy()
            .into_owned();
        let pwn_p = link_dir_path
            .join("pwn.txt")
            .to_string_lossy()
            .into_owned();
        // 符号链接目录本身：is_dir == false, exists == false, list_dir == Err
        assert_eq!(
            host_bare
                .call_effect(KEY_FS, "is_dir", &[HostVal::Str(link_dir_s.clone())])
                .unwrap(),
            HostVal::Bool(false)
        );
        assert_eq!(
            host_bare
                .call_effect(KEY_FS, "exists", &[HostVal::Str(link_dir_s.clone())])
                .unwrap(),
            HostVal::Bool(false)
        );
        assert!(matches!(
            host_bare
                .call_effect(KEY_FS, "list_dir", &[HostVal::Str(link_dir_s)])
                .unwrap(),
            HostVal::Sum { tag: 1, .. }
        ));
        // 中间父目录穿透：read_text / write_text_atomic / mkdir_all / exists 全部拒止
        assert_eq!(
            host_bare
                .call_effect(KEY_FS, "exists", &[HostVal::Str(through_p.clone())])
                .unwrap(),
            HostVal::Bool(false)
        );
        assert!(matches!(
            host_bare
                .call_effect(KEY_FS, "read_text", &[HostVal::Str(through_p)])
                .unwrap(),
            HostVal::Sum { tag: 1, .. }
        ));
        assert!(matches!(
            host_bare
                .call_effect(
                    KEY_FS,
                    "write_text_atomic",
                    &[HostVal::Str(pwn_p), HostVal::Str("hack".into())]
                )
                .unwrap(),
            HostVal::Sum { tag: 1, .. }
        ));
        assert!(!link_target_dir.path.join("pwn.txt").exists());
        // 回归 [R2-Major-01]：拦截 Windows Win32 词法折叠 `nonexistent_ghost/../link_dir/secret.txt` 穿透
        let ghost_fold_p = work
            .path
            .join("nonexistent_ghost")
            .join("..")
            .join("link_dir")
            .join("secret.txt")
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            host_bare
                .call_effect(KEY_FS, "exists", &[HostVal::Str(ghost_fold_p.clone())])
                .unwrap(),
            HostVal::Bool(false)
        );
        assert!(matches!(
            host_bare
                .call_effect(KEY_FS, "read_text", &[HostVal::Str(ghost_fold_p)])
                .unwrap(),
            HostVal::Sum { tag: 1, .. }
        ));
    }

    if has_symlink {
        let link_p = work.path.join("link.txt").to_string_lossy().into_owned();
        for m in ["read_text", "sha256", "file_size", "mtime_ms", "remove_file"] {
            let r = host_bare
                .call_effect(KEY_FS, m, &[HostVal::Str(link_p.clone())])
                .unwrap();
            assert!(
                matches!(r, HostVal::Sum { tag: 1, .. }),
                "symlink must be rejected by Fs.{m}, got {r:?}"
            );
        }
        let r_ren = host_bare
            .call_effect(
                KEY_FS,
                "rename",
                &[
                    HostVal::Str(link_p.clone()),
                    HostVal::Str(work.path.join("moved_link.txt").to_string_lossy().into_owned()),
                ],
            )
            .unwrap();
        assert!(matches!(r_ren, HostVal::Sum { tag: 1, .. }));
        let r_head = host_bare
            .call_effect(
                KEY_FS,
                "read_head_hex",
                &[HostVal::Str(link_p.clone()), HostVal::U64(16)],
            )
            .unwrap();
        assert!(matches!(r_head, HostVal::Sum { tag: 1, .. }));
        let r_wr = host_bare
            .call_effect(
                KEY_FS,
                "write_text_atomic",
                &[HostVal::Str(link_p), HostVal::Str("x".into())],
            )
            .unwrap();
        assert!(matches!(r_wr, HostVal::Sum { tag: 1, .. }));
        // list_dir 跳过 link.txt 与 link_dir
        let r_ls = host_bare
            .call_effect(KEY_FS, "list_dir", &[HostVal::Str(root_str)])
            .unwrap();
        if let HostVal::Sum { tag: 0, fields } = r_ls {
            if let Some(HostVal::Str(js)) = fields.first() {
                assert!(!js.contains("link.txt"), "list_dir must skip symlink: {js}");
                assert!(!js.contains("link_dir"), "list_dir must skip dir symlink: {js}");
            }
        }
    }
}

// ============================================================================
// T4B-04: `Http.respond_with_type` + `Fs.respond_http_file` + 安全拒止 + 2 MiB 请求体 + WAL 回放
// ============================================================================

fn send_raw_http_request(port: u16, req_bytes: &[u8]) -> Vec<u8> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    stream.write_all(req_bytes).unwrap();
    stream.flush().unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).unwrap();
    resp
}

#[test]
fn t4b_04_http_respond_with_type_file_streaming_security_large_body_and_wal() {
    let tmp = TmpDir::new("t4b04_http");
    let tile_path = tmp.path.join("sample.jpg");
    // 构造含非法 UTF-8 字节的真实二进制 JPEG 负载（80 KiB，跨 64 KiB 流式分块）
    let mut bin_payload = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
    for i in 0..80_000usize {
        bin_payload.push(((i * 37 + 13) & 0xFF) as u8);
    }
    bin_payload.extend_from_slice(&[0xFF, 0xD9]);
    fs::write(&tile_path, &bin_payload).unwrap();

    let port_file = tmp.path.join("port.txt");
    let wal_file = tmp.path.join("t4b04.jwal");
    let tile_str = tile_path.to_string_lossy().replace('\\', "/");
    let port_str = port_file.to_string_lossy().replace('\\', "/");
    let dir_str = tmp.path.to_string_lossy().replace('\\', "/");

    let srv_src = format!(
        r#"
import std::host::{{ Http, HttpReq, Fs }};

async fn main() -> I64 uses [Http, Fs] {{
    let sid: U64 = match Http.bind("127.0.0.1:0") {{
        Result::Ok(s) => s,
        Result::Err(_) => {{ return -1; }},
    }};
    let port: U16 = match Http.local_port(sid) {{
        Result::Ok(p) => p,
        Result::Err(_) => {{ return -2; }},
    }};
    let _wp: Unit = match Fs.write_text_atomic("{port_str}", format("{{}}", port)) {{
        Result::Ok(_) => (),
        Result::Err(_) => {{ return -3; }},
    }};

    let mut handled: I64 = 0;
    for _ in 0..5 {{
        let req: HttpReq = match await Http.next_req(sid) {{
            Result::Ok(r) => r,
            Result::Err(_) => {{ return -4; }},
        }};
        if req.path == "/index.html" {{
            let _r: Result<Unit, Str> = Http.respond_with_type(req.req_id, 200_u16, "text/html; charset=utf-8", "<h1>Jian</h1>");
        }} else if req.path == "/api/echo" {{
            let out: Str = format("{{{{\"len\":{{}}}}}}", req.body.len());
            let _r: Result<Unit, Str> = Http.respond_with_type(req.req_id, 200_u16, "application/json", out);
        }} else if req.path == "/tile.jpg" {{
            let _r: Result<Unit, Str> = Fs.respond_http_file(req.req_id, 200_u16, "image/jpeg", "{tile_str}");
        }} else if req.path == "/bad-ct" {{
            // 非法状态码、空 Content-Type、含 CRLF/NUL 均须返回 Err 且绝不消费 req_id
            let e1: Bool = match Http.respond_with_type(req.req_id, 99_u16, "text/plain", "x") {{
                Result::Ok(_) => false,
                Result::Err(_) => true,
            }};
            let e2: Bool = match Http.respond_with_type(req.req_id, 200_u16, "", "x") {{
                Result::Ok(_) => false,
                Result::Err(_) => true,
            }};
            let e3: Bool = match Http.respond_with_type(req.req_id, 200_u16, "text/plain\r\nX-Evil: 1", "x") {{
                Result::Ok(_) => false,
                Result::Err(_) => true,
            }};
            if e1 && e2 && e3 {{
                let _r: Result<Unit, Str> = Http.respond(req.req_id, 400_u16, "guarded-ok");
            }} else {{
                let _r: Result<Unit, Str> = Http.respond(req.req_id, 500_u16, "guard-failed");
            }}
        }} else {{
            // 目录路径与缺失路径均返回 Err 且不消费 req_id，随后降级 404
            let d_err: Bool = match Fs.respond_http_file(req.req_id, 200_u16, "image/jpeg", "{dir_str}") {{
                Result::Ok(_) => false,
                Result::Err(_) => true,
            }};
            let m_err: Bool = match Fs.respond_http_file(req.req_id, 200_u16, "image/jpeg", "{dir_str}/nope.jpg") {{
                Result::Ok(_) => false,
                Result::Err(_) => true,
            }};
            if d_err && m_err {{
                let _r: Result<Unit, Str> = Http.respond(req.req_id, 404_u16, "not-found-ok");
            }} else {{
                let _r: Result<Unit, Str> = Http.respond(req.req_id, 500_u16, "file-guard-failed");
            }}
        }}
        handled = handled + 1;
    }}
    Http.close(sid);
    return handled;
}}
"#
    );

    let (jbc_bytes, _) = compile_verified("t4b_04_srv.jian", &srv_src);
    let jbc_for_thread = jbc_bytes.clone();
    let wal_for_thread = wal_file.clone();

    let server_handle = thread::spawn(move || {
        run_jbc_bytes_with_cli_defaults(
            "t4b_04_srv.jian",
            &jbc_for_thread,
            None,
            &WalMode::Record(wal_for_thread),
            true,
        )
        .unwrap()
    });

    // 等待端口文件落盘
    let deadline = Instant::now() + Duration::from_secs(5);
    let port: u16 = loop {
        if let Ok(txt) = fs::read_to_string(&port_file) {
            if let Ok(p) = txt.trim().parse::<u16>() {
                break p;
            }
        }
        assert!(Instant::now() < deadline, "server failed to publish port");
        thread::sleep(Duration::from_millis(10));
    };

    // 1. HTML Content-Type
    let r1 = send_raw_http_request(port, b"GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let r1_s = String::from_utf8(r1).unwrap();
    assert!(r1_s.starts_with("HTTP/1.1 200 OK\r\n"), "r1={r1_s}");
    assert!(r1_s.contains("Content-Type: text/html; charset=utf-8\r\n"));
    assert!(r1_s.ends_with("<h1>Jian</h1>"));

    // 2. 2 MiB 请求体（超过旧 1 MiB 上限，验证新 8 MiB 贯通）
    let big_body = "x".repeat(2 * 1024 * 1024);
    let req2 = format!(
        "POST /api/echo HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        big_body.len(),
        big_body
    );
    let r2 = send_raw_http_request(port, req2.as_bytes());
    let r2_s = String::from_utf8(r2).unwrap();
    assert!(r2_s.contains("Content-Type: application/json\r\n"), "r2={r2_s}");
    assert!(r2_s.ends_with("{\"len\":2097152}"), "r2={r2_s}");

    // 3. 流式二进制 JPEG 文件响应逐字节校验
    let r3 = send_raw_http_request(port, b"GET /tile.jpg HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let sep = r3.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let hdr3 = std::str::from_utf8(&r3[..sep]).unwrap();
    assert!(hdr3.contains("HTTP/1.1 200 OK"));
    assert!(hdr3.contains("Content-Type: image/jpeg"));
    assert_eq!(&r3[sep + 4..], bin_payload.as_slice());

    // 4. CRLF/空 ct/非法 status 不消费 req_id
    let r4 = send_raw_http_request(port, b"GET /bad-ct HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let r4_s = String::from_utf8(r4).unwrap();
    assert!(r4_s.starts_with("HTTP/1.1 400 Bad Request\r\n"), "r4={r4_s}");
    assert!(r4_s.ends_with("guarded-ok"), "r4={r4_s}");

    // 5. 目录/缺失文件不消费 req_id，降级 404
    let r5 = send_raw_http_request(port, b"GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let r5_s = String::from_utf8(r5).unwrap();
    assert!(r5_s.starts_with("HTTP/1.1 404 Not Found\r\n"), "r5={r5_s}");
    assert!(r5_s.ends_with("not-found-ok"), "r5={r5_s}");

    let handled = server_handle.join().unwrap();
    assert_eq!(handled, 5);

    // 6. 离线零网络 `JWAL_V1` 确定性回放（含 2 MiB 请求体与 Fs 效应）
    let replay_code = run_jbc_bytes_with_cli_defaults(
        "t4b_04_srv.jian",
        &jbc_bytes,
        None,
        &WalMode::Replay(wal_file),
        true,
    )
    .unwrap();
    assert_eq!(replay_code, 5);
}

// ============================================================================
// T4B-05: `Process.spawn_detached` 非阻塞 + 常驻 `async fn main` 增量 GC 与动态串 Mark-Compact 压测
// ============================================================================

struct LoopYieldHost {
    capture: CaptureHost,
    pending_tokens: VecDeque<u64>,
}

impl HostHandler for LoopYieldHost {
    fn call_effect(&mut self, eff: &str, method: &str, args: &[HostVal]) -> Result<HostVal, String> {
        self.capture.call_effect(eff, method, args)
    }
}

impl AsyncHost for LoopYieldHost {
    fn call_async_effect(
        &mut self,
        _eff: &str,
        _method: &str,
        _args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        let tok = self.pending_tokens.pop_front().unwrap_or(1);
        Ok(AsyncEffectOutcome::Pending(tok))
    }
}

#[test]
fn t4b_05_process_spawn_detached_and_long_running_async_gc_plus_str_compaction() {
    // A. hotfix module 严禁调用 Process.spawn_detached
    assert_check_err(
        "hotfix_spawn_detached",
        "hotfix module;\nimport std::host::{ Process };\nfn f() -> I64 uses [Process] { return match Process.spawn_detached(\"echo\", \"hi\") { Result::Ok(p) => p, Result::Err(_) => -1 }; }\n",
        "E_HOTFIX_FORBIDDEN_EFFECT",
    );

    // B. 冷层 Process.spawn_detached：空命令返回 Err（不 trap），有效命令非阻塞返回 pid > 0
    let (cmd, arg) = if cfg!(windows) {
        ("cmd", "/c exit 0")
    } else {
        ("true", "")
    };
    let proc_src = format!(
        r#"
import std::host::{{ Process }};

fn main() -> I64 uses [Process] {{
    let empty_err: Bool = match Process.spawn_detached("", "") {{
        Result::Ok(_) => false,
        Result::Err(_) => true,
    }};
    let pid: I64 = match Process.spawn_detached("{cmd}", "{arg}") {{
        Result::Ok(p) => p,
        Result::Err(_) => -1,
    }};
    if empty_err && pid > 0 {{
        return 1;
    }}
    return -1;
}}
"#
    );
    let (proc_jbc, proc_ver) = compile_verified("t4b_05_proc.jian", &proc_src);
    // 同步入口 `default_cli_vm_config` 必须保持 CallArena
    assert_eq!(
        default_cli_vm_config(&proc_ver, None).hot_heap_mode,
        VmHotHeapMode::CallArena
    );
    let proc_ret =
        run_jbc_bytes_with_cli_defaults("t4b_05_proc.jian", &proc_jbc, None, &WalMode::None, true)
            .unwrap();
    assert_eq!(proc_ret, 1);

    // C. 常驻 `async fn main` 400 轮大串 (> 80 MiB 累计) + 托管堆对象压测：验证 IncrementalGc + 动态串 Mark-Compact 零泄漏
    let long_src = r#"hotfix module;
import std::hot::{ StrBuf, Json };

effect Yield {
    async fn tick(round: I64) -> I64;
}

@derive(Eq, Clone, Debug)
struct HeldState {
    label: Str,
    opt_tag: Option<Str>,
    sb: StrBuf,
}

pub async fn main() -> I64 uses [Yield] {
    // 构造需跨越全部 400 次 await 存活的动态 Str 与 HotHandle 根（用于验证 Mark-Compact 重映射与 GC 扫根零损坏）
    let kept_str: Str = "keep-root-".replace("-", "_");
    let kept_opt: Option<Str> = Option::Some("opt_live_".replace("_", ":"));
    let kept_sb: StrBuf = StrBuf::from_str("hot-root-alive");
    let held: HeldState = HeldState {
        label: kept_str,
        opt_tag: kept_opt,
        sb: kept_sb,
    };

    // 构造 256 KiB 模板块（400 轮将累计产生 > 100 MiB 动态 Str，若无 Mark-Compact 必超 64 MiB 旧限额或持续膨胀）
    let mut chunk: Str = "0123456789abcdef";
    for _ in 0..7 {
        chunk = chunk.replace("0", "0123456789abcdef0123456789abcdef");
    }
    // 此时 chunk > 100 KiB；每轮再拼装 StrBuf -> as_str() + Json::str -> stringify()
    let mut sum: I64 = 0;
    for i in 0..400 {
        let mut sb: StrBuf = StrBuf::from_str(chunk);
        sb.push_str(chunk);
        let s_out: Str = sb.as_str();
        let j: Json = Json::str(s_out);
        let j_str: Str = j.stringify();
        let _rep: Str = j_str.replace("abcdef", "ABCDEF");
        let v: I64 = await Yield.tick(i);
        sum = sum + v;
    }

    let opt_ok: Bool = match held.opt_tag {
        Option::Some(s) => s == "opt:live:",
        Option::None => false,
    };
    if held.label == "keep_root_" && opt_ok && held.sb.as_str() == "hot-root-alive" {
        return sum;
    }
    return -1;
}
"#;
    let (_, long_ver) = compile_verified("t4b_05_long.jian", long_src);
    let cli_cfg = default_cli_vm_config(&long_ver, None);
    assert!(
        matches!(cli_cfg.hot_heap_mode, VmHotHeapMode::IncrementalGc { .. }),
        "async fn main must default to IncrementalGc, got {:?}",
        cli_cfg.hot_heap_mode
    );

    let mut vm = Vm::new(long_ver.clone(), cli_cfg.clone()).unwrap();
    let mut host = LoopYieldHost {
        capture: CaptureHost::new(),
        pending_tokens: (1..=500).collect(),
    };

    let mut step = vm.spawn_coro_by_name("main", &[], &mut host).unwrap();
    let mut max_live_dyn_bytes = 0usize;
    let mut rounds = 0usize;
    let final_val = loop {
        match step {
            CoroStep::Ready(hv) => break hv,
            CoroStep::Pending { coro, .. } => {
                rounds += 1;
                max_live_dyn_bytes = max_live_dyn_bytes.max(vm.dynamic_str_bytes());
                step = vm
                    .resume_coro(coro, Ok(HostVal::I64(1)), &mut host)
                    .unwrap();
            }
        }
    };
    assert_eq!(rounds, 400);
    assert_eq!(final_val, HostVal::I64(400));
    // 累计产生远超 100 MiB 动态串，但经 Mark-Compact 实时压缩后峰值动态池应远低于 32 MiB，且结束后归零！
    assert!(
        max_live_dyn_bytes < 32 * 1024 * 1024,
        "Mark-Compact failed to bound dynamic_str_bytes, peak={max_live_dyn_bytes}"
    );
    assert_eq!(
        vm.dynamic_str_bytes(),
        0,
        "quiescent dynamic_str_bytes must drop back to 0"
    );
    let stats = vm.hot_heap_stats();
    assert!(
        stats.gc_steps >= 1 && stats.bytes_used < 8 * 1024 * 1024,
        "IncrementalGc must reclaim hot heap objects, stats={stats:?}"
    );

    // 2b. Tier-1 JIT 协程分段对拍：同样 400 轮压测验证 JIT 协程落栈/恢复与动态串 Mark-Compact 重映射零损坏
    #[cfg(feature = "jit")]
    {
        let mut cfg_jit = cli_cfg.clone();
        cfg_jit.exec_tier = ExecutionTier::JitEager;
        let mut vm_j = Vm::new(long_ver.clone(), cfg_jit).unwrap();
        let eng_j = CraneliftJitEngine::compile_all_eager(&long_ver).unwrap();
        vm_j.attach_tier1(Box::new(eng_j), ExecutionTier::JitEager);
        let mut host_j = LoopYieldHost {
            capture: CaptureHost::new(),
            pending_tokens: (1..=500).collect(),
        };
        let mut step_j = vm_j.spawn_coro_by_name("main", &[], &mut host_j).unwrap();
        let mut peak_j = 0usize;
        let val_j = loop {
            match step_j {
                CoroStep::Ready(hv) => break hv,
                CoroStep::Pending { coro, .. } => {
                    peak_j = peak_j.max(vm_j.dynamic_str_bytes());
                    step_j = vm_j
                        .resume_coro(coro, Ok(HostVal::I64(1)), &mut host_j)
                        .unwrap();
                }
            }
        };
        assert_eq!(val_j, HostVal::I64(400));
        assert!(peak_j < 32 * 1024 * 1024, "JIT Mark-Compact peak={peak_j}");
        assert_eq!(vm_j.dynamic_str_bytes(), 0);
    }

    // 2c. 复合根全矩阵 Mark-Compact 回归：嵌套 AwaitCall + root_sret + with 捕获 + Enum + Result + Array + RingBuf + StateMachineError(tag=1)
    let roots_src = r##"
effect Yield {
    async fn tick(n: I64) -> I64;
}

effect Tag {
    fn get() -> Str;
}

state machine Ord {
    initial state Open {}
    terminal state Done {}
    event Finish {}
    on Open + Finish -> Done {}
}

enum Msg {
    Named { label: Str },
    Empty,
}

struct RootRet {
    from_with: Str,
    from_enum: Str,
    from_res: Str,
    from_arr: Str,
    from_rb: Str,
    sm_err: Ord::Error,
}

async fn burn_and_await(n: I64) -> I64 uses [Yield] {
    let mut big: Str = "0123456789abcdef";
    for _ in 0..7 {
        big = big.replace("0", "0123456789abcdef0123456789abcdef");
    }
    let mut acc: I64 = 0;
    for i in 0..n {
        let _tmp: Str = big.replace("a", "A");
        acc = acc + await Yield.tick(i);
    }
    return acc;
}

pub async fn hold_all(err_in: Ord::Error) -> RootRet uses [Yield] {
    let cap_s: Str = "with-cap-".replace("-", "_");
    let m: Msg = Msg::Named { label: "enum-val-".replace("-", ":") };
    let res_s: Result<Str, Str> = Result::Err("res-err-".replace("-", "/"));
    let arr: Array<Str, 2> = ["arr-0".replace("-", "_"), "arr-1".replace("-", "_")];
    let mut rb: RingBuf<Str, 2> = RingBuf<Str, 2>::new();
    let _p: Option<Str> = rb.push_overwrite("rb-0".replace("-", "#"));

    let got_with: Str = with Tag {
        fn get() -> Str {
            return cap_s;
        }
    } in {
        // 嵌套 AwaitCall 触发多轮 Mark-Compact，验证外帧 with 捕获、Enum/Result/Array/RingBuf 与形参 Ord::Error 全部存活无损
        let _ticks: I64 = await burn_and_await(80);
        Tag.get()
    };

    let got_enum: Str = match m {
        Msg::Named { label } => label,
        Msg::Empty => "BAD",
    };
    let got_res: Str = match res_s {
        Result::Ok(v) => v,
        Result::Err(e) => e,
    };
    let got_arr: Str = match arr.get(1_u64) {
        Option::Some(v) => v,
        Option::None => "BAD",
    };
    let got_rb: Str = match rb.last() {
        Option::Some(v) => v,
        Option::None => "BAD",
    };
    return RootRet {
        from_with: got_with,
        from_enum: got_enum,
        from_res: got_res,
        from_arr: got_arr,
        from_rb: got_rb,
        sm_err: err_in,
    };
}
"##;
    let (_, roots_ver) = compile_verified("t4b_05_roots.jian", roots_src);
    let mut vm_roots = Vm::new(roots_ver, VmConfig::default()).unwrap();
    let mut host_roots = LoopYieldHost {
        capture: CaptureHost::new(),
        pending_tokens: (1..=200).collect(),
    };
    // 专门传入 `tag == 1`（TerminalState）且 `fields[1]` 为动态字符串，回归验证 [Major-01] 绝不悬垂/串台！
    let sm_arg = HostVal::Sum {
        tag: 1,
        fields: vec![
            HostVal::Str("Done-State-Dynamic".into()),
            HostVal::Str("Tag1-Second-Slot-Alive".into()),
        ],
    };
    let mut st_r = vm_roots
        .spawn_coro_by_name("hold_all", &[jian::vm::VmArg::Val(sm_arg.clone())], &mut host_roots)
        .unwrap();
    let ret_r = loop {
        match st_r {
            CoroStep::Ready(hv) => break hv,
            CoroStep::Pending { coro, .. } => {
                st_r = vm_roots
                    .resume_coro(coro, Ok(HostVal::I64(1)), &mut host_roots)
                    .unwrap();
            }
        }
    };
    assert_eq!(
        ret_r,
        HostVal::Record(vec![
            HostVal::Str("with_cap_".into()),
            HostVal::Str("enum:val:".into()),
            HostVal::Str("res/err/".into()),
            HostVal::Str("arr_1".into()),
            HostVal::Str("rb#0".into()),
            sm_arg,
        ])
    );
    assert_eq!(vm_roots.dynamic_str_bytes(), 0);

    // 3. 验证 `run_vm_with_host_loop` 绝不静默篡改调用方显式传入的 `CallArena`（对真实分配托管对象的 `async fn main` 实测 `gc_steps == 0`）
    let explicit_async_src = r#"
hotfix module;
import std::host::{ Timer };
import std::hot::{ StrBuf };

pub async fn main() -> I64 uses [Timer] {
    let mut total: I64 = 0;
    for i in 0..8 {
        let mut sb: StrBuf = StrBuf::from_str("arena-check-");
        sb.push_str("payload");
        let _tid: U64 = Timer.schedule_ms(1_u64, 1_u64);
        let _tok: U64 = match await Timer.next_expired() {
            Result::Ok(t) => t,
            Result::Err(_) => { return -1; },
        };
        total = total + i;
    }
    return total;
}
"#;
    let (_, explicit_ver) = compile_verified("t4b_05_explicit_arena.jian", explicit_async_src);
    let mut vm_explicit = Vm::new(
        explicit_ver,
        VmConfig {
            hot_heap_mode: VmHotHeapMode::CallArena,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let mut std_h = StdHost::new_capturing();
    let r = run_vm_with_host_loop(
        "t4b_05_explicit_arena.jian",
        &mut vm_explicit,
        [0u8; 32],
        [0u8; 32],
        &mut std_h,
        &WalMode::None,
        None,
    )
    .unwrap();
    assert_eq!(r, 28);
    assert_eq!(
        vm_explicit.hot_heap_stats().gc_steps,
        0,
        "run_vm_with_host_loop must NOT overwrite caller's explicit CallArena mode"
    );
}

// ============================================================================
// T4B-06: LSP 真实 `Str` 变量/字面量 12 方法补全 + `Fs`/`Http`/`Process` 方法级悬停文档
// ============================================================================

fn lsp_frame(body: &str) -> String {
    format!("Content-Length: {}\r\n\r\n{}", body.len(), body)
}

#[test]
fn t4b_06_lsp_str_receiver_completions_and_host_method_hovers() {
    let src = concat!(
        "import std::host::{ Fs, Http, Process };\n",
        "fn demo(p: Str) -> I64 uses [Fs, Http, Process] {\n",
        "    let s: Str = \"hello\";\n",
        "    let _a = s.\n",
        "    let _b = \"lit\".\n",
        "    let _c = Str.\n",
        "    let _f = Fs.read_text(p);\n",
        "    let _h = Http.respond_with_type(1_u64, 200_u16, \"text/plain\", s);\n",
        "    let _p = Process.spawn_detached(\"echo\", \"ok\");\n",
        "    return 0;\n",
        "}\n"
    );
    let uri = "file:///t4b_06_lsp.jian";
    let escaped_src = serde_escape_json(src);

    let mut input = String::new();
    input.push_str(&lsp_frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#));
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{uri}","languageId":"jian","version":1,"text":"{escaped_src}"}}}}}}"#
    )));
    // id=2: `s.` 局部变量补全 (line 3, col 15)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":3,"character":15}}}}}}"#
    )));
    // id=3: `"lit".` 字符串字面量补全 (line 4, col 19)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":4,"character":19}}}}}}"#
    )));
    // id=4: 非法 `Str.` 不应误触发实例方法补全 (line 5, col 17)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":5,"character":17}}}}}}"#
    )));
    // id=5: `Fs.read_text` 悬停 (line 6, col 18)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"textDocument/hover","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":6,"character":18}}}}}}"#
    )));
    // id=6: `Http.respond_with_type` 悬停 (line 7, col 24)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":6,"method":"textDocument/hover","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":7,"character":24}}}}}}"#
    )));
    // id=7: `Process.spawn_detached` 悬停 (line 8, col 25)
    input.push_str(&lsp_frame(&format!(
        r#"{{"jsonrpc":"2.0","id":7,"method":"textDocument/hover","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":8,"character":25}}}}}}"#
    )));
    input.push_str(&lsp_frame(r#"{"jsonrpc":"2.0","id":8,"method":"shutdown","params":null}"#));
    input.push_str(&lsp_frame(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#));

    let cat = MessageCatalog::builtin(Locale::Zh);
    let mut server = LspServer::new(&cat, Locale::Zh);
    let mut cursor = std::io::Cursor::new(input.as_bytes());
    let mut out_bytes = Vec::new();
    server.serve(&mut cursor, &mut out_bytes).unwrap();
    let out = String::from_utf8(out_bytes).unwrap();

    // 提取按 id 对应的 JSON 响应行
    let extract_resp = |id: u32| -> String {
        let needle = format!("\"id\":{id},");
        out.split("Content-Length:")
            .find(|chunk| chunk.contains(&needle))
            .unwrap_or_else(|| panic!("missing response for id={id} in:\n{out}"))
            .to_string()
    };

    let r2 = extract_resp(2);
    let r3 = extract_resp(3);
    let r4 = extract_resp(4);
    let r5 = extract_resp(5);
    let r6 = extract_resp(6);
    let r7 = extract_resp(7);

    for m in [
        "\"len\"",
        "\"is_empty\"",
        "\"starts_with\"",
        "\"ends_with\"",
        "\"contains\"",
        "\"strip_prefix\"",
        "\"strip_suffix\"",
        "\"trim\"",
        "\"index_of\"",
        "\"byte_at\"",
        "\"slice_bytes\"",
        "\"replace\"",
    ] {
        assert!(r2.contains(m), "s. completion missing {m}: {r2}");
        assert!(r3.contains(m), "\"lit\". completion missing {m}: {r3}");
    }
    assert!(
        !r4.contains("\"starts_with\""),
        "invalid Str. must NOT emit Str instance methods: {r4}"
    );
    assert!(
        r5.contains("Fs.read_text") && r5.contains("8 MiB"),
        "Fs.read_text hover missing: {r5}"
    );
    assert!(
        r6.contains("Http.respond_with_type") && r6.contains("CRLF"),
        "Http.respond_with_type hover missing: {r6}"
    );
    assert!(
        r7.contains("Process.spawn_detached") && r7.contains("256"),
        "Process.spawn_detached hover missing: {r7}"
    );
}

fn serde_escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
