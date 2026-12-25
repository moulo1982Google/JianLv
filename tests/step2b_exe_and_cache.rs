//! Step 2B Phase D 测试矩阵（T4-01 ~ T4-10）：
//! 单文件可执行体 `JIAN_EXE_V1` 打包/校验/防自覆写/防双尾标、全依赖 `.jbc` 全局缓存、以及 v0.1 `.jbc` 固定二进制向量向下兼容。

use jian::cache::{cache_entry_path, compute_single_file_cache_key};
use jian::exe_builder::build_single_file_exe;
use jian::exe_pack::{
    parse_embedded_jbc_from_slice, strip_verified_trailer_len, EXE_TRAILER_LEN, EXE_TRAILER_MAGIC,
};
use jian::jbc::{
    decode_jbc, enc_call, enc_ri, enc_rrr, jbc_flags, Opcode, JBC_FORMAT_MAJOR, JBC_HEADER_LEN,
    JBC_MAGIC,
};
use jian::jbc_verify::verify_jbc_bytes;
use jian::layout::compute_cold_table_hash;
use jian::pkg::{self, ResolveOptions};
use jian::sha256::sha256_bytes;
use jian::vm::{HostHandler, HostVal, Vm, VmConfig};
use jian::{
    compile_project_to_jbc_with_cache_dir, compile_to_jbc, compile_to_jbc_with_cache_dir,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_step2b_t4_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn jian_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_jian"))
}

fn exe_name(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.exe")
    } else {
        stem.to_string()
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct DummyHost {
    printed: Vec<String>,
}
impl HostHandler for DummyHost {
    fn call_effect(
        &mut self,
        eff: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        if eff == "Console" && method == "println" {
            if let Some(HostVal::Str(s)) = args.first() {
                self.printed.push(s.clone());
            }
        }
        Ok(HostVal::I64(0))
    }
}

#[test]
fn t4_01_build_exe_hello_runs_without_path_or_rustc() {
    let tmp = fresh_tmp_dir("t4_01");
    let out_exe = tmp.join(exe_name("hello_app"));
    let cache_dir = tmp.join("cache");
    let hello_src = workspace_root().join("examples").join("hello.jian");

    // 缺少 --exe 或 -o 时应以退出码 2 报错
    let missing_flag = Command::new(jian_bin())
        .arg("build")
        .arg(&hello_src)
        .arg("--lang")
        .arg("en")
        .output()
        .expect("run jian build without --exe");
    assert_eq!(missing_flag.status.code(), Some(2));
    let miss_stderr = String::from_utf8_lossy(&missing_flag.stderr);
    assert!(
        miss_stderr.contains("--exe"),
        "expected missing --exe hint, got: {miss_stderr}"
    );

    // 打包 hello.jian 为单文件可执行体（清空 PATH 确保零 rustc/链接器依赖）
    let build_out = Command::new(jian_bin())
        .env("PATH", "")
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&hello_src)
        .arg("-o")
        .arg(&out_exe)
        .output()
        .expect("run jian build --exe");
    assert!(
        build_out.status.success(),
        "build --exe failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );
    assert!(out_exe.is_file());

    // 清空 PATH 独立运行单文件可执行体
    let run_out = Command::new(&out_exe)
        .env("PATH", "")
        .output()
        .expect("run standalone hello_app");
    assert_eq!(
        run_out.status.code(),
        Some(0),
        "standalone exe failed: stderr={}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        stdout.contains("Hello, World from Jian"),
        "unexpected stdout: {stdout}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_02_build_exe_cold_hot_desk_and_async_main() {
    let tmp = fresh_tmp_dir("t4_02");
    let cache_dir = tmp.join("cache");

    // 1. 多包工程 examples/cold_hot_desk 打包为单文件可执行体并独立运行
    let desk_dir = workspace_root().join("examples").join("cold_hot_desk");
    let desk_exe = tmp.join(exe_name("desk_app"));
    let b1 = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&desk_dir)
        .arg("-o")
        .arg(&desk_exe)
        .output()
        .expect("build cold_hot_desk exe");
    assert!(
        b1.status.success(),
        "desk build failed: {}",
        String::from_utf8_lossy(&b1.stderr)
    );
    let r1 = Command::new(&desk_exe)
        .env("PATH", "")
        .output()
        .expect("run desk_app");
    assert_eq!(
        r1.status.code(),
        Some(0),
        "desk_app stderr: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    // 2. 异步 main（std::host::Timer + Console）打包为单文件可执行体并独立运行
    let async_src_path = tmp.join("async_app.jian");
    fs::write(
        &async_src_path,
        r#"import std::host::Timer;

async fn main() -> I64 uses [Console, Timer] {
    let tid: U64 = Timer.schedule_ms(1_u64, 77_u64);
    let res: Result<U64, Str> = await Timer.next_expired();
    match res {
        Result::Ok(tag) => {
            if tid > 0_u64 && tag == 77_u64 {
                let _: I64 = Console.println("ASYNC_EXE_OK");
                return 0;
            }
            return 2;
        }
        Result::Err(_) => {
            return 1;
        }
    }
}
"#,
    )
    .expect("write async_app.jian");
    let async_exe = tmp.join(exe_name("async_app"));
    let b2 = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&async_src_path)
        .arg("-o")
        .arg(&async_exe)
        .output()
        .expect("build async_app exe");
    assert!(
        b2.status.success(),
        "async_app build failed: {}",
        String::from_utf8_lossy(&b2.stderr)
    );
    let r2 = Command::new(&async_exe)
        .env("PATH", "")
        .output()
        .expect("run async_app");
    assert_eq!(
        r2.status.code(),
        Some(0),
        "async_app failed: stderr={}",
        String::from_utf8_lossy(&r2.stderr)
    );
    assert!(
        String::from_utf8_lossy(&r2.stdout).contains("ASYNC_EXE_OK"),
        "unexpected async stdout: {}",
        String::from_utf8_lossy(&r2.stdout)
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_03_build_exe_rejects_lib_custom_effect_self_overwrite_and_trap_exit_101() {
    let tmp = fresh_tmp_dir("t4_03");
    let cache_dir = tmp.join("cache");

    // 1. 无 main 库拒载（E_NO_MAIN）
    let lib_src = tmp.join("only_lib.jian");
    fs::write(
        &lib_src,
        "pub fn add(a: I64, b: I64) -> I64 uses [] { return a + b; }\n",
    )
    .expect("write only_lib.jian");
    let lib_out = tmp.join(exe_name("only_lib"));
    let r_lib = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&lib_src)
        .arg("-o")
        .arg(&lib_out)
        .output()
        .expect("build lib");
    assert!(!r_lib.status.success());
    assert!(
        String::from_utf8_lossy(&r_lib.stderr).contains("E_NO_MAIN"),
        "expected E_NO_MAIN, got: {}",
        String::from_utf8_lossy(&r_lib.stderr)
    );

    // 2. 含非白名单自定义效应的 main 拒载（E_UNSUPPORTED_MAIN_EFFECT）
    let custom_eff_src = tmp.join("custom_eff.jian");
    fs::write(
        &custom_eff_src,
        r#"effect SecretVault {
    fn open() -> I64;
}
fn main() -> I64 uses [SecretVault] {
    return SecretVault.open();
}
"#,
    )
    .expect("write custom_eff.jian");
    let custom_out = tmp.join(exe_name("custom_eff"));
    let r_eff = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&custom_eff_src)
        .arg("-o")
        .arg(&custom_out)
        .output()
        .expect("build custom_eff");
    assert!(!r_eff.status.success());
    assert!(
        String::from_utf8_lossy(&r_eff.stderr).contains("E_UNSUPPORTED_MAIN_EFFECT"),
        "expected E_UNSUPPORTED_MAIN_EFFECT, got: {}",
        String::from_utf8_lossy(&r_eff.stderr)
    );

    // 3. -o 指向自身 current_exe() 拒载（E_EXE_PACK_INVALID）
    let host_copy = tmp.join(exe_name("jian_self_copy"));
    fs::copy(jian_bin(), &host_copy).expect("copy jian binary");
    let (ok_jbc, _) =
        compile_to_jbc("ok.jian", "fn main() -> I64 uses [] { return 0; }\n").expect("compile ok");
    let self_err = build_single_file_exe(&host_copy, &ok_jbc, &host_copy)
        .expect_err("self overwrite must fail");
    assert_eq!(self_err[0].code, "E_EXE_PACK_INVALID");

    let hello_src = workspace_root().join("examples").join("hello.jian");
    let cli_self = Command::new(&host_copy)
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&hello_src)
        .arg("-o")
        .arg(&host_copy)
        .output()
        .expect("run copied jian against itself");
    assert!(!cli_self.status.success());
    assert!(
        String::from_utf8_lossy(&cli_self.stderr).contains("E_EXE_PACK_INVALID"),
        "expected CLI E_EXE_PACK_INVALID, got: {}",
        String::from_utf8_lossy(&cli_self.stderr)
    );

    // 4. 独立 .exe 运行期触发 VmTrap -> 输出双语诊断并以退出码 101 退出
    let trap_src = tmp.join("trap_app.jian");
    fs::write(
        &trap_src,
        r#"fn div_runtime(a: I64, b: I64) -> I64 uses [] {
    return a / b;
}
fn main() -> I64 uses [] {
    return div_runtime(10, 0);
}
"#,
    )
    .expect("write trap_app.jian");
    let trap_exe = tmp.join(exe_name("trap_app"));
    let b_trap = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &cache_dir)
        .arg("build")
        .arg("--exe")
        .arg(&trap_src)
        .arg("-o")
        .arg(&trap_exe)
        .output()
        .expect("build trap_app");
    assert!(
        b_trap.status.success(),
        "build trap_app failed: {}",
        String::from_utf8_lossy(&b_trap.stderr)
    );
    let r_trap = Command::new(&trap_exe)
        .env("JIAN_LANG", "en")
        .env("PATH", "")
        .output()
        .expect("run trap_app");
    assert_eq!(
        r_trap.status.code(),
        Some(101),
        "expected exit code 101 on VmTrap, got {:?}",
        r_trap.status.code()
    );
    let trap_stderr = String::from_utf8_lossy(&r_trap.stderr);
    assert!(
        trap_stderr.contains("E_VM_DIV_BY_ZERO"),
        "expected E_VM_DIV_BY_ZERO, got: {trap_stderr}"
    );
    assert!(
        !trap_stderr.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
        "English trap stderr must not leak CJK: {trap_stderr}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_04_tampered_exe_payload_fails_sha256_verification() {
    let tmp = fresh_tmp_dir("t4_04");
    let app_exe = tmp.join(exe_name("tamper_app"));
    let (jbc, _) = compile_to_jbc(
        "tamper.jian",
        "fn main() -> I64 uses [] { return 0; }\n",
    )
    .expect("compile tamper");
    build_single_file_exe(&jian_bin(), &jbc, &app_exe).expect("pack exe");

    let mut bytes = fs::read(&app_exe).expect("read packed exe");
    let flip_idx = bytes.len() - EXE_TRAILER_LEN - 10;
    bytes[flip_idx] ^= 0x01;
    let bad_exe = tmp.join(exe_name("tamper_app_bad"));
    fs::write(&bad_exe, &bytes).expect("write tampered exe");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&bad_exe, fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    let run_bad = Command::new(&bad_exe)
        .env("JIAN_LANG", "en")
        .output()
        .expect("run tampered exe");
    assert_eq!(run_bad.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&run_bad.stderr);
    assert!(
        stderr.contains("E_EXE_PACK_INVALID"),
        "expected E_EXE_PACK_INVALID, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_05_repack_strips_single_trailer_and_ignores_false_magic() {
    let tmp = fresh_tmp_dir("t4_05");
    let clean_host_bytes = fs::read(jian_bin()).expect("read clean jian");
    let clean_len = strip_verified_trailer_len(&clean_host_bytes);

    let (jbc1, _) = compile_to_jbc(
        "app1.jian",
        "fn main() -> I64 uses [Console] { let _: I64 = Console.println(\"APP_ONE\"); return 0; }\n",
    )
    .expect("compile app1");
    let (jbc2, _) = compile_to_jbc(
        "app2.jian",
        "fn main() -> I64 uses [Console] { let _: I64 = Console.println(\"APP_TWO\"); return 0; }\n",
    )
    .expect("compile app2");

    let app1_exe = tmp.join(exe_name("app1"));
    let app2_exe = tmp.join(exe_name("app2"));
    build_single_file_exe(&jian_bin(), &jbc1, &app1_exe).expect("pack app1");
    // 用已打包的 app1 作为宿主重打包 app2，必须剥离旧尾标且绝不叠加双尾标
    build_single_file_exe(&app1_exe, &jbc2, &app2_exe).expect("repack app2");

    let app2_bytes = fs::read(&app2_exe).expect("read app2");
    assert_eq!(
        app2_bytes.len(),
        clean_len + jbc2.len() + EXE_TRAILER_LEN,
        "repacked exe must contain exactly one trailer"
    );
    let extracted = parse_embedded_jbc_from_slice("app2", &app2_bytes)
        .expect("parse app2")
        .expect("embedded jbc present");
    assert_eq!(extracted, jbc2.as_slice());

    let run2 = Command::new(&app2_exe)
        .env("PATH", "")
        .output()
        .expect("run app2");
    assert_eq!(run2.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&run2.stdout).contains("APP_TWO"));

    // 伪魔数（SHA-256 不匹配）严禁误剥
    let mut fake = vec![0xABu8; 300];
    let len_off = fake.len() - EXE_TRAILER_LEN;
    fake[len_off..len_off + 8].copy_from_slice(&(120u64).to_le_bytes());
    fake[len_off + 40..len_off + 52].copy_from_slice(&EXE_TRAILER_MAGIC);
    assert_eq!(
        strip_verified_trailer_len(&fake),
        fake.len(),
        "false magic with bad sha256 must never be stripped"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_06_single_file_cache_hit_invalidation_and_warning_fidelity() {
    let tmp = fresh_tmp_dir("t4_06");
    let cache_dir = tmp.join("cache");

    let src_v1 = "fn main() -> I64 uses [] { return 10 + 20; }\n";
    let (b1, w1, hit1) =
        compile_to_jbc_with_cache_dir("calc.jian", src_v1, Some(&cache_dir)).expect("compile v1");
    assert!(!hit1);
    assert!(w1.is_empty());

    let key_v1 = compute_single_file_cache_key("calc.jian", src_v1.as_bytes());
    assert!(cache_entry_path(&cache_dir, &key_v1).is_file());

    // 二次同源码同文件名编译必须命中缓存且字节一致
    let (b2, w2, hit2) =
        compile_to_jbc_with_cache_dir("calc.jian", src_v1, Some(&cache_dir)).expect("compile v1 hit");
    assert!(hit2);
    assert!(w2.is_empty());
    assert_eq!(b1, b2);

    // 闭环 Major-03：同源码不同文件名不得串台（缓存键独立、JbcFunc.file 与 Trap 回溯文件名精确对齐 --no-cache）
    let trap_same_src = r#"fn div_rt(a: I64, b: I64) -> I64 uses [] { return a / b; }
fn main() -> I64 uses [] { return div_rt(10, 0); }
"#;
    let (ba, _, hit_a) =
        compile_to_jbc_with_cache_dir("dir_a/foo.jian", trap_same_src, Some(&cache_dir))
            .expect("compile dir_a");
    assert!(!hit_a);
    let (bb, _, hit_b) =
        compile_to_jbc_with_cache_dir("dir_b/bar.jian", trap_same_src, Some(&cache_dir))
            .expect("compile dir_b");
    assert!(!hit_b, "different file path must not collide on single-file cache");
    assert_ne!(ba, bb);
    let (bb_nocache, _) = compile_to_jbc("dir_b/bar.jian", trap_same_src).expect("nocache dir_b");
    assert_eq!(bb, bb_nocache, "cached jbc must be bit-identical to --no-cache");
    let dec_b = decode_jbc("dir_b/bar.jian", &bb).expect("decode dir_b");
    assert!(dec_b.functions.iter().all(|f| f.file == "dir_b/bar.jian"));
    let ver_b = verify_jbc_bytes("dir_b/bar.jian", &bb).expect("verify dir_b");
    let mut vm_b = Vm::new(ver_b, VmConfig::default()).expect("vm dir_b");
    let mut host_b = DummyHost { printed: Vec::new() };
    let trap_b = vm_b.run_main(&mut host_b).unwrap_err();
    assert_eq!(trap_b.backtrace[0].file, "dir_b/bar.jian");

    // 源码改动 1 字符立即失效重编
    let src_v2 = "fn main() -> I64 uses [] { return 10 + 21; }\n";
    let (b3, w3, hit3) =
        compile_to_jbc_with_cache_dir("calc.jian", src_v2, Some(&cache_dir)).expect("compile v2");
    assert!(!hit3);
    assert!(w3.is_empty());
    assert_ne!(b1, b3);

    // 含 Warning 的编译严禁写缓存，保证二次运行不吞告警
    let warn_src = r#"fn pick(x: I64) -> I64 uses [] {
    match x {
        _ => { return 1; }
        _ => { return 2; }
    }
}
fn main() -> I64 uses [] {
    return pick(0);
}
"#;
    let (_, ww1, whit1) =
        compile_to_jbc_with_cache_dir("warn.jian", warn_src, Some(&cache_dir))
            .expect("compile warn 1");
    assert!(!whit1);
    assert!(
        ww1.iter().any(|d| d.code == "W_MATCH_UNREACHABLE_ARM"),
        "expected W_MATCH_UNREACHABLE_ARM, got {:?}",
        ww1
    );
    let warn_key = compute_single_file_cache_key("warn.jian", warn_src.as_bytes());
    assert!(
        !cache_entry_path(&cache_dir, &warn_key).exists(),
        "warning-emitting compile must not populate cache"
    );

    let (_, ww2, whit2) =
        compile_to_jbc_with_cache_dir("warn.jian", warn_src, Some(&cache_dir))
            .expect("compile warn 2");
    assert!(!whit2);
    assert!(ww2.iter().any(|d| d.code == "W_MATCH_UNREACHABLE_ARM"));

    let _ = fs::remove_dir_all(&tmp);
}

fn write_test_project(root: &Path, helper_layer: &str, allow_effects: &str) {
    let app_dir = root.join("app");
    let helper_dir = root.join("helper");
    fs::create_dir_all(app_dir.join("src")).expect("mkdir app/src");
    fs::create_dir_all(helper_dir.join("src")).expect("mkdir helper/src");

    fs::write(
        app_dir.join("Jian.toml"),
        format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nhelper = {{ path = \"../helper\", version = \"^1.0.0\", allow_effects = [{allow_effects}] }}\n"
        ),
    )
    .expect("write app/Jian.toml");
    fs::write(
        app_dir.join("src/main.jian"),
        r#"import helper;
fn main() -> I64 uses [Console] {
    return helper::ping();
}
"#,
    )
    .expect("write app/src/main.jian");

    fs::write(
        helper_dir.join("Jian.toml"),
        format!(
            "[package]\nname = \"helper\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"{helper_layer}\"\n"
        ),
    )
    .expect("write helper/Jian.toml");
    fs::write(
        helper_dir.join("src/lib.jian"),
        r#"pub state Vault {
    seq: I64,
}
pub fn ping() -> I64 uses [Console] {
    let _: I64 = Console.println("pong");
    return 0;
}
"#,
    )
    .expect("write helper/src/lib.jian");
}

#[test]
fn t4_07_project_cache_invalidates_on_manifest_layer_and_allow_effects() {
    let tmp = fresh_tmp_dir("t4_07");
    let cache_dir = tmp.join("cache");
    let app_dir = tmp.join("app");
    let helper_manifest = tmp.join("helper").join("Jian.toml");
    let app_manifest = app_dir.join("Jian.toml");
    write_test_project(&tmp, "mixed", "\"Console\"");

    // 先写入稳定 Jian.lock，此后测试全程不动 .jian 源码也不动 Jian.lock
    let opts = ResolveOptions::default();
    let check_out = jian::check_project(&app_dir, &opts).expect("initial check_project");
    assert!(!check_out.has_errors(), "{:?}", check_out.diagnostics);
    let lock = pkg::build_lockfile(&check_out.graph, &check_out.pkg_required_effects);
    fs::write(&check_out.graph.lock_path, lock.render()).expect("write Jian.lock");

    // 1. 首次编译填缓存，二次命中缓存
    let (_, w1, hit1) =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts, "jbc", Some(&cache_dir))
            .expect("first project compile");
    assert!(!hit1);
    assert!(w1.is_empty());
    let (_, _, hit2) =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts, "jbc", Some(&cache_dir))
            .expect("second project compile");
    assert!(hit2);

    // 2. 仅修改 helper/Jian.toml 的 layer = "hotfix" -> 必须击穿缓存并报 E_HOTFIX_STATEFUL
    fs::write(
        &helper_manifest,
        "[package]\nname = \"helper\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n",
    )
    .expect("switch helper to hotfix");
    let err_hotfix =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts, "jbc", Some(&cache_dir))
            .expect_err("hotfix layer with state must fail");
    assert!(
        err_hotfix.iter().any(|d| d.code == "E_HOTFIX_STATEFUL"),
        "expected E_HOTFIX_STATEFUL, got {:?}",
        err_hotfix
    );

    // 恢复 helper/Jian.toml，验证原缓存依旧可用
    fs::write(
        &helper_manifest,
        "[package]\nname = \"helper\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    )
    .expect("restore helper manifest");
    let (_, _, hit_restored) =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts, "jbc", Some(&cache_dir))
            .expect("restored project compile");
    assert!(hit_restored);

    // 3. 仅删减 app/Jian.toml 中的 allow_effects -> 必须击穿缓存并报 E_PKG_UNDECLARED_EFFECT
    fs::write(
        &app_manifest,
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nhelper = { path = \"../helper\", version = \"^1.0.0\", allow_effects = [] }\n",
    )
    .expect("strip allow_effects");
    let err_eff =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts, "jbc", Some(&cache_dir))
            .expect_err("missing allow_effects must fail");
    assert!(
        err_eff.iter().any(|d| d.code == "E_PKG_UNDECLARED_EFFECT"),
        "expected E_PKG_UNDECLARED_EFFECT, got {:?}",
        err_eff
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_08_corrupt_cache_self_heals_and_concurrent_writes_are_safe() {
    let tmp = fresh_tmp_dir("t4_08");
    let cache_dir = tmp.join("cache");
    let src = "fn main() -> I64 uses [] { return 12345; }\n";

    // 1. 写入正常缓存后手工破坏缓存文件 -> 必须被 Verifier 检出并透明重编自愈
    let (good_bytes, _, hit0) =
        compile_to_jbc_with_cache_dir("heal.jian", src, Some(&cache_dir)).expect("compile good");
    assert!(!hit0);
    let key = compute_single_file_cache_key("heal.jian", src.as_bytes());
    let entry = cache_entry_path(&cache_dir, &key);
    assert!(entry.is_file());
    fs::write(&entry, b"CORRUPTED_JBC_GARBAGE_BYTES").expect("corrupt cache file");

    let (healed_bytes, _, hit1) =
        compile_to_jbc_with_cache_dir("heal.jian", src, Some(&cache_dir)).expect("self heal");
    assert!(!hit1, "corrupt cache must not count as hit");
    assert_eq!(healed_bytes, good_bytes);

    // 自愈后再次读取应命中合法缓存
    let (_, _, hit2) =
        compile_to_jbc_with_cache_dir("heal.jian", src, Some(&cache_dir)).expect("hit after heal");
    assert!(hit2);

    // 2. 多线程同键并发写缓存零冲突，落盘合法且无残余 .tmp
    let conc_cache = Arc::new(tmp.join("conc_cache"));
    let conc_src = Arc::new("fn main() -> I64 uses [] { return 9876; }\n".to_string());
    let mut handles = Vec::new();
    for _ in 0..8 {
        let cdir = Arc::clone(&conc_cache);
        let s = Arc::clone(&conc_src);
        handles.push(thread::spawn(move || {
            let (bytes, warnings, _) =
                compile_to_jbc_with_cache_dir("conc.jian", &s, Some(cdir.as_path()))
                    .expect("concurrent compile");
            assert!(warnings.is_empty());
            verify_jbc_bytes("conc.jian", &bytes).expect("verify concurrent jbc");
            bytes
        }));
    }
    let mut first: Option<Vec<u8>> = None;
    for h in handles {
        let b = h.join().expect("join thread");
        if let Some(ref f) = first {
            assert_eq!(f, &b);
        } else {
            first = Some(b);
        }
    }
    let conc_key = compute_single_file_cache_key("conc.jian", conc_src.as_bytes());
    let conc_entry = cache_entry_path(&conc_cache, &conc_key);
    assert!(conc_entry.is_file());
    let bucket_dir = conc_entry.parent().expect("bucket parent");
    for ent in fs::read_dir(bucket_dir).expect("read bucket dir") {
        let name = ent.expect("entry").file_name().to_string_lossy().to_string();
        assert!(!name.ends_with(".tmp"), "leftover tmp file found: {name}");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_09_no_cache_and_frozen_never_bypassed_by_cache() {
    let tmp = fresh_tmp_dir("t4_09");
    let no_cache_dir = tmp.join("no_cache_dir");
    let out_jbc = tmp.join("hello.jbc");
    let hello_src = workspace_root().join("examples").join("hello.jian");

    // 1. CLI --no-cache 不读也不写缓存目录
    let c_out = Command::new(jian_bin())
        .env("JIAN_CACHE_DIR", &no_cache_dir)
        .arg("compile")
        .arg("--emit")
        .arg("jbc")
        .arg("--no-cache")
        .arg(&hello_src)
        .arg("-o")
        .arg(&out_jbc)
        .output()
        .expect("run compile --no-cache");
    assert!(
        c_out.status.success(),
        "compile --no-cache failed: {}",
        String::from_utf8_lossy(&c_out.stderr)
    );
    assert!(
        !no_cache_dir.exists(),
        "--no-cache must not create cache files"
    );

    // 2. --frozen 锁过期时即使缓存已热，也不得绕过锁校验
    let proj_root = tmp.join("frozen_proj");
    let cache_dir = tmp.join("frozen_cache");
    write_test_project(&proj_root, "mixed", "\"Console\"");
    let app_dir = proj_root.join("app");
    let opts_normal = ResolveOptions::default();
    let chk = jian::check_project(&app_dir, &opts_normal).expect("check frozen_proj");
    let lock = pkg::build_lockfile(&chk.graph, &chk.pkg_required_effects);
    fs::write(&chk.graph.lock_path, lock.render()).expect("write Jian.lock");

    // 先预热缓存
    let (_, _, hit1) =
        compile_project_to_jbc_with_cache_dir(&app_dir, &opts_normal, "jbc", Some(&cache_dir))
            .expect("warm cache");
    assert!(!hit1);

    // 篡改 Jian.lock 使其过期，启用 --frozen 必须直接报锁错误
    let stale_lock = fs::read_to_string(&chk.graph.lock_path)
        .expect("read lock")
        .replace("1.0.0", "1.9.9");
    fs::write(&chk.graph.lock_path, stale_lock).expect("corrupt lock");
    let opts_frozen = ResolveOptions {
        frozen: true,
        ..ResolveOptions::default()
    };
    let err = compile_project_to_jbc_with_cache_dir(&app_dir, &opts_frozen, "jbc", Some(&cache_dir))
        .expect_err("--frozen with stale lock must fail even when cache is warm");
    assert!(
        err.iter().any(|d| d.code.starts_with("E_LOCK_")),
        "expected E_LOCK_* error, got {:?}",
        err
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t4_10_v01_jbc_binary_vector_backward_compatible() {
    // 直接按 Step 2A v0.1 裸字节线格式拼装固定二进制向量（不依赖 v0.2 encode_jbc 自测）：
    // 含 Console.println("v01_ok") 效应段（v0.1 无 is_async 字节、无 EffectHandlerTable）并返回 42
    fn push_sec(payload: &mut Vec<u8>, tag: u8, body: &[u8]) {
        payload.push(tag);
        payload.extend_from_slice(&(body.len() as u32).to_le_bytes());
        payload.extend_from_slice(body);
    }
    let mut payload = Vec::new();

    // Section 1: StringPool = ["", "Console", "println", "v01_ok", "main", "v01_vector.jian"]
    let strings = ["", "Console", "println", "v01_ok", "main", "v01_vector.jian"];
    let mut s1 = Vec::new();
    s1.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    for s in strings {
        s1.extend_from_slice(&(s.len() as u32).to_le_bytes());
        s1.extend_from_slice(s.as_bytes());
    }
    push_sec(&mut payload, 1, &s1);

    // Section 2: ConstPool（空）
    let mut s2 = Vec::new();
    s2.extend_from_slice(&0u32.to_le_bytes()); // const64
    s2.extend_from_slice(&0u32.to_le_bytes()); // const128
    s2.extend_from_slice(&0u32.to_le_bytes()); // jump_tables
    push_sec(&mut payload, 2, &s2);

    // Section 3: LayoutTable（空）
    push_sec(&mut payload, 3, &0u32.to_le_bytes());

    // Section 4: ColdSchemaTable（空）
    push_sec(&mut payload, 4, &0u32.to_le_bytes());

    // Section 5: EffectTable（严格 v0.1 格式：方法无 is_async 字节、无 EffectHandlerTable）
    let mut s5 = Vec::new();
    s5.extend_from_slice(&1u32.to_le_bytes()); // 1 个效应：Console
    s5.extend_from_slice(&1u32.to_le_bytes()); // canonical_id = sid("Console")
    s5.push(0); // is_forbidden_hotfix = false
    s5.extend_from_slice(&1u32.to_le_bytes()); // 1 个方法：println
    s5.extend_from_slice(&2u32.to_le_bytes()); // name = sid("println")
    s5.push(0); // has_sret = false（v0.1 直接紧跟 has_sret，不含 is_async）
    s5.extend_from_slice(&0u32.to_le_bytes()); // sret_layout_id
    s5.extend_from_slice(&1u32.to_le_bytes()); // 1 个参数
    s5.push(12); // RegTy::Str
    s5.push(5); // ret_reg_ty = RegTy::I64
    s5.extend_from_slice(&1u32.to_le_bytes()); // 1 个 effect_call_site
    s5.extend_from_slice(&0u16.to_le_bytes()); // eff_id = 0
    s5.extend_from_slice(&0u16.to_le_bytes()); // method_idx = 0
    push_sec(&mut payload, 5, &s5);

    // Section 6: FunctionTable（main() -> I64 uses [Console]）
    let mut s6 = Vec::new();
    s6.extend_from_slice(&1u32.to_le_bytes()); // 1 个函数
    s6.extend_from_slice(&4u32.to_le_bytes()); // name = sid("main")
    s6.extend_from_slice(&5u32.to_le_bytes()); // file = sid("v01_vector.jian")
    s6.push(0); // ModuleKind::Normal
    s6.extend_from_slice(&0u32.to_le_bytes()); // fn_flags = 0
    s6.extend_from_slice(&0u16.to_le_bytes()); // param_reg_slots = 0
    s6.push(0); // has_sret = false
    s6.push(5); // ret_reg_ty = RegTy::I64
    s6.extend_from_slice(&0u32.to_le_bytes()); // sret_layout_id = 0
    s6.extend_from_slice(&0u32.to_le_bytes()); // frame_mem_bytes = 0
    s6.extend_from_slice(&0u32.to_le_bytes()); // frame_slots = 0
    s6.extend_from_slice(&3u32.to_le_bytes()); // 3 个寄存器：[I64, Str, I64]
    s6.push(5);
    s6.push(12);
    s6.push(5);
    s6.extend_from_slice(&1u32.to_le_bytes()); // required_effects = [0]
    s6.extend_from_slice(&0u16.to_le_bytes());
    s6.extend_from_slice(&0u32.to_le_bytes()); // reads_states = []
    let code = [
        enc_ri(Opcode::ConstStr, 0, 1, 3),      // r1 = "v01_ok"
        enc_call(Opcode::EffectCall, 2, 1, 0),  // r2 = Console.println(r1)
        enc_ri(Opcode::ConstI32Sign, 0, 0, 42), // r0 = 42
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),       // return r0
    ];
    s6.extend_from_slice(&(code.len() as u32).to_le_bytes());
    for ins in code {
        s6.extend_from_slice(&ins.to_le_bytes());
    }
    s6.extend_from_slice(&0u32.to_le_bytes()); // line_table = []
    push_sec(&mut payload, 6, &s6);

    // 120 字节 v0.1 文件头
    let mut v01_bytes = Vec::with_capacity(JBC_HEADER_LEN + payload.len());
    v01_bytes.extend_from_slice(&JBC_MAGIC);
    v01_bytes.extend_from_slice(&JBC_FORMAT_MAJOR.to_le_bytes());
    v01_bytes.extend_from_slice(&1u16.to_le_bytes()); // format_minor == 1
    v01_bytes.extend_from_slice(&jbc_flags::HAS_MAIN.to_le_bytes());
    v01_bytes.extend_from_slice(&0u32.to_le_bytes()); // entry_fn_id = 0
    v01_bytes.extend_from_slice(&compute_cold_table_hash(&[]));
    v01_bytes.extend_from_slice(&[0u8; 32]); // export_abi_hash
    v01_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    v01_bytes.extend_from_slice(&sha256_bytes(&payload));
    assert_eq!(v01_bytes.len(), JBC_HEADER_LEN);
    v01_bytes.extend_from_slice(&payload);

    // 校验二进制文件头确为 JBC\0 + major=0 + minor=1
    assert_eq!(&v01_bytes[0..4], b"JBC\0");
    assert_eq!(u16::from_le_bytes([v01_bytes[4], v01_bytes[5]]), 0);
    assert_eq!(u16::from_le_bytes([v01_bytes[6], v01_bytes[7]]), 1);

    // v0.2 解码器、6 阶段校验器与 Tier-0 VM 全链路 100% 向下兼容运行
    let decoded = decode_jbc("v01_vector.jbc", &v01_bytes).expect("decode v0.1");
    assert_eq!(decoded.format_minor, 1);
    assert_eq!(decoded.effects.len(), 1);
    assert!(!decoded.effects[0].methods[0].is_async);
    assert!(decoded.effect_handlers.is_empty());

    let verified = verify_jbc_bytes("v01_vector.jbc", &v01_bytes).expect("verify v0.1");
    assert_eq!(verified.module().format_minor, 1);

    let mut vm = Vm::new(verified, VmConfig::default()).expect("vm init");
    let mut host = DummyHost {
        printed: Vec::new(),
    };
    let ret = vm.run_main(&mut host).expect("run v0.1 main");
    assert_eq!(ret, 42);
    assert_eq!(host.printed, vec!["v01_ok".to_string()]);
}
