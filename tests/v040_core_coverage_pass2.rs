//! v0.4.0 核心覆盖率加固套件（Pass 2：`jian-core` + `jian-vm` 深度边界与安全矩阵）：
//! 1. `embed.rs` / `exe_pack.rs` / `exe_builder.rs` 5 层路径沙盒与双尾标安全打包矩阵；
//! 2. `std_host.rs` 全形态导入与字节码效应签名白名单矩阵；
//! 3. `vm_coro.rs` / `vm_marshal.rs` / `vm.rs` 协程生命周期、冷态全布局封送与全陷阱双语诊断；
//! 4. `const_eval.rs` / `mir_iter.rs` 统一拓扑求值诊断与双层拥有/借用/异步迭代器全组合；
//! 5. `checker_trait.rs` / `derive_codec.rs` 特征/派生/格式化诊断与 RFC 8259 / 线协议边界。

use jian::abi::IntWidth;
use jian::diag::{Severity, Span};
use jian::embed::{
    infer_single_file_base_dir, resolve_and_read_embed, scan_embed_literals,
    validate_embed_rel_path, MAX_EMBED_BYTES, MAX_EMBED_MODULE_TOTAL,
};
use jian::exe_builder::{build_single_file_exe, build_single_file_exe_with_aot};
use jian::exe_pack::{
    encode_aot_trailer, encode_trailer, parse_embedded_jbc_from_slice,
    parse_embedded_payload_from_slice, strip_verified_trailer_len, try_extract_embedded_jbc,
    try_extract_embedded_payload, EmbeddedPayload, EmbeddedPayloadRef, EXE_AOT_TRAILER_MAGIC,
    EXE_TRAILER_MAGIC,
};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{EffectDesc, EffectMethodDesc, RegTy};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian::layout::{ColdSchemaEntry, FieldDesc, LayoutKind, TypeLayout, VariantDesc};
use jian::sha256::sha256_bytes;
use jian::std_host::{
    is_valid_std_host_effect_desc, KEY_CLOCK, KEY_CONSOLE, KEY_HTTP, KEY_LOG, KEY_PROCESS,
    KEY_TIMER,
};
use jian::vm::{
    marshal_cold_host_val_for_layouts, verify_cold_schema_compatibility, AsyncEffectOutcome,
    AsyncHost, CaptureHost, ConstNoopHost, CoroHandle, CoroStep, HostHandler, HostVal,
    StdConsoleHost, TrapFrame, Vm, VmArg, VmConfig, VmTrap, VmTrapError,
};
use jian::{check_source, compile_to_jbc, run_source_on_vm};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_v040_pass2_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn compile_ok(src: &str) -> (Vec<u8>, VerifiedModule) {
    let (bytes, _) = compile_to_jbc("pass2.jian", src).unwrap_or_else(|ds| {
        let cat = MessageCatalog::builtin(Locale::Zh);
        let msg = ds
            .iter()
            .map(|d| format!("[{}] {}", d.code, d.format_text(&cat)))
            .collect::<Vec<_>>()
            .join("\n");
        panic!("compile_to_jbc failed:\n{msg}");
    });
    let verified = verify_jbc_bytes("pass2.jian", &bytes).expect("verify jbc");
    (bytes, verified)
}

fn assert_has_diag(src: &str, code: &str) {
    let out = check_source("diag.jian", src);
    let codes: Vec<&str> = out.diagnostics.iter().map(|d| d.code).collect();
    assert!(
        codes.contains(&code),
        "expected diagnostic '{code}', got: {codes:?}\nsource:\n{src}"
    );
}

fn make_synthetic_jaot(jbc_bytes: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"JIAN_AOT_V1\0");
    buf.extend_from_slice(&2u32.to_le_bytes()); // abi_ver
    buf.extend_from_slice(&1u16.to_le_bytes()); // arch
    buf.extend_from_slice(&2u16.to_le_bytes()); // os
    buf.extend_from_slice(&sha256_bytes(jbc_bytes)); // [20..52]
    buf.extend_from_slice(&[0u8; 96]); // 填充使总长 >= 128
    let digest = sha256_bytes(&buf);
    buf.extend_from_slice(&digest);
    buf
}

/// 1. `embed.rs`、`exe_pack.rs` 与 `exe_builder.rs` 全量安全边界与错误矩阵。
#[test]
fn pass2_01_embed_exe_builder_and_exe_pack_security_matrix() {
    let dir = fresh_tmp_dir("embed_exe");
    let sp = Span::new(1, 1, 1);

    // 1.1 `validate_embed_rel_path` 全量拒绝与规范化
    for bad in [
        "",
        "a\0b.txt",
        "sub\\file.txt",
        "/abs/path.txt",
        "C:drive.txt",
        "a//b.txt",
        "a/b/",
        "../secret.txt",
        "sub/../secret.txt",
        "sub/bad:name.txt",
        ".",
        "./.",
    ] {
        let err = validate_embed_rel_path("embed_bytes", bad, "f.jian", sp).unwrap_err();
        assert_eq!(err.code, "E_EMBED_PATH_ESCAPE", "path={bad:?}");
    }
    assert_eq!(
        validate_embed_rel_path("embed_str", "./assets/hello.txt", "f.jian", sp).unwrap(),
        "assets/hello.txt"
    );

    // 1.2 `resolve_and_read_embed` 5 层沙盒全分支
    let mut total = 0usize;
    assert_eq!(
        resolve_and_read_embed(None, "embed_str", "a.txt", true, &mut total, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_NO_BASE_DIR"
    );
    let missing_root = dir.join("no_such_dir");
    assert_eq!(
        resolve_and_read_embed(
            Some(&missing_root),
            "embed_str",
            "a.txt",
            true,
            &mut total,
            "f.jian",
            sp
        )
        .unwrap_err()
        .code,
        "E_EMBED_NO_BASE_DIR"
    );
    assert_eq!(
        resolve_and_read_embed(Some(&dir), "embed_str", "missing.txt", true, &mut total, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_FILE_NOT_FOUND"
    );
    let sub_dir = dir.join("subdir");
    fs::create_dir_all(&sub_dir).unwrap();
    assert_eq!(
        resolve_and_read_embed(Some(&dir), "embed_str", "subdir", true, &mut total, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_FILE_NOT_FOUND"
    );

    let empty_f = dir.join("empty.bin");
    fs::write(&empty_f, b"").unwrap();
    assert_eq!(
        resolve_and_read_embed(
            Some(&dir),
            "embed_bytes",
            "empty.bin",
            false,
            &mut total,
            "f.jian",
            sp
        )
        .unwrap_err()
        .code,
        "E_EMBED_EMPTY_FILE"
    );
    let (_, _, empty_str_b) =
        resolve_and_read_embed(Some(&dir), "embed_str", "empty.bin", true, &mut total, "f.jian", sp)
            .expect("empty embed_str ok");
    assert!(empty_str_b.is_empty());

    let big_f = dir.join("big.bin");
    fs::write(&big_f, vec![0x41u8; MAX_EMBED_BYTES + 1]).unwrap();
    assert_eq!(
        resolve_and_read_embed(Some(&dir), "embed_bytes", "big.bin", false, &mut total, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_TOO_LARGE"
    );

    let bad_utf8 = dir.join("bad.utf8");
    fs::write(&bad_utf8, [0xFFu8, 0xFE, 0x80]).unwrap();
    assert_eq!(
        resolve_and_read_embed(Some(&dir), "embed_str", "bad.utf8", true, &mut total, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_INVALID_UTF8"
    );

    let ok_f = dir.join("ok.txt");
    fs::write(&ok_f, b"hello-jian").unwrap();
    let (norm, _, bytes) =
        resolve_and_read_embed(Some(&dir), "embed_str", "./ok.txt", true, &mut total, "f.jian", sp)
            .expect("embed ok");
    assert_eq!(norm, "ok.txt");
    assert_eq!(bytes, b"hello-jian");

    let mut near_cap = MAX_EMBED_MODULE_TOTAL - 4;
    assert_eq!(
        resolve_and_read_embed(Some(&dir), "embed_str", "ok.txt", true, &mut near_cap, "f.jian", sp)
            .unwrap_err()
            .code,
        "E_EMBED_TOO_LARGE"
    );

    // 1.3 `scan_embed_literals` 与 `infer_single_file_base_dir`
    let scanned = scan_embed_literals(
        "s.jian",
        r#"
fn embed_str(s: Str) -> Str uses [] { return s; }
const A: Array<U8, 4> = embed_bytes("a.bin",);
const B: Str = embed_str("b.txt");
fn f() -> Unit uses [] {
    let _x: Str = obj.embed_str("ignored1");
    let _y: Str = Mod::embed_bytes("ignored2");
    return ();
}
"#,
    );
    assert_eq!(scanned.len(), 2);
    assert!(!scanned[0].is_str && scanned[0].raw_path == "a.bin");
    assert!(scanned[1].is_str && scanned[1].raw_path == "b.txt");
    assert!(infer_single_file_base_dir("<virtual>.jian").is_none());
    assert!(infer_single_file_base_dir(ok_f.to_str().unwrap()).is_some());

    // 1.4 `exe_pack` 切片与磁盘全量正反测试
    let (jbc_bytes, _) = compile_ok("pub fn main() -> I64 uses [] { return 42; }");
    let aot_bytes = make_synthetic_jaot(&jbc_bytes);
    let host_stub = b"FAKE_HOST_BINARY_PREFIX_DATA_0123456789";

    assert_eq!(parse_embedded_payload_from_slice("short", &[0u8; 20]).unwrap(), None);
    assert_eq!(parse_embedded_payload_from_slice("plain", &[0x55u8; 100]).unwrap(), None);
    assert_eq!(parse_embedded_jbc_from_slice("plain", &[0x55u8; 100]).unwrap(), None);

    // JIAN_EXE_V1 合法往返 + 截断/越界/篡改
    let mut exe_v1 = host_stub.to_vec();
    exe_v1.extend_from_slice(&jbc_bytes);
    exe_v1.extend_from_slice(&encode_trailer(&jbc_bytes));
    assert_eq!(
        parse_embedded_payload_from_slice("v1", &exe_v1).unwrap(),
        Some(EmbeddedPayloadRef::JbcOnly(&jbc_bytes))
    );
    assert_eq!(
        parse_embedded_jbc_from_slice("v1", &exe_v1).unwrap(),
        Some(jbc_bytes.as_slice())
    );
    assert_eq!(strip_verified_trailer_len(&exe_v1), host_stub.len());
    let v1_path = dir.join("app_v1.exe");
    fs::write(&v1_path, &exe_v1).unwrap();
    assert_eq!(
        try_extract_embedded_payload(&v1_path).unwrap(),
        Some(EmbeddedPayload::JbcOnly(jbc_bytes.clone()))
    );
    assert_eq!(
        try_extract_embedded_jbc(&v1_path).unwrap(),
        Some(jbc_bytes.clone())
    );

    // 篡改 V1 SHA-256
    let mut bad_v1_sha = exe_v1.clone();
    bad_v1_sha[host_stub.len()] ^= 0xFF;
    assert!(parse_embedded_payload_from_slice("v1_sha", &bad_v1_sha).is_err());
    assert_eq!(strip_verified_trailer_len(&bad_v1_sha), bad_v1_sha.len());
    let bad_v1_path = dir.join("bad_v1_sha.exe");
    fs::write(&bad_v1_path, &bad_v1_sha).unwrap();
    assert!(try_extract_embedded_payload(&bad_v1_path).is_err());

    // 非法 V1 jbc_len (< 120)
    let mut bad_v1_len = vec![0u8; 80];
    let v1_len = bad_v1_len.len();
    let t_start = v1_len - 52;
    bad_v1_len[t_start..t_start + 8].copy_from_slice(&10u64.to_le_bytes());
    bad_v1_len[v1_len - 12..].copy_from_slice(&EXE_TRAILER_MAGIC);
    assert!(parse_embedded_payload_from_slice("v1_len", &bad_v1_len).is_err());
    let bad_v1_len_p = dir.join("bad_v1_len.exe");
    fs::write(&bad_v1_len_p, &bad_v1_len).unwrap();
    assert!(try_extract_embedded_payload(&bad_v1_len_p).is_err());

    // JIAN_EXE_AOT_V1 合法往返 + 52..59B 防下溢 + 长度越界 + SHA 篡改
    let mut exe_aot = host_stub.to_vec();
    exe_aot.extend_from_slice(&jbc_bytes);
    exe_aot.extend_from_slice(&aot_bytes);
    exe_aot.extend_from_slice(&encode_aot_trailer(&jbc_bytes, &aot_bytes));
    assert_eq!(
        parse_embedded_payload_from_slice("aot", &exe_aot).unwrap(),
        Some(EmbeddedPayloadRef::JbcAndAot {
            jbc: &jbc_bytes,
            aot: &aot_bytes
        })
    );
    assert_eq!(
        parse_embedded_jbc_from_slice("aot", &exe_aot).unwrap(),
        Some(jbc_bytes.as_slice())
    );
    assert_eq!(strip_verified_trailer_len(&exe_aot), host_stub.len());
    let aot_path = dir.join("app_aot.exe");
    fs::write(&aot_path, &exe_aot).unwrap();
    assert_eq!(
        try_extract_embedded_payload(&aot_path).unwrap(),
        Some(EmbeddedPayload::JbcAndAot {
            jbc: jbc_bytes.clone(),
            aot: aot_bytes.clone()
        })
    );
    assert_eq!(
        try_extract_embedded_jbc(&aot_path).unwrap(),
        Some(jbc_bytes.clone())
    );

    // 54B 截断 JIAN_EAO_V1 防下溢
    let mut trunc_aot = vec![0u8; 54];
    trunc_aot[42..54].copy_from_slice(&EXE_AOT_TRAILER_MAGIC);
    assert!(parse_embedded_payload_from_slice("trunc_aot", &trunc_aot).is_err());
    let trunc_aot_p = dir.join("trunc_aot.exe");
    fs::write(&trunc_aot_p, &trunc_aot).unwrap();
    assert!(try_extract_embedded_payload(&trunc_aot_p).is_err());

    // 越界 AOT 长度 + 篡改 AOT SHA
    let mut bad_aot_len = vec![0u8; 90];
    let aot_tot = bad_aot_len.len();
    let a_start = aot_tot - 60;
    bad_aot_len[a_start..a_start + 8].copy_from_slice(&200u64.to_le_bytes());
    bad_aot_len[a_start + 8..a_start + 16].copy_from_slice(&200u64.to_le_bytes());
    bad_aot_len[aot_tot - 12..].copy_from_slice(&EXE_AOT_TRAILER_MAGIC);
    assert!(parse_embedded_payload_from_slice("bad_aot_len", &bad_aot_len).is_err());
    let bad_aot_len_p = dir.join("bad_aot_len.exe");
    fs::write(&bad_aot_len_p, &bad_aot_len).unwrap();
    assert!(try_extract_embedded_payload(&bad_aot_len_p).is_err());

    let mut bad_aot_sha = exe_aot.clone();
    bad_aot_sha[host_stub.len() + jbc_bytes.len()] ^= 0x55;
    assert!(parse_embedded_payload_from_slice("bad_aot_sha", &bad_aot_sha).is_err());
    let bad_aot_sha_p = dir.join("bad_aot_sha.exe");
    fs::write(&bad_aot_sha_p, &bad_aot_sha).unwrap();
    assert!(try_extract_embedded_payload(&bad_aot_sha_p).is_err());

    // 短文件 (<52B) 与无魔数文件磁盘探测返回 None
    let tiny_p = dir.join("tiny.bin");
    fs::write(&tiny_p, b"tiny").unwrap();
    assert_eq!(try_extract_embedded_payload(&tiny_p).unwrap(), None);
    let plain_p = dir.join("plain.bin");
    fs::write(&plain_p, vec![0x33u8; 100]).unwrap();
    assert_eq!(try_extract_embedded_payload(&plain_p).unwrap(), None);
    assert!(try_extract_embedded_payload(&dir.join("missing_file")).is_err());

    // 1.5 `exe_builder` 正常打包、自重打包剥离旧尾标、以及全部防御拒绝分支
    let fake_host = dir.join("host_bin");
    fs::write(&fake_host, host_stub).unwrap();
    let out_v1 = dir.join("nested_out/packed_v1");
    build_single_file_exe(&fake_host, &jbc_bytes, &out_v1).expect("pack v1");
    // 用已打包文件再次打包验证旧尾标被干净剥离
    let out_v1_repack = dir.join("packed_v1_repack");
    build_single_file_exe(&out_v1, &jbc_bytes, &out_v1_repack).expect("repack v1");
    assert_eq!(fs::read(&out_v1).unwrap(), fs::read(&out_v1_repack).unwrap());

    // 拒绝分支：过小 jbc、覆写宿主、宿主不存在
    assert!(build_single_file_exe(&fake_host, &[0u8; 16], &dir.join("e1")).is_err());
    assert!(build_single_file_exe(&fake_host, &jbc_bytes, &fake_host).is_err());
    assert!(build_single_file_exe(&dir.join("no_host"), &jbc_bytes, &dir.join("e2")).is_err());

    // `build_single_file_exe_with_aot` 正常与全部错误分支
    let out_aot = dir.join("nested_aot/packed_aot");
    build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &aot_bytes, &out_aot).expect("pack aot");
    let out_aot_repack = dir.join("packed_aot_repack");
    build_single_file_exe_with_aot(&out_aot, &jbc_bytes, &aot_bytes, &out_aot_repack)
        .expect("repack aot");
    assert_eq!(fs::read(&out_aot).unwrap(), fs::read(&out_aot_repack).unwrap());

    assert!(build_single_file_exe_with_aot(&fake_host, &[0u8; 16], &aot_bytes, &dir.join("a1")).is_err());
    assert!(build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &[0u8; 32], &dir.join("a2")).is_err());
    let mut bad_magic = aot_bytes.clone();
    bad_magic[0] = b'Z';
    assert!(build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &bad_magic, &dir.join("a3")).is_err());
    let mut bad_jbc_sha = aot_bytes.clone();
    bad_jbc_sha[25] ^= 0xFF;
    let blen = bad_jbc_sha.len() - 32;
    let d = sha256_bytes(&bad_jbc_sha[..blen]);
    bad_jbc_sha[blen..].copy_from_slice(&d);
    assert!(build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &bad_jbc_sha, &dir.join("a4")).is_err());
    let mut bad_trail_sha = aot_bytes.clone();
    *bad_trail_sha.last_mut().unwrap() ^= 0xFF;
    assert!(build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &bad_trail_sha, &dir.join("a5")).is_err());
    assert!(build_single_file_exe_with_aot(&fake_host, &jbc_bytes, &aot_bytes, &fake_host).is_err());
    assert!(build_single_file_exe_with_aot(&dir.join("no_host"), &jbc_bytes, &aot_bytes, &dir.join("a6")).is_err());

    let _ = fs::remove_dir_all(&dir);
}

/// 2. `std_host.rs` 全形态导入诊断与字节码效应描述符白名单全矩阵。
#[test]
fn pass2_02_std_host_import_and_effect_desc_whitelist_matrix() {
    // 2.1 全形态合法导入编译
    let valid_imports = r#"
import std::host as h;
import std::host::Clock as Clk;
import std::host::{Log, Timer, Process, Http, HttpReq};

pub async fn use_all() -> I64 uses [h::Console, Clk, Log, Timer, Process, Http] {
    let _t: I64 = Clk.now_ms();
    let _ns: U64 = Clk.monotonic_ns();
    Log.info("i");
    Log.warn("w");
    Log.error("e");
    let tid: U64 = Timer.schedule_ms(1_u64, 10_u64);
    let _c: Bool = Timer.cancel(tid);
    let _exp: Result<U64, Str> = await Timer.next_expired();
    let _pid: Result<I64, Str> = Process.spawn("echo", "ok");
    let _b: Result<U64, Str> = Http.bind("127.0.0.1:0");
    let _p: Result<U16, Str> = Http.local_port(1_u64);
    let req: Result<HttpReq, Str> = await Http.next_req(1_u64);
    let _r: Result<Unit, Str> = Http.respond(1_u64, 200_u16, "ok");
    Http.close(1_u64);
    let _u: I64 = h::Console.println("done");
    match req {
        Result::Ok(rq) => {
            if rq.req_id > 0_u64 { return 1; } else { return 0; }
        }
        Result::Err(_) => { return 0; }
    }
}
"#;
    let out = check_source("std_host_ok.jian", valid_imports);
    assert!(
        !out.has_errors(),
        "valid std::host imports failed: {:?}",
        out.diagnostics.iter().map(|d| &d.code).collect::<Vec<_>>()
    );

    // 2.2 导入错误矩阵
    assert_has_diag(
        "import std::host::NoSuch;\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPORT_UNKNOWN_SYMBOL",
    );
    assert_has_diag(
        "import std::host::{NoSuch};\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPORT_UNKNOWN_SYMBOL",
    );
    assert_has_diag(
        "import std::host::a::b;\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPORT_UNKNOWN_MODULE",
    );
    assert_has_diag(
        "import std::host::sub::{Clock};\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPORT_UNKNOWN_MODULE",
    );
    assert_has_diag(
        "import std::host::Clock;\nimport std::host::Clock;\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPORT_CONFLICT",
    );

    // 2.3 `is_valid_std_host_effect_desc` 全量正反白名单测试
    // 构造精确布局表：L0=Unit, L1=Str, L2=U64, L3=I64, L4=U16, L5=HttpReq,
    // L6=Result<U64,Str>, L7=Result<I64,Str>, L8=Result<U16,Str>, L9=Result<HttpReq,Str>, L10=Result<Unit,Str>,
    // L11=BadHttpReq(3字段), L12=BadHttpReq(带refinement)
    let make_lay = |name: &str, size: u32, align: u32, kind: LayoutKind| TypeLayout {
        canonical_name: name.to_string(),
        size,
        align,
        flags: 0,
        kind,
    };
    let layouts = vec![
        make_lay("Unit", 0, 1, LayoutKind::Unit),
        make_lay("Str", 8, 8, LayoutKind::Str),
        make_lay("U64", 8, 8, LayoutKind::Int(IntWidth::U64)),
        make_lay("I64", 8, 8, LayoutKind::Int(IntWidth::I64)),
        make_lay("U16", 2, 2, LayoutKind::Int(IntWidth::U16)),
        make_lay(
            "std::host::HttpReq",
            32,
            8,
            LayoutKind::Struct {
                fields: vec![
                    FieldDesc { name: "req_id".into(), offset: 0, layout_id: 2, refinement: None },
                    FieldDesc { name: "method".into(), offset: 8, layout_id: 1, refinement: None },
                    FieldDesc { name: "path".into(), offset: 16, layout_id: 1, refinement: None },
                    FieldDesc { name: "body".into(), offset: 24, layout_id: 1, refinement: None },
                ],
            },
        ),
        make_lay("ResU64", 16, 8, LayoutKind::Result { payload_off: 8, ok_layout: 2, err_layout: 1 }),
        make_lay("ResI64", 16, 8, LayoutKind::Result { payload_off: 8, ok_layout: 3, err_layout: 1 }),
        make_lay("ResU16", 16, 8, LayoutKind::Result { payload_off: 8, ok_layout: 4, err_layout: 1 }),
        make_lay("ResReq", 40, 8, LayoutKind::Result { payload_off: 8, ok_layout: 5, err_layout: 1 }),
        make_lay("ResUnit", 16, 8, LayoutKind::Result { payload_off: 8, ok_layout: 0, err_layout: 1 }),
        make_lay(
            "BadReqShort",
            24,
            8,
            LayoutKind::Struct {
                fields: vec![FieldDesc { name: "req_id".into(), offset: 0, layout_id: 2, refinement: None }],
            },
        ),
        make_lay(
            "BadReqRef",
            32,
            8,
            LayoutKind::Struct {
                fields: vec![
                    FieldDesc {
                        name: "req_id".into(),
                        offset: 0,
                        layout_id: 2,
                        refinement: Some((1, 10)),
                    },
                    FieldDesc { name: "method".into(), offset: 8, layout_id: 1, refinement: None },
                    FieldDesc { name: "path".into(), offset: 16, layout_id: 1, refinement: None },
                    FieldDesc { name: "body".into(), offset: 24, layout_id: 1, refinement: None },
                ],
            },
        ),
        make_lay("ResBadReq1", 40, 8, LayoutKind::Result { payload_off: 8, ok_layout: 11, err_layout: 1 }),
        make_lay("ResBadReq2", 40, 8, LayoutKind::Result { payload_off: 8, ok_layout: 12, err_layout: 1 }),
    ];

    let meth = |name: &str, is_async: bool, has_sret: bool, sret_lid: u32, params: Vec<RegTy>, ret: RegTy| {
        EffectMethodDesc {
            name: name.to_string(),
            is_async,
            has_sret,
            sret_layout_id: sret_lid,
            param_reg_tys: params,
            ret_reg_ty: ret,
        }
    };

    let valid_descs = vec![
        EffectDesc {
            canonical_id: KEY_CONSOLE.into(),
            is_forbidden_hotfix: false,
            methods: vec![
                meth("print", false, false, 0, vec![RegTy::Str], RegTy::I64),
                meth("println", false, false, 0, vec![RegTy::Str], RegTy::I64),
            ],
        },
        EffectDesc {
            canonical_id: KEY_CLOCK.into(),
            is_forbidden_hotfix: false,
            methods: vec![
                meth("now_ms", false, false, 0, vec![], RegTy::I64),
                meth("monotonic_ns", false, false, 0, vec![], RegTy::U64),
            ],
        },
        EffectDesc {
            canonical_id: KEY_LOG.into(),
            is_forbidden_hotfix: false,
            methods: vec![
                meth("info", false, false, 0, vec![RegTy::Str], RegTy::Void),
                meth("warn", false, false, 0, vec![RegTy::Str], RegTy::Void),
                meth("error", false, false, 0, vec![RegTy::Str], RegTy::Void),
            ],
        },
        EffectDesc {
            canonical_id: KEY_TIMER.into(),
            is_forbidden_hotfix: false,
            methods: vec![
                meth("schedule_ms", false, false, 0, vec![RegTy::U64, RegTy::U64], RegTy::U64),
                meth("cancel", false, false, 0, vec![RegTy::U64], RegTy::Bool),
                meth("next_expired", true, true, 6, vec![RegTy::MutPtr(6)], RegTy::Void),
            ],
        },
        EffectDesc {
            canonical_id: KEY_PROCESS.into(),
            is_forbidden_hotfix: true,
            methods: vec![meth(
                "spawn",
                false,
                true,
                7,
                vec![RegTy::MutPtr(7), RegTy::Str, RegTy::Str],
                RegTy::Void,
            )],
        },
        EffectDesc {
            canonical_id: KEY_HTTP.into(),
            is_forbidden_hotfix: false,
            methods: vec![
                meth("bind", false, true, 6, vec![RegTy::MutPtr(6), RegTy::Str], RegTy::Void),
                meth("local_port", false, true, 8, vec![RegTy::MutPtr(8), RegTy::U64], RegTy::Void),
                meth("next_req", true, true, 9, vec![RegTy::MutPtr(9), RegTy::U64], RegTy::Void),
                meth(
                    "respond",
                    false,
                    true,
                    10,
                    vec![RegTy::MutPtr(10), RegTy::U64, RegTy::U16, RegTy::Str],
                    RegTy::Void,
                ),
                meth("close", false, false, 0, vec![RegTy::U64], RegTy::Void),
            ],
        },
    ];
    for ed in &valid_descs {
        assert!(
            is_valid_std_host_effect_desc(ed, &layouts),
            "expected valid std::host desc: {}",
            ed.canonical_id
        );
    }

    // 反例拒绝矩阵
    let bad_descs = vec![
        EffectDesc { canonical_id: "User::Custom".into(), is_forbidden_hotfix: false, methods: vec![] },
        EffectDesc {
            canonical_id: KEY_CLOCK.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("bogus", false, false, 0, vec![], RegTy::I64)],
        },
        EffectDesc {
            canonical_id: KEY_TIMER.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("bogus", false, false, 0, vec![], RegTy::Void)],
        },
        EffectDesc {
            canonical_id: KEY_PROCESS.into(),
            is_forbidden_hotfix: true,
            methods: vec![meth("kill", false, false, 0, vec![], RegTy::Void)],
        },
        EffectDesc {
            canonical_id: KEY_HTTP.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("bogus", false, false, 0, vec![], RegTy::Void)],
        },
        EffectDesc {
            canonical_id: KEY_HTTP.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("next_req", true, true, 13, vec![RegTy::MutPtr(13), RegTy::U64], RegTy::Void)],
        },
        EffectDesc {
            canonical_id: KEY_HTTP.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("next_req", true, true, 14, vec![RegTy::MutPtr(14), RegTy::U64], RegTy::Void)],
        },
        EffectDesc {
            canonical_id: KEY_HTTP.into(),
            is_forbidden_hotfix: false,
            methods: vec![meth("next_req", true, true, 99, vec![RegTy::MutPtr(99), RegTy::U64], RegTy::Void)],
        },
    ];
    for ed in &bad_descs {
        assert!(!is_valid_std_host_effect_desc(ed, &layouts));
    }
}

struct CoroTestHost {
    mode: &'static str,
}

impl HostHandler for CoroTestHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        match (effect_id, method) {
            ("AsyncIO", "get_i128") => Ok(HostVal::I128(100)),
            ("AsyncIO", "get_pair") => Ok(HostVal::Record(vec![HostVal::I64(1), HostVal::I64(2)])),
            ("AsyncIO", "ping") => Ok(args.first().cloned().unwrap_or(HostVal::I64(0))),
            _ => Err(format!("unknown sync {effect_id}.{method}")),
        }
    }
}

impl AsyncHost for CoroTestHost {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        if self.mode == "pending" {
            return Ok(AsyncEffectOutcome::Pending(77));
        }
        if self.mode == "err" {
            return Err("async host boom".to_string());
        }
        Ok(AsyncEffectOutcome::Ready(
            self.call_effect(effect_id, method, args)?,
        ))
    }
}

/// 3. `vm_coro.rs` 协程生命周期/池上限、`vm_marshal.rs` 冷态全布局封送、`vm.rs` 陷阱诊断与兼容性校验。
#[test]
fn pass2_03_vm_coro_lifecycle_limits_and_marshal_cold_matrix() {
    let src = r#"
struct Pair {
    pub a: I64,
    pub b: I64,
}

effect AsyncIO {
    async fn get_i128(seed: I128) -> I128;
    async fn get_pair(p: Pair) -> Pair;
    async fn ping(x: I64) -> I64;
}

pub fn sync_fn(x: I64) -> I64 uses [] {
    return x + 1;
}

pub async fn deep_rec(n: I64) -> I64 uses [AsyncIO] {
    if n <= 0 {
        return await AsyncIO.ping(1);
    }
    let sub: I64 = await deep_rec(n - 1);
    return sub + 1;
}

pub async fn coro_rich(seed: I128, p: Pair) -> Pair uses [AsyncIO] {
    let v: I128 = await AsyncIO.get_i128(seed);
    let q: Pair = await AsyncIO.get_pair(p);
    let bonus: I64 = match I64::try_from(v) {
        Option::Some(x) => x,
        Option::None => 0,
    };
    return Pair { a: q.a + bonus, b: q.b };
}

pub async fn coro_fuel() -> I64 uses [AsyncIO] {
    let mut s: I64 = 0;
    for i in 0..500 {
        s = s + i;
    }
    let r: I64 = await AsyncIO.ping(s);
    return r;
}

pub fn main() -> I64 uses [] {
    return 0;
}
"#;
    let (_, verified) = compile_ok(src);

    // 3.1 `coro_rich` 完整挂起/恢复（含 I128、聚合入参、sret 聚合返回）
    {
        let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let mut h = CoroTestHost { mode: "pending" };
        let step1 = vm
            .spawn_coro_by_name(
                "coro_rich",
                &[
                    VmArg::Val(HostVal::I128(5)),
                    VmArg::Val(HostVal::Record(vec![HostVal::I64(3), HostVal::I64(4)])),
                ],
                &mut h,
            )
            .expect("spawn coro_rich");
        let CoroStep::Pending { coro, wait_token } = step1 else {
            panic!("expected pending");
        };
        assert_eq!(wait_token, 77);
        assert_eq!(vm.in_flight_coroutines(), 1);

        let step2 = vm
            .resume_coro(coro, Ok(HostVal::I128(20)), &mut h)
            .expect("resume 1");
        let CoroStep::Pending { coro: c2, .. } = step2 else {
            panic!("expected second pending");
        };
        let step3 = vm
            .resume_coro(
                c2,
                Ok(HostVal::Record(vec![HostVal::I64(10), HostVal::I64(99)])),
                &mut h,
            )
            .expect("resume 2");
        let mut expected_bytes = Vec::new();
        expected_bytes.extend_from_slice(&30i64.to_le_bytes());
        expected_bytes.extend_from_slice(&99i64.to_le_bytes());
        assert_eq!(step3, CoroStep::Ready(HostVal::Bytes(expected_bytes)));
        assert_eq!(vm.in_flight_coroutines(), 0);

        // 对已完结句柄取消与恢复均拒绝
        assert!(!vm.cancel_coro(c2));
        assert!(!vm.cancel_coro(CoroHandle { slot: 99, gen: 1 }));
        assert_eq!(
            vm.resume_coro(c2, Ok(HostVal::Unit), &mut h).unwrap_err().trap,
            VmTrap::InvalidCoroHandle
        );
        assert_eq!(
            vm.resume_coro(CoroHandle { slot: 99, gen: 1 }, Ok(HostVal::Unit), &mut h)
                .unwrap_err()
                .trap,
            VmTrap::InvalidCoroHandle
        );

        // 复用槽位并验证旧代际句柄失效 + 合法取消
        let CoroStep::Pending { coro: c3, .. } = vm
            .spawn_coro_by_name("coro_fuel", &[], &mut h)
            .expect("spawn fuel")
        else {
            panic!("expected pending");
        };
        assert!(!vm.cancel_coro(c2)); // 旧 gen
        assert_eq!(
            vm.resume_coro(c2, Ok(HostVal::I64(1)), &mut h).unwrap_err().trap,
            VmTrap::InvalidCoroHandle
        );
        assert!(vm.cancel_coro(c3));
        assert!(!vm.cancel_coro(c3));

        // 恢复传 Err 传播 HostError、传错类型传播 HostError
        let CoroStep::Pending { coro: c4, .. } = vm
            .spawn_coro_by_name("coro_fuel", &[], &mut h)
            .unwrap()
        else {
            panic!("expected pending");
        };
        let r_err = vm
            .resume_coro(c4, Err("resume failed".into()), &mut h)
            .unwrap_err();
        assert!(matches!(r_err.trap, VmTrap::HostError(_)));

        let CoroStep::Pending { coro: c5, .. } = vm
            .spawn_coro_by_name("coro_fuel", &[], &mut h)
            .unwrap()
        else {
            panic!("expected pending");
        };
        assert!(vm
            .resume_coro(c5, Ok(HostVal::Bool(true)), &mut h)
            .is_err());

        // CaptureHost 默认异步效应路径 + 自定义 Ready 路径 + 同步调用错误处理
        let mut cap = CaptureHost::new();
        cap.register("AsyncIO", |m, _| {
            if m == "ping" {
                Ok(HostVal::I64(88))
            } else {
                Err("nope".into())
            }
        });
        assert_eq!(
            vm.spawn_coro_by_name("coro_fuel", &[], &mut cap).unwrap(),
            CoroStep::Ready(HostVal::I64(88))
        );

        // spawn 错误边界：未知函数、无效 fn_id、非 async 函数、缺参、多参、错类型
        assert!(vm.spawn_coro_by_name("no_such", &[], &mut h).is_err());
        assert!(vm.spawn_coro(9999, &[], &mut h).is_err());
        assert!(vm
            .spawn_coro_by_name("sync_fn", &[VmArg::Val(HostVal::I64(1))], &mut h)
            .is_err());
        assert!(vm.spawn_coro_by_name("coro_rich", &[], &mut h).is_err());
        assert!(vm
            .spawn_coro_by_name("coro_fuel", &[VmArg::Val(HostVal::I64(1))], &mut h)
            .is_err());
        assert!(vm
            .spawn_coro_by_name(
                "coro_rich",
                &[VmArg::Val(HostVal::Bool(true)), VmArg::Val(HostVal::Unit)],
                &mut h
            )
            .is_err());
    }

    // 3.2 协程池上限、字节上限、调用深度上限与燃料耗尽陷阱
    {
        let mut h = CoroTestHost { mode: "pending" };
        let mut vm_max1 = Vm::new(
            verified.clone(),
            VmConfig {
                max_coroutines: 1,
                ..VmConfig::default()
            },
        )
        .unwrap();
        let _ = vm_max1.spawn_coro_by_name("coro_fuel", &[], &mut h).unwrap();
        assert_eq!(
            vm_max1
                .spawn_coro_by_name("coro_fuel", &[], &mut h)
                .unwrap_err()
                .trap,
            VmTrap::CoroPoolExhausted
        );

        let mut vm_bytes = Vm::new(
            verified.clone(),
            VmConfig {
                max_coro_pool_bytes: 16,
                ..VmConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            vm_bytes
                .spawn_coro_by_name("coro_fuel", &[], &mut h)
                .unwrap_err()
                .trap,
            VmTrap::CoroPoolExhausted
        );

        let mut vm_depth = Vm::new(
            verified.clone(),
            VmConfig {
                max_coro_call_depth: 2,
                ..VmConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            vm_depth
                .spawn_coro_by_name("deep_rec", &[VmArg::Val(HostVal::I64(5))], &mut h)
                .unwrap_err()
                .trap,
            VmTrap::StackOverflow
        );

        let mut vm_fuel = Vm::new(
            verified.clone(),
            VmConfig {
                fuel_limit: Some(10),
                ..VmConfig::default()
            },
        )
        .unwrap();
        let ferr = vm_fuel
            .spawn_coro_by_name("coro_fuel", &[], &mut h)
            .unwrap_err();
        assert_eq!(ferr.trap, VmTrap::OutOfFuel);
        assert_eq!(ferr.fuel_limit, Some(10));
    }

    // 3.3 `marshal_cold_host_val_for_layouts` 全布局分支正反全覆盖
    {
        let mk = |name: &str, size: u32, align: u32, kind: LayoutKind| TypeLayout {
            canonical_name: name.into(),
            size,
            align,
            flags: 0,
            kind,
        };
        let layouts = vec![
            mk("Unit", 0, 1, LayoutKind::Unit),                           // 0
            mk("Bool", 1, 1, LayoutKind::Bool),                           // 1
            mk("I8", 1, 1, LayoutKind::Int(IntWidth::I8)),                // 2
            mk("I16", 2, 2, LayoutKind::Int(IntWidth::I16)),              // 3
            mk("I32", 4, 4, LayoutKind::Int(IntWidth::I32)),              // 4
            mk("I64", 8, 8, LayoutKind::Int(IntWidth::I64)),              // 5
            mk("U8", 1, 1, LayoutKind::Int(IntWidth::U8)),                // 6
            mk("U16", 2, 2, LayoutKind::Int(IntWidth::U16)),              // 7
            mk("U32", 4, 4, LayoutKind::Int(IntWidth::U32)),              // 8
            mk("U64", 8, 8, LayoutKind::Int(IntWidth::U64)),              // 9
            mk("I128", 16, 16, LayoutKind::Int(IntWidth::I128)),          // 10
            mk("Fixed", 8, 8, LayoutKind::Fixed { unit_name: "Price".into(), scale: 8 }), // 11
            mk("Bps", 8, 8, LayoutKind::Bps),                             // 12
            mk("FixedStr8", 16, 8, LayoutKind::FixedStr { cap: 8 }),      // 13
            mk("ArrU8_2", 2, 1, LayoutKind::Array { elem_layout: 6, cap: 2, stride: 1 }), // 14
            mk("RingI64_2", 32, 8, LayoutKind::RingBuf { elem_layout: 5, cap: 2, stride: 8, slots_off: 16 }), // 15
            mk("OptU8", 2, 1, LayoutKind::Option { payload_off: 1, some_layout: 6 }), // 16
            mk("ResU8I8", 2, 1, LayoutKind::Result { payload_off: 1, ok_layout: 6, err_layout: 2 }), // 17
            mk(
                "EnumTag2",
                16,
                8,
                LayoutKind::Enum {
                    tag_bytes: 2,
                    payload_off: 8,
                    variants: vec![
                        VariantDesc { name: "A".into(), is_initial: false, is_terminal: false, fields: vec![] },
                        VariantDesc {
                            name: "B".into(),
                            is_initial: false,
                            is_terminal: false,
                            fields: vec![FieldDesc { name: "x".into(), offset: 0, layout_id: 5, refinement: None }],
                        },
                    ],
                },
            ), // 18
            mk(
                "EnumTag0",
                0,
                1,
                LayoutKind::Enum {
                    tag_bytes: 0,
                    payload_off: 0,
                    variants: vec![VariantDesc { name: "Only".into(), is_initial: false, is_terminal: false, fields: vec![] }],
                },
            ), // 19
            mk(
                "StructS",
                16,
                8,
                LayoutKind::Struct {
                    fields: vec![
                        FieldDesc { name: "a".into(), offset: 0, layout_id: 5, refinement: None },
                        FieldDesc { name: "b".into(), offset: 8, layout_id: 1, refinement: None },
                    ],
                },
            ), // 20
            mk("Str", 8, 8, LayoutKind::Str), // 21
        ];

        assert!(marshal_cold_host_val_for_layouts(&layouts, 0, &HostVal::Unit).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 1, &HostVal::Bool(true)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 2, &HostVal::I8(-3)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 3, &HostVal::I16(-300)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 4, &HostVal::I32(-30000)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 5, &HostVal::I64(42)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 6, &HostVal::U8(7)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 7, &HostVal::U16(700)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 8, &HostVal::U32(70000)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 9, &HostVal::U64(99)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 10, &HostVal::I128(-123456789)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 11, &HostVal::I64(100_000_000)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 12, &HostVal::I64(250)).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 13, &HostVal::FixedStr("abc".into())).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 13, &HostVal::FixedStr("0123456789".into())).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 14, &HostVal::Array(vec![HostVal::U8(1), HostVal::U8(2)])).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 14, &HostVal::Array(vec![HostVal::U8(1)])).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 15, &HostVal::RingBuf(vec![HostVal::I64(9)])).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 15, &HostVal::RingBuf(vec![HostVal::I64(1), HostVal::I64(2), HostVal::I64(3)])).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 16, &HostVal::Sum { tag: 0, fields: vec![] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 16, &HostVal::Sum { tag: 0, fields: vec![HostVal::U8(1)] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 16, &HostVal::Sum { tag: 1, fields: vec![HostVal::U8(9)] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 16, &HostVal::Sum { tag: 1, fields: vec![] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 16, &HostVal::Sum { tag: 2, fields: vec![] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 17, &HostVal::Sum { tag: 0, fields: vec![HostVal::U8(5)] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 17, &HostVal::Sum { tag: 1, fields: vec![HostVal::I8(-5)] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 17, &HostVal::Sum { tag: 1, fields: vec![] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 17, &HostVal::Sum { tag: 9, fields: vec![HostVal::U8(1)] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 18, &HostVal::Sum { tag: 0, fields: vec![] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 18, &HostVal::Sum { tag: 1, fields: vec![HostVal::I64(77)] }).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 18, &HostVal::Sum { tag: 1, fields: vec![] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 18, &HostVal::Sum { tag: 5, fields: vec![] }).is_err());
        // tag_bytes=0 走 marshal_cold_at `0 => {}` 后由 validate_external_bytes 拒绝
        assert!(marshal_cold_host_val_for_layouts(&layouts, 19, &HostVal::Sum { tag: 0, fields: vec![] }).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 20, &HostVal::Record(vec![HostVal::I64(1), HostVal::Bool(true)])).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 20, &HostVal::Record(vec![HostVal::I64(1)])).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 6, &HostVal::Bytes(vec![42])).is_ok());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 21, &HostVal::Str("no".into())).is_err());
        assert!(marshal_cold_host_val_for_layouts(&layouts, 999, &HostVal::Unit).is_err());
    }

    // 3.4 `VmTrapError::to_diagnostic` / `format_text` 全 14 陷阱变体 + `ConstNoopHost` / `StdConsoleHost` / `verify_cold_schema_compatibility`
    {
        let cat_zh = MessageCatalog::builtin(Locale::Zh);
        let cat_en = MessageCatalog::builtin(Locale::En);
        let bt = vec![TrapFrame {
            fn_name: "leaf".into(),
            file: "t.jian".into(),
            line: 12,
            pc: 3,
        }];
        let traps = [
            VmTrap::IntOverflow,
            VmTrap::FixedOverflow,
            VmTrap::DivByZero,
            VmTrap::IndexOutOfBounds,
            VmTrap::OutOfFuel,
            VmTrap::RequiresViolation,
            VmTrap::EnsuresViolation,
            VmTrap::RefinementViolation,
            VmTrap::Unreachable,
            VmTrap::StackOverflow,
            VmTrap::HostError("boom".into()),
            VmTrap::ColdSchemaMismatch("mismatch".into()),
            VmTrap::CoroPoolExhausted,
            VmTrap::InvalidCoroHandle,
        ];
        for tr in traps {
            let err = VmTrapError {
                trap: tr.clone(),
                backtrace: bt.clone(),
                index_oob: if matches!(tr, VmTrap::IndexOutOfBounds) {
                    Some((5, 3))
                } else {
                    None
                },
                fuel_limit: if matches!(tr, VmTrap::OutOfFuel) {
                    Some(100)
                } else {
                    None
                },
            };
            let d = err.to_diagnostic();
            assert_eq!(d.severity, Severity::Error);
            assert!(!err.format_text(&cat_zh).is_empty());
            assert!(!err.format_text(&cat_en).is_empty());
        }

        let mut noop = ConstNoopHost;
        assert!(noop.call_effect("Console", "print", &[]).is_err());
        let mut con = StdConsoleHost;
        assert!(con.call_effect("Other", "f", &[]).is_err());
        assert!(con.call_effect("Console", "bad", &[]).is_err());
        assert!(con.call_effect("Console", "print", &[HostVal::I64(1)]).is_err());

        assert!(verify_cold_schema_compatibility(&verified.module().cold_schemas, &verified).is_ok());
        let (_, cold_verified) =
            compile_ok("state ColdS { pub x: I64, }\npub fn main() -> I64 uses [] { return 0; }");
        let mut altered_schemas: Vec<ColdSchemaEntry> = cold_verified.module().cold_schemas.clone();
        altered_schemas[0].schema_hash[0] ^= 0xFF;
        assert!(verify_cold_schema_compatibility(&altered_schemas, &cold_verified).is_err());
    }
}

/// 4. `const_eval.rs` 全错误/求值路径 + `mir_iter.rs` 拥有型/借用型/异步/聚合迭代器全组合。
#[test]
fn pass2_04_const_eval_and_mir_iter_comprehensive_matrix() {
    // 4.1 `const_eval` 全量反例诊断
    assert_has_diag(
        "async const fn bad() -> I64 uses [] { return 1; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_CONST_FN_ASYNC_FORBIDDEN",
    );
    assert_has_diag(
        "const fn bad() -> I64 uses [Console] { return 1; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_CONST_FN_EFFECT_FORBIDDEN",
    );
    assert_has_diag(
        "state S { pub x: I64, }\nconst fn bad(v: StateView<S>) -> I64 reads [S] uses [] { return v.x; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
    );
    assert_has_diag(
        "const R: RingBuf<I64, 4> = RingBuf::new();\npub fn main() -> I64 uses [] { return 0; }",
        "E_CONST_INVALID_TYPE",
    );
    assert_has_diag(
        "const BIG: Array<I64, 9000> = [0; 9000];\npub fn main() -> I64 uses [] { return 0; }",
        "E_CONST_INVALID_TYPE",
    );
    assert_has_diag(
        "const A: I64 = B + 1;\nconst B: I64 = A + 1;\npub fn main() -> I64 uses [] { return A; }",
        "E_CONST_CYCLE",
    );
    assert_has_diag(
        "const fn divz(x: I64) -> I64 uses [] { return 10 / x; }\nconst BOOM: I64 = divz(0);\npub fn main() -> I64 uses [] { return BOOM; }",
        "E_CONST_EVAL_TRAP",
    );
    assert_has_diag(
        "const fn spin(n: I64) -> I64 uses [] { let mut s: I64 = 0; for i in 0..n { for j in 0..n { s = s + i + j; } } return s; }\nconst HALT: I64 = spin(2000);\npub fn main() -> I64 uses [] { return HALT; }",
        "E_CONST_EVAL_FUEL_EXCEEDED",
    );

    // 4.2 `const_eval` 合法复杂求值 + `mir_iter` 全组合（拥有型、借用型、异步、聚合元素、未消费警告）
    let rich_src = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
struct Pt {
    pub x: I64,
    pub y: I64,
}

const fn fib(n: I64) -> I64 uses [] {
    if n <= 1 { return n; }
    return fib(n - 1) + fib(n - 2);
}

const CAP: U64 = 4_u64;
const FIB6: I64 = fib(6);
const PT_WIRE: U64 = Pt::BYTES_LEN;
const CONST_PT: Pt = Pt { x: FIB6, y: 10 };

effect AsyncIO {
    async fn tick(v: I64) -> I64;
}

fn is_even(x: I64) -> Bool uses [] { return (x % 2) == 0; }
fn times2(x: I64) -> I64 uses [] { return x * 2; }
fn add_acc(acc: I64, x: I64) -> I64 uses [] { return acc + x; }
fn pt_is_pos(p: Pt) -> Bool uses [] { return p.x > 0; }
fn pt_shift(p: Pt) -> Pt uses [] { return Pt { x: p.x + 1, y: p.y }; }
fn pt_sum_acc(acc: I64, p: Pt) -> I64 uses [] { return acc + p.x + p.y; }
fn i128_is_big(v: I128) -> Bool uses [] { return v >= 2_i128; }
fn make_arr() -> Array<I64, 3> uses [] { return [1, 2, 3]; }
fn make_rb() -> RingBuf<I64, 3> uses [] {
    let mut r: RingBuf<I64, 3> = RingBuf::new();
    let _a: Bool = r.try_push(5);
    let _b: Bool = r.try_push(6);
    return r;
}

fn drive_owned_i64<I: Iterator<Item = I64>>(mut it: I) -> I64 uses [] {
    let mut sum: I64 = 0;
    for _step in 0..32 {
        match it.next() {
            Option::Some(v) => { sum = sum + v; }
            Option::None => { break; }
        }
    }
    return sum;
}

fn drive_owned_i128<I: Iterator<Item = I128>>(mut it: I) -> I64 uses [] {
    let mut cnt: I64 = 0;
    for _step in 0..16 {
        match it.next() {
            Option::Some(_) => { cnt = cnt + 1; }
            Option::None => { break; }
        }
    }
    return cnt;
}

pub async fn async_iter_containers() -> I64 uses [AsyncIO] {
    let arr: Array<I64, 3> = [10, 20, 30];
    let mut sum: I64 = 0;
    for x in arr.iter() {
        sum = sum + x;
    }
    for x in make_arr().iter() {
        sum = sum + x;
    }
    let rb: RingBuf<I64, 3> = make_rb();
    for x in rb.iter() {
        sum = sum + x;
    }
    for x in make_rb().iter() {
        sum = sum + x;
    }
    // 拥有型迭代器允许跨 await 挂起
    for v in (1_i64..=4_i64).iter().step_by(1_u64).take(3_u64) {
        let tv: I64 = await AsyncIO.tick(v);
        sum = sum + tv;
    }
    return sum;
}

pub fn test_all_iters() -> I64 uses [] {
    let mut score: I64 = 0;

    // 1. 拥有型迭代器经泛型单态化全组合子实测：Range(含 inclusive & I128)、take/skip/step_by/filter/map/chain + 全部消费者
    let owned_combo_sum: I64 = drive_owned_i64(
        (0_i64..10_i64)
            .iter()
            .skip(1_u64)
            .take(8_u64)
            .step_by(2_u64)
            .filter(is_even)
            .map(times2)
            .chain((10_i64..=12_i64).iter()),
    );
    if owned_combo_sum == 33 { score = score + 1; }

    let c1: U64 = (0_i64..10_i64).iter().skip(1_u64).take(8_u64).step_by(2_u64).count();
    if c1 == 4_u64 { score = score + 1; }

    let s2: I64 = (1_i64..=6_i64).iter().filter(is_even).map(times2).sum();
    if s2 == 24 { score = score + 1; }

    let has11: Bool = (1_i64..4_i64).iter().chain((10_i64..=12_i64).iter()).any(is_even);
    if has11 { score = score + 1; }

    if (2_i64..=6_i64).iter().step_by(2_u64).all(is_even) { score = score + 1; }

    let r5: Option<I64> = (1_i64..=5_i64).iter().find(is_even);
    if r5 == Option::Some(2) { score = score + 1; }

    let r6: I64 = (1_i64..=4_i64).iter().fold(100, add_acc);
    if r6 == 110 { score = score + 1; }

    // 拥有型 I128 区间 + 逐次 next()
    let c128: I64 = drive_owned_i128((1_i128..=4_i128).iter().filter(i128_is_big));
    if c128 == 3 {
        score = score + 1;
    }

    // 2. 借用型聚合结构体容器管道（Array/Slice/RingBuf + filter/map/chain/find/fold/for）
    let pts: Array<Pt, CAP> = [
        Pt { x: -1, y: 1 },
        Pt { x: 2, y: 3 },
        Pt { x: 4, y: 5 },
        CONST_PT,
    ];
    let sl: Slice<Pt> = pts.as_slice();
    let folded: I64 = sl.iter().filter(pt_is_pos).map(pt_shift).fold(0, pt_sum_acc);
    if folded > 0 && PT_WIRE == 16_u64 {
        score = score + 1;
    }
    let found_pt: Option<Pt> = pts.iter().filter(pt_is_pos).find(pt_is_pos);
    if found_pt == Option::Some(Pt { x: 2, y: 3 }) {
        score = score + 1;
    }

    // 借用型 + 拥有型混合 chain + 借用型 I128 区间
    let a: Array<I64, 2> = [1, 2];
    let chained_sum: I64 = a
        .iter()
        .chain((3_i64..=5_i64).iter())
        .skip(1_u64)
        .take(3_u64)
        .step_by(1_u64)
        .sum();
    if chained_sum == 9 { score = score + 1; } // 2 + 3 + 4 = 9

    let mut i128_cnt: I64 = 0;
    for _x in (0_i128..3_i128).iter() {
        i128_cnt = i128_cnt + 1;
    }
    if i128_cnt == 3 { score = score + 1; }

    // RingBuf 借用管道 + 消费者
    let rb: RingBuf<I64, 3> = make_rb();
    let mut rb_sum: I64 = 0;
    for v in rb.iter().map(times2) {
        rb_sum = rb_sum + v;
    }
    if rb_sum == 22 { score = score + 1; }

    return score;
}

pub fn test_step_zero_trap(k: U64) -> U64 uses [] {
    return (0_i64..5_i64).iter().step_by(k).count();
}

pub fn main() -> I64 uses [] {
    return test_all_iters();
}
"#;
    let (_, verified) = compile_ok(rich_src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut cap = CaptureHost::new();
    let res = vm.call_by_name("test_all_iters", &[], &mut cap).unwrap();
    assert_eq!(res, HostVal::I64(13));

    // 动态 step_by(0) 触发 RequiresViolation
    let err = vm
        .call_by_name("test_step_zero_trap", &[VmArg::Val(HostVal::U64(0))], &mut cap)
        .unwrap_err();
    assert_eq!(err.trap, VmTrap::RequiresViolation);

    // 异步容器迭代协程运行校验
    let mut h = CoroTestHost { mode: "ready" };
    // 注册 AsyncIO.tick 返回入参本身
    let mut cap_async = CaptureHost::new();
    cap_async.register("AsyncIO", |m, args| {
        if m == "tick" {
            Ok(args[0].clone())
        } else {
            Err("unexpected".into())
        }
    });
    let _ = &mut h;
    let step = vm
        .spawn_coro_by_name("async_iter_containers", &[], &mut cap_async)
        .expect("async iter ok");
    // arr(60) + make_arr(6) + rb(11) + make_rb(11) + (1..=4).take(3)(6) = 94
    assert_eq!(step, CoroStep::Ready(HostVal::I64(94)));

    // W_UNUSED_ITERATOR 警告校验
    let warn_out = check_source(
        "unused_iter.jian",
        "pub fn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; a.iter().take(1_u64); return 0; }",
    );
    assert!(warn_out
        .diagnostics
        .iter()
        .any(|d| d.code == "W_UNUSED_ITERATOR"));
}

/// 5. `checker_trait.rs` 全量诊断矩阵 + `derive_codec.rs` RFC 8259 / 线协议深度边界。
#[test]
fn pass2_05_checker_trait_and_derive_codec_exhaustive_diagnostics() {
    // 5.1 Trait 声明与 Impl 合法性全套错误诊断
    assert_has_diag(
        "trait T { type A; type A; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_TYPE",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; fn f(self) -> I64 uses []; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_FN",
    );
    assert_has_diag(
        "state S { pub x: I64, }\ntrait T { fn f(self) -> I64 reads [S, S] uses []; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_READS_STATE",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses [NoEff]; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_UNKNOWN_EFFECT",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses [Console, Console]; }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_USES_EFFECT",
    );
    assert_has_diag(
        "struct X { pub a: I64, }\nimpl NoTrait for X {}\npub fn main() -> I64 uses [] { return 0; }",
        "E_PARSE_UNKNOWN_TYPE",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nimpl T for I64<0..=10> { fn f(self) -> I64 uses [] { return 0; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_INVALID_TARGET",
    );
    assert_has_diag(
        "struct X { pub a: I64, }\nimpl Eq for X {}\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_BUILTIN_DERIVE_ONLY",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 uses [] { return 1; } }\nimpl T for X { fn f(self) -> I64 uses [] { return 2; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_DUPLICATE",
    );
    assert_has_diag(
        "trait T { type Out; fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { type Bogus = I64; fn f(self) -> I64 uses [] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_UNKNOWN_ITEM",
    );
    assert_has_diag(
        "trait T { type Out; fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { type Out = I64; type Out = U64; fn f(self) -> I64 uses [] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_TYPE",
    );
    assert_has_diag(
        "trait T { type Out; fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 uses [] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_MISSING_ITEM",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn g(self) -> I64 uses [] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_UNKNOWN_ITEM",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 uses [] { return 1; } fn f(self) -> I64 uses [] { return 2; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_FN",
    );
    assert_has_diag(
        "trait T { fn f(self, a: I64) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self, a: U64) -> U64 uses [] { return a; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_IMPL_SIG_MISMATCH",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 uses [Console] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_TRAIT_EFFECT_SUPERSET",
    );
    assert_has_diag(
        "state S { pub x: I64, }\ntrait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 reads [S] uses [] { return 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_TRAIT_READS_SUPERSET",
    );
    assert_has_diag(
        "trait T { fn f(self, a: I64, b: I64) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self, a: I64, a: I64) -> I64 uses [] { return a; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_PARAM",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nstruct X { pub a: I64, }\nimpl T for X { fn f(self) -> I64 uses [] { let _x: I64 = 1; } }\npub fn main() -> I64 uses [] { return 0; }",
        "E_MISSING_RETURN",
    );

    // 泛型函数限定符/重名参数/derive/format/BYTES_LEN 诊断
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nasync fn g<A: T>(x: A) -> I64 uses [] { return x.f(); }\npub fn main() -> I64 uses [] { return 0; }",
        "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nconst fn g<A: T>(x: A) -> I64 uses [] { return x.f(); }\npub fn main() -> I64 uses [] { return 0; }",
        "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
    );
    assert_has_diag(
        "trait T { fn f(self) -> I64 uses []; }\nfn g<A: T, A: T>(x: A) -> I64 uses [] { return x.f(); }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DUP_TYPE",
    );
    assert_has_diag(
        "@derive(Bogus)\nstruct X { pub a: I64, }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DERIVE_UNKNOWN",
    );
    assert_has_diag(
        "@derive(Eq, Eq)\nstruct X { pub a: I64, }\npub fn main() -> I64 uses [] { return 0; }",
        "E_DERIVE_DUPLICATE",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _s: Str = format(\"bad { unclosed\", 1); return 0; }",
        "E_FORMAT_SYNTAX",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _s: Str = format(\"only one {}\", 1, 2); return 0; }",
        "E_FORMAT_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let t: Str = \"hi\"; let _s: Str = format(t); return 0; }",
        "E_FORMAT_NOT_LITERAL",
    );

    // 5.2 `derive_codec.rs` 深度编解码：嵌套 Option<Option<T>>、三态 Enum、RingBuf、FixedStr、Bps、I128、JSON 转义与畸形输入矩阵
    let codec_src = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
enum Shape {
    UnitV,
    TupleV(I32, Bool),
    StructV { label: FixedStr<8>, price: Price },
}

@derive(Eq, Clone, Debug, Bytes, Json)
struct RichMsg {
    pub unit_f: Unit,
    pub nested_opt: Option<Option<U16>>,
    pub res_f: Result<I8, U8>,
    pub bps_f: Bps<-500..=500>,
    pub big: I128,
    pub shape: Shape,
    pub rb: RingBuf<I16, 3>,
    pub arr: Array<U8, 2>,
}

@derive(Eq, Clone, Debug, Json)
struct StrHolder {
    pub text: Str,
    pub px: Price,
}

pub fn test_rich_codec() -> I64 uses [] {
    let mut score: I64 = 0;
    let fs_opt: Option<FixedStr<8>> = FixedStr::from_str("ab\"\\");
    let fs: FixedStr<8> = match fs_opt {
        Option::Some(v) => v,
        Option::None => FixedStr::empty(),
    };
    let mut rb: RingBuf<I16, 3> = RingBuf::new();
    let _p1: Bool = rb.try_push(-12_i16);
    let _p2: Bool = rb.try_push(34_i16);
    let msg: RichMsg = RichMsg {
        unit_f: (),
        nested_opt: Option::Some(Option::None),
        res_f: Result::Err(9_u8),
        bps_f: -250,
        big: -9876543210123456_i128,
        shape: Shape::StructV { label: fs, price: -12.3456789_px },
        rb: rb,
        arr: [1_u8, 255_u8],
    };

    // Debug + Bytes + Json 往返
    let dbg: Str = format("m={} {{}}", msg);
    if dbg != "" { score = score + 1; }
    let raw: Array<U8, RichMsg::BYTES_LEN> = msg.to_bytes();
    match RichMsg::from_bytes(raw.as_slice()) {
        Result::Ok(m2) => { if m2 == msg { score = score + 1; } }
        Result::Err(_) => {}
    }
    let j: Str = msg.to_json();
    match RichMsg::from_json(j) {
        Result::Ok(m3) => { if m3 == msg { score = score + 1; } }
        Result::Err(_) => {}
    }

    // 覆盖 Shape::UnitV 与 Shape::TupleV + Option::Some(Option::Some(v)) + Result::Ok
    let msg_u: RichMsg = RichMsg {
        unit_f: (),
        nested_opt: Option::Some(Option::Some(77_u16)),
        res_f: Result::Ok(-5_i8),
        bps_f: 100,
        big: 0_i128,
        shape: Shape::TupleV(-99_i32, true),
        rb: RingBuf::new(),
        arr: [0_u8, 0_u8],
    };
    let raw_u: Array<U8, RichMsg::BYTES_LEN> = msg_u.to_bytes();
    if RichMsg::from_bytes(raw_u.as_slice()) == Result::Ok(msg_u.clone())
        && RichMsg::from_json(msg_u.to_json()) == Result::Ok(msg_u.clone())
    {
        score = score + 1;
    }

    // 覆盖 JSON 复杂转义（\u0041, \n, \r, \t, \", \\, \/）与定点负小数解析 + 畸形输入拒绝
    let h_ok: Result<StrHolder, Str> = StrHolder::from_json(
        "  { \"text\" : \"A\\u0042\\n\\r\\t\\\"\\\\\\/\" , \"px\" : \"-0.00000001\" }  "
    );
    match h_ok {
        Result::Ok(h) => {
            let _j2: Str = h.to_json();
            let _d2: Str = format("{}", h);
            if h.px == -0.00000001_px { score = score + 1; }
        }
        Result::Err(_) => {}
    }

    // 畸形 JSON 矩阵（坏转义、非法十六进制、缺字段、重复字段、未知字段、尾随垃圾、定点超精度、整数溢出）
    let mut bad_cnt: I64 = 0;
    if StrHolder::from_json("{\"text\":\"\\uZZZZ\",\"px\":\"1\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"\\x\",\"px\":\"1\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"text\":\"b\",\"px\":\"1\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"1\",\"extra\":2}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"1\"} trailing").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"1.123456789\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"99999999999999999\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if StrHolder::from_json("{\"text\":\"a\",\"px\":\"1.\"}").is_err() { bad_cnt = bad_cnt + 1; }
    if bad_cnt == 10 { score = score + 1; }

    return score;
}

pub fn main() -> I64 uses [] {
    return test_rich_codec();
}
"#;
    let mut host = CaptureHost::new();
    let (ret, _) = run_source_on_vm("codec_pass2.jian", codec_src, VmConfig::default(), &mut host)
        .expect("codec_pass2 run");
    assert_eq!(ret, 6);
}

/// 6. `@derive` 字段校验、UFCS 歧义、`const_eval` 全 AST 依赖扫描与 `VmCore::jit_*` 边界防御。
#[test]
fn pass2_06_derive_ufcs_const_ast_and_bridge_guards() {
    // 6.1 `@derive` 全量拒绝矩阵（MoveLinear/状态机、空枚举、含 Str、精化容器字段、非 Bytes T::BYTES_LEN）
    assert_has_diag(
        r#"
@derive(Clone, Bytes, Json)
state machine MiniSm {
    initial state Idle { n: I64 }
    terminal state Done {}
    event Go {}
    on Idle + Go -> Done {}
}
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_has_diag(
        r#"
@derive(Bytes, Json)
enum Empty {}
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_has_diag(
        r#"
@derive(Bytes)
struct HasStr { pub s: Str, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    assert_has_diag(
        r#"
@derive(Bytes, Json)
struct NestedRef { pub items: Array<I64<1..=10>, 2>, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    assert_has_diag(
        r#"
@derive(Json)
struct NestedRefJ { pub items: Array<I64<1..=10>, 2>, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_has_diag(
        r#"
struct Plain { pub a: I64, }
pub fn main() -> I64 uses [] {
    let _n: U64 = Plain::BYTES_LEN;
    return 0;
}
"#,
        "E_TRAIT_NOT_SATISFIED",
    );

    // 6.2 UFCS 歧义、未导入/不满足特征约束、泛型实参错误与合法 UFCS 调用
    assert_has_diag(
        r#"
trait A { fn ping(self) -> I64 uses []; }
trait B { fn ping(self) -> I64 uses []; }
struct X { pub v: I64, }
impl A for X { fn ping(self) -> I64 uses [] { return self.v + 1; } }
impl B for X { fn ping(self) -> I64 uses [] { return self.v + 2; } }
pub fn main() -> I64 uses [] {
    let x: X = X { v: 10 };
    return x.ping();
}
"#,
        "E_METHOD_AMBIGUOUS",
    );
    assert_has_diag(
        r#"
trait Need { fn go(self) -> I64 uses []; }
struct NoImpl { pub v: I64, }
fn run_need<T: Need>(x: T) -> I64 uses [] { return x.go(); }
pub fn main() -> I64 uses [] {
    let n: NoImpl = NoImpl { v: 1 };
    return run_need(n);
}
"#,
        "E_TYPE_MISMATCH",
    );
    assert_has_diag(
        r#"
trait Need { fn go(self) -> I64 uses []; }
struct OkImpl { pub v: I64, }
impl Need for OkImpl { fn go(self) -> I64 uses [] { return self.v; } }
fn run_need<T: Need>(x: T) -> I64 uses [] { return x.go(); }
pub fn main() -> I64 uses [] {
    let x: OkImpl = OkImpl { v: 1 };
    return run_need::<OkImpl, OkImpl>(x);
}
"#,
        "E_TYPE_MISMATCH",
    );

    // 合法 UFCS 与多形态 `const_eval` AST 扫描（涵盖 struct/enum/tuple/range/or 模式、Array/FixedStr/Refinement 常量容量、if/match/for）
    let ufcs_const_src = r#"
const LO: I64 = 1;
const HI: I64 = 10;
const ARR_N: U64 = 3_u64;
const STR_N: U64 = 8_u64;

@derive(Eq, Clone, Debug, Bytes, Json)
enum Tag {
    Zero,
    One(I64),
    Pair { a: I64, b: I64 },
}

const fn eval_rich(t: Tag, x: I64) -> I64 uses [] {
    let arr: Array<I64, ARR_N> = [LO, x, HI];
    let mut acc: I64 = 0;
    for i in 0_u64..3_u64 {
        acc = acc + arr[i];
    }
    let m: I64 = match t {
        Tag::Zero => 0,
        Tag::One(v) => v,
        Tag::Pair { a, b } => a + b,
    };
    let r: I64 = match x {
        LO..=HI => 5,
        _ => -5,
    };
    let o: Option<I64> = Option::Some(m + r);
    let u: I64 = match o {
        Option::Some(v) => v,
        Option::None => 0,
    };
    return acc + u;
}

const RES_C: I64 = eval_rich(Tag::Pair { a: 2, b: 3 }, 4);
const STR_OPT_LEN: U64 = Tag::BYTES_LEN;

trait A { fn ping(self) -> I64 uses []; }
trait B { fn ping(self) -> I64 uses []; }
struct X { pub v: I64, }
impl A for X { fn ping(self) -> I64 uses [] { return self.v + 1; } }
impl B for X { fn ping(self) -> I64 uses [] { return self.v + 2; } }

pub fn main() -> I64 uses [] {
    let x: X = X { v: 10 };
    let a: I64 = A::ping(x);
    let b: I64 = B::ping(x);
    let _fs: FixedStr<STR_N> = FixedStr::empty();
    let _bnd: I64<LO..=HI> = 5;
    if STR_OPT_LEN > 0_u64 {
        return a + b + RES_C;
    }
    return 0;
}
"#;
    let mut host = CaptureHost::new();
    let (ret, _) = run_source_on_vm("ufcs_const.jian", ufcs_const_src, VmConfig::default(), &mut host)
        .expect("ufcs_const ok");
    // a=11, b=12, RES_C = (1+4+10) + (2+3+5) = 25 => 48
    assert_eq!(ret, 48);

    // 6.3 `VmCore::jit_*` 直接错误边界防御（非法 opcode、非 STACK 指针、越界句柄、空 handler 栈）
    let (_, verified) = compile_ok("pub fn main() -> I64 uses [] { return 1; }");
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let core = vm.core_mut();
    assert!(core.jit_fixed_from_int(0, 9999, 1, 25).is_err());
    assert!(core.jit_narrow_or_method_op(0xFF, 0, 0, 0, 0, 0).is_err());
    assert!(core.jit_narrow_or_method_op(jian::jbc::Opcode::Nop as u8, 0, 0, 0, 0, 0).is_err());
    assert!(core.jit_i128_op(0xFF, 0, 0, &[0; 4], 0).is_err());
    assert!(core.jit_i128_op(jian::jbc::Opcode::Nop as u8, 0, 0, &[0; 4], 0).is_err());
    // I128 除零与负号溢出
    assert_eq!(
        core.jit_i128_op(
            jian::jbc::Opcode::I128Bin as u8,
            jian::jbc::ArithOp::Div as u8,
            0,
            &[10, 0, 0, 0],
            0
        ),
        Err(VmTrap::DivByZero)
    );
    assert_eq!(
        core.jit_i128_op(
            jian::jbc::Opcode::I128Bin as u8,
            jian::jbc::ArithOp::Rem as u8,
            0,
            &[10, 0, 0, 0],
            0
        ),
        Err(VmTrap::DivByZero)
    );
    assert_eq!(
        core.jit_i128_op(jian::jbc::Opcode::I128Neg as u8, 0, 0, &[0, 0x8000_0000_0000_0000, 0, 0], 0),
        Err(VmTrap::IntOverflow)
    );
    assert_eq!(
        core.jit_i128_op(
            jian::jbc::Opcode::I128Method as u8,
            jian::jbc::IntMethodOp::RemEuclid as u8,
            0,
            &[10, 0, 0, 0],
            0
        ),
        Err(VmTrap::DivByZero)
    );
    assert!(core.jit_cmp_eq_op(0xFF, 0, 0, 0, 0).is_err());
    assert!(core.jit_cmp_eq_op(jian::jbc::Opcode::Nop as u8, 0, 0, 0, 0).is_err());
    assert!(core.jit_cmp_eq_op(jian::jbc::Opcode::StrEq as u8, 0, 0, 99999, 99999).is_err());
    assert!(core.jit_derive_or_str_op(0xFF, 0, 0, [0; 4]).is_err());
    assert!(core.jit_derive_or_str_op(jian::jbc::Opcode::Nop as u8, 0, 0, [0; 4]).is_err());
    assert!(core.jit_derive_or_str_op(jian::jbc::Opcode::StrConcat as u8, 0, 0, [0, 9999, 0, 0]).is_err());
    assert!(core.jit_derive_or_str_op(jian::jbc::Opcode::LayoutToBytes as u8, 0, 0, [0; 4]).is_err());
    assert!(core.jit_derive_or_str_op(jian::jbc::Opcode::LayoutFromBytes as u8, 0, 0, [0; 4]).is_err());
    assert!(core.jit_derive_or_str_op(jian::jbc::Opcode::LayoutFromJson as u8, 0, 0, [0; 4]).is_err());
    assert!(core.jit_container_op(0xFF, 0, 0, &[0; 4]).is_err());
    assert!(core.jit_container_op(jian::jbc::Opcode::Nop as u8, 0, 0, &[0; 4]).is_err());
    assert!(core.jit_push_handler(9999, &[]).is_err());
    assert!(core.jit_pop_handler().is_err());
    let mark = core.save_handler_mark().expect("save mark");
    core.restore_handler_mark(mark);
}

/// 7. Tier-0 VM 全窄整数位宽（I8/I16/I32/U8/U16/U32）、I128、Fixed 与容器越界/溢出陷阱全矩阵。
#[test]
fn pass2_07_tier0_narrow_i128_fixed_and_container_traps() {
    let src = r#"
pub fn all_narrow_ops() -> I64 uses [] {
    let mut s: I64 = 0;
    // I8
    let a8: I8 = -10_i8;
    let b8: I8 = 3_i8;
    let r8: I8 = ((a8 + b8) - 1_i8) * 2_i8 / 2_i8 % 5_i8;
    let m8: I8 = (-r8).saturating_abs().saturating_add(120_i8).saturating_sub(5_i8).saturating_mul(2_i8).min(90_i8).max(-90_i8).rem_euclid(7_i8);
    if a8.checked_add(b8).is_some() && a8.checked_sub(b8).is_some() && a8.checked_mul(b8).is_some() && a8.checked_div(b8).is_some() && a8.abs().is_some() {
        s = s + I64::from(m8) + 1;
    }
    if (-128_i8).abs().is_none() && (120_i8).checked_add(20_i8).is_none() && (10_i8).checked_div(0_i8).is_none() {
        s = s + 1;
    }

    // I16
    let a16: I16 = -300_i16;
    let b16: I16 = 7_i16;
    let r16: I16 = ((a16 + b16) - 1_i16) * 2_i16 / 2_i16 % 11_i16;
    let m16: I16 = (-r16).saturating_abs().saturating_add(30000_i16).saturating_sub(5_i16).saturating_mul(2_i16).min(100_i16).max(-100_i16).rem_euclid(9_i16);
    if a16.checked_add(b16).is_some() && a16.checked_sub(b16).is_some() && a16.checked_mul(b16).is_some() && a16.checked_div(b16).is_some() && a16.abs().is_some() {
        s = s + I64::from(m16) + 1;
    }

    // I32
    let a32: I32 = -50000_i32;
    let b32: I32 = 13_i32;
    let r32: I32 = ((a32 + b32) - 1_i32) * 2_i32 / 2_i32 % 17_i32;
    let m32: I32 = (-r32).saturating_abs().saturating_add(100_i32).saturating_sub(5_i32).saturating_mul(2_i32).min(100_i32).max(-100_i32).rem_euclid(11_i32);
    if a32.checked_add(b32).is_some() && a32.checked_sub(b32).is_some() && a32.checked_mul(b32).is_some() && a32.checked_div(b32).is_some() && a32.abs().is_some() {
        s = s + I64::from(m32) + 1;
    }

    // U8 / U16 / U32
    let u8v: U8 = ((20_u8 + 5_u8) - 2_u8) * 2_u8 / 3_u8 % 7_u8;
    let u8m: U8 = u8v.saturating_add(250_u8).saturating_sub(10_u8).saturating_mul(2_u8).min(50_u8).max(5_u8).rem_euclid(6_u8);
    if u8v.checked_add(1_u8).is_some() && (250_u8).checked_add(20_u8).is_none() && (1_u8).checked_sub(5_u8).is_none() && (10_u8).checked_div(0_u8).is_none() {
        s = s + I64::from(u8m) + 1;
    }

    let u16v: U16 = ((400_u16 + 50_u16) - 2_u16) * 2_u16 / 3_u16 % 19_u16;
    let u16m: U16 = u16v.saturating_add(65000_u16).saturating_sub(10_u16).saturating_mul(2_u16).min(50_u16).max(5_u16).rem_euclid(6_u16);
    if u16v.checked_add(1_u16).is_some() && u16v.checked_sub(1_u16).is_some() && u16v.checked_mul(2_u16).is_some() && u16v.checked_div(2_u16).is_some() {
        s = s + I64::from(u16m) + 1;
    }

    let u32v: U32 = ((40000_u32 + 50_u32) - 2_u32) * 2_u32 / 3_u32 % 23_u32;
    let u32m: U32 = u32v.saturating_add(100_u32).saturating_sub(10_u32).saturating_mul(2_u32).min(50_u32).max(5_u32).rem_euclid(6_u32);
    if u32v.checked_add(1_u32).is_some() && u32v.checked_sub(1_u32).is_some() && u32v.checked_mul(2_u32).is_some() && u32v.checked_div(2_u32).is_some() {
        s = s + I64::from(u32m) + 1;
    }

    // I128 全方法 + 比较 + checked
    let x128: I128 = -1000_i128;
    let y128: I128 = 7_i128;
    let z128: I128 = ((x128 + y128) - y128) * 2_i128 / 2_i128 % 13_i128;
    let w128: I128 = (-z128).saturating_abs().saturating_add(y128).saturating_sub(1_i128).saturating_mul(2_i128).min(500_i128).max(-500_i128).rem_euclid(7_i128);
    if x128 < y128 && x128 <= y128 && y128 > x128 && y128 >= x128 && x128 != y128 && x128 == x128 {
        s = s + 1;
    }
    if x128.checked_add(y128).is_some() && x128.checked_sub(y128).is_some() && x128.checked_mul(y128).is_some() && x128.checked_div(y128).is_some() && x128.abs().is_some() {
        s = s + I64::try_from(w128).unwrap_or(0) + 1;
    }

    // Fixed 方法
    let px: Price = -10.5_px;
    if px.checked_add(1.0_px).is_some() && px.checked_sub(1.0_px).is_some() && px.abs().is_some() {
        let _sat: Price = px.saturating_abs().saturating_add(1.0_px).saturating_sub(0.5_px);
        s = s + 1;
    }
    return s;
}

pub fn trap_i8_ovf() -> I8 uses [] { let x: I8 = 127_i8; return x + 1_i8; }
pub fn trap_i8_div0(d: I8) -> I8 uses [] { let x: I8 = 10_i8; return x / d; }
pub fn trap_i8_rem0(d: I8) -> I8 uses [] { let x: I8 = 10_i8; return x % d; }
pub fn trap_i8_neg() -> I8 uses [] { let x: I8 = -128_i8; return -x; }
pub fn trap_u16_sub() -> U16 uses [] { let x: U16 = 0_u16; return x - 1_u16; }
pub fn trap_u32_div0(d: U32) -> U32 uses [] { let x: U32 = 5_u32; return x / d; }
pub fn trap_i128_div0(d: I128) -> I128 uses [] { let x: I128 = 5_i128; return x / d; }
pub fn trap_arr_oob(i: U64) -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; return a[i]; }
pub fn main() -> I64 uses [] { return all_narrow_ops(); }
"#;
    let (_, verified) = compile_ok(src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut cap = CaptureHost::new();
    let ok = vm.call_by_name("all_narrow_ops", &[], &mut cap).expect("narrow ops ok");
    assert!(matches!(ok, HostVal::I64(v) if v >= 10));

    assert_eq!(vm.call_by_name("trap_i8_ovf", &[], &mut cap).unwrap_err().trap, VmTrap::IntOverflow);
    assert_eq!(vm.call_by_name("trap_i8_div0", &[VmArg::Val(HostVal::I8(0))], &mut cap).unwrap_err().trap, VmTrap::DivByZero);
    assert_eq!(vm.call_by_name("trap_i8_rem0", &[VmArg::Val(HostVal::I8(0))], &mut cap).unwrap_err().trap, VmTrap::DivByZero);
    assert_eq!(vm.call_by_name("trap_i8_neg", &[], &mut cap).unwrap_err().trap, VmTrap::IntOverflow);
    assert_eq!(vm.call_by_name("trap_u16_sub", &[], &mut cap).unwrap_err().trap, VmTrap::IntOverflow);
    assert_eq!(vm.call_by_name("trap_u32_div0", &[VmArg::Val(HostVal::U32(0))], &mut cap).unwrap_err().trap, VmTrap::DivByZero);
    assert_eq!(vm.call_by_name("trap_i128_div0", &[VmArg::Val(HostVal::I128(0))], &mut cap).unwrap_err().trap, VmTrap::DivByZero);
    let oob = vm
        .call_by_name("trap_arr_oob", &[VmArg::Val(HostVal::U64(9))], &mut cap)
        .unwrap_err();
    assert_eq!(oob.trap, VmTrap::IndexOutOfBounds);
    assert_eq!(oob.index_oob, Some((9, 2)));
}

/// 8. `checker_trait.rs` 迭代器全组合子/消费者错误诊断与 `@derive(Bytes, Json)` 嵌套枚举/冷状态递归检验。
#[test]
fn pass2_08_iter_and_derive_recursive_diagnostics() {
    // 8.1 迭代器参数个数、零步长、回调返回非 Bool、非迭代器 chain、元素类型错配、非数值 sum 与链深超限
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().take().count(); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().step_by(0_u64).count(); return 0; }",
        "E_ITER_ZERO_STEP",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().filter().count(); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "fn bad_pred(x: I64) -> I64 uses [] { return x; }\npub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().filter(bad_pred).count(); return 0; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().map().count(); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().chain().count(); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().chain(123).count(); return 0; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().chain((0_u64..3_u64).iter()).count(); return 0; }",
        "E_TYPE_MISMATCH",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _c: U64 = (0_i64..5_i64).iter().count(1_u64); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _s: I64 = (0_i64..5_i64).iter().sum(1_u64); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let _n: Option<I64> = (0_i64..5_i64).iter().next(1_u64); return 0; }",
        "E_ARG_COUNT",
    );
    assert_has_diag(
        "pub fn main() -> I64 uses [] { let a: Array<Bool, 2> = [true, false]; let _s: Bool = a.iter().sum(); return 0; }",
        "E_TYPE_MISMATCH",
    );
    // 链深超限触发 take / filter / map / chain 四处 E_ITER_CHAIN_TOO_DEEP
    let deep16 = ".take(5_u64)".repeat(16);
    assert_has_diag(
        &format!("pub fn main() -> I64 uses [] {{ let _c: U64 = (0_i64..5_i64).iter(){deep16}.take(5_u64).count(); return 0; }}"),
        "E_ITER_CHAIN_TOO_DEEP",
    );
    assert_has_diag(
        &format!("fn p(x: I64) -> Bool uses [] {{ return x > 0; }}\npub fn main() -> I64 uses [] {{ let _c: U64 = (0_i64..5_i64).iter(){deep16}.filter(p).count(); return 0; }}"),
        "E_ITER_CHAIN_TOO_DEEP",
    );
    assert_has_diag(
        &format!("fn f(x: I64) -> I64 uses [] {{ return x; }}\npub fn main() -> I64 uses [] {{ let _c: U64 = (0_i64..5_i64).iter(){deep16}.map(f).count(); return 0; }}"),
        "E_ITER_CHAIN_TOO_DEEP",
    );
    assert_has_diag(
        &format!("pub fn main() -> I64 uses [] {{ let _c: U64 = (0_i64..5_i64).iter(){deep16}.chain((0_i64..1_i64).iter()).count(); return 0; }}"),
        "E_ITER_CHAIN_TOO_DEEP",
    );

    // 8.2 `@derive(Bytes, Json)` 嵌套空枚举、元组/结构体变体与 StateBlock 递归检查
    assert_has_diag(
        r#"
enum EmptyInner {}
@derive(Bytes, Json)
struct WrapEmpty { pub e: EmptyInner, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    assert_has_diag(
        r#"
enum EmptyInner {}
@derive(Json)
struct WrapEmptyJ { pub e: EmptyInner, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_has_diag(
        r#"
enum BadEnum {
    Tup(Str),
    St { msg: Str },
}
@derive(Bytes)
struct WrapEnum { pub e: BadEnum, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    assert_has_diag(
        r#"
@derive(Bytes, Json)
state ColdGood {
    pub x: I64,
    pub res: Result<U16, U8>,
}
enum BadJsonEnum {
    St { items: Array<I64<1..=5>, 2> },
}
@derive(Json)
struct WrapBadJsonEnum { pub e: BadJsonEnum, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_has_diag(
        r#"
state ColdBadRef {
    pub items: Array<I64<1..=5>, 2>,
}
@derive(Bytes, Json)
struct WrapState { pub s: ColdBadRef, }
pub fn main() -> I64 uses [] { return 0; }
"#,
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
}
