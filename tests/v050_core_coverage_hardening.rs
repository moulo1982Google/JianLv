//! `v0.5.0` 核心模块覆盖率加固与安全边界回归测试套件：
//! 重点覆盖 Step 4 新增与扩展的核心路径：
//! 1. `hot_heap.rs`：全类型聚合键（`encode_hot_key_from_agg` / `decode_key_into_agg`）、
//!    全类型 `AggBytes` 等值比较（`agg_bytes_eq_at`）、全类型 `Debug` 格式化、
//!    复合 `HotHandle` 深拷贝、Set/Map 墓碑紧缩、Pin/GC/OOM 边界与 RFC 8259 JSON 全语法矩阵；
//! 2. `std_hot.rs`：多种导入形式、冲突与未知符号/模块诊断、嵌套禁用容器与纯谓词拦截；
//! 3. `jbc_verify.rs`：`.jbc` v0.4 全量 12 条操作码（`0xB0..=0xBB`）与布局/版本负例矩阵；
//! 4. `hotfix_pack.rs` & `vm_hotfix.rs`：全量错误枚举双语诊断、`Display`、ABI 策略校验、
//!    异步 `main` 热更与跨 VM 基线不匹配保护；
//! 5. `desktop_update.rs` & `exe_pack.rs`：`state.meta` 损坏自愈、缺失槽回退、存活试启动互斥、
//!    陈旧锁清理、`mark_healthy` 版本失配与带内嵌公钥尾标自重打包剥离。

use jian::diag::{Diagnostic, Severity};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, HotJsonOp, HotListOp, HotMapOp, HotNewKind,
    HotSetOp, HotStrBufOp, JbcFunc, JbcModule, Opcode, RegTy, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
#[cfg(feature = "jit")]
use jian::jit_hook::ExecutionTier;
use jian::layout::{
    compute_cold_schema_hash, compute_cold_table_hash, layout_flags, ColdSchemaEntry,
    ColdSchemaRole, FieldDesc, LayoutKind, TypeLayout, VariantDesc,
};
use jian::vm::{CaptureHost, Vm, VmConfig, VmTrap};
use jian::{check_source, compile_hotfix_source_to_jbc, compile_to_jbc};
use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::desktop_update::{DesktopApplyOutcome, DesktopHotfixManager};
use jian_vm::ed25519::{ed25519_public_key_from_seed, ed25519_sign};
use jian_vm::exe_pack::{
    encode_hotfix_cfg_bytes, pack_exe_with_bundle, parse_embedded_bundle_from_slice,
    strip_verified_trailer_len, EmbeddedHotfixConfig,
};
use jian_vm::hot_heap::{
    parse_hot_json_decimal_lexeme, stringify_hot_json, HotHeapMode, HotJsonNode,
};
use jian_vm::hotfix_pack::{
    check_hotfix_export_abi_and_shadowing, encode_hotfix_pack, validate_app_id, ExportSigSpec,
    HotfixAbiPolicy, HotfixPackError, HotfixTrustPolicy,
};
use jian_vm::vm_hotfix::{HotfixCommitError, HotfixReject, PreparedHotfix};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "jit")]
use jian_jit::CraneliftJitEngine;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_v050_cov_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fmt_diags(diags: &[Diagnostic]) -> String {
    let cat = MessageCatalog::builtin(Locale::Zh);
    diags
        .iter()
        .map(|d| format!("[{}] {}", d.code, d.format_text(&cat)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn compile_verified(name: &str, src: &str) -> VerifiedModule {
    let (bytes, warns) = compile_to_jbc(name, src).unwrap_or_else(|ds| {
        panic!("compile_to_jbc({name}) failed:\n{}", fmt_diags(&ds));
    });
    let errs: Vec<_> = warns
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    assert!(errs.is_empty(), "unexpected errors:\n{}", fmt_diags(&errs));
    verify_jbc_bytes(name, &bytes).unwrap_or_else(|ds| {
        panic!("verify_jbc_bytes({name}) failed:\n{}", fmt_diags(&ds));
    })
}

fn compile_hotfix_verified(name: &str, src: &str) -> (Vec<u8>, VerifiedModule) {
    let (bytes, warns) = compile_hotfix_source_to_jbc(name, src).unwrap_or_else(|ds| {
        panic!(
            "compile_hotfix_source_to_jbc({name}) failed:\n{}",
            fmt_diags(&ds)
        );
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

fn run_dual_tier_main(src: &str, cfg: VmConfig) -> (i64, String) {
    let ver = compile_verified("v050_dual.jian", src);
    let mut vm0 = Vm::new(ver.clone(), cfg.clone()).unwrap();
    let mut host0 = CaptureHost::new();
    let code0 = vm0.run_main(&mut host0).unwrap();

    #[cfg(feature = "jit")]
    {
        let mut cfg1 = cfg;
        cfg1.exec_tier = ExecutionTier::JitEager;
        let mut vm1 = Vm::new(ver.clone(), cfg1).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut host1 = CaptureHost::new();
        let code1 = vm1.run_main(&mut host1).unwrap();
        assert_eq!(code0, code1, "Tier-0 与 Tier-1 返回码必须一致");
        assert_eq!(host0.stdout, host1.stdout, "Tier-0 与 Tier-1 输出必须一致");
    }

    (code0, host0.stdout)
}

fn assert_check_err(src: &str, expected_code: &str) {
    let out = check_source("neg_v050.jian", src);
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "expected diagnostic '{expected_code}', got:\n{}",
        fmt_diags(&out.diagnostics)
    );
}

// ============================================================================
// 1. `hot_heap.rs` 全类型聚合键编码/解码、等值、深拷贝、Debug 与 Set/Map 墓碑紧缩
// ============================================================================

#[test]
fn v050_01_hot_heap_rich_aggregates_keys_eq_clone_debug_and_compaction() {
    let src = r#"hotfix module;
import std::hot::{ StrBuf, List, Map, Set, Json };

@derive(Eq, Clone, Debug)
enum TagKind {
    Empty,
    Num(I64),
    Pair(Str, Bool),
    Wide(I128),
    Px(Price),
}

@derive(Eq, Clone, Debug)
struct RichKey {
    flag: Bool,
    i8v: I8,
    i16v: I16,
    i32v: I32,
    i64v: I64,
    i128v: I128,
    u8v: U8,
    u16v: U16,
    u32v: U32,
    u64v: U64,
    px: Price,
    bps: Bps<0..=10000>,
    s: Str,
    fs: FixedStr<8>,
    arr: Array<I32, 2>,
    rb: RingBuf<I64, 3>,
    opt: Option<Str>,
    res: Result<I64, Str>,
    tag: TagKind,
}

@derive(Eq, Clone, Debug)
struct RichVal {
    key: RichKey,
    list: List<Str>,
    buf: StrBuf,
    js: Json,
}

@derive(Eq, Clone, Debug)
enum HotEnum {
    Empty,
    WithList(List<I64>),
    WithVal(RichVal),
    WithOpt(Option<StrBuf>),
    WithRes(Result<StrBuf, Str>),
}

fn make_key(id: I64, label: Str, alt: Bool) -> RichKey uses [] {
    let mut rb: RingBuf<I64, 3> = RingBuf::new();
    rb.push_overwrite(id);
    rb.push_overwrite(id + 1);
    rb.push_overwrite(id + 2);
    let _: Option<I64> = rb.pop_front();
    rb.push_overwrite(id + 3);
    let b: Bps<0..=10000> = 250;
    let fs: FixedStr<8> = FixedStr<8>::from_str("BTCUSD").unwrap_or(FixedStr<8>::empty());
    let opt_v: Option<Str> = if alt { Option::Some(label) } else { Option::None };
    let res_v: Result<I64, Str> = if alt { Result::Ok(id) } else { Result::Err("err") };
    let tag_v: TagKind = if id == 1 {
        TagKind::Empty
    } else if id == 2 {
        TagKind::Num(id * 10)
    } else if id == 3 {
        TagKind::Pair(label, alt)
    } else if id == 4 {
        TagKind::Wide(I128::from(id) * 1000000_i128)
    } else {
        TagKind::Px(12.34_px)
    };
    return RichKey {
        flag: alt,
        i8v: -7_i8,
        i16v: -320_i16,
        i32v: -100000_i32,
        i64v: id,
        i128v: I128::from(id) - 999999999999_i128,
        u8v: 200_u8,
        u16v: 60000_u16,
        u32v: 4000000000_u32,
        u64v: 99_u64,
        px: -45.67_px,
        bps: b,
        s: label,
        fs: fs,
        arr: [1_i32, -2_i32],
        rb: rb,
        opt: opt_v,
        res: res_v,
        tag: tag_v,
    };
}

fn make_val(id: I64, label: Str, alt: Bool) -> RichVal uses [] {
    let mut ls: List<Str> = List::with_cap(4_u64);
    ls.push(label);
    ls.push("tail");
    let mut sb: StrBuf = StrBuf::with_cap(16_u64);
    sb.push_str(label);
    sb.push_byte(33_u8);
    let mut js: Json = Json::object();
    let _: Bool = js.set_field("id", Json::int(id));
    let _: Bool = js.set_field("ok", Json::bool(alt));
    return RichVal {
        key: make_key(id, label, alt),
        list: ls,
        buf: sb,
        js: js,
    };
}

fn main() -> I64 uses [] {
    // 1. 复合键 Map<RichKey, RichVal> 全操作 + keys() 解码 + 等值 + 深克隆 + Debug
    let mut m: Map<RichKey, RichVal> = Map::new();
    let k1: RichKey = make_key(1, "alpha", true);
    let k2: RichKey = make_key(2, "beta", false);
    let k3: RichKey = make_key(3, "gamma", true);
    let k4: RichKey = make_key(4, "delta", false);
    let k5: RichKey = make_key(5, "eps", true);
    let _: Option<RichVal> = m.insert(k1.clone(), make_val(1, "v1", true));
    let _: Option<RichVal> = m.insert(k2.clone(), make_val(2, "v2", false));
    let _: Option<RichVal> = m.insert(k3.clone(), make_val(3, "v3", true));
    let _: Option<RichVal> = m.insert(k4.clone(), make_val(4, "v4", false));
    let _: Option<RichVal> = m.insert(k5.clone(), make_val(5, "v5", true));
    let old_opt: Option<RichVal> = m.insert(k1.clone(), make_val(1, "v1_new", true));
    let got_old: Bool = match old_opt { Option::Some(_) => true, Option::None => false };
    let has_k3: Bool = m.contains_key(k3.clone());
    let keys: List<RichKey> = m.keys();
    let keys_len: U64 = keys.len();
    let keys_dbg: Str = format("{}", keys);
    let m_clone: Map<RichKey, RichVal> = m.clone();
    let m_eq1: Bool = m == m_clone;
    let _: Option<RichVal> = m.remove(k2.clone());
    let m_eq2: Bool = m != m_clone;
    let m_dbg: Str = format("{}", m);

    // 2. 复合键 Set<RichKey> 与各类标量 Set 墓碑紧缩 + to_list() + Debug
    let mut s_rich: Set<RichKey> = Set::new();
    let _: Bool = s_rich.insert(k1.clone());
    let _: Bool = s_rich.insert(k3.clone());
    let _: Bool = s_rich.insert(k4.clone());
    let _: Bool = s_rich.insert(k5.clone());
    let s_list: List<RichKey> = s_rich.to_list();
    let s_dbg: Str = format("{}", s_rich);
    let s_clone: Set<RichKey> = s_rich.clone();
    let s_eq: Bool = s_rich == s_clone;

    let mut s_compact: Set<I64> = Set::new();
    for i in 0..40 {
        let _: Bool = s_compact.insert(i);
    }
    for i in 0..30 {
        let _: Bool = s_compact.remove(i);
    }
    let s_rem: U64 = s_compact.len();
    let s_bool_dbg: Str = format("{}", s_compact);

    let mut s_bool: Set<Bool> = Set::new();
    let _: Bool = s_bool.insert(true);
    let _: Bool = s_bool.insert(false);
    let sb_dbg: Str = format("{}", s_bool);

    let mut s_px: Set<Price> = Set::new();
    let _: Bool = s_px.insert(0.05_px);
    let _: Bool = s_px.insert(-12.30_px);
    let spx_dbg: Str = format("{}", s_px);

    let mut s_bps: Set<Bps<0..=10000>> = Set::new();
    let bp1: Bps<0..=10000> = 150;
    let _: Bool = s_bps.insert(bp1);
    let sbps_dbg: Str = format("{}", s_bps);

    let mut s_fs: Set<FixedStr<8>> = Set::new();
    let _: Bool = s_fs.insert(FixedStr<8>::from_str("OK").unwrap_or(FixedStr<8>::empty()));
    let sfs_dbg: Str = format("{}", s_fs);

    let mut s_i128: Set<I128> = Set::new();
    let _: Bool = s_i128.insert(-1234567890123456_i128);
    let si128_dbg: Str = format("{}", s_i128);

    // 3. 含 HotHandle 的和类型 List<HotEnum> 存取、深拷贝、比较与 Debug
    let mut enums: List<HotEnum> = List::new();
    enums.push(HotEnum::Empty);
    let mut il: List<I64> = List::new();
    il.push(11);
    il.push(22);
    enums.push(HotEnum::WithList(il));
    enums.push(HotEnum::WithVal(make_val(2, "eval", false)));
    enums.push(HotEnum::WithOpt(Option::Some(StrBuf::from_str("hello\t\"world\""))));
    enums.push(HotEnum::WithOpt(Option::None));
    enums.push(HotEnum::WithRes(Result::Ok(StrBuf::from_str("ok_sb"))));
    enums.push(HotEnum::WithRes(Result::Err("bad_res")));
    let enums_clone: List<HotEnum> = enums.clone();
    let enums_eq: Bool = enums == enums_clone;
    let set_ok: Bool = enums.set(0_u64, HotEnum::Empty);
    let set_oob: Bool = enums.set(99_u64, HotEnum::Empty);
    let enums_dbg: Str = format("{}", enums);
    let _: Option<HotEnum> = enums.pop();
    let enums_neq: Bool = enums != enums_clone;
    let _: Option<HotEnum> = enums.get(2_u64);
    let _: Option<HotEnum> = enums.get(99_u64);

    // 4. StrBuf 与基础容器清空/空态路径
    let mut sb0: StrBuf = StrBuf::from_str("abc");
    let sb0_dbg: Str = format("{}", sb0);
    let sb0_c: StrBuf = sb0.clone();
    let sb0_eq: Bool = sb0 == sb0_c;
    sb0.clear();
    let sb0_empty: Bool = sb0.is_empty();
    let sb0_neq: Bool = sb0 != sb0_c;
    m.clear();
    s_rich.clear();
    enums.clear();

    let ok_all: Bool = got_old && has_k3 && (keys_len == 5_u64)
        && m_eq1 && m_eq2 && s_eq && (s_list.len() == 4_u64)
        && (s_rem == 10_u64) && enums_eq && enums_neq
        && set_ok && !set_oob && sb0_eq && sb0_empty && sb0_neq
        && m.is_empty() && s_rich.is_empty() && enums.is_empty();

    let _all_dbg: Str = format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        keys_dbg, m_dbg, s_dbg, s_bool_dbg, sb_dbg, spx_dbg, sbps_dbg, sfs_dbg, si128_dbg, enums_dbg, sb0_dbg
    );
    if ok_all { return 100; } else { return -1; }
}
"#;
    let (code, _) = run_dual_tier_main(src, VmConfig::default());
    assert_eq!(code, 100);
}

// ============================================================================
// 2. `hot_heap.rs` RFC 8259 JSON 全量转义、错误分支、序列化、比较与访问器矩阵
// ============================================================================

#[test]
fn v050_02_hot_json_rfc8259_full_parser_escapes_errors_stringify_and_eq() {
    // A. 直接覆盖 `parse_hot_json_decimal_lexeme` 与 `stringify_hot_json` 边界分支
    assert_eq!(
        parse_hot_json_decimal_lexeme("42").unwrap(),
        HotJsonNode::Int(42)
    );
    assert_eq!(
        parse_hot_json_decimal_lexeme("-0").unwrap(),
        HotJsonNode::DecimalStr("-0".into())
    );
    assert_eq!(
        parse_hot_json_decimal_lexeme("3.14159").unwrap(),
        HotJsonNode::DecimalStr("3.14159".into())
    );
    assert_eq!(
        parse_hot_json_decimal_lexeme("1.5e-10").unwrap(),
        HotJsonNode::DecimalStr("1.5e-10".into())
    );
    assert_eq!(
        parse_hot_json_decimal_lexeme("999999999999999999999999999").unwrap(),
        HotJsonNode::DecimalStr("999999999999999999999999999".into())
    );
    for bad in [
        "",
        "01",
        "-01",
        "-",
        "1.",
        "1.e2",
        "1e",
        "1e+",
        "1e-",
        "12abc",
        &"9".repeat(129),
    ] {
        assert!(
            parse_hot_json_decimal_lexeme(bad).is_err(),
            "expected bad decimal lexeme '{bad}' to fail"
        );
    }
    let ctrl_node = HotJsonNode::Str("\"\n\r\t\\\u{08}\u{0C}\u{01}\u{1F}".into());
    let mut escaped = String::new();
    stringify_hot_json(&ctrl_node, &mut escaped, 1024).unwrap();
    assert!(escaped.contains("\\u0001") && escaped.contains("\\u001f"));
    let mut tiny = String::new();
    assert!(stringify_hot_json(&ctrl_node, &mut tiny, 4).is_err());

    // B. 端到端 Tier-0 / Tier-1 双端执行完整 RFC 8259 合法与非法用例
    let src = r#"hotfix module;
import std::hot::{ Json, List };

fn unwrap_json(r: Result<Json, Str>) -> Json uses [] {
    return match r {
        Result::Ok(v) => v,
        Result::Err(_) => Json::null(),
    };
}

fn is_err_json(raw: Str) -> Bool uses [] {
    return match Json::parse(raw) {
        Result::Ok(_) => false,
        Result::Err(_) => true,
    };
}

fn main() -> I64 uses [] {
    // 合法转义（含代理对 \uD83D\uDE00 与控制字符）
    let j_esc: Json = unwrap_json(Json::parse(
        "{\"s\":\"a\\\"b\\\\c\\/d\\be\\ff\\ng\\rh\\ti\\u0041\\u0001\\uD83D\\uDE00\",\"n\":null,\"b\":true,\"f\":false,\"i\":-99,\"d\":-0,\"e\":1.25E+3,\"arr\":[1,2,{\"x\":3}]}"
    ));
    let s_out: Str = j_esc.stringify();
    let j_round: Json = unwrap_json(Json::parse(s_out));
    let eq_round: Bool = j_esc == j_round;
    let dbg_j: Str = format("{}", j_esc);

    // 各类类型错配访问器与比较不等分支
    let jn: Json = Json::null();
    let jb: Json = Json::bool(true);
    let ji: Json = Json::int(7);
    let jd: Json = unwrap_json(Json::decimal_str("12.345"));
    let jd_bad: Bool = match Json::decimal_str("01") {
        Result::Ok(_) => false,
        Result::Err(_) => true,
    };
    let js: Json = Json::str("hi");
    let mut ja: Json = Json::array();
    let _: Bool = ja.push(Json::int(1));
    let _: Bool = ja.push(Json::int(2));
    let mut jo: Json = Json::object();
    let _: Bool = jo.set_field("k", Json::int(1));
    let _: Bool = jo.set_field("k", Json::int(2));
    let rm_ok: Bool = jo.remove_field("k");
    let rm_miss: Bool = jo.remove_field("k");
    let rm_non_obj: Bool = ja.remove_field("k");
    let push_non_arr: Bool = jo.push(Json::null());
    let set_non_obj: Bool = ja.set_field("k", Json::null());
    let keys_non_obj: List<Str> = ja.keys();
    let keys_obj: List<Str> = j_esc.keys();

    let neq1: Bool = jn != jb;
    let neq2: Bool = ji != jd;
    let neq3: Bool = js != ja;
    let neq4: Bool = ja != jo;
    let len_sum: U64 = jn.len() + jb.len() + ji.len() + jd.len() + js.len() + ja.len() + j_esc.len();
    let null_ok: Bool = jn.is_null() && !jb.is_null();
    let as_checks: Bool = match jb.as_bool() { Option::Some(v) => v, Option::None => false }
        && match ji.as_bool() { Option::Some(_) => false, Option::None => true }
        && match ji.as_i64() { Option::Some(v) => v == 7, Option::None => false }
        && match jb.as_i64() { Option::Some(_) => false, Option::None => true }
        && match jd.as_decimal_str() { Option::Some(_) => true, Option::None => false }
        && match ji.as_decimal_str() { Option::Some(s) => s == "7", Option::None => false }
        && match jb.as_decimal_str() { Option::Some(_) => false, Option::None => true }
        && match js.as_str() { Option::Some(_) => true, Option::None => false }
        && match ji.as_str() { Option::Some(_) => false, Option::None => true }
        && match ja.get_index(0_u64) { Option::Some(_) => true, Option::None => false }
        && match ja.get_index(9_u64) { Option::Some(_) => false, Option::None => true }
        && match jo.get_index(0_u64) { Option::Some(_) => false, Option::None => true }
        && match j_esc.get_field("n") { Option::Some(_) => true, Option::None => false }
        && match j_esc.get_field("missing") { Option::Some(_) => false, Option::None => true }
        && match ja.get_field("a") { Option::Some(_) => false, Option::None => true };

    // 全部非法 RFC 8259 语法拒绝路径
    let all_bad_rejected: Bool = is_err_json("")
        && is_err_json("   ")
        && is_err_json("tru")
        && is_err_json("fal")
        && is_err_json("nul")
        && is_err_json("01")
        && is_err_json("-")
        && is_err_json("1.")
        && is_err_json("1e")
        && is_err_json("1e+")
        && is_err_json("123 456")
        && is_err_json("\"unterminated")
        && is_err_json("\"\\x\"")
        && is_err_json("\"\\u12\"")
        && is_err_json("\"\\u123g\"")
        && is_err_json("\"\\uD800\"")
        && is_err_json("\"\\uD800\\u0041\"")
        && is_err_json("\"\\uDC00\"")
        && is_err_json("[1,]")
        && is_err_json("[1 2]")
        && is_err_json("{1:2}")
        && is_err_json("{\"a\" 1}")
        && is_err_json("{\"a\":1,}")
        && is_err_json("{\"a\":1 \"b\":2}")
        && is_err_json("@");

    let _keep: Str = format("{}|{}", dbg_j, len_sum);
    if !eq_round { return -10; }
    if !jd_bad { return -11; }
    if !rm_ok { return -12; }
    if rm_miss { return -13; }
    if rm_non_obj { return -14; }
    if push_non_arr { return -15; }
    if set_non_obj { return -16; }
    if !keys_non_obj.is_empty() { return -17; }
    if keys_obj.len() != 8_u64 { return -18; }
    if !(neq1 && neq2 && neq3 && neq4) { return -19; }
    if !null_ok { return -20; }
    if !as_checks { return -21; }
    if !all_bad_rejected { return -22; }
    return 200;
}
"#;
    let (code, _) = run_dual_tier_main(src, VmConfig::default());
    assert_eq!(code, 200);
}

// ============================================================================
// 3. `std_hot.rs` 全导入变体与冷热防火墙诊断矩阵
// ============================================================================

#[test]
fn v050_03_std_hot_import_variants_and_diagnostics() {
    // 正例：模块导入 `import std::hot;`，模块别名 `import std::hot as h;`，单符号别名与分组别名
    let ok_mod = r#"hotfix module;
import std::hot;
fn main() -> I64 uses [] {
    let mut ls: hot::List<I64> = hot::List::new();
    ls.push(10);
    let mut sb: hot::StrBuf = hot::StrBuf::new();
    sb.push_str("ok");
    let mut mp: hot::Map<Str, I64> = hot::Map::new();
    let _: Option<I64> = mp.insert("k", 1);
    let mut st: hot::Set<I64> = hot::Set::new();
    let _: Bool = st.insert(2);
    let js: hot::Json = hot::Json::int(3);
    return I64::try_from(ls.len() + sb.len() + mp.len() + st.len() + js.len()).unwrap_or(0);
}
"#;
    let (code1, _) = run_dual_tier_main(ok_mod, VmConfig::default());
    assert_eq!(code1, 5);

    let ok_alias = r#"hotfix module;
import std::hot as h;
import std::hot::List as MyList;
import std::hot::{ Map as MyMap, Set as MySet };
fn main() -> I64 uses [] {
    let mut l: MyList<I64> = MyList::new();
    l.push(42);
    let mut m: MyMap<Str, I64> = MyMap::new();
    let _: Option<I64> = m.insert("a", 1);
    let mut s: MySet<I64> = MySet::new();
    let _: Bool = s.insert(9);
    let j: h::Json = h::Json::bool(true);
    if j.as_bool().unwrap_or(false) { return 42; } else { return 0; }
}
"#;
    let (code2, _) = run_dual_tier_main(ok_alias, VmConfig::default());
    assert_eq!(code2, 42);

    // 反例：覆盖 `std_hot.rs` 所有错误分支
    assert_check_err(
        "hotfix module;\nimport std::hot::Unknown;\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_UNKNOWN_SYMBOL",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::sub::Deep;\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_UNKNOWN_MODULE",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::sub::{ List };\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_UNKNOWN_MODULE",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::{ BadSym };\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_UNKNOWN_SYMBOL",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::List;\nimport std::hot::Map as List;\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_CONFLICT",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot;\nimport std::hot as hot;\nfn main() -> I64 uses [] { return 0; }\n",
        "E_IMPORT_CONFLICT",
    );
    // 不可哈希结构体（无 @derive(Eq) 或内含 HotHandle）
    assert_check_err(
        "hotfix module;\nimport std::hot::Set;\nstruct NoEq { x: I64 }\nfn main() -> I64 uses [] { let _s: Set<NoEq> = Set::new(); return 0; }\n",
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::{ List, Map };\n@derive(Eq)\nstruct HasHot { xs: List<I64> }\nfn main() -> I64 uses [] { let _m: Map<HasHot, I64> = Map::new(); return 0; }\n",
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    // 嵌套禁用元素类型（Option<Slice<I64>> / Result<Slice<I64>, I64>）
    assert_check_err(
        "hotfix module;\nimport std::hot::List;\nfn f() -> I64 uses [] { let _l: List<Option<Slice<I64>>> = List::new(); return 0; }\n",
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    assert_check_err(
        "hotfix module;\nimport std::hot::Map;\nfn f() -> I64 uses [] { let _m: Map<I64, Result<Slice<I64>, I64>> = Map::new(); return 0; }\n",
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    // 效应方法签名禁止携带 std::hot
    assert_check_err(
        "hotfix module;\nimport std::hot::StrBuf;\neffect BadEff { fn send(b: StrBuf) -> Unit; }\nfn main() -> I64 uses [] { return 0; }\n",
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    // 纯谓词内禁止调用 std::hot 方法
    assert_check_err(
        "hotfix module;\nimport std::hot::List;\nfn f(xs: List<I64>) -> I64 uses [] requires xs.len() > 0_u64 { return 0; }\n",
        "E_STD_HOT_FORBIDDEN_IN_PURE",
    );
}

// ============================================================================
// 4. `.jbc` v0.4 Verifier 全量 12 条操作码与布局负例矩阵（`jbc_verify.rs`）
// ============================================================================

fn make_hotfix_fn(reg_types: Vec<RegTy>, code: Vec<u64>) -> JbcFunc {
    let n = reg_types.len() as u16;
    JbcFunc {
        name: "f".into(),
        file: "t.jian".into(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: n,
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

fn base_hotfix_v04_module(layouts: Vec<TypeLayout>, func: JbcFunc) -> JbcModule {
    JbcModule {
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
        layouts,
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![func],
    }
}

fn std_v04_layouts() -> Vec<TypeLayout> {
    // L0=I64, L1=Str, L2=HotStrBuf, L3=HotList<I64>, L4=HotMap<I64,I64>, L5=HotSet<I64>, L6=HotJson,
    // L7=Option<I64>, L8=Result<Json,Str>, L9=Struct{sb:HotStrBuf}, L10=Option<Bool>, L11=Option<Str>,
    // L12=Option<Json>, L13=HotList<Str>, L14=Unit
    let l0 = TypeLayout {
        canonical_name: "I64".into(),
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
        kind: LayoutKind::Int(IntWidth::I64),
    };
    let l1 = TypeLayout {
        canonical_name: "Str".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
        kind: LayoutKind::Str,
    };
    let l2 = TypeLayout {
        canonical_name: "std::hot::StrBuf".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotStrBuf,
    };
    let l3 = TypeLayout {
        canonical_name: "std::hot::List<I64>".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotList { elem_layout: 0 },
    };
    let l4 = TypeLayout {
        canonical_name: "std::hot::Map<I64,I64>".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotMap {
            key_layout: 0,
            val_layout: 0,
        },
    };
    let l5 = TypeLayout {
        canonical_name: "std::hot::Set<I64>".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotSet { elem_layout: 0 },
    };
    let l6 = TypeLayout {
        canonical_name: "std::hot::Json".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotJson,
    };
    let l7 = TypeLayout {
        canonical_name: "Option<I64>".into(),
        size: 16,
        align: 8,
        flags: 0,
        kind: LayoutKind::Option {
            some_layout: 0,
            payload_off: 8,
        },
    };
    let l8 = TypeLayout {
        canonical_name: "Result<Json,Str>".into(),
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE | layout_flags::CONTAINS_STR,
        kind: LayoutKind::Result {
            ok_layout: 6,
            err_layout: 1,
            payload_off: 8,
        },
    };
    let l9 = TypeLayout {
        canonical_name: "WrapHot".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "sb".into(),
                offset: 0,
                layout_id: 2,
                refinement: None,
            }],
        },
    };
    let l10 = TypeLayout {
        canonical_name: "Option<Bool>".into(),
        size: 2,
        align: 1,
        flags: 0,
        kind: LayoutKind::Option {
            some_layout: 15,
            payload_off: 1,
        },
    };
    let l11 = TypeLayout {
        canonical_name: "Option<Str>".into(),
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
        kind: LayoutKind::Option {
            some_layout: 1,
            payload_off: 8,
        },
    };
    let l12 = TypeLayout {
        canonical_name: "Option<Json>".into(),
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::Option {
            some_layout: 6,
            payload_off: 8,
        },
    };
    let l13 = TypeLayout {
        canonical_name: "std::hot::List<Str>".into(),
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_HOT_HANDLE,
        kind: LayoutKind::HotList { elem_layout: 1 },
    };
    let l14 = TypeLayout {
        canonical_name: "Unit".into(),
        size: 0,
        align: 1,
        flags: layout_flags::POD_BITWISE_EQ,
        kind: LayoutKind::Unit,
    };
    let l15 = TypeLayout {
        canonical_name: "Bool".into(),
        size: 1,
        align: 1,
        flags: layout_flags::POD_BITWISE_EQ,
        kind: LayoutKind::Bool,
    };
    vec![l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15]
}

fn verify_bad_module(m: &JbcModule, expected_code: &str, label: &str) {
    let bytes = encode_jbc(m).expect("encode_jbc should succeed");
    let err = verify_jbc_bytes(label, &bytes)
        .err()
        .unwrap_or_else(|| panic!("{label}: expected verifier failure '{expected_code}'"));
    assert!(
        err.iter().any(|d| d.code == expected_code),
        "{label}: expected '{expected_code}', got:\n{}",
        fmt_diags(&err)
    );
}

#[test]
fn v050_04_jbc_v04_verifier_negative_matrix() {
    // 1. P2 布局反例：递归 HotList、HotList 装 StateBlock、StateBlock 装 HotHandle、CONTAINS_HOT_HANDLE | POD_BITWISE_EQ
    {
        let mut ls = std_v04_layouts();
        ls[3].kind = LayoutKind::HotList { elem_layout: 3 };
        let f = make_hotfix_fn(Vec::new(), vec![enc_ri(Opcode::Ret, 0, 0, 0)]);
        verify_bad_module(
            &base_hotfix_v04_module(ls, f),
            "E_JBC_RECURSIVE_LAYOUT",
            "recursive_hot_list",
        );
    }
    {
        let mut ls = std_v04_layouts();
        ls[9].flags = layout_flags::CONTAINS_HOT_HANDLE | layout_flags::POD_BITWISE_EQ;
        let f = make_hotfix_fn(Vec::new(), vec![enc_ri(Opcode::Ret, 0, 0, 0)]);
        verify_bad_module(
            &base_hotfix_v04_module(ls, f),
            "E_JBC_INVALID_LAYOUT",
            "hot_handle_with_pod_eq",
        );
    }
    {
        // StateBlock 携带 HotHandle 必须被 P2 拒绝
        let mut ls = std_v04_layouts();
        ls.push(TypeLayout {
            canonical_name: "BadState".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM | layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: "h".into(),
                    offset: 0,
                    layout_id: 2,
                    refinement: None,
                }],
            },
        });
        let f = make_hotfix_fn(Vec::new(), vec![enc_ri(Opcode::Ret, 0, 0, 0)]);
        verify_bad_module(
            &base_hotfix_v04_module(ls, f),
            "E_JBC_HOT_HANDLE_FORBIDDEN",
            "state_block_with_hot_handle",
        );
    }
    {
        // HotList 装入 StateBlock 必须被 P2 拒绝
        let mut ls = std_v04_layouts();
        let st_lid = ls.len() as u32;
        ls.push(TypeLayout {
            canonical_name: "ColdS".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM,
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: "v".into(),
                    offset: 0,
                    layout_id: 0,
                    refinement: None,
                }],
            },
        });
        ls[3].kind = LayoutKind::HotList {
            elem_layout: st_lid,
        };
        let f = make_hotfix_fn(Vec::new(), vec![enc_ri(Opcode::Ret, 0, 0, 0)]);
        verify_bad_module(
            &base_hotfix_v04_module(ls, f),
            "E_JBC_HOT_HANDLE_FORBIDDEN",
            "hot_list_with_state_block",
        );
    }

    // 2. P4 版本门槛：format_minor = 3 禁止 v0.4 指令
    {
        let mut f = make_hotfix_fn(
            vec![RegTy::HotHandle(2)],
            vec![
                enc_rrr(Opcode::HotNew, HotNewKind::StrBufNew as u8, 0, 0, 0),
                enc_ri(Opcode::Ret, 0, 0, 0),
            ],
        );
        f.param_reg_slots = 0;
        let mut m = base_hotfix_v04_module(std_v04_layouts(), f);
        m.format_minor = 3;
        verify_bad_module(&m, "E_JBC_INVALID_OPCODE", "v03_rejects_hot_new");
    }

    // 3. P4 各 v0.4 操作码非法编码与类型不匹配批量检验
    let bad_ins_cases: Vec<(&str, Vec<RegTy>, u64, &str)> = vec![
        (
            "hot_new_b_nonzero",
            vec![RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotNew, HotNewKind::StrBufNew as u8, 0, 0, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_bad_sub",
            vec![RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotNew, 99, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_strbuf_a_nonzero",
            vec![RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotNew, HotNewKind::StrBufNew as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_list_a_nonzero",
            vec![RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotNew, HotNewKind::ListNew as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_map_a_nonzero",
            vec![RegTy::HotHandle(4)],
            enc_rrr(Opcode::HotNew, HotNewKind::MapNew as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_set_a_nonzero",
            vec![RegTy::HotHandle(5)],
            enc_rrr(Opcode::HotNew, HotNewKind::SetNew as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_json_null_a_nonzero",
            vec![RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonNull as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_clone_aux_nonzero",
            vec![RegTy::HotHandle(2), RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotClone, 1, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_clone_mismatch",
            vec![RegTy::HotHandle(2), RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotClone, 0, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_clone_agg_aux_nonzero",
            vec![RegTy::MutPtr(9), RegTy::ConstPtr(9)],
            enc_rrr(Opcode::HotCloneAgg, 1, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_clone_agg_readonly_dst",
            vec![RegTy::ConstPtr(9), RegTy::ConstPtr(9)],
            enc_rrr(Opcode::HotCloneAgg, 0, 0, 1, 0),
            "E_JBC_WRITE_THROUGH_READONLY",
        ),
        (
            "hot_clone_agg_layout_mismatch",
            vec![RegTy::MutPtr(9), RegTy::ConstPtr(7)],
            enc_rrr(Opcode::HotCloneAgg, 0, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_clone_agg_non_ptr",
            vec![RegTy::I64, RegTy::I64],
            enc_rrr(Opcode::HotCloneAgg, 0, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_len_bad_aux",
            vec![RegTy::U64, RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotLen, 2, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_clear_bad_dst",
            vec![RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotClear, 0, 1, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_clear_json_forbidden",
            vec![RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotClear, 0, 0, 0, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_strbuf_bad_sub",
            vec![RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotStrBufOp, 9, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_strbuf_push_str_bad_dst",
            vec![RegTy::HotHandle(2), RegTy::Str],
            enc_rrr(Opcode::HotStrBufOp, HotStrBufOp::PushStr as u8, 1, 0, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_strbuf_push_byte_bad_dst",
            vec![RegTy::HotHandle(2), RegTy::U8],
            enc_rrr(Opcode::HotStrBufOp, HotStrBufOp::PushByte as u8, 1, 0, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_strbuf_as_str_bad_arg",
            vec![RegTy::Str, RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotStrBufOp, HotStrBufOp::AsStr as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_list_bad_sub",
            vec![RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotListOp, 9, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_list_push_bad_dst",
            vec![RegTy::HotHandle(3), RegTy::I64],
            enc_rrr(Opcode::HotListOp, HotListOp::Push as u8, 1, 0, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_list_pop_bad_arg",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotListOp, HotListOp::Pop as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_map_bad_sub",
            vec![RegTy::HotHandle(4)],
            enc_rrr(Opcode::HotMapOp, 9, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_map_keys_bad_arg",
            vec![RegTy::HotHandle(3), RegTy::HotHandle(4)],
            enc_rrr(Opcode::HotMapOp, HotMapOp::Keys as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_set_bad_sub",
            vec![RegTy::HotHandle(5)],
            enc_rrr(Opcode::HotSetOp, 9, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_set_to_list_bad_arg",
            vec![RegTy::HotHandle(3), RegTy::HotHandle(5)],
            enc_rrr(Opcode::HotSetOp, HotSetOp::ToList as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_bad_sub",
            vec![RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, 99, 0, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_parse_bad_arg",
            vec![RegTy::MutPtr(8), RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Parse as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_parse_readonly_dst",
            vec![RegTy::ConstPtr(8), RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Parse as u8, 0, 1, 0),
            "E_JBC_WRITE_THROUGH_READONLY",
        ),
        (
            "hot_json_parse_wrong_res",
            vec![RegTy::MutPtr(7), RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Parse as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_parse_non_ptr",
            vec![RegTy::I64, RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Parse as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_stringify_bad_arg",
            vec![RegTy::Str, RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Stringify as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_is_null_bad_arg",
            vec![RegTy::Bool, RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::IsNull as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_as_bool_bad_arg",
            vec![RegTy::MutPtr(10), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::AsBool as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_as_i64_bad_arg",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::AsI64 as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_as_str_bad_arg",
            vec![RegTy::MutPtr(11), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::AsStr as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_keys_bad_arg",
            vec![RegTy::HotHandle(13), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Keys as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_eq_bad_aux",
            vec![RegTy::Bool, RegTy::HotHandle(2), RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotEq, 2, 0, 1, 2),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_eq_mismatch_handles",
            vec![RegTy::Bool, RegTy::HotHandle(2), RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotEq, 0, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_gc_safepoint_nonzero",
            vec![],
            enc_ri(Opcode::HotGcSafepoint, 1, 0, 0),
            "E_JBC_INVALID_OPCODE",
        ),
    ];

    for (label, reg_types, ins, expected) in bad_ins_cases {
        let f = make_hotfix_fn(reg_types, vec![ins, enc_ri(Opcode::Ret, 0, 0, 0)]);
        verify_bad_module(&base_hotfix_v04_module(std_v04_layouts(), f), expected, label);
    }

    // 4. LayoutToBytes / LayoutFromBytes / LayoutToJson / LayoutFromJson 严禁作用于含 HotHandle 的布局
    for (label, op) in [
        ("layout_to_bytes_hot", Opcode::LayoutToBytes),
        ("layout_from_bytes_hot", Opcode::LayoutFromBytes),
        ("layout_to_json_hot", Opcode::LayoutToJson),
        ("layout_from_json_hot", Opcode::LayoutFromJson),
    ] {
        let f = make_hotfix_fn(
            vec![RegTy::MutPtr(9), RegTy::ConstPtr(9)],
            vec![enc_rrr(op, 0, 0, 1, 0), enc_ri(Opcode::Ret, 0, 0, 0)],
        );
        let bytes = encode_jbc(&base_hotfix_v04_module(std_v04_layouts(), f)).unwrap();
        assert!(
            verify_jbc_bytes(label, &bytes).is_err(),
            "{label}: verifier must reject bytes/json codec on CONTAINS_HOT_HANDLE layout"
        );
    }
}

// ============================================================================
// 5. `hotfix_pack.rs` & `vm_hotfix.rs` 诊断枚举、ABI 策略、异步入口与跨 VM 保护
// ============================================================================

#[test]
fn v050_05_hotfix_pack_and_vm_hotfix_errors_abi_and_async_main() {
    // A. `validate_app_id` 与 `encode_hotfix_pack` 边界检验
    assert!(validate_app_id("demo.app-1").is_ok());
    assert!(validate_app_id("").is_err());
    assert!(validate_app_id(&"a".repeat(129)).is_err());
    assert!(validate_app_id("bad/app").is_err());
    assert!(validate_app_id("bad\\app").is_err());
    assert!(validate_app_id("bad\0app").is_err());

    let (hf_jbc, hf_ver) = compile_hotfix_verified(
        "hf_v1.jian",
        "hotfix module;\npub fn calc(x: I64) -> I64 uses [] { return x + 1; }\n",
    );
    let base_ver = compile_verified(
        "base.jian",
        "hotfix module;\npub fn calc(x: I64) -> I64 uses [] { return x; }\nfn main() -> I64 uses [] { return calc(1); }\n",
    );

    // rev == 0、超短字节、过长 key_id、非 HOTFIX_PACK
    assert!(encode_hotfix_pack(0, "app", &hf_jbc, None).is_err());
    assert!(encode_hotfix_pack(1, "app", b"short", None).is_err());
    let seed = [7u8; 32];
    let long_kid = "k".repeat(129);
    assert!(encode_hotfix_pack(1, "app", &hf_jbc, Some((&seed, &long_kid))).is_err());
    let (normal_jbc, _) =
        compile_to_jbc("normal.jian", "fn main() -> I64 uses [] { return 1; }\n").unwrap();
    assert!(encode_hotfix_pack(1, "app", &normal_jbc, None).is_err());

    // B. 全量错误枚举的 `diag_code` / `to_diagnostics` / `Display` 及中英双语渲染
    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    let pack_errs = vec![
        HotfixPackError::InvalidPack("bad magic".into()),
        HotfixPackError::SignatureInvalid("bad sig".into()),
        HotfixPackError::AbiIncompatible("bad abi".into()),
        HotfixPackError::VersionDowngrade {
            highest_seen: 5,
            found: 3,
        },
        HotfixPackError::ShadowsColdFn("cold_fn".into()),
        HotfixPackError::Io("disk io".into()),
        HotfixPackError::VerifyFailed(vec![]),
    ];
    for e in &pack_errs {
        assert!(!e.diag_code().is_empty());
        assert!(!e.to_string().is_empty());
        for d in e.to_diagnostics("p.jhf") {
            assert!(!d.format_text(&zh).is_empty());
            assert!(!d.format_text(&en).is_empty());
        }
    }

    let rejects = vec![
        HotfixReject::Pack(HotfixPackError::InvalidPack("x".into())),
        HotfixReject::ColdSchemaMismatch(jian_vm::layout::ColdSchemaMismatch {
            state_name: "S".into(),
            expected_hex: "aa".into(),
            found_hex: "bb".into(),
        }),
        HotfixReject::ShadowsColdFn {
            fn_name: "f".into(),
        },
        HotfixReject::AbiIncompatible {
            detail: "sig".into(),
        },
        HotfixReject::JitCompileFailed("jit err".into()),
    ];
    for r in &rejects {
        assert!(!r.diag_code().is_empty());
        assert!(!r.to_string().is_empty());
        for d in r.to_diagnostics("p.jhf") {
            assert!(!d.format_text(&zh).is_empty());
            assert!(!d.format_text(&en).is_empty());
        }
    }

    let commit_errs = vec![
        HotfixCommitError::DrainPending {
            in_flight_coros: 2,
            external_inflight: 1,
        },
        HotfixCommitError::VersionDowngrade {
            highest_seen: 4,
            found: 4,
        },
        HotfixCommitError::BaseModuleMismatch,
        HotfixCommitError::NoRollbackTarget,
    ];
    for c in &commit_errs {
        assert!(!c.diag_code().is_empty());
        assert!(!c.to_string().is_empty());
        for d in c.to_diagnostics("p.jhf") {
            assert!(!d.format_text(&zh).is_empty());
            assert!(!d.format_text(&en).is_empty());
        }
    }

    // C. `HotfixAbiPolicy`（RequiredExports & MatchBaseHotfixExports）全分支
    assert!(check_hotfix_export_abi_and_shadowing(
        &base_ver,
        &hf_ver,
        &HotfixAbiPolicy::RequiredExports(vec![ExportSigSpec {
            name: "calc".into(),
            param_reg_tys: vec![RegTy::I64],
            has_sret: false,
            is_async: false,
            ret_reg_ty: RegTy::I64,
        }])
    )
    .is_ok());
    assert!(check_hotfix_export_abi_and_shadowing(
        &base_ver,
        &hf_ver,
        &HotfixAbiPolicy::RequiredExports(vec![ExportSigSpec {
            name: "missing_fn".into(),
            param_reg_tys: vec![],
            has_sret: false,
            is_async: false,
            ret_reg_ty: RegTy::I64,
        }])
    )
    .is_err());
    assert!(check_hotfix_export_abi_and_shadowing(
        &base_ver,
        &hf_ver,
        &HotfixAbiPolicy::RequiredExports(vec![ExportSigSpec {
            name: "calc".into(),
            param_reg_tys: vec![RegTy::U64],
            has_sret: false,
            is_async: false,
            ret_reg_ty: RegTy::I64,
        }])
    )
    .is_err());
    // MatchBaseHotfixExports 缺 main 与签名不匹配
    assert!(check_hotfix_export_abi_and_shadowing(
        &base_ver,
        &hf_ver,
        &HotfixAbiPolicy::MatchBaseHotfixExports
    )
    .is_err());
    let (_, hf_bad_sig) = compile_hotfix_verified(
        "hf_bad_sig.jian",
        "hotfix module;\npub fn calc(x: U64) -> I64 uses [] { return 0; }\nfn main() -> I64 uses [] { return 0; }\n",
    );
    assert!(check_hotfix_export_abi_and_shadowing(
        &base_ver,
        &hf_bad_sig,
        &HotfixAbiPolicy::MatchBaseHotfixExports
    )
    .is_err());

    // D. `PreparedHotfix::prepare` JIT 预编失败 + `BaseModuleMismatch` + 状态 getter
    let jhf = encode_hotfix_pack(1, "app", &hf_jbc, None).unwrap();
    fn fail_jit(_: &VerifiedModule) -> Result<Box<dyn jian::jit_hook::Tier1Engine>, String> {
        Err("synthetic jit failure".into())
    }
    let jit_err = PreparedHotfix::prepare(
        &jhf,
        &HotfixTrustPolicy::AllowUnsignedDev,
        Some("app"),
        &base_ver,
        &HotfixAbiPolicy::Any,
        Some(fail_jit),
    )
    .err()
    .unwrap();
    assert_eq!(jit_err.diag_code(), "E_JIT_COMPILE_FAILED");

    let prepared = PreparedHotfix::prepare(
        &jhf,
        &HotfixTrustPolicy::AllowUnsignedDev,
        Some("app"),
        &base_ver,
        &HotfixAbiPolicy::Any,
        None,
    )
    .unwrap();
    let other_base = compile_verified(
        "other_base.jian",
        "hotfix module;\nfn main() -> I64 uses [] { return 9; }\n",
    );
    let mut vm_other = Vm::new(other_base, VmConfig::default()).unwrap();
    assert_eq!(
        vm_other.commit_hotfix(prepared, 0).unwrap_err(),
        HotfixCommitError::BaseModuleMismatch
    );
    assert_eq!(vm_other.hotfix_epoch(), 0);
    assert_eq!(vm_other.highest_seen_rev(), 0);
    assert_eq!(vm_other.active_hotfix_rev(), 0);
    assert_eq!(vm_other.retired_hotfix_slot_count(), 0);
    assert_eq!(vm_other.reclaim_retired_hotfix_slots(), 0);
    assert!(!vm_other.main_is_async());
}

// ============================================================================
// 6. `desktop_update.rs` & `exe_pack.rs` 崩溃自愈、锁互斥与内嵌公钥剥离
// ============================================================================

#[test]
fn v050_06_desktop_update_corruption_recovery_lock_and_exe_pack_repack() {
    let dir = fresh_tmp_dir("desktop_cov");
    let mgr = DesktopHotfixManager::new(&dir);

    let (base_jbc, base_ver) = compile_hotfix_verified(
        "desk_base.jian",
        "hotfix module;\nfn main() -> I64 uses [] { return 1; }\n",
    );
    let (v1_jbc, _) = compile_hotfix_verified(
        "desk_v1.jian",
        "hotfix module;\nfn main() -> I64 uses [] { return 11; }\n",
    );
    let (v2_jbc, _) = compile_hotfix_verified(
        "desk_v2.jian",
        "hotfix module;\nfn main() -> I64 uses [] { return 22; }\n",
    );

    let seed = [0x42u8; 32];
    let pubkey = ed25519_public_key_from_seed(&seed);
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("k1".into(), pubkey)],
    };
    let v1_jhf = encode_hotfix_pack(1, "desk.app", &v1_jbc, Some((&seed, "k1"))).unwrap();
    let v2_jhf = encode_hotfix_pack(2, "desk.app", &v2_jbc, Some((&seed, "k1"))).unwrap();

    // 1. 初始无 state.meta -> Ok(None)
    assert!(mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap()
        .is_none());

    // 2. 损坏 state.meta 自愈重置回基线
    fs::write(dir.join("state.meta"), b"CORRUPTED_META").unwrap();
    assert!(mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap()
        .is_none());
    assert_eq!(mgr.state_meta().unwrap().unwrap().active_slot, 0);

    // 3. 正常暂存 v1 -> 首启 -> mark_healthy(错版本失败 / 正确版本成功)
    let out1 = mgr
        .stage_and_activate(
            &v1_jhf,
            &policy,
            Some("desk.app"),
            &base_ver,
            &base_jbc,
            &HotfixAbiPolicy::Any,
        )
        .unwrap();
    assert!(matches!(out1, DesktopApplyOutcome::Staged { rev: 1, .. }));
    let boot1 = mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap()
        .unwrap();
    assert_eq!(boot1.rev, 1);
    assert!(boot1.needs_mark_healthy);
    assert!(mgr.mark_healthy(999).is_err());
    mgr.mark_healthy(1).unwrap();

    // 4. Healthy 状态下当前槽文件被破坏 -> 自动回退基线并自愈
    fs::write(dir.join("slot_a.jhf"), b"broken_slot_bytes").unwrap();
    let healed = mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap();
    assert!(healed.is_none());

    // 5. 暂存 v2 -> 模拟另一存活进程持有 trial.owner（当前 PID）-> 只读回退且不破坏 Trial 状态
    let _ = mgr
        .stage_and_activate(
            &v2_jhf,
            &policy,
            Some("desk.app"),
            &base_ver,
            &base_jbc,
            &HotfixAbiPolicy::Any,
        )
        .unwrap();
    let boot2 = mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap()
        .unwrap();
    assert_eq!(boot2.rev, 2);
    // 模拟另一存活进程持有 trial.owner，二次启动应只读降级不回滚
    #[cfg(windows)]
    let live_other_pid: u32 = 4;
    #[cfg(not(windows))]
    let live_other_pid: u32 = 1;
    fs::write(dir.join("trial.owner"), format!("{live_other_pid}\n0\n")).unwrap();
    let concurrent = mgr
        .load_startup_hotfix(&base_jbc, &base_ver, &policy, Some("desk.app"))
        .unwrap();
    assert!(concurrent.is_none());
    // 写入陈旧/死亡锁文件应自动清理继续工作
    fs::write(dir.join("hotfix.lock"), "pid=999999999\nts_ms=0\n").unwrap();
    mgr.mark_healthy(2).unwrap();

    // 6. `exe_pack.rs` 带 `EmbeddedHotfixConfig` 打包、解析与自重打包尾标剥离
    let cfg = EmbeddedHotfixConfig {
        app_id: "desk.app".into(),
        pubkey,
    };
    let cfg_bytes = encode_hotfix_cfg_bytes("desk.exe", &cfg).unwrap();
    assert!(!cfg_bytes.is_empty());
    let fake_host = b"FAKE_EXE_HOST_BINARY_PREFIX_0123456789";
    let packed = pack_exe_with_bundle("desk.exe", fake_host, &base_jbc, None, Some(&cfg)).unwrap();
    let parsed = parse_embedded_bundle_from_slice("desk.exe", &packed)
        .unwrap()
        .expect("should parse embedded bundle with hotfix config");
    assert!(matches!(
        parsed.payload,
        jian_vm::exe_pack::EmbeddedPayloadRef::JbcOnly(j) if j == base_jbc.as_slice()
    ));
    let parsed_cfg = parsed.hotfix.expect("should contain hotfix config");
    assert_eq!(parsed_cfg.app_id, "desk.app");
    assert_eq!(parsed_cfg.pubkey, pubkey);
    assert_eq!(strip_verified_trailer_len(&packed), fake_host.len());

    // 顺带覆盖 ed25519_sign + cold_schema_hash 辅助组合
    let sig = ed25519_sign(&seed, b"smoke");
    assert_eq!(sig.len(), 64);
    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 7. `hot_heap.rs` Pin / GC 状态统计、栈槽容器扫描与全容器 OOM 防护
// ============================================================================

#[test]
fn v050_07_hot_heap_pin_gc_stats_and_oom_guards() {
    // A. IncrementalGc 高频分配触发多轮 Marking/Sweeping，涵盖 Array/RingBuf/Option/Result/Enum 栈槽扫描
    let src_gc = r#"hotfix module;
import std::hot::{ StrBuf, List, Map, Set, Json };

@derive(Eq, Clone, Debug)
enum Boxed {
    A(List<I64>),
    B(Map<Str, StrBuf>),
    C(I64),
}

fn main() -> I64 uses [] {
    let mut keep_arr: Array<List<I64>, 2> = [List::new(), List::new()];
    keep_arr[0_u64].push(7);
    keep_arr[1_u64].push(8);
    let mut keep_rb: RingBuf<StrBuf, 2> = RingBuf::new();
    keep_rb.push_overwrite(StrBuf::from_str("rb_alive"));
    let mut m: Map<Str, StrBuf> = Map::new();
    let _: Option<StrBuf> = m.insert("alive", StrBuf::from_str("v_alive"));
    let keep_enum: Boxed = Boxed::B(m);
    let keep_res: Result<Set<I64>, Str> = Result::Ok(Set::new());

    for i in 0..80 {
        let mut trash: List<Str> = List::with_cap(8_u64);
        trash.push("garbage_payload_0123456789_abcdef");
        trash.push("garbage_payload_9876543210_fedcba");
        let mut tj: Json = match Json::parse("{\"k\":[1,2,3,\"abc\"]}") {
            Result::Ok(v) => v,
            Result::Err(_) => Json::null(),
        };
        let _: Bool = tj.set_field("n", Json::int(i));
    }

    let ok_rb: Bool = match keep_rb.pop_front() {
        Option::Some(sb) => sb.as_str() == "rb_alive",
        Option::None => false,
    };
    let ok_enum: Bool = match keep_enum {
        Boxed::B(mp) => mp.contains_key("alive"),
        _ => false,
    };
    let ok_res: Bool = match keep_res {
        Result::Ok(st) => st.is_empty(),
        Result::Err(_) => false,
    };
    if ok_rb && ok_enum && ok_res && keep_arr[0_u64].len() == 1_u64 && keep_arr[1_u64].len() == 1_u64 {
        return 77;
    }
    return -1;
}
"#;
    let gc_cfg = VmConfig {
        hot_heap_mode: HotHeapMode::IncrementalGc {
            max_step_us: 100,
            alloc_trigger_bytes: 512,
        },
        max_hot_heap_bytes: 4 * 1024 * 1024,
        ..VmConfig::default()
    };
    let ver = compile_verified("v050_gc_cov.jian", src_gc);
    let mut vm = Vm::new(ver.clone(), gc_cfg.clone()).unwrap();
    let mut host = CaptureHost::new();
    let code = vm.run_main(&mut host).unwrap();
    assert_eq!(code, 77);
    let stats = vm.hot_heap_stats();
    assert!(stats.gc_steps > 0);
    assert!(stats.peak_bytes_used > 0);
    // 无效句柄 pin/unpin 返回错误或 false
    assert!(vm.pin_hot_root(0).is_err());
    assert!(!vm.unpin_hot_root(0));

    // B. 紧配额触发 `HotHeapOom`（分别覆盖 StrBuf / List / Map / Set / Json::parse）
    let oom_cases = [
        r#"hotfix module; import std::hot::StrBuf; fn main() -> I64 uses [] { let mut s: StrBuf = StrBuf::new(); for _ in 0..200 { s.push_str("0123456789abcdef0123456789abcdef"); } return 0; }"#,
        r#"hotfix module; import std::hot::List; fn main() -> I64 uses [] { let mut l: List<I64> = List::new(); for i in 0..400 { l.push(i); } return 0; }"#,
        r#"hotfix module; import std::hot::Map; fn main() -> I64 uses [] { let mut m: Map<I64, I64> = Map::new(); for i in 0..300 { let _: Option<I64> = m.insert(i, i); } return 0; }"#,
        r#"hotfix module; import std::hot::Set; fn main() -> I64 uses [] { let mut s: Set<I64> = Set::new(); for i in 0..300 { let _: Bool = s.insert(i); } return 0; }"#,
    ];
    for (idx, src) in oom_cases.iter().enumerate() {
        let v = compile_verified(&format!("oom_{idx}.jian"), src);
        let mut ovm = Vm::new(
            v,
            VmConfig {
                max_hot_heap_bytes: 512,
                ..VmConfig::default()
            },
        )
        .unwrap();
        let mut h = CaptureHost::new();
        let err = ovm
            .run_main(&mut h)
            .expect_err(&format!("oom case {idx} must trap"));
        assert_eq!(err.trap, VmTrap::HotHeapOom);
    }

    // 保持对 `compute_cold_schema_hash` / `compute_cold_table_hash` / `ColdSchemaEntry` / `VariantDesc` 的覆盖校验
    let sample_layouts = vec![
        TypeLayout {
            canonical_name: "I64".into(),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::I64),
        },
        TypeLayout {
            canonical_name: "E".into(),
            size: 16,
            align: 8,
            flags: 0,
            kind: LayoutKind::Enum {
                tag_bytes: 1,
                payload_off: 8,
                variants: vec![VariantDesc {
                    name: "A".into(),
                    is_initial: false,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "0".into(),
                        offset: 0,
                        layout_id: 0,
                        refinement: None,
                    }],
                }],
            },
        },
    ];
    let h = compute_cold_schema_hash(&sample_layouts, 1).unwrap();
    let th = compute_cold_table_hash(&[ColdSchemaEntry {
        canonical_name: "E".into(),
        layout_id: 1,
        role: ColdSchemaRole::RequiredByHotfix,
        size: 16,
        align: 8,
        schema_hash: h,
    }]);
    assert_ne!(th, [0u8; 32]);
}
