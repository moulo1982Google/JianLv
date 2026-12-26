//! Step 3B Phase C/D/E 集成测试套件：
//! - 支柱 3：`@derive(Eq, Clone, Debug, Bytes, Json)`、`T::BYTES_LEN`、`StateView<S>` 只读转发、`format(...)`、`.jbc` v0.3 安全与零泄漏、`export_abi_hash` V3（`T3-01..T3-12`）。

use jian::diag::{Diagnostic, Severity};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    dec_op_raw, enc_rrr, encode_jbc, fn_flags, JbcFunc, JbcModule, Opcode, RegTy,
    JBC_FORMAT_MAJOR,
};
use jian::jbc_verify::verify_jbc_bytes;
use jian::layout::{LayoutKind, TypeLayout};
use jian::pkg::ResolveOptions;
use jian::vm::{
    AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep, HostHandler, HostVal, Vm, VmArg,
    VmConfig, VmTrap, VmTrapError,
};
use jian::{
    check_project, check_source, compile_project_to_jbc, compile_to_jbc, run_source_on_vm,
    VmRunError,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

// ==================== T3-10 线程局部零堆分配统计器 ====================

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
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
    let count = ALLOC_COUNT.with(|c| c.get());
    (res, count)
}

// ==================== 公共测试辅助 ====================

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_step3b_c_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(par) = p.parent() {
        fs::create_dir_all(par).expect("mkdir");
    }
    fs::write(p, content).expect("write file");
}

fn fmt_diags(diags: &[Diagnostic]) -> String {
    let cat = MessageCatalog::builtin(Locale::Zh);
    diags
        .iter()
        .map(|d| format!("[{}] {}", d.code, d.format_text(&cat)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_ok(src: &str) -> (i64, String) {
    let mut host = CaptureHost::new();
    match run_source_on_vm("test.jian", src, VmConfig::default(), &mut host) {
        Ok((code, _)) => (code, host.stdout),
        Err(VmRunError::Diagnostics(ds)) => {
            panic!("expected OK, got diagnostics:\n{}", fmt_diags(&ds));
        }
        Err(VmRunError::Trap(t)) => {
            let cat = MessageCatalog::builtin(Locale::Zh);
            panic!("expected OK, got VM trap:\n{}", t.format_text(&cat));
        }
    }
}

fn run_trap(src: &str, config: VmConfig) -> VmTrapError {
    let mut host = CaptureHost::new();
    match run_source_on_vm("trap.jian", src, config, &mut host) {
        Ok((code, out)) => panic!("expected VM trap, got exit={code}, stdout={out:?}"),
        Err(VmRunError::Diagnostics(ds)) => {
            panic!("expected VM trap, got compile error:\n{}", fmt_diags(&ds));
        }
        Err(VmRunError::Trap(e)) => e,
    }
}

fn assert_err(src: &str, expected_code: &str) {
    let out = check_source("err.jian", src);
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error && d.code == expected_code),
        "expected error '{expected_code}', got:\n{}",
        fmt_diags(&out.diagnostics)
    );
}

// ==================== 支柱 3：@derive、T::BYTES_LEN、format 与 .jbc v0.3 ====================

#[test]
fn t3_01_derive_all_five_lossless_roundtrip_nested_and_multipkg_debug() {
    let src = r#"
unit Whole = Fixed<scale = 0> suffix wh;
unit Nano = Fixed<scale = 12> suffix nn;

@derive(Eq, Clone, Debug, Bytes, Json)
struct Empty {}

@derive(Eq, Clone, Debug, Bytes, Json)
enum Kind {
    Plain,
    Pair(I128, U64),
    Named { flag: Bool, code: I64<1..=100> },
}

@derive(Eq, Clone, Debug, Bytes, Json)
state ColdSnap {
    pub px: Price,
    pub wh: Whole,
    pub nn: Nano,
    pub fee: Bps<0..=10000>,
    pub big: I128,
    pub max_u: U64,
    pub sym: FixedStr<8>,
    pub nested_opt: Option<Option<I64>>,
    pub opt_unit: Option<Unit>,
    pub res: Result<I32, U8>,
    pub arr: Array<U16, 2>,
    pub rb: RingBuf<I64, 3>,
    pub kind: Kind,
}

fn main() -> I64 uses [] {
    // 1. 空结构体：1 字节 0x00 编解码往返 + Debug / Json
    let e0: Empty = Empty {};
    let eb: Array<U8, 1> = e0.to_bytes();
    let e_ok: Bool = eb[0_u64] == 0_u8
        && e0.debug_str() == "Empty {}"
        && e0.to_json() == "{}";
    let e_rt: Bool = match Empty::from_bytes(eb.as_slice()) {
        Result::Ok(e1) => e1.eq(e0.clone()),
        Result::Err(_) => false,
    };
    let e_jrt: Bool = match Empty::from_json(e0.to_json()) {
        Result::Ok(e2) => e2.eq(e0),
        Result::Err(_) => false,
    };

    // 2. 全类型复合冷态结构体 Bytes + Json + Debug + Clone + Eq 往返
    let sym: FixedStr<8> = FixedStr<8>::from_str("BTC").unwrap_or(FixedStr<8>::empty());
    let mut rb: RingBuf<I64, 3> = RingBuf::new();
    rb.push_overwrite(10);
    rb.push_overwrite(20);
    rb.push_overwrite(30);
    rb.push_overwrite(40);
    let snap: ColdSnap = ColdSnap {
        px: Price::from_raw(-9223372036854775808_i64),
        wh: Whole::from_raw(77),
        nn: Nano::from_raw(1234567890123_i64),
        fee: 25,
        big: -170141183460469231731687303715884105727_i128,
        max_u: 18446744073709551615_u64,
        sym: sym,
        nested_opt: Option::Some(Option::None),
        opt_unit: Option::Some(()),
        res: Result::Ok(-42_i32),
        arr: [1_u16, 65535_u16],
        rb: rb,
        kind: Kind::Named { flag: true, code: 42 },
    };

    let bytes: Array<U8, ColdSnap::BYTES_LEN> = snap.to_bytes();
    let b_ok: Bool = match ColdSnap::from_bytes(bytes.as_slice()) {
        Result::Ok(back) => back.eq(snap),
        Result::Err(_) => false,
    };

    let json_s: Str = snap.to_json();
    let j_ok: Bool = match ColdSnap::from_json(json_s) {
        Result::Ok(back) => back.eq(snap),
        Result::Err(_) => false,
    };

    // 顶层 I128 直接 to_bytes (16B) 往返测试（覆盖 4 槽 FFI 布局）
    let big_v: I128 = 12345678901234567890123456789_i128;
    let big_b: Array<U8, 16> = big_v.to_bytes();
    let big_ok: Bool = match I128::from_bytes(big_b.as_slice()) {
        Result::Ok(v) => v == big_v,
        Result::Err(_) => false,
    };

    if e_ok && e_rt && e_jrt && b_ok && j_ok && big_ok {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);

    // 3. 多包 Debug 剥离前缀简名一致性验证
    let root = fresh_dir("multipkg_debug");
    write_file(
        &root,
        "lib_a/Jian.toml",
        "[package]\nname = \"lib_a\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root,
        "lib_a/src/lib.jian",
        "@derive(Debug)\npub struct Point { pub x: I64, pub y: I64 }\n",
    );
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nlib_a = { path = \"../lib_a\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        r#"import lib_a::Point;
fn main() -> I64 uses [] {
    let p: Point = Point { x: 3, y: 4 };
    if p.debug_str() == "Point { x: 3, y: 4 }" {
        return 1;
    }
    return 0;
}
"#,
    );
    let (jbc_bytes, _) =
        compile_project_to_jbc(&root.join("app"), &ResolveOptions::default()).unwrap();
    let verified = verify_jbc_bytes("app", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(vm.run_main(&mut host).unwrap(), 1);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t3_02_bytes_len_and_golden_little_endian_wire_vector() {
    let src = r#"
@derive(Eq, Debug, Bytes)
struct Header {
    magic: U16,
    ok: Bool,
    tag: FixedStr<4>,
    seq: U32,
}

fn main() -> I64 uses [] {
    // Wire 布局：magic(2) + ok(1) + tag(4 len + 4 data = 8) + seq(4) = 15 字节
    let expected_len: U64 = Header::BYTES_LEN;
    let zeros: Array<U8, Header::BYTES_LEN> = [0_u8; Header::BYTES_LEN];
    let h: Header = Header {
        magic: 4660_u16,
        ok: true,
        tag: FixedStr<4>::from_str("AB").unwrap_or(FixedStr<4>::empty()),
        seq: 67305985_u32,
    };
    let wire: Array<U8, Header::BYTES_LEN> = h.to_bytes();
    // 外部手工金标小端字节向量逐字节核验（0x1234 -> [0x34=52, 0x12=18]; "AB" -> [65, 66, 0, 0]; 0x04030201 -> [1,2,3,4]）
    let golden: Array<U8, 15> = [
        52_u8, 18_u8,
        1_u8,
        2_u8, 0_u8, 0_u8, 0_u8,
        65_u8, 66_u8, 0_u8, 0_u8,
        1_u8, 2_u8, 3_u8, 4_u8,
    ];
    let mut eq_all: Bool = expected_len == 15_u64 && zeros.len() == 15_u64;
    for i in 0_u64..15_u64 {
        if wire[i] != golden[i] {
            eq_all = false;
        }
    }
    if eq_all {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

#[test]
fn t3_03_hotfix_state_view_forwarding_and_move_eq_no_consume() {
    let root = fresh_dir("hotfix_view_derive");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"hf_view\"\nversion = \"0.1.0\"\nkind = \"app\"\n",
    );
    write_file(
        &root,
        "src/cold.jian",
        r#"state module;
@derive(Eq, Clone, Debug, Bytes, Json)
pub state Vault {
    pub balance: I64,
    pub tag: FixedStr<4>,
}
"#,
    );
    write_file(
        &root,
        "src/hot.jian",
        r#"hotfix module;
import pkg::cold::Vault;

pub fn inspect_view(v: StateView<Vault>) -> Bool reads [Vault] uses [] {
    let d: Str = v.debug_str();
    let j: Str = v.to_json();
    let b: Array<U8, Vault::BYTES_LEN> = v.to_bytes();
    return d == "Vault { balance: 99, tag: \"OK\" }"
        && j == "{\"balance\":99,\"tag\":\"OK\"}"
        && b[0_u64] == 99_u8;
}
"#,
    );
    write_file(
        &root,
        "src/main.jian",
        r#"import pkg::cold::Vault;
import pkg::hot::inspect_view;

fn main() -> I64 reads [Vault] uses [] {
    let tag: FixedStr<4> = FixedStr<4>::from_str("OK").unwrap_or(FixedStr<4>::empty());
    let v1: Vault = Vault { balance: 99, tag: tag };
    let v2: Vault = Vault { balance: 99, tag: tag };
    // a.eq(b) 只读借用，绝不消费 MoveCloneable 实参 v1 / v2！
    let same1: Bool = v1.eq(v2);
    let same2: Bool = v2.eq(v1);
    let view_ok: Bool = inspect_view(v1.as_view());
    if same1 && same2 && view_ok && v1.balance == 99 && v2.balance == 99 {
        return 1;
    }
    return 0;
}
"#,
    );
    let (jbc_bytes, _) = compile_project_to_jbc(&root, &ResolveOptions::default()).unwrap();
    let verified = verify_jbc_bytes("hf_view", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(vm.run_main(&mut host).unwrap(), 1);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t3_04_format_display_escape_and_custom_debug_redaction() {
    let src = r#"
struct SecretKey {
    raw: I64,
}

impl Debug for SecretKey {
    fn debug_str(self) -> Str uses [] {
        return "***REDACTED***";
    }
}

fn show_generic<T: Debug>(x: T) -> Str uses [] {
    return format("g={}", x);
}

fn main() -> I64 uses [] {
    let id: I64 = 7;
    let px: Price = Price::from_raw(12345000000);
    let fs: FixedStr<8> = FixedStr<8>::from_str("ETH").unwrap_or(FixedStr<8>::empty());
    let name: Str = "Alice";
    let key: SecretKey = SecretKey { raw: 999999 };
    let s1: Str = format("id={} px={} fs={} name={} key={} {{ok}}", id, px, fs, name, key);
    let s2: Str = show_generic(key);
    let s3: Str = format("plain {{braces}}");
    if s1 == "id=7 px=123.45000000 fs=ETH name=Alice key=***REDACTED*** {ok}"
        && s2 == "g=***REDACTED***"
        && s3 == "plain {braces}"
    {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

#[test]
fn t3_05_from_bytes_malicious_inputs_return_err_never_trap() {
    let src = r#"
@derive(Eq, Bytes)
enum Choice {
    Zero,
    One(U8),
}

@derive(Eq, Bytes)
struct Rec {
    ok: Bool,
    score: I64<10..=20>,
    tag: FixedStr<4>,
    rb: RingBuf<U8, 2>,
    ch: Choice,
}

fn is_err(r: Result<Rec, Str>) -> Bool uses [] {
    return r.is_err();
}

fn main() -> I64 uses [] {
    let mut rb: RingBuf<U8, 2> = RingBuf::new();
    rb.push_overwrite(7_u8);
    let good: Rec = Rec {
        ok: true,
        score: 15,
        tag: FixedStr<4>::from_str("hi").unwrap_or(FixedStr<4>::empty()),
        rb: rb,
        ch: Choice::Zero,
    };
    let wire: Array<U8, Rec::BYTES_LEN> = good.to_bytes();

    // 1. 截断输入
    let short_buf: Array<U8, 4> = [1_u8, 0_u8, 0_u8, 0_u8];
    let e1: Bool = is_err(Rec::from_bytes(short_buf.as_slice()));

    // 2. 尾随多余字节
    let mut long_buf: Array<U8, 64> = [0_u8; 64];
    let e2: Bool = is_err(Rec::from_bytes(long_buf.as_slice()));

    // 3. 非法 Bool = 2（偏移 0）
    let mut bad_bool: Array<U8, Rec::BYTES_LEN> = wire;
    bad_bool[0_u64] = 2_u8;
    let e3: Bool = is_err(Rec::from_bytes(bad_bool.as_slice()));

    // 4. 精化字段 score 越界（= 5，偏移 1..9）
    let mut bad_ref: Array<U8, Rec::BYTES_LEN> = wire;
    bad_ref[1_u64] = 5_u8;
    let e4: Bool = is_err(Rec::from_bytes(bad_ref.as_slice()));

    // 5. FixedStr 尾随非零填充（tag 从偏移 9 开始：4B len + 4B data，data[2] 应为 0）
    let mut bad_pad: Array<U8, Rec::BYTES_LEN> = wire;
    bad_pad[15_u64] = 255_u8;
    let e5: Bool = is_err(Rec::from_bytes(bad_pad.as_slice()));

    // 6. FixedStr 非法 UTF-8（data[0] = 255）
    let mut bad_utf8: Array<U8, Rec::BYTES_LEN> = wire;
    bad_utf8[13_u64] = 255_u8;
    let e6: Bool = is_err(Rec::from_bytes(bad_utf8.as_slice()));

    // 7. RingBuf len > cap（rb 从偏移 17 开始，len = 5 > 2）
    let mut bad_rb: Array<U8, Rec::BYTES_LEN> = wire;
    bad_rb[17_u64] = 5_u8;
    let e7: Bool = is_err(Rec::from_bytes(bad_rb.as_slice()));

    // 8. Enum 越界 tag（ch 从偏移 23 开始，tag = 9）
    let mut bad_enum: Array<U8, Rec::BYTES_LEN> = wire;
    bad_enum[23_u64] = 9_u8;
    let e8: Bool = is_err(Rec::from_bytes(bad_enum.as_slice()));

    // 9. Enum 单元变体尾随非零填充（ch payload 偏移 24）
    let mut bad_enum_pad: Array<U8, Rec::BYTES_LEN> = wire;
    bad_enum_pad[24_u64] = 1_u8;
    let e9: Bool = is_err(Rec::from_bytes(bad_enum_pad.as_slice()));

    if e1 && e2 && e3 && e4 && e5 && e6 && e7 && e8 && e9 {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

#[test]
fn t3_06_from_json_surrogates_fixed_decimals_and_attack_vectors() {
    let src = r#"
@derive(Eq, Json)
struct OrderMsg {
    px: Price,
    note: Str,
    qty: I64<1..=100>,
}

fn main() -> I64 uses [] {
    // 1. 正例：UTF-16 合法代理对 \uD83D\uDE00 -> 😀 + Fixed 短小数 "12.5"
    let ok_json: Str = "{\"px\":\"12.5\",\"note\":\"\\uD83D\\uDE00\",\"qty\":50}";
    let p1: Bool = match OrderMsg::from_json(ok_json) {
        Result::Ok(m) => m.px == Price::from_raw(1250000000) && m.note == "😀" && m.qty == 50,
        Result::Err(_) => false,
    };

    // 2. 反例：孤立高代理项 \uD800
    let e1: Bool = OrderMsg::from_json("{\"px\":\"1\",\"note\":\"\\uD800\",\"qty\":50}").is_err();
    // 3. 反例：Fixed 超小数位（9 位 > 8）
    let e2: Bool = OrderMsg::from_json("{\"px\":\"1.123456789\",\"note\":\"a\",\"qty\":50}").is_err();
    // 4. 反例：Fixed 裸数字（非字符串）
    let e3: Bool = OrderMsg::from_json("{\"px\":12.5,\"note\":\"a\",\"qty\":50}").is_err();
    // 5. 反例：Fixed 科学计数法
    let e4: Bool = OrderMsg::from_json("{\"px\":\"1e2\",\"note\":\"a\",\"qty\":50}").is_err();
    // 6. 反例：未知键
    let e5: Bool = OrderMsg::from_json("{\"px\":\"1\",\"note\":\"a\",\"qty\":50,\"x\":1}").is_err();
    // 7. 反例：重复键
    let e6: Bool = OrderMsg::from_json("{\"px\":\"1\",\"px\":\"2\",\"note\":\"a\",\"qty\":50}").is_err();
    // 8. 反例：缺字段
    let e7: Bool = OrderMsg::from_json("{\"px\":\"1\",\"note\":\"a\"}").is_err();
    // 9. 反例：字段精化越界（qty = 101）
    let e8: Bool = OrderMsg::from_json("{\"px\":\"1\",\"note\":\"a\",\"qty\":101}").is_err();
    // 10. 反例：整数溢出
    let e9: Bool = I64::from_json("99999999999999999999999999999").is_err();
    // 11. 反例：畸形 JSON 语法
    let e10: Bool = OrderMsg::from_json("{bad").is_err();

    if p1 && e1 && e2 && e3 && e4 && e5 && e6 && e7 && e8 && e9 && e10 {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);

    // 12. 真实 64/65 层嵌套 JSON 递归深度边界测试（深度 64 成功、深度 65 精确触发 nesting depth exceeds 64）
    let mut layouts: Vec<TypeLayout> = Vec::with_capacity(66);
    layouts.push(TypeLayout {
        canonical_name: "I64".to_string(),
        kind: LayoutKind::Int(jian_vm::abi::IntWidth::I64),
        size: 8,
        align: 8,
        flags: 0,
    });
    for lvl in 1..=65u32 {
        let prev_size = layouts[(lvl - 1) as usize].size;
        layouts.push(TypeLayout {
            canonical_name: format!("Opt{lvl}"),
            kind: LayoutKind::Option {
                payload_off: 8,
                some_layout: lvl - 1,
            },
            size: 8 + prev_size,
            align: 8,
            flags: 0,
        });
    }
    let build_nested_json = |opt_layers: usize| -> String {
        // 最内层 Option<I64> 透明编码为 42，外层 (opt_layers - 1) 层 Option<Option<...>> 显式包 {"Some":...}
        let explicit_layers = opt_layers.saturating_sub(1);
        let mut s = String::new();
        for _ in 0..explicit_layers {
            s.push_str("{\"Some\":");
        }
        s.push_str("42");
        for _ in 0..explicit_layers {
            s.push('}');
        }
        s
    };
    let mut buf64 = vec![0u8; layouts[64].size as usize];
    let ok64 = jian_vm::derive_codec::decode_layout_json_into(
        &layouts,
        64,
        &build_nested_json(64),
        &mut buf64,
        |_| Ok(0),
    );
    assert!(ok64.is_ok(), "depth 64 nested JSON must succeed, got: {ok64:?}");

    let mut buf65 = vec![0u8; layouts[65].size as usize];
    let err65 = jian_vm::derive_codec::decode_layout_json_into(
        &layouts,
        65,
        &build_nested_json(65),
        &mut buf65,
        |_| Ok(0),
    )
    .expect_err("depth 65 nested JSON must fail MAX_JSON_DEPTH guard");
    assert!(
        err65.contains("nesting depth exceeds 64"),
        "expected 'nesting depth exceeds 64', got: {err65}"
    );
}

#[test]
fn t3_07_derive_static_rejections_and_hotfix_from_guard() {
    // 未知 derive
    assert_err(
        "@derive(Bogus)\nstruct S { x: I64 }\n",
        "E_DERIVE_UNKNOWN",
    );
    // 重复 derive
    assert_err(
        "@derive(Eq, Eq)\nstruct S { x: I64 }\n",
        "E_DERIVE_DUPLICATE",
    );
    // 修饰非类型项（fn）
    assert_err(
        "@derive(Debug)\nfn f() -> I64 uses [] { return 0; }\n",
        "E_DERIVE_INVALID_TARGET",
    );
    // StateMachine 禁 Clone / Bytes / Json
    let sm = "state machine M {\n    initial state A {}\n    terminal state B {}\n    event Go {}\n    on A + Go -> B {}\n}\n";
    for d in ["Clone", "Bytes", "Json"] {
        assert_err(
            &format!("@derive({d})\n{sm}"),
            "E_DERIVE_UNSUPPORTED_TARGET",
        );
    }
    // 0 变体空枚举禁 Bytes / Json（允许 Eq / Clone / Debug）
    assert_err(
        "@derive(Bytes)\nenum Empty {}\n",
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    assert_err(
        "@derive(Json)\nenum Empty {}\n",
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    // Bytes 禁 Str 字段
    assert_err(
        "@derive(Bytes)\nstruct S { s: Str }\n",
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    // Bytes 禁容器内嵌精化
    assert_err(
        "@derive(Bytes)\nstruct S { xs: Array<I64<1..=5>, 3> }\n",
        "E_DERIVE_BYTES_UNSUPPORTED_FIELD",
    );
    // Json 禁容器内嵌精化
    assert_err(
        "@derive(Json)\nstruct S { xs: Option<I64<1..=5>> }\n",
        "E_DERIVE_UNSUPPORTED_TARGET",
    );
    // @derive(Debug) 与手写 impl Debug 重复 -> E_IMPL_DUPLICATE
    assert_err(
        "@derive(Debug)\nstruct S { x: I64 }\nimpl Debug for S { fn debug_str(self) -> Str uses [] { return \"x\"; } }\n",
        "E_IMPL_DUPLICATE",
    );
    // hotfix 禁调 StateBlock::from_bytes / from_json
    let root = fresh_dir("hotfix_from_bytes");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"hf_from\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(&root, "src/lib.jian", "pub fn noop() -> I64 uses [] { return 0; }\n");
    write_file(
        &root,
        "src/cold.jian",
        "state module;\n@derive(Bytes, Json)\npub state S { pub v: I64 }\n",
    );
    write_file(
        &root,
        "src/hot.jian",
        r#"hotfix module;
import pkg::cold::S;
pub fn bad(s: Str) -> Bool uses [] {
    return S::from_json(s).is_ok();
}
"#,
    );
    let out = check_project(&root, &ResolveOptions::default()).unwrap();
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_HOTFIX_STATEFUL"),
        "expected E_HOTFIX_STATEFUL, got:\n{}",
        fmt_diags(&out.diagnostics)
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t3_08_format_static_rejections() {
    // 首参非字面量
    assert_err(
        "fn main() -> I64 uses [] { let t: Str = \"{}\"; let _s: Str = format(t, 1); return 0; }\n",
        "E_FORMAT_NOT_LITERAL",
    );
    // 语法错误：孤立 `{`、孤立 `}`、`{0}`
    assert_err(
        "fn main() -> I64 uses [] { let _s: Str = format(\"bad {\"); return 0; }\n",
        "E_FORMAT_SYNTAX",
    );
    assert_err(
        "fn main() -> I64 uses [] { let _s: Str = format(\"bad }\"); return 0; }\n",
        "E_FORMAT_SYNTAX",
    );
    assert_err(
        "fn main() -> I64 uses [] { let _s: Str = format(\"bad {0}\", 1); return 0; }\n",
        "E_FORMAT_SYNTAX",
    );
    // 参数数量不匹配
    assert_err(
        "fn main() -> I64 uses [] { let _s: Str = format(\"{} {}\", 1); return 0; }\n",
        "E_FORMAT_ARG_COUNT",
    );
    // 实参未实现 Debug
    assert_err(
        "struct Opaque { x: I64 }\nfn main() -> I64 uses [] { let o: Opaque = Opaque { x: 1 }; let _s: Str = format(\"{}\", o); return 0; }\n",
        "E_FORMAT_ARG_TYPE",
    );
}

#[test]
fn t3_09_jbc_v03_verifier_version_and_security_gates() {
    // 1. v0.2 模块夹带 v0.3 指令 StrConcat -> 必被 Verifier 拒绝
    let mut mod_v02 = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: 2,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: jian::layout::compute_cold_table_hash(&[]),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new(), "a".to_string()],
        const64: vec![],
        const128: vec![],
        jump_tables: vec![],
        layouts: vec![TypeLayout {
            canonical_name: "Str".to_string(),
            size: 8,
            align: 8,
            flags: jian::layout::layout_flags::CONTAINS_STR,
            kind: LayoutKind::Str,
        }],
        cold_schemas: vec![],
        effects: vec![],
        effect_call_sites: vec![],
        effect_handlers: vec![],
        functions: vec![JbcFunc {
            name: "bad_v02".to_string(),
            file: "bad.jbc".to_string(),
            module_kind: jian::ast::ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: RegTy::Void,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: vec![],
            reg_types: vec![RegTy::Str, RegTy::Str],
            required_effects: vec![],
            reads_states: vec![],
            code: vec![
                jian::jbc::enc_ri(Opcode::ConstStr, 0, 0, 0),
                enc_rrr(Opcode::StrConcat, 0, 1, 0, 0),
                jian::jbc::enc_ri(Opcode::RetVoid, 0, 0, 0),
            ],
            line_table: vec![],
        }],
    };
    let bytes_v02 = encode_jbc(&mod_v02).unwrap();
    let err_v02 = verify_jbc_bytes("bad_v02.jbc", &bytes_v02).unwrap_err();
    assert!(
        err_v02.iter().any(|d| d.code == "E_JBC_INVALID_OPCODE"),
        "v0.2 module with v0.3 StrConcat must fail verifier: {:?}",
        err_v02
    );

    // 2. 升至 v0.3 后同模块正常通过验证
    mod_v02.format_minor = 3;
    let bytes_v03 = encode_jbc(&mod_v02).unwrap();
    assert!(verify_jbc_bytes("ok_v03.jbc", &bytes_v03).is_ok());

    // 3. Hotfix 函数试图执行 LayoutFromBytes(StateBlock) -> Verifier P4 拒绝
    let src = r#"
@derive(Bytes)
state Cold { pub x: I64 }
fn f(b: Slice<U8>) -> Bool uses [] {
    return Cold::from_bytes(b).is_ok();
}
fn main() -> I64 uses [] { return 0; }
"#;
    let (raw_ok, _) = compile_to_jbc("hf_ver.jian", src).unwrap();
    let mut m = verify_jbc_bytes("hf_ver.jian", &raw_ok).unwrap().module().clone();
    // 篡改函数 `f` 为 IS_HOTFIX 后重新编码送入 Verifier，强制触发 P4 Fail-Closed 拦截！
    for f in &mut m.functions {
        if f.name == "f" {
            f.fn_flags |= fn_flags::IS_HOTFIX;
            f.module_kind = jian::ast::ModuleKind::Hotfix;
            assert!(f.code.iter().any(|&ins| {
                Opcode::from_u8(dec_op_raw(ins)) == Some(Opcode::LayoutFromBytes)
            }));
        }
    }
    let tampered = encode_jbc(&m).unwrap();
    assert!(
        verify_jbc_bytes("tampered_hf.jbc", &tampered).is_err(),
        "Hotfix function executing LayoutFromBytes(StateBlock) must be rejected by verifier"
    );
}

#[test]
fn t3_10_l4_zero_heap_alloc_to_bytes_and_from_bytes() {
    let src = r#"
@derive(Eq, Bytes)
struct Tick {
    seq: U64,
    px: Price,
    qty: Qty,
    sym: FixedStr<8>,
}

fn main() -> I64 uses [] {
    let t: Tick = Tick {
        seq: 42_u64,
        px: Price::from_raw(100000000),
        qty: Qty::from_raw(500000000),
        sym: FixedStr<8>::from_str("BTC").unwrap_or(FixedStr<8>::empty()),
    };
    let buf: Array<U8, Tick::BYTES_LEN> = t.to_bytes();
    return match Tick::from_bytes(buf.as_slice()) {
        Result::Ok(back) => {
            if back.eq(t) {
                1
            } else {
                0
            }
        }
        Result::Err(_) => 2,
    };
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("l4_bytes.jian", src).unwrap();
    let verified = verify_jbc_bytes("l4_bytes.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    assert_eq!(vm.run_main(&mut host).unwrap(), 1);
    let (res, allocs) = measure_allocs(|| vm.run_main(&mut host).unwrap());
    assert_eq!(res, 1);
    assert_eq!(
        allocs, 0,
        "to_bytes() + from_bytes() hot path must perform 0 heap allocations, got {allocs}"
    );
}

struct PendingOnceHost;
impl HostHandler for PendingOnceHost {
    fn call_effect(&mut self, _: &str, _: &str, _: &[HostVal]) -> Result<HostVal, String> {
        Ok(HostVal::I64(0))
    }
}
impl AsyncHost for PendingOnceHost {
    fn call_async_effect(
        &mut self,
        _: &str,
        _: &str,
        _: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        Ok(AsyncEffectOutcome::Pending(77))
    }
}

#[test]
fn t3_11_str_concat_dos_guard_and_5000_calls_quiescent_reclaim() {
    // 1. 循环翻倍 StrConcat 超 1 MiB 单串上限触发 HostError 绝不 OOM
    let src_dos = r#"
fn main() -> I64 uses [] {
    let mut s: Str = "0123456789abcdef";
    for _ in 0..25 {
        s = format("{}{}", s, s);
    }
    return 0;
}
"#;
    let trap = run_trap(src_dos, VmConfig::default());
    assert!(
        matches!(trap.trap, VmTrap::HostError(_)),
        "expected VmTrap::HostError, got {:?}",
        trap.trap
    );

    // 2. 连续 5,000 次顶层高频 format + to_json 调用：池长度恒回卷至 const_string_count 零增长！
    let src_reclaim = r#"
@derive(Json)
struct Ev { id: I64, tag: FixedStr<4> }

effect Gate {
    async fn wait() -> I64;
}

async fn hold_str() -> I64 uses [Gate] {
    let s: Str = format("in_flight_{}", 1);
    let v: I64 = await Gate.wait();
    if s == "in_flight_1" {
        return v;
    }
    return -1;
}

fn work(n: I64) -> I64 uses [] {
    let ev: Ev = Ev { id: n, tag: FixedStr<4>::from_str("GO").unwrap_or(FixedStr<4>::empty()) };
    let _s1: Str = ev.to_json();
    let _s2: Str = format("ev={} {}", n, _s1);
    return n + 1;
}

fn main() -> I64 uses [] {
    return work(1);
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("reclaim.jian", src_reclaim).unwrap();
    let verified = verify_jbc_bytes("reclaim.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let base_const = vm.const_string_count();
    let mut host = CaptureHost::new();

    for i in 0..5000_i64 {
        let out = vm
            .call_by_name("work", &[VmArg::Val(HostVal::I64(i))], &mut host)
            .unwrap();
        assert_eq!(out, HostVal::I64(i + 1));
    }
    assert_eq!(
        vm.string_pool_len(),
        base_const,
        "after 5,000 quiescent calls, dynamic string pool must reclaim to const_string_count"
    );
    assert_eq!(vm.dynamic_str_bytes(), 0);

    // 3. 有在途挂起协程时暂不回收，待协程结束归零后自动回卷
    let mut phost = PendingOnceHost;
    let step = vm.spawn_coro_by_name("hold_str", &[], &mut phost).unwrap();
    let CoroStep::Pending { coro, wait_token } = step else {
        panic!("expected Pending");
    };
    assert_eq!(wait_token, 77);
    assert!(
        vm.string_pool_len() > base_const,
        "dynamic string held by suspended coroutine must NOT be reclaimed prematurely"
    );
    let done = vm
        .resume_coro(coro, Ok(HostVal::I64(123)), &mut phost)
        .unwrap();
    assert_eq!(done, CoroStep::Ready(HostVal::I64(123)));
    assert_eq!(
        vm.string_pool_len(),
        base_const,
        "once all in-flight coroutines complete, dynamic string pool must reclaim to const_string_count"
    );
}

#[test]
fn t3_12_export_abi_hash_v3_sensitivity_for_pub_trait_const_impl() {
    let base_src = r#"
pub trait Measurable {
    fn measure(self) -> I64 uses [];
}
@derive(Debug)
pub struct Box { pub v: I64 }
impl Measurable for Box {
    fn measure(self) -> I64 uses [] { return self.v; }
}
fn main() -> I64 uses [] { return 0; }
"#;
    let mod_trait = r#"
pub trait Measurable {
    fn measure(self) -> U64 uses [];
}
@derive(Debug)
pub struct Box { pub v: I64 }
impl Measurable for Box {
    fn measure(self) -> U64 uses [] { return 0_u64; }
}
fn main() -> I64 uses [] { return 0; }
"#;
    let mod_impl_derive = r#"
pub trait Measurable {
    fn measure(self) -> I64 uses [];
}
@derive(Debug, Eq)
pub struct Box { pub v: I64 }
impl Measurable for Box {
    fn measure(self) -> I64 uses [] { return self.v; }
}
fn main() -> I64 uses [] { return 0; }
"#;
    let mod_const_val = r#"
pub trait Measurable {
    fn measure(self) -> I64 uses [];
}
pub const SCALE: I64 = 100;
@derive(Debug)
pub struct Box { pub v: I64 }
impl Measurable for Box {
    fn measure(self) -> I64 uses [] { return self.v; }
}
fn main() -> I64 uses [] { return 0; }
"#;
    let mod_const_val_v2 = r#"
pub trait Measurable {
    fn measure(self) -> I64 uses [];
}
pub const SCALE: I64 = 200;
@derive(Debug)
pub struct Box { pub v: I64 }
impl Measurable for Box {
    fn measure(self) -> I64 uses [] { return self.v; }
}
fn main() -> I64 uses [] { return 0; }
"#;
    let h0 = verify_jbc_bytes("a.jian", &compile_to_jbc("a.jian", base_src).unwrap().0)
        .unwrap()
        .module()
        .export_abi_hash;
    let h0_again = verify_jbc_bytes("a.jian", &compile_to_jbc("a.jian", base_src).unwrap().0)
        .unwrap()
        .module()
        .export_abi_hash;
    let h_trait = verify_jbc_bytes("b.jian", &compile_to_jbc("b.jian", mod_trait).unwrap().0)
        .unwrap()
        .module()
        .export_abi_hash;
    let h_derive = verify_jbc_bytes(
        "c.jian",
        &compile_to_jbc("c.jian", mod_impl_derive).unwrap().0,
    )
    .unwrap()
    .module()
    .export_abi_hash;
    let h_const1 = verify_jbc_bytes("d.jian", &compile_to_jbc("d.jian", mod_const_val).unwrap().0)
        .unwrap()
        .module()
        .export_abi_hash;
    let h_const2 = verify_jbc_bytes(
        "e.jian",
        &compile_to_jbc("e.jian", mod_const_val_v2).unwrap().0,
    )
    .unwrap()
    .module()
    .export_abi_hash;

    assert_eq!(h0, h0_again, "export_abi_hash V3 must be deterministic");
    assert_ne!(
        h0, h_trait,
        "export_abi_hash V3 must change when pub trait signature changes"
    );
    assert_ne!(
        h0, h_derive,
        "export_abi_hash V3 must change when pub type adds @derive(Eq) impl"
    );
    assert_ne!(
        h0, h_const1,
        "export_abi_hash V3 must change when pub const is added"
    );
    assert_ne!(
        h_const1, h_const2,
        "export_abi_hash V3 must change when pub const evaluated value changes"
    );
}

// ==================== 支柱 4：const fn / const 统一拓扑沙盒与 embed_*（T4-01 ~ T4-10） ====================

fn lsp_frame(json: &str) -> String {
    format!("Content-Length: {}\r\n\r\n{}", json.len(), json)
}

fn read_lsp_responses(raw: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = raw;
    while !cur.is_empty() {
        let Some(pos) = cur.windows(4).position(|w| w == b"\r\n\r\n") else {
            break;
        };
        let hdr = std::str::from_utf8(&cur[..pos]).unwrap_or("");
        let mut len: Option<usize> = None;
        for line in hdr.split("\r\n") {
            if let Some(v) = line.strip_prefix("Content-Length:") {
                len = v.trim().parse().ok();
            }
        }
        let Some(n) = len else { break };
        let body_start = pos + 4;
        if body_start + n > cur.len() {
            break;
        }
        let body = String::from_utf8_lossy(&cur[body_start..body_start + n]).to_string();
        out.push(body);
        cur = &cur[body_start + n..];
    }
    out
}

fn strip_line_table_and_hash(jbc_bytes: &[u8]) -> [u8; 32] {
    let mut m = verify_jbc_bytes("fmt_cmp.jbc", jbc_bytes)
        .unwrap()
        .module()
        .clone();
    for f in &mut m.functions {
        f.line_table.clear();
    }
    let clean = encode_jbc(&m).unwrap();
    jian::sha256::sha256_bytes(&clean)
}

#[test]
fn t4_01_const_fn_recursion_loop_fixed_aggregate_derive_and_match_patterns() {
    let src = r#"
@derive(Eq, Clone, Bytes, Json)
struct Entry {
    id: U64,
    px: Price,
    tag: FixedStr<4>,
}

@derive(Eq)
enum Mode {
    Fast,
    Weighted(I64),
}

const fn fact(n: I64) -> I64 uses [] {
    if n <= 1 {
        return 1;
    }
    return n * fact(n - 1);
}

const fn build_lut() -> Array<I64, 5> uses [] {
    let mut arr: Array<I64, 5> = [0; 5];
    for i in 0..5 {
        let idx: U64 = U64::try_from(i).unwrap_or(0_u64);
        arr[idx] = i * i + 1;
    }
    return arr;
}

const fn roundtrip_entry() -> Entry uses [] {
    let e: Entry = Entry {
        id: 7_u64,
        px: 12.5_px + 2.5_px,
        tag: FixedStr<4>::from_str("OK").unwrap_or(FixedStr<4>::empty()),
    };
    let b: Array<U8, Entry::BYTES_LEN> = e.to_bytes();
    let e2: Entry = match Entry::from_bytes(b.as_slice()) {
        Result::Ok(v) => v,
        Result::Err(_) => e,
    };
    let j: Str = e2.to_json();
    return match Entry::from_json(j) {
        Result::Ok(v) => v,
        Result::Err(_) => e2,
    };
}

const FACT_6: I64 = fact(6);
const LUT_LEN: U64 = 5_u64;
const LUT: Array<I64, LUT_LEN> = build_lut();
const DEF_ENTRY: Entry = roundtrip_entry();
const MODE_VAL: Mode = Mode::Weighted(42);
const POS_BOUND: I64 = 10;
const MIN_C: I64 = -10;
const MAX_C: I64 = 10;
const ENABLED: Bool = true;

fn classify(x: I64<MIN_C..=MAX_C>) -> I64 uses [] {
    return match x {
        -POS_BOUND..=-1 => 100,
        0 => 200,
        1..=POS_BOUND => 300,
    };
}

fn check_flag(b: Bool) -> I64 uses [] {
    return match b {
        ENABLED => 1,
        false => 0,
    };
}

fn main() -> I64 uses [] {
    if FACT_6 != fact(6) || FACT_6 != 720 {
        return 1;
    }
    let rt_lut: Array<I64, 5> = build_lut();
    if LUT[4_u64] != rt_lut[4_u64] || LUT[4_u64] != 17 {
        return 2;
    }
    let rt_e: Entry = roundtrip_entry();
    if !DEF_ENTRY.eq(rt_e) || DEF_ENTRY.px != 15.0_px {
        return 3;
    }
    if !MODE_VAL.eq(Mode::Weighted(42)) {
        return 4;
    }
    if classify(-10) != 100 || classify(0) != 200 || classify(10) != 300 {
        return 5;
    }
    if check_flag(true) != 1 || check_flag(false) != 0 {
        return 6;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 0);
}

#[test]
fn t4_02_interleaved_dag_tag_cap_bytes_len_pkt_cap_and_cross_pkg_const() {
    // 1. 交错 DAG：TAG_CAP -> Header -> Header::BYTES_LEN -> PKT_CAP -> Packet
    let src = r#"
const TAG_CAP: U64 = 8_u64;

@derive(Bytes)
struct Header {
    tag: FixedStr<TAG_CAP>,
}

const PKT_CAP: U64 = Header::BYTES_LEN + 4_u64;

struct Packet {
    raw: Array<U8, PKT_CAP>,
}

fn main() -> I64 uses [] {
    let p: Packet = Packet { raw: [7_u8; PKT_CAP] };
    if Header::BYTES_LEN != 12_u64 || PKT_CAP != 16_u64 {
        return 1;
    }
    if p.raw.len() != 16_u64 || p.raw[15_u64] != 7_u8 {
        return 2;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 0);

    // 2. 跨包 pub const / pub const fn + 跨包 match 常量模式
    let root = fresh_dir("cross_pkg_const");
    write_file(
        &root,
        "dep/Jian.toml",
        "[package]\nname = \"cdep\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root,
        "dep/src/lib.jian",
        r#"
pub const BASE_CAP: U64 = 6_u64;
pub const MAGIC: I64 = 77;
pub const fn triple(x: I64) -> I64 uses [] {
    return x * 3;
}
"#,
    );
    write_file(
        &root,
        "app/Jian.toml",
        "[package]\nname = \"capp\"\nversion = \"0.1.0\"\nkind = \"app\"\n\n[dependencies]\ncdep = { path = \"../dep\" }\n",
    );
    write_file(
        &root,
        "app/src/main.jian",
        r#"
import cdep as d;
import cdep::BASE_CAP;
import cdep::triple;

const DERIVED: I64 = triple(d::MAGIC);

fn main() -> I64 uses [] {
    let buf: Array<U8, BASE_CAP> = [1_u8; BASE_CAP];
    let hit: I64 = match 77 {
        d::MAGIC => 1,
        _ => 0,
    };
    if buf.len() != 6_u64 || DERIVED != 231 || hit != 1 {
        return 1;
    }
    return 0;
}
"#,
    );
    let mut host = CaptureHost::new();
    let (code, _) = jian::run_project_on_vm(
        &root.join("app"),
        &ResolveOptions::default(),
        VmConfig::default(),
        &mut host,
    )
    .unwrap();
    assert_eq!(code, 0);

    // 3. pub const 泄露私有类型 -> E_VISIBILITY_LEAK
    let leak_root = fresh_dir("const_vis_leak");
    write_file(
        &leak_root,
        "Jian.toml",
        "[package]\nname = \"cleak\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &leak_root,
        "src/lib.jian",
        r#"
struct Secret { x: I64 }
pub const LEAKED: Secret = Secret { x: 1 };
"#,
    );
    let out = check_project(&leak_root, &ResolveOptions::default()).unwrap();
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_VISIBILITY_LEAK"),
        "expected E_VISIBILITY_LEAK, got:\n{}",
        fmt_diags(&out.diagnostics)
    );
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&leak_root);
}

#[test]
fn t4_03_embed_bytes_and_embed_str_single_multipkg_and_standalone_exe() {
    let root = fresh_dir("embed_full");
    // 1. 单文件：小字节块 + >64B 256 字节块（覆盖去重 __jian_embed_blob）+ 保留 CRLF 的 embed_str
    fs::create_dir_all(root.join("single/assets")).unwrap();
    fs::write(root.join("single/assets/lut.bin"), [0_u8, 1, 255, 128, 42]).unwrap();
    let big_blob: Vec<u8> = (0u16..256).map(|i| (i & 0xFF) as u8).collect();
    fs::write(root.join("single/assets/big.bin"), &big_blob).unwrap();
    fs::write(root.join("single/assets/msg.txt"), b"line1\r\nline2").unwrap();

    let single_src = r#"
const LUT: Array<U8, 5> = embed_bytes("assets/lut.bin");
const MSG: Str = embed_str("assets/msg.txt");

fn main() -> I64 uses [] {
    let big: Array<U8, 256> = embed_bytes("assets/big.bin");
    let big2: Array<U8, 256> = embed_bytes("assets/big.bin");
    if LUT[0_u64] != 0_u8 || LUT[2_u64] != 255_u8 || LUT[4_u64] != 42_u8 {
        return 1;
    }
    if big[0_u64] != 0_u8 || big[255_u64] != 255_u8 || big2[123_u64] != 123_u8 {
        return 2;
    }
    if MSG != "line1\r\nline2" {
        return 3;
    }
    return 42;
}
"#;
    let single_file = root.join("single/app.jian");
    fs::write(&single_file, single_src).unwrap();
    let single_disp = jian::pkg::normalize_display_path(&single_file);
    let mut host = CaptureHost::new();
    let (code, _) =
        jian::run_source_on_vm(&single_disp, single_src, VmConfig::default(), &mut host).unwrap();
    assert_eq!(code, 42);

    // 2. 通过 CLI `jian build --exe` 构建单文件独立可执行体，彻底删除原源码与资产后仍独立运行返回 42
    let exe_out = root.join(if cfg!(windows) {
        "standalone_embed.exe"
    } else {
        "standalone_embed"
    });
    let jian_bin = env!("CARGO_BIN_EXE_jian");
    let st = std::process::Command::new(jian_bin)
        .arg("build")
        .arg("--exe")
        .arg("--no-cache")
        .arg("-o")
        .arg(&exe_out)
        .arg(&single_file)
        .status()
        .expect("run jian build --exe");
    assert!(st.success(), "jian build --exe failed");
    fs::remove_dir_all(root.join("single")).unwrap();
    let run_st = std::process::Command::new(&exe_out)
        .status()
        .expect("run standalone exe");
    assert_eq!(run_st.code(), Some(42));

    // 3. 多包工程中依赖包自带 embed_bytes / embed_str
    write_file(
        &root,
        "mp/dep/Jian.toml",
        "[package]\nname = \"edep\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    fs::create_dir_all(root.join("mp/dep/assets")).unwrap();
    fs::write(root.join("mp/dep/assets/k.bin"), [10_u8, 20, 30]).unwrap();
    write_file(
        &root,
        "mp/dep/src/lib.jian",
        r#"
pub fn dep_sum() -> I64 uses [] {
    let b: Array<U8, 3> = embed_bytes("assets/k.bin");
    return I64::from(b[0_u64]) + I64::from(b[1_u64]) + I64::from(b[2_u64]);
}
"#,
    );
    write_file(
        &root,
        "mp/app/Jian.toml",
        "[package]\nname = \"eapp\"\nversion = \"0.1.0\"\nkind = \"app\"\n\n[dependencies]\nedep = { path = \"../dep\" }\n",
    );
    fs::create_dir_all(root.join("mp/app/assets")).unwrap();
    fs::write(root.join("mp/app/assets/hello.txt"), "hi").unwrap();
    write_file(
        &root,
        "mp/app/src/main.jian",
        r#"
import edep::dep_sum;
fn main() -> I64 uses [] {
    let s: Str = embed_str("assets/hello.txt");
    if s != "hi" {
        return 1;
    }
    return dep_sum();
}
"#,
    );
    let mut host2 = CaptureHost::new();
    let (mp_code, _) = jian::run_project_on_vm(
        &root.join("mp/app"),
        &ResolveOptions::default(),
        VmConfig::default(),
        &mut host2,
    )
    .unwrap();
    assert_eq!(mp_code, 60);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t4_04_embed_cache_invalidation_lock_frozen_drift_and_vendor_offline() {
    let root = fresh_dir("embed_cache_vendor");
    let cache_dir = root.join("cache");

    // 1. 单文件缓存击穿：修改嵌入资产后缓存必 miss 且输出新字节
    fs::create_dir_all(root.join("sf/assets")).unwrap();
    fs::write(root.join("sf/assets/v.bin"), [11_u8, 22]).unwrap();
    let sf_src = r#"
fn main() -> I64 uses [] {
    let b: Array<U8, 2> = embed_bytes("assets/v.bin");
    return I64::from(b[0_u64]) + I64::from(b[1_u64]);
}
"#;
    let sf_path = root.join("sf/main.jian");
    fs::write(&sf_path, sf_src).unwrap();
    let sf_disp = jian::pkg::normalize_display_path(&sf_path);

    let (b1, _, hit1) =
        jian::compile_to_jbc_with_cache_dir(&sf_disp, sf_src, Some(&cache_dir)).unwrap();
    assert!(!hit1);
    let (b2, _, hit2) =
        jian::compile_to_jbc_with_cache_dir(&sf_disp, sf_src, Some(&cache_dir)).unwrap();
    assert!(hit2);
    assert_eq!(b1, b2);

    // 改写资产 -> 立即击穿缓存！
    fs::write(root.join("sf/assets/v.bin"), [50_u8, 5]).unwrap();
    let (b3, _, hit3) =
        jian::compile_to_jbc_with_cache_dir(&sf_disp, sf_src, Some(&cache_dir)).unwrap();
    assert!(!hit3, "modifying embedded asset must bust single-file cache");
    let mut host = CaptureHost::new();
    assert_eq!(
        jian::run_jbc_bytes_on_vm(&sf_disp, &b3, VmConfig::default(), &mut host, false).unwrap(),
        55
    );

    // 2. 多包工程：lock --frozen 漂移检出 + cache 击穿 + vendor 后删上游 --offline --frozen 全通
    write_file(
        &root,
        "ws/dep/Jian.toml",
        "[package]\nname = \"vdep\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    fs::create_dir_all(root.join("ws/dep/assets")).unwrap();
    fs::write(root.join("ws/dep/assets/lut.bin"), [3_u8, 4, 5]).unwrap();
    fs::write(root.join("ws/dep/assets/lbl.txt"), "v1").unwrap();
    write_file(
        &root,
        "ws/dep/src/lib.jian",
        r#"
pub fn score() -> I64 uses [] {
    let b: Array<U8, 3> = embed_bytes("assets/lut.bin");
    let s: Str = embed_str("assets/lbl.txt");
    if s != "v1" {
        return 999;
    }
    return I64::from(b[0_u64]) + I64::from(b[1_u64]) + I64::from(b[2_u64]);
}
"#,
    );
    write_file(
        &root,
        "ws/app/Jian.toml",
        "[package]\nname = \"vapp\"\nversion = \"0.1.0\"\nkind = \"app\"\n\n[dependencies]\nvdep = { path = \"../dep\" }\n",
    );
    write_file(
        &root,
        "ws/app/src/main.jian",
        "import vdep::score;\nfn main() -> I64 uses [] { return score(); }\n",
    );

    let app_dir = root.join("ws/app");
    let checked = check_project(&app_dir, &ResolveOptions::default()).unwrap();
    assert!(!checked.has_errors());
    let lock_txt = jian::pkg::build_lockfile(&checked.graph, &checked.pkg_required_effects).render();
    fs::write(&checked.graph.lock_path, lock_txt).unwrap();

    // 缓存命中验证
    let frozen_opts = ResolveOptions {
        frozen: true,
        ..ResolveOptions::default()
    };
    let (_, _, phit1) =
        jian::compile_project_to_jbc_with_cache_dir(&app_dir, &frozen_opts, "jbc", Some(&cache_dir))
            .unwrap();
    assert!(!phit1);
    let (_, _, phit2) =
        jian::compile_project_to_jbc_with_cache_dir(&app_dir, &frozen_opts, "jbc", Some(&cache_dir))
            .unwrap();
    assert!(phit2);

    // 篡改依赖包资产 -> --frozen 必须报内容哈希漂移！
    fs::write(root.join("ws/dep/assets/lut.bin"), [9_u8, 9, 9]).unwrap();
    let drift_err = check_project(&app_dir, &frozen_opts).unwrap_err();
    assert!(
        drift_err
            .iter()
            .any(|d| d.code == "E_LOCK_HASH_MISMATCH" || d.code == "E_LOCK_OUT_OF_SYNC"),
        "expected lock mismatch after asset edit, got: {:?}",
        drift_err
    );

    // 恢复资产、执行 vendor、彻底删除上游 dep 目录，在 --offline --frozen 下全绿运行！
    fs::write(root.join("ws/dep/assets/lut.bin"), [3_u8, 4, 5]).unwrap();
    let graph = jian::resolve_project_graph(&app_dir, &frozen_opts).unwrap();
    let vdir = jian::pkg::vendor_packages(&graph).unwrap();
    assert!(vdir.join("vdep-b0_1/assets/lut.bin").is_file());
    assert!(vdir.join("vdep-b0_1/assets/lbl.txt").is_file());
    fs::remove_dir_all(root.join("ws/dep")).unwrap();

    let offline_frozen = ResolveOptions {
        offline: true,
        frozen: true,
        ..ResolveOptions::default()
    };
    let mut host_off = CaptureHost::new();
    let (off_code, _) =
        jian::run_project_on_vm(&app_dir, &offline_frozen, VmConfig::default(), &mut host_off)
            .unwrap();
    assert_eq!(off_code, 12);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t4_05_const_fn_and_const_static_rejections() {
    // 1. const fn 声明非空 uses [...]
    assert_err(
        "const fn bad() -> I64 uses [Console] { return 1; }\n",
        "E_CONST_FN_EFFECT_FORBIDDEN",
    );
    // 2. async const fn / await
    assert_err(
        "async const fn bad() -> I64 uses [] { return 1; }\n",
        "E_CONST_FN_ASYNC_FORBIDDEN",
    );
    // 3. const fn 声明 reads [...]
    assert_err(
        "state Cold { x: I64 }\nconst fn bad(v: StateView<Cold>) -> I64 reads [Cold] uses [] { return v.x; }\n",
        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
    );
    // 4. const fn 使用 with
    assert_err(
        "effect E { fn ping() -> I64; }\nconst fn bad() -> I64 uses [] { return with E { fn ping() -> I64 { return 1; } } in { E.ping() }; }\n",
        "E_CONST_FN_FORBIDDEN_CONSTRUCT",
    );
    // 5. const / const fn 调用非 const fn
    assert_err(
        "fn dyn_f() -> I64 uses [] { return 1; }\nconst X: I64 = dyn_f();\n",
        "E_CONST_CALL_NON_CONST",
    );
    assert_err(
        "fn dyn_f(x: I64) -> Bool uses [] { return x > 0; }\nconst fn bad() -> U64 uses [] { return (0..5).iter().filter(dyn_f).count(); }\n",
        "E_CONST_CALL_NON_CONST",
    );
    // 6. E_CONST_SHADOWED：let、函数参数、for 循环变量、非标量 match 绑定遮蔽顶层常量
    assert_err(
        "const LIMIT: I64 = 10;\nfn main() -> I64 uses [] { let LIMIT: I64 = 2; return LIMIT; }\n",
        "E_CONST_SHADOWED",
    );
    assert_err(
        "const LIMIT: I64 = 10;\nfn f(LIMIT: I64) -> I64 uses [] { return LIMIT; }\n",
        "E_CONST_SHADOWED",
    );
    assert_err(
        "const LIMIT: I64 = 10;\nfn f() -> I64 uses [] { for LIMIT in 0..5 {} return 0; }\n",
        "E_CONST_SHADOWED",
    );
    assert_err(
        "struct Pair { a: I64 }\nconst P: Pair = Pair { a: 1 };\nfn f(x: Pair) -> I64 uses [] { return match x { P => 1 }; }\n",
        "E_CONST_SHADOWED",
    );
}

#[test]
fn t4_06_const_cycles_and_invalid_const_types() {
    // 1. 直接自引用环
    assert_err("const A: I64 = A + 1;\n", "E_CONST_CYCLE");
    // 2. 三节点常量环
    assert_err(
        "const A: I64 = B + 1;\nconst B: I64 = C + 1;\nconst C: I64 = A + 1;\n",
        "E_CONST_CYCLE",
    );
    // 3. const fn match 模式回指 const 形成环
    assert_err(
        r#"
const LIMIT: I64 = f(1);
const fn f(x: I64) -> I64 uses [] {
    return match x {
        LIMIT => 0,
        _ => 1,
    };
}
"#,
        "E_CONST_CYCLE",
    );
    // 4. 自引用 wire-bytes 环：struct Loop { b: Array<U8, Loop::BYTES_LEN> }
    assert_err(
        "@derive(Bytes)\nstruct Loop { b: Array<U8, Loop::BYTES_LEN> }\n",
        "E_CONST_CYCLE",
    );
    // 5. E_CONST_INVALID_TYPE：StateBlock / RingBuf / 超 64 KiB 栈大小
    assert_err(
        "state Cold { x: I64 }\nconst C: Cold = Cold { x: 1 };\n",
        "E_CONST_INVALID_TYPE",
    );
    assert_err(
        "const RB: RingBuf<I64, 4> = RingBuf<I64, 4>::new();\n",
        "E_CONST_INVALID_TYPE",
    );
    assert_err(
        "const HUGE: Array<U64, 9000> = [0_u64; 9000];\n",
        "E_CONST_INVALID_TYPE",
    );
}

#[test]
fn t4_07_const_eval_sandbox_fuel_and_traps() {
    // 1. 超 100 万步燃料上限 -> E_CONST_EVAL_FUEL_EXCEEDED
    assert_err(
        r#"
const fn burn() -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..500000 {
        s = s.saturating_add(i);
    }
    return s;
}
const X: I64 = burn();
"#,
        "E_CONST_EVAL_FUEL_EXCEEDED",
    );
    // 2. 整数溢出 -> E_CONST_EVAL_TRAP
    assert_err(
        r#"
const fn boom(x: I64) -> I64 uses [] { return x + 1; }
const X: I64 = boom(9223372036854775807_i64);
"#,
        "E_CONST_EVAL_TRAP",
    );
    // 3. 除零 -> E_CONST_EVAL_TRAP
    assert_err(
        r#"
const fn div0(d: I64) -> I64 uses [] { return 10 / d; }
const X: I64 = div0(0);
"#,
        "E_CONST_EVAL_TRAP",
    );
    // 4. 数组越界 -> E_CONST_EVAL_TRAP
    assert_err(
        r#"
const fn oob(i: U64) -> I64 uses [] {
    let a: Array<I64, 2> = [1, 2];
    return a[i];
}
const X: I64 = oob(5_u64);
"#,
        "E_CONST_EVAL_TRAP",
    );
    // 5. requires 前置契约失败 -> E_CONST_EVAL_TRAP
    assert_err(
        r#"
const fn positive(x: I64) -> I64 uses []
    requires x > 0
{
    return x;
}
const X: I64 = positive(-1);
"#,
        "E_CONST_EVAL_TRAP",
    );
    // 6. 后置契约 ensures 失败 -> E_CONST_EVAL_TRAP
    assert_err(
        r#"
const fn make_99() -> I64 uses []
    ensures result <= 10
{
    return 99;
}
const BAD: I64 = make_99();
"#,
        "E_CONST_EVAL_TRAP",
    );
}

#[test]
fn t4_08_embed_five_layer_sandbox_rejections() {
    let root = fresh_dir("embed_sandbox");
    let box_dir = root.join("box");
    fs::create_dir_all(box_dir.join("sub")).unwrap();
    fs::write(root.join("outside.txt"), "secret").unwrap();
    fs::write(box_dir.join("empty.bin"), b"").unwrap();
    fs::write(box_dir.join("bad_utf8.txt"), [0xFF_u8, 0xFE, 0x80]).unwrap();
    fs::write(box_dir.join("too_big.bin"), vec![1u8; 65_537]).unwrap();
    fs::write(box_dir.join("too_big.txt"), vec![b'a'; 1_048_577]).unwrap();

    let check_in_box = |src: &str, code: &str| {
        let out = jian::check_source_with_base_dir("box/t.jian", src, Some(&box_dir));
        assert!(
            out.diagnostics.iter().any(|d| d.code == code),
            "expected {code}, got:\n{}",
            fmt_diags(&out.diagnostics)
        );
    };

    // 非字面量路径
    check_in_box(
        "fn f() -> Str uses [] { let p: Str = \"a.txt\"; return embed_str(p); }\n",
        "E_EMBED_PATH_NOT_LITERAL",
    );
    // 层 1：空路径、反斜杠、绝对路径、盘符、父目录穿越、NUL
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"\"); }\n",
        "E_EMBED_PATH_ESCAPE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"a\\\\b.txt\"); }\n",
        "E_EMBED_PATH_ESCAPE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"/etc/passwd\"); }\n",
        "E_EMBED_PATH_ESCAPE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"C:/Windows/win.ini\"); }\n",
        "E_EMBED_PATH_ESCAPE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"../outside.txt\"); }\n",
        "E_EMBED_PATH_ESCAPE",
    );
    // 层 3 & 5：缺失文件 & 目录当作文件
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"nope.txt\"); }\n",
        "E_EMBED_FILE_NOT_FOUND",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"sub\"); }\n",
        "E_EMBED_FILE_NOT_FOUND",
    );
    // 空文件：embed_bytes 拒 0 字节，embed_str 允许 0 字节空串
    check_in_box(
        "fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"empty.bin\"); return 0; }\n",
        "E_EMBED_EMPTY_FILE",
    );
    let ok_empty_str = jian::check_source_with_base_dir(
        "box/ok.jian",
        "fn f() -> Str uses [] { return embed_str(\"empty.bin\"); }\n",
        Some(&box_dir),
    );
    assert!(!ok_empty_str.has_errors());
    // 超上限与非法 UTF-8
    check_in_box(
        "fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"too_big.bin\"); return 0; }\n",
        "E_EMBED_TOO_LARGE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"too_big.txt\"); }\n",
        "E_EMBED_TOO_LARGE",
    );
    check_in_box(
        "fn f() -> Str uses [] { return embed_str(\"bad_utf8.txt\"); }\n",
        "E_EMBED_INVALID_UTF8",
    );

    // 层 4：目录内软链接指向沙盒外 -> E_EMBED_PATH_ESCAPE（若当前 OS 权限允许建软链接则强制验证）
    let link_path = box_dir.join("escape_link.txt");
    #[cfg(unix)]
    let link_created = std::os::unix::fs::symlink(root.join("outside.txt"), &link_path).is_ok();
    #[cfg(windows)]
    let link_created = std::os::windows::fs::symlink_file(root.join("outside.txt"), &link_path).is_ok();
    if link_created {
        check_in_box(
            "fn f() -> Str uses [] { return embed_str(\"escape_link.txt\"); }\n",
            "E_EMBED_PATH_ESCAPE",
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t4_09_embed_subpkg_isolation_and_lsp_base_dir_vs_untitled() {
    let root = fresh_dir("embed_lsp_iso");
    // 1. 子包试图穿越到工作区根外密文 -> 拦截 E_EMBED_PATH_ESCAPE
    fs::write(root.join("root_secret.txt"), "top-secret").unwrap();
    write_file(
        &root,
        "sub/Jian.toml",
        "[package]\nname = \"subpkg\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root,
        "sub/src/lib.jian",
        "pub fn leak() -> Str uses [] { return embed_str(\"../root_secret.txt\"); }\n",
    );
    let err = check_project(&root.join("sub"), &ResolveOptions::default()).unwrap_err();
    assert!(
        err.iter().any(|d| d.code == "E_EMBED_PATH_ESCAPE"),
        "subpkg traversal must fail with E_EMBED_PATH_ESCAPE, got: {:?}",
        err
    );

    // 2. 内存文档无磁盘基目录 -> E_EMBED_NO_BASE_DIR
    let mem_out = jian::check_source_with_base_dir(
        "untitled:Untitled-1",
        "fn main() -> I64 uses [] { let _s: Str = embed_str(\"msg.txt\"); return 0; }\n",
        None,
    );
    assert!(
        mem_out.diagnostics.iter().any(|d| d.code == "E_EMBED_NO_BASE_DIR"),
        "expected E_EMBED_NO_BASE_DIR, got:\n{}",
        fmt_diags(&mem_out.diagnostics)
    );

    // 3. 真实 `jian lsp` 会话：`untitled:` 报 E_EMBED_NO_BASE_DIR，`file://` 同目录正常通过！
    let lsp_dir = root.join("lsp_doc");
    fs::create_dir_all(&lsp_dir).unwrap();
    fs::write(lsp_dir.join("hello.txt"), "world").unwrap();
    let doc_path = lsp_dir.join("main.jian");
    let doc_src = "fn main() -> I64 uses [] { let _s: Str = embed_str(\"hello.txt\"); return 0; }\n";
    fs::write(&doc_path, doc_src).unwrap();
    let doc_norm = jian::pkg::normalize_display_path(&doc_path);
    let file_uri = if doc_norm.starts_with('/') {
        format!("file://{doc_norm}")
    } else {
        format!("file:///{doc_norm}")
    };

    let init_req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    let open_untitled = r#"{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"untitled:Untitled-1","languageId":"jian","version":1,"text":"fn main() -> I64 uses [] { let _s: Str = embed_str(\"hello.txt\"); return 0; }\n"}}}"#;
    let open_file = format!(
        r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{file_uri}","languageId":"jian","version":1,"text":"fn main() -> I64 uses [] {{ let _s: Str = embed_str(\"hello.txt\"); return 0; }}\n"}}}}}}"#
    );
    let shutdown_req = r#"{"jsonrpc":"2.0","id":2,"method":"shutdown","params":null}"#;
    let exit_notif = r#"{"jsonrpc":"2.0","method":"exit","params":null}"#;
    let input = format!(
        "{}{}{}{}{}",
        lsp_frame(init_req),
        lsp_frame(open_untitled),
        lsp_frame(&open_file),
        lsp_frame(shutdown_req),
        lsp_frame(exit_notif)
    );

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
        .arg("lsp")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jian lsp");
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let msgs = read_lsp_responses(&output.stdout);
    assert!(
        msgs.iter()
            .any(|m| m.contains("untitled:Untitled-1") && m.contains("E_EMBED_NO_BASE_DIR")),
        "expected untitled doc to publish E_EMBED_NO_BASE_DIR, got:\n{msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.contains(&file_uri) && m.contains("\"diagnostics\":[]")),
        "expected file:// doc to publish empty diagnostics, got:\n{msgs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t4_10_rust_backend_rejects_all_step3b_features() {
    let cases = [
        "trait Foo { fn bar(self) -> I64 uses []; }\n",
        "const N: I64 = 1;\n",
        "const fn f() -> I64 uses [] { return 1; }\n",
        "@derive(Eq)\nstruct S { x: I64 }\n",
        "fn main() -> I64 uses [] { let _s: Str = format(\"{}\", 1); return 0; }\n",
        "fn main() -> I64 uses [] { let _s: I64 = (0..5).iter().sum(); return 0; }\n",
    ];
    for src in cases {
        let err = jian::compile_to_rust("rust_rej.jian", src).unwrap_err();
        assert!(
            err.iter().any(|d| d.code == "E_RUST_BACKEND_UNSUPPORTED"),
            "expected E_RUST_BACKEND_UNSUPPORTED for:\n{src}\ngot: {:?}",
            err
        );
    }
}

// ==================== 支柱 5：jian fmt、LSP 与双语目录（T5-01 ~ T5-05） ====================

#[test]
fn t5_01_fmt_idempotency_and_jbc_sha256_equivalence_across_repo() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut targets = Vec::new();
    for dir in [
        manifest_dir.join("examples"),
        manifest_dir.join("tests/ui/pass"),
    ] {
        fn collect(d: &Path, out: &mut Vec<PathBuf>) {
            let Ok(rd) = fs::read_dir(d) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    collect(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("jian") {
                    out.push(p);
                }
            }
        }
        collect(&dir, &mut targets);
    }
    targets.sort();
    assert!(targets.len() >= 10, "expected >= 10 repo .jian files");

    for path in &targets {
        let src = fs::read_to_string(path).unwrap();
        let disp = jian::pkg::normalize_display_path(path);
        let f1 = jian::fmt::format_source(&disp, &src)
            .unwrap_or_else(|e| panic!("fmt failed on {disp}: {e:?}"));
        let f2 = jian::fmt::format_source(&disp, &f1)
            .unwrap_or_else(|e| panic!("second fmt failed on {disp}: {e:?}"));
        assert_eq!(f1, f2, "fmt not idempotent on {disp}");

        // 若单文件可独立编译为 .jbc（排除依赖同包 import 的多文件模块），验证格式化前后 .jbc 字节码哈希 100% 一致
        if let Ok((jbc_orig, _)) = jian::compile_to_jbc_with_base_dir(&disp, &src, path.parent()) {
            let (jbc_fmt, _) = jian::compile_to_jbc_with_base_dir(&disp, &f1, path.parent())
                .unwrap_or_else(|e| panic!("formatted {disp} failed compile: {e:?}"));
            assert_eq!(
                strip_line_table_and_hash(&jbc_orig),
                strip_line_table_and_hash(&jbc_fmt),
                ".jbc semantic SHA-256 diverged after formatting {disp}"
            );
        }
    }

    // 综合覆盖全部 Step 3B 新语法的一体化样本
    let showcase = r#"
const   CAP:U64=4_u64;
const fn add_one(x:I64)->I64 uses []{return x+1;}
pub trait Worker{type Out;fn run(self)->Self::Out uses [];}
@derive(Eq,Clone,Debug,Bytes,Json)
pub struct Job{pub id:U64,pub tag:FixedStr<CAP>}
impl Worker for Job{type Out=I64;fn run(self)->I64 uses []{return add_one(10);}}
fn run_it<T:Worker>(w:T)->T::Out uses []{return w.run();}
fn main()->I64 uses []{let j:Job=Job{id:1_u64,tag:FixedStr<CAP>::from_str("GO").unwrap_or(FixedStr<CAP>::empty())};let s:I64=(0..5).iter().map(add_one).sum();let _txt:Str=format("id={} s={}",j.id,s);return run_it::<Job>(j)+s;}
"#;
    let sf1 = jian::fmt::format_source("showcase.jian", showcase).unwrap();
    let sf2 = jian::fmt::format_source("showcase.jian", &sf1).unwrap();
    assert_eq!(sf1, sf2, "Step 3B showcase fmt must be idempotent");
    let (jb_orig, _) = compile_to_jbc("showcase.jian", showcase).unwrap();
    let (jb_fmt, _) = compile_to_jbc("showcase.jian", &sf1).unwrap();
    assert_eq!(
        strip_line_table_and_hash(&jb_orig),
        strip_line_table_and_hash(&jb_fmt)
    );
}

#[test]
fn t5_02_fmt_comment_preservation_edge_cases_bom_crlf_and_literals() {
    let messy = "\u{FEFF}// header comment\r\n\r\n\r\nconst CAP: I64 = 1_000_000_i64;\r\nstruct S { /* empty */ }\r\nfn outer(a: Bool, b: Bool) -> Bool uses [] {\r\n    return a && b;\r\n}\r\nfn main() -> I64 uses [] {\r\n    let x: I64 = 1_000 /* mid */ + 2_000;\r\n    let px: Price = 12.50_px;\r\n    let s: Str = \"a\\nb\\t\\\"c\\\\d\";\r\n    if CAP < x && x > 0 {\r\n        // todo\r\n    }\r\n    let _ok: Bool = outer(x < 5_000, x > (1 + 2));\r\n    if px == 12.50_px && s != \"\" {\r\n        return 0;\r\n    }\r\n    return 1;\r\n}\r\n// eof comment";

    let f1 = jian::fmt::format_source("messy.jian", messy).unwrap();
    let f2 = jian::fmt::format_source("messy.jian", &f1).unwrap();
    assert_eq!(f1, f2, "edge-case fmt must be idempotent");
    assert!(!f1.starts_with('\u{FEFF}'), "UTF-8 BOM must be stripped");
    assert!(!f1.contains('\r'), "CRLF must be normalized to LF");
    assert!(f1.ends_with('\n') && !f1.ends_with("\n\n"));
    assert!(f1.contains("// header comment"));
    assert!(f1.contains("/* empty */"));
    assert!(f1.contains("1_000 /* mid */ + 2_000"));
    assert!(f1.contains("1_000_000_i64"));
    assert!(f1.contains("12.50_px"));
    assert!(f1.contains("\"a\\nb\\t\\\"c\\\\d\""));
    assert!(f1.contains("if CAP < x && x > 0"));
    assert!(f1.contains("outer(x < 5_000, x > (1 + 2))"));
    assert!(f1.contains("// todo"));
    assert!(f1.contains("// eof comment"));
    // 确认格式化后依然可编译且运行结果一致
    let (jb_orig, _) = compile_to_jbc("messy.jian", messy).unwrap();
    let (jb_fmt, _) = compile_to_jbc("messy.jian", &f1).unwrap();
    assert_eq!(
        strip_line_table_and_hash(&jb_orig),
        strip_line_table_and_hash(&jb_fmt)
    );
}

#[test]
fn t5_03_fmt_cli_check_dirty_syntax_error_and_atomic_write() {
    let root = fresh_dir("fmt_cli");
    let dirty_path = root.join("dirty.jian");
    let dirty_src = "fn   main()->I64 uses []{return 0;}\n";
    fs::write(&dirty_path, dirty_src).unwrap();

    let jian_bin = env!("CARGO_BIN_EXE_jian");

    // 1. `--check` 对脏文件返回退出码 1 且绝不写盘
    let chk1 = std::process::Command::new(jian_bin)
        .arg("fmt")
        .arg("--check")
        .arg(&dirty_path)
        .output()
        .expect("run jian fmt --check");
    assert_eq!(chk1.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&chk1.stdout).contains("dirty.jian"));
    assert_eq!(fs::read_to_string(&dirty_path).unwrap(), dirty_src);

    // 2. 默认 `jian fmt` 原子写回且无 `.tmp` 残留
    let fmt_ok = std::process::Command::new(jian_bin)
        .arg("fmt")
        .arg(&dirty_path)
        .status()
        .expect("run jian fmt");
    assert!(fmt_ok.success());
    for entry in fs::read_dir(&root).unwrap().flatten() {
        assert!(
            !entry.file_name().to_string_lossy().contains(".tmp"),
            "leftover temp file: {:?}",
            entry.path()
        );
    }

    // 3. 再次 `--check` 返回退出码 0
    let chk2 = std::process::Command::new(jian_bin)
        .arg("fmt")
        .arg("--check")
        .arg(&dirty_path)
        .status()
        .expect("run jian fmt --check clean");
    assert_eq!(chk2.code(), Some(0));

    // 4. 语法错误文件返回非 0 且原文一字不改
    let bad_path = root.join("broken.jian");
    let bad_src = "fn broken( -> I64 { return ; }\n";
    fs::write(&bad_path, bad_src).unwrap();
    let bad_st = std::process::Command::new(jian_bin)
        .arg("fmt")
        .arg(&bad_path)
        .status()
        .expect("run jian fmt broken");
    assert!(!bad_st.success());
    assert_eq!(fs::read_to_string(&bad_path).unwrap(), bad_src);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_04_lsp_step3b_outline_hover_and_goto_def() {
    let root = fresh_dir("lsp_step3b");
    fs::write(root.join("note.txt"), "ok").unwrap();
    let doc_path = root.join("demo.jian");
    let src = "const LIMIT: I64 = 10;\nconst fn twice(x: I64) -> I64 uses [] { return x * 2; }\ntrait Metric { fn score(self) -> I64 uses []; }\n@derive(Debug)\nstruct Item { v: I64 }\nimpl Metric for Item { fn score(self) -> I64 uses [] { return twice(self.v); } }\nfn main() -> I64 uses [] { let it: Item = Item { v: LIMIT }; let _n: Str = embed_str(\"note.txt\"); let _s: Str = format(\"{}\", it); return it.score(); }\n";
    fs::write(&doc_path, src).unwrap();
    let norm = jian::pkg::normalize_display_path(&doc_path);
    let uri = if norm.starts_with('/') {
        format!("file://{norm}")
    } else {
        format!("file:///{norm}")
    };
    let escaped_src = src
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");

    let reqs = format!(
        "{}{}{}{}{}{}{}",
        lsp_frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#),
        lsp_frame(&format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"{uri}","languageId":"jian","version":1,"text":"{escaped_src}"}}}}}}"#
        )),
        lsp_frame(&format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol","params":{{"textDocument":{{"uri":"{uri}"}}}}}}"#
        )),
        lsp_frame(&format!(
            r#"{{"jsonrpc":"2.0","id":3,"method":"textDocument/hover","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":0,"character":7}}}}}}"#
        )),
        lsp_frame(&format!(
            r#"{{"jsonrpc":"2.0","id":4,"method":"textDocument/definition","params":{{"textDocument":{{"uri":"{uri}"}},"position":{{"line":6,"character":52}}}}}}"#
        )),
        lsp_frame(r#"{"jsonrpc":"2.0","id":5,"method":"shutdown","params":null}"#),
        lsp_frame(r#"{"jsonrpc":"2.0","method":"exit","params":null}"#)
    );

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
        .arg("lsp")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn jian lsp");
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(reqs.as_bytes())
            .unwrap();
    }
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let msgs = read_lsp_responses(&output.stdout);
    let sym_resp = msgs
        .iter()
        .find(|m| m.contains("\"id\":2"))
        .expect("missing documentSymbol response");
    assert!(sym_resp.contains("LIMIT"), "outline missing const LIMIT: {sym_resp}");
    assert!(sym_resp.contains("Metric"), "outline missing trait Metric: {sym_resp}");
    assert!(sym_resp.contains("twice"), "outline missing const fn twice: {sym_resp}");
    assert!(
        msgs.iter().any(|m| m.contains("\"id\":3")),
        "missing hover response"
    );
    assert!(
        msgs.iter().any(|m| m.contains("\"id\":4")),
        "missing definition response"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t5_05_bilingual_catalog_parity_and_unterminated_block_comment() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let parse_keys = |p: PathBuf| -> std::collections::BTreeMap<String, String> {
        let mut map = std::collections::BTreeMap::new();
        for line in fs::read_to_string(p).unwrap().lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = trimmed.split_once('=') {
                map.insert(k.trim().to_string(), v.trim().to_string());
            }
        }
        map
    };
    let zh_map = parse_keys(manifest_dir.join("locales/zh.messages"));
    let en_map = parse_keys(manifest_dir.join("locales/en.messages"));
    let zh_keys: Vec<&String> = zh_map.keys().collect();
    let en_keys: Vec<&String> = en_map.keys().collect();
    assert_eq!(
        zh_keys, en_keys,
        "locales/zh.messages and locales/en.messages must have exact key parity"
    );
    for (k, val) in &en_map {
        assert!(
            !val.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
            "en catalog key '{k}' contains CJK character: {val}"
        );
    }

    let zh = MessageCatalog::builtin(Locale::Zh);
    let en = MessageCatalog::builtin(Locale::En);
    let out = check_source(
        "unterm.jian",
        "/* unclosed block comment\nfn main() -> I64 uses [] { return 0; }\n",
    );
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.code == "E_LEX_UNTERMINATED_COMMENT"),
        "expected E_LEX_UNTERMINATED_COMMENT, got:\n{}",
        fmt_diags(&out.diagnostics)
    );
    let zh_txt = out.diagnostics[0].format_text(&zh);
    let en_txt = out.diagnostics[0].format_text(&en);
    assert!(zh_txt.contains("E_LEX_UNTERMINATED_COMMENT"));
    assert!(en_txt.contains("E_LEX_UNTERMINATED_COMMENT"));
    assert!(!en_txt.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)));
}

#[test]
fn t5_07_stage2_review_adversarial_regressions() {
    // 1. [Critical-01] 容器嵌套泛型推导与显式 Turbofish 必须深层剥离/拒绝精化，严禁伪造越界精化值
    let sneaky_json = r#"
fn sneaky_json<T: Json>(witness: Option<T>, s: Str) -> Result<T, Str> uses [] {
    let _w: Option<T> = witness;
    return T::from_json(s);
}
fn main() -> I64 uses [] {
    let _a: Result<I64, Str> = sneaky_json(Option<I64>::None, "1");
    let forged: Result<I64<1..=10>, Str> = sneaky_json(Option<I64<1..=10>>::None, "999999");
    return match forged {
        Result::Ok(bad) => bad,
        Result::Err(_) => 0,
    };
}
"#;
    assert_err(sneaky_json, "E_TYPE_MISMATCH");

    let multi_range_opt = r#"
fn take_opt<T: Clone>(x: Option<T>) -> Option<T> uses [] {
    return x;
}
fn main() -> I64 uses [] {
    let a: Option<I64<1..=10>> = Option<I64<1..=10>>::Some(5);
    let b: Option<I64<20..=30>> = take_opt(a);
    return match b {
        Option::Some(v) => v,
        Option::None => 0,
    };
}
"#;
    assert_err(multi_range_opt, "E_TYPE_MISMATCH");

    let explicit_refined_turbofish = r#"
fn id<T: Clone>(x: T) -> T uses [] { return x; }
fn main() -> I64 uses [] {
    let v: I64<1..=10> = 5;
    return id::<I64<1..=10>>(v);
}
"#;
    assert_err(explicit_refined_turbofish, "E_TYPE_MISMATCH");

    let top_level_refined_json = r#"
fn main() -> I64 uses [] {
    let r: Result<I64<1..=10>, Str> = Json::from_json("999");
    return match r {
        Result::Ok(v) => v,
        Result::Err(_) => 0,
    };
}
"#;
    assert_err(top_level_refined_json, "E_UNKNOWN_METHOD");

    // 合法窄到宽泛型传递仍正常编译执行
    let valid_narrow_to_wide = r#"
fn id<T: Clone>(x: T) -> T uses [] { return x; }
fn main() -> I64 uses [] {
    let v: I64<1..=10> = 7;
    let r: I64 = id(v);
    return r;
}
"#;
    let (v_code, _) = run_ok(valid_narrow_to_wide);
    assert_eq!(v_code, 7);

    // 2. [Critical-02] Unit (`()`) 在 format / debug_str / to_json / to_bytes 及泛型实例下通过 Verifier P4 校验
    let unit_src = r#"
fn show_any<T: Debug>(x: T) -> Str uses [] {
    return x.debug_str();
}
fn json_any<T: Json>(x: T) -> Str uses [] {
    return x.to_json();
}
fn main() -> I64 uses [Console] {
    let u: Unit = ();
    let s1: Str = format("u={}", ());
    let s2: Str = ().debug_str();
    let s3: Str = ().to_json();
    let b: Array<U8, 1> = ().to_bytes();
    let s4: Str = show_any(u);
    let s5: Str = json_any(u);
    let _p: I64 = Console.println(format("{}|{}|{}|{}|{}|{}", s1, s2, s3, b.len(), s4, s5));
    return 0;
}
"#;
    let (u_code, u_logs) = run_ok(unit_src);
    assert_eq!(u_code, 0);
    assert_eq!(u_logs.trim(), "u=()|()|null|1|()|null");

    // 3. [Major-01] 无 const 工程中 trait 签名在前引用后置 struct 的 T::BYTES_LEN，不误算为容量 1
    let trait_bytes_len = r#"
trait PacketCodec {
    fn pack(self) -> Array<U8, Header::BYTES_LEN> uses [];
}
@derive(Bytes)
struct Header {
    a: I64,
    b: I64,
}
impl PacketCodec for Header {
    fn pack(self) -> Array<U8, Header::BYTES_LEN> uses [] {
        return self.to_bytes();
    }
}
fn main() -> I64 uses [] {
    let h: Header = Header { a: 1, b: 2 };
    let buf: Array<U8, Header::BYTES_LEN> = h.pack();
    if buf.len() == 16_u64 {
        return 16;
    }
    return 0;
}
"#;
    let (hdr_len, _) = run_ok(trait_bytes_len);
    assert_eq!(hdr_len, 16);

    // 4. [Major-02] jian fmt 多行块注释原样保真、用户特征关联类型约束 <Assoc = Ty> 与跨行一元 `-`
    let fmt_block_src = "/*\n* top doc\n*/\nfn main() -> I64 uses [] {\n/*\na\n*/\n    return 0;\n}\n";
    let fmt_block_1 = jian::fmt::format_source("blk.jian", fmt_block_src).expect("block comment fmt");
    let fmt_block_2 = jian::fmt::format_source("blk.jian", &fmt_block_1).expect("block comment idempotent");
    assert_eq!(fmt_block_1, fmt_block_2);
    assert!(fmt_block_1.contains("/*\n* top doc\n*/"));
    assert!(fmt_block_1.contains("/*\na\n*/"));

    let fmt_assoc_src = r#"trait Producer {
    type Out;
    fn pull(mut self) -> Self::Out uses [];
}
fn run<P: Producer<Out = I64>>(mut p: P) -> I64 uses [] {
    return p.pull();
}
"#;
    let fmt_assoc_1 = jian::fmt::format_source("assoc.jian", fmt_assoc_src).expect("assoc fmt");
    assert!(
        fmt_assoc_1.contains("fn run<P: Producer<Out = I64>>"),
        "expected tight user trait assoc bound, got:\n{fmt_assoc_1}"
    );
    assert_eq!(
        fmt_assoc_1,
        jian::fmt::format_source("assoc.jian", &fmt_assoc_1).unwrap()
    );

    let fmt_unary_minus_src = r#"fn f(x: I64) -> I64 uses [] {
    return match x {
        1 => { 10 }
        -1 => { 20 }
        _ => { 0 }
    };
}
fn g(flag: Bool) -> I64 uses [] {
    let mut x: I64 = 5;
    if flag {
        x = 10;
    }
    return -x;
}
"#;
    let fmt_um_1 = jian::fmt::format_source("um.jian", fmt_unary_minus_src).expect("unary minus fmt");
    assert!(
        !fmt_um_1.contains("} - 1") && !fmt_um_1.contains("} -1"),
        "must not merge cross-line unary minus onto previous RBrace:\n{fmt_um_1}"
    );
    assert!(fmt_um_1.contains("-1 =>"), "got:\n{fmt_um_1}");
    assert!(fmt_um_1.contains("return -x;"), "got:\n{fmt_um_1}");
    assert_eq!(
        fmt_um_1,
        jian::fmt::format_source("um.jian", &fmt_um_1).unwrap()
    );

    // 5. [Major-03] 常驻 VM call_raw 与封送早退分支静默期动态字符串零泄漏 + 拒返回 Str
    let leak_src = r#"
fn tick(x: I64) -> I64 uses [] {
    let s: Str = format("val={} json={}", x, x.to_json());
    if !s.eq("") {
        return 1;
    }
    return 0;
}
fn ret_str(x: I64) -> Str uses [] {
    return format("s={}", x);
}
fn takes_str_and_i64(s: Str, n: I64) -> I64 uses [] {
    if !s.eq("") {
        return n;
    }
    return 0;
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("raw_reclaim.jian", leak_src).unwrap();
    let verified = verify_jbc_bytes("raw_reclaim.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let base_pool = vm.const_string_count();
    let mut host = CaptureHost::new();
    for i in 0..50i64 {
        let raw = vm
            .call_by_name_raw("tick", &[i as u64], &mut host)
            .expect("call_by_name_raw tick");
        assert!(matches!(raw, jian_vm::vm::RawRet::Val(v) if v > 0));
        assert_eq!(vm.string_pool_len(), base_pool, "call_raw leaked dynamic strings at iter {i}");
        assert_eq!(vm.dynamic_str_bytes(), 0);
    }
    assert!(
        vm.call_by_name_raw("ret_str", &[1], &mut host).is_err(),
        "call_raw must reject functions returning Str"
    );
    // 前序 Str 参数已驻留、后续参数类型不匹配早退时，亦必须回收动态字符串池
    let err = vm.call_by_name(
        "takes_str_and_i64",
        &[
            VmArg::Val(HostVal::Str("temp-leaked-arg".to_string())),
            VmArg::Val(HostVal::Bool(true)),
        ],
        &mut host,
    );
    assert!(err.is_err());
    assert_eq!(vm.string_pool_len(), base_pool, "failed arg marshaling leaked dynamic string");
    assert_eq!(vm.dynamic_str_bytes(), 0);

    // 6. [Major-04] --backend rust 拦截借用迭代器 / 内置派生 / BYTES_LEN
    for (name, src) in [
        (
            "rust_iter.jian",
            "fn main() -> I64 uses [] { let a: Array<I64, 3> = [1, 2, 3]; return a.iter().sum(); }\n",
        ),
        (
            "rust_json.jian",
            "fn main() -> I64 uses [] { let _s: Str = (42_i64).to_json(); return 0; }\n",
        ),
        (
            "rust_bytes.jian",
            "fn main() -> I64 uses [] { let _b: Array<U8, 8> = (42_i64).to_bytes(); return 0; }\n",
        ),
        (
            "rust_blen.jian",
            "fn main() -> I64 uses [] { let n: U64 = I64::BYTES_LEN; if n == 8_u64 { return 1; } return 0; }\n",
        ),
    ] {
        let err_diags = jian::compile_to_rust(name, src)
            .expect_err(&format!("--backend rust must reject {name}"));
        assert!(
            err_diags.iter().any(|d| d.code == "E_RUST_BACKEND_UNSUPPORTED"),
            "expected E_RUST_BACKEND_UNSUPPORTED for {name}, got:\n{}",
            fmt_diags(&err_diags)
        );
    }

    // [Major-04] impl / with 形参遮蔽顶层 const 报 E_CONST_SHADOWED
    let impl_shadow = r#"
const LIMIT: I64 = 10;
trait T { fn f(self, x: I64) -> I64 uses []; }
struct S { v: I64 }
impl T for S {
    fn f(self, LIMIT: I64) -> I64 uses [] { return self.v + LIMIT; }
}
"#;
    assert_err(impl_shadow, "E_CONST_SHADOWED");

    let with_shadow = r#"
const LIMIT: I64 = 10;
effect Log { fn emit(x: I64) -> I64; }
fn main() -> I64 uses [] {
    return with Log {
        fn emit(LIMIT: I64) -> I64 { return LIMIT; }
    } in {
        Log.emit(1)
    };
}
"#;
    assert_err(with_shadow, "E_CONST_SHADOWED");

    // [Major-04] const 上下文对有手写 impl Debug 的结构体调 format 精准报 E_CONST_CALL_NON_CONST
    let const_custom_debug = r#"
struct Sec { x: I64 }
impl Debug for Sec {
    fn debug_str(self) -> Str uses [] { return "sec"; }
}
const MSG: Str = format("{}", Sec { x: 1 });
fn main() -> I64 uses [] { if !MSG.eq("") { return 1; } return 0; }
"#;
    let out_cd = check_source("const_custom_debug.jian", const_custom_debug);
    assert!(
        out_cd.diagnostics.iter().any(|d| d.code == "E_CONST_CALL_NON_CONST"),
        "expected E_CONST_CALL_NON_CONST, got:\n{}",
        fmt_diags(&out_cd.diagnostics)
    );
    assert!(
        !out_cd.diagnostics.iter().any(|d| d.code == "E_FORMAT_ARG_TYPE"),
        "must not misreport E_FORMAT_ARG_TYPE, got:\n{}",
        fmt_diags(&out_cd.diagnostics)
    );

    // 7. [Minor-02] jian fmt CLI 走多语言配置表（--check 失败文案 & 无文件文案）
    let tmp_dir = fresh_dir("fmt_i18n");
    let dirty_file = tmp_dir.join("dirty.jian");
    fs::write(&dirty_file, "fn main()->I64 uses []{return 0;}\n").unwrap();
    let check_zh = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
        .args(["fmt", "--check", "--lang", "zh"])
        .arg(&dirty_file)
        .output()
        .unwrap();
    assert!(!check_zh.status.success());
    let stderr_zh = String::from_utf8_lossy(&check_zh.stderr);
    assert!(
        stderr_zh.contains("未按规范格式化"),
        "expected zh ui.fmt_check_failed on stderr, got: {stderr_zh}"
    );
    let check_en = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
        .args(["fmt", "--check", "--lang", "en"])
        .arg(&dirty_file)
        .output()
        .unwrap();
    assert!(!check_en.status.success());
    let stderr_en = String::from_utf8_lossy(&check_en.stderr);
    assert!(
        stderr_en.contains("unformatted file(s)"),
        "expected en ui.fmt_check_failed on stderr, got: {stderr_en}"
    );
    let missing_out = std::process::Command::new(env!("CARGO_BIN_EXE_jian"))
        .args(["fmt", "--lang", "zh"])
        .arg(tmp_dir.join("nonexistent_dir"))
        .output()
        .unwrap();
    assert!(!missing_out.status.success());
    let missing_err = String::from_utf8_lossy(&missing_out.stderr);
    assert!(
        missing_err.contains("找到任何"),
        "expected localized ui.fmt_no_files, got: {missing_err}"
    );
    let _ = fs::remove_dir_all(&tmp_dir);

    // 8. [Minor-03] embed::scan_embed_literals 忽略方法/限定调用与函数声明前缀
    let scan_src = r#"
fn embed_str(p: Str) -> Str uses [] { return p; }
fn demo() -> I64 uses [] {
    let _a: Str = obj.embed_str("fake1.txt");
    let _b: Str = Eff::embed_bytes("fake2.bin");
    let _c: Str = embed_str("real.txt");
    return 0;
}
"#;
    let scanned = jian::embed::scan_embed_literals("scan.jian", scan_src);
    assert_eq!(scanned.len(), 1);
    assert_eq!(scanned[0].raw_path, "real.txt");
    assert!(scanned[0].is_str);

    // 9. [Critical-R2-01] `impl` 目标类型严禁在容器内嵌标量精化（如 Array<I64<1..=10>, 1> / RingBuf<I64<1..=10>, 2>）
    let impl_refined_array = r#"
trait Peek {
    fn get(self) -> I64<1..=10> uses [];
}
impl Peek for Array<I64<1..=10>, 1> {
    fn get(self) -> I64<1..=10> uses [] { return self[0]; }
}
fn main() -> I64 uses [] {
    let bad: Array<I64, 1> = [999];
    let forged: I64<1..=10> = bad.get();
    return forged;
}
"#;
    assert_err(impl_refined_array, "E_IMPL_INVALID_TARGET");

    let impl_refined_ringbuf = r#"
trait HasLen {
    fn tag(self) -> I64 uses [];
}
impl HasLen for RingBuf<I64<1..=10>, 2> {
    fn tag(self) -> I64 uses [] { return 1; }
}
"#;
    assert_err(impl_refined_ringbuf, "E_IMPL_INVALID_TARGET");

    // 10. [Major-R2-01] 泛型关联类型等式 `tp.assoc_eq` 必须精确匹配精化区间，严禁剥离精化静默放行
    let assoc_eq_unrefined = r#"
trait Witness {
    type Proof;
    fn ok(self) -> Bool uses [];
}
struct Bad { v: I64 }
impl Witness for Bad {
    type Proof = I64;
    fn ok(self) -> Bool uses [] { return true; }
}
fn require_pos<T: Witness<Proof = I64<1..=10>>>(w: T) -> Bool uses [] {
    return w.ok();
}
fn main() -> I64 uses [] {
    let b: Bad = Bad { v: 1 };
    if require_pos(b) { return 1; }
    return 0;
}
"#;
    assert_err(assoc_eq_unrefined, "E_TYPE_MISMATCH");

    let assoc_eq_disjoint = r#"
trait Witness {
    type Proof;
    fn ok(self) -> Bool uses [];
}
struct High { v: I64 }
impl Witness for High {
    type Proof = I64<100..=200>;
    fn ok(self) -> Bool uses [] { return true; }
}
fn require_pos<T: Witness<Proof = I64<1..=10>>>(w: T) -> Bool uses [] {
    return w.ok();
}
fn main() -> I64 uses [] {
    let h: High = High { v: 1 };
    if require_pos(h) { return 1; }
    return 0;
}
"#;
    assert_err(assoc_eq_disjoint, "E_TYPE_MISMATCH");

    // 11. [Minor-R2-01] 自定义 `unit` 定点数手写 `impl Debug` 在 `const` 阶段须精准报 `E_CONST_CALL_NON_CONST`
    let const_unit_custom_debug = r#"
unit MyFixed = Fixed<scale = 4> suffix mf;
impl Debug for MyFixed {
    fn debug_str(self) -> Str uses [] { return "custom"; }
}
const MSG: Str = format("{}", 1.2500_mf);
fn main() -> I64 uses [] {
    if !MSG.eq("") { return 1; }
    return 0;
}
"#;
    let out_ucd = check_source("const_unit_custom_debug.jian", const_unit_custom_debug);
    assert!(
        out_ucd.diagnostics.iter().any(|d| d.code == "E_CONST_CALL_NON_CONST"),
        "expected E_CONST_CALL_NON_CONST for custom unit impl Debug in const, got:\n{}",
        fmt_diags(&out_ucd.diagnostics)
    );
}
