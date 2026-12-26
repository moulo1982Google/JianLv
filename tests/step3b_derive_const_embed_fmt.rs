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

    // 12. 65 层嵌套 JSON 防 DoS（返回 Result::Err 绝不栈溢出）
    let mut deep = String::new();
    for _ in 0..65 {
        deep.push('[');
    }
    deep.push('1');
    for _ in 0..65 {
        deep.push(']');
    }
    let src_dos = format!(
        r#"fn main() -> I64 uses [] {{
    let bad: Str = "{deep}";
    if I64::from_json(bad).is_err() {{
        return 1;
    }}
    return 0;
}}
"#
    );
    let (c_dos, _) = run_ok(&src_dos);
    assert_eq!(c_dos, 1);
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

    assert_eq!(h0, h0_again, "export_abi_hash V3 must be deterministic");
    assert_ne!(
        h0, h_trait,
        "export_abi_hash V3 must change when pub trait signature changes"
    );
    assert_ne!(
        h0, h_derive,
        "export_abi_hash V3 must change when pub type adds @derive(Eq) impl"
    );
}
