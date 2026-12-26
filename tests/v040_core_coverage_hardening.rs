//! `v0.4.0` 核心模块覆盖率加固与对抗边界测试套件：
//! 集中覆盖 `vm_marshal`、`derive_codec`、`jbc_verify`、`checker_trait`、`mir_iter`、
//! `vm`/`vm_jit_bridge`/`wal`/`exe_pack`、`const_eval`/`embed`/`std_host`/`exe_builder`
//! 的全部核心布局变体、异常边界、恶意载荷防线与静态诊断路径。

use jian::diag::Diagnostic;
use jian::exe_builder::build_single_file_exe;
use jian::jbc::{
    disasm_module, enc_br, enc_call, enc_ptr_off, enc_ptr_var, enc_ri, enc_rrr, encode_jbc,
    fn_flags, EffectDesc, EffectHandlerDesc, EffectMethodDesc, JbcFunc, JbcModule, Opcode, RegTy,
    JBC_FORMAT_MAJOR,
};
use jian::jbc_verify::{verify_jbc_bytes, verify_module};
use jian::layout::{FieldDesc, LayoutKind, TypeLayout};
use jian::vm::{CaptureHost, HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap};
use jian::{check_source, check_source_with_base_dir, compile_to_jbc, run_source_on_vm, VmRunError};
use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::derive_codec::{
    decode_layout_bytes_into, decode_layout_json_into, encode_layout_bytes_entry,
    encode_layout_json_entry, format_layout_debug_entry,
};
use jian_vm::exe_pack::{
    encode_aot_trailer, encode_trailer, parse_embedded_jbc_from_slice,
    parse_embedded_payload_from_slice, strip_verified_trailer_len, try_extract_embedded_jbc,
    try_extract_embedded_payload,
};
use jian_vm::wal::{
    decode_wal, encode_host_val, encode_wal, hash_host_args, WalError, WalEvent, WalRecorder,
    WalReplayer,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("jian_v040_cov_{tag}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn fmt_diags(ds: &[Diagnostic]) -> String {
    ds.iter()
        .map(|d| format!("[{}] {}:{} {:?}", d.code, d.span.line, d.span.col, d.args))
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_check_err(src: &str, expected_code: &str) {
    let out = check_source("cov_neg.jian", src);
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "expected {expected_code}, got:\n{}\n--- src ---\n{src}",
        fmt_diags(&out.diagnostics)
    );
}

fn run_ok(src: &str) -> (i64, String) {
    let mut host = CaptureHost::new();
    match run_source_on_vm("cov_ok.jian", src, VmConfig::default(), &mut host) {
        Ok((code, _)) => (code, host.stdout),
        Err(VmRunError::Diagnostics(ds)) => {
            panic!("expected run ok, got diagnostics:\n{}\n--- src ---\n{src}", fmt_diags(&ds))
        }
        Err(VmRunError::Trap(t)) => {
            panic!("expected run ok, got trap: {:?}\n--- src ---\n{src}", t.trap)
        }
    }
}

fn fn_id_by_name(verified: &jian::jbc_verify::VerifiedModule, name: &str) -> u32 {
    verified
        .module()
        .functions
        .iter()
        .position(|f| f.name == name)
        .unwrap_or_else(|| panic!("missing fn '{name}'")) as u32
}

// ==================== 1. vm_marshal：全布局双向结构化封送与恶意边界 ====================

#[test]
fn cov_01_vm_marshal_all_layouts_and_negative_guards() {
    let src = r#"
enum Tag3 {
    Empty,
    Num(I32),
    Named { a: U16, label: Str },
}

enum ColdTag3 {
    C0,
    C1(I16),
    C2 { x: U8, y: I8 },
}

state machine MiniSm {
    initial state S0 { v: I64 }
    terminal state S1 { v: I64 }
    event Go { d: I64 }
    on S0 + Go -> S1 { v: state.v + event.d }
}

struct FullRec {
    u: Unit,
    b: Bool,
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
    bps: Bps<0..=500>,
    s: Str,
    fs: FixedStr<8>,
    arr: Array<I32, 2>,
    rb: RingBuf<I16, 3>,
    opt: Option<I32>,
    res: Result<I32, Str>,
    en: Tag3,
}

state ColdAll {
    pub u: Unit,
    pub b: Bool,
    pub i8v: I8,
    pub i16v: I16,
    pub i32v: I32,
    pub i64v: I64,
    pub i128v: I128,
    pub u8v: U8,
    pub u16v: U16,
    pub u32v: U32,
    pub u64v: U64,
    pub px: Price,
    pub bps: Bps<0..=500>,
    pub fs: FixedStr<8>,
    pub arr: Array<I32, 2>,
    pub rb: RingBuf<I16, 3>,
    pub opt: Option<I32>,
    pub res: Result<I32, U8>,
    pub en: ColdTag3,
}

fn echo_full(x: FullRec) -> FullRec uses [] {
    return x;
}

fn echo_cold(x: ColdAll) -> ColdAll uses [] {
    return x;
}

fn make_sm_err() -> Result<MiniSm, MiniSm::Error> uses [] {
    let m: MiniSm = MiniSm::S0 { v: 1 };
    let r: Result<MiniSm, MiniSm::Error> = m.step(MiniSm::Event::Go { d: 2 });
    return match r {
        Result::Ok(m2) => m2.step(MiniSm::Event::Go { d: 3 }),
        Result::Err(e) => Result::Err(e),
    };
}

fn read_cold_view(v: StateView<ColdAll>) -> I64 reads [ColdAll] uses [] {
    return v.i64v;
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("marshal_all.jian", src).unwrap();
    let verified = verify_jbc_bytes("marshal_all.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();

    let echo_full_id = fn_id_by_name(&verified, "echo_full");
    let make_sm_err_id = fn_id_by_name(&verified, "make_sm_err");

    // 1) 完整结构化 FullRec（含 Str + Enum Named + Option Some + Result Ok + RingBuf）双向往返
    let rec_some = HostVal::Record(vec![
        HostVal::Unit,
        HostVal::Bool(true),
        HostVal::I8(-5),
        HostVal::I16(-300),
        HostVal::I32(-100000),
        HostVal::I64(42),
        HostVal::I128(-99999999999999999999i128),
        HostVal::U8(200),
        HostVal::U16(60000),
        HostVal::U32(3_000_000_000),
        HostVal::U64(9_000_000_000_000),
        HostVal::I64(123_0000_0000),
        HostVal::I64(250),
        HostVal::Str("hello-marshal".to_string()),
        HostVal::FixedStr("FS123".to_string()),
        HostVal::Array(vec![HostVal::I32(10), HostVal::I32(-20)]),
        HostVal::RingBuf(vec![HostVal::I16(7), HostVal::I16(8)]),
        HostVal::Sum {
            tag: 1,
            fields: vec![HostVal::I32(77)],
        },
        HostVal::Sum {
            tag: 0,
            fields: vec![HostVal::I32(88)],
        },
        HostVal::Sum {
            tag: 2,
            fields: vec![HostVal::U16(9), HostVal::Str("named".to_string())],
        },
    ]);
    let out1 = vm
        .call_structured(echo_full_id, &[VmArg::Val(rec_some.clone())], &mut host)
        .expect("echo_full roundtrip 1");
    assert_eq!(out1, rec_some);

    // 2) 变体分支 2：Option None + Result Err + Enum Unit + Enum Tuple
    let mut rec_none = match rec_some.clone() {
        HostVal::Record(v) => v,
        _ => unreachable!(),
    };
    rec_none[17] = HostVal::Sum {
        tag: 0,
        fields: vec![],
    };
    rec_none[18] = HostVal::Sum {
        tag: 1,
        fields: vec![HostVal::Str("err-msg".to_string())],
    };
    rec_none[19] = HostVal::Sum {
        tag: 0,
        fields: vec![],
    };
    let out2 = vm
        .call_structured(echo_full_id, &[VmArg::Val(HostVal::Record(rec_none.clone()))], &mut host)
        .expect("echo_full roundtrip 2");
    assert_eq!(out2, HostVal::Record(rec_none.clone()));

    rec_none[19] = HostVal::Sum {
        tag: 1,
        fields: vec![HostVal::I32(-123)],
    };
    let out3 = vm
        .call_structured(echo_full_id, &[VmArg::Val(HostVal::Record(rec_none.clone()))], &mut host)
        .expect("echo_full roundtrip 3");
    assert_eq!(out3, HostVal::Record(rec_none));

    // 3) 负例：精化 Bps 越界、字段数错、Array 长度错、RingBuf 超容、FixedStr 超长、非法 Option/Result/Enum tag、错类型
    let bad_bps = {
        let mut v = match rec_some.clone() {
            HostVal::Record(v) => v,
            _ => unreachable!(),
        };
        v[12] = HostVal::I64(501);
        HostVal::Record(v)
    };
    assert_eq!(
        vm.call_structured(echo_full_id, &[VmArg::Val(bad_bps)], &mut host)
            .unwrap_err()
            .trap,
        VmTrap::RefinementViolation
    );

    let bad_cases: Vec<HostVal> = vec![
        HostVal::Record(vec![HostVal::Unit]),
        HostVal::I64(1),
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[14] = HostVal::FixedStr("TOO_LONG_FIXED_STR".to_string());
            HostVal::Record(v)
        },
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[15] = HostVal::Array(vec![HostVal::I32(1)]);
            HostVal::Record(v)
        },
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[16] = HostVal::RingBuf(vec![HostVal::I16(1), HostVal::I16(2), HostVal::I16(3), HostVal::I16(4)]);
            HostVal::Record(v)
        },
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[17] = HostVal::Sum { tag: 2, fields: vec![] };
            HostVal::Record(v)
        },
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[18] = HostVal::Sum { tag: 2, fields: vec![] };
            HostVal::Record(v)
        },
        {
            let mut v = match rec_some.clone() { HostVal::Record(v) => v, _ => unreachable!() };
            v[19] = HostVal::Sum { tag: 9, fields: vec![] };
            HostVal::Record(v)
        },
    ];
    for bad in bad_cases {
        assert!(vm.call_structured(echo_full_id, &[VmArg::Val(bad)], &mut host).is_err());
    }

    // 4) 零 Str 冷块 ColdAll：同时覆盖 `alloc_cold_state`（走 `marshal_cold_host_val_for_layouts`）与 `StateView` 传参
    let cold_lid = verified.module().cold_schemas[0].layout_id;
    let cold_val = HostVal::Record(vec![
        HostVal::Unit,
        HostVal::Bool(true),
        HostVal::I8(-1),
        HostVal::I16(-2),
        HostVal::I32(-3),
        HostVal::I64(777),
        HostVal::I128(1234567890123456789i128),
        HostVal::U8(1),
        HostVal::U16(2),
        HostVal::U32(3),
        HostVal::U64(4),
        HostVal::I64(50_0000_0000),
        HostVal::I64(100),
        HostVal::FixedStr("COLD".to_string()),
        HostVal::Array(vec![HostVal::I32(1), HostVal::I32(2)]),
        HostVal::RingBuf(vec![HostVal::I16(9)]),
        HostVal::Sum { tag: 1, fields: vec![HostVal::I32(5)] },
        HostVal::Sum { tag: 1, fields: vec![HostVal::U8(255)] },
        HostVal::Sum { tag: 2, fields: vec![HostVal::U8(7), HostVal::I8(-7)] },
    ]);
    let cold_bytes =
        jian_vm::vm::marshal_cold_host_val_for_layouts(&verified.module().layouts, cold_lid, &cold_val)
            .expect("marshal_cold_host_val_for_layouts");
    assert!(jian_vm::vm::marshal_cold_host_val_for_layouts(
        &verified.module().layouts,
        cold_lid,
        &HostVal::Bytes(cold_bytes.clone())
    )
    .is_ok());

    let ch = vm.alloc_cold_state(cold_lid, Some(&cold_bytes)).unwrap();
    let v_res = vm
        .call_by_name("read_cold_view", &[VmArg::ColdView(&ch)], &mut host)
        .unwrap();
    assert_eq!(v_res, HostVal::I64(777));

    // 冷态封送负例（精化越界、长度不匹配、非法 tag、错类型）
    let mut bad_cold = match cold_val.clone() { HostVal::Record(v) => v, _ => unreachable!() };
    bad_cold[12] = HostVal::I64(-1);
    assert_eq!(
        jian_vm::vm::marshal_cold_host_val_for_layouts(
            &verified.module().layouts,
            cold_lid,
            &HostVal::Record(bad_cold)
        )
        .unwrap_err(),
        VmTrap::RefinementViolation
    );
    assert!(jian_vm::vm::marshal_cold_host_val_for_layouts(
        &verified.module().layouts,
        cold_lid,
        &HostVal::Bytes(vec![0u8; 3])
    )
    .is_err());

    // 5) StateMachineError 结构化解封
    let sm_err = vm
        .call_structured(make_sm_err_id, &[], &mut host)
        .expect("make_sm_err");
    assert!(matches!(sm_err, HostVal::Sum { tag: 1, .. }));
}

// ==================== 2. derive_codec：全类型 Debug/Bytes/Json 与恶意输入矩阵 ====================

#[test]
fn cov_02_derive_codec_all_types_debug_bytes_json_and_malicious_inputs() {
    let src = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
enum Shape {
    Dot,
    Line(I16),
    Box { w: U16, h: U8 },
}

@derive(Eq, Debug)
state machine Door {
    initial state Closed { tries: I64 }
    terminal state Opened { by: I64 }
    event Unlock { code: I64 }
    on Closed + Unlock -> Opened { by: event.code }
}

@derive(Eq, Clone, Debug, Bytes, Json)
struct AllWire {
    u: Unit,
    b: Bool,
    i8v: I8<-10..=10>,
    i16v: I16,
    i32v: I32,
    i64v: I64,
    i128v: I128,
    u8v: U8<1..=200>,
    u16v: U16,
    u32v: U32,
    u64v: U64,
    px: Price,
    qty: Qty,
    nt: Notional,
    bps: Bps<0..=1000>,
    fs: FixedStr<8>,
    arr: Array<I16, 2>,
    rb: RingBuf<U16, 3>,
    opt1: Option<I32>,
    opt2: Option<Option<I32>>,
    res: Result<I32, U8>,
    sh: Shape,
}

@derive(Eq, Clone, Debug, Json)
struct StrEsc {
    text: Str,
}

fn main() -> I64 uses [Console] {
    let mut rb: RingBuf<U16, 3> = RingBuf<U16, 3>::new();
    rb.push_overwrite(10_u16);
    rb.push_overwrite(20_u16);
    rb.push_overwrite(30_u16);
    rb.push_overwrite(40_u16);

    let a: AllWire = AllWire {
        u: (),
        b: true,
        i8v: -5_i8,
        i16v: -300_i16,
        i32v: -40000_i32,
        i64v: 123456,
        i128v: 17014118346046923173168730371588410572_i128,
        u8v: 100_u8,
        u16v: 50000_u16,
        u32v: 3000000000_u32,
        u64v: 1000000000000_u64,
        px: -12.34500000_px,
        qty: 5.5_qty,
        nt: 67.8975_nt,
        bps: 125,
        fs: FixedStr<8>::from_str("OK_1").unwrap_or(FixedStr<8>::empty()),
        arr: [-1_i16, 2_i16],
        rb: rb,
        opt1: Option::Some(99_i32),
        opt2: Option::Some(Option::None),
        res: Result::Err(7_u8),
        sh: Shape::Box { w: 12_u16, h: 3_u8 },
    };

    let wire: Array<U8, AllWire::BYTES_LEN> = a.to_bytes();
    let back_b: AllWire = match AllWire::from_bytes(wire.as_slice()) {
        Result::Ok(v) => v,
        Result::Err(_) => { return 1; },
    };
    let js: Str = back_b.to_json();
    let back_j: AllWire = match AllWire::from_json(js) {
        Result::Ok(v) => v,
        Result::Err(_) => { return 2; },
    };
    if !back_b.eq(a) || !back_j.eq(a) {
        return 3;
    }

    // 覆盖 Dot / Line / None / Some(Some) / Ok 分支与转义字符 Debug/Json
    let sh0: Shape = Shape::Dot;
    let sh1: Shape = Shape::Line(-7_i16);
    let _b0: Array<U8, Shape::BYTES_LEN> = sh0.to_bytes();
    let _b1: Array<U8, Shape::BYTES_LEN> = sh1.to_bytes();
    if Shape::from_json(sh0.to_json()).is_err() || Shape::from_json(sh1.to_json()).is_err() {
        return 4;
    }
    let esc: StrEsc = StrEsc { text: "a\"b\\c\nd\re\tf" };
    let esc_j: Str = esc.to_json();
    let esc_back: StrEsc = match StrEsc::from_json(esc_j) {
        Result::Ok(v) => v,
        Result::Err(_) => { return 5; },
    };
    if !esc_back.eq(esc) {
        return 6;
    }

    // 合法 JSON 转义含 \b \f \/ 与 UTF-16 代理对 emoji \uD83D\uDE00
    let sur_ok: Bool = StrEsc::from_json("{\"text\":\"\\b\\f\\/\\u0041\\uD83D\\uDE00\"}").is_ok();
    // 各类恶意 JSON 必须返回 Err
    let e1: Bool = StrEsc::from_json("{\"text\":\"\\x\"}").is_err();
    let e2: Bool = StrEsc::from_json("{\"text\":\"\\uDC00\"}").is_err();
    let e3: Bool = StrEsc::from_json("{\"text\":\"\\uD83D\\u0041\"}").is_err();
    let e4: Bool = StrEsc::from_json("{\"text\":\"\\uZZZZ\"}").is_err();
    let e5: Bool = StrEsc::from_json("{\"text\":\"ok\"} trailing").is_err();
    let r6: Result<Bool, Str> = Json::from_json("tru");
    let e6: Bool = r6.is_err();
    let e7: Bool = U8::from_json("-1").is_err();
    let e8: Bool = U8::from_json("256").is_err();
    let e9: Bool = I8::from_json("200").is_err();
    let e10: Bool = Shape::from_json("\"Unknown\"").is_err();
    let e11: Bool = Shape::from_json("{\"Unknown\":1}").is_err();
    let e12: Bool = Shape::from_json("{}").is_err();
    let r13: Result<Option<Option<I32>>, Str> = Json::from_json("{\"Bad\":1}");
    let e13: Bool = r13.is_err();
    let r14: Result<Result<I32, U8>, Str> = Json::from_json("{\"Other\":1}");
    let e14: Bool = r14.is_err();

    // StateMachine Debug & Eq
    let d1: Door = Door::Closed { tries: 1 };
    let d2: Door = Door::Closed { tries: 1 };
    let eq_d: Bool = d1.eq(d2);
    let _dbg_d: Str = d1.debug_str();
    let _dbg_a: Str = a.debug_str();
    let _dbg_e: Str = esc.debug_str();
    let _p: I64 = Console.println(format("{} {}", a.px, esc.text));

    if sur_ok && eq_d && e1 && e2 && e3 && e4 && e5 && e6 && e7 && e8 && e9 && e10 && e11 && e12 && e13 && e14 {
        return 0;
    }
    return 99;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 0);

    // 直接对底层 derive_codec 编解码器做字节篡改与异常分支验证
    let (jbc_bytes, _) = compile_to_jbc("codec_direct.jian", src).unwrap();
    let verified = verify_jbc_bytes("codec_direct.jian", &jbc_bytes).unwrap();
    let layouts = &verified.module().layouts;
    let all_wire_lid = layouts
        .iter()
        .position(|l| l.canonical_name == "AllWire")
        .unwrap() as u32;
    let wire_sz = jian_vm::layout::compute_wire_bytes(layouts, all_wire_lid).unwrap();
    let mut mem = vec![0u8; layouts[all_wire_lid as usize].size as usize];

    // 截断字节与超长字节均报 Err
    assert!(decode_layout_bytes_into(layouts, all_wire_lid, &vec![0u8; wire_sz - 1], &mut mem).is_err());
    assert!(decode_layout_bytes_into(layouts, all_wire_lid, &vec![0u8; wire_sz + 1], &mut mem).is_err());
    // 目标内存缓冲区过小报 Err
    assert!(decode_layout_bytes_into(layouts, all_wire_lid, &vec![0u8; wire_sz], &mut [0u8; 4]).is_err());
    // 非法 Bool (第 1 字节 = 2) 报 Err
    let mut bad_bool = vec![0u8; wire_sz];
    bad_bool[0] = 2;
    assert!(decode_layout_bytes_into(layouts, all_wire_lid, &bad_bool, &mut mem).is_err());
    // 非法 layout_id 报 Err
    assert!(format_layout_debug_entry(layouts, &[], &[], &[], 9999, 0, 0, false).is_err());
    assert!(encode_layout_json_entry(layouts, &[], &[], &[], 9999, 0, 0).is_err());
    assert!(encode_layout_bytes_entry(layouts, &[], &mut [0u8; 8], 0, 8, 9999, 0, 0).is_err());
    assert!(decode_layout_json_into(layouts, 9999, "{}", &mut mem, |_| Ok(0)).is_err());
}

// ==================== 3. jbc_verify：恶意与畸形 .jbc 字节码安全防线矩阵 ====================

fn minimal_valid_module() -> JbcModule {
    let pod = jian_vm::layout::layout_flags::POD_BITWISE_EQ;
    let layouts = vec![
        TypeLayout {
            canonical_name: "Unit".to_string(),
            kind: LayoutKind::Unit,
            size: 0,
            align: 1,
            flags: pod,
        },
        TypeLayout {
            canonical_name: "I64".to_string(),
            kind: LayoutKind::Int(IntWidth::I64),
            size: 8,
            align: 8,
            flags: pod,
        },
        TypeLayout {
            canonical_name: "Bool".to_string(),
            kind: LayoutKind::Bool,
            size: 1,
            align: 1,
            flags: pod,
        },
        TypeLayout {
            canonical_name: "Str".to_string(),
            kind: LayoutKind::Str,
            size: 8,
            align: 8,
            flags: jian_vm::layout::layout_flags::CONTAINS_STR,
        },
        TypeLayout {
            canonical_name: "StateS".to_string(),
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: "x".to_string(),
                    offset: 0,
                    layout_id: 1,
                    refinement: None,
                }],
            },
            size: 8,
            align: 8,
            flags: jian_vm::layout::layout_flags::CONTAINS_STATE_OR_SM | pod,
        },
        TypeLayout {
            canonical_name: "OptI64".to_string(),
            kind: LayoutKind::Option {
                payload_off: 8,
                some_layout: 1,
            },
            size: 16,
            align: 8,
            flags: 0,
        },
        TypeLayout {
            canonical_name: "ResI64Str".to_string(),
            kind: LayoutKind::Result {
                payload_off: 8,
                ok_layout: 1,
                err_layout: 3,
            },
            size: 16,
            align: 8,
            flags: jian_vm::layout::layout_flags::CONTAINS_STR,
        },
        TypeLayout {
            canonical_name: "ArrU8_8".to_string(),
            kind: LayoutKind::Array {
                elem_layout: 8,
                cap: 8,
                stride: 1,
            },
            size: 8,
            align: 1,
            flags: pod,
        },
        TypeLayout {
            canonical_name: "U8".to_string(),
            kind: LayoutKind::Int(IntWidth::U8),
            size: 1,
            align: 1,
            flags: pod,
        },
        TypeLayout {
            canonical_name: "I128".to_string(),
            kind: LayoutKind::Int(IntWidth::I128),
            size: 16,
            align: 16,
            flags: pod,
        },
    ];
    let state_hash = jian_vm::layout::compute_cold_schema_hash(&layouts, 4).unwrap();
    let cold_schemas = vec![jian_vm::layout::ColdSchemaEntry {
        canonical_name: "StateS".to_string(),
        role: jian_vm::layout::ColdSchemaRole::DefinedColdState,
        layout_id: 4,
        size: 8,
        align: 8,
        schema_hash: state_hash,
    }];
    let cold_table_hash = jian_vm::layout::compute_cold_table_hash(&cold_schemas);
    JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: 3,
        flags: jian_vm::jbc::jbc_flags::HAS_MAIN,
        entry_fn_id: 0,
        cold_schema_hash: cold_table_hash,
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new(), "hi".to_string()],
        const64: vec![0, 42],
        const128: vec![0, 100],
        jump_tables: vec![],
        layouts,
        cold_schemas,
        effects: vec![EffectDesc {
            canonical_id: "Eff".to_string(),
            is_forbidden_hotfix: false,
            methods: vec![EffectMethodDesc {
                name: "ping".to_string(),
                is_async: false,
                param_reg_tys: vec![RegTy::I64],
                has_sret: false,
                sret_layout_id: 0,
                ret_reg_ty: RegTy::I64,
            }],
        }],
        effect_call_sites: vec![],
        effect_handlers: vec![],
        functions: vec![JbcFunc {
            name: "main".to_string(),
            file: "m.jian".to_string(),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 0,
            has_sret: false,
            sret_layout_id: 0,
            ret_reg_ty: RegTy::I64,
            frame_mem_bytes: 0,
            frame_slots: vec![],
            reg_types: vec![RegTy::I64],
            required_effects: vec![],
            reads_states: vec![],
            code: vec![
                enc_ri(Opcode::Const64, 0, 0, 1),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            line_table: vec![],
        }],
    }
}

#[test]
fn cov_03_jbc_verify_comprehensive_malicious_bytecode_matrix() {
    let base = minimal_valid_module();
    if let Err(ds) = verify_module("ok.jbc", base.clone()) {
        panic!("base module invalid:\n{}", fmt_diags(&ds));
    }
    let encoded = encode_jbc(&base).unwrap();
    assert!(verify_jbc_bytes("ok.jbc", &encoded).is_ok());

    let mut cases: Vec<(&str, JbcModule)> = Vec::new();

    // P1: 非法主版本、次版本、越界 entry_fn_id、空函数体
    let mut m = base.clone();
    m.format_major = 99;
    cases.push(("bad_major", m));

    let mut m = base.clone();
    m.format_minor = 99;
    cases.push(("bad_minor", m));

    let mut m = base.clone();
    m.entry_fn_id = 77;
    cases.push(("bad_entry", m));

    let mut m = base.clone();
    m.functions[0].code.clear();
    cases.push(("empty_code", m));

    // P2: 布局自环、非法对齐、冷态哈希错配
    let mut m = base.clone();
    m.layouts.push(TypeLayout {
        canonical_name: "Cycle".to_string(),
        kind: LayoutKind::Option {
            payload_off: 8,
            some_layout: 10,
        },
        size: 16,
        align: 8,
        flags: 0,
    });
    cases.push(("layout_cycle", m));

    let mut m = base.clone();
    m.layouts[1].align = 3; // 非 2 的幂
    cases.push(("bad_align", m));

    let mut m = base.clone();
    m.cold_schema_hash = [0xAA; 32];
    cases.push(("cold_hash_mismatch", m));

    // P3: 非法返回类型、async fn 接收 StateView、hotfix 返回 StateBlock、handler 捕获非法类型
    let mut m = base.clone();
    m.functions[0].ret_reg_ty = RegTy::StateView(4);
    cases.push(("ret_state_view", m));

    let mut m = base.clone();
    m.functions[0].fn_flags = fn_flags::IS_ASYNC;
    m.functions[0].param_reg_slots = 1;
    m.functions[0].reg_types = vec![RegTy::StateView(4), RegTy::I64];
    cases.push(("async_state_view_param", m));

    let mut m = base.clone();
    m.functions[0].module_kind = ModuleKind::Hotfix;
    m.functions[0].has_sret = true;
    m.functions[0].sret_layout_id = 4;
    m.functions[0].param_reg_slots = 1;
    m.functions[0].ret_reg_ty = RegTy::Void;
    m.functions[0].reg_types = vec![RegTy::MutPtr(4)];
    m.functions[0].code = vec![enc_rrr(Opcode::RetVoid, 0, 0, 0, 0)];
    cases.push(("hotfix_sret_state", m));

    let mut m = base.clone();
    m.effect_handlers.push(EffectHandlerDesc {
        eff_id: 99,
        capture_reg_tys: vec![RegTy::MutPtr(1)],
        method_fn_ids: vec![],
    });
    cases.push(("bad_handler_desc", m));

    // P4: 各类非法操作码/越界寄存器/类型错配/越界跳转/v0.3 禁区
    let bad_inst_cases: Vec<(&str, Vec<RegTy>, Vec<u64>)> = vec![
        ("bad_const64_idx", vec![RegTy::I64], vec![enc_ri(Opcode::Const64, 0, 0, 999), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_const_str_ty", vec![RegTy::I64], vec![enc_ri(Opcode::ConstStr, 0, 0, 1), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_add_ty", vec![RegTy::Bool, RegTy::I64], vec![enc_rrr(Opcode::AddI64, 0, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_oob_reg", vec![RegTy::I64], vec![enc_rrr(Opcode::AddI64, 0, 0, 9, 0), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_jmp_oob", vec![RegTy::I64], vec![enc_br(Opcode::Jmp, 99, 0, 0), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_i128_unpaired", vec![RegTy::I128Lo, RegTy::I64], vec![enc_rrr(Opcode::I128CheckedBin, 0, 0, 0, 0), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_layout_debug_aux", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::LayoutDebug, 2, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_layout_debug_lid", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::LayoutDebug, 0, 0, 1, 99), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_layout_debug_unit_r1", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::LayoutDebug, 0, 0, 1, 0), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_layout_to_json_aux", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::LayoutToJson, 1, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_layout_from_json_dst", vec![RegTy::I64, RegTy::Str], vec![enc_rrr(Opcode::LayoutFromJson, 0, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_layout_to_bytes_str", vec![RegTy::MutPtr(7), RegTy::Str], vec![enc_rrr(Opcode::LayoutToBytes, 0, 0, 1, 3), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_layout_from_bytes_lid", vec![RegTy::MutPtr(6), RegTy::Slice(8)], vec![enc_rrr(Opcode::LayoutFromBytes, 0, 0, 1, 99), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_str_concat_ty", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::StrConcat, 0, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
        ("bad_pop_handler_empty", vec![RegTy::I64], vec![enc_rrr(Opcode::PopHandler, 0, 0, 0, 0), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_call_oob_fn", vec![RegTy::I64], vec![enc_call(Opcode::Call, 0, 0, 99), enc_rrr(Opcode::Ret, 0, 0, 0, 0)]),
        ("bad_fallthrough_no_term", vec![RegTy::I64], vec![enc_ri(Opcode::Const64, 0, 0, 1)]),
        ("bad_uninit_str_handle", vec![RegTy::Str, RegTy::I64], vec![enc_rrr(Opcode::StrConcat, 0, 0, 0, 0), enc_ri(Opcode::Const64, 0, 1, 1), enc_rrr(Opcode::Ret, 0, 0, 1, 0)]),
    ];
    for (label, rts, code) in bad_inst_cases {
        let mut m = base.clone();
        m.functions[0].reg_types = rts;
        m.functions[0].code = code;
        cases.push((label, m));
    }

    // v0.2 模块不允许 v0.3 指令
    let mut m_v2 = base.clone();
    m_v2.format_minor = 2;
    m_v2.functions[0].reg_types = vec![RegTy::Str, RegTy::I64];
    m_v2.functions[0].code = vec![
        enc_ri(Opcode::ConstStr, 0, 0, 1),
        enc_rrr(Opcode::StrConcat, 0, 0, 0, 0),
        enc_ri(Opcode::Const64, 0, 1, 1),
        enc_rrr(Opcode::Ret, 0, 0, 1, 0),
    ];
    cases.push(("v02_forbids_str_concat", m_v2));

    // Hotfix 禁 LayoutFromJson / LayoutFromBytes 构造 StateBlock
    let mut m_hf = base.clone();
    m_hf.layouts.push(TypeLayout {
        canonical_name: "ResStateStr".to_string(),
        kind: LayoutKind::Result {
            payload_off: 8,
            ok_layout: 4,
            err_layout: 3,
        },
        size: 16,
        align: 8,
        flags: jian_vm::layout::layout_flags::CONTAINS_STR
            | jian_vm::layout::layout_flags::CONTAINS_STATE_OR_SM,
    });
    m_hf.functions[0].module_kind = ModuleKind::Hotfix;
    m_hf.functions[0].reg_types = vec![RegTy::MutPtr(10), RegTy::Str, RegTy::I64];
    m_hf.functions[0].frame_mem_bytes = 16;
    m_hf.functions[0].frame_slots = vec![jian_vm::jbc::FrameSlotDesc {
        offset: 0,
        layout_id: 10,
    }];
    m_hf.functions[0].code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
        enc_ri(Opcode::ConstStr, 0, 1, 1),
        enc_rrr(Opcode::LayoutFromJson, 0, 0, 1, 4),
        enc_ri(Opcode::Const64, 0, 2, 1),
        enc_rrr(Opcode::Ret, 0, 0, 2, 0),
    ];
    cases.push(("hotfix_layout_from_json_state", m_hf));

    for (label, m) in cases {
        assert!(
            verify_module(label, m).is_err(),
            "verifier must reject malformed module '{label}'"
        );
    }

    // 额外校验损坏字节流
    assert!(verify_jbc_bytes("trunc.jbc", b"JBC").is_err());
    let mut corrupt = encoded.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xFF;
    assert!(verify_jbc_bytes("corrupt.jbc", &corrupt).is_err());
}

// ==================== 4. checker_trait：特征/实现/泛型/派生/format/迭代器诊断全矩阵 ====================

#[test]
fn cov_04_checker_trait_diagnostics_ufcs_generics_derive_format() {
    // 1) trait 声明校验：重复 trait、重复 assoc、重复方法、pub trait 泄露私有类型
    assert_check_err("trait A { fn f(self) -> I64 uses []; }\ntrait A { fn g(self) -> I64 uses []; }\n", "E_DUP_TYPE");
    assert_check_err("trait A { type T; type T; fn f(self) -> I64 uses []; }\n", "E_DUP_TYPE");
    assert_check_err("trait A { fn f(self) -> I64 uses []; fn f(self) -> I64 uses []; }\n", "E_DUP_FN");

    // 2) impl 校验：未知 trait、派生独占 trait、非法目标、缺/多/重复关联类型、缺/多方法、签名/接收者不匹配、冲突 impl
    assert_check_err("struct S { x: I64 }\nimpl NoSuch for S {}\n", "E_PARSE_UNKNOWN_TYPE");
    assert_check_err("struct S { x: I64 }\nimpl Eq for S { fn eq(self, o: Self) -> Bool uses [] { return true; } }\n", "E_IMPL_BUILTIN_DERIVE_ONLY");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nimpl T for Unit { fn f(self) -> I64 uses [] { return 0; } }\n", "E_IMPL_INVALID_TARGET");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nimpl T for Option<I64> { fn f(self) -> I64 uses [] { return 0; } }\n", "E_IMPL_INVALID_TARGET");
    assert_check_err("trait T { type Out; fn f(self) -> Self::Out uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [] { return self.x; } }\n", "E_IMPL_MISSING_ITEM");
    assert_check_err("trait T { type Out; fn f(self) -> Self::Out uses []; }\nstruct S { x: I64 }\nimpl T for S { type Out = I64; type Extra = I64; fn f(self) -> I64 uses [] { return self.x; } }\n", "E_IMPL_UNKNOWN_ITEM");
    assert_check_err("trait T { type Out; fn f(self) -> Self::Out uses []; }\nstruct S { x: I64 }\nimpl T for S { type Out = I64; type Out = I64; fn f(self) -> I64 uses [] { return self.x; } }\n", "E_DUP_TYPE");
    assert_check_err("trait T { fn f(self) -> I64 uses []; fn g(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [] { return 0; } }\n", "E_IMPL_MISSING_ITEM");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [] { return 0; } fn extra(self) -> I64 uses [] { return 1; } }\n", "E_IMPL_UNKNOWN_ITEM");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(mut self) -> I64 uses [] { return 0; } }\n", "E_IMPL_SIG_MISMATCH");
    assert_check_err("trait T { fn f(self, a: I64) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [] { return 0; } }\n", "E_IMPL_SIG_MISMATCH");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> Bool uses [] { return true; } }\n", "E_IMPL_SIG_MISMATCH");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [] { return 0; } }\nimpl T for S { fn f(self) -> I64 uses [] { return 1; } }\n", "E_IMPL_DUPLICATE");

    // 3) 多特征方法歧义与 UFCS 消歧
    assert_check_err(
        r#"
trait A { fn ping(self) -> I64 uses []; }
trait B { fn ping(self) -> I64 uses []; }
struct S { x: I64 }
impl A for S { fn ping(self) -> I64 uses [] { return 1; } }
impl B for S { fn ping(self) -> I64 uses [] { return 2; } }
fn main() -> I64 uses [] {
    let s: S = S { x: 0 };
    return s.ping();
}
"#,
        "E_METHOD_AMBIGUOUS",
    );

    // 4) @derive 字段穿透限制（含 Str 禁 Bytes、含状态机禁 Clone/Bytes/Json、精化容器禁 Json）
    assert_check_err("@derive(Bytes)\nstruct HasStr { s: Str }\n", "E_DERIVE_BYTES_UNSUPPORTED_FIELD");
    let sm_def = "state machine Sm { initial state A {} terminal state B {} event E {} on A + E -> B {} }\n";
    assert_check_err(&format!("{sm_def}@derive(Clone)\nstruct Wrap {{ m: Sm }}\n"), "E_DERIVE_UNSUPPORTED_TARGET");
    assert_check_err(&format!("{sm_def}@derive(Bytes)\nstruct Wrap {{ m: Sm }}\n"), "E_DERIVE_UNSUPPORTED_TARGET");
    assert_check_err(&format!("{sm_def}@derive(Json)\nstruct Wrap {{ m: Sm }}\n"), "E_DERIVE_UNSUPPORTED_TARGET");
    assert_check_err("@derive(Json)\nstruct BadRef { arr: Array<I64<1..=10>, 2> }\n", "E_DERIVE_UNSUPPORTED_TARGET");

    // 5) format(...) 全错误路径
    assert_check_err("fn main() -> I64 uses [] { let _s: Str = format(); return 0; }\n", "E_FORMAT_NOT_LITERAL");
    assert_check_err("fn main() -> I64 uses [] { let t: Str = \"{}\"; let _s: Str = format(t, 1); return 0; }\n", "E_FORMAT_NOT_LITERAL");
    assert_check_err("fn main() -> I64 uses [] { let _s: Str = format(\"bad {\"); return 0; }\n", "E_FORMAT_SYNTAX");
    assert_check_err("fn main() -> I64 uses [] { let _s: Str = format(\"bad }\"); return 0; }\n", "E_FORMAT_SYNTAX");
    assert_check_err("fn main() -> I64 uses [] { let _s: Str = format(\"{} {}\", 1); return 0; }\n", "E_FORMAT_ARG_COUNT");
    assert_check_err("struct NoDbg { x: I64 }\nfn main() -> I64 uses [] { let _s: Str = format(\"{}\", NoDbg { x: 1 }); return 0; }\n", "E_FORMAT_ARG_TYPE");

    // 6) 泛型边界：重复类型参数、未知特征、未知关联类型、Turbofish 数量错、无法推导类型参数、不满足特征约束
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nfn g<A: T, A: T>(x: A) -> I64 uses [] { return x.f(); }\n", "E_DUP_TYPE");
    assert_check_err("fn g<A: NoSuchTrait>(x: A) -> I64 uses [] { return 0; }\n", "E_PARSE_UNKNOWN_TYPE");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nfn g<A: T<NoAssoc = I64>>(x: A) -> I64 uses [] { return x.f(); }\n", "E_IMPL_UNKNOWN_ITEM");
    assert_check_err("trait T { fn f(self) -> I64 uses []; }\nfn g<A: T>(x: A) -> I64 uses [] { return x.f(); }\nfn main() -> I64 uses [] { return g::<I64, I64>(1); }\n", "E_TYPE_MISMATCH");
    assert_check_err("struct NoT { x: I64 }\ntrait T { fn f(self) -> I64 uses []; }\nfn g<A: T>(x: A) -> I64 uses [] { return x.f(); }\nfn main() -> I64 uses [] { return g(NoT { x: 1 }); }\n", "E_TYPE_MISMATCH");
    assert_check_err("fn main() -> I64 uses [] { let _n: U64 = Str::BYTES_LEN; return 0; }\n", "E_PARSE_UNKNOWN_TYPE");
    assert_check_err("struct NoBytes { x: I64 }\nfn main() -> I64 uses [] { let _n: U64 = NoBytes::BYTES_LEN; return 0; }\n", "E_TRAIT_NOT_SATISFIED");

    // 7) 迭代器错误路径：回调类型不匹配、非函数回调、回调带效应、对非迭代类型调 sum
    assert_check_err(
        "fn bad_cb(x: Bool) -> Bool uses [] { return x; }\nfn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; return a.iter().filter(bad_cb).count() == 0_u64; }\n",
        "E_TYPE_MISMATCH",
    );
    assert_check_err(
        "fn eff_cb(x: I64) -> Bool uses [Console] { let _r: I64 = Console.println(format(\"{}\", x)); return true; }\nfn main() -> I64 uses [Console] { let a: Array<I64, 2> = [1, 2]; let _c: U64 = a.iter().filter(eff_cb).count(); return 0; }\n",
        "E_ITER_CALLBACK_EFFECT",
    );
    assert_check_err(
        "fn main() -> I64 uses [] { let x: I64 = 1; return x.sum(); }\n",
        "E_UNKNOWN_METHOD",
    );

    // 8) 合法 UFCS + 关联类型投影 + 静态关联方法完整走通
    let valid_ufcs = r#"
trait Make {
    type Out;
    fn zero() -> Self uses [];
    fn val(self) -> Self::Out uses [];
}
struct Counter { n: I64 }
impl Make for Counter {
    type Out = I64;
    fn zero() -> Self uses [] { return Counter { n: 41 }; }
    fn val(self) -> I64 uses [] { return self.n; }
}
fn run_generic<T: Make<Out = I64>>() -> I64 uses [] {
    let x: T = T::zero();
    return x.val();
}
fn main() -> I64 uses [] {
    let c: Counter = Make::zero();
    return Make::val(c) + run_generic::<Counter>();
}
"#;
    let (code, _) = run_ok(valid_ufcs);
    assert_eq!(code, 82);
}

// ==================== 5. mir_iter：全源 × 全组合子 × 全消费者 × 聚合元素 ====================

#[test]
fn cov_05_mir_iter_all_sources_combinators_consumers_and_aggregates() {
    let src = r#"
@derive(Eq, Clone)
struct Pair {
    k: I64,
    v: I64,
}

fn is_even(x: I64) -> Bool uses [] { return x % 2 == 0; }
fn mul3(x: I64) -> I64 uses [] { return x * 3; }
fn gt10(x: I64) -> Bool uses [] { return x > 10; }
fn gt0(x: I64) -> Bool uses [] { return x > 0; }
fn add_acc(acc: I64, x: I64) -> I64 uses [] { return acc + x; }
fn pair_ok(p: Pair) -> Bool uses [] { return p.k > 1; }
fn pair_val(p: Pair) -> I64 uses [] { return p.v; }
fn fold_pair(acc: Pair, p: Pair) -> Pair uses [] {
    return Pair { k: acc.k + p.k, v: acc.v + p.v };
}
fn u64_even(x: U64) -> Bool uses [] { return x % 2_u64 == 0_u64; }
fn u64_add(x: U64) -> U64 uses [] { return x + 1_u64; }
fn is_big_i128(x: I128) -> Bool uses [] { return x > 5_i128; }

struct StepIter { cur: I64, lim: I64 }
impl Iterator for StepIter {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        if self.cur >= self.lim {
            return Option::None;
        }
        let v: I64 = self.cur;
        self.cur = self.cur + 1;
        return Option::Some(v);
    }
}

fn consume_slice(s: Slice<Pair>) -> I64 uses [] {
    let total: Pair = s.iter().filter(pair_ok).fold(Pair { k: 0, v: 0 }, fold_pair);
    let found: I64 = match s.iter().map(pair_val).find(gt10) {
        Option::Some(v) => v,
        Option::None => 0,
    };
    return total.v + found;
}

fn main() -> I64 uses [] {
    // 1) I64 / U64 有界区间 + take / skip / step_by / filter / map / chain
    let s1: I64 = (0..10).iter().skip(1).take(7).step_by(2).filter(is_even).map(mul3).sum();
    let s2: I64 = (-3..=3).iter().chain((10..=12).iter()).fold(0, add_acc);
    let u_cnt: U64 = (0_u64..=6_u64).iter().filter(u64_even).map(u64_add).count();

    // 2) RingBuf 绕回 + chain + any / all / find / next / for
    let mut rb: RingBuf<I64, 3> = RingBuf<I64, 3>::new();
    rb.push_overwrite(5);
    rb.push_overwrite(8);
    rb.push_overwrite(12);
    rb.push_overwrite(15);
    let has_gt10: Bool = rb.iter().any(gt10);
    let all_pos: Bool = rb.iter().all(gt0);
    let mut rb_sum: I64 = 0;
    for x in rb.iter().take(2) {
        if x == 12 {
            continue;
        }
        rb_sum = rb_sum + x;
    }

    // 3) 聚合 Struct Array & Slice 经 filter/map/find/fold
    let ps: Array<Pair, 3> = [
        Pair { k: 1, v: 5 },
        Pair { k: 2, v: 12 },
        Pair { k: 3, v: 20 },
    ];
    let ps_res: I64 = consume_slice(ps.as_slice());

    // 4) I128 数组迭代
    let bigs: Array<I128, 3> = [1_i128, 10_i128, 20_i128];
    let big_cnt: U64 = bigs.iter().filter(is_big_i128).count();

    // 5) 拥有型自定义 Iterator + take + chain + next + break
    let mut own: StepIter = StepIter { cur: 1, lim: 5 };
    let first: I64 = match own.next() {
        Option::Some(v) => v,
        Option::None => 0,
    };
    let mut own_acc: I64 = first;
    for x in own.chain(StepIter { cur: 10, lim: 13 }).take(4) {
        own_acc = own_acc + x;
        if x >= 10 {
            break;
        }
    }

    if has_gt10 && all_pos && u_cnt == 4_u64 && big_cnt == 2_u64 {
        return s1 + s2 + rb_sum + ps_res + own_acc;
    }
    return -1;
}
"#;
    let (code, _) = run_ok(src);
    assert!(code > 0);
}

// ==================== 6. vm / vm_jit_bridge / disasm / wal / exe_pack 全操作码与异常矩阵 ====================

#[test]
fn cov_06_vm_all_opcodes_narrow_ints_traps_disasm_and_wal() {
    // 1) 全位宽窄整数、I128、Fixed、Bps、FixedStr、RingBuf、Slice 全操作执行 + 完整反汇编
    let all_ops_src = r#"
fn test_all() -> I64 uses [] {
    let a8: I8 = (-10_i8).abs().unwrap_or(0_i8).min(20_i8).max(5_i8);
    let b8: I8 = (120_i8).saturating_add(50_i8).saturating_sub(10_i8);
    let a16: I16 = (-300_i16).abs().unwrap_or(0_i16) / 3_i16 + (10_i16 % 4_i16);
    let a32: I32 = (-50000_i32).abs().unwrap_or(0_i32) - 1000_i32;
    let u8v: U8 = (250_u8).saturating_add(30_u8).saturating_sub(5_u8);
    let u16v: U16 = (65000_u16).saturating_add(2000_u16) / 2_u16;
    let u32v: U32 = (1000_u32).min(500_u32).max(100_u32) * 2_u32;
    let u64v: U64 = (100_u64).saturating_sub(200_u64) + (25_u64 % 7_u64);
    let i128v: I128 = (-900000000000000000000_i128).abs().unwrap_or(0_i128) / 3_i128 % 1000_i128;

    let w1: I64 = I64::from(a8) + I64::from(b8) + I64::from(a16) + I64::from(a32);
    let w2: U64 = U64::from(u8v) + U64::from(u16v) + U64::from(u32v) + u64v;
    let n_ok: I8 = I8::try_from(100_i64).unwrap_or(0_i8);
    let n_none: I8 = I8::try_from(999_i64).unwrap_or(-1_i8);
    let u_none: U8 = U8::try_from(-5_i64).unwrap_or(7_u8);

    let px: Price = (10.5_px + 2.5_px - 1.0_px).abs().unwrap_or(0);
    let qty: Qty = 3.0_qty;
    let nt: Notional = px * qty;
    let ok_cmp: Bool = nt > 0 && px >= 1.0_px && px <= 100.0_px && a8 != b8 && i128v >= 0_i128;

    let raw_ascii: Array<U8, 3> = [97_u8, 98_u8, 99_u8];
    let fs: FixedStr<8> = FixedStr<8>::from_ascii(raw_ascii.as_slice()).unwrap_or(FixedStr<8>::empty());
    let fup: FixedStr<8> = fs.to_ascii_uppercase();
    let f_eq: Bool = fup.eq_str("ABC") && fs.len() == 3_u64 && fs.byte_at(1_u64) == Option::Some(98_u8) && fs.byte_at(9_u64).is_none();
    let f_too_long: Bool = FixedStr<2>::from_str("toolong").is_none();

    let mut rb: RingBuf<I64, 2> = RingBuf<I64, 2>::new();
    let p1: Bool = rb.try_push(10);
    let p2: Bool = rb.try_push(20);
    let p3: Bool = rb.try_push(30); // full -> false
    let l1: Option<I64> = rb.last();
    let g1: Option<I64> = rb.get(0_u64);
    let pop1: Option<I64> = rb.pop_front();
    rb.clear();
    let empty_pop: Bool = rb.pop_front().is_none() && rb.last().is_none() && rb.len() == 0_u64;

    let arr: Array<I64, 4> = [1, 2, 3, 4];
    let sl_ok: Bool = match arr.as_slice().slice(1_u64, 3_u64) {
        Option::Some(sl) => sl.len() == 2_u64 && sl[0_u64] == 2 && sl[1_u64] == 3,
        Option::None => false,
    };

    if ok_cmp && f_eq && f_too_long && p1 && p2 && !p3 && l1.is_some() && g1.is_some() && pop1.is_some() && empty_pop && sl_ok {
        return w1 + I64::from(n_ok) + I64::from(n_none) + I64::from(u_none) + (if w2 > 0_u64 { 1 } else { 0 });
    }
    return -1;
}

fn trap_div_zero(x: I64) -> I64 uses [] { return 10 / x; }
fn trap_overflow(x: I64) -> I64 uses [] { return x + 1; }
fn trap_oob(i: U64) -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; return a[i]; }
fn main() -> I64 uses [] { return test_all(); }
"#;
    let (jbc_bytes, _) = compile_to_jbc("all_ops.jian", all_ops_src).unwrap();
    let verified = verify_jbc_bytes("all_ops.jian", &jbc_bytes).unwrap();
    let dis = disasm_module(verified.module());
    assert!(dis.contains("test_all"));
    assert!(dis.contains("FixedStrToUpper"));

    let cfg = VmConfig {
        enable_hot_counters: true,
        track_stats: true,
        ..VmConfig::default()
    };
    let mut vm = Vm::new(verified, cfg).unwrap();
    let mut host = CaptureHost::new();
    let res = vm.run_main(&mut host).unwrap();
    assert!(res > 0);
    assert!(vm.stats.instructions_executed > 0);

    // 验证运行期精确陷阱
    assert_eq!(
        vm.call_by_name("trap_div_zero", &[VmArg::Val(HostVal::I64(0))], &mut host)
            .unwrap_err()
            .trap,
        VmTrap::DivByZero
    );
    assert_eq!(
        vm.call_by_name("trap_overflow", &[VmArg::Val(HostVal::I64(i64::MAX))], &mut host)
            .unwrap_err()
            .trap,
        VmTrap::IntOverflow
    );
    assert_eq!(
        vm.call_by_name("trap_oob", &[VmArg::Val(HostVal::U64(5))], &mut host)
            .unwrap_err()
            .trap,
        VmTrap::IndexOutOfBounds
    );

    // 2) WAL 全 HostVal 变体往返 + 全错误路径
    let all_hvs = vec![
        HostVal::Unit,
        HostVal::Bool(true),
        HostVal::I8(-1),
        HostVal::I16(-2),
        HostVal::I32(-3),
        HostVal::I64(-4),
        HostVal::I128(-5),
        HostVal::U8(6),
        HostVal::U16(7),
        HostVal::U32(8),
        HostVal::U64(9),
        HostVal::Str("wal-str".to_string()),
        HostVal::Bytes(vec![1, 2, 3]),
        HostVal::SliceBytes { elem_stride: 4, len: 1, data: vec![1, 0, 0, 0] },
        HostVal::Record(vec![HostVal::I64(1), HostVal::Bool(false)]),
        HostVal::Sum { tag: 1, fields: vec![HostVal::Str("s".to_string())] },
        HostVal::Array(vec![HostVal::U8(9), HostVal::U8(8)]),
        HostVal::FixedStr("FS".to_string()),
        HostVal::RingBuf(vec![HostVal::I16(11)]),
    ];
    let mut tmp_buf = Vec::new();
    for hv in &all_hvs {
        encode_host_val(&mut tmp_buf, hv);
    }
    let jhash = [0x11u8; 32];
    let chash = [0x22u8; 32];
    let ahash = hash_host_args(&all_hvs);
    let events = vec![
        WalEvent::SyncCall {
            seq: 0,
            effect_id: "Eff".to_string(),
            method: "sync".to_string(),
            args_sha256: ahash,
            outcome: Ok(HostVal::Record(all_hvs.clone())),
        },
        WalEvent::AsyncCallReady {
            seq: 1,
            effect_id: "Eff".to_string(),
            method: "aready".to_string(),
            args_sha256: ahash,
            outcome: Err("boom".to_string()),
        },
        WalEvent::AsyncCallPending {
            seq: 2,
            effect_id: "Eff".to_string(),
            method: "apend".to_string(),
            args_sha256: ahash,
            wait_token: 42,
        },
        WalEvent::AsyncResume {
            seq: 3,
            wait_token: 42,
            outcome: Ok(HostVal::I64(99)),
        },
    ];
    let wal_bytes = encode_wal(jhash, chash, &events).unwrap();
    let decoded = decode_wal(&wal_bytes).unwrap();
    assert_eq!(decoded.2, events);

    // WalRecorder + WalReplayer 错误与正常回放
    struct OkHost;
    impl HostHandler for OkHost {
        fn call_effect(&mut self, _: &str, _: &str, _: &[HostVal]) -> Result<HostVal, String> {
            Ok(HostVal::I64(123))
        }
    }
    let mut rec = WalRecorder::new(OkHost, jhash, chash);
    let _ = rec.call_effect("E", "m", &[HostVal::I64(1)]).unwrap();
    rec.record_async_resume(7, &Ok(HostVal::Bool(true)));
    assert_eq!(rec.events().len(), 2);
    let _ = rec.inner();
    let _ = rec.inner_mut();
    let rec_bytes = rec.finish_bytes().unwrap();

    let mut rep = WalReplayer::from_bytes(&rec_bytes, jhash, chash).unwrap();
    assert_eq!(rep.call_effect("E", "m", &[HostVal::I64(1)]).unwrap(), HostVal::I64(123));
    assert_eq!(rep.next_async_resume().unwrap(), (7, Ok(HostVal::Bool(true))));
    assert!(rep.finish().is_ok());

    // 畸形/篡改/错哈希/未消费尾事件 WAL 校验
    assert!(matches!(decode_wal(b"BAD"), Err(WalError::Truncated(_)) | Err(WalError::BadFormat(_))));
    let mut bad_magic = wal_bytes.clone();
    bad_magic[0] = b'X';
    let e_bad = decode_wal(&bad_magic).unwrap_err();
    assert_eq!(e_bad.code(), "E_WAL_BAD_FORMAT");
    assert!(!e_bad.detail().is_empty());
    assert!(!e_bad.to_diagnostic("w.jwal").code.is_empty());
    assert!(!format!("{e_bad}").is_empty());

    assert!(WalReplayer::from_bytes(&rec_bytes, [0x99; 32], chash).is_err());
    let mut rep_unfin = WalReplayer::from_bytes(&rec_bytes, jhash, chash).unwrap();
    assert!(rep_unfin.finish().is_err());
    // 重放方法名不匹配
    assert!(rep_unfin.call_effect("E", "wrong_method", &[HostVal::I64(1)]).is_err());
    assert!(rep_unfin.take_error().is_some());

    // 3) exe_pack 尾标编码、解包、截断、篡改与剥离全覆盖
    let fake_host = vec![0x7Fu8; 256];
    let mut packed = fake_host.clone();
    packed.extend_from_slice(&jbc_bytes);
    packed.extend_from_slice(&encode_trailer(&jbc_bytes));
    assert_eq!(parse_embedded_jbc_from_slice("p.exe", &packed).unwrap().unwrap(), jbc_bytes.as_slice());
    assert_eq!(strip_verified_trailer_len(&packed), fake_host.len());

    let fake_aot = vec![0xAAu8; 256];
    let mut packed_aot = fake_host.clone();
    packed_aot.extend_from_slice(&jbc_bytes);
    packed_aot.extend_from_slice(&fake_aot);
    packed_aot.extend_from_slice(&encode_aot_trailer(&jbc_bytes, &fake_aot));
    assert!(parse_embedded_payload_from_slice("pa.exe", &packed_aot).unwrap().is_some());
    assert_eq!(strip_verified_trailer_len(&packed_aot), fake_host.len());

    // 篡改载荷必拒
    let mut tampered = packed.clone();
    tampered[260] ^= 0xFF;
    assert!(parse_embedded_jbc_from_slice("t.exe", &tampered).is_err());
    let mut tampered_aot = packed_aot.clone();
    tampered_aot[260] ^= 0xFF;
    assert!(parse_embedded_payload_from_slice("ta.exe", &tampered_aot).is_err());

    // 磁盘提取往返
    let td = temp_dir("exe_pack");
    let p_path = td.join("packed.bin");
    fs::write(&p_path, &packed).unwrap();
    assert_eq!(try_extract_embedded_jbc(&p_path).unwrap().unwrap(), jbc_bytes);
    let pa_path = td.join("packed_aot.bin");
    fs::write(&pa_path, &packed_aot).unwrap();
    assert!(try_extract_embedded_payload(&pa_path).unwrap().is_some());
    let plain_path = td.join("plain.bin");
    fs::write(&plain_path, &fake_host).unwrap();
    assert!(try_extract_embedded_payload(&plain_path).unwrap().is_none());
    let _ = fs::remove_dir_all(&td);
}

// ==================== 7. const_eval / embed / std_host / exe_builder 边界矩阵 ====================

#[test]
fn cov_07_const_eval_embed_std_host_and_exe_builder() {
    // 1) const_eval 全类型常量 + 互递归 const fn + match 常量范围模式 + 错误分支
    let const_full = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
enum Mode {
    Off,
    Level(I64),
    Pair { a: I64, b: I64 },
}

@derive(Eq, Clone, Debug, Bytes, Json)
struct Cfg {
    flag: Bool,
    i8v: I8,
    u16v: U16,
    i128v: I128,
    px: Price,
    bps: Bps<0..=1000>,
    fs: FixedStr<8>,
    arr: Array<I64, 3>,
    opt: Option<I64>,
    res: Result<I64, U8>,
    m: Mode,
}

const fn is_even_c(n: I64) -> Bool uses [] {
    if n == 0 { return true; }
    return is_odd_c(n - 1);
}
const fn is_odd_c(n: I64) -> Bool uses [] {
    if n == 0 { return false; }
    return is_even_c(n - 1);
}

const MIN_V: I64 = -10;
const MAX_V: I64 = 10;
const CFG_VAL: Cfg = Cfg {
    flag: is_even_c(6),
    i8v: 7_i8,
    u16v: 500_u16,
    i128v: 123456789_i128,
    px: 2.5_px,
    bps: 100,
    fs: FixedStr<8>::from_str("CONST").unwrap_or(FixedStr<8>::empty()),
    arr: [1, 2, 3],
    opt: Option::Some(9),
    res: Result::Ok(11),
    m: Mode::Pair { a: 3, b: 4 },
};
const CFG_JSON: Str = CFG_VAL.to_json();

fn classify(x: I64) -> I64 uses [] {
    return match x {
        MIN_V..=MAX_V => 1,
        _ => 2,
    };
}

fn main() -> I64 uses [] {
    if CFG_VAL.flag && !CFG_JSON.eq("") && classify(5) == 1 && classify(99) == 2 {
        return CFG_VAL.arr[2_u64];
    }
    return 0;
}
"#;
    let (c_res, _) = run_ok(const_full);
    assert_eq!(c_res, 3);

    // const 错误分支：除零陷阱、禁止类型、const fn 含 async/uses
    assert_check_err("const fn div_c(a: I64, b: I64) -> I64 uses [] { return a / b; }\nconst BAD: I64 = div_c(10, 0);\n", "E_CONST_EVAL_TRAP");
    assert_check_err("state S { x: I64 }\nconst BAD: S = S { x: 1 };\n", "E_CONST_INVALID_TYPE");
    assert_check_err("const async fn f() -> I64 uses [] { return 1; }\n", "E_CONST_FN_ASYNC_FORBIDDEN");
    assert_check_err("const fn f() -> I64 uses [Console] { return 1; }\n", "E_CONST_FN_EFFECT_FORBIDDEN");

    // 2) embed 5 层沙盒全反例
    let ed = temp_dir("embed_cov");
    fs::create_dir_all(ed.join("sub")).unwrap();
    fs::write(ed.join("empty.bin"), b"").unwrap();
    fs::write(ed.join("bad_utf8.txt"), [0xFFu8, 0xFEu8]).unwrap();
    fs::write(ed.join("huge.bin"), vec![1u8; 70_000]).unwrap();
    let check_embed_err = |src: &str, code: &str| {
        let out = check_source_with_base_dir("e.jian", src, Some(&ed));
        assert!(
            out.diagnostics.iter().any(|d| d.code == code),
            "expected {code}, got:\n{}",
            fmt_diags(&out.diagnostics)
        );
    };
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"\"); return 0; }\n", "E_EMBED_PATH_ESCAPE");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"../escape.txt\"); return 0; }\n", "E_EMBED_PATH_ESCAPE");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"a\\\\b.txt\"); return 0; }\n", "E_EMBED_PATH_ESCAPE");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"/abs/path\"); return 0; }\n", "E_EMBED_PATH_ESCAPE");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"sub\"); return 0; }\n", "E_EMBED_FILE_NOT_FOUND");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"missing.bin\"); return 0; }\n", "E_EMBED_FILE_NOT_FOUND");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 1> = embed_bytes(\"empty.bin\"); return 0; }\n", "E_EMBED_EMPTY_FILE");
    check_embed_err("fn f() -> I64 uses [] { let _s: Str = embed_str(\"bad_utf8.txt\"); return 0; }\n", "E_EMBED_INVALID_UTF8");
    check_embed_err("fn f() -> I64 uses [] { let _b: Array<U8, 70000> = embed_bytes(\"huge.bin\"); return 0; }\n", "E_EMBED_TOO_LARGE");
    // 无 base_dir 必报 E_EMBED_NO_BASE_DIR
    assert_check_err("fn f() -> I64 uses [] { let _s: Str = embed_str(\"a.txt\"); return 0; }\n", "E_EMBED_NO_BASE_DIR");
    let _ = fs::remove_dir_all(&ed);

    // 3) std::host 全符号与导入形态覆盖（含 Clock/Log/Timer/Http/Process/HttpReq 与错误导入）
    let std_host_src = r#"
import std::host as h;
import std::host::{ Console, Clock, Log, Timer, Process, Http, HttpReq };

async fn demo_host() -> I64 uses [Console, Clock, Log, Timer, Process, Http] {
    let now: I64 = Clock.now_ms();
    let _mono: U64 = Clock.monotonic_ns();
    let _l1: Unit = Log.info("info");
    let _l2: Unit = Log.warn("warn");
    let _l3: Unit = Log.error("err");
    let tid: U64 = Timer.schedule_ms(1_u64, 10_u64);
    let _c: Bool = Timer.cancel(tid);
    let _exp: Result<U64, Str> = await Timer.next_expired();
    let srv: Result<U64, Str> = Http.bind("127.0.0.1:0");
    let _port: Result<U16, Str> = Http.local_port(0_u64);
    let req: Result<HttpReq, Str> = await Http.next_req(0_u64);
    let _resp: Result<Unit, Str> = Http.respond(0_u64, 200_u16, "ok");
    let _cl: Unit = Http.close(0_u64);
    let _proc: Result<I64, Str> = Process.spawn("echo", "hi");
    let _p: I64 = h::Console.println(format("{}", now));
    return match srv {
        Result::Ok(_) => match req {
            Result::Ok(_) => 1,
            Result::Err(_) => 2,
        },
        Result::Err(_) => 0,
    };
}
"#;
    let out_sh = check_source("std_host_all.jian", std_host_src);
    assert!(
        out_sh.diagnostics.is_empty(),
        "std_host_all expected clean check, got:\n{}",
        fmt_diags(&out_sh.diagnostics)
    );
    assert_check_err("import std::host::NoSuch;\nfn main() -> I64 uses [] { return 0; }\n", "E_IMPORT_UNKNOWN_SYMBOL");
    assert_check_err("import std::host::{ UnknownSym };\nfn main() -> I64 uses [] { return 0; }\n", "E_IMPORT_UNKNOWN_SYMBOL");

    // 4) exe_builder 正常打包与异常拒绝路径（过短字节码、覆盖宿主自身）
    let bd = temp_dir("exe_builder");
    let host_bin = bd.join("host_stub.exe");
    fs::write(&host_bin, vec![0x55u8; 512]).unwrap();
    let out_bin = bd.join("out_app.exe");
    let (simple_jbc, _) = compile_to_jbc("simple.jian", "fn main() -> I64 uses [] { return 0; }\n").unwrap();
    build_single_file_exe(&host_bin, &simple_jbc, &out_bin).expect("build_single_file_exe");
    assert!(out_bin.exists());
    // 载荷过短必拒
    assert!(build_single_file_exe(&host_bin, b"short", &bd.join("bad1.exe")).is_err());
    // 禁止原地覆盖宿主自身
    assert!(build_single_file_exe(&host_bin, &simple_jbc, &host_bin).is_err());
    // 宿主不存在必拒
    assert!(build_single_file_exe(&bd.join("no_host.exe"), &simple_jbc, &bd.join("bad2.exe")).is_err());
    let _ = fs::remove_dir_all(&bd);
}

// ==================== 8. jbc_verify 深度操作码族与 P5/P5B 数据流拒绝矩阵 ====================

#[test]
fn cov_08_jbc_verify_deep_opcode_and_phase5_matrix() {
    let base = minimal_valid_module();
    let ret_ok = enc_ri(Opcode::Const64, 0, 0, 1);
    let ret_ins = enc_rrr(Opcode::Ret, 0, 0, 0, 0);

    // 按操作码大类逐一注入非法寄存器类型 / 非法 aux / 非法只读写入 / 越界索引 / 越界跳转
    let deep_bad_cases: Vec<(&str, Vec<RegTy>, Vec<u64>)> = vec![
        // 未知操作码字节 0xFF
        ("unknown_opcode_ff", vec![RegTy::I64], vec![0xFFu64 << 56, ret_ok, ret_ins]),
        // 1. 常量与指针协变
        ("mov_ty_mismatch", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::Mov, 0, 0, 1, 0), ret_ins]),
        ("mov_i128_bad_pair", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::MovI128, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("const_bool_bad_aux", vec![RegTy::I64, RegTy::Bool], vec![enc_ri(Opcode::ConstBool, 2, 1, 0), ret_ok, ret_ins]),
        ("const_i32_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_ri(Opcode::ConstI32Sign, 0, 1, 1), ret_ok, ret_ins]),
        ("const_u32_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_ri(Opcode::ConstU32Zero, 0, 1, 1), ret_ok, ret_ins]),
        ("const_i128_oob", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_ri(Opcode::ConstI128, 0, 1, 999), ret_ok, ret_ins]),
        ("as_const_ptr_mismatch", vec![RegTy::I64, RegTy::MutPtr(1), RegTy::ConstPtr(2)], vec![enc_rrr(Opcode::AsConstPtr, 0, 2, 1, 0), ret_ok, ret_ins]),
        ("as_state_view_non_state", vec![RegTy::I64, RegTy::MutPtr(1), RegTy::StateView(1)], vec![enc_rrr(Opcode::AsStateView, 0, 2, 1, 0), ret_ok, ret_ins]),
        // 2. 64 位整数与定点算术
        ("neg_i64_bad_ty", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::NegI64, 0, 1, 1, 0), ret_ok, ret_ins]),
        ("add_u64_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::AddU64, 0, 1, 1, 1), ret_ok, ret_ins]),
        ("mul_price_qty_bad_ty", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::MulPriceQty, 0, 1, 1, 1), ret_ok, ret_ins]),
        ("fixed_from_int_bad_aux", vec![RegTy::I64], vec![enc_rrr(Opcode::FixedFromInt, 99, 0, 0, 0), ret_ok, ret_ins]),
        // 3. 窄整数 / 方法 / I128 / 扩窄转换
        ("int_bin_narrow_bad_aux", vec![RegTy::I64, RegTy::I8], vec![enc_rrr(Opcode::IntBinNarrow, 99, 1, 1, 1), ret_ok, ret_ins]),
        ("int_neg_narrow_unsigned", vec![RegTy::I64, RegTy::U8], vec![enc_rrr(Opcode::IntNegNarrow, 0, 1, 1, 0), ret_ok, ret_ins]),
        ("int_method_bad_aux", vec![RegTy::I64], vec![enc_rrr(Opcode::IntMethod, 0xFF, 0, 0, 0), ret_ok, ret_ins]),
        ("int_checked_bin_bad_dst", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::IntCheckedBin, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("int_checked_abs_bad_dst", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::IntCheckedAbs, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("i128_bin_bad_aux", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::I128Bin, 99, 1, 1, 1), ret_ok, ret_ins]),
        ("i128_neg_bad_reg", vec![RegTy::I64, RegTy::I128Lo], vec![enc_rrr(Opcode::I128Neg, 0, 1, 1, 0), ret_ok, ret_ins]),
        ("i128_cmp_bad_dst", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::I128Cmp, 0, 0, 1, 1), ret_ok, ret_ins]),
        ("i128_method_bad_aux", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::I128Method, 99, 1, 1, 1), ret_ok, ret_ins]),
        ("i128_checked_abs_bad_dst", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::I128CheckedAbs, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("int_widen_bad_pair", vec![RegTy::I64, RegTy::I32], vec![enc_rrr(Opcode::IntWiden, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("int_try_narrow_bad_dst", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::IntTryNarrow, 0, 1, 0, 0), ret_ok, ret_ins]),
        // 4. 布尔 / 比较 / 结构相等
        ("not_bool_bad_ty", vec![RegTy::I64], vec![enc_rrr(Opcode::NotBool, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("cmp_bool_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::CmpBool, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("cmp_i64_bad_aux", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::CmpI64, 99, 1, 0, 0), ret_ok, ret_ins]),
        ("cmp_u64_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::CmpU64, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("cmp_narrow_mismatch", vec![RegTy::I64, RegTy::Bool, RegTy::I8, RegTy::U8], vec![enc_rrr(Opcode::CmpNarrow, 0, 1, 2, 3), ret_ok, ret_ins]),
        ("str_eq_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::StrEq, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("slice_eq_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::SliceEq, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("opt_slice_eq_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::OptSliceEq, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("agg_eq_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::AggEq, 0, 1, 0, 0), ret_ok, ret_ins]),
        // 5. 控制流与融合跳转
        ("br_if_true_non_bool", vec![RegTy::I64], vec![enc_br(Opcode::BrIfTrue, 1, 0, 0), ret_ok, ret_ins]),
        ("br_if_false_oob_jmp", vec![RegTy::I64, RegTy::Bool], vec![enc_ri(Opcode::ConstBool, 0, 1, 0), enc_br(Opcode::BrIfFalse, 50, 1, 0), ret_ok, ret_ins]),
        ("jmp_if_eq_i64_bad_ty", vec![RegTy::I64, RegTy::Bool], vec![enc_br(Opcode::JmpIfEqI64, 1, 0, 1), ret_ok, ret_ins]),
        ("jmp_if_eq_u64_bad_ty", vec![RegTy::I64, RegTy::U64], vec![enc_br(Opcode::JmpIfEqU64, 1, 0, 1), ret_ok, ret_ins]),
        ("jump_table_oob", vec![RegTy::I64], vec![enc_ri(Opcode::JumpTable, 0, 0, 99), ret_ok, ret_ins]),
        // 6. 栈槽 / 积类型 / 只读写入拦截
        ("frame_slot_oob", vec![RegTy::I64, RegTy::MutPtr(1)], vec![enc_ri(Opcode::FrameSlotPtr, 0, 1, 99), ret_ok, ret_ins]),
        ("field_mut_through_const", vec![RegTy::I64, RegTy::ConstPtr(4), RegTy::MutPtr(1)], vec![enc_ptr_off(Opcode::FieldMutPtr, 2, 1, 0), ret_ok, ret_ins]),
        ("field_const_bad_off", vec![RegTy::I64, RegTy::ConstPtr(4), RegTy::ConstPtr(1)], vec![enc_ptr_off(Opcode::FieldConstPtr, 2, 1, 99), ret_ok, ret_ins]),
        ("load_val_bad_ty", vec![RegTy::I64, RegTy::ConstPtr(2)], vec![enc_rrr(Opcode::LoadVal, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("store_val_readonly", vec![RegTy::I64, RegTy::ConstPtr(1)], vec![enc_rrr(Opcode::StoreVal, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("zero_mem_readonly", vec![RegTy::I64, RegTy::ConstPtr(1)], vec![enc_rrr(Opcode::ZeroMem, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("copy_bytes_readonly_dst", vec![RegTy::I64, RegTy::ConstPtr(1), RegTy::ConstPtr(1)], vec![enc_rrr(Opcode::CopyBytes, 0, 1, 2, 0), ret_ok, ret_ins]),
        ("load_i64_off_oob", vec![RegTy::I64, RegTy::ConstPtr(4)], vec![enc_ptr_off(Opcode::LoadI64Off, 0, 1, 64), ret_ok, ret_ins]),
        ("store_i64_off_readonly", vec![RegTy::I64, RegTy::ConstPtr(4)], vec![enc_ptr_off(Opcode::StoreI64Off, 0, 1, 0), ret_ok, ret_ins]),
        ("store_bool_off_readonly", vec![RegTy::I64, RegTy::ConstPtr(4), RegTy::Bool], vec![enc_ptr_off(Opcode::StoreBoolOff, 2, 1, 0), ret_ok, ret_ins]),
        // 7. 和类型原子指令
        ("read_tag_non_sum", vec![RegTy::I64, RegTy::ConstPtr(1)], vec![enc_rrr(Opcode::ReadTag, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("init_variant_readonly", vec![RegTy::I64, RegTy::ConstPtr(5)], vec![enc_ri(Opcode::InitVariant, 0, 1, 0), ret_ok, ret_ins]),
        ("variant_store_readonly", vec![RegTy::I64, RegTy::ConstPtr(5)], vec![enc_ptr_var(Opcode::VariantStoreField, 0, 1, 1, 0), ret_ok, ret_ins]),
        ("variant_load_non_sum", vec![RegTy::I64, RegTy::ConstPtr(1)], vec![enc_ptr_var(Opcode::VariantLoadField, 0, 1, 0, 0), ret_ok, ret_ins]),
        // 8. 数组 / Slice / OptSlice
        ("array_as_slice_non_arr", vec![RegTy::I64, RegTy::ConstPtr(1), RegTy::Slice(8)], vec![enc_rrr(Opcode::ArrayAsSlice, 0, 2, 1, 0), ret_ok, ret_ins]),
        ("elem_mut_readonly", vec![RegTy::I64, RegTy::ConstPtr(7), RegTy::U64, RegTy::MutPtr(8)], vec![enc_rrr(Opcode::ElemMutPtr, 0, 3, 1, 2), ret_ok, ret_ins]),
        ("elem_const_bad_idx", vec![RegTy::I64, RegTy::ConstPtr(7), RegTy::ConstPtr(8)], vec![enc_rrr(Opcode::ElemConstPtr, 0, 2, 1, 0), ret_ok, ret_ins]),
        ("slice_len_non_slice", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::SliceLen, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("slice_sub_bad_dst", vec![RegTy::I64, RegTy::Slice(8), RegTy::U64], vec![enc_rrr(Opcode::SliceSub, 0, 0, 1, 2), ret_ok, ret_ins]),
        ("opt_slice_none_bad_dst", vec![RegTy::I64], vec![enc_rrr(Opcode::OptSliceNone, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("opt_slice_some_bad_src", vec![RegTy::I64, RegTy::OptSlice(8)], vec![enc_rrr(Opcode::OptSliceSome, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("opt_slice_is_some_bad_dst", vec![RegTy::I64, RegTy::OptSlice(8)], vec![enc_rrr(Opcode::OptSliceIsSome, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("opt_slice_unwrap_bad_dst", vec![RegTy::I64, RegTy::OptSlice(8)], vec![enc_rrr(Opcode::OptSliceUnwrap, 0, 0, 1, 0), ret_ok, ret_ins]),
        // 9. 不透明容器 FixedStr / RingBuf
        ("fixed_str_from_bad_dst", vec![RegTy::I64, RegTy::Str], vec![enc_rrr(Opcode::FixedStrFromStr, 0, 0, 1, 0), ret_ok, ret_ins]),
        ("fixed_str_len_bad_src", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::FixedStrLen, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("fixed_str_byte_at_bad_src", vec![RegTy::I64, RegTy::U64, RegTy::MutPtr(5)], vec![enc_rrr(Opcode::FixedStrByteAt, 0, 2, 0, 1), ret_ok, ret_ins]),
        ("fixed_str_to_upper_bad", vec![RegTy::I64], vec![enc_rrr(Opcode::FixedStrToUpper, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("fixed_str_eq_str_bad", vec![RegTy::I64, RegTy::Bool, RegTy::Str], vec![enc_rrr(Opcode::FixedStrEqStr, 0, 1, 0, 2), ret_ok, ret_ins]),
        ("ring_buf_len_bad", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::RingBufLen, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_get_bad", vec![RegTy::I64, RegTy::U64], vec![enc_rrr(Opcode::RingBufGet, 0, 0, 0, 1), ret_ok, ret_ins]),
        ("ring_buf_last_bad", vec![RegTy::I64], vec![enc_rrr(Opcode::RingBufLast, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_push_ow_bad", vec![RegTy::I64], vec![enc_rrr(Opcode::RingBufPushOverwrite, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_try_push_bad", vec![RegTy::I64, RegTy::Bool], vec![enc_rrr(Opcode::RingBufTryPush, 0, 1, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_pop_front_bad", vec![RegTy::I64], vec![enc_rrr(Opcode::RingBufPopFront, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_clear_bad", vec![RegTy::I64], vec![enc_rrr(Opcode::RingBufClear, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("ring_buf_elem_ptr_bad", vec![RegTy::I64, RegTy::U64, RegTy::ConstPtr(1)], vec![enc_rrr(Opcode::RingBufElemConstPtr, 0, 2, 0, 1), ret_ok, ret_ins]),
        // 10. 效应 / 协程 / 返回 / 断言 / 处理器平衡
        ("effect_call_oob", vec![RegTy::I64], vec![enc_call(Opcode::EffectCall, 0, 0, 99), ret_ok, ret_ins]),
        ("await_effect_in_sync", vec![RegTy::I64], vec![enc_call(Opcode::AwaitEffect, 0, 0, 0), ret_ok, ret_ins]),
        ("await_call_in_sync", vec![RegTy::I64], vec![enc_call(Opcode::AwaitCall, 0, 0, 0), ret_ok, ret_ins]),
        ("push_handler_oob", vec![RegTy::I64], vec![enc_call(Opcode::PushHandler, 0, 0, 99), ret_ok, ret_ins]),
        ("ret_void_in_i64_fn", vec![RegTy::I64], vec![enc_rrr(Opcode::RetVoid, 0, 0, 0, 0)]),
        ("ret_i128_in_i64_fn", vec![RegTy::I64, RegTy::I128Lo, RegTy::I128Hi], vec![enc_rrr(Opcode::RetI128, 0, 1, 0, 0)]),
        ("assert_true_non_bool", vec![RegTy::I64], vec![enc_rrr(Opcode::AssertTrue, 0, 0, 0, 0), ret_ok, ret_ins]),
        ("trap_bad_kind", vec![RegTy::I64], vec![enc_ri(Opcode::Trap, 99, 0, 0)]),
    ];

    for (label, rts, code) in deep_bad_cases {
        let mut m = base.clone();
        m.functions[0].reg_types = rts;
        m.functions[0].code = code;
        assert!(
            verify_module(label, m).is_err(),
            "jbc_verify must reject malformed case '{label}'"
        );
    }

    // P5B 控制流汇合点未初始化句柄寄存器拦截：仅 true 分支初始化 r1(Str)，汇合后直接读取必拒
    let mut m_uninit_join = base.clone();
    m_uninit_join.functions[0].reg_types = vec![RegTy::I64, RegTy::Str, RegTy::Bool];
    m_uninit_join.functions[0].code = vec![
        enc_ri(Opcode::ConstBool, 0, 2, 0),
        enc_br(Opcode::BrIfTrue, 1, 2, 0),
        enc_ri(Opcode::ConstStr, 0, 1, 1),
        enc_rrr(Opcode::StrConcat, 0, 1, 1, 1),
        ret_ok,
        ret_ins,
    ];
    assert!(verify_module("uninit_str_on_join", m_uninit_join).is_err());

    // P5B 处理器栈失衡拦截：PushHandler 后未 PopHandler 直接 Ret 必拒
    let mut m_unbal = base.clone();
    m_unbal.functions.push(JbcFunc {
        name: "h_ping".to_string(),
        file: "m.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 1,
        has_sret: false,
        sret_layout_id: 0,
        ret_reg_ty: RegTy::I64,
        frame_mem_bytes: 0,
        frame_slots: vec![],
        reg_types: vec![RegTy::I64],
        required_effects: vec![],
        reads_states: vec![],
        code: vec![enc_rrr(Opcode::Ret, 0, 0, 0, 0)],
        line_table: vec![],
    });
    m_unbal.effect_handlers.push(EffectHandlerDesc {
        eff_id: 0,
        capture_reg_tys: vec![],
        method_fn_ids: vec![1],
    });
    m_unbal.functions[0].code = vec![
        enc_call(Opcode::PushHandler, 0, 0, 0),
        ret_ok,
        ret_ins,
    ];
    assert!(verify_module("unbalanced_push_handler", m_unbal).is_err());
}

// ==================== 9. checker_trait 剩余诊断与 Vm::call_raw / jit_bridge 守卫 ====================

#[test]
fn cov_09_checker_trait_remaining_diagnostics_and_raw_arg_validation() {
    // 1) trait 声明重复 reads / 重复 uses / 未知 effect
    assert_check_err(
        "state S { x: I64 }\ntrait T { fn f(self) -> I64 reads [S, S] uses []; }\n",
        "E_DUP_READS_STATE",
    );
    assert_check_err(
        "trait T { fn f(self) -> I64 uses [NoSuchEff]; }\n",
        "E_UNKNOWN_EFFECT",
    );
    assert_check_err(
        "trait T { fn f(self) -> I64 uses [Console, Console]; }\n",
        "E_DUP_USES_EFFECT",
    );

    // 2) impl 效应上限 / reads 上限超集 + 状态机禁止 mut self / 保留方法名 step / 返回含状态机
    assert_check_err(
        "state S { x: I64 }\ntrait T { fn f(self) -> I64 uses []; }\nstruct A { x: I64 }\nimpl T for A { fn f(self) -> I64 reads [S] uses [] { return 0; } }\n",
        "E_TRAIT_READS_SUPERSET",
    );
    assert_check_err(
        "trait T { fn f(self) -> I64 uses []; }\nstruct A { x: I64 }\nimpl T for A { fn f(self) -> I64 uses [Console] { let _r: I64 = Console.println(\"x\"); return 0; } }\n",
        "E_TRAIT_EFFECT_SUPERSET",
    );
    let sm_decl = "state machine Sm { initial state A { v: I64 } terminal state B { v: I64 } event Go {} on A + Go -> B { v: state.v } }\n";
    assert_check_err(
        &format!("{sm_decl}trait T {{ fn mutate(mut self) -> I64 uses []; }}\nimpl T for Sm {{ fn mutate(mut self) -> I64 uses [] {{ return 0; }} }}\n"),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );
    assert_check_err(
        &format!("{sm_decl}trait T {{ fn step(self) -> I64 uses []; }}\nimpl T for Sm {{ fn step(self) -> I64 uses [] {{ return 0; }} }}\n"),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );
    assert_check_err(
        &format!("{sm_decl}trait T {{ fn mk(self) -> Option<Sm> uses []; }}\nimpl T for Sm {{ fn mk(self) -> Option<Sm> uses [] {{ return Option::None; }} }}\n"),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );

    // 3) hotfix 模块内对状态块 impl 非只读方法必拒；impl 方法重复参数名必拒；未知 effect 必拒
    assert_check_err(
        "hotfix module;\nstate S { x: I64 }\ntrait T { fn init() -> I64 uses []; }\nimpl T for S { fn init() -> I64 uses [] { return 0; } }\n",
        "E_HOTFIX_STATEFUL",
    );
    assert_check_err(
        "trait T { fn f(self, a: I64, b: I64) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self, a: I64, a: I64) -> I64 uses [] { return a; } }\n",
        "E_DUP_PARAM",
    );
    assert_check_err(
        "trait T { fn f(self) -> I64 uses []; }\nstruct S { x: I64 }\nimpl T for S { fn f(self) -> I64 uses [MissingEff] { return 0; } }\n",
        "E_UNKNOWN_EFFECT",
    );

    // 4) @derive 剩余边界：空枚举禁 Bytes / Json；含精化内部类型禁 Bytes；含状态块禁 Clone/Bytes/Json
    assert_check_err("@derive(Bytes)\nenum EmptyE {}\n", "E_DERIVE_UNSUPPORTED_TARGET");
    assert_check_err("@derive(Json)\nenum EmptyE {}\n", "E_DERIVE_UNSUPPORTED_TARGET");
    assert_check_err("@derive(Bytes)\nstruct RefArr { xs: Array<I64<1..=5>, 2> }\n", "E_DERIVE_BYTES_UNSUPPORTED_FIELD");

    // 5) 迭代器与泛型其余诊断：混合类型范围表达式、fold 回调签名不匹配
    assert_check_err(
        "fn main() -> I64 uses [] { let a: I64 = 0; let b: U64 = 5_u64; let _c: U64 = (a..b).iter().count(); return 0; }\n",
        "E_TYPE_MISMATCH",
    );
    assert_check_err(
        "fn bad_fold(acc: Bool, v: I64) -> Bool uses [] { return acc && v > 0; }\nfn main() -> I64 uses [] { let a: Array<I64, 2> = [1, 2]; let _x: I64 = a.iter().fold(true, bad_fold); return 0; }\n",
        "E_TYPE_MISMATCH",
    );

    // 6) Vm::call_by_name_raw 覆盖 vm_jit_bridge::validate_raw_arg 全分支（正常 + 各类非法脏高位/越界句柄）
    let raw_src = r#"
state ColdBox {
    pub v: I64,
}
fn f_bool(b: Bool) -> I64 uses [] { return if b { 1 } else { 0 }; }
fn f_i8(x: I8) -> I64 uses [] { return I64::from(x); }
fn f_i16(x: I16) -> I64 uses [] { return I64::from(x); }
fn f_i32(x: I32) -> I64 uses [] { return I64::from(x); }
fn f_u8(x: U8) -> I64 uses [] { return I64::from(x); }
fn f_u16(x: U16) -> I64 uses [] { return I64::from(x); }
fn f_u32(x: U32) -> I64 uses [] { return I64::from(x); }
fn f_str(s: Str) -> I64 uses [] { return if s.eq("") { 0 } else { 1 }; }
fn f_view(v: StateView<ColdBox>) -> I64 reads [ColdBox] uses [] { return v.v; }
fn main() -> I64 uses [] { return 0; }
"#;
    let (raw_jbc, _) = compile_to_jbc("raw_guard.jian", raw_src).unwrap();
    let verified = verify_jbc_bytes("raw_guard.jian", &raw_jbc).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();

    // 合法规范值通过
    assert!(vm.call_by_name_raw("f_bool", &[1], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_i8", &[(-5i8 as i64) as u64], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_i16", &[(-300i16 as i64) as u64], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_i32", &[(-70000i32 as i64) as u64], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_u8", &[255], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_u16", &[65535], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_u32", &[u32::MAX as u64], &mut host).is_ok());
    assert!(vm.call_by_name_raw("f_str", &[0], &mut host).is_ok());

    // 非法脏高位 / 越界句柄 / 非法 StateView 裸指针必被拦截
    assert!(matches!(vm.call_by_name_raw("f_bool", &[2], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_i8", &[0x00FF], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_i16", &[0x0000_FFFF], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_i32", &[0x0000_0000_FFFF_FFFF], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_u8", &[256], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_u16", &[65536], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_u32", &[1u64 << 32], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_str", &[999_999], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_view", &[0xDEAD_BEEF_CAFE_BABE], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("f_bool", &[], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
    assert!(matches!(vm.call_by_name_raw("no_such_fn", &[], &mut host).unwrap_err().trap, VmTrap::HostError(_)));
}
