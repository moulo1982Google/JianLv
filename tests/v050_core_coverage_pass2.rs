//! `v0.5.0` 核心模块覆盖率加固套件（Pass 2）：
//! 面向 `AGENTS.md` §6 `>= 85%` 核心模块发版红线，定向覆盖 Step 4 与前置关键短板：
//! 1. `checker.rs`：`std::hot` 五大容器全量固有方法与静态构造器的参数数量、类型不匹配、未知方法、
//!    非法类型参数、尾随 Turbofish、缺少类型标注与递归容器嵌套禁用/不可哈希键诊断矩阵；
//! 2. `mir_iter.rs` / `mir.rs` / `vm.rs` / `vm_jit_bridge.rs` / `lower.rs`：`List<T>.iter()` 全 6 组合子
//!    + 8 终端消费者（含 `MoveCloneable` 元素）及 `Unit` / `I128` 零槽/双槽托管容器双档对拍；
//! 3. `hot_heap.rs` / `vm_coro.rs`：`async fn` 挂起协程在 `IncrementalGc` 模式下跨越 `await`
//!    持有 `Struct`/`Array`/`RingBuf`(回绕)/`Option`/`Result`/`Enum` 嵌套 `HotHandle` 的完整扫根、
//!    `HotCloneAgg` 深拷贝、`HotEq` 结构判等与全类型 `Debug`/`HotKey` 格式化；
//! 4. `mir.rs` / `layout_build.rs`：多包工程 `compile_hotfix_project_to_jbc` 静态 BFS 闭包拉取跨包
//!    `Normal` 助函数、`ImplMethod`、`MonoFn`、`OwnedIterNext` 与 `embed_*` 资产（`__hotfix_priv$`）并双档运行；
//! 5. `jbc_verify.rs` / `vm_jit_bridge.rs`：`.jbc` v0.4 剩余 `Hot*` 操作码全分支校验负例矩阵、
//!    `HotHeapOom` 运行时配额陷阱与 `Json` 64 层深度拒绝；
//! 6. `embed.rs`：5 层路径沙盒、空文件/超限/非法 UTF-8 拦截、词法扫描与基目录推导完整边界。

use jian::diag::{Diagnostic, Severity, Span};
use jian::embed::{
    infer_single_file_base_dir, resolve_and_read_embed, scan_embed_literals,
    validate_embed_rel_path, MAX_EMBED_BYTES, MAX_EMBED_MODULE_TOTAL,
};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, HotJsonOp, HotListOp, HotMapOp, HotNewKind,
    HotSetOp, JbcFunc, JbcModule, Opcode, RegTy, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
#[cfg(feature = "jit")]
use jian::jit_hook::ExecutionTier;
use jian::layout::{compute_cold_table_hash, layout_flags, LayoutKind, TypeLayout};
use jian::pkg::ResolveOptions;
use jian::vm::{
    AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep, HostHandler, HostVal, Vm, VmArg,
    VmConfig, VmTrap,
};
use jian::{check_source, compile_hotfix_project_to_jbc, compile_to_jbc};
use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::hot_heap::HotHeapMode;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "jit")]
use jian_jit::CraneliftJitEngine;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir {
    path: PathBuf,
}

impl TmpDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "jian_v050_p2_{}_{}_{}",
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

fn run_dual_tier_main(src: &str, cfg: VmConfig) -> (i64, String) {
    let ver = compile_verified("v050_p2_dual.jian", src);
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

fn assert_check_err(label: &str, src: &str, expected_code: &str) {
    let out = check_source("neg_v050_p2.jian", src);
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "{label}: expected diagnostic '{expected_code}', got:\n{}",
        fmt_diags(&out.diagnostics)
    );
}

// ============================================================================
// 1. `checker.rs`：`std::hot` 全量方法与静态构造器诊断矩阵
// ============================================================================

#[test]
fn v050_pass2_01_std_hot_checker_methods_and_ctors_diagnostic_matrix() {
    let hdr = "hotfix module;\nimport std::hot::{ StrBuf, List, Map, Set, Json };\n";

    // A. 方法参数数量错误（E_ARG_COUNT）覆盖 5 大容器全部固有方法
    let arity_body = r#"
fn bad_arity() -> Unit uses [] {
    let mut sb: StrBuf = StrBuf::new();
    let _a0: U64 = sb.len(1_u64);
    let _a1: Bool = sb.is_empty(1_u64);
    sb.push_str();
    sb.push_byte();
    sb.clear(1_u64);
    let _a2: Str = sb.as_str(1_u64);

    let mut xs: List<I64> = List::new();
    let _b0: U64 = xs.len(1_u64);
    let _b1: Bool = xs.is_empty(1_u64);
    xs.push();
    let _b2: Option<I64> = xs.pop(1_u64);
    let _b3: Option<I64> = xs.get();
    let _b4: Bool = xs.set(0_u64);
    xs.clear(1_u64);
    let _b5: U64 = xs.iter(1_u64).count();

    let mut m: Map<I64, I64> = Map::new();
    let _c0: U64 = m.len(1_u64);
    let _c1: Bool = m.is_empty(1_u64);
    let _c2: Option<I64> = m.insert(1);
    let _c3: Option<I64> = m.get();
    let _c4: Option<I64> = m.remove();
    let _c5: Bool = m.contains_key();
    m.clear(1_u64);
    let _c6: List<I64> = m.keys(1_u64);

    let mut s: Set<I64> = Set::new();
    let _d0: U64 = s.len(1_u64);
    let _d1: Bool = s.is_empty(1_u64);
    let _d2: Bool = s.insert();
    let _d3: Bool = s.contains();
    let _d4: Bool = s.remove();
    s.clear(1_u64);
    let _d5: List<I64> = s.to_list(1_u64);

    let mut j: Json = Json::object();
    let _e0: Str = j.stringify(1_u64);
    let _e1: Bool = j.is_null(1_u64);
    let _e2: Option<Bool> = j.as_bool(1_u64);
    let _e3: Option<I64> = j.as_i64(1_u64);
    let _e4: Option<Str> = j.as_decimal_str(1_u64);
    let _e5: Option<Str> = j.as_str(1_u64);
    let _e6: U64 = j.len(1_u64);
    let _e7: Option<Json> = j.get_index();
    let _e8: Option<Json> = j.get_field();
    let _e9: Bool = j.push();
    let _e10: Bool = j.set_field("k");
    let _e11: Bool = j.remove_field();
    let _e12: List<Str> = j.keys(1_u64);
    return ();
}
"#;
    let out_arity = check_source("arity.jian", &format!("{hdr}{arity_body}"));
    let arity_cnt = out_arity
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_ARG_COUNT")
        .count();
    assert!(
        arity_cnt >= 35,
        "expected >= 35 E_ARG_COUNT diagnostics, got {arity_cnt}:\n{}",
        fmt_diags(&out_arity.diagnostics)
    );

    // B. 方法实参类型错误（E_TYPE_MISMATCH）与未知方法（E_UNKNOWN_METHOD）
    let type_mismatch_body = r#"
fn bad_types() -> Unit uses [] {
    let mut sb: StrBuf = StrBuf::new();
    sb.push_str(123);
    sb.push_byte("x");
    sb.nope_sb();

    let mut xs: List<I64> = List::new();
    xs.push("bad");
    let _g: Option<I64> = xs.get("bad");
    let _st: Bool = xs.set("bad", "bad");
    xs.nope_list();

    let mut m: Map<I64, I64> = Map::new();
    let _mi: Option<I64> = m.insert("bad", "bad");
    let _mg: Option<I64> = m.get("bad");
    let _mr: Option<I64> = m.remove("bad");
    let _mc: Bool = m.contains_key("bad");
    m.nope_map();

    let mut s: Set<I64> = Set::new();
    let _si: Bool = s.insert("bad");
    let _sc: Bool = s.contains("bad");
    let _sr: Bool = s.remove("bad");
    s.nope_set();

    let mut j: Json = Json::array();
    let _ji: Option<Json> = j.get_index("bad");
    let _jf: Option<Json> = j.get_field(1);
    let _jp: Bool = j.push(1);
    let _js: Bool = j.set_field(1, 2);
    let _jr: Bool = j.remove_field(1);
    j.nope_json();
    return ();
}
"#;
    let out_tm = check_source("tm.jian", &format!("{hdr}{type_mismatch_body}"));
    let tm_cnt = out_tm
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_TYPE_MISMATCH")
        .count();
    let unk_cnt = out_tm
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_UNKNOWN_METHOD")
        .count();
    assert!(
        tm_cnt >= 16,
        "expected >= 16 E_TYPE_MISMATCH, got {tm_cnt}:\n{}",
        fmt_diags(&out_tm.diagnostics)
    );
    assert!(
        unk_cnt >= 5,
        "expected >= 5 E_UNKNOWN_METHOD, got {unk_cnt}:\n{}",
        fmt_diags(&out_tm.diagnostics)
    );

    // C. 静态构造器：参数数量/类型错误、多余类型参数、尾随 Turbofish、未知构造器与缺少类型标注
    let ctor_cases: &[(&str, &str, &str)] = &[
        (
            "strbuf_new_arity",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::new(1); return (); }",
            "E_ARG_COUNT",
        ),
        (
            "strbuf_with_cap_arity",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::with_cap(); return (); }",
            "E_ARG_COUNT",
        ),
        (
            "strbuf_with_cap_ty",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::with_cap(\"x\"); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "strbuf_from_str_ty",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::from_str(1); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "strbuf_bad_type_args",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::<I64>::new(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "strbuf_unknown_ctor",
            "fn f() -> Unit uses [] { let _: StrBuf = StrBuf::ghost(); return (); }",
            "E_UNKNOWN_METHOD",
        ),
        (
            "list_trailing_turbofish",
            "fn f() -> Unit uses [] { let _: List<I64> = List::new::<I64>(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "list_bad_type_args",
            "fn f() -> Unit uses [] { let _: List<I64> = List::<I64, I64>::new(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "list_unknown_ctor",
            "fn f() -> Unit uses [] { let _: List<I64> = List::<I64>::ghost(); return (); }",
            "E_UNKNOWN_METHOD",
        ),
        (
            "list_needs_annotation",
            "fn f() -> U64 uses [] { return List::new().len(); }",
            "E_TYPE_ANNOTATION_NEEDED",
        ),
        (
            "list_with_cap_ty",
            "fn f() -> Unit uses [] { let _: List<I64> = List::<I64>::with_cap(\"x\"); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "map_bad_type_args",
            "fn f() -> Unit uses [] { let _: Map<I64, I64> = Map::<I64>::new(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "map_unknown_ctor",
            "fn f() -> Unit uses [] { let _: Map<I64, I64> = Map::<I64, I64>::ghost(); return (); }",
            "E_UNKNOWN_METHOD",
        ),
        (
            "map_needs_annotation",
            "fn f() -> U64 uses [] { return Map::new().len(); }",
            "E_TYPE_ANNOTATION_NEEDED",
        ),
        (
            "set_bad_type_args",
            "fn f() -> Unit uses [] { let _: Set<I64> = Set::<I64, I64>::new(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "set_unknown_ctor",
            "fn f() -> Unit uses [] { let _: Set<I64> = Set::<I64>::ghost(); return (); }",
            "E_UNKNOWN_METHOD",
        ),
        (
            "set_needs_annotation",
            "fn f() -> U64 uses [] { return Set::new().len(); }",
            "E_TYPE_ANNOTATION_NEEDED",
        ),
        (
            "json_bad_type_args",
            "fn f() -> Unit uses [] { let _: Json = Json::<I64>::null(); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "json_unknown_ctor",
            "fn f() -> Unit uses [] { let _: Json = Json::ghost(); return (); }",
            "E_UNKNOWN_METHOD",
        ),
        (
            "json_bool_ty",
            "fn f() -> Unit uses [] { let _: Json = Json::bool(1); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "json_int_ty",
            "fn f() -> Unit uses [] { let _: Json = Json::int(\"a\"); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "json_str_ty",
            "fn f() -> Unit uses [] { let _: Json = Json::str(1); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "json_parse_ty",
            "fn f() -> Unit uses [] { let _: Result<Json, Str> = Json::parse(1); return (); }",
            "E_TYPE_MISMATCH",
        ),
        (
            "json_decimal_str_arity",
            "fn f() -> Unit uses [] { let _: Result<Json, Str> = Json::decimal_str(); return (); }",
            "E_ARG_COUNT",
        ),
    ];
    for (label, body, exp) in ctor_cases {
        assert_check_err(label, &format!("{hdr}{body}"), exp);
    }

    // D. 递归嵌套禁用容器元素与不可哈希键（Option / Result / Array / RingBuf 内嵌）
    assert_check_err(
        "nested_option_list_slice",
        &format!(
            "{hdr}fn f(x: Option<List<Slice<I64>>>) -> Unit uses [] {{ let _: Option<List<Slice<I64>>> = x; return (); }}"
        ),
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    assert_check_err(
        "nested_result_map_unhashable_key",
        &format!(
            "{hdr}fn f(x: Result<Map<List<I64>, I64>, I64>) -> Unit uses [] {{ let _: Result<Map<List<I64>, I64>, I64> = x; return (); }}"
        ),
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        "nested_array_map_forbidden_val",
        &format!(
            "{hdr}fn f(x: Array<Map<I64, Slice<I64>>, 2>) -> Unit uses [] {{ let _: Array<Map<I64, Slice<I64>>, 2> = x; return (); }}"
        ),
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    assert_check_err(
        "nested_ringbuf_set_unhashable",
        &format!(
            "{hdr}fn f(x: RingBuf<Set<StrBuf>, 2>) -> Unit uses [] {{ let _: RingBuf<Set<StrBuf>, 2> = x; return (); }}"
        ),
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        "nested_set_forbidden_slice",
        &format!(
            "{hdr}fn f(x: Set<Slice<I64>>) -> Unit uses [] {{ let _: Set<Slice<I64>> = x; return (); }}"
        ),
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
}

// ============================================================================
// 2. `List<T>.iter()` 全套管道 + `Unit` / `I128` 托管容器双档（Tier-0 / Tier-1）对拍
// ============================================================================

#[test]
fn v050_pass2_02_hot_list_iter_full_pipeline_and_unit_i128_containers() {
    let src = r#"hotfix module;
import std::host::{ Console };
import std::hot::{ StrBuf, List, Map, Set };

fn is_even(x: I64) -> Bool uses [] {
    return (x % 2) == 0;
}

fn triple(x: I64) -> I64 uses [] {
    return x * 3;
}

fn gt_ten(x: I64) -> Bool uses [] {
    return x > 10;
}

fn add_i64(acc: I64, x: I64) -> I64 uses [] {
    return acc + x;
}

fn sb_non_empty(s: StrBuf) -> Bool uses [] {
    let ok: Bool = !s.is_empty();
    return ok;
}

fn sb_len_i64(s: StrBuf) -> I64 uses [] {
    let n: U64 = s.len();
    return match I64::try_from(n) {
        Option::Some(v) => v,
        Option::None => 0,
    };
}

fn main() -> I64 uses [Console] {
    // 1. List<I64>.iter() 覆盖 take/skip/step_by/filter/map/chain 与 count/sum/any/all/find/fold/for
    let mut a: List<I64> = List::with_cap(8_u64);
    for i in 1..=8 {
        a.push(i);
    }
    let mut b: List<I64> = List::new();
    b.push(10);
    b.push(12);

    let s_chain: I64 = a.iter().skip(1_u64).take(6_u64).step_by(2_u64).filter(is_even).map(triple).chain(b.iter()).sum();
    // skip(1): 2,3,4,5,6,7,8 -> take(6): 2,3,4,5,6,7 -> step_by(2): 2,4,6 -> filter(even): 2,4,6 -> *3: 6,12,18 -> chain 10,12 => 58
    let cnt: U64 = a.iter().filter(is_even).count(); // 4
    let has_big: Bool = a.iter().map(triple).any(gt_ten); // true
    let all_gt: Bool = b.iter().all(gt_ten); // false (10 is not > 10)
    let found: I64 = match a.iter().map(triple).find(gt_ten) {
        Option::Some(v) => v,
        Option::None => -1,
    }; // 12
    let folded: I64 = a.iter().take(4_u64).fold(100, add_i64); // 110
    let mut loop_sum: I64 = 0;
    for x in a {
        loop_sum = loop_sum + x;
    } // 36

    // 2. MoveCloneable 元素 List<StrBuf>.iter() + for 消费克隆
    let mut sbs: List<StrBuf> = List::new();
    sbs.push(StrBuf::from_str("ab"));
    sbs.push(StrBuf::new());
    sbs.push(StrBuf::from_str("cde"));
    sbs.push(StrBuf::from_str("f"));
    let sb_total_len: I64 = sbs.iter().filter(sb_non_empty).map(sb_len_i64).fold(0, add_i64); // 2 + 3 + 1 = 6
    let mut sb_for_cnt: I64 = 0;
    for item in sbs {
        if !item.is_empty() {
            sb_for_cnt = sb_for_cnt + 1;
        }
    } // 3

    // 3. List<Unit>（0 寄存器槽）与 Map<I64, Unit>
    let mut ul: List<Unit> = List::new();
    ul.push(());
    ul.push(());
    let u_set_ok: Bool = ul.set(1_u64, ());
    let u_set_oob: Bool = ul.set(9_u64, ());
    let u_get_ok: Bool = match ul.get(0_u64) {
        Option::Some(_) => true,
        Option::None => false,
    };
    let ul2: List<Unit> = ul.clone();
    let u_eq: Bool = ul == ul2;
    let u_pop_ok: Bool = match ul.pop() {
        Option::Some(_) => true,
        Option::None => false,
    };
    let mut mu: Map<I64, Unit> = Map::new();
    let _p0: Option<Unit> = mu.insert(7, ());
    let _p1: Option<Unit> = mu.insert(7, ());
    let mu_has: Bool = mu.contains_key(7);
    let mu_got: Bool = match mu.get(7) {
        Option::Some(_) => true,
        Option::None => false,
    };
    let mu_rm: Bool = match mu.remove(7) {
        Option::Some(_) => true,
        Option::None => false,
    };

    // 4. I128 双寄存器槽 List<I128> / Map<I128, I128> / Set<I128>
    let big1: I128 = 1000000000000000000000_i128;
    let big2: I128 = -2000000000000000000000_i128;
    let mut il: List<I128> = List::new();
    il.push(big1);
    il.push(big2);
    let _iset: Bool = il.set(0_u64, big1 + 1_i128);
    let il_c: List<I128> = il.clone();
    let il_eq: Bool = il == il_c;
    let il_got: I128 = match il.get(0_u64) {
        Option::Some(v) => v,
        Option::None => 0_i128,
    };
    let il_pop: I128 = match il.pop() {
        Option::Some(v) => v,
        Option::None => 0_i128,
    };

    let mut im: Map<I128, I128> = Map::new();
    let _im0: Option<I128> = im.insert(big1, big2);
    let im_has: Bool = im.contains_key(big1);
    let im_v: I128 = match im.get(big1) {
        Option::Some(v) => v,
        Option::None => 0_i128,
    };
    let im_keys: List<I128> = im.keys();
    let im_rm: I128 = match im.remove(big1) {
        Option::Some(v) => v,
        Option::None => 0_i128,
    };

    let mut iset_box: Set<I128> = Set::new();
    let s1: Bool = iset_box.insert(big1);
    let s2: Bool = iset_box.insert(big2);
    let s3: Bool = iset_box.contains(big2);
    let slist: List<I128> = iset_box.to_list();
    let s4: Bool = iset_box.remove(big1);

    Console.println(format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        ul2,
        il_c,
        im_keys,
        slist,
        s_chain,
        cnt,
        has_big,
        all_gt,
        found,
        folded,
        loop_sum,
        sb_total_len,
        sb_for_cnt,
        u_set_ok && !u_set_oob && u_get_ok && u_eq && u_pop_ok && mu_has && mu_got && mu_rm,
        il_eq && il_got == (big1 + 1_i128) && il_pop == big2 && im_has && im_v == big2 && im_rm == big2 && s1 && s2 && s3 && s4
    ));
    return s_chain + found + folded + loop_sum + sb_total_len + sb_for_cnt;
}
"#;
    let (code, stdout) = run_dual_tier_main(src, VmConfig::default());
    // 58 + 12 + 110 + 36 + 6 + 3 = 225
    assert_eq!(code, 225, "stdout={stdout}");
    assert!(stdout.contains("List([(), ()])"), "stdout={stdout}");
    assert!(
        stdout.contains("|58|4|true|false|12|110|36|6|3|true|true"),
        "stdout={stdout}"
    );
}

// ============================================================================
// 3. `hot_heap.rs` & `vm_coro.rs`：异步协程挂起 + 增量 GC 扫根 + 嵌套 `HotCloneAgg`/`HotEq`/`Debug`
// ============================================================================

struct QueueAsyncHost {
    capture: CaptureHost,
    script: VecDeque<AsyncEffectOutcome>,
}

impl QueueAsyncHost {
    fn new(items: Vec<AsyncEffectOutcome>) -> Self {
        Self {
            capture: CaptureHost::new(),
            script: items.into(),
        }
    }
}

impl HostHandler for QueueAsyncHost {
    fn call_effect(&mut self, eff: &str, method: &str, args: &[HostVal]) -> Result<HostVal, String> {
        self.capture.call_effect(eff, method, args)
    }
}

impl AsyncHost for QueueAsyncHost {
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

#[test]
fn v050_pass2_03_async_coro_incremental_gc_root_scan_and_clone_agg() {
    let src = r#"hotfix module;
import std::host::{ Console };
import std::hot::{ StrBuf, List, Map, Set, Json };

unit Whole = Fixed<scale = 0> suffix wh;

effect YieldGate {
    async fn wait_token(id: I64) -> I64;
}

@derive(Eq, Clone, Debug)
enum PayloadEnum {
    Empty,
    Tuple(StrBuf, I64),
    Named { note: StrBuf, arr: Array<StrBuf, 2> },
}

@derive(Eq, Clone, Debug)
struct RichHotBundle {
    tag: I64,
    opt_some: Option<StrBuf>,
    opt_none: Option<StrBuf>,
    res_ok: Result<StrBuf, Json>,
    res_err: Result<StrBuf, Json>,
    arr: Array<StrBuf, 2>,
    rb: RingBuf<StrBuf, 3>,
    en_t: PayloadEnum,
    en_n: PayloadEnum,
}

@derive(Eq, Clone, Debug)
enum KeyTag {
    Alpha,
    Beta(I16),
}

@derive(Eq, Clone, Debug)
struct RichMapKey {
    b: Bool,
    i8v: I8,
    u8v: U8,
    i16v: I16,
    u16v: U16,
    i32v: I32,
    u32v: U32,
    u64v: U64,
    px: Price,
    wh: Whole,
    bps: Bps<0..=10000>,
    fs: FixedStr<16>,
    opt: Option<I32>,
    res: Result<I8, U8>,
    en: KeyTag,
    arr: Array<U8, 2>,
}

fn make_bundle(seed: I64) -> RichHotBundle uses [] {
    let mut rb: RingBuf<StrBuf, 3> = RingBuf::new();
    // 压入 4 次使环形缓冲区 head 回绕（head = 1, len = 3）
    rb.push_overwrite(StrBuf::from_str("drop0"));
    rb.push_overwrite(StrBuf::from_str("r1"));
    rb.push_overwrite(StrBuf::from_str("r2"));
    rb.push_overwrite(StrBuf::from_str("r3"));

    return RichHotBundle {
        tag: seed,
        opt_some: Option::Some(StrBuf::from_str("some_v")),
        opt_none: Option::None,
        res_ok: Result::Ok(StrBuf::from_str("ok_v")),
        res_err: Result::Err(Json::int(seed)),
        arr: [StrBuf::from_str("a0"), StrBuf::from_str("a1")],
        rb: rb,
        en_t: PayloadEnum::Tuple(StrBuf::from_str("tup"), seed),
        en_n: PayloadEnum::Named {
            note: StrBuf::from_str("n\t\r\n\"\\"),
            arr: [StrBuf::from_str("x"), StrBuf::from_str("y")],
        },
    };
}

pub async fn worker(seed: I64) -> I64 uses [YieldGate, Console] {
    let bundle: RichHotBundle = make_bundle(seed);
    let mut lst: List<RichHotBundle> = List::new();
    lst.push(bundle.clone());

    // 跨越 await 挂起点：让另一个协程与垃圾循环在此期间触发增量 GC 扫描挂起协程栈与帧槽
    let resumed: I64 = await YieldGate.wait_token(seed);

    // 制造足够多临时托管对象触发 IncrementalGc 多次步进与清扫周期
    for i in 0..80 {
        let mut junk: StrBuf = StrBuf::with_cap(512_u64);
        junk.push_str("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        let _len: U64 = junk.len() + U64::try_from(i).unwrap_or(0_u64);
    }

    // 恢复后对跨 await 存活的 bundle 与 lst 执行深克隆、结构判等与全类型 Debug 格式化
    let cloned: RichHotBundle = bundle.clone();
    let eq_bundle: Bool = bundle == cloned;
    let lst2: List<RichHotBundle> = lst.clone();
    let eq_list: Bool = lst == lst2;

    // 覆盖所有整数宽度、负定点、scale=0 定点、Bps、FixedStr、Option/Result/Enum/Array 复合 Map 键与 Debug
    let mut rich_map: Map<RichMapKey, List<I16>> = Map::new();
    let mut v16: List<I16> = List::new();
    v16.push(-320_i16);
    v16.push(450_i16);
    let k1: RichMapKey = RichMapKey {
        b: true,
        i8v: -5_i8,
        u8v: 9_u8,
        i16v: -120_i16,
        u16v: 600_u16,
        i32v: -4000_i32,
        u32v: 8000_u32,
        u64v: 99_u64,
        px: -12.34000000_px,
        wh: -7_wh,
        bps: 250,
        fs: FixedStr<16>::from_str("fs_ok").unwrap_or(FixedStr<16>::empty()),
        opt: Option::Some(77_i32),
        res: Result::Ok(-3_i8),
        en: KeyTag::Beta(42_i16),
        arr: [1_u8, 2_u8],
    };
    let k2: RichMapKey = RichMapKey {
        b: false,
        i8v: 1_i8,
        u8v: 2_u8,
        i16v: 3_i16,
        u16v: 4_u16,
        i32v: 5_i32,
        u32v: 6_u32,
        u64v: 7_u64,
        px: 0.00000000_px,
        wh: 0_wh,
        bps: 0,
        fs: FixedStr<16>::from_str("k2").unwrap_or(FixedStr<16>::empty()),
        opt: Option::None,
        res: Result::Err(8_u8),
        en: KeyTag::Alpha,
        arr: [3_u8, 4_u8],
    };
    let _ins1: Option<List<I16>> = rich_map.insert(k1, v16);
    let mut v16_b: List<I16> = List::new();
    v16_b.push(1_i16);
    let _ins2: Option<List<I16>> = rich_map.insert(k2, v16_b);

    // 顺带覆盖各种标量 List 的 format_hot_val_debug 分支（I8/I32/U8/U16/U32/Price/Bps）
    let mut li8: List<I8> = List::new();
    li8.push(-8_i8);
    let mut li32: List<I32> = List::new();
    li32.push(-32_i32);
    let mut lu8: List<U8> = List::new();
    lu8.push(8_u8);
    let mut lu16: List<U16> = List::new();
    lu16.push(16_u16);
    let mut lu32: List<U32> = List::new();
    lu32.push(32_u32);
    let mut lpx: List<Price> = List::new();
    lpx.push(-1.50000000_px);
    let mut lbps: List<Bps<0..=10000>> = List::new();
    let bp_item: Bps<0..=10000> = 125;
    lbps.push(bp_item);

    let dbg_line: Str = format(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        cloned,
        lst2,
        rich_map,
        li8,
        li32,
        lu8,
        lu16,
        lu32,
        lpx,
        lbps
    );
    Console.println(dbg_line);
    if eq_bundle && eq_list && rich_map.len() == 2_u64 {
        return seed + resumed;
    }
    return -1;
}
"#;

    let ver = compile_verified("v050_coro_gc.jian", src);
    let cfg = VmConfig {
        hot_heap_mode: HotHeapMode::IncrementalGc {
            max_step_us: 50,
            alloc_trigger_bytes: 512,
        },
        max_hot_heap_bytes: 4 * 1024 * 1024,
        ..VmConfig::default()
    };
    let mut vm = Vm::new(ver, cfg).unwrap();
    let mut ah = QueueAsyncHost::new(vec![
        AsyncEffectOutcome::Pending(101),
        AsyncEffectOutcome::Pending(102),
    ]);

    let c1 = match vm
        .spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(10))], &mut ah)
        .unwrap()
    {
        CoroStep::Pending { coro, .. } => coro,
        other => panic!("expected Pending for c1, got {other:?}"),
    };
    let c2 = match vm
        .spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(20))], &mut ah)
        .unwrap()
    {
        CoroStep::Pending { coro, .. } => coro,
        other => panic!("expected Pending for c2, got {other:?}"),
    };

    // 先恢复 c1：c1 跑垃圾分配循环触发增量 GC，此时 c2 仍挂起在 coro_pool，必然扫描 c2 活跃热帧
    let r1 = vm.resume_coro(c1, Ok(HostVal::I64(5)), &mut ah).unwrap();
    assert_eq!(r1, CoroStep::Ready(HostVal::I64(15)));

    // 再恢复 c2：确认 c2 跨 await 持有的全部嵌套 HotHandle 在 GC 后零损坏
    let r2 = vm.resume_coro(c2, Ok(HostVal::I64(7)), &mut ah).unwrap();
    assert_eq!(r2, CoroStep::Ready(HostVal::I64(27)));

    let stats = vm.hot_heap_stats();
    assert!(
        stats.gc_steps >= 1,
        "expected incremental GC steps >= 1, got {stats:?}"
    );
    assert!(
        ah.capture.stdout.contains("-12.34000000")
            && ah.capture.stdout.contains("250_bps")
            && ah.capture.stdout.contains("KeyTag::Beta(42)")
            && ah.capture.stdout.contains("PayloadEnum::Named"),
        "unexpected debug output:\n{}",
        ah.capture.stdout
    );
}

// ============================================================================
// 4. `mir.rs`：多包热更 BFS 闭包（Normal / ImplMethod / MonoFn / OwnedIterNext / embed_*）
// ============================================================================

#[test]
fn v050_pass2_04_multi_pkg_hotfix_bfs_closure_with_mono_impl_iter_embed() {
    let tmp = TmpDir::new("bfs_closure");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("shared/src")).unwrap();
    fs::create_dir_all(ws.join("shared/data")).unwrap();
    fs::create_dir_all(ws.join("hotpkg/src")).unwrap();

    fs::write(
        ws.join("Jian.toml"),
        "[workspace]\nmembers = [\"shared\", \"hotpkg\"]\n",
    )
    .unwrap();
    fs::write(
        ws.join("shared/Jian.toml"),
        "[package]\nname = \"shared\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    )
    .unwrap();
    fs::write(ws.join("shared/data/magic.bin"), [10_u8, 20_u8, 30_u8]).unwrap();
    fs::write(ws.join("shared/data/label.txt"), "jian-bfs").unwrap();

    fs::write(
        ws.join("shared/src/lib.jian"),
        r#"
pub trait Measurable {
    fn score(self) -> I64 uses [];
}

pub struct Gauge {
    pub base: I64,
}

impl Measurable for Gauge {
    fn score(self) -> I64 uses [] {
        return self.base * 2;
    }
}

pub fn doubled_score<T: Measurable>(x: T) -> I64 uses [] {
    return x.score() + 1;
}

pub struct StepSeq {
    pub cur: I64,
    pub end: I64,
}

impl Iterator for StepSeq {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        if self.cur >= self.end {
            return Option::None;
        }
        let v: I64 = self.cur;
        self.cur = self.cur + 1;
        return Option::Some(v);
    }
}

pub fn sum_seq_from_shared(n: I64) -> I64 uses [] {
    let mut it: StepSeq = StepSeq { cur: 1, end: n + 1 };
    let mut acc: I64 = 0;
    for _ in 0..32 {
        match it.next() {
            Option::Some(v) => {
                acc = acc + v;
            }
            Option::None => {
                break;
            }
        }
    }
    return acc;
}

pub fn embed_checksum() -> I64 uses [] {
    let raw: Array<U8, 3> = embed_bytes("data/magic.bin");
    let lbl: Str = embed_str("data/label.txt");
    let bsum: I64 = I64::from(raw[0]) + I64::from(raw[1]) + I64::from(raw[2]);
    let lsum: I64 = if lbl == "jian-bfs" { 8 } else { 0 };
    return bsum + lsum;
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("hotpkg/Jian.toml"),
        "[package]\nname = \"hotpkg\"\nversion = \"1.0.0\"\nkind = \"app\"\nlayer = \"hotfix\"\n\n[dependencies]\nshared = { path = \"../shared\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("hotpkg/src/main.jian"),
        r#"hotfix module;
import shared::{ Gauge, doubled_score, sum_seq_from_shared, embed_checksum };
import std::hot::{ List };

pub fn main() -> I64 uses [] {
    let g: Gauge = Gauge { base: 15 };
    let mut xs: List<I64> = List::new();
    xs.push(doubled_score::<Gauge>(g)); // 31
    xs.push(sum_seq_from_shared(5));    // 15
    xs.push(embed_checksum());          // 60 + 8 = 68
    return xs.iter().sum();             // 114
}
"#,
    )
    .unwrap();

    let (jbc_bytes, warns) =
        compile_hotfix_project_to_jbc(&ws, &ResolveOptions::default(), Some("hotpkg"))
            .unwrap_or_else(|ds| panic!("compile_hotfix_project_to_jbc failed:\n{}", fmt_diags(&ds)));
    let errs: Vec<_> = warns
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    assert!(errs.is_empty(), "unexpected errors:\n{}", fmt_diags(&errs));

    let ver = verify_jbc_bytes("hotpkg.jbc", &jbc_bytes)
        .unwrap_or_else(|ds| panic!("verify hotpkg.jbc failed:\n{}", fmt_diags(&ds)));

    // 核验跨包拉入的私有函数名均已重整为 `__hotfix_priv$` 前缀
    let priv_names: Vec<&str> = ver
        .module()
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .filter(|n| n.starts_with("__hotfix_priv$"))
        .collect();
    assert!(
        priv_names.len() >= 4,
        "expected >= 4 __hotfix_priv$ pulled functions (normal/impl/mono/iter/embed), got: {priv_names:?}"
    );

    let mut vm0 = Vm::new(ver.clone(), VmConfig::default()).unwrap();
    let mut host0 = CaptureHost::new();
    let ret0 = vm0.run_main(&mut host0).unwrap();
    assert_eq!(ret0, 114);

    #[cfg(feature = "jit")]
    {
        let cfg1 = VmConfig {
            exec_tier: ExecutionTier::JitEager,
            ..VmConfig::default()
        };
        let mut vm1 = Vm::new(ver.clone(), cfg1).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
        vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut host1 = CaptureHost::new();
        let ret1 = vm1.run_main(&mut host1).unwrap();
        assert_eq!(ret1, 114);
    }
}

// ============================================================================
// 5. `jbc_verify.rs` 剩余 `Hot*` 分支负例矩阵 + 运行时 OOM 与 JSON 深度拒止
// ============================================================================

fn p2_layouts() -> Vec<TypeLayout> {
    // L0=I64, L1=Str, L2=HotStrBuf, L3=HotList<I64>, L4=HotMap<I64,I64>, L5=HotSet<I64>, L6=HotJson,
    // L7=Option<I64>, L8=Result<Json,Str>, L9=Unit, L10=HotMap<Unit,I64>, L11=HotSet<Unit>,
    // L12=HotList<Str>, L13=Option<Json>, L14=Option<Str>
    vec![
        TypeLayout {
            canonical_name: "I64".into(),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Int(IntWidth::I64),
        },
        TypeLayout {
            canonical_name: "Str".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_STR,
            kind: LayoutKind::Str,
        },
        TypeLayout {
            canonical_name: "std::hot::StrBuf".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotStrBuf,
        },
        TypeLayout {
            canonical_name: "std::hot::List<I64>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotList { elem_layout: 0 },
        },
        TypeLayout {
            canonical_name: "std::hot::Map<I64,I64>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotMap {
                key_layout: 0,
                val_layout: 0,
            },
        },
        TypeLayout {
            canonical_name: "std::hot::Set<I64>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotSet { elem_layout: 0 },
        },
        TypeLayout {
            canonical_name: "std::hot::Json".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotJson,
        },
        TypeLayout {
            canonical_name: "Option<I64>".into(),
            size: 16,
            align: 8,
            flags: 0,
            kind: LayoutKind::Option {
                some_layout: 0,
                payload_off: 8,
            },
        },
        TypeLayout {
            canonical_name: "Result<Json,Str>".into(),
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE | layout_flags::CONTAINS_STR,
            kind: LayoutKind::Result {
                ok_layout: 6,
                err_layout: 1,
                payload_off: 8,
            },
        },
        TypeLayout {
            canonical_name: "Unit".into(),
            size: 0,
            align: 1,
            flags: layout_flags::POD_BITWISE_EQ,
            kind: LayoutKind::Unit,
        },
        TypeLayout {
            canonical_name: "std::hot::Map<Unit,I64>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotMap {
                key_layout: 9,
                val_layout: 0,
            },
        },
        TypeLayout {
            canonical_name: "std::hot::Set<Unit>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotSet { elem_layout: 9 },
        },
        TypeLayout {
            canonical_name: "std::hot::List<Str>".into(),
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::HotList { elem_layout: 1 },
        },
        TypeLayout {
            canonical_name: "Option<Json>".into(),
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
            kind: LayoutKind::Option {
                some_layout: 6,
                payload_off: 8,
            },
        },
        TypeLayout {
            canonical_name: "Option<Str>".into(),
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_STR,
            kind: LayoutKind::Option {
                some_layout: 1,
                payload_off: 8,
            },
        },
    ]
}

fn make_p2_hotfix_mod(reg_types: Vec<RegTy>, ins: u64) -> JbcModule {
    let f = JbcFunc {
        name: "hot::p2_bad".into(),
        file: "t.jian".into(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: reg_types.len() as u16,
        has_sret: false,
        ret_reg_ty: RegTy::Void,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types,
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![ins, enc_ri(Opcode::Ret, 0, 0, 0)],
        line_table: vec![(0, 1)],
    };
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
        layouts: p2_layouts(),
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![f],
    }
}

#[test]
fn v050_pass2_05_jbc_v04_verifier_remaining_hot_ops_and_runtime_oom() {
    // A. `jbc_verify.rs` 剩余 Hot* 校验负例矩阵
    let bad_cases: Vec<(&str, Vec<RegTy>, u64, &str)> = vec![
        // HotNew 类型不匹配与非零 a
        (
            "hot_new_strbuf_with_cap_bad_arg",
            vec![RegTy::HotHandle(2), RegTy::I64],
            enc_rrr(Opcode::HotNew, HotNewKind::StrBufWithCap as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_new_strbuf_from_str_bad_arg",
            vec![RegTy::HotHandle(2), RegTy::I64],
            enc_rrr(Opcode::HotNew, HotNewKind::StrBufFromStr as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_new_list_with_cap_bad_arg",
            vec![RegTy::HotHandle(3), RegTy::Str],
            enc_rrr(Opcode::HotNew, HotNewKind::ListWithCap as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_new_json_array_a_nonzero",
            vec![RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonArray as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_json_object_a_nonzero",
            vec![RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonObject as u8, 0, 1, 0),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_new_json_bool_bad_arg",
            vec![RegTy::HotHandle(6), RegTy::I64],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonBool as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_new_json_int_bad_arg",
            vec![RegTy::HotHandle(6), RegTy::Bool],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonInt as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_new_json_str_bad_arg",
            vec![RegTy::HotHandle(6), RegTy::U64],
            enc_rrr(Opcode::HotNew, HotNewKind::JsonStr as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        // HotListOp 剩余分支
        (
            "hot_list_non_list_handle",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(2), RegTy::U64],
            enc_rrr(Opcode::HotListOp, HotListOp::Get as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_list_get_bad_idx",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(3), RegTy::I64],
            enc_rrr(Opcode::HotListOp, HotListOp::Get as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_list_set_bad_dst",
            vec![RegTy::I64, RegTy::HotHandle(3), RegTy::U64, RegTy::I64],
            enc_rrr(Opcode::HotListOp, HotListOp::Set as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_list_set_pair_base_overflow",
            vec![RegTy::Bool, RegTy::HotHandle(3)],
            enc_rrr(Opcode::HotListOp, HotListOp::Set as u8, 0, 1, u16::MAX),
            "E_JBC_REG_OOB",
        ),
        // HotMapOp 剩余分支（含 Unit key 非 r0 与 Insert 溢出）
        (
            "hot_map_non_map_handle",
            vec![RegTy::Bool, RegTy::HotHandle(3), RegTy::I64],
            enc_rrr(Opcode::HotMapOp, HotMapOp::ContainsKey as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_map_insert_kv_overflow",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(4)],
            enc_rrr(Opcode::HotMapOp, HotMapOp::Insert as u8, 0, 1, u16::MAX),
            "E_JBC_REG_OOB",
        ),
        (
            "hot_map_get_unit_key_non_r0",
            vec![RegTy::MutPtr(7), RegTy::HotHandle(10)],
            enc_rrr(Opcode::HotMapOp, HotMapOp::Get as u8, 0, 1, 1),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_map_contains_unit_key_non_r0",
            vec![RegTy::Bool, RegTy::HotHandle(10)],
            enc_rrr(Opcode::HotMapOp, HotMapOp::ContainsKey as u8, 0, 1, 1),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_map_keys_wrong_dst_elem",
            vec![RegTy::HotHandle(12), RegTy::HotHandle(4)],
            enc_rrr(Opcode::HotMapOp, HotMapOp::Keys as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        // HotSetOp 剩余分支（含 Unit elem 非 r0）
        (
            "hot_set_non_set_handle",
            vec![RegTy::Bool, RegTy::HotHandle(3), RegTy::I64],
            enc_rrr(Opcode::HotSetOp, HotSetOp::Contains as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_set_unit_elem_non_r0",
            vec![RegTy::Bool, RegTy::HotHandle(11)],
            enc_rrr(Opcode::HotSetOp, HotSetOp::Insert as u8, 0, 1, 1),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_set_to_list_wrong_dst_elem",
            vec![RegTy::HotHandle(12), RegTy::HotHandle(5)],
            enc_rrr(Opcode::HotSetOp, HotSetOp::ToList as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        // HotJsonOp 剩余分支
        (
            "hot_json_decimal_str_bad_arg",
            vec![RegTy::MutPtr(8), RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::DecimalStr as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_as_decimal_str_bad_arg",
            vec![RegTy::MutPtr(14), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::AsDecimalStr as u8, 0, 1, 1),
            "E_JBC_INVALID_OPCODE",
        ),
        (
            "hot_json_non_json_handle",
            vec![RegTy::Bool, RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::IsNull as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_get_index_bad_arg",
            vec![RegTy::MutPtr(13), RegTy::HotHandle(6), RegTy::Str],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::GetIndex as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_get_field_bad_arg",
            vec![RegTy::MutPtr(13), RegTy::HotHandle(6), RegTy::U64],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::GetField as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_push_bad_val",
            vec![RegTy::Bool, RegTy::HotHandle(6), RegTy::HotHandle(2)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Push as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_set_field_kv_overflow",
            vec![RegTy::Bool, RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::SetField as u8, 0, 1, u16::MAX),
            "E_JBC_REG_OOB",
        ),
        (
            "hot_json_remove_field_bad_key",
            vec![RegTy::Bool, RegTy::HotHandle(6), RegTy::I64],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::RemoveField as u8, 0, 1, 2),
            "E_JBC_TYPE_MISMATCH",
        ),
        (
            "hot_json_keys_wrong_dst_elem",
            vec![RegTy::HotHandle(3), RegTy::HotHandle(6)],
            enc_rrr(Opcode::HotJsonOp, HotJsonOp::Keys as u8, 0, 1, 0),
            "E_JBC_TYPE_MISMATCH",
        ),
    ];

    for (label, reg_types, ins, expected) in bad_cases {
        let m = make_p2_hotfix_mod(reg_types, ins);
        let bytes = encode_jbc(&m).unwrap();
        let err = verify_jbc_bytes(label, &bytes)
            .err()
            .unwrap_or_else(|| panic!("{label}: expected verifier error '{expected}'"));
        assert!(
            err.iter().any(|d| d.code == expected),
            "{label}: expected '{expected}', got:\n{}",
            fmt_diags(&err)
        );
    }

    // B. 运行时 `HotHeapOom` 配额陷阱（Json::parse / HotClone / HotCloneAgg / List::push）
    let oom_parse_src = r#"hotfix module;
import std::hot::{ Json };
fn main() -> I64 uses [] {
    let r: Result<Json, Str> = Json::parse("[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]");
    return match r {
        Result::Ok(_) => 1,
        Result::Err(_) => 2,
    };
}
"#;
    let ver_oom = compile_verified("oom_parse.jian", oom_parse_src);
    let mut vm_oom = Vm::new(
        ver_oom,
        VmConfig {
            max_hot_heap_bytes: 128,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let mut host = CaptureHost::new();
    let err = vm_oom.run_main(&mut host).unwrap_err();
    assert_eq!(err.trap, VmTrap::HotHeapOom);

    // C. 运行时 `HotJson` 最大嵌套深度（64 层）push / set_field 拒绝
    let depth_src = r#"hotfix module;
import std::hot::{ Json };
fn main() -> I64 uses [] {
    let mut cur: Json = Json::int(1);
    for _ in 0..64 {
        let mut wrap: Json = Json::array();
        let ok: Bool = wrap.push(cur);
        if !ok {
            return -10;
        }
        cur = wrap;
    }
    // 此时 cur 高度已达上限 64，继续 push 或 set_field 必须优雅返回 false
    let mut arr_over: Json = Json::array();
    let push_over: Bool = arr_over.push(cur.clone());
    let mut obj_over: Json = Json::object();
    let set_over: Bool = obj_over.set_field("deep", cur);
    if !push_over && !set_over {
        return 64;
    }
    return -1;
}
"#;
    let (depth_code, _) = run_dual_tier_main(depth_src, VmConfig::default());
    assert_eq!(depth_code, 64);
}

// ============================================================================
// 6. `embed.rs`：5 层路径沙盒、空/超限/非法 UTF-8 拦截、词法扫描与基目录推导
// ============================================================================

#[test]
fn v050_pass2_06_embed_sandbox_and_scanner_edges() {
    let sp = Span {
        line: 1,
        col: 1,
        end_col: 5,
    };

    // A. 层 1：validate_embed_rel_path 全拒绝分支与规范化成功路径
    for bad in [
        "",
        "a\0b",
        "dir\\file.txt",
        "/etc/passwd",
        "C:secret.txt",
        "a//b.txt",
        "a/b/",
        "../outside.txt",
        "a/b:c.txt",
        ".",
        "./.",
    ] {
        let err = validate_embed_rel_path("embed_bytes", bad, "t.jian", sp).unwrap_err();
        assert_eq!(err.code, "E_EMBED_PATH_ESCAPE", "bad={bad:?}");
    }
    assert_eq!(
        validate_embed_rel_path("embed_bytes", "./sub/./ok.bin", "t.jian", sp).unwrap(),
        "sub/ok.bin"
    );

    // B. 层 2..5：resolve_and_read_embed 全错误码分支
    let tmp = TmpDir::new("embed_box");
    let mut total = 0usize;

    // 无基目录 -> E_EMBED_NO_BASE_DIR
    let e_no_base =
        resolve_and_read_embed(None, "embed_bytes", "a.bin", false, &mut total, "t.jian", sp)
            .unwrap_err();
    assert_eq!(e_no_base.code, "E_EMBED_NO_BASE_DIR");

    // 不存在的基目录 -> E_EMBED_NO_BASE_DIR
    let missing_root = tmp.path.join("no_such_root");
    let e_bad_root = resolve_and_read_embed(
        Some(&missing_root),
        "embed_bytes",
        "a.bin",
        false,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_bad_root.code, "E_EMBED_NO_BASE_DIR");

    // 缺失文件 -> E_EMBED_FILE_NOT_FOUND
    let e_missing = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_bytes",
        "ghost.bin",
        false,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_missing.code, "E_EMBED_FILE_NOT_FOUND");

    // 目录节点而非普通文件 -> E_EMBED_FILE_NOT_FOUND
    fs::create_dir_all(tmp.path.join("subdir")).unwrap();
    let e_dir = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_bytes",
        "subdir",
        false,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_dir.code, "E_EMBED_FILE_NOT_FOUND");

    // 0 字节文件：embed_bytes 拒（E_EMBED_EMPTY_FILE），embed_str 允许
    fs::write(tmp.path.join("empty.dat"), b"").unwrap();
    let e_empty = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_bytes",
        "empty.dat",
        false,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_empty.code, "E_EMBED_EMPTY_FILE");
    let (norm, _, raw_empty) = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_str",
        "empty.dat",
        true,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap();
    assert_eq!(norm, "empty.dat");
    assert!(raw_empty.is_empty());

    // 超 64 KiB -> E_EMBED_TOO_LARGE
    fs::write(tmp.path.join("big.bin"), vec![1u8; MAX_EMBED_BYTES + 1]).unwrap();
    let e_big = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_bytes",
        "big.bin",
        false,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_big.code, "E_EMBED_TOO_LARGE");

    // 超过单模块累计 4 MiB 上限 -> E_EMBED_TOO_LARGE
    fs::write(tmp.path.join("small.bin"), b"abcd").unwrap();
    let mut near_cap = MAX_EMBED_MODULE_TOTAL - 2;
    let e_mod_cap = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_bytes",
        "small.bin",
        false,
        &mut near_cap,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_mod_cap.code, "E_EMBED_TOO_LARGE");

    // 非法 UTF-8 -> E_EMBED_INVALID_UTF8
    fs::write(tmp.path.join("bad_utf8.txt"), [0xFF_u8, 0xFE_u8]).unwrap();
    let e_utf8 = resolve_and_read_embed(
        Some(&tmp.path),
        "embed_str",
        "bad_utf8.txt",
        true,
        &mut total,
        "t.jian",
        sp,
    )
    .unwrap_err();
    assert_eq!(e_utf8.code, "E_EMBED_INVALID_UTF8");

    // C. scan_embed_literals（忽略方法调用/路径调用/fn 声明，支持尾逗号）
    let scan_src = r#"
// embed_bytes("in_comment.bin")
fn embed_str(s: Str) -> Unit uses [] { return (); }
fn demo() -> Unit uses [] {
    let _a: Array<U8, 4> = embed_bytes("small.bin");
    let _b: Str = embed_str("empty.dat",);
    obj.embed_str("ignored_method.txt");
    Eff::embed_bytes("ignored_path.bin");
    return ();
}
"#;
    let scanned = scan_embed_literals("scan.jian", scan_src);
    assert_eq!(scanned.len(), 2, "scanned={scanned:?}");
    assert!(!scanned[0].is_str && scanned[0].raw_path == "small.bin");
    assert!(scanned[1].is_str && scanned[1].raw_path == "empty.dat");

    // D. infer_single_file_base_dir（虚拟文件名 None，真实磁盘文件返回父目录）
    assert!(infer_single_file_base_dir("virtual_nonexistent_12345.jian").is_none());
    let real_file = tmp.path.join("real.jian");
    fs::write(&real_file, "fn main() -> I64 uses [] { return 0; }\n").unwrap();
    let inferred = infer_single_file_base_dir(real_file.to_str().unwrap()).unwrap();
    assert_eq!(Path::new(&inferred), tmp.path.as_path());
}
