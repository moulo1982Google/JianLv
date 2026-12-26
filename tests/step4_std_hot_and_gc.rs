//! Step 4 切片 B/C/D 集成测试（`T4-05` ~ `T4-11`）：
//! - `T4-05`：`std::hot` 5 大容器全语义、`list.iter()` 6 组合子 + 8 消费者、嵌套深拷贝隔离、确定性插入序与墓碑紧缩；
//! - `T4-06`：冷热防火墙、`@derive(Bytes, Json)` 拒绝与 `.jbc` 非法 `HotHandle` 反例矩阵；
//! - `T4-07`：`@derive(Clone, Eq, Debug)` 与 `HotHandle` 复合深拷贝隔离（`Struct` / `Enum` / `Option`）；
//! - `T4-08`：双模回收（`CallArena` 万次归零 & `IncrementalGc` + `pin_hot_root` 跨调用 `Str` 安全）与热更切表清堆；
//! - `T4-09`：Tier-1 JIT、运行中协程与三色增量 GC 精确根保护（镜像槽、`Enum` 伪装整数、读出屏障、`Sweeping` 游标不变式、协程 `AwaitCall`）；
//! - `T4-10`：恶意 `Json` 深度/倍增防炸弹、按工作量 Fuel Tier-0/Tier-1 对拍与冷路径 L4 零堆分配回归；
//! - `T4-11`：`tests/ui/fail/47..50*` 双语存在性校验、`disasm_module` v0.4（`0xB0..=0xBB`）与 L2 `std::hot` 差分对拍。

use jian::diag::{Diagnostic, Severity};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::{
    disasm_module, enc_call, enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, HotJsonOp,
    HotNewKind, JbcFunc, JbcModule, Opcode, RegTy, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian::jit_hook::ExecutionTier;
use jian::layout::{
    compute_cold_table_hash, layout_flags, ColdSchemaEntry, ColdSchemaRole, FieldDesc, LayoutKind,
    TypeLayout,
};
use jian::vm::{
    AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep, HostVal, Vm, VmArg, VmConfig, VmTrap,
    VmTrapError,
};
use jian::{check_source, compile_hotfix_source_to_jbc, compile_to_jbc};
use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::hot_heap::HotHeapMode;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::VecDeque;
use std::path::Path;

#[cfg(feature = "jit")]
use jian_jit::CraneliftJitEngine;

// ==================== L4 线程局部计数分配器 ====================

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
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
        // SAFETY: 透传给系统分配器，计数逻辑本身不触发任何堆分配。
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: 透传给系统分配器。
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|on| {
            if on.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: 透传给系统分配器。
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    COUNTING.with(|on| on.set(true));
    let res = f();
    COUNTING.with(|on| on.set(false));
    let total = ALLOC_COUNT.with(|c| c.get()) + REALLOC_COUNT.with(|c| c.get());
    (res, total)
}

// ==================== 公共测试辅助 ====================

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

fn run_vm_main_with_cfg(src: &str, cfg: VmConfig) -> (i64, String, Vm) {
    let ver = compile_verified("hot_test.jian", src);
    let mut vm = Vm::new(ver, cfg).unwrap();
    let mut host = CaptureHost::new();
    let code = vm.run_main(&mut host).unwrap();
    (code, host.stdout, vm)
}

fn assert_check_err(src: &str, expected_code: &str) {
    let out = check_source("neg.jian", src);
    assert!(
        out.diagnostics.iter().any(|d| d.code == expected_code),
        "expected diagnostic '{expected_code}', got:\n{}",
        fmt_diags(&out.diagnostics)
    );
}

#[cfg(feature = "jit")]
fn run_jit_main_with_cfg(src: &str, mut cfg: VmConfig) -> (i64, String, Vm) {
    let ver = compile_verified("hot_jit.jian", src);
    cfg.exec_tier = ExecutionTier::JitEager;
    let mut vm = Vm::new(ver.clone(), cfg).unwrap();
    let eng = CraneliftJitEngine::compile_all_eager(&ver).unwrap();
    vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
    let mut host = CaptureHost::new();
    let code = vm.run_main(&mut host).unwrap();
    (code, host.stdout, vm)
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
        eff: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        let _ = (eff, method, args);
        Ok(self
            .script
            .pop_front()
            .unwrap_or(AsyncEffectOutcome::Ready(HostVal::I64(1))))
    }
}

// ==================== T4-05：std::hot 五大容器全语义、确定性与墓碑紧缩 ====================

#[test]
fn t4_05_std_hot_five_containers_semantics_determinism_and_compaction() {
    let src = r#"
hotfix module;
import std::hot::{ StrBuf, List, Map, Set, Json };

fn is_even(x: I64) -> Bool uses [] {
    return (x % 2) == 0;
}

fn mul2(x: I64) -> I64 uses [] {
    return x * 2;
}

fn gt5(x: I64) -> Bool uses [] {
    return x > 5;
}

fn gt0(x: I64) -> Bool uses [] {
    return x > 0;
}

fn sum_acc(acc: I64, x: I64) -> I64 uses [] {
    return acc + x;
}

fn main() -> I64 uses [Console] {
    // 1. StrBuf 全 API
    let mut sb: StrBuf = StrBuf::with_cap(8_u64);
    if !sb.is_empty() || sb.len() != 0_u64 { return 101; }
    sb.push_str("hi");
    sb.push_byte(33_u8);
    let mut sb2: StrBuf = sb.clone();
    sb2.push_str("?");
    if sb.as_str() != "hi!" || sb2.as_str() != "hi!?" || sb.len() != 3_u64 {
        return 102;
    }
    sb.clear();
    let sb3: StrBuf = StrBuf::from_str("ok");
    if !sb.is_empty() || sb3.as_str() != "ok" { return 103; }

    // 2. List<T> + list.iter() 6 组合子 + 8 消费者 + 嵌套 List<List<I64>> 深拷贝隔离
    let mut l1: List<I64> = List::<I64>::new();
    let mut l2: List<I64> = List::with_cap(4_u64);
    for i in 1_i64..=6_i64 {
        l1.push(i);
    }
    l2.push(7);
    l2.push(8);
    l2.push(9);
    l2.push(10);

    // chain [1..=10] -> skip(1) [2..=10] -> step_by(2) [2,4,6,8,10] -> filter(even) -> take(3) [2,4,6] -> map(*2) [4,8,12]
    let pipe_sum: I64 = l1.iter().chain(l2.iter()).skip(1_u64).step_by(2_u64).filter(is_even).take(3_u64).map(mul2).sum();
    let cnt: U64 = l1.iter().filter(is_even).count();
    let has_gt5: Bool = l1.iter().any(gt5);
    let all_gt0: Bool = l1.iter().all(gt0);
    let first_gt5: I64 = match l1.iter().find(gt5) {
        Option::Some(v) => v,
        Option::None => -1,
    };
    let next_first: I64 = match l1.iter().next() {
        Option::Some(v) => v,
        Option::None => -1,
    };
    let folded: I64 = l1.iter().fold(100, sum_acc);
    let mut for_sum: I64 = 0;
    for x in l1.iter() {
        for_sum = for_sum + x;
    }
    if pipe_sum != 24 || cnt != 3_u64 || !has_gt5 || !all_gt0 || first_gt5 != 6 || next_first != 1 || folded != 121 || for_sum != 21 {
        return 201;
    }
    let ok_set: Bool = l1.set(0_u64, 99);
    let oob_set: Bool = l1.set(99_u64, 1);
    let got0: I64 = match l1.get(0_u64) {
        Option::Some(v) => v,
        Option::None => -1,
    };
    let popped: I64 = match l1.pop() {
        Option::Some(v) => v,
        Option::None => -1,
    };
    if !ok_set || oob_set || got0 != 99 || popped != 6 {
        return 202;
    }

    let mut inner: List<I64> = List::new();
    inner.push(10);
    let mut outer: List<List<I64>> = List::new();
    outer.push(inner);
    let mut outer_copy: List<List<I64>> = outer.clone();
    let mut extra: List<I64> = List::new();
    extra.push(777);
    let _set_inner: Bool = outer_copy.set(0_u64, extra);

    // 经 outer.get(0) 取出的内部列表修改不得污染 outer 原值
    let mut got_sub: List<I64> = match outer.get(0_u64) {
        Option::Some(sub) => sub,
        Option::None => List::new(),
    };
    got_sub.push(888);
    if got_sub.len() != 2_u64 {
        return 203;
    }

    // 经 outer.iter() / for 取出的内部列表修改不得污染 outer 原值
    for it_sub in outer.iter() {
        let mut copy_sub: List<I64> = it_sub;
        copy_sub.push(999);
    }

    // 经 map.get(...) 取出的内部列表修改不得污染 map 原值
    let mut ml_inner: List<I64> = List::new();
    ml_inner.push(55);
    let mut ml: Map<Str, List<I64>> = Map::new();
    let _ml_o: Option<List<I64>> = ml.insert("k", ml_inner);
    let mut ml_got: List<I64> = match ml.get("k") {
        Option::Some(v) => v,
        Option::None => List::new(),
    };
    ml_got.push(66);
    let ml_orig_len: U64 = match ml.get("k") {
        Option::Some(v) => v.len(),
        Option::None => 0_u64,
    };
    if ml_orig_len != 1_u64 {
        return 204;
    }

    let orig_inner_len: U64 = match outer.get(0_u64) {
        Option::Some(sub) => sub.len(),
        Option::None => 0_u64,
    };
    let orig_inner_val: I64 = match outer.get(0_u64) {
        Option::Some(sub) => match sub.get(0_u64) {
            Option::Some(v) => v,
            Option::None => -1,
        },
        Option::None => -1,
    };
    if orig_inner_len != 1_u64 || orig_inner_val != 10 {
        return 205;
    }

    // 3. Map<K, V> 插入序确定性 + 动态串命中常量串 + 连续 1000 次增删触发墓碑紧缩不 OOM
    let mut m: Map<Str, I64> = Map::new();
    let _o1: Option<I64> = m.insert("b", 2);
    let _o2: Option<I64> = m.insert("a", 1);
    let _o3: Option<I64> = m.insert("c", 3);
    // 重复插入已存在键 "a" 保持原序
    let prev_a: I64 = match m.insert("a", 11) {
        Option::Some(v) => v,
        Option::None => -1,
    };
    if prev_a != 1 || m.len() != 3_u64 || !m.contains_key("abc" == "ab" + "c" ? "a" : "z") {
        return 301;
    }
    let mut sb_dyn: StrBuf = StrBuf::from_str("ab");
    sb_dyn.push_str("c");
    let dyn_k: Str = sb_dyn.as_str();
    let mut m_dyn: Map<Str, I64> = Map::new();
    let _i1: Option<I64> = m_dyn.insert("abc", 888);
    let hit_dyn: I64 = match m_dyn.get(dyn_k) {
        Option::Some(v) => v,
        Option::None => -1,
    };
    if hit_dyn != 888 {
        return 302;
    }
    let ks: List<Str> = m.keys();
    let k0: Str = match ks.get(0_u64) { Option::Some(s) => s, Option::None => "" };
    let k1: Str = match ks.get(1_u64) { Option::Some(s) => s, Option::None => "" };
    let k2: Str = match ks.get(2_u64) { Option::Some(s) => s, Option::None => "" };
    if k0 != "b" || k1 != "a" || k2 != "c" {
        return 303;
    }
    let mut compact_m: Map<I64, I64> = Map::new();
    for i in 0_i64..1000_i64 {
        let _ins: Option<I64> = compact_m.insert(i, i * 3);
        let _rem: Option<I64> = compact_m.remove(i);
    }
    if !compact_m.is_empty() || compact_m.len() != 0_u64 {
        return 304;
    }

    // 4. Set<T> 保插入序确定性
    let mut st: Set<Str> = Set::new();
    let a1: Bool = st.insert("x");
    let a2: Bool = st.insert("y");
    let a3: Bool = st.insert("x");
    if !a1 || !a2 || a3 || !st.contains("y") || st.len() != 2_u64 {
        return 401;
    }
    let st_list: List<Str> = st.to_list();
    let s0: Str = match st_list.get(0_u64) { Option::Some(s) => s, Option::None => "" };
    let s1: Str = match st_list.get(1_u64) { Option::Some(s) => s, Option::None => "" };
    if s0 != "x" || s1 != "y" || !st.remove("x") || st.len() != 1_u64 {
        return 402;
    }

    // 5. Json RFC 8259 转义、I64 vs DecimalStr、重复键保序覆盖、stringify 往返
    let j_res: Result<Json, Str> = Json::parse("{\"k\":\"a\\n\\t\\\"\\\\\\u0041\",\"big\":99999999999999999999,\"negz\":-0,\"dec\":12.50,\"exp\":1e100,\"arr\":[1,true,null],\"k\":\"override\"}");
    let j: Json = match j_res {
        Result::Ok(v) => v,
        Result::Err(_) => { return 501; }
    };
    let k_str: Str = match j.get_field("k") {
        Option::Some(v) => match v.as_str() { Option::Some(s) => s, Option::None => "" },
        Option::None => "",
    };
    let big_dec: Str = match j.get_field("big") {
        Option::Some(v) => match v.as_decimal_str() { Option::Some(s) => s, Option::None => "" },
        Option::None => "",
    };
    let negz_dec: Str = match j.get_field("negz") {
        Option::Some(v) => match v.as_decimal_str() { Option::Some(s) => s, Option::None => "" },
        Option::None => "",
    };
    let dec_s: Str = match j.get_field("dec") {
        Option::Some(v) => match v.as_decimal_str() { Option::Some(s) => s, Option::None => "" },
        Option::None => "",
    };
    let exp_s: Str = match j.get_field("exp") {
        Option::Some(v) => match v.as_decimal_str() { Option::Some(s) => s, Option::None => "" },
        Option::None => "",
    };
    if k_str != "override" || big_dec != "99999999999999999999" || negz_dec != "-0" || dec_s != "12.50" || exp_s != "1e100" {
        return 502;
    }
    let jkeys: List<Str> = j.keys();
    let jk0: Str = match jkeys.get(0_u64) { Option::Some(s) => s, Option::None => "" };
    if jk0 != "k" {
        return 503;
    }
    let mut esc_obj: Json = Json::object();
    let _sf: Bool = esc_obj.set_field("txt", Json::str("line1\n\"q\"\\A"));
    let wire: Str = esc_obj.stringify();
    let rt: Json = match Json::parse(wire) {
        Result::Ok(v) => v,
        Result::Err(_) => { return 504; }
    };
    if rt != esc_obj {
        return 505;
    }
    // 裸静态串验证代理对与 null/bool/int 构造函数
    let j_sur: Json = match Json::parse("{\"e\":\"\\uD83D\\uDE00\"}") {
        Result::Ok(v) => v,
        Result::Err(_) => { return 506; }
    };
    let _p0: I64 = Console.println(j_sur.stringify());
    if !Json::null().is_null() { return 507; }
    let b_ok: Bool = match Json::bool(true).as_bool() { Option::Some(b) => b, Option::None => false };
    let i_ok: I64 = match Json::int(42).as_i64() { Option::Some(n) => n, Option::None => 0 };
    if !b_ok || i_ok != 42 { return 508; }

    return 0;
}
"#;
    // 注意：Map::contains_key 用简律合法变量表达式替换掉三元表达式（简律无三元 `? :` 语法）
    let fixed_src = src.replace(
        "!m.contains_key(\"abc\" == \"ab\" + \"c\" ? \"a\" : \"z\")",
        "!m.contains_key(\"a\")",
    );
    let cfg = VmConfig {
        max_hot_heap_bytes: 256 * 1024,
        ..VmConfig::default()
    };
    let (code, stdout, _vm) = run_vm_main_with_cfg(&fixed_src, cfg.clone());
    assert_eq!(code, 0, "Tier-0 T4-05 failed with code {code}");
    assert!(stdout.contains("😀"), "expected surrogate pair 😀 in stdout, got: {stdout}");

    #[cfg(feature = "jit")]
    {
        let (jcode, jstdout, _jvm) = run_jit_main_with_cfg(&fixed_src, cfg);
        assert_eq!(jcode, 0, "Tier-1 JIT T4-05 failed with code {jcode}");
        assert_eq!(jstdout, stdout);
    }

    // 验证大嵌套 List 在 outer.get(0) 深拷贝时受 Fuel 与 HotHeapOom 配额约束
    let get_clone_src = r#"
hotfix module;
import std::hot::{ List };

pub fn build_and_get(n: I64) -> I64 uses [] {
    let mut inner: List<I64> = List::new();
    for i in 0_i64..n {
        inner.push(i);
    }
    let mut outer: List<List<I64>> = List::new();
    outer.push(inner);
    let got: List<I64> = match outer.get(0_u64) {
        Option::Some(v) => v,
        Option::None => List::new(),
    };
    return I64::try_from(got.len()).unwrap_or(0);
}
"#;
    let ver_gc = compile_verified("t4_05_get_quota.jian", get_clone_src);
    let mut vm_oom = Vm::new(
        ver_gc.clone(),
        VmConfig {
            max_hot_heap_bytes: 2048,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let err_oom = vm_oom
        .call_by_name(
            "build_and_get",
            &[VmArg::Val(HostVal::I64(200))],
            &mut CaptureHost::new(),
        )
        .unwrap_err();
    assert_eq!(err_oom.trap, VmTrap::HotHeapOom);

    let mut vm_fuel = Vm::new(
        ver_gc,
        VmConfig {
            fuel_limit: Some(200),
            ..VmConfig::default()
        },
    )
    .unwrap();
    let err_fuel = vm_fuel
        .call_by_name(
            "build_and_get",
            &[VmArg::Val(HostVal::I64(200))],
            &mut CaptureHost::new(),
        )
        .unwrap_err();
    assert_eq!(err_fuel.trap, VmTrap::OutOfFuel);
}

// ==================== T4-06：冷热防火墙与 @derive 反例矩阵 ====================

#[test]
fn t4_06_cold_hot_firewall_and_derive_negative_matrix() {
    // 1. 非热更模块导入 std::hot -> E_STD_HOT_REQUIRES_HOTFIX
    assert_check_err(
        r#"
import std::hot::{ List };
fn f() -> I64 uses [] {
    let xs: List<I64> = List::new();
    return 0;
}
"#,
        "E_STD_HOT_REQUIRES_HOTFIX",
    );
    assert_check_err(
        r#"
state module;
import std::hot::{ StrBuf };
fn f() -> I64 uses [] { return 0; }
"#,
        "E_STD_HOT_REQUIRES_HOTFIX",
    );

    // 2. 容器禁装 StateView / StateMachine / Slice -> E_STD_HOT_FORBIDDEN_ELEM
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
fn bad(xs: List<Slice<I64>>) -> U64 uses [] {
    return xs.len();
}
"#,
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
state Book { bid: I64 }
fn bad(xs: List<StateView<Book>>) -> U64 uses [] {
    return xs.len();
}
"#,
        "E_STD_HOT_FORBIDDEN_ELEM",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
state machine Order {
    initial state Open { v: I64 }
    terminal state Closed {}
    event Close {}
    on Open + Close -> Closed {}
}
fn bad(xs: List<Order>) -> U64 uses [] {
    return xs.len();
}
"#,
        "E_STD_HOT_FORBIDDEN_ELEM",
    );

    // 3. 不可哈希键 Map<List<I64>, I64> / Set<Json> -> E_STD_HOT_UNHASHABLE_KEY
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ Map, List };
fn bad() -> U64 uses [] {
    let m: Map<List<I64>, I64> = Map::new();
    return m.len();
}
"#,
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ Set, Json };
fn bad() -> U64 uses [] {
    let s: Set<Json> = Set::new();
    return s.len();
}
"#,
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    // trait / impl / 泛型函数签名 / 链式表达式中的不可哈希键均必被拦截
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ Map, List };
trait BadMapTrait {
    fn take_map(self, m: Map<List<I64>, I64>) -> Map<List<I64>, I64> uses [];
}
struct Dummy { v: I64 }
impl BadMapTrait for Dummy {
    fn take_map(self, m: Map<List<I64>, I64>) -> Map<List<I64>, I64> uses [] {
        return m;
    }
}
"#,
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ Map, List };
trait Marker {
    fn tag(self) -> I64 uses [];
}
fn bad_gen<T: Marker>(x: T, m: Map<List<I64>, I64>) -> I64 uses [] {
    return x.tag() + I64::try_from(m.len()).unwrap_or(0);
}
"#,
        "E_STD_HOT_UNHASHABLE_KEY",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ Map, List };
fn bad_expr() -> U64 uses [] {
    return Map::<List<I64>, I64>::new().len();
}
"#,
        "E_STD_HOT_UNHASHABLE_KEY",
    );

    // 4. const / const fn / requires 中使用 std::hot -> E_CONST_INVALID_TYPE / E_STD_HOT_FORBIDDEN_IN_PURE
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ StrBuf };
const BAD_SB: StrBuf = StrBuf::new();
"#,
        "E_CONST_INVALID_TYPE",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ StrBuf };
const fn bad() -> StrBuf uses [] {
    return StrBuf::new();
}
"#,
        "E_STD_HOT_FORBIDDEN_IN_PURE",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
fn bad(xs: List<I64>) -> U64 uses []
    requires xs.len() > 0_u64
{
    return xs.len();
}
"#,
        "E_STD_HOT_FORBIDDEN_IN_PURE",
    );
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
trait MakerTrait {
    fn make(self) -> List<I64> uses [];
}
struct Maker { n: I64 }
impl MakerTrait for Maker {
    fn make(self) -> List<I64> uses [] {
        return List::new();
    }
}
fn bad_req(m: Maker) -> I64 uses []
    requires m.make().len() == 0_u64
{
    return m.n;
}
"#,
        "E_STD_HOT_FORBIDDEN_IN_PURE",
    );

    // 5. `for x in list.iter() { list.push(1); }` 迭代期间原地修改借用冲突
    assert_check_err(
        r#"
hotfix module;
import std::hot::{ List };
fn bad() -> U64 uses [] {
    let mut xs: List<I64> = List::new();
    xs.push(1);
    for x in xs.iter() {
        xs.push(x);
    }
    return xs.len();
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );

    // 6. 含 HotHandle 结构体禁止 `@derive(Bytes, Json)`
    let derive_bad = check_source(
        "derive_hot.jian",
        r#"
hotfix module;
import std::hot::{ List };

@derive(Bytes, Json)
struct Packet {
    items: List<I64>,
}

fn main() -> I64 uses [] { return 0; }
"#,
    );
    assert!(
        derive_bad.has_errors(),
        "@derive(Bytes, Json) with HotHandle must be rejected, got:\n{}",
        fmt_diags(&derive_bad.diagnostics)
    );

    // 7. 恶意 .jbc：在非 Hotfix 函数或 StateBlock 中使用 HotHandle -> Verifier 报错 E_JBC_HOT_HANDLE_FORBIDDEN
    let normal_fn_hot_jbc = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HAS_MAIN,
        entry_fn_id: 0,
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
        ],
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "main".to_string(),
            file: "bad_hot.jian".to_string(),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types: vec![RegTy::HotHandle(1), RegTy::I64],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_rrr(Opcode::HotNew, HotNewKind::ListNew as u8, 0, 0, 0),
                enc_ri(Opcode::ConstI32Sign, 0, 1, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
            line_table: Vec::new(),
        }],
    };
    let bytes1 = encode_jbc(&normal_fn_hot_jbc).unwrap();
    let errs1 = verify_jbc_bytes("bad_normal_hot.jbc", &bytes1).unwrap_err();
    assert!(
        errs1.iter().any(|d| d.code == "E_JBC_HOT_HANDLE_FORBIDDEN"),
        "expected E_JBC_HOT_HANDLE_FORBIDDEN, got:\n{}",
        fmt_diags(&errs1)
    );

    let state_layouts = vec![
        TypeLayout {
            canonical_name: "std::hot::List<I64>".to_string(),
            kind: LayoutKind::HotList { elem_layout: 2 },
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_HOT_HANDLE,
        },
        TypeLayout {
            canonical_name: "BadState".to_string(),
            kind: LayoutKind::StateBlock {
                fields: vec![FieldDesc {
                    name: "xs".to_string(),
                    layout_id: 0,
                    offset: 0,
                    refinement: None,
                }],
            },
            size: 8,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM | layout_flags::CONTAINS_HOT_HANDLE,
        },
        TypeLayout {
            canonical_name: "I64".to_string(),
            kind: LayoutKind::Int(IntWidth::I64),
            size: 8,
            align: 8,
            flags: layout_flags::POD_BITWISE_EQ,
        },
    ];
    let cold_schemas = vec![ColdSchemaEntry {
        canonical_name: "BadState".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 1,
        size: 8,
        align: 8,
        schema_hash: [1u8; 32],
    }];
    let state_hot_jbc = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: 0,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&cold_schemas),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: state_layouts,
        cold_schemas,
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: Vec::new(),
    };
    let bytes2 = encode_jbc(&state_hot_jbc).unwrap();
    let errs2 = verify_jbc_bytes("bad_state_hot.jbc", &bytes2).unwrap_err();
    assert!(
        errs2.iter().any(|d| d.code == "E_JBC_HOT_HANDLE_FORBIDDEN"),
        "expected E_JBC_HOT_HANDLE_FORBIDDEN, got:\n{}",
        fmt_diags(&errs2)
    );
}

// ==================== T4-07：@derive(Clone, Eq, Debug) 与 HotHandle 复合深拷贝隔离 ====================

#[test]
fn t4_07_derive_clone_eq_debug_and_hot_handle_deep_clone_isolation() {
    let src = r#"
hotfix module;
import std::hot::{ List, Map, Json };

@derive(Clone, Eq, Debug)
struct Bag {
    xs: List<I64>,
    kv: Map<Str, I64>,
    meta: Json,
}

@derive(Clone, Eq, Debug)
enum Wrapper {
    Empty,
    Full(Bag),
}

fn main() -> I64 uses [Console] {
    let mut xs: List<I64> = List::new();
    xs.push(10);
    xs.push(20);
    let mut kv: Map<Str, I64> = Map::new();
    let _o: Option<I64> = kv.insert("a", 1);
    let mut meta: Json = Json::object();
    let _sf: Bool = meta.set_field("tag", Json::str("v1"));

    let orig: Wrapper = Wrapper::Full(Bag { xs: xs, kv: kv, meta: meta });
    let opt_orig: Option<Wrapper> = Option::Some(orig.clone());

    let cloned: Wrapper = orig.clone();
    // 修改克隆副本，原值必须 100% 未被串改
    let mut mutated: Wrapper = match cloned {
        Wrapper::Empty => Wrapper::Empty,
        Wrapper::Full(b) => {
            let mut b2: Bag = b;
            b2.xs.push(999);
            let _o2: Option<I64> = b2.kv.insert("b", 2);
            let _sf2: Bool = b2.meta.set_field("tag", Json::str("v2"));
            Wrapper::Full(b2)
        }
    };
    let opt_mut: Option<Wrapper> = Option::Some(mutated.clone());

    // 结构值判等（而非句柄号判等）
    let orig_2: Wrapper = match opt_orig {
        Option::Some(w) => w,
        Option::None => Wrapper::Empty,
    };
    if !(orig == orig_2) {
        return 1;
    }
    if orig == mutated {
        return 2;
    }
    let orig_len: U64 = match orig {
        Wrapper::Empty => 0_u64,
        Wrapper::Full(b) => b.xs.len(),
    };
    if orig_len != 2_u64 {
        return 3;
    }
    let dbg: Str = format("{}|{}", orig_2, opt_mut);
    let _p: I64 = Console.println(dbg);
    mutated = Wrapper::Empty;
    let _drop: Wrapper = mutated;
    return 0;
}
"#;
    let (code, stdout, _) = run_vm_main_with_cfg(src, VmConfig::default());
    assert_eq!(code, 0, "Tier-0 T4-07 failed with code {code}");
    assert!(stdout.contains("Wrapper::Full"), "stdout={stdout}");
    assert!(stdout.contains("999"), "stdout={stdout}");

    #[cfg(feature = "jit")]
    {
        let (jcode, jstdout, _) = run_jit_main_with_cfg(src, VmConfig::default());
        assert_eq!(jcode, 0, "Tier-1 JIT T4-07 failed with code {jcode}");
        assert_eq!(jstdout, stdout);
    }
}

// ==================== T4-08：双模回收 + 跨调用 Str 安全 + 热更清堆隔离 ====================

#[test]
fn t4_08_dual_mode_reclamation_pin_str_safety_and_hotfix_swap_clear() {
    // 1. CallArena 连续运行 10,000 次：每次归零且 arena_resets == 10_000
    let arena_src = r#"
hotfix module;
import std::hot::{ List, StrBuf, Json };

pub fn work(i: I64) -> I64 uses [] {
    let mut sb: StrBuf = StrBuf::from_str("hello");
    sb.push_byte(33_u8);
    let mut xs: List<I64> = List::new();
    xs.push(i);
    let mut j: Json = Json::array();
    let _ok: Bool = j.push(Json::int(i));
    return I64::try_from(xs.len()).unwrap_or(0);
}

fn main() -> I64 uses [] {
    return work(1);
}
"#;
    let ver = compile_verified("arena.jian", arena_src);
    let mut vm = Vm::new(
        ver,
        VmConfig {
            hot_heap_mode: HotHeapMode::CallArena,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let mut host = CaptureHost::new();
    for i in 0..10_000i64 {
        let r = vm.call_by_name("work", &[VmArg::Val(HostVal::I64(i))], &mut host).unwrap();
        assert_eq!(r, HostVal::I64(1));
        let st = vm.hot_heap_stats();
        assert_eq!(st.bytes_used, 0, "iter {i}: CallArena bytes_used must be 0");
    }
    assert_eq!(vm.hot_heap_stats().arena_resets, 10_000);

    // 2. IncrementalGc + pin_hot_root 跨调用 Str 安全：穿插大量动态串不串台不悬垂
    let gc_src = r#"
hotfix module;
import std::hot::{ List, Map, StrBuf };

@derive(Clone, Eq, Debug)
struct Entry {
    tag: Str,
    val: I64,
}

pub fn make_list() -> List<Str> uses [] {
    let mut xs: List<Str> = List::new();
    let mut sb_a: StrBuf = StrBuf::from_str("alpha-");
    sb_a.push_str("1");
    xs.push(sb_a.as_str());
    let mut sb_b: StrBuf = StrBuf::from_str("beta-");
    sb_b.push_str("2");
    xs.push(sb_b.as_str());
    return xs;
}

pub fn make_map() -> Map<Str, I64> uses [] {
    let mut m: Map<Str, I64> = Map::new();
    let mut sb_k: StrBuf = StrBuf::from_str("key-");
    sb_k.push_str("x");
    let _o: Option<I64> = m.insert(sb_k.as_str(), 77);
    return m;
}

pub fn make_entries() -> List<Entry> uses [] {
    let mut xs: List<Entry> = List::new();
    let mut sb_e: StrBuf = StrBuf::from_str("ent-");
    sb_e.push_str("a");
    xs.push(Entry { tag: sb_e.as_str(), val: 101 });
    return xs;
}

pub fn churn_strings(n: I64) -> I64 uses [] {
    let mut trash: List<Str> = List::new();
    for i in 0_i64..20_i64 {
        let s: Str = format("noise-{}", i);
        trash.push(s);
    }
    return n + I64::try_from(trash.len()).unwrap_or(0);
}

pub fn verify_pinned(xs: List<Str>, m: Map<Str, I64>, es: List<Entry>) -> I64 uses [] {
    let s0: Str = match xs.get(0_u64) { Option::Some(s) => s, Option::None => "" };
    let s1: Str = match xs.get(1_u64) { Option::Some(s) => s, Option::None => "" };
    let mv: I64 = match m.get("key-x") { Option::Some(v) => v, Option::None => -1 };
    let e0: Str = match es.get(0_u64) {
        Option::Some(e) => e.tag,
        Option::None => "",
    };
    if s0 == "alpha-1" && s1 == "beta-2" && mv == 77 && e0 == "ent-a" {
        return 1;
    }
    return 0;
}

fn main() -> I64 uses [] { return 0; }
"#;
    let ver_gc = compile_verified("gc_cross.jian", gc_src);
    let mut vm_gc = Vm::new(
        ver_gc,
        VmConfig {
            hot_heap_mode: HotHeapMode::IncrementalGc {
                max_step_us: 100,
                alloc_trigger_bytes: 256,
            },
            ..VmConfig::default()
        },
    )
    .unwrap();
    let h_list = match vm_gc.call_by_name("make_list", &[], &mut host).unwrap() {
        HostVal::HotHandle(h) => h,
        other => panic!("expected HotHandle, got {other:?}"),
    };
    vm_gc.pin_hot_root(h_list).unwrap();
    let h_map = match vm_gc.call_by_name("make_map", &[], &mut host).unwrap() {
        HostVal::HotHandle(h) => h,
        other => panic!("expected HotHandle, got {other:?}"),
    };
    vm_gc.pin_hot_root(h_map).unwrap();
    let h_ents = match vm_gc.call_by_name("make_entries", &[], &mut host).unwrap() {
        HostVal::HotHandle(h) => h,
        other => panic!("expected HotHandle, got {other:?}"),
    };
    vm_gc.pin_hot_root(h_ents).unwrap();

    for i in 0..50i64 {
        let _ = vm_gc
            .call_by_name("churn_strings", &[VmArg::Val(HostVal::I64(i))], &mut host)
            .unwrap();
    }
    vm_gc.step_hot_gc(true);
    let ok = vm_gc
        .call_by_name(
            "verify_pinned",
            &[
                VmArg::Val(HostVal::HotHandle(h_list)),
                VmArg::Val(HostVal::HotHandle(h_map)),
                VmArg::Val(HostVal::HotHandle(h_ents)),
            ],
            &mut host,
        )
        .unwrap();
    assert_eq!(ok, HostVal::I64(1));
    let gc_st = vm_gc.hot_heap_stats();
    assert!(gc_st.gc_cycles_completed >= 1);
    assert!(
        gc_st.max_gc_step_us <= 100,
        "incremental gc step exceeded 100us: {}",
        gc_st.max_gc_step_us
    );
    assert!(vm_gc.unpin_hot_root(h_list));
    assert!(vm_gc.unpin_hot_root(h_map));
    assert!(vm_gc.unpin_hot_root(h_ents));
    vm_gc.step_hot_gc(true);
    assert_eq!(vm_gc.hot_heap_stats().live_objects, 0);

    // 3. commit_hotfix 后断言旧 HotHeap 彻底清空
    let base_src = "pub fn base_fn() -> I64 uses [] { return 1; }\nfn main() -> I64 uses [] { return 0; }\n";
    let base_ver = compile_verified("base.jian", base_src);
    let hf_src = r#"
hotfix module;
import std::hot::{ List };

pub fn keep_pin() -> List<I64> uses [] {
    let mut xs: List<I64> = List::new();
    xs.push(42);
    return xs;
}
"#;
    let (hf_jbc, _) = compile_hotfix_source_to_jbc("hf.jian", hf_src).unwrap();
    let pack = jian_vm::hotfix_pack::encode_hotfix_pack(1, "app", &hf_jbc, None).unwrap();
    let prepared = jian_vm::vm_hotfix::PreparedHotfix::prepare(
        &pack,
        &jian_vm::hotfix_pack::HotfixTrustPolicy::AllowUnsignedDev,
        Some("app"),
        &base_ver,
        &jian_vm::hotfix_pack::HotfixAbiPolicy::Any,
        None,
    )
    .unwrap();
    let mut swap_vm = Vm::new(
        base_ver.clone(),
        VmConfig {
            hot_heap_mode: HotHeapMode::IncrementalGc {
                max_step_us: 100,
                alloc_trigger_bytes: 1024,
            },
            ..VmConfig::default()
        },
    )
    .unwrap();
    swap_vm.commit_hotfix(prepared, 0).unwrap();
    let pinned_h = match swap_vm.call_by_name("keep_pin", &[], &mut host).unwrap() {
        HostVal::HotHandle(h) => h,
        other => panic!("expected HotHandle, got {other:?}"),
    };
    swap_vm.pin_hot_root(pinned_h).unwrap();
    assert!(swap_vm.hot_heap_stats().live_objects >= 1);

    let pack2 = jian_vm::hotfix_pack::encode_hotfix_pack(2, "app", &hf_jbc, None).unwrap();
    let prepared2 = jian_vm::vm_hotfix::PreparedHotfix::prepare(
        &pack2,
        &jian_vm::hotfix_pack::HotfixTrustPolicy::AllowUnsignedDev,
        Some("app"),
        &base_ver,
        &jian_vm::hotfix_pack::HotfixAbiPolicy::Any,
        None,
    )
    .unwrap();
    swap_vm.commit_hotfix(prepared2, 0).unwrap();
    let after = swap_vm.hot_heap_stats();
    assert_eq!(after.live_objects, 0);
    assert_eq!(after.bytes_used, 0);
}

// ==================== T4-09：Tier-1 JIT、协程与三色增量 GC 精确根保护 ====================

#[test]
fn t4_09_tier1_jit_coro_and_tri_color_incremental_gc_roots() {
    // ①②③ 精确根保护 + Enum::Int 伪装位模式 + 读出屏障 + Sweeping 游标新分配保护
    let gc_torture_src = r#"
hotfix module;
import std::hot::{ List };

@derive(Clone, Eq, Debug)
enum TaggedVal {
    Int(I64),
    Hot(List<I64>),
}

fn tier0_sub(n: I64) -> I64 uses [] {
    let mut tmp: List<I64> = List::new();
    for i in 0_i64..n {
        tmp.push(i);
    }
    return I64::try_from(tmp.len()).unwrap_or(0);
}

pub fn jit_gc_roots_and_barriers() -> I64 uses [] {
    // 活根 1：硬件寄存器持有的 List<I64>
    let mut live_reg: List<I64> = List::new();
    live_reg.push(111);
    live_reg.push(222);

    // 活根 2 & 3：Option<List<I64>> 与 Enum 栈槽 + 伪装与句柄位模式同值的整数 (1 << 32)
    let mut live_in_opt: List<I64> = List::new();
    live_in_opt.push(333);
    let opt_slot: Option<List<I64>> = Option::Some(live_in_opt);
    let disguised_int: TaggedVal = TaggedVal::Int(4294967296_i64);
    let mut live_in_enum_list: List<I64> = List::new();
    live_in_enum_list.push(444);
    let enum_slot: TaggedVal = TaggedVal::Hot(live_in_enum_list);

    // 读出屏障验证准备：outer 持有 40 个子列表以保证 Marking 需要多步穿行
    let mut outer: List<List<I64>> = List::new();
    for i in 0_i64..40_i64 {
        let mut sub: List<I64> = List::new();
        sub.push(1000 + i);
        outer.push(sub);
    }
    // 制造大量垃圾并嵌套调用回退 Tier-0 的子函数，触发 Marking -> Sweeping
    for round in 0_i64..30_i64 {
        let mut trash: List<I64> = List::new();
        trash.push(round);
        let _sub_res: I64 = tier0_sub(8);
    }

    // Marking/Sweeping 期间执行 pop() + clear()，验证读出屏障保活 inner
    let popped_inner: List<I64> = match outer.pop() {
        Option::Some(v) => v,
        Option::None => List::new(),
    };
    outer.clear();

    // Sweeping 游标前后新分配对象均不能被误杀，且回收后 Black 正确复位
    let mut after_alloc_1: List<I64> = List::new();
    after_alloc_1.push(555);
    for k in 0_i64..45_i64 {
        let mut sweep_noise: List<I64> = List::new();
        sweep_noise.push(k);
    }
    let mut after_alloc_2: List<I64> = List::new();
    after_alloc_2.push(666);

    let v_reg: I64 = match live_reg.get(1_u64) { Option::Some(x) => x, Option::None => -1 };
    let v_opt: I64 = match opt_slot {
        Option::Some(xs) => match xs.get(0_u64) { Option::Some(x) => x, Option::None => -1 },
        Option::None => -1,
    };
    let v_disg: I64 = match disguised_int {
        TaggedVal::Int(n) => if n == 4294967296_i64 { 42 } else { -1 },
        TaggedVal::Hot(_) => -1,
    };
    let v_enum: I64 = match enum_slot {
        TaggedVal::Int(_) => -1,
        TaggedVal::Hot(xs) => match xs.get(0_u64) { Option::Some(x) => x, Option::None => -1 },
    };
    let v_pop: I64 = match popped_inner.get(0_u64) { Option::Some(x) => x, Option::None => -1 };
    let v_a1: I64 = match after_alloc_1.get(0_u64) { Option::Some(x) => x, Option::None => -1 };
    let v_a2: I64 = match after_alloc_2.get(0_u64) { Option::Some(x) => x, Option::None => -1 };

    if v_reg == 222 && v_opt == 333 && v_disg == 42 && v_enum == 444 && v_pop == 1039 && v_a1 == 555 && v_a2 == 666 {
        return 1;
    }
    return 0;
}

fn main() -> I64 uses [] {
    return jit_gc_roots_and_barriers();
}
"#;
    let ver = compile_verified("t4_09_gc.jian", gc_torture_src);

    // Tier-0 模式验证（max_step_us: 0 强制步进切分 Marking 与 Sweeping）
    let gc_cfg = VmConfig {
        hot_heap_mode: HotHeapMode::IncrementalGc {
            max_step_us: 0,
            alloc_trigger_bytes: 128,
        },
        ..VmConfig::default()
    };
    let mut vm0 = Vm::new(ver.clone(), gc_cfg.clone()).unwrap();
    let mut host0 = CaptureHost::new();
    let r0 = vm0.call_by_name("jit_gc_roots_and_barriers", &[], &mut host0).unwrap();
    assert_eq!(r0, HostVal::I64(1));
    assert!(vm0.hot_heap_stats().gc_cycles_completed >= 1);

    // Tier-1 JitEager + 部分回退 Tier-0 子调用验证（仅编译外层调用者，使 tier0_sub 走 Tier-0 回退路径）
    #[cfg(feature = "jit")]
    {
        use jian::jit_hook::Tier1Engine;
        let caller_id = ver
            .module()
            .functions
            .iter()
            .position(|f| f.name == "jit_gc_roots_and_barriers")
            .unwrap();
        let mut cfg1 = gc_cfg.clone();
        cfg1.exec_tier = ExecutionTier::JitEager;
        let mut vm1 = Vm::new(ver.clone(), cfg1).unwrap();
        let eng = CraneliftJitEngine::new_lazy(&ver).unwrap();
        assert!(eng.ensure_compiled(&ver, caller_id).unwrap());
        vm1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let mut host1 = CaptureHost::new();
        let r1 = vm1.call_by_name("jit_gc_roots_and_barriers", &[], &mut host1).unwrap();
        assert_eq!(r1, HostVal::I64(1));
        assert!(vm1.hot_heap_stats().gc_cycles_completed >= 1);
        vm1.step_hot_gc(true);
        assert_eq!(vm1.hot_heap_stats().live_objects, 0);
    }

    // ④ 运行中 async fn 协程（含外层 AwaitCall 帧）在 IncrementalGc 下的精确根存活验证
    let coro_src = r#"
hotfix module;
import std::hot::{ List };

effect Io {
    async fn wait_tick(x: I64) -> I64;
}

async fn child_async(seed: I64) -> I64 uses [Io] {
    let mut child_list: List<I64> = List::new();
    child_list.push(seed);
    let w: I64 = await Io.wait_tick(seed);
    let v: I64 = match child_list.get(0_u64) { Option::Some(x) => x, Option::None => -1 };
    return v + w;
}

fn alloc_garbage_lists() -> I64 uses [] {
    for g in 0_i64..40_i64 {
        let mut garbage: List<I64> = List::new();
        garbage.push(g);
    }
    return 0;
}

pub async fn parent_async() -> I64 uses [Io] {
    let mut outer_keep: List<I64> = List::new();
    outer_keep.push(700);
    let _g: I64 = alloc_garbage_lists();
    let c_res: I64 = await child_async(12);
    let kept: I64 = match outer_keep.get(0_u64) { Option::Some(x) => x, Option::None => -1 };
    return kept + c_res;
}
"#;
    let ver_coro = compile_verified("t4_09_coro.jian", coro_src);
    let run_coro_case = |use_jit: bool| {
        let mut cfg = VmConfig {
            hot_heap_mode: HotHeapMode::IncrementalGc {
                max_step_us: 100,
                alloc_trigger_bytes: 128,
            },
            ..VmConfig::default()
        };
        if use_jit {
            cfg.exec_tier = ExecutionTier::JitEager;
        }
        let mut vm = Vm::new(ver_coro.clone(), cfg).unwrap();
        #[cfg(feature = "jit")]
        if use_jit {
            let eng = CraneliftJitEngine::compile_all_eager(&ver_coro).unwrap();
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
        #[cfg(not(feature = "jit"))]
        let _ = use_jit;

        let mut ah = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Pending(99)]);
        let step1 = vm.spawn_coro_by_name("parent_async", &[], &mut ah).unwrap();
        let coro = match step1 {
            CoroStep::Pending { coro, .. } => coro,
            other => panic!("expected Pending, got {other:?}"),
        };
        // 协程挂起期间主动全量 GC：必须保留 outer_keep 与 child_list，并清理循环垃圾
        vm.step_hot_gc(true);
        let live_while_suspended = vm.hot_heap_stats().live_objects;
        assert_eq!(live_while_suspended, 2, "only outer_keep and child_list should stay alive");

        let step2 = vm.resume_coro(coro, Ok(HostVal::I64(8)), &mut ah).unwrap();
        assert_eq!(step2, CoroStep::Ready(HostVal::I64(720)));
        vm.step_hot_gc(true);
        assert_eq!(vm.hot_heap_stats().live_objects, 0);
    };
    run_coro_case(false);
    #[cfg(feature = "jit")]
    run_coro_case(true);
}

// ==================== T4-10：恶意 Json 防炸弹、工作量 Fuel 对拍与冷路径 L4 零分配 ====================

#[test]
fn t4_10_malicious_json_bomb_fuel_parity_and_l4_zero_alloc() {
    // 1. 循环构造超 64 层 Json 树被静默/false 拒绝；Json::parse 超 64 层拒绝
    let depth_src = r#"
hotfix module;
import std::hot::{ Json, StrBuf };

fn main() -> I64 uses [] {
    let mut sb_l: StrBuf = StrBuf::new();
    let mut sb_r: StrBuf = StrBuf::new();
    for i in 0_i64..70_i64 {
        sb_l.push_byte(91_u8);
        sb_r.push_byte(93_u8);
    }
    let deep: Str = format("{}{}", sb_l.as_str(), sb_r.as_str());
    let parsed_bad: Bool = match Json::parse(deep) {
        Result::Ok(_) => false,
        Result::Err(_) => true,
    };
    if !parsed_bad {
        return 1;
    }

    let mut cur: Json = Json::int(1);
    let mut blocked_at: I64 = -1;
    for d in 0_i64..70_i64 {
        let mut parent: Json = Json::array();
        let ok: Bool = parent.push(cur);
        if !ok {
            blocked_at = d;
            cur = parent;
            return blocked_at;
        }
        cur = parent;
    }
    return 0;
}
"#;
    let (d_code, _, _) = run_vm_main_with_cfg(depth_src, VmConfig::default());
    assert_eq!(d_code, 64, "nested Json depth > 64 must be rejected at depth 64");

    // 2. 手造 .jbc 执行 HotJsonOp::Push(r0, r0) 自追加倍增炸弹 -> 必须触发 HotHeapOom
    let self_push_jbc = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HAS_MAIN,
        entry_fn_id: 0,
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
                canonical_name: "Bool".to_string(),
                kind: LayoutKind::Bool,
                size: 1,
                align: 1,
                flags: layout_flags::POD_BITWISE_EQ,
            },
            TypeLayout {
                canonical_name: "std::hot::Json".to_string(),
                kind: LayoutKind::HotJson,
                size: 8,
                align: 8,
                flags: layout_flags::CONTAINS_HOT_HANDLE,
            },
        ],
        cold_schemas: Vec::new(),
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "main".to_string(),
            file: "json_bomb.jian".to_string(),
            module_kind: ModuleKind::Hotfix,
            fn_flags: fn_flags::IS_HOTFIX,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types: vec![RegTy::HotHandle(2), RegTy::Bool, RegTy::I64],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_rrr(Opcode::HotNew, HotNewKind::JsonArray as u8, 0, 0, 0),
                // pc=1: Push(r0, r0) 自追加倍增，每次翻倍直至命中 HotHeapOom
                enc_rrr(Opcode::HotJsonOp, HotJsonOp::Push as u8, 1, 0, 0),
                enc_ri(Opcode::Jmp, 0, 0, (-2i32) as u32),
                enc_ri(Opcode::ConstI32Sign, 0, 2, 0),
                enc_rrr(Opcode::Ret, 0, 0, 2, 0),
            ],
            line_table: Vec::new(),
        }],
    };
    let bomb_bytes = encode_jbc(&self_push_jbc).unwrap();
    let bomb_ver = verify_jbc_bytes("json_bomb.jbc", &bomb_bytes).unwrap();
    let mut bomb_vm = Vm::new(
        bomb_ver,
        VmConfig {
            max_hot_heap_bytes: 4096,
            ..VmConfig::default()
        },
    )
    .unwrap();
    let err = bomb_vm.run_main(&mut CaptureHost::new()).unwrap_err();
    assert_eq!(err.trap, VmTrap::HotHeapOom);

    // 3. 小 Fuel 下大 List 克隆在 Tier-0 与 Tier-1 JIT 同点触发 OutOfFuel
    let fuel_src = r#"
hotfix module;
import std::hot::{ List };

pub fn clone_big() -> I64 uses [] {
    let mut big: List<I64> = List::new();
    for i in 0_i64..200_i64 {
        big.push(i);
    }
    let cloned: List<I64> = big.clone();
    return I64::try_from(cloned.len()).unwrap_or(0);
}

fn main() -> I64 uses [] { return clone_big(); }
"#;
    let ver_fuel = compile_verified("fuel_clone.jian", fuel_src);
    let fuel_cfg = VmConfig {
        fuel_limit: Some(250),
        ..VmConfig::default()
    };
    let mut vm_f0 = Vm::new(ver_fuel.clone(), fuel_cfg.clone()).unwrap();
    let e0: VmTrapError = vm_f0.run_main(&mut CaptureHost::new()).unwrap_err();
    assert_eq!(e0.trap, VmTrap::OutOfFuel);

    #[cfg(feature = "jit")]
    {
        let mut cfg_f1 = fuel_cfg;
        cfg_f1.exec_tier = ExecutionTier::JitEager;
        let mut vm_f1 = Vm::new(ver_fuel.clone(), cfg_f1).unwrap();
        let eng = CraneliftJitEngine::compile_all_eager(&ver_fuel).unwrap();
        vm_f1.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        let e1: VmTrapError = vm_f1.run_main(&mut CaptureHost::new()).unwrap_err();
        assert_eq!(e1.trap, VmTrap::OutOfFuel);
        assert_eq!(e0.backtrace, e1.backtrace);
    }

    // 4. L4 冷路径零堆分配回归（连续 1,000 次冷调用 alloc_calls == 0）
    let cold_src = r#"
pub fn cold_sum(n: I64) -> I64 uses [] {
    let mut acc: I64 = 0;
    for i in 0_i64..n {
        acc = acc + i;
    }
    return acc;
}
fn main() -> I64 uses [] { return cold_sum(100); }
"#;
    let cold_ver = compile_verified("cold_l4.jian", cold_src);
    let mut cold_vm = Vm::new(cold_ver, VmConfig::default()).unwrap();
    let mut cold_host = CaptureHost::new();
    // 预热消除一次懒初始化
    assert_eq!(
        cold_vm
            .call_by_name("cold_sum", &[VmArg::Val(HostVal::I64(100))], &mut cold_host)
            .unwrap(),
        HostVal::I64(4950)
    );
    let (_, allocs) = measure_allocs(|| {
        for _ in 0..1_000 {
            let r = cold_vm
                .call_by_name("cold_sum", &[VmArg::Val(HostVal::I64(100))], &mut cold_host)
                .unwrap();
            assert_eq!(r, HostVal::I64(4950));
        }
    });
    assert_eq!(allocs, 0, "cold path L4 must perform 0 heap allocations, got {allocs}");
}

// ==================== T4-11：UI 快照核验、disasm v0.4 与 L2 std::hot 差分对拍 ====================

#[test]
fn t4_11_disasm_v04_and_l2_std_hot_differential_parity() {
    // 1. 核验 Step 4 UI 双语负例黄金快照存在（实际匹配由 ui_harness 校验）
    let ui_fail = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ui/fail");
    for stem in [
        "47_std_hot_requires_hotfix",
        "48_std_hot_forbidden_elem",
        "49_std_hot_unhashable_key",
        "50_std_hot_forbidden_in_pure",
    ] {
        assert!(ui_fail.join(format!("{stem}.jian")).exists(), "missing {stem}.jian");
        assert!(ui_fail.join(format!("{stem}.zh.stderr")).exists(), "missing {stem}.zh.stderr");
        assert!(ui_fail.join(format!("{stem}.en.stderr")).exists(), "missing {stem}.en.stderr");
    }

    // 2. 编译覆盖全部 0xB0..=0xBB 热堆指令集的模块并验证 `disasm_module` v0.4 输出
    let all_ops_src = r#"
hotfix module;
import std::hot::{ StrBuf, List, Map, Set, Json };

@derive(Clone, Eq, Debug)
struct Wrap {
    xs: List<I64>,
}

fn step_ops() -> I64 uses [] {
    let mut sb: StrBuf = StrBuf::new();
    sb.push_str("a");
    let mut xs: List<I64> = List::new();
    xs.push(1);
    let mut xs2: List<I64> = xs.clone();
    let eq_list: Bool = xs == xs2;
    let w1: Wrap = Wrap { xs: xs };
    let w2: Wrap = w1.clone();
    let _eq_w: Bool = w1 == w2;
    let _n: U64 = xs2.len();
    xs2.clear();

    let mut mp: Map<Str, I64> = Map::new();
    let _om: Option<I64> = mp.insert("k", 1);
    let mut st: Set<I64> = Set::new();
    let _os: Bool = st.insert(9);
    let mut js: Json = Json::array();
    let _oj: Bool = js.push(Json::int(7));
    for i in 0_i64..4_i64 {
        let mut tmp: List<I64> = List::new();
        tmp.push(i);
    }
    if eq_list {
        return 1;
    }
    return 0;
}

fn main() -> I64 uses [] {
    return step_ops();
}
"#;
    let ver_ops = compile_verified("disasm_v04.jian", all_ops_src);
    let txt = disasm_module(ver_ops.module());
    assert!(txt.contains("JBC v0.4"), "disasm header missing JBC v0.4:\n{txt}");
    for op_name in [
        "HotNew",
        "HotClone",
        "HotCloneAgg",
        "HotLen",
        "HotClear",
        "HotStrBufOp",
        "HotListOp",
        "HotMapOp",
        "HotSetOp",
        "HotJsonOp",
        "HotEq",
    ] {
        assert!(txt.contains(op_name), "disasm missing {op_name}");
    }
    // 同步构造一条包含全部 0xB0..=0xBB 的合成模块验证 `HotGcSafepoint` 反汇编
    let mut m_safepoint = ver_ops.module().clone();
    m_safepoint.functions[0].code.insert(0, enc_call(Opcode::HotGcSafepoint, 0, 0, 0));
    let txt_sp = disasm_module(&m_safepoint);
    assert!(txt_sp.contains("HotGcSafepoint"));

    // 3. L2 随机 std::hot 程序 Tier-0 vs Tier-1 JIT 差分对拍（确定性种子生成多组组合程序）
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for round in 0..20usize {
        let a = (next_u64() % 50) as i64;
        let b = (next_u64() % 30) as i64 + 1;
        let c = (next_u64() % 17) as i64;
        let prog = format!(
            r#"
hotfix module;
import std::hot::{{ StrBuf, List, Map, Set, Json }};

@derive(Clone, Eq, Debug)
struct StateBag {{
    xs: List<I64>,
    tag: Str,
}}

fn main() -> I64 uses [Console] {{
    let mut sb: StrBuf = StrBuf::from_str("r{round}");
    sb.push_byte(58_u8);
    let mut xs: List<I64> = List::new();
    for i in 0_i64..{b}_i64 {{
        xs.push(i + {a});
    }}
    let mut bag: StateBag = StateBag {{ xs: xs, tag: sb.as_str() }};
    let mut bag2: StateBag = bag.clone();
    bag2.xs.push({c});
    let eq_before: Bool = bag == bag2;

    let mut mp: Map<Str, I64> = Map::new();
    let _m1: Option<I64> = mp.insert("sum", bag2.xs.iter().sum());
    let _m2: Option<I64> = mp.insert("cnt", I64::try_from(bag.xs.len()).unwrap_or(0));

    let mut st: Set<I64> = Set::new();
    let _s1: Bool = st.insert({a});
    let _s2: Bool = st.insert({c});

    let mut js: Json = Json::object();
    let _j1: Bool = js.set_field("tag", Json::str(bag.tag));
    let _j2: Bool = js.set_field("eq", Json::bool(eq_before));
    let _p: I64 = Console.println(js.stringify());

    let sum_v: I64 = match mp.get("sum") {{ Option::Some(v) => v, Option::None => -1 }};
    let cnt_v: I64 = match mp.get("cnt") {{ Option::Some(v) => v, Option::None => -1 }};
    return sum_v + cnt_v + I64::try_from(st.len()).unwrap_or(0);
}}
"#
        );
        let (code0, out0, _) = run_vm_main_with_cfg(&prog, VmConfig::default());
        #[cfg(feature = "jit")]
        {
            let (code1, out1, _) = run_jit_main_with_cfg(&prog, VmConfig::default());
            assert_eq!(code0, code1, "round {round} Tier-0 vs Tier-1 return divergence");
            assert_eq!(out0, out1, "round {round} Tier-0 vs Tier-1 stdout divergence");
        }
        #[cfg(not(feature = "jit"))]
        {
            assert!(code0 >= 0 && !out0.is_empty());
        }
    }
}

// ==================== 回归测试：HotNew 实参落入 r0 时不得被静默置零 ====================

#[test]
fn t4_18_hot_new_r0_argument_regression() {
    let src = r#"
hotfix module;
import std::hot::{ Json, List, StrBuf };

fn json_int_first() -> I64 uses [] {
    let j: Json = Json::int(42);
    return match j.as_i64() { Option::Some(v) => v, Option::None => -1 };
}

fn json_bool_first() -> Bool uses [] {
    let j: Json = Json::bool(true);
    return match j.as_bool() { Option::Some(v) => v, Option::None => false };
}

fn json_str_first() -> Str uses [] {
    let j: Json = Json::str("hello");
    return match j.as_str() { Option::Some(v) => v, Option::None => "" };
}

fn strbuf_from_str_first() -> Str uses [] {
    let sb: StrBuf = StrBuf::from_str("abc");
    return sb.as_str();
}

fn list_with_cap_first() -> U64 uses [] {
    let mut xs: List<I64> = List::with_cap(4_u64);
    xs.push(99);
    return xs.len();
}

fn main() -> I64 uses [] {
    let i: I64 = json_int_first();
    let b: Bool = json_bool_first();
    let s1: Str = json_str_first();
    let s2: Str = strbuf_from_str_first();
    let n: U64 = list_with_cap_first();
    if i == 42 && b && s1 == "hello" && s2 == "abc" && n == 1_u64 {
        return 1;
    }
    return 0;
}
"#;

    let (code0, _, _) = run_vm_main_with_cfg(src, VmConfig::default());
    assert_eq!(code0, 1, "Tier-0 VM: HotNew 实参在 r0 时被错误丢弃");

    #[cfg(feature = "jit")]
    {
        let (code1, _, _) = run_jit_main_with_cfg(src, VmConfig::default());
        assert_eq!(code1, 1, "Tier-1 JIT: HotNew 实参在 r0 时被错误丢弃");
    }
}
