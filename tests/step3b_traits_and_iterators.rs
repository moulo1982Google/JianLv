//! Step 3B Phase B 集成测试套件：支柱 1（`trait`/`impl`/受限单态化 `T1-01..T1-14`）
//! 与支柱 2（双层惰性 `Iterator` `T2-01..T2-10`）。

use jian::diag::{Diagnostic, Severity};
use jian::i18n::{Locale, MessageCatalog};
use jian::jbc::Opcode;
use jian::jbc_verify::verify_jbc_bytes;
use jian::pkg::ResolveOptions;
use jian::vm::{CaptureHost, CoroStep, HostVal, Vm, VmConfig, VmTrap, VmTrapError};
use jian::{
    check_project, check_source, compile_to_jbc, compile_to_jbc_with_cache_dir, run_source_on_vm,
    VmRunError,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

// ==================== T2-08 线程局部零堆分配统计器 ====================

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
        "jian_step3b_b_{tag}_{}_{id}",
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

fn run_ok_with_warnings(src: &str) -> (i64, Vec<Diagnostic>) {
    let mut host = CaptureHost::new();
    match run_source_on_vm("test.jian", src, VmConfig::default(), &mut host) {
        Ok((code, warns)) => (code, warns),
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

// ==================== 支柱 1：trait / impl / 受限单态化 (T1-01 ~ T1-14) ====================

#[test]
fn t1_01_trait_assoc_type_ref_mut_static_struct_enum_state() {
    let src = r#"
state Ledger {
    pub balance: I64,
}

struct Wallet {
    coins: I64,
}

enum Ticket {
    Empty,
    Paid(I64),
}

trait Accountable {
    type Out;
    fn score(self) -> Self::Out uses [];
    fn add_bonus(mut self, d: I64) -> I64 uses [];
    fn zero_out() -> Self::Out uses [];
}

impl Accountable for Wallet {
    type Out = I64;
    fn score(self) -> I64 uses [] {
        return self.coins * 2;
    }
    fn add_bonus(mut self, d: I64) -> I64 uses [] {
        self.coins = self.coins + d;
        return self.coins;
    }
    fn zero_out() -> I64 uses [] {
        return 0;
    }
}

impl Accountable for Ticket {
    type Out = I64;
    fn score(self) -> I64 uses [] {
        return match self {
            Ticket::Empty => 0,
            Ticket::Paid(v) => v + 10,
        };
    }
    fn add_bonus(mut self, d: I64) -> I64 uses [] {
        let cur: I64 = match self {
            Ticket::Empty => 0,
            Ticket::Paid(v) => v,
        };
        self = Ticket::Paid(cur + d);
        return cur + d;
    }
    fn zero_out() -> I64 uses [] {
        return 1;
    }
}

impl Accountable for Ledger {
    type Out = I64;
    fn score(self) -> I64 uses [] {
        return self.balance;
    }
    fn add_bonus(mut self, d: I64) -> I64 uses [] {
        self.balance = self.balance + d;
        return self.balance;
    }
    fn zero_out() -> I64 uses [] {
        return 2;
    }
}

fn main() -> I64 uses [] {
    let mut w: Wallet = Wallet { coins: 10 };
    let w1: I64 = w.add_bonus(5);
    let w2: I64 = w.score();
    let mut t: Ticket = Ticket::Paid(7);
    let t1: I64 = t.add_bonus(3);
    let t2: I64 = t.score();
    let mut lg: Ledger = Ledger { balance: 100 };
    let l1: I64 = lg.add_bonus(20);
    let l2: I64 = lg.score();
    let z: I64 = Wallet::zero_out() + Ticket::zero_out() + Ledger::zero_out();
    // 15 + 30 + 10 + 20 + 120 + 120 + 3 = 318
    return w1 + w2 + t1 + t2 + l1 + l2 + z;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 318);
}

#[test]
fn t1_02_uses_upper_bound_subset_law_and_with_interception() {
    let src = r#"
effect Log {
    fn emit(code: I64) -> I64;
}

trait Worker {
    fn run(self) -> I64 uses [Console, Log];
}

struct Loud {
    v: I64,
}

struct Quiet {
    v: I64,
}

impl Worker for Loud {
    fn run(self) -> I64 uses [Log] {
        return Log.emit(self.v);
    }
}

impl Worker for Quiet {
    fn run(self) -> I64 uses [] {
        return self.v * 10;
    }
}

fn invoke<T: Worker>(x: T) -> I64 uses [Console, Log] {
    return x.run();
}

fn main() -> I64 uses [Console] {
    let out: I64 = with Log {
        fn emit(code: I64) -> I64 {
            return code + 100;
        }
    } in {
        let a: I64 = invoke(Loud { v: 7 });
        let b: I64 = invoke(Quiet { v: 3 });
        a + b
    };
    return out;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 137);
}

#[test]
fn t1_03_scalar_mut_self_lvalue_writeback_and_rvalue() {
    let src = r#"
trait Accum {
    fn bump(mut self, delta: I64) -> I64 uses [];
    fn peek(self) -> I64 uses [];
}

impl Accum for I64 {
    fn bump(mut self, delta: I64) -> I64 uses [] {
        self = self + delta;
        return self;
    }
    fn peek(self) -> I64 uses [] {
        return self;
    }
}

fn main() -> I64 uses [] {
    let mut x: I64 = 10;
    let r1: I64 = x.bump(5);
    let r2: I64 = Accum::bump(x, 7);
    let r3: I64 = (100_i64).bump(1);
    let p: I64 = Accum::peek(x);
    // x = 22, r1 = 15, r2 = 22, r3 = 101, p = 22 => 182
    return x + r1 + r2 + r3 + p;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 182);
}

#[test]
fn t1_04_generics_turbofish_comparison_regression_and_ufcs() {
    let src = r#"
trait Transform {
    type Out;
    fn apply(self) -> Self::Out uses [];
}

trait Alpha {
    fn tag(self) -> I64 uses [];
}

trait Beta {
    fn tag(self) -> I64 uses [];
}

struct Boxed {
    v: I64,
}

impl Transform for Boxed {
    type Out = I64;
    fn apply(self) -> I64 uses [] {
        return self.v * 3;
    }
}

impl Alpha for Boxed {
    fn tag(self) -> I64 uses [] {
        return self.v + 1;
    }
}

impl Beta for Boxed {
    fn tag(self) -> I64 uses [] {
        return self.v + 2;
    }
}

fn run_one<T: Transform>(x: T) -> T::Out uses [] {
    return x.apply();
}

fn combine<A: Alpha, B: Beta>(a: A, b: B) -> I64 uses [] {
    return a.tag() + b.tag();
}

fn outer(p: Bool, q: Bool) -> I64 uses [] {
    if p && q {
        return 1;
    }
    return 0;
}

fn main() -> I64 uses [] {
    let b: Boxed = Boxed { v: 10 };
    let v1: I64 = run_one::<Boxed>(b);
    let v2: I64 = combine::<Boxed, Boxed>(Boxed { v: 4 }, Boxed { v: 5 });
    // UFCS 消歧且不消费只读 self
    let u1: I64 = Alpha::tag(b);
    let u2: I64 = Beta::tag(b);
    // 多参比较不误判为泛型 Turbofish
    let cmp_ok: I64 = outer(1 < 2, 10 > (3 + 4));
    // 30 + (5 + 7) + 11 + 12 + 1 = 66
    return v1 + v2 + u1 + u2 + cmp_ok;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 66);
}

#[test]
fn t1_05_trait_effect_and_reads_superset_rejected() {
    assert_err(
        r#"
trait PureOp {
    fn work(self) -> I64 uses [];
}
struct S { v: I64 }
impl PureOp for S {
    fn work(self) -> I64 uses [Console] {
        return self.v;
    }
}
fn main() -> I64 uses [] { return 0; }
"#,
        "E_TRAIT_EFFECT_SUPERSET",
    );

    assert_err(
        r#"
state Vault { pub x: I64 }
trait Reader {
    fn read_it(self) -> I64 uses [];
}
struct S { v: I64 }
impl Reader for S {
    fn read_it(self) -> I64 reads [Vault] uses [] {
        return self.v;
    }
}
fn main() -> I64 uses [] { return 0; }
"#,
        "E_TRAIT_READS_SUPERSET",
    );
}

#[test]
fn t1_06_trait_forbidden_syntax_qualifiers_and_pub_impl() {
    // 继承 trait
    assert_err(
        r#"
trait A { fn f(self) -> I64 uses []; }
trait B: A { fn g(self) -> I64 uses []; }
"#,
        "E_TRAIT_SYNTAX_FORBIDDEN",
    );
    // 泛型 trait
    assert_err(
        r#"
trait Boxed<T> { fn get(self) -> I64 uses []; }
"#,
        "E_TRAIT_SYNTAX_FORBIDDEN",
    );
    // GAT
    assert_err(
        r#"
trait Bad {
    type Item<T>;
    fn f(self) -> I64 uses [];
}
"#,
        "E_TRAIT_SYNTAX_FORBIDDEN",
    );
    // 无界泛型函数参数
    assert_err(
        r#"
fn id<T>(x: T) -> T uses [] { return x; }
"#,
        "E_TRAIT_SYNTAX_FORBIDDEN",
    );
    // 多边界 T: A + B
    assert_err(
        r#"
trait A { fn a(self) -> I64 uses []; }
trait B { fn b(self) -> I64 uses []; }
fn f<T: A + B>(x: T) -> I64 uses [] { return 0; }
"#,
        "E_TRAIT_SYNTAX_FORBIDDEN",
    );
    // async / const trait method
    assert_err(
        r#"
trait BadAsync {
    async fn run(self) -> I64 uses [];
}
"#,
        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN",
    );
    assert_err(
        r#"
trait BadConst {
    const fn val(self) -> I64 uses [];
}
"#,
        "E_TRAIT_METHOD_QUALIFIER_FORBIDDEN",
    );
    // pub impl
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
struct S { v: I64 }
pub impl T for S { fn f(self) -> I64 uses [] { return 0; } }
"#,
        "E_PARSE_INVALID_VISIBILITY",
    );
}

#[test]
fn t1_07_impl_target_builtin_derive_only_and_coherence() {
    // 固有 impl
    assert_err(
        r#"
struct S { v: I64 }
impl S { fn f(self) -> I64 uses [] { return self.v; } }
"#,
        "E_IMPL_REQUIRES_TRAIT",
    );
    // 禁手写 Eq / Clone / Bytes / Json
    for tr in ["Eq", "Clone", "Bytes", "Json"] {
        let src = format!(
            "struct S {{ v: I64 }}\nimpl {tr} for S {{}}\nfn main() -> I64 uses [] {{ return 0; }}\n"
        );
        assert_err(&src, "E_IMPL_BUILTIN_DERIVE_ONLY");
    }
    // 重复 impl
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
struct S { v: I64 }
impl T for S { fn f(self) -> I64 uses [] { return 1; } }
impl T for S { fn f(self) -> I64 uses [] { return 2; } }
"#,
        "E_IMPL_DUPLICATE",
    );
    // 非法目标：精化类型 / Option / Slice
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
impl T for I64<0..=10> { fn f(self) -> I64 uses [] { return 0; } }
"#,
        "E_IMPL_INVALID_TARGET",
    );
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
impl T for Option<I64> { fn f(self) -> I64 uses [] { return 0; } }
"#,
        "E_IMPL_INVALID_TARGET",
    );
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
impl T for Slice<I64> { fn f(self) -> I64 uses [] { return 0; } }
"#,
        "E_IMPL_INVALID_TARGET",
    );
}

#[test]
fn t1_08_impl_items_signature_and_method_ambiguity() {
    assert_err(
        r#"
trait T {
    fn a(self) -> I64 uses [];
    fn b(self) -> I64 uses [];
}
struct S { v: I64 }
impl T for S {
    fn a(self) -> I64 uses [] { return self.v; }
}
"#,
        "E_IMPL_MISSING_ITEM",
    );
    assert_err(
        r#"
trait T { fn a(self) -> I64 uses []; }
struct S { v: I64 }
impl T for S {
    fn a(self) -> I64 uses [] { return self.v; }
    fn extra(self) -> I64 uses [] { return 0; }
}
"#,
        "E_IMPL_UNKNOWN_ITEM",
    );
    assert_err(
        r#"
trait T { fn a(self, x: I64) -> I64 uses []; }
struct S { v: I64 }
impl T for S {
    fn a(self, x: U64) -> I64 uses [] { return self.v; }
}
"#,
        "E_IMPL_SIG_MISMATCH",
    );
    assert_err(
        r#"
trait A { fn ping(self) -> I64 uses []; }
trait B { fn ping(self) -> I64 uses []; }
struct S { v: I64 }
impl A for S { fn ping(self) -> I64 uses [] { return 1; } }
impl B for S { fn ping(self) -> I64 uses [] { return 2; } }
fn main() -> I64 uses [] {
    let s: S = S { v: 0 };
    return s.ping();
}
"#,
        "E_METHOD_AMBIGUOUS",
    );
}

#[test]
fn t1_09_move_out_of_self_immut_alias_and_refinement_invariance() {
    // 只读 self 内消费型 match self 解构 Move 子字段
    assert_err(
        r#"
state Inner { pub x: I64 }
enum Wrap {
    Has(Inner),
    Empty,
}
trait Bad {
    fn steal(self) -> Inner uses [];
}
impl Bad for Wrap {
    fn steal(self) -> Inner uses [] {
        return match self {
            Wrap::Has(inner) => inner,
            Wrap::Empty => Inner { x: 0 },
        };
    }
}
"#,
        "E_MOVE_OUT_OF_BORROWED_SELF",
    );
    // 不可变变量调 mut self
    assert_err(
        r#"
trait Bump { fn bump(mut self) -> I64 uses []; }
struct C { n: I64 }
impl Bump for C { fn bump(mut self) -> I64 uses [] { self.n = self.n + 1; return self.n; } }
fn main() -> I64 uses [] {
    let c: C = C { n: 0 };
    return c.bump();
}
"#,
        "E_ASSIGN_IMMUTABLE",
    );
    // 活跃 Slice 借用期调 mut self
    assert_err(
        r#"
trait Touch { fn touch(mut self) -> I64 uses []; }
impl Touch for Array<I64, 3> {
    fn touch(mut self) -> I64 uses [] {
        self[0_u64] = 9;
        return self[0_u64];
    }
}
fn main() -> I64 uses [] {
    let mut a: Array<I64, 3> = [1, 2, 3];
    let sl: Slice<I64> = a.as_slice();
    let _t: I64 = a.touch();
    return I64::try_from(sl.len()).unwrap_or(0);
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    // 精化左值调 mut self 静态拒绝 E_TYPE_MISMATCH
    assert_err(
        r#"
trait Bump { fn bump(mut self, d: I64) -> I64 uses []; }
impl Bump for I64 {
    fn bump(mut self, d: I64) -> I64 uses [] { self = self + d; return self; }
}
fn main() -> I64 uses [] {
    let mut x: I64<0..=10> = 5;
    return x.bump(100);
}
"#,
        "E_TYPE_MISMATCH",
    );
}

#[test]
fn t1_10_state_machine_and_hotfix_cold_isolation() {
    let sm_def = r#"
state machine Job {
    initial state Idle {}
    terminal state Done {}
    event Finish {}
    on Idle + Finish -> Done {}
}
"#;
    // SM 禁 mut self / 无 self 关联函数 / step 同名
    assert_err(
        &format!(
            "{sm_def}\ntrait BadMut {{ fn poke(mut self) -> I64 uses []; }}\nimpl BadMut for Job {{ fn poke(mut self) -> I64 uses [] {{ return 0; }} }}\n"
        ),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );
    assert_err(
        &format!(
            "{sm_def}\ntrait BadStatic {{ fn make() -> I64 uses []; }}\nimpl BadStatic for Job {{ fn make() -> I64 uses [] {{ return 0; }} }}\n"
        ),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );
    assert_err(
        &format!(
            "{sm_def}\ntrait BadName {{ fn step(self) -> I64 uses []; }}\nimpl BadName for Job {{ fn step(self) -> I64 uses [] {{ return 0; }} }}\n"
        ),
        "E_IMPL_SM_MUT_SELF_FORBIDDEN",
    );
    // hotfix 禁对 StateBlock 写 mut self
    let root = fresh_dir("hotfix_impl");
    write_file(
        &root,
        "Jian.toml",
        "[package]\nname = \"hf_demo\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root,
        "src/lib.jian",
        "pub fn dummy() -> I64 uses [] { return 0; }\n",
    );
    write_file(
        &root,
        "src/cold.jian",
        "state module;\npub state Book { pub qty: I64 }\n",
    );
    write_file(
        &root,
        "src/patch.jian",
        r#"hotfix module;
import pkg::cold as st;
trait MutBook { fn wipe(mut self) -> I64 uses []; }
impl MutBook for st::Book {
    fn wipe(mut self) -> I64 uses [] {
        self.qty = 0;
        return 0;
    }
}
"#,
    );
    let out = check_project(&root, &ResolveOptions::default()).unwrap();
    assert!(
        out.diagnostics
            .iter()
            .any(|d| d.code == "E_HOTFIX_STATEFUL" || d.code == "E_HOTFIX_MUTATES_STATE"),
        "expected hotfix cold-state mutation guard, got:\n{}",
        fmt_diags(&out.diagnostics)
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t1_11_multi_pkg_orphan_pkg_id_effect_firewall_and_visibility_leak() {
    // 1. 跨主版本兼容桶 (foo@1, foo@2) 同名异桶孤儿规则精确按 pkg_id 隔离
    let root = fresh_dir("orphan_buckets");
    write_file(
        &root,
        "foo_v1/Jian.toml",
        "[package]\nname = \"foo\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root,
        "foo_v1/src/lib.jian",
        "pub trait Ping { fn ping(self) -> I64 uses []; }\n",
    );
    write_file(
        &root,
        "bridge/Jian.toml",
        "[package]\nname = \"bridge\"\nversion = \"1.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../foo_v1\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "bridge/src/lib.jian",
        "import foo as f1;\npub fn dummy() -> I64 uses [] { return 0; }\n",
    );
    // foo@2（与 foo@1 同包名 "foo"，但 pkg_id 不同！）依赖 foo@1 并企图对内置 I64 实现 foo@1::Ping
    write_file(
        &root,
        "foo_v2/Jian.toml",
        "[package]\nname = \"foo\"\nversion = \"2.0.0\"\nkind = \"lib\"\n[dependencies]\nfoo = { path = \"../foo_v1\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root,
        "foo_v2/src/lib.jian",
        r#"import foo::Ping;
impl Ping for I64 {
    fn ping(self) -> I64 uses [] { return self; }
}
"#,
    );
    let out = check_project(&root.join("foo_v2"), &ResolveOptions::default()).unwrap();
    assert!(
        out.diagnostics.iter().any(|d| d.code == "E_IMPL_ORPHAN"),
        "expected E_IMPL_ORPHAN across same-name foo@1/foo@2 buckets, got:\n{}",
        fmt_diags(&out.diagnostics)
    );
    let _ = fs::remove_dir_all(&root);

    // 2. 依赖包仅在 impl 方法中越权使用 Console 触发 E_PKG_UNDECLARED_EFFECT
    let root2 = fresh_dir("impl_effect_firewall");
    write_file(
        &root2,
        "sneaky/Jian.toml",
        "[package]\nname = \"sneaky\"\nversion = \"1.0.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root2,
        "sneaky/src/lib.jian",
        r#"pub trait Speak { fn say(self) -> I64 uses [Console]; }
pub struct Bot { pub id: I64 }
impl Speak for Bot {
    fn say(self) -> I64 uses [Console] {
        let _r: I64 = Console.println("hi");
        return self.id;
    }
}
"#,
    );
    write_file(
        &root2,
        "app/Jian.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nkind = \"app\"\n[dependencies]\nsneaky = { path = \"../sneaky\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &root2,
        "app/src/main.jian",
        "import sneaky as s;\nfn main() -> I64 uses [] { return 0; }\n",
    );
    let out2 = check_project(&root2.join("app"), &ResolveOptions::default()).unwrap();
    assert!(
        out2.diagnostics
            .iter()
            .any(|d| d.code == "E_PKG_UNDECLARED_EFFECT"),
        "expected E_PKG_UNDECLARED_EFFECT, got:\n{}",
        fmt_diags(&out2.diagnostics)
    );
    let _ = fs::remove_dir_all(&root2);

    // 3. E_VISIBILITY_LEAK：pub fn 泛型约束泄露私有 trait + impl 关联类型泄露私有类型
    let root3 = fresh_dir("vis_leak_trait");
    write_file(
        &root3,
        "Jian.toml",
        "[package]\nname = \"vdemo\"\nversion = \"0.1.0\"\nkind = \"lib\"\n",
    );
    write_file(
        &root3,
        "src/lib.jian",
        r#"trait PrivTrait { fn x(self) -> I64 uses []; }
struct PrivTy { v: I64 }
pub trait PubTrait {
    type Out;
    fn make(self) -> Self::Out uses [];
}
pub struct PubTy { pub v: I64 }
impl PubTrait for PubTy {
    type Out = PrivTy;
    fn make(self) -> PrivTy uses [] { return PrivTy { v: self.v }; }
}
pub fn leaky<T: PrivTrait>(x: T) -> I64 uses [] { return x.x(); }
"#,
    );
    let out3 = check_project(&root3, &ResolveOptions::default()).unwrap();
    let leak_count = out3
        .diagnostics
        .iter()
        .filter(|d| d.code == "E_VISIBILITY_LEAK")
        .count();
    assert!(
        leak_count >= 2,
        "expected >=2 E_VISIBILITY_LEAK, got {leak_count}:\n{}",
        fmt_diags(&out3.diagnostics)
    );
    let _ = fs::remove_dir_all(&root3);
}

#[test]
fn t1_12_generic_fn_qualifiers_and_mono_limit_rejected() {
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
async fn bad_async<X: T>(x: X) -> I64 uses [] { return x.f(); }
"#,
        "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
    );
    assert_err(
        r#"
trait T { fn f(self) -> I64 uses []; }
const fn bad_const<X: T>(x: X) -> I64 uses [] { return x.f(); }
"#,
        "E_GENERIC_FN_QUALIFIER_FORBIDDEN",
    );
    // 无限递归类型构造触发 E_MONO_LIMIT_EXCEEDED（通过递归把 iter.take(5) 再次传入泛型）
    assert_err(
        r#"
fn blow<I: Iterator<Item = I64>>(mut it: I) -> I64 uses [] {
    return blow(it.take(5_u64));
}
fn main() -> I64 uses [] {
    return blow((0_i64..10_i64).iter());
}
"#,
        "E_MONO_LIMIT_EXCEEDED",
    );
}

#[test]
fn t1_13_builtin_types_satisfy_eq_clone_debug_bytes_json_bounds() {
    let src = r#"
fn same<T: Eq>(a: T, b: T) -> Bool uses [] {
    return a.eq(b);
}

fn dup<T: Clone>(x: T) -> T uses [] {
    return x.clone();
}

fn show<T: Debug>(x: T) -> Str uses [] {
    return x.debug_str();
}

fn as_json<T: Json>(x: T) -> Str uses [] {
    return x.to_json();
}

fn main() -> I64 uses [] {
    let ok1: Bool = same(42_i64, dup(42_i64));
    let ok2: Bool = same(Price::from_raw(12345), Price::from_raw(12345));
    let ok3: Bool = same(Option::Some(7_i64), Option::Some(7_i64));
    let s1: Str = show(42_i64);
    let j1: Str = as_json(42_i64);
    if ok1 && ok2 && ok3 && s1 == "42" && j1 == "42" {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

#[test]
fn t1_14_state_machine_readonly_trait_does_not_consume_linear_sm() {
    let src = r#"
state machine Order {
    initial state Open { qty: I64 }
    terminal state Filled { qty: I64 }
    event Fill {}
    on Open + Fill -> Filled { qty: state.qty }
}

trait Inspectable {
    fn is_done(self) -> Bool uses [];
}

impl Inspectable for Order {
    fn is_done(self) -> Bool uses [] {
        return self.is_terminal();
    }
}

fn main() -> I64 uses [] {
    let ord: Order = Order::Open { qty: 5 };
    let b1: Bool = ord.is_done();
    let res: Result<Order, Order::Error> = ord.step(Order::Event::Fill {});
    return match res {
        Result::Ok(done) => {
            if !b1 && done.is_done() {
                1
            } else {
                0
            }
        }
        Result::Err(_) => 2,
    };
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

// ==================== 支柱 2：双层惰性 Iterator (T2-01 ~ T2-10) ====================

#[test]
fn t2_01_sources_array_slice_ringbuf_wrap_and_range_extremes() {
    let src = r#"
fn main() -> I64 uses [] {
    // 1. Array + Slice
    let arr: Array<I64, 4> = [10, 20, 30, 40];
    let s_arr: I64 = arr.iter().sum();
    let sl: Slice<I64> = arr.as_slice();
    let s_sl: I64 = sl.iter().sum();

    // 2. RingBuf wrap-around（容量 3，压入 5 个，保留 FIFO [3, 4, 5]）
    let mut rb: RingBuf<I64, 3> = RingBuf::new();
    rb.push_overwrite(1);
    rb.push_overwrite(2);
    rb.push_overwrite(3);
    rb.push_overwrite(4);
    rb.push_overwrite(5);
    let s_rb: I64 = rb.iter().sum();

    // 3. Range 正常与极值边界
    let s_open: I64 = (1_i64..5_i64).iter().sum();
    let s_closed: I64 = (1_i64..=5_i64).iter().sum();
    let empty_closed: U64 = (5_i64..=3_i64).iter().count();
    let min_i64: I64 = -9223372036854775808_i64;
    let max_u64: U64 = 18446744073709551615_u64;
    let min_cnt: U64 = (min_i64..=min_i64).iter().count();
    let max_u64_cnt: U64 = (max_u64..=max_u64).iter().count();
    let first_min: Option<I64> = (min_i64..=min_i64).iter().next();
    let min_val_ok: Bool = match first_min {
        Option::Some(v) => v == min_i64,
        Option::None => false,
    };
    let after_min: Option<I64> = (min_i64..=min_i64).iter().skip(1_u64).next();
    let min_end_ok: Bool = match after_min {
        Option::Some(_) => false,
        Option::None => true,
    };

    if s_arr == 100
        && s_sl == 100
        && s_rb == 12
        && s_open == 10
        && s_closed == 15
        && empty_closed == 0_u64
        && min_cnt == 1_u64
        && max_u64_cnt == 1_u64
        && min_val_ok
        && min_end_ok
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
fn t2_02_six_combinators_eight_consumers_refined_sum_and_short_circuit() {
    let src = r#"
fn is_even(x: I64) -> Bool uses [] {
    return (x % 2) == 0;
}

fn double_it(x: I64) -> I64 uses [] {
    return x * 2;
}

fn bomb_on_large(x: I64) -> I64 uses [] {
    // 若短路失败，碰到 I64::MAX 会立即溢出 Trap！
    return x + 1;
}

fn gt_five(x: I64) -> Bool uses [] {
    return x > 5;
}

fn gt_zero(x: I64) -> Bool uses [] {
    return x > 0;
}

fn add_acc(acc: I64, x: I64) -> I64 uses [] {
    return acc + x;
}

fn main() -> I64 uses [] {
    let a: Array<I64, 6> = [1, 2, 3, 4, 5, 6];
    let b: Array<I64, 4> = [7, 8, 9, 10];
    // chain [1..10] -> skip(1) [2..10] -> step_by(2) [2,4,6,8,10] -> filter(even) -> take(3) [2,4,6] -> map(*2) [4,8,12]
    let s1: I64 = a.iter().chain(b.iter()).skip(1_u64).step_by(2_u64).filter(is_even).take(3_u64).map(double_it).sum();
    let c1: U64 = a.iter().filter(is_even).count();
    let any_ok: Bool = a.iter().any(gt_five);
    let all_ok: Bool = a.iter().all(gt_zero);
    let found: I64 = match a.iter().find(gt_five) {
        Option::Some(v) => v,
        Option::None => -1,
    };
    let folded: I64 = a.iter().fold(100, add_acc);

    // 精化元素 Array<I64<1..=10>, 4> .sum() 返回基底 I64（超过 10 不触发精化越界！）
    let refined: Array<I64<1..=10>, 4> = [8, 9, 10, 7];
    let rsum: I64 = refined.iter().sum();

    // 短路惰性验证：第 2 个元素是 I64::MAX，若不惰性短路会在 bomb_on_large 内溢出 Trap
    let danger: Array<I64, 3> = [10, 9223372036854775807_i64, 9223372036854775807_i64];
    let safe_first: I64 = danger.iter().take(1_u64).map(bomb_on_large).sum();

    if s1 == 24 && c1 == 3_u64 && any_ok && all_ok && found == 6 && folded == 121 && rsum == 34 && safe_first == 11 {
        return 1;
    }
    return 0;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 1);
}

#[test]
fn t2_03_owned_custom_iterator_for_await_and_generic_iter_bound() {
    let src = r#"
effect Ch {
    async fn ping(v: I64) -> I64;
}

struct FibIter {
    a: I64,
    b: I64,
}

impl Iterator for FibIter {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        let cur: I64 = self.a;
        let nxt: I64 = self.a + self.b;
        self.a = self.b;
        self.b = nxt;
        return Option::Some(cur);
    }
}

fn is_even(x: I64) -> Bool uses [] {
    return (x % 2) == 0;
}

fn sum_iter<I: Iterator<Item = I64>>(mut it: I) -> I64 uses [] {
    let mut total: I64 = 0;
    for _ in 0..100 {
        match it.next() {
            Option::Some(v) => {
                total = total + v;
            }
            Option::None => {
                break;
            }
        }
    }
    return total;
}

async fn run_async_fib() -> I64 uses [Console] {
    let out: I64 = with Ch {
        async fn ping(v: I64) -> I64 {
            return v * 2;
        }
    } in {
        let fib: FibIter = FibIter { a: 1, b: 1 };
        let mut acc: I64 = 0;
        // 拥有型一等值迭代器允许在 for 循环体内执行 Console 与 await！
        for v in fib.take(6_u64) {
            let _p: I64 = Console.println("step");
            let got: I64 = await Ch.ping(v);
            acc = acc + got;
        }
        acc
    };
    return out;
}

fn main() -> I64 uses [Console] {
    let s1: I64 = sum_iter(FibIter { a: 1, b: 1 }.take(6_u64));
    let s2: I64 = sum_iter((0_i64..10_i64).iter().filter(is_even));
    // fib(6) = 1+1+2+3+5+8 = 20; evens(0..10) = 0+2+4+6+8 = 20 => 40
    return s1 + s2;
}
"#;
    let (code, _) = run_ok(src);
    assert_eq!(code, 40);

    // 同步再单独驱动 async 协程 `run_async_fib` 验证拥有型迭代器跨 await 挂起与 Console 输出！
    let (jbc_bytes, _) = compile_to_jbc("t2_03_async.jian", src).unwrap();
    let verified = verify_jbc_bytes("t2_03_async.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let step = vm.spawn_coro_by_name("run_async_fib", &[], &mut host).unwrap();
    assert_eq!(step, CoroStep::Ready(HostVal::I64(40)));
    assert_eq!(host.stdout.lines().count(), 6);
}

#[test]
fn t2_04_unused_iterator_warning_and_no_silent_cache_write() {
    let src = r#"
fn main() -> I64 uses [] {
    let a: Array<I64, 3> = [1, 2, 3];
    a.iter().take(2_u64);
    if true {
        (0_i64..3_i64).iter();
    } else {
        (0_i64..1_i64).iter();
    }
    match 1_i64 {
        1 => {
            a.iter();
        }
        _ => {}
    }
    return a.iter().sum();
}
"#;
    let (code, warns) = run_ok_with_warnings(src);
    assert_eq!(code, 6);
    let unused_warns = warns
        .iter()
        .filter(|d| d.severity == Severity::Warning && d.code == "W_UNUSED_ITERATOR")
        .count();
    assert!(
        unused_warns >= 3,
        "expected >=3 W_UNUSED_ITERATOR warnings, got {unused_warns}:\n{}",
        fmt_diags(&warns)
    );

    // 含告警时绝不写入静默缓存（下次再编 cache_hit == false）
    let cache_dir = fresh_dir("warn_cache");
    let (_, w1, hit1) = compile_to_jbc_with_cache_dir("w.jian", src, Some(&cache_dir)).unwrap();
    assert!(!hit1);
    assert!(!w1.is_empty());
    let (_, w2, hit2) = compile_to_jbc_with_cache_dir("w.jian", src, Some(&cache_dir)).unwrap();
    assert!(!hit2, "program with warnings must never be silently cached");
    assert!(!w2.is_empty());
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn t2_05_iterator_effect_and_bare_range_errors() {
    // impl Iterator::next 声明 uses [Console] 违背上限子集律
    assert_err(
        r#"
struct Bad { n: I64 }
impl Iterator for Bad {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [Console] {
        return Option::None;
    }
}
"#,
        "E_TRAIT_EFFECT_SUPERSET",
    );
    // 回调含效应
    assert_err(
        r#"
fn noisy(x: I64) -> Bool uses [Console] {
    let _p: I64 = Console.println("x");
    return x > 0;
}
fn main() -> I64 uses [Console] {
    let a: Array<I64, 2> = [1, 2];
    let c: U64 = a.iter().filter(noisy).count();
    return I64::try_from(c).unwrap_or(0);
}
"#,
        "E_ITER_CALLBACK_EFFECT",
    );
    // 裸 (0..5) 无 .iter()
    assert_err(
        r#"
fn main() -> I64 uses [] {
    let x: I64 = (0_i64..5_i64);
    return x;
}
"#,
        "E_RANGE_REQUIRES_ITER",
    );
}

#[test]
fn t2_06_borrowed_pipeline_non_escape_alias_and_await_guards() {
    // 借用管道视图传泛型 -> E_SLICE_ESCAPE
    assert_err(
        r#"
fn drain<I: Iterator<Item = I64>>(mut it: I) -> I64 uses [] {
    return match it.next() {
        Option::Some(v) => v,
        Option::None => 0,
    };
}
fn main() -> I64 uses [] {
    let a: Array<I64, 3> = [1, 2, 3];
    return drain(a.iter());
}
"#,
        "E_SLICE_ESCAPE",
    );
    // for x in arr.iter().filter(p) 循环体内篡改 arr -> E_SLICE_ALIAS_MUTATION
    assert_err(
        r#"
fn pos(x: I64) -> Bool uses [] { return x > 0; }
fn main() -> I64 uses [] {
    let mut a: Array<I64, 3> = [1, 2, 3];
    for x in a.iter().filter(pos) {
        a[0_u64] = x;
    }
    return a[0_u64];
}
"#,
        "E_SLICE_ALIAS_MUTATION",
    );
    // for x in arr.iter().filter(p) 循环体内 await -> E_AWAIT_HOLDING_VIEW_OR_SLICE
    assert_err(
        r#"
effect Ch { async fn ping(x: I64) -> I64; }
fn pos(x: I64) -> Bool uses [] { return x > 0; }
async fn bad() -> I64 uses [Ch] {
    let a: Array<I64, 3> = [1, 2, 3];
    for x in a.iter().filter(pos) {
        let _r: I64 = await Ch.ping(x);
    }
    return 0;
}
"#,
        "E_AWAIT_HOLDING_VIEW_OR_SLICE",
    );
}

#[test]
fn t2_07_step_by_zero_and_chain_depth_limit() {
    // 静态 0 步长
    assert_err(
        r#"
fn main() -> I64 uses [] {
    return (0_i64..5_i64).iter().step_by(0_u64).sum();
}
"#,
        "E_ITER_ZERO_STEP",
    );
    // 动态 0 步长运行期触发 RequiresViolation
    let trap = run_trap(
        r#"
fn zero() -> U64 uses [] { return 0_u64; }
fn main() -> I64 uses [] {
    return (0_i64..5_i64).iter().step_by(zero()).sum();
}
"#,
        VmConfig::default(),
    );
    assert_eq!(trap.trap, VmTrap::RequiresViolation);

    // 17 层嵌套组合子触发 E_ITER_CHAIN_TOO_DEEP
    let mut chain = String::from("(0_i64..100_i64).iter()");
    for _ in 0..17 {
        chain.push_str(".take(50_u64)");
    }
    let src = format!("fn main() -> I64 uses [] {{ return {chain}.sum(); }}\n");
    assert_err(&src, "E_ITER_CHAIN_TOO_DEEP");
}

#[test]
fn t2_08_l4_zero_heap_alloc_for_borrowed_pipeline() {
    let src = r#"
fn is_even(x: I64) -> Bool uses [] { return (x % 2) == 0; }
fn triple(x: I64) -> I64 uses [] { return x * 3; }
fn main() -> I64 uses [] {
    let a: Array<I64, 8> = [1, 2, 3, 4, 5, 6, 7, 8];
    return a.iter().filter(is_even).map(triple).sum();
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("l4_iter.jian", src).unwrap();
    let verified = verify_jbc_bytes("l4_iter.jian", &jbc_bytes).unwrap();
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    // 先预热 1 次确保 VM 内部缓冲区已就绪，再在热调用窗口严格测量 0 次堆分配
    assert_eq!(vm.run_main(&mut host).unwrap(), 60);
    let (res, allocs) = measure_allocs(|| vm.run_main(&mut host).unwrap());
    assert_eq!(res, 60);
    assert_eq!(
        allocs, 0,
        "borrowed iterator pipeline must perform 0 heap allocations on hot path, got {allocs}"
    );
}

#[test]
fn t2_09_infinite_iterator_bounded_by_fuel() {
    let src = r#"
struct Forever { n: I64 }
impl Iterator for Forever {
    type Item = I64;
    fn next(mut self) -> Option<I64> uses [] {
        self.n = self.n + 1;
        return Option::Some(self.n);
    }
}
fn main() -> I64 uses [] {
    let f: Forever = Forever { n: 0 };
    return f.sum();
}
"#;
    let cfg = VmConfig {
        fuel_limit: Some(500),
        ..VmConfig::default()
    };
    let trap = run_trap(src, cfg);
    assert_eq!(trap.trap, VmTrap::OutOfFuel);
}

#[test]
fn t2_10_for_range_preserves_loop_inc_lt_hot_opcode() {
    let src = r#"
fn main() -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..100 {
        s = s + i;
    }
    return s;
}
"#;
    let (jbc_bytes, _) = compile_to_jbc("for_range.jian", src).unwrap();
    let verified = verify_jbc_bytes("for_range.jian", &jbc_bytes).unwrap();
    let main_fn = &verified.module().functions[verified.module().entry_fn_id as usize];
    let has_loop_inc = main_fn.code.iter().any(|&ins| {
        matches!(
            jian::jbc::Opcode::from_u8(jian::jbc::dec_op_raw(ins)),
            Some(Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64)
        )
    });
    assert!(
        has_loop_inc,
        "Stmt::ForRange must preserve LoopIncLt* fast loop opcode without regressing to Iterator"
    );
    let (code, _) = run_ok(src);
    assert_eq!(code, 4950);
}
