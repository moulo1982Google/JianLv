//! Step 2B T2 测试套件：单线程有界无栈协程全矩阵（T2-01 ~ T2-19）。

use jian_vm::jbc::{
    decode_jbc, enc_call, enc_ri, enc_rrr, encode_jbc, fn_flags, Opcode, RegTy,
};
use jian_vm::jbc_verify::verify_jbc_bytes;
use jian_vm::vm::{HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap};
use jian_vm::vm_coro::{AsyncEffectOutcome, AsyncHost, CoroHandle, CoroStep};
use std::collections::{HashMap, VecDeque};

fn compile_and_verify(name: &str, src: &str) -> jian_vm::jbc_verify::VerifiedModule {
    let (bytes, _) = jian::compile_to_jbc(name, src)
        .unwrap_or_else(|e| panic!("compile_to_jbc failed for {name}: {e:?}"));
    verify_jbc_bytes(name, &bytes)
        .unwrap_or_else(|e| panic!("verify_jbc_bytes failed for {name}: {e:?}"))
}

fn check_err_codes(name: &str, src: &str) -> Vec<String> {
    let out = jian::check_source(name, src);
    out.diagnostics
        .into_iter()
        .filter(|d| matches!(d.severity, jian::diag::Severity::Error))
        .map(|d| d.code.to_string())
        .collect()
}

struct ScriptedAsyncHost {
    next_token: u64,
    script: VecDeque<AsyncEffectOutcome>,
    sync_log: Vec<(String, String, Vec<HostVal>)>,
    async_log: Vec<(String, String, Vec<HostVal>)>,
}

impl ScriptedAsyncHost {
    fn new(script: Vec<AsyncEffectOutcome>) -> Self {
        Self {
            next_token: 100,
            script: script.into(),
            sync_log: Vec::new(),
            async_log: Vec::new(),
        }
    }

    fn always_pending() -> Self {
        Self {
            next_token: 1,
            script: VecDeque::new(),
            sync_log: Vec::new(),
            async_log: Vec::new(),
        }
    }
}

impl HostHandler for ScriptedAsyncHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        self.sync_log
            .push((effect_id.to_string(), method.to_string(), args.to_vec()));
        Ok(HostVal::I64(0))
    }
}

impl AsyncHost for ScriptedAsyncHost {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        self.async_log
            .push((effect_id.to_string(), method.to_string(), args.to_vec()));
        if let Some(outcome) = self.script.pop_front() {
            Ok(outcome)
        } else {
            let tok = self.next_token;
            self.next_token += 1;
            Ok(AsyncEffectOutcome::Pending(tok))
        }
    }
}

#[test]
fn t2_01_nested_async_ready_and_pending_mixed() {
    let src = r#"
effect Io {
    async fn read(k: I64) -> I64;
}

async fn leaf(x: I64) -> I64 uses [Io] {
    let a: I64 = await Io.read(x);
    let b: I64 = await Io.read(a + 1);
    return a + b;
}

async fn entry(x: I64) -> I64 uses [Io] {
    let r1: I64 = await leaf(x);
    let r2: I64 = await Io.read(r1);
    return r1 * 10 + r2;
}
"#;
    let verified = compile_and_verify("t2_01.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = ScriptedAsyncHost::new(vec![
        AsyncEffectOutcome::Ready(HostVal::I64(5)),
        AsyncEffectOutcome::Pending(101),
        AsyncEffectOutcome::Pending(102),
    ]);

    // Step 1: 首次 Io.read(2) 直接 Ready(5)，第二次 Io.read(6) Pending(101)
    let step1 = vm
        .spawn_coro_by_name("entry", &[VmArg::Val(HostVal::I64(2))], &mut host)
        .unwrap();
    let CoroStep::Pending {
        coro: handle,
        wait_token,
    } = step1
    else {
        panic!("expected Pending, got {step1:?}");
    };
    assert_eq!(wait_token, 101);
    assert_eq!(vm.in_flight_coroutines(), 1);
    assert_eq!(host.async_log.len(), 2);
    assert_eq!(host.async_log[0].2, vec![HostVal::I64(2)]);
    assert_eq!(host.async_log[1].2, vec![HostVal::I64(6)]);

    // Step 2: 恢复 101 -> 返回 7，leaf 返回 5+7=12，接着 entry 调 Io.read(12) -> Pending(102)
    let step2 = vm
        .resume_coro(handle, Ok(HostVal::I64(7)), &mut host)
        .unwrap();
    let CoroStep::Pending {
        coro: h2,
        wait_token: tok2,
    } = step2
    else {
        panic!("expected second Pending, got {step2:?}");
    };
    assert_eq!(h2, handle);
    assert_eq!(tok2, 102);
    assert_eq!(vm.in_flight_coroutines(), 1);
    assert_eq!(host.async_log[2].2, vec![HostVal::I64(12)]);

    // Step 3: 恢复 102 -> 返回 4，最终 12*10 + 4 = 124
    let step3 = vm
        .resume_coro(handle, Ok(HostVal::I64(4)), &mut host)
        .unwrap();
    assert_eq!(step3, CoroStep::Ready(HostVal::I64(124)));
    assert_eq!(vm.in_flight_coroutines(), 0);
}

#[test]
fn t2_02_eight_coroutines_out_of_order_interleaved() {
    let src = r#"
effect Net {
    async fn fetch(id: I64) -> I64;
}

async fn worker(id: I64) -> I64 uses [Net] {
    let a: I64 = await Net.fetch(id);
    let b: I64 = await Net.fetch(id * 100 + a);
    return id * 1000 + a * 10 + b;
}
"#;
    let verified = compile_and_verify("t2_02.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = ScriptedAsyncHost::always_pending();

    assert_eq!(vm.in_flight_coroutines(), 0);
    let mut handles: Vec<(i64, CoroHandle)> = Vec::new();
    for id in 1..=8i64 {
        let step = vm
            .spawn_coro_by_name("worker", &[VmArg::Val(HostVal::I64(id))], &mut host)
            .unwrap();
        let CoroStep::Pending { coro: handle, .. } = step else {
            panic!("expected Pending for worker {id}");
        };
        handles.push((id, handle));
        assert_eq!(vm.in_flight_coroutines(), id as usize);
    }

    // 乱序第一次唤醒（先偶数逆序，再奇数正序）
    let order1 = [7usize, 5, 3, 1, 0, 2, 4, 6];
    for &idx in &order1 {
        let (id, h) = handles[idx];
        let step = vm
            .resume_coro(h, Ok(HostVal::I64(id + 1)), &mut host)
            .unwrap();
        assert!(matches!(step, CoroStep::Pending { .. }));
        assert_eq!(vm.in_flight_coroutines(), 8);
    }

    // 乱序第二次唤醒完结，验证每个协程私有栈零污染且计数从 8 -> 0
    let order2 = [2usize, 6, 0, 4, 7, 1, 5, 3];
    let mut results: HashMap<i64, i64> = HashMap::new();
    let mut remaining = 8usize;
    for &idx in &order2 {
        let (id, h) = handles[idx];
        let step = vm
            .resume_coro(h, Ok(HostVal::I64(id)), &mut host)
            .unwrap();
        let CoroStep::Ready(HostVal::I64(val)) = step else {
            panic!("expected Ready(I64), got {step:?}");
        };
        results.insert(id, val);
        remaining -= 1;
        assert_eq!(vm.in_flight_coroutines(), remaining);
    }
    assert_eq!(vm.in_flight_coroutines(), 0);
    for id in 1..=8i64 {
        let expected = id * 1000 + (id + 1) * 10 + id;
        assert_eq!(results[&id], expected, "coro {id} mismatch");
    }
}

#[test]
fn t2_03_cancel_coro_reclaims_slot_and_aba_gen_guard() {
    let src = r#"
effect Io {
    async fn wait(x: I64) -> I64;
}
async fn task(x: I64) -> I64 uses [Io] {
    let v: I64 = await Io.wait(x);
    return v + x;
}
"#;
    let verified = compile_and_verify("t2_03.jian", src);
    let cfg = VmConfig {
        max_coroutines: 1,
        ..Default::default()
    };
    let mut vm = Vm::new(verified, cfg).unwrap();
    let mut host = ScriptedAsyncHost::always_pending();

    let CoroStep::Pending { coro: h1, .. } = vm
        .spawn_coro_by_name("task", &[VmArg::Val(HostVal::I64(10))], &mut host)
        .unwrap()
    else {
        panic!("expected pending");
    };
    assert_eq!(vm.in_flight_coroutines(), 1);
    assert!(vm.cancel_coro(h1));
    assert_eq!(vm.in_flight_coroutines(), 0);
    // 重复取消返回 false
    assert!(!vm.cancel_coro(h1));

    // 复用槽位 0，代际 gen 递增，旧句柄 h1 必须报 InvalidCoroHandle
    let CoroStep::Pending { coro: h2, .. } = vm
        .spawn_coro_by_name("task", &[VmArg::Val(HostVal::I64(20))], &mut host)
        .unwrap()
    else {
        panic!("expected pending");
    };
    assert_eq!(h2.slot, h1.slot);
    assert_ne!(h2.gen, h1.gen);

    let err = vm
        .resume_coro(h1, Ok(HostVal::I64(1)), &mut host)
        .unwrap_err();
    assert!(matches!(err.trap, VmTrap::InvalidCoroHandle));
    // 活跃协程 h2 丝毫不受影响
    assert_eq!(vm.in_flight_coroutines(), 1);
    let done = vm
        .resume_coro(h2, Ok(HostVal::I64(5)), &mut host)
        .unwrap();
    assert_eq!(done, CoroStep::Ready(HostVal::I64(25)));
    assert_eq!(vm.in_flight_coroutines(), 0);

    // 已完结句柄再次 resume 同样报 InvalidCoroHandle
    let err2 = vm
        .resume_coro(h2, Ok(HostVal::I64(5)), &mut host)
        .unwrap_err();
    assert!(matches!(err2.trap, VmTrap::InvalidCoroHandle));
}

#[test]
fn t2_04_aggregate_params_sret_str_ensures_and_try_interleaved() {
    let src = r#"
struct Req {
    id: U64,
    path: Str,
}

struct Resp {
    code: I64,
    body: Str,
}

effect Backend {
    async fn query(req: Req) -> Result<Resp, Str>;
}

async fn handle(req: Req, bonus: Option<I64>) -> Result<Resp, Str> uses [Backend]
    ensures req.id > 0_u64
{
    let raw: Resp = await Backend.query(req)?;
    let add: I64 = bonus.unwrap_or(0);
    return Result::Ok(Resp { code: raw.code + add, body: raw.body });
}
"#;
    let verified = compile_and_verify("t2_04.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = ScriptedAsyncHost::always_pending();

    let req1 = HostVal::Record(vec![HostVal::U64(11), HostVal::Str("/alpha".to_string())]);
    let bonus1 = HostVal::Sum {
        tag: 1,
        fields: vec![HostVal::I64(5)],
    };
    let req2 = HostVal::Record(vec![HostVal::U64(22), HostVal::Str("/beta".to_string())]);
    let bonus2 = HostVal::Sum {
        tag: 0,
        fields: vec![],
    };

    let CoroStep::Pending { coro: h1, .. } = vm
        .spawn_coro_by_name(
            "handle",
            &[VmArg::Val(req1.clone()), VmArg::Val(bonus1)],
            &mut host,
        )
        .unwrap()
    else {
        panic!("expected pending h1");
    };
    let CoroStep::Pending { coro: h2, .. } = vm
        .spawn_coro_by_name(
            "handle",
            &[VmArg::Val(req2.clone()), VmArg::Val(bonus2)],
            &mut host,
        )
        .unwrap()
    else {
        panic!("expected pending h2");
    };

    // 验证宿主收到了含真实动态 Str 的结构化 HostVal::Record
    assert_eq!(host.async_log[0].2, vec![req1]);
    assert_eq!(host.async_log[1].2, vec![req2]);

    // 先唤醒 h2 走 `?` 早返 Err 分支（同时验证 ensures 访问原形参 req.id > 0 通过）
    let res2 = vm
        .resume_coro(
            h2,
            Ok(HostVal::Sum {
                tag: 1,
                fields: vec![HostVal::Str("not_found".to_string())],
            }),
            &mut host,
        )
        .unwrap();
    assert_eq!(
        res2,
        CoroStep::Ready(HostVal::Sum {
            tag: 1,
            fields: vec![HostVal::Str("not_found".to_string())],
        })
    );

    // 再唤醒 h1 走 Ok 分支，确认 h1 私有栈的 bonus1 (Some(5)) 与 req1 未被 h2 污染
    let res1 = vm
        .resume_coro(
            h1,
            Ok(HostVal::Sum {
                tag: 0,
                fields: vec![HostVal::Record(vec![
                    HostVal::I64(200),
                    HostVal::Str("ok_alpha".to_string()),
                ])],
            }),
            &mut host,
        )
        .unwrap();
    assert_eq!(
        res1,
        CoroStep::Ready(HostVal::Sum {
            tag: 0,
            fields: vec![HostVal::Record(vec![
                HostVal::I64(205),
                HostVal::Str("ok_alpha".to_string()),
            ])],
        })
    );
    assert_eq!(vm.in_flight_coroutines(), 0);
}

#[test]
fn t2_05_legal_aggregates_across_await_all_pass_verifier() {
    let src = r#"
struct Sub {
    v: I64,
}
struct Pair {
    a: Sub,
    b: I64,
}
enum Mode {
    Add { delta: I64 },
    Mul { factor: I64 },
}
effect Io {
    async fn next(x: I64) -> I64;
}

fn make_sub(x: I64) -> Sub uses [] {
    return Sub { v: x * 2 };
}

async fn run_all(m: Mode, flag: Bool) -> Pair uses [Io] {
    let mut arr: Array<I64, 3> = [1, 2, 3];
    let mut sum: I64 = 0;
    for x in arr {
        let k: I64 = await Io.next(x);
        sum = sum + k;
    }
    arr[1_u64] = await Io.next(sum);
    let p_if: Pair = if flag {
        Pair { a: make_sub(arr[1_u64]), b: await Io.next(10) }
    } else {
        Pair { a: make_sub(1), b: await Io.next(20) }
    };
    let out: Pair = match m {
        Mode::Add { delta } => Pair { a: p_if.a, b: p_if.b + delta + await Io.next(30) },
        Mode::Mul { factor } => Pair { a: p_if.a, b: p_if.b * factor + await Io.next(40) },
    };
    return out;
}
"#;
    let verified = compile_and_verify("t2_05.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    // 6 次 Io.next 调用交替 Ready/Pending
    let mut host = ScriptedAsyncHost::new(vec![
        AsyncEffectOutcome::Ready(HostVal::I64(10)), // for x=1
        AsyncEffectOutcome::Pending(1),              // for x=2 -> resume 20
        AsyncEffectOutcome::Ready(HostVal::I64(30)), // for x=3 -> sum=60
        AsyncEffectOutcome::Pending(2),              // arr[1] = await Io.next(60) -> resume 7
        AsyncEffectOutcome::Pending(3),              // if Pair.b -> resume 100
        AsyncEffectOutcome::Pending(4),              // match Mode::Add -> resume 5
    ]);
    let mode_add = HostVal::Sum {
        tag: 0,
        fields: vec![HostVal::I64(3)],
    };
    let mut step = vm
        .spawn_coro_by_name(
            "run_all",
            &[VmArg::Val(mode_add), VmArg::Val(HostVal::Bool(true))],
            &mut host,
        )
        .unwrap();
    let resume_vals = [20i64, 7, 100, 5];
    for rv in resume_vals {
        let CoroStep::Pending { coro: handle, .. } = step else {
            panic!("expected Pending before {rv}, got {step:?}");
        };
        step = vm
            .resume_coro(handle, Ok(HostVal::I64(rv)), &mut host)
            .unwrap();
    }
    // arr[1]=7 => make_sub(7)=Sub{14}; p_if.b=100; out.b = 100 + 3 + 5 = 108
    assert_eq!(
        step,
        CoroStep::Ready(HostVal::Bytes([14i64.to_le_bytes(), 108i64.to_le_bytes()].concat()))
    );
    assert_eq!(vm.in_flight_coroutines(), 0);
}

#[test]
fn t2_06_coro_fuel_refinement_and_invalid_bool_reclaim_slots() {
    // 1. Fuel 耗尽
    let fuel_src = r#"
effect Io {
    async fn tick() -> I64;
}
async fn burn() -> I64 uses [Io] {
    let x: I64 = await Io.tick();
    let mut s: I64 = x;
    for i in 0..1000 {
        s = s + i;
    }
    return s;
}
"#;
    let v_fuel = compile_and_verify("t2_06_fuel.jian", fuel_src);
    let cfg = VmConfig {
        fuel_limit: Some(50),
        ..Default::default()
    };
    let mut vm = Vm::new(v_fuel, cfg).unwrap();
    let mut host = ScriptedAsyncHost::always_pending();
    let CoroStep::Pending { coro: handle, .. } = vm.spawn_coro_by_name("burn", &[], &mut host).unwrap()
    else {
        panic!("expected pending");
    };
    let err = vm
        .resume_coro(handle, Ok(HostVal::I64(1)), &mut host)
        .unwrap_err();
    assert!(matches!(err.trap, VmTrap::OutOfFuel));
    assert_eq!(vm.in_flight_coroutines(), 0);

    // 2. resume_coro 回传越界 Option<Bps<0..=100>> 与非法 Bool=2 均触发精准 Trap 且回收槽位
    let ref_src = r#"
struct Flagged {
    ok: Bool,
}
effect Feed {
    async fn get_bps() -> Option<Bps<0..=100>>;
    async fn get_flag() -> Flagged;
}
async fn read_bps() -> Bps<0..=100> uses [Feed] {
    let opt: Option<Bps<0..=100>> = await Feed.get_bps();
    return match opt {
        Option::Some(b) => b,
        Option::None => 0,
    };
}
async fn read_flag() -> Bool uses [Feed] {
    let f: Flagged = await Feed.get_flag();
    return f.ok;
}
"#;
    let v_ref = compile_and_verify("t2_06_ref.jian", ref_src);
    let mut vm2 = Vm::new(v_ref, VmConfig::default()).unwrap();
    let mut host2 = ScriptedAsyncHost::always_pending();

    let CoroStep::Pending { coro: h_bps, .. } = vm2
        .spawn_coro_by_name("read_bps", &[], &mut host2)
        .unwrap()
    else {
        panic!("expected pending bps");
    };
    let err_bps = vm2
        .resume_coro(
            h_bps,
            Ok(HostVal::Sum {
                tag: 1,
                fields: vec![HostVal::I64(250)],
            }),
            &mut host2,
        )
        .unwrap_err();
    assert!(
        matches!(err_bps.trap, VmTrap::RefinementViolation),
        "expected RefinementViolation, got {:?}",
        err_bps.trap
    );
    assert_eq!(vm2.in_flight_coroutines(), 0);

    let CoroStep::Pending { coro: h_flag, .. } = vm2
        .spawn_coro_by_name("read_flag", &[], &mut host2)
        .unwrap()
    else {
        panic!("expected pending flag");
    };
    let err_bool = vm2
        .resume_coro(h_flag, Ok(HostVal::Bytes(vec![2u8])), &mut host2)
        .unwrap_err();
    assert!(
        matches!(err_bool.trap, VmTrap::HostError(_) | VmTrap::Unreachable),
        "expected invalid bool trap, got {:?}",
        err_bool.trap
    );
    assert_eq!(vm2.in_flight_coroutines(), 0);
}

#[test]
fn t2_07_coro_pool_exhaustion_and_call_depth_isolation() {
    let src = r#"
effect Io {
    async fn wait(x: I64) -> I64;
}
async fn wait_one(x: I64) -> I64 uses [Io] {
    return await Io.wait(x);
}
async fn recurse(n: I64) -> I64 uses [Io] {
    if n <= 0 {
        return await Io.wait(0);
    }
    return await recurse(n - 1);
}
"#;
    let verified = compile_and_verify("t2_07.jian", src);

    // 1. max_coroutines 耗尽
    let cfg = VmConfig {
        max_coroutines: 2,
        max_coro_call_depth: 4,
        ..Default::default()
    };
    let mut vm = Vm::new(verified.clone(), cfg).unwrap();
    let mut host = ScriptedAsyncHost::always_pending();

    let CoroStep::Pending { coro: h1, .. } = vm
        .spawn_coro_by_name("wait_one", &[VmArg::Val(HostVal::I64(1))], &mut host)
        .unwrap()
    else {
        panic!("expected pending");
    };
    let CoroStep::Pending { coro: h2, .. } = vm
        .spawn_coro_by_name("wait_one", &[VmArg::Val(HostVal::I64(2))], &mut host)
        .unwrap()
    else {
        panic!("expected pending");
    };
    let err_cnt = vm
        .spawn_coro_by_name("wait_one", &[VmArg::Val(HostVal::I64(3))], &mut host)
        .unwrap_err();
    assert!(matches!(err_cnt.trap, VmTrap::CoroPoolExhausted));

    // 释放 h2 后触发深度溢出，确认不波及已挂起的 h1
    assert!(vm.cancel_coro(h2));
    let err_depth = vm
        .spawn_coro_by_name("recurse", &[VmArg::Val(HostVal::I64(10))], &mut host)
        .unwrap_err();
    assert!(matches!(err_depth.trap, VmTrap::StackOverflow));
    assert_eq!(vm.in_flight_coroutines(), 1);
    let r1 = vm
        .resume_coro(h1, Ok(HostVal::I64(99)), &mut host)
        .unwrap();
    assert_eq!(r1, CoroStep::Ready(HostVal::I64(99)));
    assert_eq!(vm.in_flight_coroutines(), 0);

    // 2. max_coro_pool_bytes 耗尽
    let cfg_mem = VmConfig {
        max_coroutines: 16,
        max_coro_stack_bytes: 64 * 1024,
        max_coro_regs: 1024,
        max_coro_pool_bytes: 96 * 1024, // 最多容下 1 个协程
        ..Default::default()
    };
    let mut vm_mem = Vm::new(verified, cfg_mem).unwrap();
    let _ = vm_mem
        .spawn_coro_by_name("wait_one", &[VmArg::Val(HostVal::I64(1))], &mut host)
        .unwrap();
    let err_mem = vm_mem
        .spawn_coro_by_name("wait_one", &[VmArg::Val(HostVal::I64(2))], &mut host)
        .unwrap_err();
    assert!(matches!(err_mem.trap, VmTrap::CoroPoolExhausted));
}

#[test]
fn t2_08_async_in_state_module_and_state_machine_forbidden() {
    let src1 = r#"
state module;
async fn bad() -> I64 uses [] {
    return 1;
}
"#;
    let codes1 = check_err_codes("t2_08a.jian", src1);
    assert!(
        codes1.contains(&"E_ASYNC_IN_STATE_MODULE".to_string()),
        "got: {codes1:?}"
    );

    let src2 = r#"
effect Io {
    async fn ping() -> Bool;
}
state machine Door {
    initial state Closed {}
    terminal state Open {}
    event Push {}
    on Closed + Push when await Io.ping() -> Open {}
}
"#;
    let codes2 = check_err_codes("t2_08b.jian", src2);
    assert!(
        codes2.contains(&"E_ASYNC_IN_STATE_MODULE".to_string()),
        "got: {codes2:?}"
    );
}

#[test]
fn t2_09_await_in_sync_fn_and_contracts_forbidden() {
    let src = r#"
effect Io {
    async fn check() -> Bool;
}
fn sync_bad() -> Bool uses [Io] {
    return await Io.check();
}
async fn contract_bad() -> Bool uses [Io]
    requires await Io.check()
    ensures await Io.check()
{
    return await Io.check();
}
"#;
    let codes = check_err_codes("t2_09.jian", src);
    let cnt = codes.iter().filter(|c| c.as_str() == "E_AWAIT_IN_SYNC_FN").count();
    assert!(cnt >= 3, "expected >=3 E_AWAIT_IN_SYNC_FN, got: {codes:?}");
}

#[test]
fn t2_10_async_call_must_await() {
    let src = r#"
effect Io {
    async fn fetch() -> I64;
}
async fn helper() -> I64 uses [Io] {
    return await Io.fetch();
}
async fn caller() -> I64 uses [Io] {
    let a: I64 = helper();
    let b: I64 = Io.fetch();
    return a + b;
}
"#;
    let codes = check_err_codes("t2_10.jian", src);
    let cnt = codes
        .iter()
        .filter(|c| c.as_str() == "E_ASYNC_CALL_MUST_AWAIT")
        .count();
    assert_eq!(cnt, 2, "got: {codes:?}");
}

#[test]
fn t2_11_await_non_async_forbidden() {
    let src = r#"
effect Clock {
    fn now() -> I64;
}
fn sync_fn() -> I64 uses [] {
    return 1;
}
async fn caller() -> I64 uses [Clock] {
    let a: I64 = await sync_fn();
    let b: I64 = await Clock.now();
    return a + b;
}
"#;
    let codes = check_err_codes("t2_11.jian", src);
    let cnt = codes.iter().filter(|c| c.as_str() == "E_AWAIT_NON_ASYNC").count();
    assert_eq!(cnt, 2, "got: {codes:?}");
}

#[test]
fn t2_12_async_forbidden_sleep_all_forms() {
    let src = r#"
effect Timer {
    async fn sleep(ms: U64) -> Unit;
}
effect Fake {
    async fn sleep(ms: U64) -> Unit;
}
async fn sleep(ms: U64) -> Unit uses [] {
    return ();
}
async fn bad() -> Unit uses [Timer, Fake] {
    let _: Unit = await Timer.sleep(1_u64);
    let _: Unit = await Fake.sleep(1_u64);
    let _: Unit = await sleep(1_u64);
    return ();
}
"#;
    let codes = check_err_codes("t2_12.jian", src);
    let cnt = codes
        .iter()
        .filter(|c| c.as_str() == "E_ASYNC_FORBIDDEN_SLEEP")
        .count();
    assert!(cnt >= 4, "expected >=4 E_ASYNC_FORBIDDEN_SLEEP, got: {codes:?}");
}

#[test]
fn t2_13_await_holding_view_or_slice_four_paths_and_legal_control() {
    // 1. async fn 形参含 StateView / Slice / reads
    let case1 = r#"
state S { v: I64 }
async fn p1(v: StateView<S>, s: Slice<I64>) -> I64 reads [S] uses [] {
    return v.v + s[0_u64];
}
"#;
    let c1 = check_err_codes("t2_13_1.jian", case1);
    assert!(c1.contains(&"E_AWAIT_HOLDING_VIEW_OR_SLICE".to_string()), "{c1:?}");

    // 2. 局部 Slice 跨 await
    let case2 = r#"
effect Io { async fn f() -> I64; }
async fn p2() -> I64 uses [Io] {
    let a: Array<I64, 2> = [10, 20];
    let s: Slice<I64> = a.as_slice();
    let k: I64 = await Io.f();
    return s[0_u64] + k;
}
"#;
    let c2 = check_err_codes("t2_13_2.jian", case2);
    assert!(c2.contains(&"E_AWAIT_HOLDING_VIEW_OR_SLICE".to_string()), "{c2:?}");

    // 3. for x in a.as_slice() { await ... }
    let case3 = r#"
effect Io { async fn f(x: I64) -> I64; }
async fn p3() -> I64 uses [Io] {
    let a: Array<I64, 2> = [1, 2];
    let mut sum: I64 = 0;
    for x in a.as_slice() {
        sum = sum + await Io.f(x);
    }
    return sum;
}
"#;
    let c3 = check_err_codes("t2_13_3.jian", case3);
    assert!(c3.contains(&"E_AWAIT_HOLDING_VIEW_OR_SLICE".to_string()), "{c3:?}");

    // 4. 同表达式左到右求值：f(a.as_slice(), await ...)、(a.as_slice()).get(await ...)、f(Option::Some(a.as_slice()), await ...)
    let case4 = r#"
effect Io { async fn f() -> U64; }
fn take_slice(s: Slice<I64>, i: U64) -> I64 uses [] { return s[i]; }
fn take_opt_slice(s: Option<Slice<I64>>, i: U64) -> U64 uses [] { return i; }
async fn p4() -> I64 uses [Io] {
    let a: Array<I64, 2> = [1, 2];
    let x1: I64 = take_slice(a.as_slice(), await Io.f());
    let x2: Option<I64> = (a.as_slice()).get(await Io.f());
    let _: U64 = take_opt_slice(Option::Some(a.as_slice()), await Io.f());
    return x1 + x2.unwrap_or(0);
}
"#;
    let c4 = check_err_codes("t2_13_4.jian", case4);
    let c4_cnt = c4
        .iter()
        .filter(|c| c.as_str() == "E_AWAIT_HOLDING_VIEW_OR_SLICE")
        .count();
    assert!(c4_cnt >= 3, "expected >=3 E_AWAIT_HOLDING_VIEW_OR_SLICE, got: {c4:?}");

    // 5. match 绑定 Slice 跨 await
    let case5 = r#"
effect Io { async fn f() -> I64; }
async fn p5() -> I64 uses [Io] {
    let a: Array<I64, 2> = [3, 4];
    let opt: Option<Slice<I64>> = a.slice(0_u64, 2_u64);
    return match opt {
        Option::Some(s) => {
            let k: I64 = await Io.f();
            s[0_u64] + k
        },
        Option::None => 0,
    };
}
"#;
    let c5 = check_err_codes("t2_13_5.jian", case5);
    assert!(c5.contains(&"E_AWAIT_HOLDING_VIEW_OR_SLICE".to_string()), "{c5:?}");

    // 6. for 循环回边读 Slice 跨 await
    let case6 = r#"
effect Io { async fn f() -> I64; }
async fn p6() -> I64 uses [Io] {
    let a: Array<I64, 2> = [5, 6];
    let s: Slice<I64> = a.as_slice();
    let mut total: I64 = 0;
    for i in 0..2 {
        total = total + s[0_u64];
        let _: I64 = await Io.f();
    }
    return total;
}
"#;
    let c6 = check_err_codes("t2_13_6.jian", case6);
    assert!(c6.contains(&"E_AWAIT_HOLDING_VIEW_OR_SLICE".to_string()), "{c6:?}");

    // 7. 合法对照：await 前用完不再读的局部 Slice 必须通过静态检查、Verifier 与执行！
    let legal = r#"
effect Io { async fn f(x: I64) -> I64; }
async fn ok() -> I64 uses [Io] {
    let a: Array<I64, 2> = [10, 20];
    let s: Slice<I64> = a.as_slice();
    let first: I64 = s[0_u64] + s[1_u64];
    let res: I64 = await Io.f(first);
    return first + res;
}
"#;
    let verified = compile_and_verify("t2_13_ok.jian", legal);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Ready(HostVal::I64(12))]);
    let step = vm.spawn_coro_by_name("ok", &[], &mut host).unwrap();
    assert_eq!(step, CoroStep::Ready(HostVal::I64(42)));
}

#[test]
fn t2_14_async_forbidden_state_or_sm() {
    let src = r#"
state Vault {
    bal: I64,
}
struct Wrap {
    v: Vault,
}
state machine Job {
    initial state Idle {}
    terminal state Done {}
    event Go {}
    on Idle + Go -> Done {}
}
async fn bad_sig(w: Wrap) -> Vault uses [] {
    return w.v;
}
async fn bad_local() -> I64 uses [] {
    let v: Vault = Vault { bal: 1 };
    let j: Job = Job::Idle {};
    let _: Vault = v;
    let _: Job = j;
    return 0;
}
"#;
    let codes = check_err_codes("t2_14.jian", src);
    let cnt = codes
        .iter()
        .filter(|c| c.as_str() == "E_ASYNC_FORBIDDEN_STATE_OR_SM")
        .count();
    assert!(cnt >= 4, "expected >=4 E_ASYNC_FORBIDDEN_STATE_OR_SM, got: {codes:?}");
}

#[test]
fn t2_15_verifier_rejects_sync_async_call_mismatches() {
    // 构造合法基线模块后定向篡改操作码
    let base_src = r#"
effect Io {
    async fn fetch() -> I64;
}
fn sync_callee() -> I64 uses [] { return 1; }
async fn async_callee() -> I64 uses [Io] { return await Io.fetch(); }
async fn async_caller() -> I64 uses [Io] { return await async_callee(); }
fn sync_caller() -> I64 uses [] { return sync_callee(); }
"#;
    let (bytes, _) = jian::compile_to_jbc("t2_15.jian", base_src).unwrap();
    let orig = decode_jbc("t2_15.jbc", &bytes).unwrap();

    // Case A: 同步函数 sync_caller 含 AwaitCall
    let mut m_a = orig.clone();
    let sc_idx = m_a
        .functions
        .iter()
        .position(|f| f.name == "sync_caller")
        .unwrap();
    let ac_id = m_a
        .functions
        .iter()
        .position(|f| f.name == "async_callee")
        .unwrap() as u32;
    let r = m_a.functions[sc_idx].reg_types.len() as u16;
    m_a.functions[sc_idx].reg_types.push(RegTy::I64);
    m_a.functions[sc_idx].code = vec![
        enc_call(Opcode::AwaitCall, r, 0, ac_id),
        enc_rrr(Opcode::Ret, 0, 0, r, 0),
    ];
    let errs_a = verify_jbc_bytes("m_a.jbc", &encode_jbc(&m_a).unwrap()).unwrap_err();
    assert!(errs_a.iter().any(|d| d.code == "E_JBC_ASYNC_VIOLATION"), "{errs_a:?}");

    // Case B: AwaitCall 指向同步函数 sync_callee
    let mut m_b = orig.clone();
    let caller_idx = m_b
        .functions
        .iter()
        .position(|f| f.name == "async_caller")
        .unwrap();
    let sync_id = m_b
        .functions
        .iter()
        .position(|f| f.name == "sync_callee")
        .unwrap() as u32;
    let rb = m_b.functions[caller_idx].reg_types.len() as u16;
    m_b.functions[caller_idx].reg_types.push(RegTy::I64);
    m_b.functions[caller_idx].code = vec![
        enc_call(Opcode::AwaitCall, rb, 0, sync_id),
        enc_rrr(Opcode::Ret, 0, 0, rb, 0),
    ];
    let errs_b = verify_jbc_bytes("m_b.jbc", &encode_jbc(&m_b).unwrap()).unwrap_err();
    assert!(errs_b.iter().any(|d| d.code == "E_JBC_ASYNC_VIOLATION"), "{errs_b:?}");

    // Case C: 同步 Call 指向 IS_ASYNC 函数 async_callee
    let mut m_c = orig;
    let rc = m_c.functions[caller_idx].reg_types.len() as u16;
    m_c.functions[caller_idx].reg_types.push(RegTy::I64);
    m_c.functions[caller_idx].code = vec![
        enc_call(Opcode::Call, rc, 0, ac_id),
        enc_rrr(Opcode::Ret, 0, 0, rc, 0),
    ];
    let errs_c = verify_jbc_bytes("m_c.jbc", &encode_jbc(&m_c).unwrap()).unwrap_err();
    assert!(errs_c.iter().any(|d| d.code == "E_JBC_ASYNC_VIOLATION"), "{errs_c:?}");
}

#[test]
fn t2_16_verifier_p5b_rejects_live_ptr_across_await() {
    let base_src = r#"
struct Boxed { v: I64 }
effect Io {
    async fn ping() -> I64;
}
async fn probe() -> I64 uses [Io] {
    let b: Boxed = Boxed { v: 7 };
    let x: I64 = await Io.ping();
    return b.v + x;
}
"#;
    let (bytes, _) = jian::compile_to_jbc("t2_16.jian", base_src).unwrap();
    let mut m = decode_jbc("t2_16.jbc", &bytes).unwrap();
    let f = m.functions.iter_mut().find(|f| f.name == "probe").unwrap();
    let box_lid = f.frame_slots[0].layout_id;
    let r_ptr = f.reg_types.len() as u16;
    f.reg_types.push(RegTy::MutPtr(box_lid));
    let r_res = f.reg_types.len() as u16;
    f.reg_types.push(RegTy::I64);
    let r_v = f.reg_types.len() as u16;
    f.reg_types.push(RegTy::I64);

    // 伪造字节码：在 AwaitEffect 之前物化 r_ptr = FrameSlotPtr(0)，在 AwaitEffect 之后读取 LoadI64Off(r_ptr, 0)
    f.code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, r_ptr, 0),
        enc_call(Opcode::AwaitEffect, r_res, 0, 0),
        jian_vm::jbc::enc_ptr_off(Opcode::LoadI64Off, r_v, r_ptr, 0),
        enc_rrr(Opcode::AddI64, 0, r_v, r_v, r_res),
        enc_rrr(Opcode::Ret, 0, 0, r_v, 0),
    ];
    let errs = verify_jbc_bytes("t2_16_forged.jbc", &encode_jbc(&m).unwrap()).unwrap_err();
    assert!(
        errs.iter().any(|d| d.code == "E_JBC_ASYNC_VIOLATION"),
        "Verifier P5B must reject MutPtr live across AwaitEffect, got: {errs:?}"
    );
}

#[test]
fn t2_17_verifier_rejects_async_cold_state_or_state_view() {
    let base_src = r#"
state Cold { x: I64 }
fn reader(v: StateView<Cold>) -> I64 reads [Cold] uses [] {
    return v.x;
}
"#;
    let (bytes, _) = jian::compile_to_jbc("t2_17.jian", base_src).unwrap();
    let mut m = decode_jbc("t2_17.jbc", &bytes).unwrap();
    // 将带 StateView 与 reads_states 的函数强行置位 IS_ASYNC
    m.functions[0].fn_flags |= fn_flags::IS_ASYNC;
    let errs = verify_jbc_bytes("t2_17_forged.jbc", &encode_jbc(&m).unwrap()).unwrap_err();
    assert!(
        errs.iter().any(|d| d.code == "E_JBC_ASYNC_VIOLATION"),
        "expected E_JBC_ASYNC_VIOLATION, got: {errs:?}"
    );
}

#[test]
fn t2_18_v01_rejects_is_async_and_v02_opcodes() {
    let base_src = r#"
effect Io {
    async fn ping() -> I64;
}
async fn f() -> I64 uses [Io] {
    return await Io.ping();
}
"#;
    let (bytes, _) = jian::compile_to_jbc("t2_18.jian", base_src).unwrap();
    let mut m = decode_jbc("t2_18.jbc", &bytes).unwrap();
    // 强行降格为 format_minor == 1 但保留 IS_ASYNC 与 AwaitEffect
    m.format_minor = 1;
    let encoded_v1 = encode_jbc(&m).unwrap();
    let errs = verify_jbc_bytes("t2_18_v01.jbc", &encoded_v1).unwrap_err();
    assert!(
        !errs.is_empty(),
        "v0.1 bytecode carrying IS_ASYNC / AwaitEffect must be rejected"
    );
}

#[test]
fn t2_19_await_parser_precedence_and_disambiguation() {
    // 1. 验证 `await alias::Http.next_req(sid)?`、`!await pred()`、`(await fetch_rec()).id` 与 `await fetch_rec().id`
    let src = r#"
struct Rec {
    id: I64,
}
effect Http {
    async fn next_req(sid: U64) -> Result<Rec, Str>;
}
async fn pred() -> Bool uses [] {
    return false;
}
async fn fetch_rec() -> Rec uses [] {
    return Rec { id: 77 };
}
async fn test_prec(sid: U64) -> Result<I64, Str> uses [Http] {
    let r: Rec = await Http.next_req(sid)?;
    let b: Bool = !await pred();
    let id1: I64 = (await fetch_rec()).id;
    let id2: I64 = await fetch_rec().id;
    if b {
        return Result::Ok(r.id + id1 + id2);
    }
    return Result::Ok(0);
}
"#;
    let verified = compile_and_verify("t2_19.jian", src);
    let mut vm = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host = ScriptedAsyncHost::new(vec![AsyncEffectOutcome::Ready(HostVal::Sum {
        tag: 0,
        fields: vec![HostVal::Record(vec![HostVal::I64(10)])],
    })]);
    let step = vm
        .spawn_coro_by_name("test_prec", &[VmArg::Val(HostVal::U64(1))], &mut host)
        .unwrap();
    assert_eq!(
        step,
        CoroStep::Ready(HostVal::Sum {
            tag: 0,
            fields: vec![HostVal::I64(164)],
        })
    );

    // 2. 验证 `await (f())` 语法层清晰拒绝（无一等 Future 值）
    let bad_src = r#"
async fn f() -> I64 uses [] { return 1; }
async fn g() -> I64 uses [] { return await (f()); }
"#;
    let codes = check_err_codes("t2_19_bad.jian", bad_src);
    assert!(!codes.is_empty(), "await (f()) must fail parsing");
}

#[test]
fn t2_20_sync_call_rejects_async_and_max_coroutines_hard_limit() {
    // 1. 同步 Vm::call / Vm::run_main 必须前置拒绝 IS_ASYNC 函数且不执行任何副作用
    let src = r#"
effect Io { async fn ping() -> I64; }
async fn main() -> I64 uses [Console, Io] {
    let _: I64 = Console.println("SHOULD_NOT_RUN");
    return await Io.ping();
}
"#;
    let verified = compile_and_verify("t2_20.jian", src);
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let mut host = jian::vm::CaptureHost::new();
    let err = vm.run_main(&mut host).unwrap_err();
    assert!(
        matches!(err.trap, VmTrap::HostError(_)),
        "expected HostError on sync run_main for async fn, got {:?}",
        err.trap
    );
    assert!(
        host.stdout.is_empty(),
        "sync call on async fn must fail before executing any side effects"
    );

    // 2. VmConfig::max_coroutines 超出硬上限 65_536 时 Vm::new 必须返回 E_VM_CORO_POOL_EXHAUSTED
    let bad_cfg = VmConfig {
        max_coroutines: jian::vm::MAX_COROUTINES_HARD_LIMIT + 1,
        ..VmConfig::default()
    };
    let diag = Vm::new(verified, bad_cfg).err().expect("exceeding hard limit must fail");
    assert_eq!(diag.code, "E_VM_CORO_POOL_EXHAUSTED");
}
