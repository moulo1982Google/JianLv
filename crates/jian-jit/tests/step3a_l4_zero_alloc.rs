//! Step 3A Phase D L4 Counting Allocator 零堆分配实锤与 Release 性能门禁（`T7-01` & `T7-03`）。
//!
//! - `t7_01_counting_allocator_zero_heap_alloc_cold_paths`：
//!   通过 `#[global_allocator]` 包装 `std::alloc::System`，在预热与触碰 `thread_local!` 之后，
//!   对 B1 / B2 / B3 / `quant_pipeline` 冷核函数在 Tier-0、Tier-1 JIT、AOT 三端各连续执行 `1,000` 次
//!   `Vm::call`（标量 + `ColdView`）与 `Vm::call_raw`，严格断言 `alloc_calls == 0 && realloc_calls == 0`；
//! - `t7_03_release_perf_gate_b1_b2_b3_vs_rustc_o_and_aot_load_time`（`#[ignore]`）：
//!   在 Release 下同口径实测 B1 / B2 / B3 的 Tier-0、Tier-1 JIT、AOT 与 `rustc -O`（纯计算循环耗时），
//!   硬校验 CHECKSUM 一致且 Tier-1 JIT / AOT 均达到 `rustc -O` 的 `>= 70%`（`<= 1.5x`），
//!   同时量化 AOT 装载耗时显著优于同模块 JIT 编译耗时。

use jian_core::{compile_to_jbc, compile_to_rust};
use jian_jit::{AotCompiler, AotEngine, CraneliftJitEngine};
use jian_vm::abi::{encode_ptr, REGION_COLD};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::{ExecutionTier, Tier1Engine};
use jian_vm::vm::{CaptureHost, HostVal, RawRet, Vm, VmArg, VmConfig};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

// ==================== Counting Allocator ====================

struct CountingAlloc;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<u64> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<u64> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: `CountingAlloc` 将全部实际分配/释放完全委托给标准库 `System`，仅在线程局部计数标志开启时累加纯整数计数器，
// 绝不在 `alloc`/`realloc`/`dealloc` 内部触发二次堆分配。
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ENABLED.try_with(|en| {
            if en.get() {
                let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size() as u64));
            }
        });
        // SAFETY: 透传给系统全局分配器。
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: 透传给系统全局分配器。
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ENABLED.try_with(|en| {
            if en.get() {
                let _ = REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size as u64));
            }
        });
        // SAFETY: 透传给系统全局分配器。
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

/// 预触碰 TLS 消除首次初始化噪声后，对闭包运行区间严格断言 0 次堆分配与 0 次重分配。
fn assert_zero_alloc<F: FnOnce()>(label: &str, f: F) {
    // 先触碰全部 thread_local!，避免首次 TLS 懒初始化噪声
    COUNTING_ENABLED.with(|e| e.set(false));
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    COUNTING_ENABLED.with(|e| e.set(true));
    f();
    COUNTING_ENABLED.with(|e| e.set(false));

    let allocs = ALLOC_CALLS.with(|c| c.get());
    let reallocs = REALLOC_CALLS.with(|c| c.get());
    let bytes = ALLOC_BYTES.with(|b| b.get());
    assert!(
        allocs == 0 && reallocs == 0,
        "{label}: expected 0 heap allocations on cold path, observed allocs={allocs}, reallocs={reallocs}, bytes={bytes}"
    );
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_and_verify(rel_path: &str) -> (Vec<u8>, VerifiedModule) {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", full.display()));
    let (bytes, _) = compile_to_jbc(rel_path, &src)
        .unwrap_or_else(|e| panic!("compile_to_jbc({rel_path}) failed: {e:?}"));
    let ver = verify_jbc_bytes(rel_path, &bytes)
        .unwrap_or_else(|e| panic!("verify_jbc_bytes({rel_path}) failed: {e:?}"));
    (bytes, ver)
}

fn find_fn_id(ver: &VerifiedModule, name: &str) -> u32 {
    ver.module()
        .functions
        .iter()
        .position(|f| f.name == name)
        .unwrap_or_else(|| panic!("function '{name}' not found")) as u32
}

/// 按 B3 `bench_array_struct_scan.jian` 相同算法生成冷态 `DeskBook` 字节镜像。
fn build_b3_desk_book_bytes(ver: &VerifiedModule) -> (u32, Vec<u8>) {
    let lid = ver.module().cold_schemas[0].layout_id;
    let total_sz = ver.module().layouts[lid as usize].size as usize;
    let mut bytes = vec![0u8; total_sz];

    // DeskBook { entries: Array<OrderEntry, 1024> @ 0, threshold: Price @ 1024 * stride }
    // OrderEntry { id: I64 @0, px: Price @8, qty: Qty @16, side: Side(u8) @24, active: Bool(u8) @25, pad @26..32 } = 32B
    let stride = 32usize;
    let mut seed: i64 = 246813579;
    let mut id_val: i64 = 0;
    for i in 0..1024usize {
        id_val += 1;
        seed = (seed * 48271) % 2147483647;
        let px_whole = 3000 + (seed % 2000);
        let qty_whole = 1 + ((seed / 2000) % 50);
        let side: u8 = if (seed / 100000) % 2 == 0 { 0 } else { 1 };
        let active: u8 = u8::from((seed % 3) != 0);
        let off = i * stride;
        bytes[off..off + 8].copy_from_slice(&id_val.to_le_bytes());
        bytes[off + 8..off + 16].copy_from_slice(&(px_whole * 100_000_000).to_le_bytes());
        bytes[off + 16..off + 24].copy_from_slice(&(qty_whole * 100_000_000).to_le_bytes());
        bytes[off + 24] = side;
        bytes[off + 25] = active;
    }
    let threshold_off = 1024 * stride;
    bytes[threshold_off..threshold_off + 8]
        .copy_from_slice(&(3800i64 * 100_000_000).to_le_bytes());
    (lid, bytes)
}

/// 按 `examples/quant_pipeline.jian` 生成合法冷态 `DeskBook` 字节镜像。
fn build_quant_desk_book_bytes(ver: &VerifiedModule) -> (u32, Vec<u8>) {
    let lid = ver.module().cold_schemas[0].layout_id;
    let lay = &ver.module().layouts[lid as usize];
    let mut bytes = vec![0u8; lay.size as usize];
    // 通过布局字段表精确写入 `ticks: Array<I64, 4>` = [10, 20, 30, 40]
    let fields = lay.product_fields().expect("DeskBook fields");
    let ticks_off = fields
        .iter()
        .find(|f| f.name == "ticks")
        .expect("ticks field")
        .offset as usize;
    for (idx, val) in [10i64, 20, 30, 40].iter().enumerate() {
        let o = ticks_off + idx * 8;
        bytes[o..o + 8].copy_from_slice(&val.to_le_bytes());
    }
    (lid, bytes)
}

#[derive(Clone, Copy)]
enum BackendKind {
    Tier0,
    Tier1Jit,
    Aot,
}

impl BackendKind {
    fn name(self) -> &'static str {
        match self {
            Self::Tier0 => "Tier-0",
            Self::Tier1Jit => "Tier-1 JIT",
            Self::Aot => "AOT",
        }
    }
}

fn make_vm(kind: BackendKind, jbc: &[u8], ver: &VerifiedModule) -> Vm {
    let mut vm = Vm::new(ver.clone(), VmConfig::default()).expect("Vm::new");
    match kind {
        BackendKind::Tier0 => {}
        BackendKind::Tier1Jit => {
            let eng = CraneliftJitEngine::compile_all_eager(ver).expect("JIT compile");
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
        BackendKind::Aot => {
            let jaot = AotCompiler::compile_module_to_jaot(ver, jbc).expect("AOT compile");
            let eng = AotEngine::load_verified(ver, jbc, &jaot).expect("AOT load");
            vm.attach_tier1(Box::new(eng), ExecutionTier::JitEager);
        }
    }
    vm
}

#[test]
fn t7_01_counting_allocator_zero_heap_alloc_cold_paths() {
    let (b1_jbc, b1_ver) = load_and_verify("benchmarks/bench_fixed_settlement.jian");
    let (b2_jbc, b2_ver) = load_and_verify("benchmarks/bench_sm_million_steps.jian");
    let (b3_jbc, b3_ver) = load_and_verify("benchmarks/bench_array_struct_scan.jian");
    let (qp_jbc, qp_ver) = load_and_verify("examples/quant_pipeline.jian");

    let b1_fn = find_fn_id(&b1_ver, "run_settlement");
    let b2_fn = find_fn_id(&b2_ver, "run_sm_steps");
    let b3_fn = find_fn_id(&b3_ver, "scan_desk");
    let qp_fn = find_fn_id(&qp_ver, "sum_ticks");

    let (b3_lid, b3_cold_bytes) = build_b3_desk_book_bytes(&b3_ver);
    let (qp_lid, qp_cold_bytes) = build_quant_desk_book_bytes(&qp_ver);

    let mut host = CaptureHost::new();

    for kind in [BackendKind::Tier0, BackendKind::Tier1Jit, BackendKind::Aot] {
        // 1. B1: 标量参数 run_settlement(10) — Vm::call 与 Vm::call_raw 各 1,000 次均 0 堆分配
        let mut vm1 = make_vm(kind, &b1_jbc, &b1_ver);
        let expected_b1 = vm1
            .call(b1_fn, &[VmArg::Val(HostVal::I64(10))], &mut host)
            .unwrap();
        let expected_b1_raw = match expected_b1 {
            HostVal::I64(v) => RawRet::Val(v as u64),
            _ => unreachable!(),
        };
        assert_zero_alloc(&format!("B1 Vm::call ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm1
                    .call(b1_fn, &[VmArg::Val(HostVal::I64(10))], &mut host)
                    .unwrap();
                assert_eq!(r, expected_b1);
            }
        });
        assert_zero_alloc(&format!("B1 Vm::call_raw ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm1.call_raw(b1_fn, &[10u64], &mut host).unwrap();
                assert_eq!(r, expected_b1_raw);
            }
        });

        // 2. B2: 状态机内核 run_sm_steps(10) — Vm::call 与 Vm::call_raw 各 1,000 次均 0 堆分配
        let mut vm2 = make_vm(kind, &b2_jbc, &b2_ver);
        let expected_b2 = vm2
            .call(b2_fn, &[VmArg::Val(HostVal::I64(10))], &mut host)
            .unwrap();
        let expected_b2_raw = match expected_b2 {
            HostVal::I64(v) => RawRet::Val(v as u64),
            _ => unreachable!(),
        };
        assert_zero_alloc(&format!("B2 Vm::call ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm2
                    .call(b2_fn, &[VmArg::Val(HostVal::I64(10))], &mut host)
                    .unwrap();
                assert_eq!(r, expected_b2);
            }
        });
        assert_zero_alloc(&format!("B2 Vm::call_raw ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm2.call_raw(b2_fn, &[10u64], &mut host).unwrap();
                assert_eq!(r, expected_b2_raw);
            }
        });

        // 3. B3: 冷态 StateView<DeskBook> 扫描 scan_desk(view, 1) — Vm::call(ColdView) 与 Vm::call_raw 各 1,000 次均 0 堆分配
        let mut vm3 = make_vm(kind, &b3_jbc, &b3_ver);
        let b3_handle = vm3
            .alloc_cold_state(b3_lid, Some(&b3_cold_bytes))
            .expect("alloc B3 DeskBook");
        let b3_ptr = encode_ptr(REGION_COLD, b3_handle.offset);
        let expected_b3 = vm3
            .call(
                b3_fn,
                &[VmArg::ColdView(&b3_handle), VmArg::Val(HostVal::I64(1))],
                &mut host,
            )
            .unwrap();
        let expected_b3_raw = match expected_b3 {
            HostVal::I64(v) => RawRet::Val(v as u64),
            _ => unreachable!(),
        };
        assert_zero_alloc(&format!("B3 Vm::call ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm3
                    .call(
                        b3_fn,
                        &[VmArg::ColdView(&b3_handle), VmArg::Val(HostVal::I64(1))],
                        &mut host,
                    )
                    .unwrap();
                assert_eq!(r, expected_b3);
            }
        });
        assert_zero_alloc(&format!("B3 Vm::call_raw ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm3.call_raw(b3_fn, &[b3_ptr, 1u64], &mut host).unwrap();
                assert_eq!(r, expected_b3_raw);
            }
        });

        // 4. quant_pipeline: 冷态 sum_ticks(view) — Vm::call(ColdView) 与 Vm::call_raw 各 1,000 次均 0 堆分配
        let mut vm_qp = make_vm(kind, &qp_jbc, &qp_ver);
        let qp_handle = vm_qp
            .alloc_cold_state(qp_lid, Some(&qp_cold_bytes))
            .expect("alloc quant DeskBook");
        let qp_ptr = encode_ptr(REGION_COLD, qp_handle.offset);
        let expected_qp = vm_qp
            .call(qp_fn, &[VmArg::ColdView(&qp_handle)], &mut host)
            .unwrap();
        assert_eq!(expected_qp, HostVal::I64(100));
        assert_zero_alloc(&format!("quant_pipeline Vm::call ({})", kind.name()), || {
            for _ in 0..1_000 {
                let r = vm_qp
                    .call(qp_fn, &[VmArg::ColdView(&qp_handle)], &mut host)
                    .unwrap();
                assert_eq!(r, HostVal::I64(100));
            }
        });
        assert_zero_alloc(
            &format!("quant_pipeline Vm::call_raw ({})", kind.name()),
            || {
                for _ in 0..1_000 {
                    let r = vm_qp.call_raw(qp_fn, &[qp_ptr], &mut host).unwrap();
                    assert_eq!(r, RawRet::Val(100));
                }
            },
        );
    }
}

/// 生成独立 `rustc -O` 对照二进制并在进程内精确测量纯计算核心循环耗时（排除进程启动噪声）。
fn measure_rustc_o_kernel(tag: &str, rel_jian: &str, harness_main_rs: &str) -> (f64, i64) {
    let full = repo_root().join(rel_jian);
    let src = fs::read_to_string(&full).expect("read bench jian");
    let (mut rs_code, _) = compile_to_rust(rel_jian, &src).expect("compile_to_rust");
    // 去掉转译出的原始 `fn main()`（如有）或替换为精确内联计时 harness
    if let Some(pos) = rs_code.find("fn main(") {
        rs_code.truncate(pos);
    }
    rs_code.push('\n');
    rs_code.push_str(harness_main_rs);

    let dir = std::env::temp_dir()
        .join("jian_step3a_bench_rustc")
        .join(format!("{tag}_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let rs_path = dir.join(format!("{tag}.rs"));
    let exe_path = dir.join(if cfg!(windows) {
        format!("{tag}.exe")
    } else {
        tag.to_string()
    });
    fs::write(&rs_path, &rs_code).unwrap();

    let comp = Command::new("rustc")
        .args([
            "-O",
            "-A",
            "warnings",
            rs_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("invoke rustc -O");
    assert!(
        comp.status.success(),
        "rustc -O {tag} failed:\n{}",
        String::from_utf8_lossy(&comp.stderr)
    );

    let run = Command::new(&exe_path).output().expect("run rustc -O bench");
    assert!(
        run.status.success(),
        "rustc -O {tag} exec failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let mut median_ms = None;
    let mut checksum = None;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("MEDIAN_MS=") {
            median_ms = rest.trim().parse::<f64>().ok();
        } else if let Some(rest) = line.strip_prefix("CHECKSUM=") {
            checksum = rest.trim().parse::<i64>().ok();
        }
    }
    let _ = fs::remove_dir_all(&dir);
    (
        median_ms.expect("MEDIAN_MS from rustc -O"),
        checksum.expect("CHECKSUM from rustc -O"),
    )
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
#[ignore = "Release 性能验收门禁：使用 cargo test --release -p jian-jit --test step3a_l4_zero_alloc -- --ignored --nocapture 运行"]
fn t7_03_release_perf_gate_b1_b2_b3_vs_rustc_o_and_aot_load_time() {
    let (b1_jbc, b1_ver) = load_and_verify("benchmarks/bench_fixed_settlement.jian");
    let (b2_jbc, b2_ver) = load_and_verify("benchmarks/bench_sm_million_steps.jian");
    let (b3_jbc, b3_ver) = load_and_verify("benchmarks/bench_array_struct_scan.jian");

    let b1_fn = find_fn_id(&b1_ver, "run_settlement");
    let b2_fn = find_fn_id(&b2_ver, "run_sm_steps");
    let b3_fn = find_fn_id(&b3_ver, "scan_desk");
    let (b3_lid, b3_cold_bytes) = build_b3_desk_book_bytes(&b3_ver);

    // 1. 量化 AOT 装载耗时 vs 同模块 JIT 编译耗时
    let b2_jaot = AotCompiler::compile_module_to_jaot(&b2_ver, &b2_jbc).expect("compile B2 jaot");
    let t_jit0 = Instant::now();
    let _jit_b2 = CraneliftJitEngine::compile_all_eager(&b2_ver).expect("JIT B2");
    let jit_compile_us = t_jit0.elapsed().as_micros();

    let t_aot0 = Instant::now();
    let aot_b2 = AotEngine::load_verified(&b2_ver, &b2_jbc, &b2_jaot).expect("AOT B2");
    let aot_load_us = t_aot0.elapsed().as_micros();
    assert!(aot_b2.stats().aot_loaded);
    assert_eq!(aot_b2.stats().compile_time_us, 0);
    println!(
        "[T7-03 Setup] B2 Cranelift JIT compile = {jit_compile_us} us, AOT load_verified = {aot_load_us} us (speedup {:.1}x)",
        (jit_compile_us.max(1) as f64) / (aot_load_us.max(1) as f64)
    );
    assert!(
        aot_load_us < jit_compile_us,
        "AOT load ({aot_load_us}us) must be faster than JIT compile ({jit_compile_us}us)"
    );

    // 2. B1 (2,000,000 次定点结算)
    let (b1_rust_ms, b1_rust_cs) = measure_rustc_o_kernel(
        "b1",
        "benchmarks/bench_fixed_settlement.jian",
        r#"
fn main() {
    let mut times = Vec::new();
    let mut cs = 0i64;
    let _ = std::hint::black_box(run_settlement(std::hint::black_box(2_000_000)));
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        cs = std::hint::black_box(run_settlement(std::hint::black_box(2_000_000)));
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    println!("MEDIAN_MS={:.4}", times[2]);
    println!("CHECKSUM={}", cs);
}
"#,
    );

    // 3. B2 (1,000,000 次 5 态 6 事件状态机 .step())
    let (b2_rust_ms, b2_rust_cs) = measure_rustc_o_kernel(
        "b2",
        "benchmarks/bench_sm_million_steps.jian",
        r#"
fn main() {
    let mut times = Vec::new();
    let mut cs = 0i64;
    let _ = std::hint::black_box(run_sm_steps(std::hint::black_box(1_000_000)));
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        cs = std::hint::black_box(run_sm_steps(std::hint::black_box(1_000_000)));
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    println!("MEDIAN_MS={:.4}", times[2]);
    println!("CHECKSUM={}", cs);
}
"#,
    );

    // 4. B3 (1,024 × 1,000 冷态扁平扫描)
    let (b3_rust_ms, b3_rust_cs) = measure_rustc_o_kernel(
        "b3",
        "benchmarks/bench_array_struct_scan.jian",
        r#"
fn main() {
    let empty = OrderEntry { id: 0, px: Price::from_raw(0), qty: Qty::from_raw(0), side: Side::Buy, active: false };
    let mut entries: [OrderEntry; 1024] = std::array::from_fn(|_| empty.clone());
    let mut seed: i64 = 246813579;
    let mut id_val: i64 = 0;
    for i in 0..1024usize {
        id_val += 1;
        seed = (seed * 48271) % 2147483647;
        let px_whole = 3000 + (seed % 2000);
        let qty_whole = 1 + ((seed / 2000) % 50);
        let side = if (seed / 100000) % 2 == 0 { Side::Buy } else { Side::Sell };
        let active = (seed % 3) != 0;
        entries[i] = OrderEntry { id: id_val, px: Price::from_raw(px_whole * 100_000_000), qty: Qty::from_raw(qty_whole * 100_000_000), side, active };
    }
    let book = DeskBook { entries, threshold: Price::from_raw(3800 * 100_000_000) };
    let mut times = Vec::new();
    let mut cs = 0i64;
    let _ = std::hint::black_box(scan_desk(&book, std::hint::black_box(1000)));
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        cs = std::hint::black_box(scan_desk(&book, std::hint::black_box(1000)));
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    println!("MEDIAN_MS={:.4}", times[2]);
    println!("CHECKSUM={}", cs);
}
"#,
    );

    let mut host = CaptureHost::new();

    // 统一在 Tier-0 / Tier-1 JIT / AOT 上实测 B1 / B2 / B3
    let mut bench_run = |kind: BackendKind,
                     jbc: &[u8],
                     ver: &VerifiedModule,
                     fn_id: u32,
                     arg: u64,
                     cold: Option<(u32, &[u8])>,
                     runs: usize|
     -> (f64, i64) {
        let mut vm = make_vm(kind, jbc, ver);
        let cold_ptr = cold.map(|(lid, bytes)| {
            let h = vm.alloc_cold_state(lid, Some(bytes)).unwrap();
            encode_ptr(REGION_COLD, h.offset)
        });
        let exec = |vm: &mut Vm, host: &mut CaptureHost| -> i64 {
            let ret = if let Some(cp) = cold_ptr {
                vm.call_raw(fn_id, &[cp, arg], host).unwrap()
            } else {
                vm.call_raw(fn_id, &[arg], host).unwrap()
            };
            match ret {
                RawRet::Val(v) => v as i64,
                other => panic!("unexpected ret {other:?}"),
            }
        };
        // 1 次预热
        let cs = exec(&mut vm, &mut host);
        let mut samples = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let v = exec(&mut vm, &mut host);
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(v, cs);
        }
        (median_ms(samples), cs)
    };

    let (b1_t0, b1_cs0) = bench_run(BackendKind::Tier0, &b1_jbc, &b1_ver, b1_fn, 2_000_000, None, 3);
    let (b1_jit, b1_cs1) = bench_run(BackendKind::Tier1Jit, &b1_jbc, &b1_ver, b1_fn, 2_000_000, None, 5);
    let (b1_aot, b1_csa) = bench_run(BackendKind::Aot, &b1_jbc, &b1_ver, b1_fn, 2_000_000, None, 5);
    assert_eq!(b1_rust_cs, b1_cs0);
    assert_eq!(b1_rust_cs, b1_cs1);
    assert_eq!(b1_rust_cs, b1_csa);

    let (b2_t0, b2_cs0) = bench_run(BackendKind::Tier0, &b2_jbc, &b2_ver, b2_fn, 1_000_000, None, 3);
    let (b2_jit, b2_cs1) = bench_run(BackendKind::Tier1Jit, &b2_jbc, &b2_ver, b2_fn, 1_000_000, None, 5);
    let (b2_aot, b2_csa) = bench_run(BackendKind::Aot, &b2_jbc, &b2_ver, b2_fn, 1_000_000, None, 5);
    assert_eq!(b2_rust_cs, b2_cs0);
    assert_eq!(b2_rust_cs, b2_cs1);
    assert_eq!(b2_rust_cs, b2_csa);

    let (b3_t0, b3_cs0) = bench_run(
        BackendKind::Tier0,
        &b3_jbc,
        &b3_ver,
        b3_fn,
        1_000,
        Some((b3_lid, &b3_cold_bytes)),
        3,
    );
    let (b3_jit, b3_cs1) = bench_run(
        BackendKind::Tier1Jit,
        &b3_jbc,
        &b3_ver,
        b3_fn,
        1_000,
        Some((b3_lid, &b3_cold_bytes)),
        5,
    );
    let (b3_aot, b3_csa) = bench_run(
        BackendKind::Aot,
        &b3_jbc,
        &b3_ver,
        b3_fn,
        1_000,
        Some((b3_lid, &b3_cold_bytes)),
        5,
    );
    assert_eq!(b3_rust_cs, b3_cs0);
    assert_eq!(b3_rust_cs, b3_cs1);
    assert_eq!(b3_rust_cs, b3_csa);

    println!("\n=== Step 3A Release Performance Gate (B1 / B2 / B3 vs rustc -O) ===");
    let mut failures = Vec::new();
    for (name, r_ms, t0_ms, jit_ms, aot_ms, cs) in [
        ("B1 (2M fixed settlement)", b1_rust_ms, b1_t0, b1_jit, b1_aot, b1_rust_cs),
        ("B2 (1M state machine)  ", b2_rust_ms, b2_t0, b2_jit, b2_aot, b2_rust_cs),
        ("B3 (1024x1000 coldscan)", b3_rust_ms, b3_t0, b3_jit, b3_aot, b3_rust_cs),
    ] {
        let jit_ratio = jit_ms / r_ms;
        let aot_ratio = aot_ms / r_ms;
        let jit_pct = (r_ms / jit_ms) * 100.0;
        let aot_pct = (r_ms / aot_ms) * 100.0;
        println!(
            "{name} | CS={cs} | rustc -O={r_ms:.2}ms | Tier-0={t0_ms:.2}ms | JIT={jit_ms:.2}ms ({jit_ratio:.2}x, {jit_pct:.1}%) | AOT={aot_ms:.2}ms ({aot_ratio:.2}x, {aot_pct:.1}%)"
        );
        if jit_ratio > 1.50 {
            failures.push(format!(
                "{name}: Tier-1 JIT ({jit_ms:.2}ms) exceeded 1.50x of rustc -O ({r_ms:.2}ms, ratio={jit_ratio:.2}x)"
            ));
        }
        if aot_ratio > 1.50 {
            failures.push(format!(
                "{name}: AOT ({aot_ms:.2}ms) exceeded 1.50x of rustc -O ({r_ms:.2}ms, ratio={aot_ratio:.2}x)"
            ));
        }
    }
    // B4：Tier-0 默认 `.jbc` 冷启动（解码 + 6 阶段 Verifier + VM 构造 + run_main）< 10 ms 零回归校验（闭环 Major-03）
    let (b4_jbc, _) = load_and_verify("benchmarks/bench_cold_start.jian");
    let mut b4_samples = Vec::with_capacity(20);
    for _ in 0..20 {
        let t0 = Instant::now();
        let ver = verify_jbc_bytes("bench_cold_start.jbc", &b4_jbc).expect("verify B4");
        let mut vm = Vm::new(ver, VmConfig::default()).expect("new B4 vm");
        let mut h = CaptureHost::new();
        let rc = vm.run_main(&mut h).expect("run B4 main");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rc, 0);
        assert!(h.stdout.contains("CHECKSUM=42"), "B4 stdout={}", h.stdout);
        b4_samples.push(ms);
    }
    let b4_med_ms = median_ms(b4_samples);
    println!("B4 (Tier-0 .jbc cold verify+init+run, 20 runs) | median={b4_med_ms:.3}ms (gate < 10.00ms)");
    if b4_med_ms >= 10.0 {
        failures.push(format!(
            "B4 (Tier-0 .jbc cold startup): median {b4_med_ms:.3}ms exceeded 10.00ms gate"
        ));
    }

    assert!(
        failures.is_empty(),
        "Release performance gate failed:\n{}",
        failures.join("\n")
    );
}
