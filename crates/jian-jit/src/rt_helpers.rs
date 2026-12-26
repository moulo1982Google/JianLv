//! Tier-1 JIT 与 `--aot` 共用的 `extern "C"` 运行时辅助表与统一安全调用入口（Step 3A §3.2）。
//!
//! 内存与 FFI 安全不变量（闭环 C-01 / C-02 / C-03 / M-01）：
//! 1. `JitBridgeState` 仅存原始指针 `vm_ptr`/`tier1_ptr`/`host_ptr`，绝不长期持有 `&mut VmCore`；
//! 2. 每次 `jit_rt_*` 在独立内部块使用 `&mut *vm_ptr` 并待该可变借用完全结束后，
//!    再一次性重新派生 `ctx.{cold_ptr, stack_ptr, reg_ptr, hot_counters_ptr, strings_len}`，严守 Stacked/Tree Borrows；
//! 3. 全部 `extern "C"` 顶层包覆 `catch_unwind(AssertUnwindSafe(...))` 作为 `panic = "unwind"` 宿主回调展开防火墙；
//! 4. 全部正常执行路径零堆分配（参数窗口使用栈定长 `[u64; MAX_JIT_CALL_ARGS]`）。

use crate::abi_ctx::{
    jit_code_to_vm_trap, vm_trap_to_jit_code, JitBridgeState, JitCoroEntryFn, JitRtTable,
    JitSyncEntryFn, JitVmCtx, EXEC_OK, EXEC_SUSPEND_AWAIT, MAX_JIT_CALL_ARGS, TRAP_FIXED_OVERFLOW,
    TRAP_HOST_ERROR, TRAP_INDEX_OUT_OF_BOUNDS, TRAP_OUT_OF_FUEL, TRAP_UNREACHABLE,
};
use jian_vm::jbc::{fn_flags, RegTy};
use jian_vm::jit_hook::{JitCoroSegmentOutcome, Tier1Engine};
use jian_vm::vm::{HostHandler, JitOpError, RawRet, VmCore, VmTrap, VmTrapError};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// 全局只读运行时辅助函数表（由 `CraneliftJitEngine` 与 `AotEngine` 共同绑定至 `ctx.rt_table`）。
pub static JIT_RT_TABLE: JitRtTable = JitRtTable {
    mul_price_qty_slow: jit_rt_mul_price_qty_slow,
    mul_fixed_bps_slow: jit_rt_mul_fixed_bps_slow,
    fixed_from_int_write: jit_rt_fixed_from_int_write,
    narrow_or_method_op: jit_rt_narrow_or_method_op,
    i128_op: jit_rt_i128_op,
    cmp_eq_op: jit_rt_cmp_eq_op,
    zero_stack_range: jit_rt_zero_stack_range,
    copy_bytes: jit_rt_copy_bytes,
    container_op: jit_rt_container_op,
    call_fallback: jit_rt_call_fallback,
    effect_call: jit_rt_effect_call,
    push_handler: jit_rt_push_handler,
    pop_handler: jit_rt_pop_handler,
    save_handler_mark: jit_rt_save_handler_mark,
    restore_handler_mark: jit_rt_restore_handler_mark,
    append_trap_frame: jit_rt_append_trap_frame,
    derive_or_str_op: jit_rt_derive_or_str_op,
    hot_heap_op: jit_rt_hot_heap_op,
};

/// 一次性从 `*mut VmCore` 重新派生全部固定缓冲区指针与标量状态写回 `JitVmCtx`。
///
/// 每次对同一 `Vec` 字段仅发起单次切片借用同时取回 `ptr` 与 `len`，杜绝二次借用导致 Stacked Borrows 失活。
#[inline]
unsafe fn refresh_ctx_from_vm(ctx: *mut JitVmCtx, vm_ptr: *mut VmCore) {
    // SAFETY: 调用方保证此前所有 `&mut VmCore` 临时借用均已退出，`ctx` 与 `vm_ptr` 均有效且对齐。
    unsafe {
        let vm = &mut *vm_ptr;
        {
            let cold = vm.cold_mem_slice();
            (*ctx).cold_ptr = cold.as_ptr();
            (*ctx).cold_len = cold.len();
        }
        {
            let stack = vm.stack_mem_mut_slice();
            (*ctx).stack_ptr = stack.as_mut_ptr();
            (*ctx).stack_len = stack.len();
        }
        {
            let regs = vm.reg_stack_mut_slice();
            (*ctx).reg_ptr = regs.as_mut_ptr();
            (*ctx).reg_len = regs.len();
        }
        {
            let hc = vm.hot_counters_mut_slice();
            (*ctx).hot_counters_ptr = hc.as_mut_ptr();
            (*ctx).hot_counters_len = hc.len();
        }
        (*ctx).strings_len = vm.strings_len();
        (*ctx).stack_top = vm.stack_top();
        (*ctx).call_depth = vm.call_depth();
        (*ctx).fuel_remaining = vm.fuel_remaining();
    }
}

/// 将 `JitVmCtx` 当前标量状态同步入 `VmCore`，执行安全闭包并在借用结束后刷新全部上下文指针。
#[inline]
unsafe fn with_vm_and_bridge<R, F>(ctx: *mut JitVmCtx, f: F) -> R
where
    F: FnOnce(&mut VmCore, &mut JitBridgeState) -> R,
{
    // SAFETY: `ctx` 与 `(*ctx).bridge_ptr` 由顶层 `invoke_*_entry` 在活动栈帧上构造且期间有效；
    // `vm_ptr` 在内层独立块中短暂重建 `&mut VmCore`，离开块后即调用 `refresh_ctx_from_vm` 刷新裸指针。
    unsafe {
        let bridge = &mut *((*ctx).bridge_ptr as *mut JitBridgeState);
        let vm_ptr = bridge.vm_ptr;
        let out = {
            let vm = &mut *vm_ptr;
            vm.set_stack_top((*ctx).stack_top);
            vm.set_call_depth((*ctx).call_depth);
            vm.set_fuel_remaining((*ctx).fuel_remaining);
            f(vm, bridge)
        };
        refresh_ctx_from_vm(ctx, vm_ptr);
        out
    }
}

#[derive(Clone, Copy)]
struct UnwindRollbackMark {
    reg_top: usize,
    hot_frame_len: usize,
    stack_top: usize,
    call_depth: u32,
    handler_mark: Option<u64>,
}

/// 在可能进入 Tier-0/宿主回调的 FFI 入口前快照 `VmCore` 水位与处理器栈标记，供 panic 展开时精确回滚（闭环 Minor-02）。
unsafe fn capture_unwind_rollback(ctx: *mut JitVmCtx) -> Option<UnwindRollbackMark> {
    if ctx.is_null() {
        return None;
    }
    // SAFETY: `ctx` 与 `bridge_ptr` 由顶层活动栈帧构造且当前无 `&mut VmCore` 存活。
    unsafe {
        if (*ctx).bridge_ptr.is_null() {
            return None;
        }
        let bridge = &*((*ctx).bridge_ptr as *const JitBridgeState);
        let vm = &*bridge.vm_ptr;
        Some(UnwindRollbackMark {
            reg_top: vm.reg_top(),
            hot_frame_len: vm.active_hot_frames_len(),
            stack_top: (*ctx).stack_top,
            call_depth: (*ctx).call_depth,
            handler_mark: vm.save_handler_mark().ok(),
        })
    }
}

/// 捕获穿过 FFI 边界的宿主 panic（`panic = "unwind"`），回滚中间帧水位并安全落盘为 `VmTrap::HostError`。
unsafe fn record_ffi_panic(
    ctx: *mut JitVmCtx,
    payload: Box<dyn std::any::Any + Send>,
    pc: u32,
    rollback: Option<UnwindRollbackMark>,
) -> u32 {
    let detail = if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    };
    if !ctx.is_null() {
        // SAFETY: `ctx` 位于顶层活动栈帧，若 `bridge_ptr` 非空则重建 `vm_ptr` 回滚水位、刷新指针并写入 `pending_trap`。
        unsafe {
            if !(*ctx).bridge_ptr.is_null() {
                let bridge = &mut *((*ctx).bridge_ptr as *mut JitBridgeState);
                let vm_ptr = bridge.vm_ptr;
                if let Some(rb) = rollback {
                    let vm = &mut *vm_ptr;
                    vm.truncate_active_hot_frames(rb.hot_frame_len);
                    vm.set_reg_top(rb.reg_top);
                    vm.set_stack_top(rb.stack_top);
                    vm.set_call_depth(rb.call_depth);
                    if let Some(mark) = rb.handler_mark {
                        vm.restore_handler_mark(mark);
                    }
                    (*ctx).stack_top = rb.stack_top;
                    (*ctx).call_depth = rb.call_depth;
                }
                refresh_ctx_from_vm(ctx, vm_ptr);
                (*ctx).trap_code = TRAP_HOST_ERROR;
                (*ctx).trap_pc = pc;
                (*ctx).trap_fn_id = u32::MAX;
                bridge.pending_trap = Some(Box::new(VmTrapError {
                    trap: VmTrap::HostError(format!(
                        "host panic caught at Tier-1 FFI boundary: {detail}"
                    )),
                    backtrace: Vec::new(),
                    index_oob: None,
                    fuel_limit: None,
                }));
            }
        }
    }
    TRAP_HOST_ERROR
}

/// 按当前 `ctx` 的叶子陷阱字段物化 `VmTrapError`（供顶层退出或首次传播帧调用）。
fn materialize_ctx_leaf_trap(
    ctx: &JitVmCtx,
    vm: &VmCore,
    pending_host_msg: Option<String>,
) -> Box<VmTrapError> {
    let trap = if ctx.trap_code == TRAP_HOST_ERROR {
        if let Some(msg) = pending_host_msg {
            VmTrap::HostError(msg)
        } else {
            jit_code_to_vm_trap(ctx.trap_code)
        }
    } else {
        jit_code_to_vm_trap(ctx.trap_code)
    };
    let mut err = if ctx.trap_fn_id == u32::MAX {
        VmTrapError {
            trap,
            backtrace: Vec::new(),
            index_oob: None,
            fuel_limit: None,
        }
    } else {
        vm.build_trap_for_fn(ctx.trap_fn_id as usize, trap, ctx.trap_pc as usize)
    };
    if ctx.trap_code == TRAP_INDEX_OUT_OF_BOUNDS {
        err.index_oob = Some((ctx.trap_aux0, ctx.trap_aux1));
    } else if ctx.trap_code == TRAP_OUT_OF_FUEL {
        err.fuel_limit = Some(ctx.trap_aux1);
    }
    Box::new(err)
}

extern "C" fn jit_rt_mul_price_qty_slow(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64 {
    match jian_vm::vm::fast_mul_price_qty(a, b) {
        Some(v) => v,
        None => {
            if !ctx.is_null() {
                // SAFETY: `ctx` 为本次活动调用栈帧上的有效上下文指针。
                unsafe {
                    (*ctx).trap_code = TRAP_FIXED_OVERFLOW;
                    (*ctx).trap_pc = pc;
                }
            }
            0
        }
    }
}

extern "C" fn jit_rt_mul_fixed_bps_slow(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64 {
    match jian_vm::vm::fast_mul_fixed_bps(a, b) {
        Some(v) => v,
        None => {
            if !ctx.is_null() {
                // SAFETY: `ctx` 为本次活动调用栈帧上的有效上下文指针。
                unsafe {
                    (*ctx).trap_code = TRAP_FIXED_OVERFLOW;
                    (*ctx).trap_pc = pc;
                }
            }
            0
        }
    }
}

extern "C" fn jit_rt_fixed_from_int_write(
    ctx: *mut JitVmCtx,
    dst_ptr: u64,
    opt_lid: u32,
    val: i64,
    scale: u32,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 与 `bridge_ptr` 由活动调用栈帧担保有效。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_fixed_from_int(dst_ptr, opt_lid, val, scale as u8) {
                Ok(()) => EXEC_OK,
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_narrow_or_method_op(
    ctx: *mut JitVmCtx,
    op_aux: u32,
    dst_lid: u32,
    a: u64,
    b: u64,
    opt_dst_ptr: u64,
    out_val: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || out_val.is_null() {
            return TRAP_UNREACHABLE;
        }
        let op_u8 = ((op_aux >> 8) & 0xFF) as u8;
        let aux = (op_aux & 0xFF) as u8;
        // SAFETY: `ctx` 与 `out_val` 均位于本次调用有效栈帧上。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| {
                match vm.jit_narrow_or_method_op(op_u8, aux, dst_lid, a, b, opt_dst_ptr) {
                    Ok(v) => {
                        *out_val = v;
                        EXEC_OK
                    }
                    Err(t) => {
                        (*ctx).trap_pc = pc;
                        vm_trap_to_jit_code(&t)
                    }
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_i128_op(
    ctx: *mut JitVmCtx,
    op_aux: u32,
    dst_lid: u32,
    args_ptr: *const u64,
    opt_dst_ptr: u64,
    out_pair: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || args_ptr.is_null() || out_pair.is_null() {
            return TRAP_UNREACHABLE;
        }
        let op_u8 = ((op_aux >> 8) & 0xFF) as u8;
        let aux = (op_aux & 0xFF) as u8;
        // SAFETY: `args_ptr` 指向 4 槽 `[u64; 4]`，`out_pair` 指向 2 槽 `[u64; 2]`，均由生成码栈槽保证有效。
        unsafe {
            let args = [
                *args_ptr,
                *args_ptr.add(1),
                *args_ptr.add(2),
                *args_ptr.add(3),
            ];
            with_vm_and_bridge(ctx, |vm, _| {
                match vm.jit_i128_op(op_u8, aux, dst_lid, &args, opt_dst_ptr) {
                    Ok((lo, hi)) => {
                        *out_pair = lo;
                        *out_pair.add(1) = hi;
                        EXEC_OK
                    }
                    Err(t) => {
                        (*ctx).trap_pc = pc;
                        vm_trap_to_jit_code(&t)
                    }
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_cmp_eq_op(
    ctx: *mut JitVmCtx,
    op_aux: u32,
    lid: u32,
    a: u64,
    b: u64,
    out_val: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || out_val.is_null() {
            return TRAP_UNREACHABLE;
        }
        let op_u8 = ((op_aux >> 8) & 0xFF) as u8;
        let aux = (op_aux & 0xFF) as u8;
        // SAFETY: `ctx` 与 `out_val` 均位于本次调用有效栈帧上。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_cmp_eq_op(op_u8, aux, lid, a, b) {
                Ok(v) => {
                    *out_val = v;
                    EXEC_OK
                }
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_zero_stack_range(
    ctx: *mut JitVmCtx,
    off: usize,
    len: usize,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 由活动调用栈帧担保有效。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_zero_stack_range(off, len) {
                Ok(()) => EXEC_OK,
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_copy_bytes(
    ctx: *mut JitVmCtx,
    dst_ptr: u64,
    src_ptr: u64,
    len: usize,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 由活动调用栈帧担保有效。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_copy_bytes(dst_ptr, src_ptr, len) {
                Ok(()) => EXEC_OK,
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_container_op(
    ctx: *mut JitVmCtx,
    op_u32: u32,
    dst_lid: u32,
    a_lid: u32,
    args_ptr: *const u64,
    out_val: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || args_ptr.is_null() || out_val.is_null() {
            return TRAP_UNREACHABLE;
        }
        let op_u8 = (op_u32 & 0xFF) as u8;
        // SAFETY: `args_ptr` 指向生成码提供的 4 槽栈数组，`out_val` 指向有效栈槽。
        unsafe {
            let args = [
                *args_ptr,
                *args_ptr.add(1),
                *args_ptr.add(2),
                *args_ptr.add(3),
            ];
            with_vm_and_bridge(ctx, |vm, _| {
                match vm.jit_container_op(op_u8, dst_lid, a_lid, &args) {
                    Ok(v) => {
                        *out_val = v;
                        EXEC_OK
                    }
                    Err(JitOpError::IndexOob { idx, len }) => {
                        (*ctx).trap_pc = pc;
                        (*ctx).trap_aux0 = idx;
                        (*ctx).trap_aux1 = len;
                        TRAP_INDEX_OUT_OF_BOUNDS
                    }
                    Err(JitOpError::Trap(t)) => {
                        (*ctx).trap_pc = pc;
                        vm_trap_to_jit_code(&t)
                    }
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_call_fallback(
    ctx: *mut JitVmCtx,
    callee_id: u32,
    args_ptr: *const u64,
    pslots: u32,
    ret_out: *mut u64,
    pc: u32,
) -> u32 {
    // SAFETY: 在进入可能 panic 的 Tier-0/宿主子调用前快照水位，以便展开时零泄漏回滚。
    let rollback = unsafe { capture_unwind_rollback(ctx) };
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || ret_out.is_null() {
            return TRAP_UNREACHABLE;
        }
        let n = pslots as usize;
        if n > MAX_JIT_CALL_ARGS || (n > 0 && args_ptr.is_null()) {
            return TRAP_UNREACHABLE;
        }
        let mut arg_buf = [0u64; MAX_JIT_CALL_ARGS];
        if n > 0 {
            // SAFETY: 生成码确保 `args_ptr` 至少包含 `pslots` 个连续有效 `u64` 槽位。
            unsafe {
                std::ptr::copy_nonoverlapping(args_ptr, arg_buf.as_mut_ptr(), n);
            }
        }
        // SAFETY: `ctx` 与 `bridge` 均有效；`tier1_ptr` 为只读共享 `&dyn Tier1Engine` 支持任意深度安全重入。
        unsafe {
            with_vm_and_bridge(ctx, |vm, bridge| {
                let host = &mut *bridge.host_ptr;
                let tier1 = &*bridge.tier1_ptr;
                match vm.jit_call_fallback(callee_id, &arg_buf[..n], host, Some(tier1)) {
                    Ok(RawRet::Void) => {
                        *ret_out = 0;
                        EXEC_OK
                    }
                    Ok(RawRet::Val(v)) => {
                        *ret_out = v;
                        EXEC_OK
                    }
                    Ok(RawRet::I128(lo, hi)) => {
                        *ret_out = lo;
                        *ret_out.add(1) = hi;
                        EXEC_OK
                    }
                    Err(err) => {
                        let code = vm_trap_to_jit_code(&err.trap);
                        (*ctx).trap_pc = pc;
                        bridge.pending_trap = Some(err);
                        code
                    }
                }
            })
        }
    }))
    .unwrap_or_else(|payload| {
        // SAFETY: FFI 展开防火墙捕获宿主回调 panic，回滚中间帧水位并安全降级为 `HostError` 陷阱码。
        unsafe { record_ffi_panic(ctx, payload, pc, rollback) }
    })
}

extern "C" fn jit_rt_effect_call(
    ctx: *mut JitVmCtx,
    site_id: u32,
    args_ptr: *const u64,
    pslots: u32,
    ret_out: *mut u64,
    pc: u32,
) -> u32 {
    // SAFETY: 在进入可能 panic 的 `with`/宿主效应回调前快照水位，以便展开时零泄漏回滚。
    let rollback = unsafe { capture_unwind_rollback(ctx) };
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || ret_out.is_null() {
            return TRAP_UNREACHABLE;
        }
        let n = pslots as usize;
        if n > MAX_JIT_CALL_ARGS || (n > 0 && args_ptr.is_null()) {
            return TRAP_UNREACHABLE;
        }
        let mut arg_buf = [0u64; MAX_JIT_CALL_ARGS];
        if n > 0 {
            // SAFETY: 生成码确保 `args_ptr` 至少包含 `pslots` 个连续有效 `u64` 槽位。
            unsafe {
                std::ptr::copy_nonoverlapping(args_ptr, arg_buf.as_mut_ptr(), n);
            }
        }
        // SAFETY: `ctx` 与 `bridge` 有效；内部优先命中活跃 `with` 处理器或调外部 `HostHandler`。
        unsafe {
            with_vm_and_bridge(ctx, |vm, bridge| {
                let host = &mut *bridge.host_ptr;
                let tier1 = &*bridge.tier1_ptr;
                match vm.jit_effect_call(site_id, &arg_buf[..n], host, Some(tier1)) {
                    Ok(RawRet::Void) => {
                        *ret_out = 0;
                        EXEC_OK
                    }
                    Ok(RawRet::Val(v)) => {
                        *ret_out = v;
                        EXEC_OK
                    }
                    Ok(RawRet::I128(lo, hi)) => {
                        *ret_out = lo;
                        *ret_out.add(1) = hi;
                        EXEC_OK
                    }
                    Err(err) => {
                        let code = vm_trap_to_jit_code(&err.trap);
                        (*ctx).trap_pc = pc;
                        bridge.pending_trap = Some(err);
                        code
                    }
                }
            })
        }
    }))
    .unwrap_or_else(|payload| {
        // SAFETY: FFI 展开防火墙捕获宿主回调 panic，回滚中间帧水位并安全降级为 `HostError` 陷阱码。
        unsafe { record_ffi_panic(ctx, payload, pc, rollback) }
    })
}

extern "C" fn jit_rt_push_handler(
    ctx: *mut JitVmCtx,
    hid: u32,
    caps_ptr: *const u64,
    cap_slots: u32,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        let n = cap_slots as usize;
        if n > MAX_JIT_CALL_ARGS || (n > 0 && caps_ptr.is_null()) {
            return TRAP_UNREACHABLE;
        }
        let mut cap_buf = [0u64; MAX_JIT_CALL_ARGS];
        if n > 0 {
            // SAFETY: 生成码确保 `caps_ptr` 至少包含 `cap_slots` 个连续有效 `u64` 槽位。
            unsafe {
                std::ptr::copy_nonoverlapping(caps_ptr, cap_buf.as_mut_ptr(), n);
            }
        }
        // SAFETY: `ctx` 与 `bridge` 有效。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_push_handler(hid, &cap_buf[..n]) {
                Ok(()) => EXEC_OK,
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_pop_handler(ctx: *mut JitVmCtx, pc: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 与 `bridge` 有效。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.jit_pop_handler() {
                Ok(()) => EXEC_OK,
                Err(t) => {
                    (*ctx).trap_pc = pc;
                    vm_trap_to_jit_code(&t)
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_save_handler_mark(ctx: *mut JitVmCtx, mark_out: *mut u64) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || mark_out.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 与 `mark_out` 位于活动调用栈帧上。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| match vm.save_handler_mark() {
                Ok(m) => {
                    *mark_out = m;
                    EXEC_OK
                }
                Err(t) => vm_trap_to_jit_code(&t),
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_restore_handler_mark(ctx: *mut JitVmCtx, mark: u64) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `ctx` 位于活动调用栈帧上。
        unsafe {
            with_vm_and_bridge(ctx, |vm, _| {
                vm.restore_handler_mark(mark);
                EXEC_OK
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_append_trap_frame(ctx: *mut JitVmCtx, caller_fn_id: u32, call_pc: u32) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return;
        }
        // SAFETY: `ctx` 与 `bridge` 位于活动调用栈帧上；仅在冷路径陷阱展开时触发。
        unsafe {
            let bridge = &mut *((*ctx).bridge_ptr as *mut JitBridgeState);
            let vm = &*bridge.vm_ptr;
            if bridge.pending_trap.is_none() {
                let host_msg = bridge.pending_host_error_msg.take();
                bridge.pending_trap = Some(materialize_ctx_leaf_trap(&*ctx, vm, host_msg));
            }
            if let Some(err) = bridge.pending_trap.as_mut() {
                vm.push_trap_frame_for_fn(err, caller_fn_id as usize, call_pc as usize);
            }
        }
    }));
}

extern "C" fn jit_rt_derive_or_str_op(
    ctx: *mut JitVmCtx,
    op_aux: u32,
    lid: u32,
    args_ptr: *const u64,
    out_val: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || args_ptr.is_null() || out_val.is_null() {
            return TRAP_UNREACHABLE;
        }
        let op_u8 = ((op_aux >> 8) & 0xFF) as u8;
        let aux = (op_aux & 0xFF) as u8;
        // SAFETY: `args_ptr` 指向生成码 4 槽栈区 `[dst, a_lo, third, dst_lid]`，`out_val` 指向有效栈槽。
        unsafe {
            let args = [
                *args_ptr,
                *args_ptr.add(1),
                *args_ptr.add(2),
                *args_ptr.add(3),
            ];
            with_vm_and_bridge(ctx, |vm, bridge| {
                match vm.jit_derive_or_str_op(op_u8, aux, lid, args) {
                    Ok(v) => {
                        *out_val = v;
                        EXEC_OK
                    }
                    Err(VmTrap::HostError(msg)) => {
                        bridge.pending_host_error_msg = Some(msg);
                        (*ctx).trap_pc = pc;
                        TRAP_HOST_ERROR
                    }
                    Err(VmTrap::OutOfFuel) => {
                        (*ctx).trap_pc = pc;
                        (*ctx).trap_aux1 = (*ctx).fuel_limit;
                        TRAP_OUT_OF_FUEL
                    }
                    Err(t) => {
                        (*ctx).trap_pc = pc;
                        vm_trap_to_jit_code(&t)
                    }
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

extern "C" fn jit_rt_hot_heap_op(
    ctx: *mut JitVmCtx,
    op_aux: u32,
    extra_u32: u32,
    args_ptr: *const u64,
    out_val: *mut u64,
    pc: u32,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return TRAP_UNREACHABLE;
        }
        // SAFETY: `args_ptr` 指向生成码 6 槽栈区，`out_val` 指向有效栈槽；调用期间由 `with_vm_and_bridge` 统一管理借用并刷新指针。
        unsafe {
            let args = [
                *args_ptr,
                *args_ptr.add(1),
                *args_ptr.add(2),
                *args_ptr.add(3),
                *args_ptr.add(4),
                *args_ptr.add(5),
            ];
            with_vm_and_bridge(ctx, |vm, bridge| match op_aux {
                0xFFFF_0001 => {
                    match vm.push_active_hot_frame_checked(
                        args[0] as usize,
                        args[1] as usize,
                        args[2] as usize,
                    ) {
                        Ok(reg_base) => {
                            *out_val = reg_base as u64;
                            EXEC_OK
                        }
                        Err(t) => {
                            (*ctx).trap_pc = pc;
                            vm_trap_to_jit_code(&t)
                        }
                    }
                }
                0xFFFF_0002 => {
                    vm.pop_active_hot_frame(args[0] as usize);
                    EXEC_OK
                }
                _ => {
                    let op_u8 = ((op_aux >> 8) & 0xFF) as u8;
                    let aux = (op_aux & 0xFF) as u8;
                    match vm.jit_hot_heap_op(op_u8, aux, extra_u32, &args) {
                        Ok(v) => {
                            *out_val = v;
                            EXEC_OK
                        }
                        Err(VmTrap::HostError(msg)) => {
                            bridge.pending_host_error_msg = Some(msg);
                            (*ctx).trap_pc = pc;
                            TRAP_HOST_ERROR
                        }
                        Err(VmTrap::OutOfFuel) => {
                            (*ctx).trap_pc = pc;
                            (*ctx).trap_aux1 = (*ctx).fuel_limit;
                            TRAP_OUT_OF_FUEL
                        }
                        Err(t) => {
                            (*ctx).trap_pc = pc;
                            vm_trap_to_jit_code(&t)
                        }
                    }
                }
            })
        }
    }))
    .unwrap_or(TRAP_UNREACHABLE)
}

/// 供 `CraneliftJitEngine` 与 `AotEngine` 共用的统一同步原生入口调用器（热路径零堆分配，强校验模块身份与实参槽数）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn invoke_sync_entry(
    engine: &dyn Tier1Engine,
    expected_module_id: u64,
    entry: JitSyncEntryFn,
    fn_table_ptr: *const *const u8,
    fn_table_len: usize,
    vm: &mut VmCore,
    fn_id: usize,
    init_args: &[u64],
    host: &mut dyn HostHandler,
) -> Result<RawRet, Box<VmTrapError>> {
    if vm.verified_module().module_id() != expected_module_id {
        return Err(Box::new(vm.build_trap_for_fn(
            fn_id,
            VmTrap::HostError("Tier-1 engine bound to a different VerifiedModule".to_string()),
            0,
        )));
    }
    let (ret_ty, pslots, is_async) = vm
        .module()
        .functions
        .get(fn_id)
        .map(|f| {
            (
                f.ret_reg_ty,
                f.param_reg_slots as usize,
                (f.fn_flags & fn_flags::IS_ASYNC) != 0,
            )
        })
        .ok_or_else(|| Box::new(vm.build_trap_for_fn(fn_id, VmTrap::Unreachable, 0)))?;
    if is_async {
        return Err(Box::new(vm.build_trap_for_fn(
            fn_id,
            VmTrap::HostError(format!("Tier-1 sync entry called on async function F{fn_id}")),
            0,
        )));
    }
    if init_args.len() != pslots {
        return Err(Box::new(vm.build_trap_for_fn(
            fn_id,
            VmTrap::HostError(format!(
                "Tier-1 sync entry F{fn_id} init_args length mismatch: got {}, expected {pslots}",
                init_args.len()
            )),
            0,
        )));
    }

    let mut ret_out = [0u64; 2];
    let vm_ptr: *mut VmCore = vm as *mut VmCore;
    // SAFETY: `bridge` 仅存活于本栈帧（在 `entry` 返回后立即销毁），绝不逸出超过 `engine` 与 `host` 的借用期。
    let tier1_ptr: *const (dyn Tier1Engine + 'static) = unsafe {
        std::mem::transmute::<*const (dyn Tier1Engine + '_), *const (dyn Tier1Engine + 'static)>(
            engine as *const dyn Tier1Engine,
        )
    };
    // SAFETY: 同上，`host_ptr` 仅在本次同步原生调用活动期间经 `jit_rt_*` 使用，不逸出本栈帧。
    let host_ptr: *mut (dyn HostHandler + 'static) = unsafe {
        std::mem::transmute::<*mut (dyn HostHandler + '_), *mut (dyn HostHandler + 'static)>(
            host as *mut dyn HostHandler,
        )
    };

    let mut bridge = JitBridgeState {
        vm_ptr,
        tier1_ptr,
        host_ptr,
        pending_trap: None,
        pending_host_error_msg: None,
    };

    let (cold_ptr, cold_len, stack_ptr, stack_len, reg_ptr, reg_len, hc_ptr, hc_len) = {
        let cold = vm.cold_mem_slice();
        let cp = cold.as_ptr();
        let cl = cold.len();
        let stack = vm.stack_mem_mut_slice();
        let sp = stack.as_mut_ptr();
        let sl = stack.len();
        let regs = vm.reg_stack_mut_slice();
        let rp = regs.as_mut_ptr();
        let rl = regs.len();
        let hc = vm.hot_counters_mut_slice();
        let hp = hc.as_mut_ptr();
        let hl = hc.len();
        (cp, cl, sp, sl, rp, rl, hp, hl)
    };

    let mut ctx = JitVmCtx {
        cold_ptr,
        cold_len,
        stack_ptr,
        stack_len,
        stack_top: vm.stack_top(),
        reg_ptr,
        reg_len,
        strings_len: vm.strings_len(),
        fn_table_ptr,
        fn_table_len,
        rt_table: &JIT_RT_TABLE as *const JitRtTable,
        hot_counters_ptr: hc_ptr,
        hot_counters_len: hc_len,
        call_depth: vm.call_depth(),
        max_call_depth: vm.config().max_call_depth,
        check_fuel: u8::from(vm.config().fuel_limit.is_some()),
        enable_hot_counters: u8::from(vm.config().enable_hot_counters),
        _pad0: [0; 2],
        fuel_remaining: vm.fuel_remaining(),
        fuel_limit: vm.config().fuel_limit.unwrap_or(0),
        coro_since_safepoint: 0,
        trap_code: EXEC_OK,
        trap_pc: 0,
        trap_fn_id: fn_id as u32,
        suspend_pc: 0,
        trap_aux0: 0,
        trap_aux1: 0,
        bridge_ptr: (&mut bridge as *mut JitBridgeState).cast::<c_void>(),
    };

    // SAFETY:
    // 1. `entry` 为经 Cranelift / AOT 合法定型的同步函数入口，签名与 `JitSyncEntryFn` 逐项一致；
    // 2. `ctx`、`ret_out`、`bridge` 均位于本栈帧有效生命周期内，`init_args` 长度已由调用方核验对齐 `pslots`；
    // 3. 在此调用期间无 `&mut VmCore` 存活（全部跨边界访问均在 `jit_rt_*` 独立块内同步并刷新裸指针）。
    let code = unsafe { (entry)(&mut ctx, init_args.as_ptr(), ret_out.as_mut_ptr()) };

    vm.set_stack_top(ctx.stack_top);
    vm.set_call_depth(ctx.call_depth);
    vm.set_fuel_remaining(ctx.fuel_remaining);

    if code != EXEC_OK {
        if let Some(err) = bridge.pending_trap.take() {
            return Err(err);
        }
        ctx.trap_code = code;
        let host_msg = bridge.pending_host_error_msg.take();
        return Err(materialize_ctx_leaf_trap(&ctx, vm, host_msg));
    }

    match ret_ty {
        RegTy::Void => Ok(RawRet::Void),
        RegTy::I128Lo => Ok(RawRet::I128(ret_out[0], ret_out[1])),
        _ => Ok(RawRet::Val(ret_out[0])),
    }
}

/// 供 `CraneliftJitEngine` 与 `AotEngine` 共用的无栈协程分段原生恢复入口（闭环 C-02 & C-03 & Critical-02）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn invoke_coro_entry(
    engine: &dyn Tier1Engine,
    expected_module_id: u64,
    entry: JitCoroEntryFn,
    fn_table_ptr: *const *const u8,
    fn_table_len: usize,
    vm: &mut VmCore,
    f_idx: usize,
    entry_pc: usize,
    reg_base: usize,
    frame_base: usize,
    since_safepoint: u64,
    host: &mut dyn HostHandler,
) -> Result<JitCoroSegmentOutcome, Box<VmTrapError>> {
    if vm.verified_module().module_id() != expected_module_id {
        return Err(Box::new(vm.build_trap_for_fn(
            f_idx,
            VmTrap::HostError("Tier-1 engine bound to a different VerifiedModule".to_string()),
            entry_pc,
        )));
    }
    let (ret_ty, num_regs, frame_bytes, code_len, is_async) = vm
        .module()
        .functions
        .get(f_idx)
        .map(|f| {
            (
                f.ret_reg_ty,
                f.reg_types.len(),
                f.frame_mem_bytes as usize,
                f.code.len(),
                (f.fn_flags & fn_flags::IS_ASYNC) != 0,
            )
        })
        .ok_or_else(|| Box::new(vm.build_trap_for_fn(f_idx, VmTrap::Unreachable, entry_pc)))?;
    if !is_async {
        return Err(Box::new(vm.build_trap_for_fn(
            f_idx,
            VmTrap::HostError(format!("Tier-1 coro entry called on sync function F{f_idx}")),
            entry_pc,
        )));
    }
    if entry_pc >= code_len {
        return Err(Box::new(
            vm.build_trap_for_fn(f_idx, VmTrap::Unreachable, entry_pc),
        ));
    }

    let mut ret_out = [0u64; 2];
    let vm_ptr: *mut VmCore = vm as *mut VmCore;
    // SAFETY: `bridge` 仅存活于本栈帧（在 `entry` 返回后立即销毁），绝不逸出超过 `engine` 与 `host` 的借用期。
    let tier1_ptr: *const (dyn Tier1Engine + 'static) = unsafe {
        std::mem::transmute::<*const (dyn Tier1Engine + '_), *const (dyn Tier1Engine + 'static)>(
            engine as *const dyn Tier1Engine,
        )
    };
    // SAFETY: 同上，`host_ptr` 仅在本次同步原生调用活动期间经 `jit_rt_*` 使用，不逸出本栈帧。
    let host_ptr: *mut (dyn HostHandler + 'static) = unsafe {
        std::mem::transmute::<*mut (dyn HostHandler + '_), *mut (dyn HostHandler + 'static)>(
            host as *mut dyn HostHandler,
        )
    };

    let mut bridge = JitBridgeState {
        vm_ptr,
        tier1_ptr,
        host_ptr,
        pending_trap: None,
        pending_host_error_msg: None,
    };

    let (cold_ptr, cold_len, stack_ptr, stack_len, reg_ptr, reg_len, hc_ptr, hc_len) = {
        let cold = vm.cold_mem_slice();
        let cp = cold.as_ptr();
        let cl = cold.len();
        let stack = vm.stack_mem_mut_slice();
        let sp = stack.as_mut_ptr();
        let sl = stack.len();
        let regs = vm.reg_stack_mut_slice();
        let rp = regs.as_mut_ptr();
        let rl = regs.len();
        let hc = vm.hot_counters_mut_slice();
        let hp = hc.as_mut_ptr();
        let hl = hc.len();
        (cp, cl, sp, sl, rp, rl, hp, hl)
    };

    if reg_base
        .checked_add(num_regs)
        .is_none_or(|end| end > reg_len)
    {
        return Err(Box::new(vm.build_trap_for_fn(
            f_idx,
            VmTrap::HostError(format!(
                "Tier-1 coro reg_base={reg_base} + num_regs={num_regs} out of reg_stack bounds ({reg_len})"
            )),
            entry_pc,
        )));
    }
    if frame_base > u32::MAX as usize
        || frame_base
            .checked_add(frame_bytes)
            .is_none_or(|end| end > stack_len || end > u32::MAX as usize)
    {
        return Err(Box::new(vm.build_trap_for_fn(
            f_idx,
            VmTrap::HostError(format!(
                "Tier-1 coro frame_base={frame_base} + frame_bytes={frame_bytes} out of stack bounds ({stack_len})"
            )),
            entry_pc,
        )));
    }

    let mut ctx = JitVmCtx {
        cold_ptr,
        cold_len,
        stack_ptr,
        stack_len,
        stack_top: vm.stack_top(),
        reg_ptr,
        reg_len,
        strings_len: vm.strings_len(),
        fn_table_ptr,
        fn_table_len,
        rt_table: &JIT_RT_TABLE as *const JitRtTable,
        hot_counters_ptr: hc_ptr,
        hot_counters_len: hc_len,
        call_depth: vm.call_depth(),
        max_call_depth: vm.config().max_call_depth,
        check_fuel: u8::from(vm.config().fuel_limit.is_some()),
        enable_hot_counters: u8::from(vm.config().enable_hot_counters),
        _pad0: [0; 2],
        fuel_remaining: vm.fuel_remaining(),
        fuel_limit: vm.config().fuel_limit.unwrap_or(0),
        coro_since_safepoint: since_safepoint,
        trap_code: EXEC_OK,
        trap_pc: entry_pc as u32,
        trap_fn_id: f_idx as u32,
        suspend_pc: 0,
        trap_aux0: 0,
        trap_aux1: 0,
        bridge_ptr: (&mut bridge as *mut JitBridgeState).cast::<c_void>(),
    };

    // SAFETY:
    // 1. `entry` 为经 Cranelift / AOT 定型的 `is_coro_mode = true` 协程分段入口，签名与 `JitCoroEntryFn` 严格一致；
    // 2. `reg_base` 与 `frame_base` 均指向当前协程通过 `swap_in_coro` 换入的私有缓冲合法区间；
    // 3. 调用期间无 `&mut VmCore` 存活。
    let code = unsafe {
        (entry)(
            &mut ctx,
            entry_pc as u32,
            reg_base,
            frame_base,
            ret_out.as_mut_ptr(),
        )
    };

    vm.set_stack_top(ctx.stack_top);
    vm.set_call_depth(ctx.call_depth);
    vm.set_fuel_remaining(ctx.fuel_remaining);

    if code == EXEC_SUSPEND_AWAIT {
        return Ok(JitCoroSegmentOutcome::SuspendAtAwait {
            pc: ctx.suspend_pc as usize,
            since_safepoint: ctx.coro_since_safepoint,
        });
    }

    if code != EXEC_OK {
        if let Some(err) = bridge.pending_trap.take() {
            return Err(err);
        }
        ctx.trap_code = code;
        let host_msg = bridge.pending_host_error_msg.take();
        return Err(materialize_ctx_leaf_trap(&ctx, vm, host_msg));
    }

    let ret = match ret_ty {
        RegTy::Void => RawRet::Void,
        RegTy::I128Lo => RawRet::I128(ret_out[0], ret_out[1]),
        _ => RawRet::Val(ret_out[0]),
    };
    Ok(JitCoroSegmentOutcome::Returned {
        ret,
        since_safepoint: ctx.coro_since_safepoint,
    })
}
