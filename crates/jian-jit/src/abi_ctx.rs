//! Tier-0 / Tier-1 / AOT 共享的 `#[repr(C)]` 执行上下文、运行时辅助函数表与陷阱码映射（Step 3A §3.2）。
//!
//! 本模块纯安全数据结构与布局/映射校验可在 Miri 下独立测试；
//! 所有函数表与运行期辅助均通过 `JitVmCtx` 指针表间接调用，确保 `cranelift-object` 产物 0 外部 C 符号重定位。

use jian_vm::jbc::{JbcModule, Opcode, TrapKind};
use jian_vm::jit_hook::Tier1Engine;
use jian_vm::vm::{HostHandler, VmCore, VmTrap, VmTrapError};
use std::ffi::c_void;

/// 单函数 JIT 编译安全硬上限（超限安全记为 `Ineligible` 并回退 Tier-0，防编译期 OOM/DoS）。
pub const MAX_JIT_REGS: usize = 4_096;
pub const MAX_JIT_CODE_INSNS: usize = 65_536;
pub const MAX_JIT_CALL_ARGS: usize = 256;

/// 统一执行返回码常量（严格一一映射至 `VmTrap`）。
pub const EXEC_OK: u32 = 0;
pub const TRAP_INT_OVERFLOW: u32 = 1;
pub const TRAP_FIXED_OVERFLOW: u32 = 2;
pub const TRAP_DIV_BY_ZERO: u32 = 3;
pub const TRAP_INDEX_OUT_OF_BOUNDS: u32 = 4;
pub const TRAP_OUT_OF_FUEL: u32 = 5;
pub const TRAP_REQUIRES_VIOLATION: u32 = 6;
pub const TRAP_ENSURES_VIOLATION: u32 = 7;
pub const TRAP_REFINEMENT_VIOLATION: u32 = 8;
pub const TRAP_UNREACHABLE: u32 = 9;
pub const TRAP_STACK_OVERFLOW: u32 = 10;
pub const TRAP_HOST_ERROR: u32 = 11;
pub const TRAP_COLD_SCHEMA_MISMATCH: u32 = 12;
pub const TRAP_CORO_POOL_EXHAUSTED: u32 = 13;
pub const TRAP_HOT_HEAP_OOM: u32 = 14;
/// 仅协程分段执行模式返回：全部寄存器已回写 `reg_stack`、`coro_since_safepoint` 已刷新、停在 `suspend_pc`。
pub const EXEC_SUSPEND_AWAIT: u32 = 0xFFFF_FFFE;

/// 同步函数统一原生入口签名（对齐 `module.isa().default_call_conv()`，`ret_out` 固定 2 槽 `[u64; 2]`）。
pub type JitSyncEntryFn =
    unsafe extern "C" fn(ctx: *mut JitVmCtx, args_ptr: *const u64, ret_out: *mut u64) -> u32;

/// 无栈协程分段执行统一原生入口签名（从 `entry_pc` 起跑直至返回、陷阱或命中 `Await*`）。
pub type JitCoroEntryFn = unsafe extern "C" fn(
    ctx: *mut JitVmCtx,
    entry_pc: u32,
    reg_base: usize,
    frame_base: usize,
    ret_out: *mut u64,
) -> u32;

/// 运行时辅助函数指针表（全部经 `ctx.rt_table` 间接调用，使 `cranelift-object` 产物 0 外部重定位）。
#[repr(C)]
pub struct JitRtTable {
    /// 定点 `Price * Qty` 128 位慢路径（溢出错置 `ctx.trap_code = TRAP_FIXED_OVERFLOW`）。
    pub mul_price_qty_slow: extern "C" fn(*mut JitVmCtx, i64, i64, u32) -> i64,
    /// 定点 `Fixed * Bps` 128 位慢路径（溢出错置 `ctx.trap_code = TRAP_FIXED_OVERFLOW`）。
    pub mul_fixed_bps_slow: extern "C" fn(*mut JitVmCtx, i64, i64, u32) -> i64,
    /// `FixedFromInt (0x1D)`：将 `Option<Fixed>` 写入 `dst_ptr` 栈槽，溢出写 `None` 绝不抛陷阱。
    pub fixed_from_int_write: extern "C" fn(*mut JitVmCtx, u64, u32, i64, u32, u32) -> u32,
    /// 窄整数算术、负号、方法族、`checked_*` 与 `IntTryNarrow`（`op_aux = (op << 8) | aux`）。
    pub narrow_or_method_op:
        extern "C" fn(*mut JitVmCtx, u32, u32, u64, u64, u64, *mut u64, u32) -> u32,
    /// `I128` 全部算术/比较/方法/受检操作（`op_aux = (op << 8) | aux`，`args` 指向 4 槽、`out` 指向 2 槽）。
    pub i128_op:
        extern "C" fn(*mut JitVmCtx, u32, u32, *const u64, u64, *mut u64, u32) -> u32,
    /// `StrEq` / `SliceEq` / `OptSliceEq` / `AggEq`（`op_aux = (op << 8) | aux`）。
    pub cmp_eq_op: extern "C" fn(*mut JitVmCtx, u32, u32, u64, u64, *mut u64, u32) -> u32,
    /// 栈区清零（`> 64B`）。
    pub zero_stack_range: extern "C" fn(*mut JitVmCtx, usize, usize, u32) -> u32,
    /// 重叠安全字节复制（`> 64B`）。
    pub copy_bytes: extern "C" fn(*mut JitVmCtx, u64, u64, usize, u32) -> u32,
    /// 不透明容器 `FixedStr*`(6) 与 `RingBuf*`(8)（`args` 指向 4 槽 `[dst, a, b_lo, b_hi]`）。
    pub container_op:
        extern "C" fn(*mut JitVmCtx, u32, u32, u32, *const u64, *mut u64, u32) -> u32,
    /// 未编译同步子调用回退（自动支持 `Tiered` 模式下触发单函数懒编译升级）。
    pub call_fallback: extern "C" fn(*mut JitVmCtx, u32, *const u64, u32, *mut u64, u32) -> u32,
    /// 同步 `EffectCall (0xA1)`（先查 `with` 处理器链并支持重入 Tier-1，未命中调外部 `HostHandler`）。
    pub effect_call: extern "C" fn(*mut JitVmCtx, u32, *const u64, u32, *mut u64, u32) -> u32,
    /// 词法 `PushHandler (0xA9)`。
    pub push_handler: extern "C" fn(*mut JitVmCtx, u32, *const u64, u32, u32) -> u32,
    /// 词法 `PopHandler (0xAA)`。
    pub pop_handler: extern "C" fn(*mut JitVmCtx, u32) -> u32,
    /// 打包保存 `(saved_handler_len << 32) | saved_active_handler_plus1`。
    pub save_handler_mark: extern "C" fn(*mut JitVmCtx, *mut u64) -> u32,
    /// 无损恢复 `handler_nodes` 长度与精确 `active_handler`。
    pub restore_handler_mark: extern "C" fn(*mut JitVmCtx, u64) -> u32,
    /// 冷路径陷阱传播：若 `bridge.pending_trap` 为空则按 `ctx.trap_*` 物化最内层帧，再追加 `(fn_id, call_pc)` 帧。
    pub append_trap_frame: extern "C" fn(*mut JitVmCtx, u32, u32),
    /// Step 3B (`.jbc` v0.3)：`@derive(Debug, Bytes, Json)` 与 `StrConcat` 单源 4 槽桥接（`op_aux = (op << 8) | aux`）。
    pub derive_or_str_op:
        extern "C" fn(*mut JitVmCtx, u32, u32, *const u64, *mut u64, u32) -> u32,
    /// Step 4 (`.jbc` v0.4)：`std::hot` 隔离热堆指令 `0xB0..=0xBB` 与 Shadow Hot Frame Stack（`0xFFFF_0001` / `0xFFFF_0002`）桥接。
    pub hot_heap_op:
        extern "C" fn(*mut JitVmCtx, u32, u32, *const u64, *mut u64, u32) -> u32,
}

/// Tier-0 / Tier-1 / AOT 共享执行上下文（`#[repr(C)]`）。
#[repr(C)]
pub struct JitVmCtx {
    pub cold_ptr: *const u8,
    pub cold_len: usize,
    pub stack_ptr: *mut u8,
    pub stack_len: usize,
    pub stack_top: usize,
    pub reg_ptr: *mut u64,
    pub reg_len: usize,
    pub strings_len: usize,
    pub fn_table_ptr: *const *const u8,
    pub fn_table_len: usize,
    pub rt_table: *const JitRtTable,
    pub hot_counters_ptr: *mut u64,
    pub hot_counters_len: usize,
    pub call_depth: u32,
    pub max_call_depth: u32,
    pub check_fuel: u8,
    pub enable_hot_counters: u8,
    pub _pad0: [u8; 2],
    pub fuel_remaining: u64,
    pub fuel_limit: u64,
    /// 协程分段执行跨段延续的 `since_safepoint`（闭环 C-03）。
    pub coro_since_safepoint: u64,
    pub trap_code: u32,
    pub trap_pc: u32,
    pub trap_fn_id: u32,
    pub suspend_pc: u32,
    pub trap_aux0: u64,
    pub trap_aux1: u64,
    /// 指向当前调用栈上 `JitBridgeState`（仅存裸指针与 `pending_trap`，杜绝 `&mut VmCore` 别名 retag）。
    pub bridge_ptr: *mut c_void,
}

/// 仅存于 Rust 入口栈帧上的桥接状态（全裸指针存储，彻底满足 Stacked / Tree Borrows，闭环 M-01）。
pub struct JitBridgeState {
    pub vm_ptr: *mut VmCore,
    pub tier1_ptr: *const dyn Tier1Engine,
    pub host_ptr: *mut dyn HostHandler,
    pub pending_trap: Option<Box<VmTrapError>>,
    /// 暂存叶子运行期辅助抛出的 `VmTrap::HostError` 动态文本，待 `leaf_trap_blk` 填好精确 `trap_fn_id`/`trap_pc` 后统一物化。
    pub pending_host_error_msg: Option<String>,
}

/// 判定已校验 `.jbc` 模块中的目标函数是否满足 Step 3A 全量 JIT/AOT 编译安全限额。
pub fn is_jit_eligible(m: &JbcModule, fn_id: usize) -> bool {
    let Some(f) = m.functions.get(fn_id) else {
        return false;
    };
    if f.code.is_empty()
        || f.code.len() > MAX_JIT_CODE_INSNS
        || f.reg_types.len() > MAX_JIT_REGS
        || (f.param_reg_slots as usize) > MAX_JIT_CALL_ARGS
    {
        return false;
    }
    for &ins in &f.code {
        let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
            return false;
        };
        match op {
            Opcode::Call => {
                let (_, _, callee_id) = jian_vm::jbc::dec_call(ins);
                let Some(callee) = m.functions.get(callee_id as usize) else {
                    return false;
                };
                if (callee.param_reg_slots as usize) > MAX_JIT_CALL_ARGS {
                    return false;
                }
            }
            Opcode::EffectCall => {
                let (_, _, site_id) = jian_vm::jbc::dec_call(ins);
                let Some(cs) = m.effect_call_sites.get(site_id as usize) else {
                    return false;
                };
                let Some(eff) = m.effects.get(cs.eff_id as usize) else {
                    return false;
                };
                let Some(meth) = eff.methods.get(cs.method_idx as usize) else {
                    return false;
                };
                if meth.param_reg_tys.len() > MAX_JIT_CALL_ARGS {
                    return false;
                }
            }
            Opcode::PushHandler => {
                let (_, _, hid) = jian_vm::jbc::dec_call(ins);
                let Some(h) = m.effect_handlers.get(hid as usize) else {
                    return false;
                };
                if h.capture_reg_tys.len() > MAX_JIT_CALL_ARGS {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// 将 `.jbc` 静态 `TrapKind` 编码映射至 JIT 返回码。
#[inline]
pub fn trap_kind_to_jit_code(raw: u32) -> u32 {
    match TrapKind::from_u32(raw) {
        Some(TrapKind::IntOverflow) => TRAP_INT_OVERFLOW,
        Some(TrapKind::FixedOverflow) => TRAP_FIXED_OVERFLOW,
        Some(TrapKind::DivByZero) => TRAP_DIV_BY_ZERO,
        Some(TrapKind::IndexOutOfBounds) => TRAP_INDEX_OUT_OF_BOUNDS,
        Some(TrapKind::OutOfFuel) => TRAP_OUT_OF_FUEL,
        Some(TrapKind::RequiresViolation) => TRAP_REQUIRES_VIOLATION,
        Some(TrapKind::EnsuresViolation) => TRAP_ENSURES_VIOLATION,
        Some(TrapKind::RefinementViolation) => TRAP_REFINEMENT_VIOLATION,
        _ => TRAP_UNREACHABLE,
    }
}

/// 将 `VmTrap` 映射至 JIT 返回码（动态错误文本另存于 `JitBridgeState::pending_trap`）。
#[inline]
pub fn vm_trap_to_jit_code(trap: &VmTrap) -> u32 {
    match trap {
        VmTrap::IntOverflow => TRAP_INT_OVERFLOW,
        VmTrap::FixedOverflow => TRAP_FIXED_OVERFLOW,
        VmTrap::DivByZero => TRAP_DIV_BY_ZERO,
        VmTrap::IndexOutOfBounds => TRAP_INDEX_OUT_OF_BOUNDS,
        VmTrap::OutOfFuel => TRAP_OUT_OF_FUEL,
        VmTrap::RequiresViolation => TRAP_REQUIRES_VIOLATION,
        VmTrap::EnsuresViolation => TRAP_ENSURES_VIOLATION,
        VmTrap::RefinementViolation => TRAP_REFINEMENT_VIOLATION,
        VmTrap::Unreachable => TRAP_UNREACHABLE,
        VmTrap::StackOverflow => TRAP_STACK_OVERFLOW,
        VmTrap::HostError(_) => TRAP_HOST_ERROR,
        VmTrap::ColdSchemaMismatch(_) => TRAP_COLD_SCHEMA_MISMATCH,
        VmTrap::CoroPoolExhausted | VmTrap::InvalidCoroHandle => TRAP_CORO_POOL_EXHAUSTED,
        VmTrap::HotHeapOom => TRAP_HOT_HEAP_OOM,
    }
}

/// 将 JIT 返回码还原为无附带字符串的 `VmTrap`。
#[inline]
pub fn jit_code_to_vm_trap(code: u32) -> VmTrap {
    match code {
        TRAP_INT_OVERFLOW => VmTrap::IntOverflow,
        TRAP_FIXED_OVERFLOW => VmTrap::FixedOverflow,
        TRAP_DIV_BY_ZERO => VmTrap::DivByZero,
        TRAP_INDEX_OUT_OF_BOUNDS => VmTrap::IndexOutOfBounds,
        TRAP_OUT_OF_FUEL => VmTrap::OutOfFuel,
        TRAP_REQUIRES_VIOLATION => VmTrap::RequiresViolation,
        TRAP_ENSURES_VIOLATION => VmTrap::EnsuresViolation,
        TRAP_REFINEMENT_VIOLATION => VmTrap::RefinementViolation,
        TRAP_STACK_OVERFLOW => VmTrap::StackOverflow,
        TRAP_HOST_ERROR => VmTrap::HostError("JIT host error".to_string()),
        TRAP_COLD_SCHEMA_MISMATCH => VmTrap::ColdSchemaMismatch("JIT cold schema mismatch".to_string()),
        TRAP_CORO_POOL_EXHAUSTED => VmTrap::CoroPoolExhausted,
        TRAP_HOT_HEAP_OOM => VmTrap::HotHeapOom,
        _ => VmTrap::Unreachable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn jit_vm_ctx_and_rt_table_repr_c_alignment() {
        assert!(size_of::<JitVmCtx>() >= 128);
        assert_eq!(offset_of!(JitVmCtx, cold_ptr), 0);
        assert_eq!(offset_of!(JitVmCtx, fuel_remaining) % 8, 0);
        assert_eq!(offset_of!(JitVmCtx, coro_since_safepoint) % 8, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_code) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_pc) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_fn_id) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, suspend_pc) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_aux0) % 8, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_aux1) % 8, 0);
        assert_eq!(size_of::<JitRtTable>(), 18 * size_of::<usize>());
    }

    #[test]
    fn trap_code_roundtrip_covers_all_variants() {
        let pairs = [
            (TRAP_INT_OVERFLOW, VmTrap::IntOverflow),
            (TRAP_FIXED_OVERFLOW, VmTrap::FixedOverflow),
            (TRAP_DIV_BY_ZERO, VmTrap::DivByZero),
            (TRAP_INDEX_OUT_OF_BOUNDS, VmTrap::IndexOutOfBounds),
            (TRAP_OUT_OF_FUEL, VmTrap::OutOfFuel),
            (TRAP_REQUIRES_VIOLATION, VmTrap::RequiresViolation),
            (TRAP_ENSURES_VIOLATION, VmTrap::EnsuresViolation),
            (TRAP_REFINEMENT_VIOLATION, VmTrap::RefinementViolation),
            (TRAP_UNREACHABLE, VmTrap::Unreachable),
            (TRAP_STACK_OVERFLOW, VmTrap::StackOverflow),
            (TRAP_HOT_HEAP_OOM, VmTrap::HotHeapOom),
        ];
        for (code, trap) in pairs {
            assert_eq!(vm_trap_to_jit_code(&trap), code);
            assert_eq!(jit_code_to_vm_trap(code), trap);
        }
        assert_eq!(
            vm_trap_to_jit_code(&VmTrap::HostError("x".into())),
            TRAP_HOST_ERROR
        );
        assert_eq!(
            vm_trap_to_jit_code(&VmTrap::ColdSchemaMismatch("y".into())),
            TRAP_COLD_SCHEMA_MISMATCH
        );
    }
}
