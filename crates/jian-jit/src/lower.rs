//! 100% 共用的泛型 `Jbc -> Cranelift IR` 全量降级器（覆盖全部 132 条 `.jbc` v0.2 指令，Step 3A §3）。
//!
//! 核心不变量：
//! - `lower_jbc_fn_to_cranelift<M: cranelift_module::Module>` 同时服务 `JITModule` 与 `ObjectModule`，零重复实现；
//! - 全部运行期辅助经 `ctx.rt_table` 间接调用、全部同步子调用经 `ctx.fn_table` 间接调用，0 外部重定位；
//! - 区分 `leaf_trap_block`（写最内层 `ctx.trap_*`）与 `propagate_trap_block`（经 `append_trap_frame` 保留内层帧与动态文本）；
//! - 精确维护块内 `last_accounted_pc` 游标与协程 `coro_since_safepoint`，100% 位级对齐 Tier-0 Fuel 扣费与 `trap_pc`；
//! - 内联 `ZeroMem`/`CopyBytes` 严限 `<= 64B`（两阶段先全读入 SSA 再全写出满足 `memmove`），0 隐式 `memcpy`/`memset` 符号；
//! - 逐指令绑定 `SourceLoc::new(pc as u32)` 支撑硬件精确 `JitSourceMap`。

use crate::abi_ctx::{
    trap_kind_to_jit_code, JitRtTable, JitVmCtx, EXEC_OK, EXEC_SUSPEND_AWAIT, MAX_JIT_CALL_ARGS,
    TRAP_DIV_BY_ZERO, TRAP_FIXED_OVERFLOW, TRAP_INDEX_OUT_OF_BOUNDS, TRAP_INT_OVERFLOW,
    TRAP_OUT_OF_FUEL, TRAP_STACK_OVERFLOW, TRAP_UNREACHABLE,
};
use crate::JitCompileError;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block, Endianness, InstBuilder, JumpTableData, MemFlagsData, SigRef,
    Signature, SourceLoc, StackSlot, StackSlotData, StackSlotKind, Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::Module;
use jian_vm::abi::{IntWidth, OPT_SLICE_NONE, REGION_COLD, REGION_STACK};
use jian_vm::jbc::{
    code_to_int_width, dec_br, dec_call, dec_ptr_off, dec_ptr_var, dec_ri, dec_rrr, HotJsonOp,
    HotListOp, HotMapOp, HotNewKind, HotSetOp, HotStrBufOp, JbcModule, Opcode, RegTy, StrOpKind,
};
use jian_vm::layout::LayoutKind;
use std::collections::{BTreeSet, HashMap};
use std::mem::offset_of;

/// 构造同步函数统一入口签名：`(ctx: *mut JitVmCtx, args_ptr: *const u64, ret_out: *mut u64) -> u32`。
pub(crate) fn build_sync_entry_sig(call_conv: CallConv, ptr_ty: types::Type) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

/// 构造无栈协程分段入口签名：`(ctx: *mut JitVmCtx, entry_pc: u32, reg_base: usize, frame_base: usize, ret_out: *mut u64) -> u32`。
pub(crate) fn build_coro_entry_sig(call_conv: CallConv, ptr_ty: types::Type) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(types::I32));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.params.push(AbiParam::new(ptr_ty));
    sig.returns.push(AbiParam::new(types::I32));
    sig
}

#[inline]
fn rel_target(pc: usize, rel: i32) -> Option<usize> {
    let t = (pc as i64).checked_add(1)?.checked_add(rel as i64)?;
    if t < 0 {
        None
    } else {
        usize::try_from(t).ok()
    }
}

#[inline]
fn cmp_i64_cc(cond: u8) -> IntCC {
    match cond {
        0 => IntCC::Equal,
        1 => IntCC::NotEqual,
        2 => IntCC::SignedLessThan,
        3 => IntCC::SignedLessThanOrEqual,
        4 => IntCC::SignedGreaterThan,
        5 => IntCC::SignedGreaterThanOrEqual,
        _ => IntCC::Equal,
    }
}

#[inline]
fn cmp_u64_cc(cond: u8) -> IntCC {
    match cond {
        0 => IntCC::Equal,
        1 => IntCC::NotEqual,
        2 => IntCC::UnsignedLessThan,
        3 => IntCC::UnsignedLessThanOrEqual,
        4 => IntCC::UnsignedGreaterThan,
        5 => IntCC::UnsignedGreaterThanOrEqual,
        _ => IntCC::Equal,
    }
}

#[inline]
fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

struct RtSigRefs {
    sync_entry: SigRef,
    fixed_from_int: SigRef,
    narrow_or_method: SigRef,
    i128_op: SigRef,
    cmp_eq: SigRef,
    zero_stack: SigRef,
    copy_bytes: SigRef,
    container_op: SigRef,
    call_fallback: SigRef,
    effect_call: SigRef,
    push_handler: SigRef,
    pop_handler: SigRef,
    save_handler_mark: SigRef,
    restore_handler_mark: SigRef,
    append_trap_frame: SigRef,
    derive_or_str_op: SigRef,
    hot_heap_op: SigRef,
}

impl RtSigRefs {
    fn import_all(fb: &mut FunctionBuilder<'_>, cc: CallConv, ptr_ty: types::Type) -> Self {
        let mk = |params: &[types::Type], ret: Option<types::Type>| -> Signature {
            let mut s = Signature::new(cc);
            for &t in params {
                s.params.push(AbiParam::new(t));
            }
            if let Some(r) = ret {
                s.returns.push(AbiParam::new(r));
            }
            s
        };
        let sync_entry = fb.import_signature(build_sync_entry_sig(cc, ptr_ty));
        let fixed_from_int = fb.import_signature(mk(
            &[ptr_ty, types::I64, types::I32, types::I64, types::I32, types::I32],
            Some(types::I32),
        ));
        let narrow_or_method = fb.import_signature(mk(
            &[
                ptr_ty,
                types::I32,
                types::I32,
                types::I64,
                types::I64,
                types::I64,
                ptr_ty,
                types::I32,
            ],
            Some(types::I32),
        ));
        let i128_op = fb.import_signature(mk(
            &[
                ptr_ty,
                types::I32,
                types::I32,
                ptr_ty,
                types::I64,
                ptr_ty,
                types::I32,
            ],
            Some(types::I32),
        ));
        let cmp_eq = fb.import_signature(mk(
            &[
                ptr_ty,
                types::I32,
                types::I32,
                types::I64,
                types::I64,
                ptr_ty,
                types::I32,
            ],
            Some(types::I32),
        ));
        let zero_stack = fb.import_signature(mk(
            &[ptr_ty, ptr_ty, ptr_ty, types::I32],
            Some(types::I32),
        ));
        let copy_bytes = fb.import_signature(mk(
            &[ptr_ty, types::I64, types::I64, ptr_ty, types::I32],
            Some(types::I32),
        ));
        let container_op = fb.import_signature(mk(
            &[
                ptr_ty,
                types::I32,
                types::I32,
                types::I32,
                ptr_ty,
                ptr_ty,
                types::I32,
            ],
            Some(types::I32),
        ));
        let call_fallback = fb.import_signature(mk(
            &[ptr_ty, types::I32, ptr_ty, types::I32, ptr_ty, types::I32],
            Some(types::I32),
        ));
        let effect_call = fb.import_signature(mk(
            &[ptr_ty, types::I32, ptr_ty, types::I32, ptr_ty, types::I32],
            Some(types::I32),
        ));
        let push_handler = fb.import_signature(mk(
            &[ptr_ty, types::I32, ptr_ty, types::I32, types::I32],
            Some(types::I32),
        ));
        let pop_handler = fb.import_signature(mk(&[ptr_ty, types::I32], Some(types::I32)));
        let save_handler_mark = fb.import_signature(mk(&[ptr_ty, ptr_ty], Some(types::I32)));
        let restore_handler_mark =
            fb.import_signature(mk(&[ptr_ty, types::I64], Some(types::I32)));
        let append_trap_frame = fb.import_signature(mk(&[ptr_ty, types::I32, types::I32], None));
        let derive_or_str_op = fb.import_signature(mk(
            &[ptr_ty, types::I32, types::I32, ptr_ty, ptr_ty, types::I32],
            Some(types::I32),
        ));
        let hot_heap_op = fb.import_signature(mk(
            &[ptr_ty, types::I32, types::I32, ptr_ty, ptr_ty, types::I32],
            Some(types::I32),
        ));

        Self {
            sync_entry,
            fixed_from_int,
            narrow_or_method,
            i128_op,
            cmp_eq,
            zero_stack,
            copy_bytes,
            container_op,
            call_fallback,
            effect_call,
            push_handler,
            pop_handler,
            save_handler_mark,
            restore_handler_mark,
            append_trap_frame,
            derive_or_str_op,
            hot_heap_op,
        }
    }
}

/// Hacker's Delight 2nd Ed. Fig. 10-1（64 位精确版）：为常量除数 `d >= 2` 计算有符号除法魔数 `(magic, shift, add_n)`，
/// 对任意 `n ∈ [i64::MIN, i64::MAX]` 严格满足：
/// `q0 = smulhi(n, magic) + (if add_n { n } else { 0 })`, `q = (q0 >> shift) + ((q0 as u64) >> 63) as i64 == n / d`。
fn compute_magic_sdiv_i64(d: i64) -> (i64, u32, bool) {
    debug_assert!(d >= 2);
    let two63: u128 = 1u128 << 63;
    let ad: u128 = d as u128;
    let anc: u128 = two63 - 1 - (two63 % ad);
    let mut p: u32 = 63;
    let mut q1: u128 = two63 / anc;
    let mut r1: u128 = two63 - q1 * anc;
    let mut q2: u128 = two63 / ad;
    let mut r2: u128 = two63 - q2 * ad;
    loop {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mag_u = q2 + 1;
    let add_n = mag_u >= two63;
    let magic = mag_u as u64 as i64;
    let shift = p - 64;
    (magic, shift, add_n)
}

/// Hacker's Delight 2nd Ed. Fig. 10-2（64 位精确版）：为常量除数 `d >= 2`（非 2 的幂）计算无符号除法魔数 `(magic, shift, add_ind)`。
fn compute_magic_udiv_u64(d: u64) -> (u64, u32, bool) {
    debug_assert!(d >= 2 && !d.is_power_of_two());
    let two63: u128 = 1u128 << 63;
    let two64: u128 = 1u128 << 64;
    let ad: u128 = d as u128;
    let nc: u128 = two64 - 1 - (two64 % ad);
    let mut p: u32 = 63;
    let mut q1: u128 = two63 / nc;
    let mut r1: u128 = two63 - q1 * nc;
    let mut q2: u128 = (two63 - 1) / ad;
    let mut r2: u128 = (two63 - 1) - q2 * ad;
    let mut add_ind = false;
    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = 2 * q1 + 1;
            r1 = 2 * r1 - nc;
        } else {
            q1 *= 2;
            r1 *= 2;
        }
        if r2 + 1 >= ad - r2 {
            if q2 >= two63 - 1 {
                add_ind = true;
            }
            q2 = 2 * q2 + 1;
            r2 = 2 * r2 + 1 - ad;
        } else {
            if q2 >= two63 {
                add_ind = true;
            }
            q2 *= 2;
            r2 = 2 * r2 + 1;
        }
        let delta = ad - 1 - r2;
        if !(p < 128 && (q1 < delta || (q1 == delta && r1 == 0))) {
            break;
        }
    }
    let magic = (q2 + 1) as u64;
    let shift = p - 64;
    (magic, shift, add_ind)
}

/// 为已证非负的 64 位有符号被除数 `0 <= n <= i64::MAX` 与非 2 的幂常量除数 `3 <= d <= i64::MAX`
/// 计算精确无符号单乘魔数 `(magic, shift)`，严格满足：
/// `n / d == umulhi(n, magic) >> shift`（零 `add_n`、零符号修正、不占 `%rax`）。
fn compute_magic_nonneg_i64(d: i64) -> (u64, u32) {
    debug_assert!(d >= 3 && !(d as u64).is_power_of_two());
    let du = d as u128;
    let k = ((d as u64) - 1).ilog2() + 1;
    let p = 63 + k;
    let two_p = 1u128 << p;
    let m = two_p.div_ceil(du);
    debug_assert!(m <= u64::MAX as u128);
    (m as u64, p - 64)
}

/// 保守枚举一条 `.jbc` 指令可能读取的全部寄存器槽位（供入口块常量支配前置读校验）。
fn mark_inst_read_regs(
    m: &JbcModule,
    func: &jian_vm::jbc::JbcFunc,
    ins: u64,
    op: Opcode,
    seen_read: &mut [bool],
) {
    let n = seen_read.len();
    let mut mark = |r: usize| {
        if r < n {
            seen_read[r] = true;
            if func.reg_types.get(r) == Some(&RegTy::I128Lo) && r + 1 < n {
                seen_read[r + 1] = true;
            }
        }
    };
    match op {
        Opcode::Nop
        | Opcode::Jmp
        | Opcode::ConstBool
        | Opcode::ConstU32Zero
        | Opcode::ConstI32Sign
        | Opcode::Const64
        | Opcode::ConstI128
        | Opcode::ConstStr
        | Opcode::FrameSlotPtr
        | Opcode::OptSliceNone
        | Opcode::RetVoid
        | Opcode::Trap
        | Opcode::PopHandler => {}
        Opcode::Call => {
            let (_, arg_base, callee_id) = dec_call(ins);
            let pslots = m
                .functions
                .get(callee_id as usize)
                .map_or(0, |c| c.param_reg_slots as usize);
            for k in 0..pslots {
                mark(arg_base as usize + k);
            }
        }
        Opcode::EffectCall => {
            let (_, arg_base, site_id) = dec_call(ins);
            let pslots = m
                .effect_call_sites
                .get(site_id as usize)
                .and_then(|cs| m.effects.get(cs.eff_id as usize))
                .and_then(|e| {
                    let cs = &m.effect_call_sites[site_id as usize];
                    e.methods.get(cs.method_idx as usize)
                })
                .map_or(0, |meth| meth.param_reg_tys.len());
            for k in 0..pslots {
                mark(arg_base as usize + k);
            }
        }
        Opcode::PushHandler => {
            let (_, arg_base, hid) = dec_call(ins);
            let cslots = m
                .effect_handlers
                .get(hid as usize)
                .map_or(0, |h| h.capture_reg_tys.len());
            for k in 0..cslots {
                mark(arg_base as usize + k);
            }
        }
        Opcode::AwaitEffect | Opcode::AwaitCall => {
            for slot in seen_read.iter_mut() {
                *slot = true;
            }
        }
        Opcode::BrIfTrue
        | Opcode::BrIfFalse
        | Opcode::JmpIfEqI64
        | Opcode::JmpIfNeI64
        | Opcode::JmpIfLtI64
        | Opcode::JmpIfLeI64
        | Opcode::JmpIfGtI64
        | Opcode::JmpIfGeI64
        | Opcode::JmpIfEqU64
        | Opcode::JmpIfNeU64
        | Opcode::JmpIfLtU64
        | Opcode::JmpIfLeU64
        | Opcode::JmpIfGtU64
        | Opcode::JmpIfGeU64
        | Opcode::LoopIncLtI64
        | Opcode::LoopIncLtU64 => {
            let (_, a, b) = dec_br(ins);
            mark(a as usize);
            mark(b as usize);
        }
        Opcode::JumpTable | Opcode::ZeroMem | Opcode::InitVariant | Opcode::AssertTrue => {
            let (_, dst, _) = dec_ri(ins);
            mark(dst as usize);
        }
        Opcode::FieldMutPtr
        | Opcode::FieldConstPtr
        | Opcode::ArrayAsSlice
        | Opcode::LoadBoolOff
        | Opcode::LoadI8Off
        | Opcode::LoadI16Off
        | Opcode::LoadI32Off
        | Opcode::LoadI64Off
        | Opcode::LoadU8Off
        | Opcode::LoadU16Off
        | Opcode::LoadU32Off
        | Opcode::LoadU64Off
        | Opcode::LoadI128Off
        | Opcode::LoadStrOff => {
            let (_, base, _) = dec_ptr_off(ins);
            mark(base as usize);
        }
        Opcode::CopyBytes
        | Opcode::StoreBoolOff
        | Opcode::StoreI8Off
        | Opcode::StoreI16Off
        | Opcode::StoreI32Off
        | Opcode::StoreI64Off
        | Opcode::StoreU8Off
        | Opcode::StoreU16Off
        | Opcode::StoreU32Off
        | Opcode::StoreU64Off
        | Opcode::StoreI128Off
        | Opcode::StoreStrOff => {
            let (dst_or_val, base, _) = dec_ptr_off(ins);
            mark(dst_or_val as usize);
            mark(base as usize);
        }
        Opcode::VariantStoreField => {
            let (src_r, base, _, _) = dec_ptr_var(ins);
            mark(src_r as usize);
            mark(base as usize);
        }
        Opcode::VariantLoadField => {
            let (dst, base, _, _) = dec_ptr_var(ins);
            mark(dst as usize);
            mark(base as usize);
        }
        Opcode::Ret | Opcode::RetI128 => {
            let (_, _, a, _) = dec_rrr(ins);
            mark(a as usize);
        }
        Opcode::SliceSub => {
            let (_, _, a, b) = dec_rrr(ins);
            mark(a as usize);
            mark(b as usize);
            mark(b as usize + 1);
        }
        Opcode::StoreVal
        | Opcode::FixedFromInt
        | Opcode::IntTryNarrow
        | Opcode::IntCheckedBin
        | Opcode::IntCheckedAbs
        | Opcode::I128CheckedBin
        | Opcode::I128CheckedAbs
        | Opcode::FixedStrFromStr
        | Opcode::FixedStrFromAscii
        | Opcode::FixedStrLen
        | Opcode::FixedStrByteAt
        | Opcode::FixedStrToUpper
        | Opcode::FixedStrEqStr
        | Opcode::RingBufLen
        | Opcode::RingBufGet
        | Opcode::RingBufLast
        | Opcode::RingBufPushOverwrite
        | Opcode::RingBufTryPush
        | Opcode::RingBufPopFront
        | Opcode::RingBufClear
        | Opcode::RingBufElemConstPtr => {
            let (_, dst, a, b) = dec_rrr(ins);
            mark(dst as usize);
            mark(a as usize);
            mark(b as usize);
        }
        Opcode::LayoutDebug
        | Opcode::LayoutToJson
        | Opcode::LayoutFromJson
        | Opcode::LayoutToBytes
        | Opcode::LayoutFromBytes
        | Opcode::StrConcat => {
            let (_, dst, a, b) = dec_rrr(ins);
            if matches!(
                op,
                Opcode::LayoutFromJson | Opcode::LayoutToBytes | Opcode::LayoutFromBytes
            ) {
                mark(dst as usize);
            }
            let a_is_unit = matches!(
                op,
                Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
            ) && matches!(
                m.layouts.get(b as usize).map(|l| &l.kind),
                Some(jian_vm::layout::LayoutKind::Unit)
            );
            if !a_is_unit {
                mark(a as usize);
                if matches!(
                    op,
                    Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
                ) && matches!(func.reg_types.get(a as usize), Some(RegTy::I128Lo))
                {
                    mark(a as usize + 1);
                }
            }
            if op == Opcode::StrConcat {
                mark(b as usize);
            }
        }
        Opcode::StrOp => {
            let (sub, dst, a, b) = dec_rrr(ins);
            if let Some(kind) = StrOpKind::from_u8(sub) {
                if kind.writes_option_ptr() {
                    mark(dst as usize);
                }
                mark(a as usize);
                if !matches!(kind, StrOpKind::Len | StrOpKind::IsEmpty | StrOpKind::Trim) {
                    mark(b as usize);
                }
                if kind.uses_b_pair() {
                    mark(b as usize + 1);
                }
            }
        }
        _ => {
            let (_, _, a, b) = dec_rrr(ins);
            mark(a as usize);
            mark(b as usize);
        }
    }
}

/// 流敏感且 100% 支配可靠的入口块单定义全局常量分析（闭环 Critical-01）：
/// 仅当 `!is_coro_mode` 且入口基本块 `0` 无任何回边前驱（严格支配全函数可达指令）、
/// 寄存器 `r` 在整函数中仅被写入 1 次、该唯一写入位于 `0..block0_end_excl` 且之前未被任何指令读取时，
/// 才认定其为全函数不变常量（支持入口块内拓扑有序的单定义 `Mov` 传播）。
fn analyze_entry_block_constants(
    m: &JbcModule,
    func: &jian_vm::jbc::JbcFunc,
    block0_end_excl: usize,
    block0_has_no_backedge: bool,
    is_coro_mode: bool,
) -> (Vec<Option<i64>>, Vec<Option<u64>>) {
    let n = func.reg_types.len();
    if is_coro_mode || !block0_has_no_backedge || n == 0 {
        return (vec![None; n], vec![None; n]);
    }
    let pslots = func.param_reg_slots as usize;
    let mut def_count = vec![0u32; n];
    let mut def_pc: Vec<Option<usize>> = vec![None; n];
    let mut seen_read = vec![false; n];
    let mut const_i64 = vec![None; n];
    let mut const_u64 = vec![None; n];
    let mut mov_src = vec![None; n];

    for slot in def_count.iter_mut().take(pslots.min(n)) {
        *slot = 2;
    }

    for (pc, &ins) in func.code.iter().enumerate() {
        let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
            return (vec![None; n], vec![None; n]);
        };
        let in_b0 = pc < block0_end_excl;
        if in_b0 {
            mark_inst_read_regs(m, func, ins, op, &mut seen_read);
        }
        match op {
            Opcode::ConstI32Sign => {
                let (_, dst, imm32) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    if in_b0 && !seen_read[d] {
                        def_count[d] = def_count[d].saturating_add(1);
                        def_pc[d] = Some(pc);
                        const_i64[d] = Some(imm32 as i32 as i64);
                    } else {
                        def_count[d] = def_count[d].saturating_add(2);
                    }
                }
            }
            Opcode::ConstU32Zero => {
                let (_, dst, imm32) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    if in_b0 && !seen_read[d] {
                        def_count[d] = def_count[d].saturating_add(1);
                        def_pc[d] = Some(pc);
                        const_i64[d] = Some(imm32 as i64);
                        const_u64[d] = Some(imm32 as u64);
                    } else {
                        def_count[d] = def_count[d].saturating_add(2);
                    }
                }
            }
            Opcode::Const64 => {
                let (_, dst, idx) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    if in_b0 && !seen_read[d] {
                        def_count[d] = def_count[d].saturating_add(1);
                        def_pc[d] = Some(pc);
                        if let Some(&v) = m.const64.get(idx as usize) {
                            const_i64[d] = Some(v as i64);
                            const_u64[d] = Some(v);
                        }
                    } else {
                        def_count[d] = def_count[d].saturating_add(2);
                    }
                }
            }
            Opcode::Mov => {
                let (_, dst, a, _) = dec_rrr(ins);
                let d = dst as usize;
                if d < n {
                    if in_b0 && !seen_read[d] {
                        def_count[d] = def_count[d].saturating_add(1);
                        def_pc[d] = Some(pc);
                        mov_src[d] = Some(a as usize);
                    } else {
                        def_count[d] = def_count[d].saturating_add(2);
                    }
                }
            }
            Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                let (_, a, _) = dec_br(ins);
                let r = a as usize;
                if r < n {
                    def_count[r] = def_count[r].saturating_add(2);
                }
            }
            // 不写任何目标寄存器的指令
            Opcode::Nop
            | Opcode::Jmp
            | Opcode::BrIfTrue
            | Opcode::BrIfFalse
            | Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64
            | Opcode::JumpTable
            | Opcode::StoreVal
            | Opcode::ZeroMem
            | Opcode::CopyBytes
            | Opcode::StoreBoolOff
            | Opcode::StoreI8Off
            | Opcode::StoreI16Off
            | Opcode::StoreI32Off
            | Opcode::StoreI64Off
            | Opcode::StoreU8Off
            | Opcode::StoreU16Off
            | Opcode::StoreU32Off
            | Opcode::StoreU64Off
            | Opcode::StoreI128Off
            | Opcode::StoreStrOff
            | Opcode::InitVariant
            | Opcode::VariantStoreField
            | Opcode::Ret
            | Opcode::RetI128
            | Opcode::RetVoid
            | Opcode::Trap
            | Opcode::AssertTrue
            | Opcode::PushHandler
            | Opcode::PopHandler => {}
            // 写 dst（仅当 reg_types[dst] == I128Lo 时才会同时写 dst+1）：按指令格式精确取 dst 并标记非恒定
            Opcode::Call
            | Opcode::EffectCall
            | Opcode::AwaitEffect
            | Opcode::AwaitCall
            | Opcode::FieldMutPtr
            | Opcode::FieldConstPtr
            | Opcode::ArrayAsSlice
            | Opcode::LoadBoolOff
            | Opcode::LoadI8Off
            | Opcode::LoadI16Off
            | Opcode::LoadI32Off
            | Opcode::LoadI64Off
            | Opcode::LoadU8Off
            | Opcode::LoadU16Off
            | Opcode::LoadU32Off
            | Opcode::LoadU64Off
            | Opcode::LoadI128Off
            | Opcode::LoadStrOff
            | Opcode::VariantLoadField => {
                let (dst, _, _) = dec_call(ins);
                let d = dst as usize;
                if d < n {
                    def_count[d] = def_count[d].saturating_add(2);
                    if func.reg_types[d] == RegTy::I128Lo && d + 1 < n {
                        def_count[d + 1] = def_count[d + 1].saturating_add(2);
                    }
                }
            }
            _ => {
                // RI 与 RRR 格式的 dst 均位于位 [47:32]
                let dst = ((ins >> 32) & 0xFFFF) as usize;
                if dst < n {
                    def_count[dst] = def_count[dst].saturating_add(2);
                    if func.reg_types[dst] == RegTy::I128Lo && dst + 1 < n {
                        def_count[dst + 1] = def_count[dst + 1].saturating_add(2);
                    }
                }
            }
        }
    }

    for r in 0..n {
        if def_count[r] != 1 || def_pc[r].is_none() {
            const_i64[r] = None;
            const_u64[r] = None;
            mov_src[r] = None;
        }
    }
    // 最多 2 轮入口块内拓扑有序单定义 Mov 常量传播（严格要求 src 定义先于 dst 定义）
    for _ in 0..2 {
        for r in 0..n {
            if let (Some(src), Some(dpc)) = (mov_src[r], def_pc[r]) {
                if src < n && def_count[src] == 1 && def_pc[src].is_some_and(|spc| spc < dpc) {
                    if const_i64[r].is_none() {
                        const_i64[r] = const_i64[src];
                    }
                    if const_u64[r].is_none() {
                        const_u64[r] = const_u64[src];
                    }
                }
            }
        }
    }
    (const_i64, const_u64)
}

/// 判定函数是否持有或操作 `std::hot` 热堆句柄（驱动 Shadow Hot Frame Stack 与写/刷回屏障）。
fn func_uses_hot_handles(m: &JbcModule, func: &jian_vm::jbc::JbcFunc) -> bool {
    func.reg_types.iter().any(|rt| matches!(rt, RegTy::HotHandle(_)))
        || func.frame_slots.iter().any(|s| {
            m.layouts
                .get(s.layout_id as usize)
                .is_some_and(|l| l.contains_hot_handle())
        })
        || (func.has_sret
            && m.layouts
                .get(func.sret_layout_id as usize)
                .is_some_and(|l| l.contains_hot_handle()))
}

/// 严格纯内联叶函数判定（白名单制，闭环 Critical-03）：
/// 仅当函数为同步函数、栈帧 `<= 64B` 且函数体全部指令均为 100% 纯内联降级（零 `rt_table` 调用、零 `Call`、
/// 零 `EffectCall`/`Handler`/`Await*`）时返回 `true`，彻底保证整个执行期无 `with_vm_and_bridge` 重建 `&mut VmCore`。
fn fn_is_strictly_pure_leaf(
    m: &JbcModule,
    func: &jian_vm::jbc::JbcFunc,
    is_coro_mode: bool,
) -> bool {
    if is_coro_mode || func.frame_mem_bytes as usize > 64 || func_uses_hot_handles(m, func) {
        return false;
    }
    for &ins in &func.code {
        let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
            return false;
        };
        let inline_only = match op {
            Opcode::Nop
            | Opcode::Mov
            | Opcode::AsConstPtr
            | Opcode::AsStateView
            | Opcode::MovI128
            | Opcode::ConstBool
            | Opcode::ConstU32Zero
            | Opcode::ConstI32Sign
            | Opcode::Const64
            | Opcode::ConstI128
            | Opcode::ConstStr
            | Opcode::AddI64
            | Opcode::SubI64
            | Opcode::MulI64
            | Opcode::DivI64
            | Opcode::RemI64
            | Opcode::NegI64
            | Opcode::AddU64
            | Opcode::SubU64
            | Opcode::MulU64
            | Opcode::DivU64
            | Opcode::RemU64
            | Opcode::MulPriceQty
            | Opcode::MulFixedBps
            | Opcode::IntWiden
            | Opcode::NotBool
            | Opcode::CmpBool
            | Opcode::CmpI64
            | Opcode::CmpU64
            | Opcode::CmpNarrow
            | Opcode::Jmp
            | Opcode::BrIfTrue
            | Opcode::BrIfFalse
            | Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64
            | Opcode::LoopIncLtI64
            | Opcode::LoopIncLtU64
            | Opcode::JumpTable
            | Opcode::FrameSlotPtr
            | Opcode::FieldMutPtr
            | Opcode::FieldConstPtr
            | Opcode::LoadVal
            | Opcode::StoreVal
            | Opcode::LoadBoolOff
            | Opcode::LoadI8Off
            | Opcode::LoadI16Off
            | Opcode::LoadI32Off
            | Opcode::LoadI64Off
            | Opcode::LoadU8Off
            | Opcode::LoadU16Off
            | Opcode::LoadU32Off
            | Opcode::LoadU64Off
            | Opcode::LoadI128Off
            | Opcode::LoadStrOff
            | Opcode::StoreBoolOff
            | Opcode::StoreI8Off
            | Opcode::StoreI16Off
            | Opcode::StoreI32Off
            | Opcode::StoreI64Off
            | Opcode::StoreU8Off
            | Opcode::StoreU16Off
            | Opcode::StoreU32Off
            | Opcode::StoreU64Off
            | Opcode::StoreI128Off
            | Opcode::StoreStrOff
            | Opcode::ReadTag
            | Opcode::ArrayAsSlice
            | Opcode::ElemMutPtr
            | Opcode::ElemConstPtr
            | Opcode::SliceLen
            | Opcode::SliceSub
            | Opcode::OptSliceNone
            | Opcode::OptSliceSome
            | Opcode::OptSliceIsSome
            | Opcode::OptSliceUnwrap
            | Opcode::Ret
            | Opcode::RetI128
            | Opcode::RetVoid
            | Opcode::Trap
            | Opcode::AssertTrue => true,
            Opcode::ZeroMem => {
                let (_, _, size) = dec_ri(ins);
                (size as usize) <= 64
            }
            Opcode::CopyBytes => {
                let (_, _, len24) = dec_ptr_off(ins);
                (len24 as usize) <= 64
            }
            Opcode::InitVariant => {
                let (_, dst, _) = dec_ri(ins);
                func.reg_types
                    .get(dst as usize)
                    .and_then(|rt| rt.ptr_layout())
                    .and_then(|lid| m.layouts.get(lid as usize))
                    .is_some_and(|lay| lay.size as usize <= 64)
            }
            Opcode::VariantStoreField | Opcode::VariantLoadField => {
                let (_, base, var12, fld12) = dec_ptr_var(ins);
                func.reg_types
                    .get(base as usize)
                    .and_then(|rt| rt.ptr_layout())
                    .and_then(|lid| m.layouts.get(lid as usize))
                    .and_then(|sum_lay| sum_lay.sum_variant_field(var12 as usize, fld12 as usize))
                    .and_then(|(_, flid)| m.layouts.get(flid as usize))
                    .is_some_and(|flay| flay.is_leaf() || flay.size as usize <= 64)
            }
            _ => false,
        };
        if !inline_only {
            return false;
        }
    }
    true
}

/// 100% 保守可靠的有符号非负寄存器不动点分析：
/// 若 `nonneg[r] == true`，则函数任意不陷阱执行路径下寄存器 `r` 的有符号值恒在 `0..=i64::MAX`。
/// 参数寄存器、协程模式与任何未列入非负闭包的写入指令均保守清零为 `false`。
fn analyze_nonneg_i64_regs(
    m: &JbcModule,
    func: &jian_vm::jbc::JbcFunc,
    is_coro_mode: bool,
) -> Vec<bool> {
    let n = func.reg_types.len();
    if is_coro_mode || n == 0 {
        return vec![false; n];
    }
    let mut nonneg = vec![true; n];
    let pslots = (func.param_reg_slots as usize).min(n);
    for slot in nonneg.iter_mut().take(pslots) {
        *slot = false;
    }

    let clear_dst = |nonneg: &mut [bool], d: usize, changed: &mut bool| {
        if d < n && nonneg[d] {
            nonneg[d] = false;
            *changed = true;
        }
        if d < n && func.reg_types[d] == RegTy::I128Lo && d + 1 < n && nonneg[d + 1] {
            nonneg[d + 1] = false;
            *changed = true;
        }
    };

    loop {
        let mut changed = false;
        for &ins in &func.code {
            let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
                return vec![false; n];
            };
            match op {
                Opcode::ConstBool | Opcode::ConstU32Zero => {}
                Opcode::ConstI32Sign => {
                    let (_, dst, imm32) = dec_ri(ins);
                    if (imm32 as i32) < 0 {
                        clear_dst(&mut nonneg, dst as usize, &mut changed);
                    }
                }
                Opcode::Const64 => {
                    let (_, dst, idx) = dec_ri(ins);
                    if m.const64.get(idx as usize).is_none_or(|&v| (v as i64) < 0) {
                        clear_dst(&mut nonneg, dst as usize, &mut changed);
                    }
                }
                Opcode::Mov => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    if (a as usize) >= n || !nonneg[a as usize] {
                        clear_dst(&mut nonneg, dst as usize, &mut changed);
                    }
                }
                Opcode::AddI64
                | Opcode::MulI64
                | Opcode::DivI64
                | Opcode::RemI64
                | Opcode::MulPriceQty
                | Opcode::MulFixedBps => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    if (a as usize) >= n
                        || (b as usize) >= n
                        || !nonneg[a as usize]
                        || !nonneg[b as usize]
                    {
                        clear_dst(&mut nonneg, dst as usize, &mut changed);
                    }
                }
                Opcode::LoopIncLtI64 => {
                    let (_, a, _) = dec_br(ins);
                    if (a as usize) >= n || !nonneg[a as usize] {
                        clear_dst(&mut nonneg, a as usize, &mut changed);
                    }
                }
                Opcode::LoopIncLtU64 => {
                    let (_, a, _) = dec_br(ins);
                    clear_dst(&mut nonneg, a as usize, &mut changed);
                }
                Opcode::Nop
                | Opcode::Jmp
                | Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::JumpTable
                | Opcode::StoreVal
                | Opcode::ZeroMem
                | Opcode::CopyBytes
                | Opcode::StoreBoolOff
                | Opcode::StoreI8Off
                | Opcode::StoreI16Off
                | Opcode::StoreI32Off
                | Opcode::StoreI64Off
                | Opcode::StoreU8Off
                | Opcode::StoreU16Off
                | Opcode::StoreU32Off
                | Opcode::StoreU64Off
                | Opcode::StoreI128Off
                | Opcode::StoreStrOff
                | Opcode::InitVariant
                | Opcode::VariantStoreField
                | Opcode::Ret
                | Opcode::RetI128
                | Opcode::RetVoid
                | Opcode::Trap
                | Opcode::AssertTrue
                | Opcode::PushHandler
                | Opcode::PopHandler => {}
                Opcode::Call
                | Opcode::EffectCall
                | Opcode::AwaitEffect
                | Opcode::AwaitCall
                | Opcode::FieldMutPtr
                | Opcode::FieldConstPtr
                | Opcode::ArrayAsSlice
                | Opcode::LoadBoolOff
                | Opcode::LoadI8Off
                | Opcode::LoadI16Off
                | Opcode::LoadI32Off
                | Opcode::LoadI64Off
                | Opcode::LoadU8Off
                | Opcode::LoadU16Off
                | Opcode::LoadU32Off
                | Opcode::LoadU64Off
                | Opcode::LoadI128Off
                | Opcode::LoadStrOff
                | Opcode::VariantLoadField => {
                    let (dst, _, _) = dec_call(ins);
                    clear_dst(&mut nonneg, dst as usize, &mut changed);
                }
                _ => {
                    let dst = ((ins >> 32) & 0xFFFF) as usize;
                    clear_dst(&mut nonneg, dst, &mut changed);
                }
            }
        }
        if !changed {
            break;
        }
    }
    nonneg
}

/// 100% 保守可靠的合法区标签寄存器不动点分析：
/// 若 `valid_region[r] == true`，则任意不陷阱执行路径下寄存器 `r` 的高 2 位区标签恒满足 `<= 1`（`REGION_STACK` 或 `REGION_COLD`）。
fn analyze_valid_region_regs(
    func: &jian_vm::jbc::JbcFunc,
    is_coro_mode: bool,
) -> Vec<bool> {
    let n = func.reg_types.len();
    if is_coro_mode || n == 0 {
        return vec![false; n];
    }
    let mut valid = vec![true; n];
    let pslots = (func.param_reg_slots as usize).min(n);
    for slot in valid.iter_mut().take(pslots) {
        *slot = false;
    }

    let clear_dst = |valid: &mut [bool], d: usize, changed: &mut bool| {
        if d < n && valid[d] {
            valid[d] = false;
            *changed = true;
        }
        if d < n && func.reg_types[d] == RegTy::I128Lo && d + 1 < n && valid[d + 1] {
            valid[d + 1] = false;
            *changed = true;
        }
    };

    loop {
        let mut changed = false;
        for &ins in &func.code {
            let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
                return vec![false; n];
            };
            match op {
                // 下列指令本身保证输出高 2 位区标签 <= 1（或越界时先行陷阱）
                Opcode::FrameSlotPtr
                | Opcode::ArrayAsSlice
                | Opcode::FieldMutPtr
                | Opcode::FieldConstPtr
                | Opcode::ElemMutPtr
                | Opcode::ElemConstPtr => {}
                Opcode::Mov | Opcode::AsConstPtr | Opcode::AsStateView => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    if (a as usize) >= n || !valid[a as usize] {
                        clear_dst(&mut valid, dst as usize, &mut changed);
                    }
                }
                Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                    let (_, a, _) = dec_br(ins);
                    clear_dst(&mut valid, a as usize, &mut changed);
                }
                Opcode::Nop
                | Opcode::Jmp
                | Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::JumpTable
                | Opcode::StoreVal
                | Opcode::ZeroMem
                | Opcode::CopyBytes
                | Opcode::StoreBoolOff
                | Opcode::StoreI8Off
                | Opcode::StoreI16Off
                | Opcode::StoreI32Off
                | Opcode::StoreI64Off
                | Opcode::StoreU8Off
                | Opcode::StoreU16Off
                | Opcode::StoreU32Off
                | Opcode::StoreU64Off
                | Opcode::StoreI128Off
                | Opcode::StoreStrOff
                | Opcode::InitVariant
                | Opcode::VariantStoreField
                | Opcode::Ret
                | Opcode::RetI128
                | Opcode::RetVoid
                | Opcode::Trap
                | Opcode::AssertTrue
                | Opcode::PushHandler
                | Opcode::PopHandler => {}
                Opcode::Call
                | Opcode::EffectCall
                | Opcode::AwaitEffect
                | Opcode::AwaitCall
                | Opcode::LoadBoolOff
                | Opcode::LoadI8Off
                | Opcode::LoadI16Off
                | Opcode::LoadI32Off
                | Opcode::LoadI64Off
                | Opcode::LoadU8Off
                | Opcode::LoadU16Off
                | Opcode::LoadU32Off
                | Opcode::LoadU64Off
                | Opcode::LoadI128Off
                | Opcode::LoadStrOff
                | Opcode::VariantLoadField => {
                    let (dst, _, _) = dec_call(ins);
                    clear_dst(&mut valid, dst as usize, &mut changed);
                }
                _ => {
                    let dst = ((ins >> 32) & 0xFFFF) as usize;
                    clear_dst(&mut valid, dst, &mut changed);
                }
            }
        }
        if !changed {
            break;
        }
    }
    valid
}

#[derive(Clone, Copy)]
struct CheckedReadPtr {
    phys_base: Value,
    base_off: Value,
    buf_len: Value,
    proven_len: u64,
}

struct LowerEnv<'a, 'b> {
    fb: FunctionBuilder<'a>,
    m: &'b JbcModule,
    is_coro: bool,
    is_pure_leaf: bool,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_le: MemFlagsData,
    sigs: RtSigRefs,
    ctx_ptr: Value,
    ret_out_ptr: Value,
    cur_checked_reads: HashMap<Value, CheckedReadPtr>,
    cur_known_ptr_parts: HashMap<Value, (Value, Value)>,
    const_i64: Vec<Option<i64>>,
    const_u64: Vec<Option<u64>>,
    nonneg_i64: Vec<bool>,
    valid_region: Vec<bool>,
    coro_reg_base: Option<Value>,
    hot_reg_base_var: Variable,
    hot_handle_regs: Vec<usize>,
    frame_base_val: Value,
    v_since: Variable,
    reg_vars: Vec<Variable>,
    pc_blocks: HashMap<usize, Block>,
    leaf_trap_blk: Block,
    prop_trap_blk: Block,
    ret_epilogue_blk: Block,
    scratch_args_slot: Option<StackSlot>,
    scratch_out_slot: StackSlot,
    scratch_4_slot: StackSlot,
}

impl LowerEnv<'_, '_> {
    #[inline]
    fn cast_u64(&mut self, v: Value) -> Value {
        if self.ptr_ty == types::I64 {
            v
        } else {
            self.fb.ins().uextend(types::I64, v)
        }
    }

    #[inline]
    fn cast_ptr_int(&mut self, v: Value) -> Value {
        if self.ptr_ty == types::I64 {
            v
        } else {
            self.fb.ins().ireduce(self.ptr_ty, v)
        }
    }

    #[inline]
    fn load_rt_fn(&mut self, field_off: usize) -> Value {
        // 防御性清空：绝不允许任何只读裸指针缓存跨越 rt_table FFI 边界（闭环 Critical-03）
        debug_assert!(!self.is_pure_leaf);
        self.cur_checked_reads.clear();
        let rt_ptr = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, rt_table) as i32,
        );
        self.fb
            .ins()
            .load(self.ptr_ty, self.mem_trusted, rt_ptr, field_off as i32)
    }

    /// 在可能分配或触发 `HotHeap` GC 的调用前，将活跃 `HotHandle` 寄存器变量刷回 `VmCore.reg_stack` 镜像窗。
    fn emit_flush_hot_handles(&mut self) {
        if self.hot_handle_regs.is_empty() {
            return;
        }
        let reg_base_ptr = if self.is_coro {
            self.coro_reg_base.unwrap()
        } else {
            self.fb.use_var(self.hot_reg_base_var)
        };
        let reg_ptr = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, reg_ptr) as i32,
        );
        let byte_base = self.fb.ins().ishl_imm_u(reg_base_ptr, 3);
        let frame_regs_ptr = self.fb.ins().iadd(reg_ptr, byte_base);
        for i in 0..self.hot_handle_regs.len() {
            let r = self.hot_handle_regs[i];
            let v = self.fb.use_var(self.reg_vars[r]);
            self.fb
                .ins()
                .store(self.mem_trusted, v, frame_regs_ptr, (r * 8) as i32);
        }
    }

    /// 随指令步进精确维护流敏感常量状态（每条指令降级后调用，闭环 Critical-01）。
    fn update_local_consts(&mut self, func: &jian_vm::jbc::JbcFunc, ins: u64, op: Opcode) {
        let n = self.const_i64.len();
        let clear = |ci: &mut [Option<i64>], cu: &mut [Option<u64>], d: usize| {
            if d < n {
                ci[d] = None;
                cu[d] = None;
                if func.reg_types.get(d) == Some(&RegTy::I128Lo) && d + 1 < n {
                    ci[d + 1] = None;
                    cu[d + 1] = None;
                }
            }
        };
        match op {
            Opcode::ConstI32Sign => {
                let (_, dst, imm32) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    self.const_i64[d] = Some(imm32 as i32 as i64);
                    self.const_u64[d] = None;
                }
            }
            Opcode::ConstU32Zero => {
                let (_, dst, imm32) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    self.const_i64[d] = Some(imm32 as i64);
                    self.const_u64[d] = Some(imm32 as u64);
                }
            }
            Opcode::Const64 => {
                let (_, dst, idx) = dec_ri(ins);
                let d = dst as usize;
                if d < n {
                    if let Some(&v) = self.m.const64.get(idx as usize) {
                        self.const_i64[d] = Some(v as i64);
                        self.const_u64[d] = Some(v);
                    } else {
                        clear(&mut self.const_i64, &mut self.const_u64, d);
                    }
                }
            }
            Opcode::Mov => {
                let (_, dst, a, _) = dec_rrr(ins);
                let d = dst as usize;
                let s = a as usize;
                if d < n {
                    if s < n {
                        self.const_i64[d] = self.const_i64[s];
                        self.const_u64[d] = self.const_u64[s];
                    } else {
                        clear(&mut self.const_i64, &mut self.const_u64, d);
                    }
                }
            }
            Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                let (_, a, _) = dec_br(ins);
                clear(&mut self.const_i64, &mut self.const_u64, a as usize);
            }
            Opcode::Nop
            | Opcode::Jmp
            | Opcode::BrIfTrue
            | Opcode::BrIfFalse
            | Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64
            | Opcode::JumpTable
            | Opcode::StoreVal
            | Opcode::ZeroMem
            | Opcode::CopyBytes
            | Opcode::StoreBoolOff
            | Opcode::StoreI8Off
            | Opcode::StoreI16Off
            | Opcode::StoreI32Off
            | Opcode::StoreI64Off
            | Opcode::StoreU8Off
            | Opcode::StoreU16Off
            | Opcode::StoreU32Off
            | Opcode::StoreU64Off
            | Opcode::StoreI128Off
            | Opcode::StoreStrOff
            | Opcode::InitVariant
            | Opcode::VariantStoreField
            | Opcode::Ret
            | Opcode::RetI128
            | Opcode::RetVoid
            | Opcode::Trap
            | Opcode::AssertTrue
            | Opcode::PushHandler
            | Opcode::PopHandler => {}
            Opcode::Call
            | Opcode::EffectCall
            | Opcode::AwaitEffect
            | Opcode::AwaitCall
            | Opcode::FieldMutPtr
            | Opcode::FieldConstPtr
            | Opcode::ArrayAsSlice
            | Opcode::LoadBoolOff
            | Opcode::LoadI8Off
            | Opcode::LoadI16Off
            | Opcode::LoadI32Off
            | Opcode::LoadI64Off
            | Opcode::LoadU8Off
            | Opcode::LoadU16Off
            | Opcode::LoadU32Off
            | Opcode::LoadU64Off
            | Opcode::LoadI128Off
            | Opcode::LoadStrOff
            | Opcode::VariantLoadField => {
                let (dst, _, _) = dec_call(ins);
                clear(&mut self.const_i64, &mut self.const_u64, dst as usize);
            }
            _ => {
                let dst = ((ins >> 32) & 0xFFFF) as usize;
                clear(&mut self.const_i64, &mut self.const_u64, dst);
            }
        }
    }

    #[inline]
    fn add_since(&mut self, delta: i64) {
        if delta > 0 {
            let cur = self.fb.use_var(self.v_since);
            let nxt = self.fb.ins().iadd_imm_s(cur, delta);
            self.fb.def_var(self.v_since, nxt);
        }
    }

    /// 发出单点 Fuel 扣减（供回边 `target <= pc` 与 `Call` 共用，精确以 `pc` 报 `TRAP_OUT_OF_FUEL`）。
    fn emit_charge_fuel_inline(&mut self, pc: usize) {
        let chk_blk = self.fb.create_block();
        let oom_blk = self.fb.create_block();
        let ok_blk = self.fb.create_block();
        let cont_blk = self.fb.create_block();
        self.fb.set_cold_block(chk_blk);
        self.fb.set_cold_block(oom_blk);
        self.fb.set_cold_block(ok_blk);

        // 直接按需检测 ctx.check_fuel，避免从序言全程存活占据寄存器或溢出至栈槽
        let check_fuel = self.fb.ins().load(
            types::I8,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, check_fuel) as i32,
        );
        self.fb.ins().brif(check_fuel, chk_blk, &[], cont_blk, &[]);
        self.fb.seal_block(chk_blk);

        self.fb.switch_to_block(chk_blk);
        let cur_since = self.fb.use_var(self.v_since);
        let one = self.fb.ins().iconst(types::I64, 1);
        let cost = self.fb.ins().umax(cur_since, one);
        let z = self.fb.ins().iconst(types::I64, 0);
        self.fb.def_var(self.v_since, z);
        let rem = self.fb.ins().load(
            types::I64,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, fuel_remaining) as i32,
        );
        let insufficient = self.fb.ins().icmp(IntCC::UnsignedLessThan, rem, cost);
        self.fb.ins().brif(insufficient, oom_blk, &[], ok_blk, &[]);
        self.fb.seal_block(oom_blk);
        self.fb.seal_block(ok_blk);

        self.fb.switch_to_block(oom_blk);
        let z2 = self.fb.ins().iconst(types::I64, 0);
        self.fb.ins().store(
            self.mem_trusted,
            z2,
            self.ctx_ptr,
            offset_of!(JitVmCtx, fuel_remaining) as i32,
        );
        let lim = self.fb.ins().load(
            types::I64,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, fuel_limit) as i32,
        );
        self.fb.ins().store(
            self.mem_trusted,
            lim,
            self.ctx_ptr,
            offset_of!(JitVmCtx, trap_aux1) as i32,
        );
        let tc = self.fb.ins().iconst(types::I32, TRAP_OUT_OF_FUEL as i64);
        let tp = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb
            .ins()
            .jump(self.leaf_trap_blk, &[tc.into(), tp.into()]);

        self.fb.switch_to_block(ok_blk);
        let new_rem = self.fb.ins().isub(rem, cost);
        self.fb.ins().store(
            self.mem_trusted,
            new_rem,
            self.ctx_ptr,
            offset_of!(JitVmCtx, fuel_remaining) as i32,
        );
        self.fb.ins().jump(cont_blk, &[]);
        self.fb.seal_block(cont_blk);

        self.fb.switch_to_block(cont_blk);
    }

    /// 发出带回边 Fuel 扣减的跳转（仅 `target <= pc` 时扣费）。
    fn emit_edge_jump(&mut self, pc: usize, target: usize) {
        let target_blk = self.pc_blocks[&target];
        if target <= pc {
            self.emit_charge_fuel_inline(pc);
        }
        self.fb.ins().jump(target_blk, &[]);
    }

    /// 发出本帧叶子条件陷阱（`cond != 0` 跳冷桩块再转 `leaf_trap_blk`，避免热路径预装 `trap_code/pc`）。
    fn emit_leaf_trap_if(&mut self, cond: Value, trap_code: u32, pc: usize) {
        let trap_blk = self.fb.create_block();
        let cont_blk = self.fb.create_block();
        self.fb.set_cold_block(trap_blk);
        self.fb.ins().brif(cond, trap_blk, &[], cont_blk, &[]);
        self.fb.seal_block(trap_blk);
        self.fb.seal_block(cont_blk);
        self.fb.switch_to_block(trap_blk);
        let tc = self.fb.ins().iconst(types::I32, trap_code as i64);
        let tp = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb
            .ins()
            .jump(self.leaf_trap_blk, &[tc.into(), tp.into()]);
        self.fb.switch_to_block(cont_blk);
    }

    /// 检查 `rt_table` 叶子辅助返回码：非 0 时跳冷桩块再转 `leaf_trap_blk`（适用于纯算子/内存/容器叶子辅助）。
    fn emit_check_leaf_rt_code(&mut self, code: Value, pc: usize) {
        let trap_blk = self.fb.create_block();
        let cont_blk = self.fb.create_block();
        self.fb.set_cold_block(trap_blk);
        let is_err = self.fb.ins().icmp_imm_u(IntCC::NotEqual, code, EXEC_OK as i64);
        self.fb.ins().brif(is_err, trap_blk, &[], cont_blk, &[]);
        self.fb.seal_block(trap_blk);
        self.fb.seal_block(cont_blk);
        self.fb.switch_to_block(trap_blk);
        let tp = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb
            .ins()
            .jump(self.leaf_trap_blk, &[code.into(), tp.into()]);
        self.fb.switch_to_block(cont_blk);
    }

    /// 检查子调用 / `EffectCall` 返回码：非 0 时跳冷桩块再转 `prop_trap_blk`（绝不覆写内层陷阱，追加本帧）。
    fn emit_check_prop_code(&mut self, code: Value, pc: usize) {
        let trap_blk = self.fb.create_block();
        let cont_blk = self.fb.create_block();
        self.fb.set_cold_block(trap_blk);
        let is_err = self.fb.ins().icmp_imm_u(IntCC::NotEqual, code, EXEC_OK as i64);
        self.fb.ins().brif(is_err, trap_blk, &[], cont_blk, &[]);
        self.fb.seal_block(trap_blk);
        self.fb.seal_block(cont_blk);
        self.fb.switch_to_block(trap_blk);
        let tp = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb
            .ins()
            .jump(self.prop_trap_blk, &[code.into(), tp.into()]);
        self.fb.switch_to_block(cont_blk);
    }

    /// 解析带区标签指针 `(region, abs_off)` 并校验可读边界（支持 `REGION_STACK` 与 `REGION_COLD`），返回物理地址。
    fn emit_checked_read_addr(
        &mut self,
        raw_ptr: Value,
        extra_off: u64,
        access_len: u64,
        pc: usize,
    ) -> Value {
        // 纯叶函数快速路径：复用单前驱支配链上已核验的同 SSA 指针，并通过 ctx 零寄存器溢出偏移读取 (ptr, len)
        if let (true, Some(need)) = (
            self.is_pure_leaf,
            extra_off
                .checked_add(access_len)
                .filter(|&n| n <= u32::MAX as u64),
        ) {
            if let Some(&cached) = self.cur_checked_reads.get(&raw_ptr) {
                if need <= cached.proven_len {
                    return if extra_off == 0 {
                        cached.phys_base
                    } else {
                        self.fb.ins().iadd_imm_u(cached.phys_base, extra_off as i64)
                    };
                }
                let end_off = self.fb.ins().iadd_imm_u(cached.base_off, need as i64);
                let oob = self
                    .fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, end_off, cached.buf_len);
                self.emit_leaf_trap_if(oob, TRAP_UNREACHABLE, pc);
                self.cur_checked_reads.insert(
                    raw_ptr,
                    CheckedReadPtr {
                        proven_len: need,
                        ..cached
                    },
                );
                return if extra_off == 0 {
                    cached.phys_base
                } else {
                    self.fb.ins().iadd_imm_u(cached.phys_base, extra_off as i64)
                };
            }

            let (region, base_off) = if let Some(&(reg, off)) = self.cur_known_ptr_parts.get(&raw_ptr) {
                (reg, off)
            } else {
                let reg = self.fb.ins().ushr_imm_u(raw_ptr, 62);
                let bad_reg = self
                    .fb
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThan, reg, 1);
                self.emit_leaf_trap_if(bad_reg, TRAP_UNREACHABLE, pc);
                let mask32 = self.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
                let off = self.fb.ins().band(raw_ptr, mask32);
                (reg, off)
            };

            // 利用 JitVmCtx 前 4 字段精确布局：REGION_COLD(1)->偏移 0, REGION_STACK(0)->偏移 2*ptr_bytes
            let ptr_bytes = self.ptr_ty.bytes() as usize;
            debug_assert_eq!(offset_of!(JitVmCtx, cold_ptr), 0);
            debug_assert_eq!(offset_of!(JitVmCtx, cold_len), ptr_bytes);
            debug_assert_eq!(offset_of!(JitVmCtx, stack_ptr), 2 * ptr_bytes);
            debug_assert_eq!(offset_of!(JitVmCtx, stack_len), 3 * ptr_bytes);
            let pair_shift: i64 = if ptr_bytes == 8 { 4 } else { 3 };
            let inv_reg = self.fb.ins().bxor_imm_u(region, 1);
            let pair_off = self.fb.ins().ishl_imm_u(inv_reg, pair_shift);
            let pair_off_ptr = self.cast_ptr_int(pair_off);
            let pair_base = self.fb.ins().iadd(self.ctx_ptr, pair_off_ptr);
            let mem_ro = self.mem_trusted.with_readonly(true);
            let buf_len_raw =
                self.fb
                    .ins()
                    .load(self.ptr_ty, mem_ro, pair_base, ptr_bytes as i32);
            let buf_len = self.cast_u64(buf_len_raw);
            let end_off = if need == 0 {
                base_off
            } else {
                self.fb.ins().iadd_imm_u(base_off, need as i64)
            };
            let oob = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, end_off, buf_len);
            self.emit_leaf_trap_if(oob, TRAP_UNREACHABLE, pc);
            let buf_ptr = self.fb.ins().load(self.ptr_ty, mem_ro, pair_base, 0);
            let base_off_ptr = self.cast_ptr_int(base_off);
            let phys_base = self.fb.ins().iadd(buf_ptr, base_off_ptr);
            self.cur_checked_reads.insert(
                raw_ptr,
                CheckedReadPtr {
                    phys_base,
                    base_off,
                    buf_len,
                    proven_len: need,
                },
            );
            return if extra_off == 0 {
                phys_base
            } else {
                self.fb.ins().iadd_imm_u(phys_base, extra_off as i64)
            };
        }

        let region = self.fb.ins().ushr_imm_u(raw_ptr, 62);
        let mask32 = self.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
        let base_off = self.fb.ins().band(raw_ptr, mask32);
        let abs_off = if extra_off == 0 {
            base_off
        } else {
            self.fb.ins().iadd_imm_u(base_off, extra_off as i64)
        };
        let end_off = if access_len == 0 {
            abs_off
        } else {
            self.fb.ins().iadd_imm_u(abs_off, access_len as i64)
        };

        let stack_blk = self.fb.create_block();
        let chk_cold_blk = self.fb.create_block();
        let cold_blk = self.fb.create_block();
        let bounds_blk = self.fb.create_block();
        self.fb.append_block_param(bounds_blk, self.ptr_ty);
        self.fb.append_block_param(bounds_blk, types::I64);
        let ok_blk = self.fb.create_block();

        let is_stack = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::Equal, region, REGION_STACK as i64);
        self.fb.ins().brif(is_stack, stack_blk, &[], chk_cold_blk, &[]);

        self.fb.switch_to_block(stack_blk);
        let sp = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, stack_ptr) as i32,
        );
        let sl_raw = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, stack_len) as i32,
        );
        let sl = self.cast_u64(sl_raw);
        self.fb.ins().jump(bounds_blk, &[sp.into(), sl.into()]);

        self.fb.switch_to_block(chk_cold_blk);
        let is_cold = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::Equal, region, REGION_COLD as i64);
        let tc = self.fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
        let tp = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb.ins().brif(
            is_cold,
            cold_blk,
            &[],
            self.leaf_trap_blk,
            &[tc.into(), tp.into()],
        );

        self.fb.switch_to_block(cold_blk);
        let cp = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, cold_ptr) as i32,
        );
        let cl_raw = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, cold_len) as i32,
        );
        let cl = self.cast_u64(cl_raw);
        self.fb.ins().jump(bounds_blk, &[cp.into(), cl.into()]);

        self.fb.switch_to_block(bounds_blk);
        let buf_ptr = self.fb.block_params(bounds_blk)[0];
        let buf_len = self.fb.block_params(bounds_blk)[1];
        let oob = self.fb.ins().icmp(IntCC::UnsignedGreaterThan, end_off, buf_len);
        let tc2 = self.fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
        let tp2 = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb.ins().brif(
            oob,
            self.leaf_trap_blk,
            &[tc2.into(), tp2.into()],
            ok_blk,
            &[],
        );

        self.fb.switch_to_block(ok_blk);
        let off_ptr = self.cast_ptr_int(abs_off);
        self.fb.ins().iadd(buf_ptr, off_ptr)
    }

    /// 校验可写地址（严锁 `region == REGION_STACK && end_off <= stack_len`，杜绝写冷区），返回 `(phys_addr, abs_off_u64)`。
    fn emit_checked_write_addr(
        &mut self,
        raw_ptr: Value,
        extra_off: u64,
        access_len: u64,
        pc: usize,
    ) -> (Value, Value) {
        let region = self.fb.ins().ushr_imm_u(raw_ptr, 62);
        let bad_reg = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::NotEqual, region, REGION_STACK as i64);

        let mask32 = self.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
        let base_off = self.fb.ins().band(raw_ptr, mask32);
        let abs_off = if extra_off == 0 {
            base_off
        } else {
            self.fb.ins().iadd_imm_u(base_off, extra_off as i64)
        };
        let end_off = if access_len == 0 {
            abs_off
        } else {
            self.fb.ins().iadd_imm_u(abs_off, access_len as i64)
        };

        let sl_raw = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, stack_len) as i32,
        );
        let sl = self.cast_u64(sl_raw);
        let sp = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, stack_ptr) as i32,
        );
        let oob = self.fb.ins().icmp(IntCC::UnsignedGreaterThan, end_off, sl);
        let bad = self.fb.ins().bor(bad_reg, oob);
        self.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);

        let off_ptr = self.cast_ptr_int(abs_off);
        let addr = self.fb.ins().iadd(sp, off_ptr);
        (addr, abs_off)
    }

    /// 校验字符串句柄 `h < ctx.strings_len`（闭环 M-02）。
    fn emit_check_str_handle(&mut self, h: Value, pc: usize) {
        let slen_raw = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, strings_len) as i32,
        );
        let slen = self.cast_u64(slen_raw);
        let bad = self.fb.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, h, slen);
        self.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);
    }

    /// 内联清零 `<= 64B`（显式展开 `store 0`，0 外部 `memset` 符号）；`> 64B` 走 `rt.zero_stack_range`。
    fn emit_zero_stack_checked(&mut self, raw_ptr: Value, size: usize, pc: usize) {
        if size == 0 {
            let _ = self.emit_checked_write_addr(raw_ptr, 0, 0, pc);
            return;
        }
        let (addr, abs_off) = self.emit_checked_write_addr(raw_ptr, 0, size as u64, pc);
        if size <= 64 {
            self.emit_inline_zero_at(addr, size);
        } else {
            let fn_ptr = self.load_rt_fn(offset_of!(JitRtTable, zero_stack_range));
            let off_p = self.cast_ptr_int(abs_off);
            let len_p = self.fb.ins().iconst(self.ptr_ty, size as i64);
            let pc_v = self.fb.ins().iconst(types::I32, pc as i64);
            let call = self.fb.ins().call_indirect(
                self.sigs.zero_stack,
                fn_ptr,
                &[self.ctx_ptr, off_p, len_p, pc_v],
            );
            let code = self.fb.inst_results(call)[0];
            self.emit_check_leaf_rt_code(code, pc);
        }
    }

    fn emit_inline_zero_at(&mut self, addr: Value, size: usize) {
        let z64 = self.fb.ins().iconst(types::I64, 0);
        let z32 = self.fb.ins().iconst(types::I32, 0);
        let z16 = self.fb.ins().iconst(types::I16, 0);
        let z8 = self.fb.ins().iconst(types::I8, 0);
        let mut off = 0usize;
        while off + 8 <= size {
            self.fb.ins().store(self.mem_le, z64, addr, off as i32);
            off += 8;
        }
        if off + 4 <= size {
            self.fb.ins().store(self.mem_le, z32, addr, off as i32);
            off += 4;
        }
        if off + 2 <= size {
            self.fb.ins().store(self.mem_le, z16, addr, off as i32);
            off += 2;
        }
        if off < size {
            self.fb.ins().store(self.mem_le, z8, addr, off as i32);
        }
    }

    /// 重叠安全字节拷贝：`<= 64B` 采用两阶段先全读入 SSA 再全写出（满足 `memmove` 且 0 外部 `memcpy` 符号）；`> 64B` 走 `rt.copy_bytes`。
    fn emit_copy_bytes_checked(
        &mut self,
        dst_ptr: Value,
        dst_extra_off: u64,
        src_ptr: Value,
        src_extra_off: u64,
        size: usize,
        pc: usize,
    ) {
        if size == 0 {
            return;
        }
        if size <= 64 {
            let src_addr = self.emit_checked_read_addr(src_ptr, src_extra_off, size as u64, pc);
            let (dst_addr, _) =
                self.emit_checked_write_addr(dst_ptr, dst_extra_off, size as u64, pc);
            // 阶段 1：先将全部源块读入 SSA 寄存器，天然保证同区重叠拷贝等价于 memmove（闭环 C-04）
            let mut vals: Vec<(i32, Value)> = Vec::with_capacity(12);
            let mut off = 0usize;
            while off + 8 <= size {
                let v = self
                    .fb
                    .ins()
                    .load(types::I64, self.mem_le, src_addr, off as i32);
                vals.push((off as i32, v));
                off += 8;
            }
            if off + 4 <= size {
                let v = self
                    .fb
                    .ins()
                    .load(types::I32, self.mem_le, src_addr, off as i32);
                vals.push((off as i32, v));
                off += 4;
            }
            if off + 2 <= size {
                let v = self
                    .fb
                    .ins()
                    .load(types::I16, self.mem_le, src_addr, off as i32);
                vals.push((off as i32, v));
                off += 2;
            }
            if off < size {
                let v = self
                    .fb
                    .ins()
                    .load(types::I8, self.mem_le, src_addr, off as i32);
                vals.push((off as i32, v));
            }
            // 阶段 2：全部写出到目标地址
            for (o, v) in vals {
                self.fb.ins().store(self.mem_le, v, dst_addr, o);
            }
        } else {
            let adj_dst = if dst_extra_off == 0 {
                dst_ptr
            } else {
                self.emit_ptr_add_off(dst_ptr, dst_extra_off, pc)
            };
            let adj_src = if src_extra_off == 0 {
                src_ptr
            } else {
                self.emit_ptr_add_off(src_ptr, src_extra_off, pc)
            };
            let fn_ptr = self.load_rt_fn(offset_of!(JitRtTable, copy_bytes));
            let len_p = self.fb.ins().iconst(self.ptr_ty, size as i64);
            let pc_v = self.fb.ins().iconst(types::I32, pc as i64);
            let call = self.fb.ins().call_indirect(
                self.sigs.copy_bytes,
                fn_ptr,
                &[self.ctx_ptr, adj_dst, adj_src, len_p, pc_v],
            );
            let code = self.fb.inst_results(call)[0];
            self.emit_check_leaf_rt_code(code, pc);
        }
    }

    /// 对带区标签指针增加常量偏移并校验低 32 位偏移不溢出且区域位合法（`<= 1`）。
    fn emit_ptr_add_off(&mut self, raw_ptr: Value, extra: u64, pc: usize) -> Value {
        let region = self.fb.ins().ushr_imm_u(raw_ptr, 62);
        let bad_reg = self.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, region, 1);
        self.emit_leaf_trap_if(bad_reg, TRAP_UNREACHABLE, pc);
        let mask32 = self.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
        let off = self.fb.ins().band(raw_ptr, mask32);
        let new_off = self.fb.ins().iadd_imm_u(off, extra as i64);
        let ovf = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, new_off, 0xFFFF_FFFFi64);
        self.emit_leaf_trap_if(ovf, TRAP_UNREACHABLE, pc);
        let reg_shifted = self.fb.ins().ishl_imm_u(region, 62);
        self.fb.ins().bor(reg_shifted, new_off)
    }

    /// 通用内联叶值读取（覆盖全部 11 种叶类型，严格执行 `Bool <= 1`、`Str < strings_len`、符号/零扩展与 `I128` 双槽）。
    fn emit_load_leaf_into(
        &mut self,
        raw_ptr: Value,
        extra_off: u64,
        kind: &LayoutKind,
        dst: u16,
        pc: usize,
    ) -> Result<(), JitCompileError> {
        match kind {
            LayoutKind::Unit => {
                let _ = self.emit_checked_read_addr(raw_ptr, extra_off, 0, pc);
                let z = self.fb.ins().iconst(types::I64, 0);
                self.fb.def_var(self.reg_vars[dst as usize], z);
            }
            LayoutKind::Bool => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 1, pc);
                let b = self.fb.ins().load(types::I8, self.mem_le, addr, 0);
                let bad = self.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, b, 1);
                self.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);
                let v = self.fb.ins().uextend(types::I64, b);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::I8) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 1, pc);
                let x = self.fb.ins().load(types::I8, self.mem_le, addr, 0);
                let v = self.fb.ins().sextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::I16) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 2, pc);
                let x = self.fb.ins().load(types::I16, self.mem_le, addr, 0);
                let v = self.fb.ins().sextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::I32) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 4, pc);
                let x = self.fb.ins().load(types::I32, self.mem_le, addr, 0);
                let v = self.fb.ins().sextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::U8) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 1, pc);
                let x = self.fb.ins().load(types::I8, self.mem_le, addr, 0);
                let v = self.fb.ins().uextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::U16) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 2, pc);
                let x = self.fb.ins().load(types::I16, self.mem_le, addr, 0);
                let v = self.fb.ins().uextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::U32) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 4, pc);
                let x = self.fb.ins().load(types::I32, self.mem_le, addr, 0);
                let v = self.fb.ins().uextend(types::I64, x);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps
            | LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 8, pc);
                let v = self.fb.ins().load(types::I64, self.mem_le, addr, 0);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
            LayoutKind::Str => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 8, pc);
                let h = self.fb.ins().load(types::I64, self.mem_le, addr, 0);
                self.emit_check_str_handle(h, pc);
                self.fb.def_var(self.reg_vars[dst as usize], h);
            }
            LayoutKind::Int(IntWidth::I128) => {
                let addr = self.emit_checked_read_addr(raw_ptr, extra_off, 16, pc);
                let lo = self.fb.ins().load(types::I64, self.mem_le, addr, 0);
                let hi = self.fb.ins().load(types::I64, self.mem_le, addr, 8);
                self.fb.def_var(self.reg_vars[dst as usize], lo);
                self.fb.def_var(self.reg_vars[(dst + 1) as usize], hi);
            }
            _ => {
                return Err(JitCompileError::Ineligible(format!(
                    "non-leaf kind in load_leaf_into at pc={pc}"
                )));
            }
        }
        Ok(())
    }

    /// 通用内联叶值写入（严锁 `REGION_STACK`、`Bool` 规范化为 `0|1`、`Str < strings_len`、`I128` 双槽）。
    fn emit_store_leaf_from(
        &mut self,
        raw_ptr: Value,
        extra_off: u64,
        kind: &LayoutKind,
        val_r: u16,
        pc: usize,
    ) -> Result<(), JitCompileError> {
        match kind {
            LayoutKind::Unit => {
                let _ = self.emit_checked_write_addr(raw_ptr, extra_off, 0, pc);
            }
            LayoutKind::Bool => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 1, pc);
                let v = self.fb.use_var(self.reg_vars[val_r as usize]);
                let nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, v, 0);
                self.fb.ins().store(self.mem_le, nz, addr, 0);
            }
            LayoutKind::Int(IntWidth::I8 | IntWidth::U8) => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 1, pc);
                let v = self.fb.use_var(self.reg_vars[val_r as usize]);
                let b = self.fb.ins().ireduce(types::I8, v);
                self.fb.ins().store(self.mem_le, b, addr, 0);
            }
            LayoutKind::Int(IntWidth::I16 | IntWidth::U16) => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 2, pc);
                let v = self.fb.use_var(self.reg_vars[val_r as usize]);
                let w = self.fb.ins().ireduce(types::I16, v);
                self.fb.ins().store(self.mem_le, w, addr, 0);
            }
            LayoutKind::Int(IntWidth::I32 | IntWidth::U32) => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 4, pc);
                let v = self.fb.use_var(self.reg_vars[val_r as usize]);
                let d = self.fb.ins().ireduce(types::I32, v);
                self.fb.ins().store(self.mem_le, d, addr, 0);
            }
            LayoutKind::Int(IntWidth::I64 | IntWidth::U64)
            | LayoutKind::Fixed { .. }
            | LayoutKind::Bps
            | LayoutKind::HotStrBuf
            | LayoutKind::HotList { .. }
            | LayoutKind::HotMap { .. }
            | LayoutKind::HotSet { .. }
            | LayoutKind::HotJson => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 8, pc);
                let v = self.fb.use_var(self.reg_vars[val_r as usize]);
                self.fb.ins().store(self.mem_le, v, addr, 0);
            }
            LayoutKind::Str => {
                let h = self.fb.use_var(self.reg_vars[val_r as usize]);
                self.emit_check_str_handle(h, pc);
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 8, pc);
                self.fb.ins().store(self.mem_le, h, addr, 0);
            }
            LayoutKind::Int(IntWidth::I128) => {
                let (addr, _) = self.emit_checked_write_addr(raw_ptr, extra_off, 16, pc);
                let lo = self.fb.use_var(self.reg_vars[val_r as usize]);
                let hi = self.fb.use_var(self.reg_vars[(val_r + 1) as usize]);
                self.fb.ins().store(self.mem_le, lo, addr, 0);
                self.fb.ins().store(self.mem_le, hi, addr, 8);
            }
            _ => {
                return Err(JitCompileError::Ineligible(format!(
                    "non-leaf kind in store_leaf_from at pc={pc}"
                )));
            }
        }
        Ok(())
    }

    /// 内联读取并校验和类型当前变体标签（`tag < variant_count`）；
    /// 对 0 变体空枚举直接跳转 `leaf_trap_blk` 并返回 `None`（绝不创建孤立 `dead` 块，闭环 Major-02）。
    fn emit_read_sum_tag(
        &mut self,
        raw_ptr: Value,
        tag_bytes: u8,
        variant_count: usize,
        pc: usize,
    ) -> Option<Value> {
        if tag_bytes == 0 || variant_count == 0 {
            let tc = self.fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
            let tp = self.fb.ins().iconst(types::I32, pc as i64);
            self.fb
                .ins()
                .jump(self.leaf_trap_blk, &[tc.into(), tp.into()]);
            return None;
        }
        let addr = self.emit_checked_read_addr(raw_ptr, 0, tag_bytes as u64, pc);
        let tag = if tag_bytes == 1 {
            let b = self.fb.ins().load(types::I8, self.mem_le, addr, 0);
            self.fb.ins().uextend(types::I64, b)
        } else {
            let w = self.fb.ins().load(types::I16, self.mem_le, addr, 0);
            self.fb.ins().uextend(types::I64, w)
        };
        let bad = self.fb.ins().icmp_imm_u(
            IntCC::UnsignedGreaterThanOrEqual,
            tag,
            variant_count as i64,
        );
        self.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);
        Some(tag)
    }

    /// 100% 内联零 `div`、零 FFI 的 128 位定点乘除：精确计算 `((va as i128) * (vb as i128)) / (2^shift2 * odd_d)`，
    /// 向零截断，超出 `i64::MIN..=i64::MAX` 立即触发 `TRAP_FIXED_OVERFLOW`。
    /// 当移位后高 64 位 `x_hi == 0` 时走单次魔数 64 位无符号除法快路径（绝对无溢出），高位非零时落冷块 128 位归约。
    #[allow(clippy::too_many_arguments)]
    fn emit_mul_div_pow10_val(
        &mut self,
        va: Value,
        vb: Value,
        pc: usize,
        shift2: i64,
        max_p_hi: i64,
        odd_d: u64,
        all_cold: bool,
    ) -> Value {
        const TWO64: u128 = 1u128 << 64;
        let k_q = (TWO64 / (odd_d as u128)) as u64;
        let k_r = (TWO64 % (odd_d as u128)) as u64;

        // 无分支绝对值与结果符号位（兼容 i64::MIN -> 1u64 << 63）
        let mask_a = self.fb.ins().sshr_imm_u(va, 63);
        let mask_b = self.fb.ins().sshr_imm_u(vb, 63);
        let xor_a = self.fb.ins().bxor(va, mask_a);
        let xor_b = self.fb.ins().bxor(vb, mask_b);
        let ua = self.fb.ins().isub(xor_a, mask_a);
        let ub = self.fb.ins().isub(xor_b, mask_b);
        let res_neg = self.fb.ins().icmp(IntCC::NotEqual, mask_a, mask_b);

        // 无符号 128 位全精度乘积 (p_lo, p_hi)
        let p_lo = self.fb.ins().imul(ua, ub);
        let p_hi = self.fb.ins().umulhi(ua, ub);

        // 右移 shift2 位精确消去 2^shift2 因子
        let lo_shr = self.fb.ins().ushr_imm_u(p_lo, shift2);
        let hi_shl = self.fb.ins().ishl_imm_u(p_hi, 64 - shift2);
        let x_lo = self.fb.ins().bor(lo_shr, hi_shl);
        let x_hi = self.fb.ins().ushr_imm_u(p_hi, shift2);

        let is_wide = self.fb.ins().icmp_imm_u(IntCC::NotEqual, x_hi, 0);
        let fast_blk = self.fb.create_block();
        let wide_blk = self.fb.create_block();
        let merge_blk = self.fb.create_block();
        if all_cold {
            self.fb.set_cold_block(fast_blk);
            self.fb.set_cold_block(merge_blk);
        }
        self.fb.set_cold_block(wide_blk);
        self.fb.append_block_param(merge_blk, types::I64);
        self.fb.ins().brif(is_wide, wide_blk, &[], fast_blk, &[]);
        self.fb.seal_block(fast_blk);
        self.fb.seal_block(wide_blk);

        self.fb.switch_to_block(fast_blk);
        // x_hi == 0 时 x_lo <= u64::MAX 且 odd_d >= 625，商必然 < 2^55 << i64::MAX，无需边界陷阱
        let q_fast = self.emit_udiv_urem_const_pos(x_lo, odd_d, true);
        self.fb.ins().jump(merge_blk, &[q_fast.into()]);

        self.fb.switch_to_block(wide_blk);
        // 快速上界截断：若 p_hi > max_p_hi，商必超过 2^63，直接陷阱
        let hi_ovf = self
            .fb
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, p_hi, max_p_hi);
        self.emit_leaf_trap_if(hi_ovf, TRAP_FIXED_OVERFLOW, pc);

        // 按 2^64 = k_q * odd_d + k_r 将 128 位归约为 64 位单次魔数无符号除法（零 div 指令）
        let kr_c = self.fb.ins().iconst(types::I64, k_r as i64);
        let rem_add = self.fb.ins().imul(x_hi, kr_c);
        let s0 = self.fb.ins().iadd(x_lo, rem_add);
        let carry = self.fb.ins().icmp(IntCC::UnsignedLessThan, s0, x_lo);
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        let carry_u64 = self.fb.ins().uextend(types::I64, carry);
        let extra_rem = self.fb.ins().select(carry, kr_c, zero64);
        let rem_final = self.fb.ins().iadd(s0, extra_rem);

        let q_rem = self.emit_udiv_urem_const_pos(rem_final, odd_d, true);

        let kq_c = self.fb.ins().iconst(types::I64, k_q as i64);
        let x_hi_adj = self.fb.ins().iadd(x_hi, carry_u64);
        let q_hi = self.fb.ins().imul(x_hi_adj, kq_c);
        let q_wide = self.fb.ins().iadd(q_hi, q_rem);

        // 精确有符号 i64 边界核验：正上限 i64::MAX，负上限 2^63 (0x8000_0000_0000_0000)
        let max_pos = self.fb.ins().iconst(types::I64, i64::MAX);
        let max_neg = self.fb.ins().iconst(types::I64, i64::MIN);
        let lim = self.fb.ins().select(res_neg, max_neg, max_pos);
        let mag_ovf = self.fb.ins().icmp(IntCC::UnsignedGreaterThan, q_wide, lim);
        self.emit_leaf_trap_if(mag_ovf, TRAP_FIXED_OVERFLOW, pc);
        self.fb.ins().jump(merge_blk, &[q_wide.into()]);

        self.fb.switch_to_block(merge_blk);
        self.fb.seal_block(merge_blk);
        let q_u64 = self.fb.block_params(merge_blk)[0];
        let neg_q = self.fb.ins().ineg(q_u64);
        self.fb.ins().select(res_neg, neg_q, q_u64)
    }

    /// 100% 内联无 `div` 定点基点乘法 `MulFixedBps`（`10_000 = 2^4 * 625`）：
    /// 若右操作数为 `10_000` 的正约数常量（如 1/2/4/5/10/20/25/50/100 bps），代数精确约简为单次无溢出常量除法；
    /// 否则 64 位乘积未溢出走直接魔数除以 `10_000` 快路径，溢出时落冷块 128 位全精度路径。
    fn emit_mul_fixed_bps(&mut self, dst: u16, a: u16, b: u16, pc: usize) {
        let va = self.fb.use_var(self.reg_vars[a as usize]);
        let a_nonneg = self.nonneg_i64.get(a as usize).copied().unwrap_or(false);
        if let Some(cb) = self.const_i64.get(b as usize).copied().flatten() {
            if cb == 0 {
                let z = self.fb.ins().iconst(types::I64, 0);
                self.fb.def_var(self.reg_vars[dst as usize], z);
                return;
            }
            if cb > 0 && 10_000 % cb == 0 {
                let k = 10_000 / cb;
                let res = if a_nonneg {
                    self.emit_nonneg_sdiv_srem_const_pos(va, k, true)
                } else {
                    self.emit_sdiv_srem_const_pos(va, k, true)
                };
                self.fb.def_var(self.reg_vars[dst as usize], res);
                return;
            }
        }
        let vb = self.fb.use_var(self.reg_vars[b as usize]);
        let (prod, ovf) = self.fb.ins().smul_overflow(va, vb);
        let fast_blk = self.fb.create_block();
        let slow_blk = self.fb.create_block();
        let merge_blk = self.fb.create_block();
        self.fb.set_cold_block(slow_blk);
        self.fb.append_block_param(merge_blk, types::I64);
        self.fb.ins().brif(ovf, slow_blk, &[], fast_blk, &[]);
        self.fb.seal_block(fast_blk);
        self.fb.seal_block(slow_blk);

        self.fb.switch_to_block(fast_blk);
        let b_nonneg = self.nonneg_i64.get(b as usize).copied().unwrap_or(false);
        let fast_q = if a_nonneg && b_nonneg {
            self.emit_nonneg_sdiv_srem_const_pos(prod, 10_000, true)
        } else {
            self.emit_sdiv_srem_const_pos(prod, 10_000, true)
        };
        self.fb.ins().jump(merge_blk, &[fast_q.into()]);

        self.fb.switch_to_block(slow_blk);
        let slow_q = self.emit_mul_div_pow10_val(va, vb, pc, 4, 5_000, 625, true);
        self.fb.ins().jump(merge_blk, &[slow_q.into()]);

        self.fb.switch_to_block(merge_blk);
        self.fb.seal_block(merge_blk);
        let res = self.fb.block_params(merge_blk)[0];
        self.fb.def_var(self.reg_vars[dst as usize], res);
    }

    /// 100% 内联无 `div` 128 位定点成交额乘法 `MulPriceQty`（`100_000_000 = 2^8 * 390_625`）：
    /// 非负且移位高位为 0（覆盖全部 `0 <= a * b < 256 * 2^64` 常规成交额）走零溢出极速路径，
    /// 负值或超大乘积落全冷块完整有符号 128 位全精度路径。
    fn emit_mul_price_qty(&mut self, dst: u16, a: u16, b: u16, pc: usize) {
        let va = self.fb.use_var(self.reg_vars[a as usize]);
        let vb = self.fb.use_var(self.reg_vars[b as usize]);
        let both_nonneg = self.nonneg_i64.get(a as usize).copied().unwrap_or(false)
            && self.nonneg_i64.get(b as usize).copied().unwrap_or(false);
        let slow_blk = self.fb.create_block();
        let merge_blk = self.fb.create_block();
        self.fb.set_cold_block(slow_blk);
        self.fb.append_block_param(merge_blk, types::I64);

        if !both_nonneg {
            let either_neg = self.fb.ins().bor(va, vb);
            let is_neg = self
                .fb
                .ins()
                .icmp_imm_s(IntCC::SignedLessThan, either_neg, 0);
            let pos_blk = self.fb.create_block();
            self.fb.ins().brif(is_neg, slow_blk, &[], pos_blk, &[]);
            self.fb.seal_block(pos_blk);
            self.fb.switch_to_block(pos_blk);
        }

        let p_lo = self.fb.ins().imul(va, vb);
        let p_hi = self.fb.ins().umulhi(va, vb);
        let lo_shr = self.fb.ins().ushr_imm_u(p_lo, 8);
        let hi_shl = self.fb.ins().ishl_imm_u(p_hi, 56);
        let x_lo = self.fb.ins().bor(lo_shr, hi_shl);
        let x_hi = self.fb.ins().ushr_imm_u(p_hi, 8);
        let is_wide = self.fb.ins().icmp_imm_u(IntCC::NotEqual, x_hi, 0);
        let fast_div_blk = self.fb.create_block();
        self.fb.ins().brif(is_wide, slow_blk, &[], fast_div_blk, &[]);
        self.fb.seal_block(fast_div_blk);
        self.fb.seal_block(slow_blk);

        self.fb.switch_to_block(fast_div_blk);
        let q_fast = self.emit_udiv_urem_const_pos(x_lo, 390_625, true);
        self.fb.ins().jump(merge_blk, &[q_fast.into()]);

        self.fb.switch_to_block(slow_blk);
        let q_slow = self.emit_mul_div_pow10_val(va, vb, pc, 8, 50_000_000, 390_625, true);
        self.fb.ins().jump(merge_blk, &[q_slow.into()]);

        self.fb.switch_to_block(merge_blk);
        self.fb.seal_block(merge_blk);
        let res = self.fb.block_params(merge_blk)[0];
        self.fb.def_var(self.reg_vars[dst as usize], res);
    }

    /// 已证非负被除数 `0 <= va <= i64::MAX` 与常量正除数 `d >= 1` 的两指令强降级除法/取模（零 `add_n`、零符号修正）。
    fn emit_nonneg_sdiv_srem_const_pos(&mut self, va: Value, d: i64, is_div: bool) -> Value {
        debug_assert!(d >= 1);
        if d == 1 {
            return if is_div {
                va
            } else {
                self.fb.ins().iconst(types::I64, 0)
            };
        }
        if (d as u64).is_power_of_two() {
            return if is_div {
                self.fb.ins().ushr_imm_u(va, d.trailing_zeros() as i64)
            } else {
                let mask = self.fb.ins().iconst(types::I64, d - 1);
                self.fb.ins().band(va, mask)
            };
        }
        let (magic, shift) = compute_magic_nonneg_i64(d);
        let m_val = self.fb.ins().iconst(types::I64, magic as i64);
        let mut q = self.fb.ins().umulhi(va, m_val);
        if shift > 0 {
            q = self.fb.ins().ushr_imm_u(q, shift as i64);
        }
        if is_div {
            q
        } else {
            let d_val = self.fb.ins().iconst(types::I64, d);
            let prod = self.fb.ins().imul(q, d_val);
            self.fb.ins().isub(va, prod)
        }
    }

    /// 常量正除数 `d >= 1` 的有符号 64 位强降级除法/取模（零硬件 `idiv`、零除零与溢出分支）。
    fn emit_sdiv_srem_const_pos(&mut self, va: Value, d: i64, is_div: bool) -> Value {
        debug_assert!(d >= 1);
        if d == 1 {
            return if is_div {
                va
            } else {
                self.fb.ins().iconst(types::I64, 0)
            };
        }
        if (d as u64).is_power_of_two() {
            let k = d.trailing_zeros() as i64;
            let sign = self.fb.ins().sshr_imm_u(va, 63);
            let bias = self.fb.ins().ushr_imm_u(sign, 64 - k);
            let biased = self.fb.ins().iadd(va, bias);
            let q = self.fb.ins().sshr_imm_u(biased, k);
            if is_div {
                return q;
            }
            let mul_q = self.fb.ins().ishl_imm_u(q, k);
            return self.fb.ins().isub(va, mul_q);
        }
        let (magic, shift, add_n) = compute_magic_sdiv_i64(d);
        let m_val = self.fb.ins().iconst(types::I64, magic);
        let mut q = self.fb.ins().smulhi(va, m_val);
        if add_n {
            q = self.fb.ins().iadd(q, va);
        }
        if shift > 0 {
            q = self.fb.ins().sshr_imm_u(q, shift as i64);
        }
        let sign_fix = self.fb.ins().ushr_imm_u(q, 63);
        let q_exact = self.fb.ins().iadd(q, sign_fix);
        if is_div {
            q_exact
        } else {
            let d_val = self.fb.ins().iconst(types::I64, d);
            let prod = self.fb.ins().imul(q_exact, d_val);
            self.fb.ins().isub(va, prod)
        }
    }

    /// 常量正除数 `d >= 1` 的无符号 64 位强降级除法/取模（零硬件 `div`）。
    fn emit_udiv_urem_const_pos(&mut self, va: Value, d: u64, is_div: bool) -> Value {
        debug_assert!(d >= 1);
        if d == 1 {
            return if is_div {
                va
            } else {
                self.fb.ins().iconst(types::I64, 0)
            };
        }
        if d.is_power_of_two() {
            let k = d.trailing_zeros() as i64;
            return if is_div {
                self.fb.ins().ushr_imm_u(va, k)
            } else {
                let mask = self.fb.ins().iconst(types::I64, (d - 1) as i64);
                self.fb.ins().band(va, mask)
            };
        }
        let (magic, shift, add_ind) = compute_magic_udiv_u64(d);
        let m_val = self.fb.ins().iconst(types::I64, magic as i64);
        let mut q = self.fb.ins().umulhi(va, m_val);
        if add_ind {
            let diff = self.fb.ins().isub(va, q);
            let half = self.fb.ins().ushr_imm_u(diff, 1);
            let t = self.fb.ins().iadd(half, q);
            q = if shift > 1 {
                self.fb.ins().ushr_imm_u(t, (shift - 1) as i64)
            } else {
                t
            };
        } else if shift > 0 {
            q = self.fb.ins().ushr_imm_u(q, shift as i64);
        }
        if is_div {
            q
        } else {
            let d_val = self.fb.ins().iconst(types::I64, d as i64);
            let prod = self.fb.ins().imul(q, d_val);
            self.fb.ins().isub(va, prod)
        }
    }

    /// 发出单条同步 `Call (0xA0)`：优先命中 `ctx.fn_table[callee_id]` 间接直调，空槽回退 `rt.call_fallback`。
    fn emit_call(&mut self, dst: u16, arg_base: u16, callee_id: u32, pc: usize) -> Result<(), JitCompileError> {
        let callee = self
            .m
            .functions
            .get(callee_id as usize)
            .ok_or_else(|| JitCompileError::Ineligible(format!("bad Call F{callee_id} at pc={pc}")))?;
        let pslots = callee.param_reg_slots as usize;
        let ret_ty = callee.ret_reg_ty;
        if pslots > MAX_JIT_CALL_ARGS {
            return Err(JitCompileError::Ineligible(format!(
                "Call F{callee_id} pslots={pslots} > {MAX_JIT_CALL_ARGS}"
            )));
        }

        // 将实参拷贝至函数共享 args_slot（0 堆分配）
        let args_addr = if pslots > 0 {
            let slot = self.scratch_args_slot.ok_or_else(|| {
                JitCompileError::Backend("missing scratch_args_slot for Call".to_string())
            })?;
            let addr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
            for k in 0..pslots {
                let v = self.fb.use_var(self.reg_vars[arg_base as usize + k]);
                self.fb.ins().store(self.mem_trusted, v, addr, (k * 8) as i32);
            }
            addr
        } else {
            self.fb.ins().iconst(self.ptr_ty, 0)
        };
        let ret_addr = self.fb.ins().stack_addr(self.ptr_ty, self.scratch_out_slot, 0);

        let fn_tbl = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, fn_table_ptr) as i32,
        );
        let ptr_bytes = if self.ptr_ty == types::I64 { 8i64 } else { 4i64 };
        let fp = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            fn_tbl,
            (callee_id as i64 * ptr_bytes) as i32,
        );
        let has_jit = self.fb.ins().icmp_imm_u(IntCC::NotEqual, fp, 0);

        let direct_blk = self.fb.create_block();
        let fallback_blk = self.fb.create_block();
        let merge_blk = self.fb.create_block();
        self.fb.append_block_param(merge_blk, types::I32);

        self.fb.ins().brif(has_jit, direct_blk, &[], fallback_blk, &[]);

        // 快路径：直接间接调用 Tier-1 原生函数指针
        self.fb.switch_to_block(direct_blk);
        let direct_call = self.fb.ins().call_indirect(
            self.sigs.sync_entry,
            fp,
            &[self.ctx_ptr, args_addr, ret_addr],
        );
        let direct_code = self.fb.inst_results(direct_call)[0];
        self.fb.ins().jump(merge_blk, &[direct_code.into()]);

        // 慢路径：经 rt.call_fallback 跑 Tier-0（并在 Tiered 下按需懒升级安装指针）
        self.fb.switch_to_block(fallback_blk);
        let fb_fn = self.load_rt_fn(offset_of!(JitRtTable, call_fallback));
        let cid_v = self.fb.ins().iconst(types::I32, callee_id as i64);
        let ps_v = self.fb.ins().iconst(types::I32, pslots as i64);
        let pc_v = self.fb.ins().iconst(types::I32, pc as i64);
        let fb_call = self.fb.ins().call_indirect(
            self.sigs.call_fallback,
            fb_fn,
            &[self.ctx_ptr, cid_v, args_addr, ps_v, ret_addr, pc_v],
        );
        let fb_code = self.fb.inst_results(fb_call)[0];
        self.fb.ins().jump(merge_blk, &[fb_code.into()]);

        self.fb.switch_to_block(merge_blk);
        let code = self.fb.block_params(merge_blk)[0];
        self.emit_check_prop_code(code, pc);

        match ret_ty {
            RegTy::Void => {}
            RegTy::I128Lo => {
                let lo = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 0);
                let hi = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 8);
                self.fb.def_var(self.reg_vars[dst as usize], lo);
                self.fb.def_var(self.reg_vars[(dst + 1) as usize], hi);
            }
            _ => {
                let v = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 0);
                self.fb.def_var(self.reg_vars[dst as usize], v);
            }
        }
        Ok(())
    }

    /// 发出单条同步 `EffectCall (0xA1)`（经 `rt.effect_call` 支持 `with` 处理器重入与外部宿主）。
    fn emit_effect_call(&mut self, dst: u16, arg_base: u16, site_id: u32, pc: usize) -> Result<(), JitCompileError> {
        let cs = self
            .m
            .effect_call_sites
            .get(site_id as usize)
            .ok_or_else(|| JitCompileError::Ineligible(format!("bad EffectCall site {site_id}")))?;
        let meth = self
            .m
            .effects
            .get(cs.eff_id as usize)
            .and_then(|e| e.methods.get(cs.method_idx as usize))
            .ok_or_else(|| JitCompileError::Ineligible(format!("bad EffectCall method at pc={pc}")))?;
        let pslots = meth.param_reg_tys.len();
        let ret_ty = meth.ret_reg_ty;
        let has_sret = meth.has_sret;
        if pslots > MAX_JIT_CALL_ARGS {
            return Err(JitCompileError::Ineligible(format!(
                "EffectCall pslots={pslots} > {MAX_JIT_CALL_ARGS}"
            )));
        }

        let args_addr = if pslots > 0 {
            let slot = self.scratch_args_slot.ok_or_else(|| {
                JitCompileError::Backend("missing scratch_args_slot for EffectCall".to_string())
            })?;
            let addr = self.fb.ins().stack_addr(self.ptr_ty, slot, 0);
            for k in 0..pslots {
                let v = self.fb.use_var(self.reg_vars[arg_base as usize + k]);
                self.fb.ins().store(self.mem_trusted, v, addr, (k * 8) as i32);
            }
            addr
        } else {
            self.fb.ins().iconst(self.ptr_ty, 0)
        };
        let ret_addr = self.fb.ins().stack_addr(self.ptr_ty, self.scratch_out_slot, 0);
        let fn_ptr = self.load_rt_fn(offset_of!(JitRtTable, effect_call));
        let sid_v = self.fb.ins().iconst(types::I32, site_id as i64);
        let ps_v = self.fb.ins().iconst(types::I32, pslots as i64);
        let pc_v = self.fb.ins().iconst(types::I32, pc as i64);
        let call = self.fb.ins().call_indirect(
            self.sigs.effect_call,
            fn_ptr,
            &[self.ctx_ptr, sid_v, args_addr, ps_v, ret_addr, pc_v],
        );
        let code = self.fb.inst_results(call)[0];
        self.emit_check_prop_code(code, pc);

        if !has_sret {
            match ret_ty {
                RegTy::Void => {}
                RegTy::I128Lo => {
                    let lo = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 0);
                    let hi = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 8);
                    self.fb.def_var(self.reg_vars[dst as usize], lo);
                    self.fb.def_var(self.reg_vars[(dst + 1) as usize], hi);
                }
                _ => {
                    let v = self.fb.ins().load(types::I64, self.mem_trusted, ret_addr, 0);
                    self.fb.def_var(self.reg_vars[dst as usize], v);
                }
            }
        }
        Ok(())
    }

    /// 发出单条协程挂起点（`AwaitEffect` / `AwaitCall`）：
    /// 仅回写 `pc` 之前未结步数（不重复扣费）、回写全量寄存器至 `reg_stack`、置 `suspend_pc` 并返回 `EXEC_SUSPEND_AWAIT`。
    fn emit_coro_suspend_at(&mut self, pc: usize, unaccounted_before_pc: i64) -> Result<(), JitCompileError> {
        if !self.is_coro {
            return Err(JitCompileError::Ineligible(format!(
                "Await* in sync function at pc={pc}"
            )));
        }
        self.add_since(unaccounted_before_pc);
        let cur_since = self.fb.use_var(self.v_since);
        self.fb.ins().store(
            self.mem_trusted,
            cur_since,
            self.ctx_ptr,
            offset_of!(JitVmCtx, coro_since_safepoint) as i32,
        );
        let reg_base = self
            .coro_reg_base
            .ok_or_else(|| JitCompileError::Backend("missing coro_reg_base".to_string()))?;
        let reg_ptr = self.fb.ins().load(
            self.ptr_ty,
            self.mem_trusted,
            self.ctx_ptr,
            offset_of!(JitVmCtx, reg_ptr) as i32,
        );
        let byte_base = self.fb.ins().ishl_imm_u(reg_base, 3);
        let frame_regs_ptr = self.fb.ins().iadd(reg_ptr, byte_base);
        for r in 0..self.reg_vars.len() {
            let v = self.fb.use_var(self.reg_vars[r]);
            self.fb
                .ins()
                .store(self.mem_trusted, v, frame_regs_ptr, (r * 8) as i32);
        }
        let spc = self.fb.ins().iconst(types::I32, pc as i64);
        self.fb.ins().store(
            self.mem_trusted,
            spc,
            self.ctx_ptr,
            offset_of!(JitVmCtx, suspend_pc) as i32,
        );
        let code = self.fb.ins().iconst(types::I32, EXEC_SUSPEND_AWAIT as i64);
        self.fb.ins().return_(&[code]);
        Ok(())
    }
}

/// 泛型共用全量 132 指令 `.jbc -> Cranelift IR` 降级器（`JITModule` 与 `ObjectModule` 100% 共享）。
pub fn lower_jbc_fn_to_cranelift<M: Module>(
    cl_module: &mut M,
    cl_func: &mut cranelift_codegen::ir::Function,
    fb_ctx: &mut FunctionBuilderContext,
    m: &JbcModule,
    fn_id: usize,
    is_coro_mode: bool,
) -> Result<(), JitCompileError> {
    let func = m
        .functions
        .get(fn_id)
        .ok_or_else(|| JitCompileError::Ineligible(format!("invalid fn_id F{fn_id}")))?;
    let code = &func.code;
    if code.is_empty() {
        return Err(JitCompileError::Ineligible(format!("F{fn_id} has empty code")));
    }
    let num_regs = func.reg_types.len();
    let pslots = func.param_reg_slots as usize;

    // 1. 扫描控制流基本块首领（leaders）、协程恢复点集合 R、最大调用参数槽与是否使用 PushHandler
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    let mut coro_resume_pcs: BTreeSet<usize> = BTreeSet::new();
    let mut max_call_args: usize = 0;
    let mut uses_push_handler = false;

    leaders.insert(0);
    if is_coro_mode {
        coro_resume_pcs.insert(0);
    }

    for (pc, &ins) in code.iter().enumerate() {
        let op = Opcode::from_u8((ins >> 56) as u8)
            .ok_or_else(|| JitCompileError::Ineligible(format!("invalid opcode at pc={pc}")))?;
        match op {
            Opcode::Jmp => {
                let (_, _, imm) = dec_ri(ins);
                let target = rel_target(pc, imm as i32)
                    .filter(|&t| t < code.len())
                    .ok_or_else(|| JitCompileError::Ineligible(format!("bad Jmp at pc={pc}")))?;
                leaders.insert(target);
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Opcode::BrIfTrue
            | Opcode::BrIfFalse
            | Opcode::JmpIfEqI64
            | Opcode::JmpIfNeI64
            | Opcode::JmpIfLtI64
            | Opcode::JmpIfLeI64
            | Opcode::JmpIfGtI64
            | Opcode::JmpIfGeI64
            | Opcode::JmpIfEqU64
            | Opcode::JmpIfNeU64
            | Opcode::JmpIfLtU64
            | Opcode::JmpIfLeU64
            | Opcode::JmpIfGtU64
            | Opcode::JmpIfGeU64
            | Opcode::LoopIncLtI64
            | Opcode::LoopIncLtU64 => {
                let (rel, _, _) = dec_br(ins);
                let target = rel_target(pc, rel)
                    .filter(|&t| t < code.len())
                    .ok_or_else(|| JitCompileError::Ineligible(format!("bad branch at pc={pc}")))?;
                leaders.insert(target);
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Opcode::JumpTable => {
                let (_, _, jt_idx) = dec_ri(ins);
                let jt = m.jump_tables.get(jt_idx as usize).ok_or_else(|| {
                    JitCompileError::Ineligible(format!("bad JumpTable idx {jt_idx} at pc={pc}"))
                })?;
                for &t in jt {
                    let tu = t as usize;
                    if tu >= code.len() {
                        return Err(JitCompileError::Ineligible(format!(
                            "JumpTable target {tu} oob at pc={pc}"
                        )));
                    }
                    leaders.insert(tu);
                }
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Opcode::Ret | Opcode::RetI128 | Opcode::RetVoid | Opcode::Trap => {
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Opcode::AwaitEffect | Opcode::AwaitCall => {
                if !is_coro_mode {
                    return Err(JitCompileError::Ineligible(format!(
                        "Await* in sync F{fn_id} at pc={pc}"
                    )));
                }
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                    coro_resume_pcs.insert(pc + 1);
                }
            }
            Opcode::Call => {
                let (_, _, callee_id) = dec_call(ins);
                let callee = m.functions.get(callee_id as usize).ok_or_else(|| {
                    JitCompileError::Ineligible(format!("bad Call F{callee_id} at pc={pc}"))
                })?;
                max_call_args = max_call_args.max(callee.param_reg_slots as usize);
            }
            Opcode::EffectCall => {
                let (_, _, site_id) = dec_call(ins);
                let cs = m.effect_call_sites.get(site_id as usize).ok_or_else(|| {
                    JitCompileError::Ineligible(format!("bad EffectCall site {site_id}"))
                })?;
                let meth = m
                    .effects
                    .get(cs.eff_id as usize)
                    .and_then(|e| e.methods.get(cs.method_idx as usize))
                    .ok_or_else(|| JitCompileError::Ineligible(format!("bad EffectCall at pc={pc}")))?;
                max_call_args = max_call_args.max(meth.param_reg_tys.len());
            }
            Opcode::PushHandler => {
                uses_push_handler = true;
                let (_, _, hid) = dec_call(ins);
                let h = m.effect_handlers.get(hid as usize).ok_or_else(|| {
                    JitCompileError::Ineligible(format!("bad PushHandler hid {hid}"))
                })?;
                max_call_args = max_call_args.max(h.capture_reg_tys.len());
            }
            _ => {}
        }
    }

    let uses_hot_handles = func_uses_hot_handles(m, func);
    let uses_hot_op = code.iter().any(|&ins| {
        matches!(
            Opcode::from_u8((ins >> 56) as u8),
            Some(
                Opcode::HotNew
                    | Opcode::HotClone
                    | Opcode::HotCloneAgg
                    | Opcode::HotLen
                    | Opcode::HotClear
                    | Opcode::HotStrBufOp
                    | Opcode::HotListOp
                    | Opcode::HotMapOp
                    | Opcode::HotSetOp
                    | Opcode::HotJsonOp
                    | Opcode::HotEq
                    | Opcode::HotGcSafepoint
            )
        )
    });
    let hot_handle_regs: Vec<usize> = func
        .reg_types
        .iter()
        .enumerate()
        .filter_map(|(i, rt)| matches!(rt, RegTy::HotHandle(_)).then_some(i))
        .collect();

    if max_call_args > MAX_JIT_CALL_ARGS {
        return Err(JitCompileError::Ineligible(format!(
            "F{fn_id}: max_call_args {max_call_args} > {MAX_JIT_CALL_ARGS}"
        )));
    }

    let leader_vec: Vec<usize> = leaders.into_iter().collect();
    let target_cfg = cl_module.target_config();
    let call_conv = cl_module.isa().default_call_conv();
    let ptr_ty = target_cfg.pointer_type();
    let mem_trusted = MemFlagsData::trusted();
    let mem_le = MemFlagsData::new().with_endianness(Endianness::Little);

    let mut fb = FunctionBuilder::new(cl_func, fb_ctx);
    fb.set_srcloc(SourceLoc::default());

    let sigs = RtSigRefs::import_all(&mut fb, call_conv, ptr_ty);
    let scratch_out_slot =
        fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 3));
    let scratch_4_slot =
        fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 32, 3));
    let effective_scratch_slots = if max_call_args > 0 || uses_hot_handles || uses_hot_op {
        max_call_args.max(6)
    } else {
        0
    };
    let scratch_args_slot = if effective_scratch_slots > 0 {
        Some(fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (effective_scratch_slots * 8) as u32,
            3,
        )))
    } else {
        None
    };

    let entry_block = fb.create_block();
    fb.append_block_params_for_function_params(entry_block);

    let mut pc_blocks: HashMap<usize, Block> = HashMap::with_capacity(leader_vec.len());
    for &lpc in &leader_vec {
        pc_blocks.insert(lpc, fb.create_block());
    }

    // 统一出口块：
    // 1. ret_epilogue_blk(code: I32) -> 恢复同步帧（stack_top/call_depth/handler_mark）并返回 code
    // 2. leaf_trap_blk(code: I32, pc: I32) -> 写 ctx.trap_{code,fn_id,pc} 后跳 ret_epilogue_blk
    // 3. prop_trap_blk(code: I32, call_pc: I32) -> 调 rt.append_trap_frame 后跳 ret_epilogue_blk（绝不覆写内层）
    let ret_epilogue_blk = fb.create_block();
    fb.append_block_param(ret_epilogue_blk, types::I32);
    let leaf_trap_blk = fb.create_block();
    fb.set_cold_block(leaf_trap_blk);
    fb.append_block_param(leaf_trap_blk, types::I32);
    fb.append_block_param(leaf_trap_blk, types::I32);
    let prop_trap_blk = fb.create_block();
    fb.set_cold_block(prop_trap_blk);
    fb.append_block_param(prop_trap_blk, types::I32);
    fb.append_block_param(prop_trap_blk, types::I32);

    // 2. 入口序言
    fb.switch_to_block(entry_block);
    let (ctx_ptr, args_ptr_opt, entry_pc_opt, coro_reg_base, ret_out_ptr) = if is_coro_mode {
        let p = fb.block_params(entry_block);
        (p[0], None, Some(p[1]), Some(p[2]), p[4])
    } else {
        let p = fb.block_params(entry_block);
        (p[0], Some(p[1]), None, None, p[2])
    };

    // 同步帧：检查 call_depth < max_call_depth，分配并清零 frame_mem_bytes，按需 save_handler_mark
    // 先置 saved_reg_top_var = u64::MAX 哨兵（必须在任何可能跳转 leaf_trap_blk 的 zero_stack_range/save_handler_mark 之前）
    let saved_stack_top_var = fb.declare_var(ptr_ty);
    let saved_handler_mark_var = fb.declare_var(types::I64);
    let saved_reg_top_var = fb.declare_var(types::I64);
    let hot_reg_base_var = fb.declare_var(ptr_ty);
    let zero_ptr = fb.ins().iconst(ptr_ty, 0);
    let zero64 = fb.ins().iconst(types::I64, 0);
    let sentinel_u64 = fb.ins().iconst(types::I64, u64::MAX as i64);
    fb.def_var(saved_stack_top_var, zero_ptr);
    fb.def_var(saved_handler_mark_var, zero64);
    fb.def_var(saved_reg_top_var, sentinel_u64);
    fb.def_var(hot_reg_base_var, zero_ptr);

    let early_depth_trap_blk = fb.create_block();
    fb.set_cold_block(early_depth_trap_blk);
    let frame_base_val = if is_coro_mode {
        fb.block_params(entry_block)[3]
    } else {
        // 深度校验（早退不扣回未增的 call_depth）
        let depth = fb.ins().load(
            types::I32,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, call_depth) as i32,
        );
        let max_depth = fb.ins().load(
            types::I32,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, max_call_depth) as i32,
        );
        let too_deep = fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, depth, max_depth);
        let depth_ok_blk = fb.create_block();
        fb.ins()
            .brif(too_deep, early_depth_trap_blk, &[], depth_ok_blk, &[]);

        fb.switch_to_block(early_depth_trap_blk);
        let tc = fb.ins().iconst(types::I32, TRAP_STACK_OVERFLOW as i64);
        // 序言溢出尚未进入函数体 pc=0，置 u32::MAX 哨兵与 Tier-0 保持空内层帧（仅由调用者逐层压入调用帧）
        let no_leaf_fn = fb.ins().iconst(types::I32, u32::MAX as i64);
        let z32 = fb.ins().iconst(types::I32, 0);
        fb.ins().store(
            mem_trusted,
            tc,
            ctx_ptr,
            offset_of!(JitVmCtx, trap_code) as i32,
        );
        fb.ins().store(
            mem_trusted,
            no_leaf_fn,
            ctx_ptr,
            offset_of!(JitVmCtx, trap_fn_id) as i32,
        );
        fb.ins().store(
            mem_trusted,
            z32,
            ctx_ptr,
            offset_of!(JitVmCtx, trap_pc) as i32,
        );
        fb.ins().return_(&[tc]);

        fb.switch_to_block(depth_ok_blk);
        let next_depth = fb.ins().iadd_imm_u(depth, 1);
        fb.ins().store(
            mem_trusted,
            next_depth,
            ctx_ptr,
            offset_of!(JitVmCtx, call_depth) as i32,
        );

        let cur_st = fb.ins().load(
            ptr_ty,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, stack_top) as i32,
        );
        fb.def_var(saved_stack_top_var, cur_st);

        // 栈帧 16 字节对齐分配与全量清零（闭环 Step 2A C-02）
        let fbytes = func.frame_mem_bytes as usize;
        let fbase = if fbytes > 0 {
            let plus15 = fb.ins().iadd_imm_u(cur_st, 15);
            let mask_not15 = fb.ins().iconst(ptr_ty, !15i64);
            let aligned = fb.ins().band(plus15, mask_not15);
            let fbytes_v = fb.ins().iconst(ptr_ty, fbytes as i64);
            let (new_st, ovf) = fb.ins().uadd_overflow(aligned, fbytes_v);
            let slen = fb.ins().load(
                ptr_ty,
                mem_trusted,
                ctx_ptr,
                offset_of!(JitVmCtx, stack_len) as i32,
            );
            let oob = fb.ins().icmp(IntCC::UnsignedGreaterThan, new_st, slen);
            let bad_st = fb.ins().bor(ovf, oob);
            let st_ok_blk = fb.create_block();
            let st_ovf_blk = fb.create_block();
            fb.set_cold_block(st_ovf_blk);
            fb.ins().brif(bad_st, st_ovf_blk, &[], st_ok_blk, &[]);

            fb.switch_to_block(st_ovf_blk);
            // 归还刚递增的 call_depth 并以空内层帧哨兵返回 StackOverflow，与 Tier-0 精确对齐
            fb.ins().store(
                mem_trusted,
                depth,
                ctx_ptr,
                offset_of!(JitVmCtx, call_depth) as i32,
            );
            fb.ins().jump(early_depth_trap_blk, &[]);

            fb.switch_to_block(st_ok_blk);
            fb.ins().store(
                mem_trusted,
                new_st,
                ctx_ptr,
                offset_of!(JitVmCtx, stack_top) as i32,
            );
            if fbytes <= 64 {
                let sp = fb.ins().load(
                    ptr_ty,
                    mem_trusted,
                    ctx_ptr,
                    offset_of!(JitVmCtx, stack_ptr) as i32,
                );
                let dst_addr = fb.ins().iadd(sp, aligned);
                let z64 = fb.ins().iconst(types::I64, 0);
                let z32 = fb.ins().iconst(types::I32, 0);
                let z16 = fb.ins().iconst(types::I16, 0);
                let z8 = fb.ins().iconst(types::I8, 0);
                let mut o = 0usize;
                while o + 8 <= fbytes {
                    fb.ins().store(mem_le, z64, dst_addr, o as i32);
                    o += 8;
                }
                if o + 4 <= fbytes {
                    fb.ins().store(mem_le, z32, dst_addr, o as i32);
                    o += 4;
                }
                if o + 2 <= fbytes {
                    fb.ins().store(mem_le, z16, dst_addr, o as i32);
                    o += 2;
                }
                if o < fbytes {
                    fb.ins().store(mem_le, z8, dst_addr, o as i32);
                }
            } else {
                let rt_ptr = fb.ins().load(
                    ptr_ty,
                    mem_trusted,
                    ctx_ptr,
                    offset_of!(JitVmCtx, rt_table) as i32,
                );
                let zfn = fb.ins().load(
                    ptr_ty,
                    mem_trusted,
                    rt_ptr,
                    offset_of!(JitRtTable, zero_stack_range) as i32,
                );
                let len_v = fb.ins().iconst(ptr_ty, fbytes as i64);
                let z32 = fb.ins().iconst(types::I32, 0);
                let call = fb
                    .ins()
                    .call_indirect(sigs.zero_stack, zfn, &[ctx_ptr, aligned, len_v, z32]);
                let zcode = fb.inst_results(call)[0];
                let zerr = fb.ins().icmp_imm_u(IntCC::NotEqual, zcode, EXEC_OK as i64);
                let z_ok_blk = fb.create_block();
                fb.ins().brif(
                    zerr,
                    leaf_trap_blk,
                    &[zcode.into(), z32.into()],
                    z_ok_blk,
                    &[],
                );
                fb.switch_to_block(z_ok_blk);
            }
            aligned
        } else {
            cur_st
        };

        // 仅当函数包含 PushHandler 时保存双状态 handler_mark（热纯函数零开销）
        if uses_push_handler {
            let rt_ptr = fb.ins().load(
                ptr_ty,
                mem_trusted,
                ctx_ptr,
                offset_of!(JitVmCtx, rt_table) as i32,
            );
            let sfn = fb.ins().load(
                ptr_ty,
                mem_trusted,
                rt_ptr,
                offset_of!(JitRtTable, save_handler_mark) as i32,
            );
            let mark_addr = fb.ins().stack_addr(ptr_ty, scratch_out_slot, 0);
            let call = fb
                .ins()
                .call_indirect(sigs.save_handler_mark, sfn, &[ctx_ptr, mark_addr]);
            let scode = fb.inst_results(call)[0];
            let serr = fb.ins().icmp_imm_u(IntCC::NotEqual, scode, EXEC_OK as i64);
            let s_ok_blk = fb.create_block();
            let z32 = fb.ins().iconst(types::I32, 0);
            fb.ins().brif(
                serr,
                leaf_trap_blk,
                &[scode.into(), z32.into()],
                s_ok_blk,
                &[],
            );
            fb.switch_to_block(s_ok_blk);
            let mark_v = fb.ins().load(types::I64, mem_trusted, mark_addr, 0);
            fb.def_var(saved_handler_mark_var, mark_v);
        }

        fbase
    };

    // 初始化寄存器变量与 v_since
    let mut reg_vars: Vec<Variable> = Vec::with_capacity(num_regs);
    if is_coro_mode {
        let reg_ptr = fb.ins().load(
            ptr_ty,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, reg_ptr) as i32,
        );
        let rbase = coro_reg_base.unwrap();
        let byte_base = fb.ins().ishl_imm_u(rbase, 3);
        let frame_regs_ptr = fb.ins().iadd(reg_ptr, byte_base);
        for r in 0..num_regs {
            let v = fb.declare_var(types::I64);
            let val = fb
                .ins()
                .load(types::I64, mem_trusted, frame_regs_ptr, (r * 8) as i32);
            fb.def_var(v, val);
            reg_vars.push(v);
        }
    } else {
        let args_ptr = args_ptr_opt.unwrap();
        for r in 0..num_regs {
            let v = fb.declare_var(types::I64);
            if r < pslots {
                let val = fb
                    .ins()
                    .load(types::I64, mem_trusted, args_ptr, (r * 8) as i32);
                fb.def_var(v, val);
            } else {
                fb.def_var(v, zero64);
            }
            reg_vars.push(v);
        }
    }

    // 同步含热句柄函数：在序言通过 0xFFFF_0001 预留 Shadow Hot Frame 并刷新初始热句柄入参
    if !is_coro_mode && uses_hot_handles {
        let p_args_addr = fb.ins().stack_addr(ptr_ty, scratch_args_slot.unwrap(), 0);
        let fn_id_64 = fb.ins().iconst(types::I64, fn_id as i64);
        let num_regs_64 = fb.ins().iconst(types::I64, num_regs as i64);
        let fbase_64 = if ptr_ty == types::I64 {
            frame_base_val
        } else {
            fb.ins().uextend(types::I64, frame_base_val)
        };
        fb.ins().store(mem_trusted, fn_id_64, p_args_addr, 0);
        fb.ins().store(mem_trusted, num_regs_64, p_args_addr, 8);
        fb.ins().store(mem_trusted, fbase_64, p_args_addr, 16);
        fb.ins().store(mem_trusted, zero64, p_args_addr, 24);
        fb.ins().store(mem_trusted, zero64, p_args_addr, 32);
        fb.ins().store(mem_trusted, zero64, p_args_addr, 40);

        let p_out_addr = fb.ins().stack_addr(ptr_ty, scratch_out_slot, 0);
        let rt_ptr_p = fb.ins().load(
            ptr_ty,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, rt_table) as i32,
        );
        let hfn = fb.ins().load(
            ptr_ty,
            mem_trusted,
            rt_ptr_p,
            offset_of!(JitRtTable, hot_heap_op) as i32,
        );
        let push_op = fb.ins().iconst(types::I32, 0xFFFF_0001u32 as i64);
        let z32 = fb.ins().iconst(types::I32, 0);
        let call = fb.ins().call_indirect(
            sigs.hot_heap_op,
            hfn,
            &[ctx_ptr, push_op, z32, p_args_addr, p_out_addr, z32],
        );
        let hcode = fb.inst_results(call)[0];
        let herr = fb.ins().icmp_imm_u(IntCC::NotEqual, hcode, EXEC_OK as i64);
        let h_ok_blk = fb.create_block();
        fb.ins()
            .brif(herr, leaf_trap_blk, &[hcode.into(), z32.into()], h_ok_blk, &[]);
        fb.switch_to_block(h_ok_blk);

        let reg_base_64 = fb.ins().load(types::I64, mem_trusted, p_out_addr, 0);
        fb.def_var(saved_reg_top_var, reg_base_64);
        let reg_base_ptr = if ptr_ty == types::I64 {
            reg_base_64
        } else {
            fb.ins().ireduce(ptr_ty, reg_base_64)
        };
        fb.def_var(hot_reg_base_var, reg_base_ptr);

        if !hot_handle_regs.is_empty() {
            let reg_ptr = fb.ins().load(
                ptr_ty,
                mem_trusted,
                ctx_ptr,
                offset_of!(JitVmCtx, reg_ptr) as i32,
            );
            let byte_base = fb.ins().ishl_imm_u(reg_base_ptr, 3);
            let frame_regs_ptr = fb.ins().iadd(reg_ptr, byte_base);
            for &r in &hot_handle_regs {
                if r < pslots {
                    let pv = fb.use_var(reg_vars[r]);
                    fb.ins()
                        .store(mem_trusted, pv, frame_regs_ptr, (r * 8) as i32);
                }
            }
        }
    }

    let v_since = fb.declare_var(types::I64);
    if is_coro_mode {
        let init_since = fb.ins().load(
            types::I64,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, coro_since_safepoint) as i32,
        );
        fb.def_var(v_since, init_since);
    } else {
        fb.def_var(v_since, zero64);
    }

    // 严格纯内联叶函数判定（白名单制零 rt_table 调用，闭环 Critical-03）
    let is_pure_leaf = fn_is_strictly_pure_leaf(m, func, is_coro_mode);
    let nonneg_i64 = analyze_nonneg_i64_regs(m, func, is_coro_mode);
    let valid_region = analyze_valid_region_regs(func, is_coro_mode);

    // 入口路由：同步函数直接跳 pc=0，协程分段模式按 R 集合路由 entry_pc
    if is_coro_mode {
        let entry_pc = entry_pc_opt.unwrap();
        let resume_list: Vec<usize> = coro_resume_pcs.into_iter().collect();
        for &rpc in &resume_list {
            let is_match = fb.ins().icmp_imm_u(IntCC::Equal, entry_pc, rpc as i64);
            let next_chk = fb.create_block();
            fb.ins()
                .brif(is_match, pc_blocks[&rpc], &[], next_chk, &[]);
            fb.switch_to_block(next_chk);
        }
        let tc = fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
        let z32 = fb.ins().iconst(types::I32, 0);
        fb.ins().jump(leaf_trap_blk, &[tc.into(), z32.into()]);
    } else {
        fb.ins().jump(pc_blocks[&0], &[]);
    }

    // 公共陷阱与尾声块实现（均使用 SourceLoc::default()）
    fb.set_srcloc(SourceLoc::default());

    fb.switch_to_block(leaf_trap_blk);
    let lt_code = fb.block_params(leaf_trap_blk)[0];
    let lt_pc = fb.block_params(leaf_trap_blk)[1];
    let fn_id_val = fb.ins().iconst(types::I32, fn_id as i64);
    fb.ins().store(
        mem_trusted,
        lt_code,
        ctx_ptr,
        offset_of!(JitVmCtx, trap_code) as i32,
    );
    fb.ins().store(
        mem_trusted,
        fn_id_val,
        ctx_ptr,
        offset_of!(JitVmCtx, trap_fn_id) as i32,
    );
    fb.ins().store(
        mem_trusted,
        lt_pc,
        ctx_ptr,
        offset_of!(JitVmCtx, trap_pc) as i32,
    );
    fb.ins().jump(ret_epilogue_blk, &[lt_code.into()]);

    fb.switch_to_block(prop_trap_blk);
    let pt_code = fb.block_params(prop_trap_blk)[0];
    let pt_pc = fb.block_params(prop_trap_blk)[1];
    let rt_ptr_p = fb.ins().load(
        ptr_ty,
        mem_trusted,
        ctx_ptr,
        offset_of!(JitVmCtx, rt_table) as i32,
    );
    let app_fn = fb.ins().load(
        ptr_ty,
        mem_trusted,
        rt_ptr_p,
        offset_of!(JitRtTable, append_trap_frame) as i32,
    );
    let fn_id_val2 = fb.ins().iconst(types::I32, fn_id as i64);
    fb.ins()
        .call_indirect(sigs.append_trap_frame, app_fn, &[ctx_ptr, fn_id_val2, pt_pc]);
    fb.ins().jump(ret_epilogue_blk, &[pt_code.into()]);

    fb.switch_to_block(ret_epilogue_blk);
    let ret_code = fb.block_params(ret_epilogue_blk)[0];
    if !is_coro_mode {
        if uses_hot_handles {
            let cur_saved_rt = fb.use_var(saved_reg_top_var);
            let sentinel = fb.ins().iconst(types::I64, u64::MAX as i64);
            let has_hot_frame = fb.ins().icmp(IntCC::NotEqual, cur_saved_rt, sentinel);
            let pop_blk = fb.create_block();
            let skip_pop_blk = fb.create_block();
            fb.ins().brif(has_hot_frame, pop_blk, &[], skip_pop_blk, &[]);
            fb.seal_block(pop_blk);

            fb.switch_to_block(pop_blk);
            let pop_args_addr = fb.ins().stack_addr(ptr_ty, scratch_args_slot.unwrap(), 0);
            fb.ins().store(mem_trusted, cur_saved_rt, pop_args_addr, 0);
            fb.ins().store(mem_trusted, zero64, pop_args_addr, 8);
            fb.ins().store(mem_trusted, zero64, pop_args_addr, 16);
            fb.ins().store(mem_trusted, zero64, pop_args_addr, 24);
            fb.ins().store(mem_trusted, zero64, pop_args_addr, 32);
            fb.ins().store(mem_trusted, zero64, pop_args_addr, 40);
            let pop_out_addr = fb.ins().stack_addr(ptr_ty, scratch_out_slot, 0);
            let rt_ptr_h = fb.ins().load(
                ptr_ty,
                mem_trusted,
                ctx_ptr,
                offset_of!(JitVmCtx, rt_table) as i32,
            );
            let hfn = fb.ins().load(
                ptr_ty,
                mem_trusted,
                rt_ptr_h,
                offset_of!(JitRtTable, hot_heap_op) as i32,
            );
            let pop_op = fb.ins().iconst(types::I32, 0xFFFF_0002u32 as i64);
            let z32_h = fb.ins().iconst(types::I32, 0);
            fb.ins().call_indirect(
                sigs.hot_heap_op,
                hfn,
                &[ctx_ptr, pop_op, z32_h, pop_args_addr, pop_out_addr, z32_h],
            );
            fb.ins().jump(skip_pop_blk, &[]);
            fb.seal_block(skip_pop_blk);
            fb.switch_to_block(skip_pop_blk);
        }
        if uses_push_handler {
            let rt_ptr_r = fb.ins().load(
                ptr_ty,
                mem_trusted,
                ctx_ptr,
                offset_of!(JitVmCtx, rt_table) as i32,
            );
            let rfn = fb.ins().load(
                ptr_ty,
                mem_trusted,
                rt_ptr_r,
                offset_of!(JitRtTable, restore_handler_mark) as i32,
            );
            let mark_v = fb.use_var(saved_handler_mark_var);
            fb.ins()
                .call_indirect(sigs.restore_handler_mark, rfn, &[ctx_ptr, mark_v]);
        }
        let saved_st = fb.use_var(saved_stack_top_var);
        fb.ins().store(
            mem_trusted,
            saved_st,
            ctx_ptr,
            offset_of!(JitVmCtx, stack_top) as i32,
        );
        let cur_depth = fb.ins().load(
            types::I32,
            mem_trusted,
            ctx_ptr,
            offset_of!(JitVmCtx, call_depth) as i32,
        );
        let prev_depth = fb.ins().iadd_imm_s(cur_depth, -1);
        fb.ins().store(
            mem_trusted,
            prev_depth,
            ctx_ptr,
            offset_of!(JitVmCtx, call_depth) as i32,
        );
    }
    fb.ins().return_(&[ret_code]);

    // 计算基本块精确前驱列表（供纯叶函数沿严格单前驱支配链复用已核验只读指针）
    let mut preds_of: HashMap<usize, Vec<usize>> = HashMap::with_capacity(leader_vec.len());
    for &lpc in &leader_vec {
        preds_of.insert(lpc, Vec::new());
    }
    if is_coro_mode {
        for &lpc in &leader_vec {
            if let Some(v) = preds_of.get_mut(&lpc) {
                v.push(usize::MAX);
            }
        }
    } else if let Some(v) = preds_of.get_mut(&0) {
        v.push(usize::MAX);
    }
    for (bi, &start_pc) in leader_vec.iter().enumerate() {
        let end_pc_excl = leader_vec.get(bi + 1).copied().unwrap_or(code.len());
        if end_pc_excl == start_pc {
            continue;
        }
        let last_pc = end_pc_excl - 1;
        let last_ins = code[last_pc];
        if let Some(last_op) = Opcode::from_u8((last_ins >> 56) as u8) {
            match last_op {
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(last_ins);
                    if let Some(t) = rel_target(last_pc, imm as i32) {
                        if let Some(v) = preds_of.get_mut(&t) {
                            v.push(start_pc);
                        }
                    }
                }
                Opcode::BrIfTrue
                | Opcode::BrIfFalse
                | Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64
                | Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64
                | Opcode::LoopIncLtI64
                | Opcode::LoopIncLtU64 => {
                    let (rel, _, _) = dec_br(last_ins);
                    if let Some(t) = rel_target(last_pc, rel) {
                        if let Some(v) = preds_of.get_mut(&t) {
                            v.push(start_pc);
                        }
                    }
                    if let Some(v) = preds_of.get_mut(&(last_pc + 1)) {
                        v.push(start_pc);
                    }
                }
                Opcode::JumpTable => {
                    let (_, _, jt_idx) = dec_ri(last_ins);
                    if let Some(jt) = m.jump_tables.get(jt_idx as usize) {
                        for &t in jt {
                            if let Some(v) = preds_of.get_mut(&(t as usize)) {
                                v.push(start_pc);
                            }
                        }
                    }
                }
                Opcode::Ret | Opcode::RetI128 | Opcode::RetVoid | Opcode::Trap => {}
                _ => {
                    if let Some(v) = preds_of.get_mut(&end_pc_excl) {
                        v.push(start_pc);
                    }
                }
            }
        }
    }

    let block0_end_excl = leader_vec.get(1).copied().unwrap_or(code.len());
    let block0_has_no_backedge =
        !is_coro_mode && preds_of.get(&0).map(Vec::as_slice) == Some(&[usize::MAX]);
    let (entry_const_i64, entry_const_u64) = analyze_entry_block_constants(
        m,
        func,
        block0_end_excl,
        block0_has_no_backedge,
        is_coro_mode,
    );

    let mut env = LowerEnv {
        fb,
        m,
        is_coro: is_coro_mode,
        is_pure_leaf,
        ptr_ty,
        mem_trusted,
        mem_le,
        sigs,
        ctx_ptr,
        ret_out_ptr,
        cur_checked_reads: HashMap::new(),
        cur_known_ptr_parts: HashMap::new(),
        const_i64: vec![None; num_regs],
        const_u64: vec![None; num_regs],
        nonneg_i64,
        valid_region,
        coro_reg_base,
        hot_reg_base_var,
        hot_handle_regs,
        frame_base_val,
        v_since,
        reg_vars,
        pc_blocks,
        leaf_trap_blk,
        prop_trap_blk,
        ret_epilogue_blk,
        scratch_args_slot,
        scratch_out_slot,
        scratch_4_slot,
    };

    // 3. 逐基本块降级全部 132 条 `.jbc` v0.2 指令（精确维护 last_accounted_pc、流敏感常量与 SourceLoc）
    let mut block_out_checked_reads: HashMap<usize, HashMap<Value, CheckedReadPtr>> =
        HashMap::new();
    let mut block_out_known_parts: HashMap<usize, HashMap<Value, (Value, Value)>> = HashMap::new();
    let mut block_out_const_i64: HashMap<usize, Vec<Option<i64>>> = HashMap::new();
    let mut block_out_const_u64: HashMap<usize, Vec<Option<u64>>> = HashMap::new();
    for (bi, &start_pc) in leader_vec.iter().enumerate() {
        let end_pc_excl = leader_vec.get(bi + 1).copied().unwrap_or(code.len());
        let blk = env.pc_blocks[&start_pc];

        env.cur_checked_reads.clear();
        env.cur_known_ptr_parts.clear();
        if start_pc == 0 {
            env.const_i64.fill(None);
            env.const_u64.fill(None);
        } else {
            env.const_i64.clone_from(&entry_const_i64);
            env.const_u64.clone_from(&entry_const_u64);
        }
        if let Some(ps) = preds_of.get(&start_pc) {
            if ps.len() == 1 && ps[0] != usize::MAX && ps[0] < start_pc {
                // 唯一前驱已完全降级完毕：提前封块使 use_var 直接复用原 SSA Value，杜绝冗余块参数并精确命中只读指针缓存
                env.fb.seal_block(blk);
                if let Some(ci) = block_out_const_i64.get(&ps[0]) {
                    env.const_i64.clone_from(ci);
                }
                if let Some(cu) = block_out_const_u64.get(&ps[0]) {
                    env.const_u64.clone_from(cu);
                }
                if env.is_pure_leaf {
                    if let Some(inherited) = block_out_checked_reads.get(&ps[0]) {
                        env.cur_checked_reads = inherited.clone();
                    }
                    if let Some(inherited_parts) = block_out_known_parts.get(&ps[0]) {
                        env.cur_known_ptr_parts = inherited_parts.clone();
                    }
                }
            }
        }
        env.fb.switch_to_block(blk);

        let mut last_accounted_pc = start_pc;
        let mut terminated = false;
        let mut aborted_early = false;

        for (pc, &ins) in code.iter().enumerate().take(end_pc_excl).skip(start_pc) {
            env.fb.set_srcloc(SourceLoc::new(pc as u32));
            let op = Opcode::from_u8((ins >> 56) as u8).ok_or_else(|| {
                JitCompileError::Ineligible(format!("invalid opcode at pc={pc}"))
            })?;
            let is_last = pc + 1 == end_pc_excl;

            match op {
                // ---- 1. 常量、搬运与指针协变（11） ----
                Opcode::Nop => {}
                Opcode::Mov | Opcode::AsConstPtr | Opcode::AsStateView => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    env.fb.def_var(env.reg_vars[dst as usize], va);
                }
                Opcode::MovI128 => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let lo = env.fb.use_var(env.reg_vars[a as usize]);
                    let hi = env.fb.use_var(env.reg_vars[(a + 1) as usize]);
                    env.fb.def_var(env.reg_vars[dst as usize], lo);
                    env.fb.def_var(env.reg_vars[(dst + 1) as usize], hi);
                }
                Opcode::ConstBool | Opcode::ConstU32Zero => {
                    let (_, dst, imm) = dec_ri(ins);
                    let v = env.fb.ins().iconst(types::I64, imm as i64);
                    env.fb.def_var(env.reg_vars[dst as usize], v);
                }
                Opcode::ConstI32Sign => {
                    let (_, dst, imm) = dec_ri(ins);
                    let v = env.fb.ins().iconst(types::I64, (imm as i32) as i64);
                    env.fb.def_var(env.reg_vars[dst as usize], v);
                }
                Opcode::Const64 => {
                    let (_, dst, idx) = dec_ri(ins);
                    let c = *m.const64.get(idx as usize).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("const64 oob at pc={pc}"))
                    })?;
                    let v = env.fb.ins().iconst(types::I64, c as i64);
                    env.fb.def_var(env.reg_vars[dst as usize], v);
                }
                Opcode::ConstI128 => {
                    let (_, dst, idx) = dec_ri(ins);
                    let c = *m.const128.get(idx as usize).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("const128 oob at pc={pc}"))
                    })?;
                    let bits = c as u128;
                    let lo = env.fb.ins().iconst(types::I64, (bits as u64) as i64);
                    let hi = env.fb.ins().iconst(types::I64, ((bits >> 64) as u64) as i64);
                    env.fb.def_var(env.reg_vars[dst as usize], lo);
                    env.fb.def_var(env.reg_vars[(dst + 1) as usize], hi);
                }
                Opcode::ConstStr => {
                    let (_, dst, idx) = dec_ri(ins);
                    let h = env.fb.ins().iconst(types::I64, idx as i64);
                    env.emit_check_str_handle(h, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], h);
                }

                // ---- 2. 64 位整数与定点热算术（14） ----
                Opcode::AddI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (res, ovf) = env.fb.ins().sadd_overflow(va, vb);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    env.emit_leaf_trap_if(ovf, tc, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::SubI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (res, ovf) = env.fb.ins().ssub_overflow(va, vb);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    env.emit_leaf_trap_if(ovf, tc, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::MulI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (lo, ovf) = env.fb.ins().smul_overflow(va, vb);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    env.emit_leaf_trap_if(ovf, tc, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], lo);
                }
                Opcode::DivI64 | Opcode::RemI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    if let Some(d) = env.const_i64.get(b as usize).copied().flatten() {
                        if d >= 1 {
                            let res = if env.nonneg_i64.get(a as usize).copied().unwrap_or(false) {
                                env.emit_nonneg_sdiv_srem_const_pos(va, d, op == Opcode::DivI64)
                            } else {
                                env.emit_sdiv_srem_const_pos(va, d, op == Opcode::DivI64)
                            };
                            env.fb.def_var(env.reg_vars[dst as usize], res);
                        } else {
                            let vb = env.fb.use_var(env.reg_vars[b as usize]);
                            let is_zero = env.fb.ins().icmp_imm_s(IntCC::Equal, vb, 0);
                            env.emit_leaf_trap_if(is_zero, TRAP_DIV_BY_ZERO, pc);
                            let is_min = env.fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                            let is_neg1 = env.fb.ins().icmp_imm_s(IntCC::Equal, vb, -1);
                            let is_ovf = env.fb.ins().band(is_min, is_neg1);
                            let tc = if aux == 0 {
                                TRAP_INT_OVERFLOW
                            } else {
                                TRAP_FIXED_OVERFLOW
                            };
                            env.emit_leaf_trap_if(is_ovf, tc, pc);
                            let res = if op == Opcode::DivI64 {
                                env.fb.ins().sdiv(va, vb)
                            } else {
                                env.fb.ins().srem(va, vb)
                            };
                            env.fb.def_var(env.reg_vars[dst as usize], res);
                        }
                    } else {
                        let vb = env.fb.use_var(env.reg_vars[b as usize]);
                        let is_zero = env.fb.ins().icmp_imm_s(IntCC::Equal, vb, 0);
                        env.emit_leaf_trap_if(is_zero, TRAP_DIV_BY_ZERO, pc);
                        let is_min = env.fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                        let is_neg1 = env.fb.ins().icmp_imm_s(IntCC::Equal, vb, -1);
                        let is_ovf = env.fb.ins().band(is_min, is_neg1);
                        let tc = if aux == 0 {
                            TRAP_INT_OVERFLOW
                        } else {
                            TRAP_FIXED_OVERFLOW
                        };
                        env.emit_leaf_trap_if(is_ovf, tc, pc);
                        let res = if op == Opcode::DivI64 {
                            env.fb.ins().sdiv(va, vb)
                        } else {
                            env.fb.ins().srem(va, vb)
                        };
                        env.fb.def_var(env.reg_vars[dst as usize], res);
                    }
                }
                Opcode::NegI64 => {
                    let (aux, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let is_min = env.fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    env.emit_leaf_trap_if(is_min, tc, pc);
                    let res = env.fb.ins().ineg(va);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::AddU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (res, ovf) = env.fb.ins().uadd_overflow(va, vb);
                    env.emit_leaf_trap_if(ovf, TRAP_INT_OVERFLOW, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::SubU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (res, ovf) = env.fb.ins().usub_overflow(va, vb);
                    env.emit_leaf_trap_if(ovf, TRAP_INT_OVERFLOW, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::MulU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let (lo, ovf) = env.fb.ins().umul_overflow(va, vb);
                    env.emit_leaf_trap_if(ovf, TRAP_INT_OVERFLOW, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], lo);
                }
                Opcode::DivU64 | Opcode::RemU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    if let Some(d) = env.const_u64.get(b as usize).copied().flatten() {
                        if d >= 1 {
                            let res = env.emit_udiv_urem_const_pos(va, d, op == Opcode::DivU64);
                            env.fb.def_var(env.reg_vars[dst as usize], res);
                        } else {
                            let vb = env.fb.use_var(env.reg_vars[b as usize]);
                            let is_zero = env.fb.ins().icmp_imm_u(IntCC::Equal, vb, 0);
                            env.emit_leaf_trap_if(is_zero, TRAP_DIV_BY_ZERO, pc);
                            let res = if op == Opcode::DivU64 {
                                env.fb.ins().udiv(va, vb)
                            } else {
                                env.fb.ins().urem(va, vb)
                            };
                            env.fb.def_var(env.reg_vars[dst as usize], res);
                        }
                    } else {
                        let vb = env.fb.use_var(env.reg_vars[b as usize]);
                        let is_zero = env.fb.ins().icmp_imm_u(IntCC::Equal, vb, 0);
                        env.emit_leaf_trap_if(is_zero, TRAP_DIV_BY_ZERO, pc);
                        let res = if op == Opcode::DivU64 {
                            env.fb.ins().udiv(va, vb)
                        } else {
                            env.fb.ins().urem(va, vb)
                        };
                        env.fb.def_var(env.reg_vars[dst as usize], res);
                    }
                }
                Opcode::MulPriceQty => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    env.emit_mul_price_qty(dst, a, b, pc);
                }
                Opcode::MulFixedBps => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    env.emit_mul_fixed_bps(dst, a, b, pc);
                }
                Opcode::FixedFromInt => {
                    let (scale, dst, a, _) = dec_rrr(ins);
                    let opt_lid = func.reg_types[dst as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("FixedFromInt bad dst at pc={pc}"))
                    })?;
                    let dst_ptr = env.fb.use_var(env.reg_vars[dst as usize]);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, fixed_from_int_write));
                    let ol_v = env.fb.ins().iconst(types::I32, opt_lid as i64);
                    let sc_v = env.fb.ins().iconst(types::I32, scale as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.fixed_from_int,
                        fn_ptr,
                        &[env.ctx_ptr, dst_ptr, ol_v, va, sc_v, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                }

                // ---- 3. 窄位宽、方法族、I128 与转换（13） ----
                Opcode::IntBinNarrow
                | Opcode::IntNegNarrow
                | Opcode::IntMethod
                | Opcode::IntCheckedBin
                | Opcode::IntCheckedAbs
                | Opcode::IntTryNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let writes_opt = matches!(
                        op,
                        Opcode::IntCheckedBin | Opcode::IntCheckedAbs | Opcode::IntTryNarrow
                    );
                    let dst_lid = if writes_opt {
                        func.reg_types[dst as usize].ptr_layout().ok_or_else(|| {
                            JitCompileError::Ineligible(format!("{op:?} bad opt dst at pc={pc}"))
                        })?
                    } else {
                        0
                    };
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = match op {
                        Opcode::IntTryNarrow => {
                            let sw = code_to_int_width(aux >> 4).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad sw at pc={pc}"))
                            })?;
                            if sw == IntWidth::I128 {
                                env.fb.use_var(env.reg_vars[(a + 1) as usize])
                            } else {
                                env.fb.ins().iconst(types::I64, 0)
                            }
                        }
                        Opcode::IntNegNarrow | Opcode::IntCheckedAbs => {
                            env.fb.ins().iconst(types::I64, 0)
                        }
                        Opcode::IntMethod => {
                            // SatAbs (mop == 6) 不读 b
                            if (aux >> 4) == 6 {
                                env.fb.ins().iconst(types::I64, 0)
                            } else {
                                env.fb.use_var(env.reg_vars[b as usize])
                            }
                        }
                        _ => env.fb.use_var(env.reg_vars[b as usize]),
                    };
                    let opt_dst_ptr = if writes_opt {
                        env.fb.use_var(env.reg_vars[dst as usize])
                    } else {
                        env.fb.ins().iconst(types::I64, 0)
                    };
                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, narrow_or_method_op));
                    let op_aux = ((op as u32) << 8) | (aux as u32);
                    let oa_v = env.fb.ins().iconst(types::I32, op_aux as i64);
                    let dl_v = env.fb.ins().iconst(types::I32, dst_lid as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.narrow_or_method,
                        fn_ptr,
                        &[env.ctx_ptr, oa_v, dl_v, va, vb, opt_dst_ptr, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if !writes_opt {
                        let out_v = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[dst as usize], out_v);
                    }
                }
                Opcode::I128Bin
                | Opcode::I128Neg
                | Opcode::I128Cmp
                | Opcode::I128Method
                | Opcode::I128CheckedBin
                | Opcode::I128CheckedAbs => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let writes_opt =
                        matches!(op, Opcode::I128CheckedBin | Opcode::I128CheckedAbs);
                    let has_b = matches!(op, Opcode::I128Bin | Opcode::I128Cmp | Opcode::I128CheckedBin)
                        || (op == Opcode::I128Method && aux != 6);
                    let dst_lid = if writes_opt {
                        func.reg_types[dst as usize].ptr_layout().ok_or_else(|| {
                            JitCompileError::Ineligible(format!("{op:?} bad opt dst at pc={pc}"))
                        })?
                    } else {
                        0
                    };
                    let args_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_4_slot, 0);
                    let a_lo = env.fb.use_var(env.reg_vars[a as usize]);
                    let a_hi = env.fb.use_var(env.reg_vars[(a + 1) as usize]);
                    env.fb.ins().store(env.mem_trusted, a_lo, args_addr, 0);
                    env.fb.ins().store(env.mem_trusted, a_hi, args_addr, 8);
                    let (b_lo, b_hi) = if has_b {
                        (
                            env.fb.use_var(env.reg_vars[b as usize]),
                            env.fb.use_var(env.reg_vars[(b + 1) as usize]),
                        )
                    } else {
                        let z = env.fb.ins().iconst(types::I64, 0);
                        (z, z)
                    };
                    env.fb.ins().store(env.mem_trusted, b_lo, args_addr, 16);
                    env.fb.ins().store(env.mem_trusted, b_hi, args_addr, 24);

                    let opt_dst_ptr = if writes_opt {
                        env.fb.use_var(env.reg_vars[dst as usize])
                    } else {
                        env.fb.ins().iconst(types::I64, 0)
                    };
                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, i128_op));
                    let op_aux = ((op as u32) << 8) | (aux as u32);
                    let oa_v = env.fb.ins().iconst(types::I32, op_aux as i64);
                    let dl_v = env.fb.ins().iconst(types::I32, dst_lid as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.i128_op,
                        fn_ptr,
                        &[
                            env.ctx_ptr,
                            oa_v,
                            dl_v,
                            args_addr,
                            opt_dst_ptr,
                            out_addr,
                            pc_v,
                        ],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if op == Opcode::I128Cmp {
                        let r = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[dst as usize], r);
                    } else if !writes_opt {
                        let lo = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        let hi = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 8);
                        env.fb.def_var(env.reg_vars[dst as usize], lo);
                        env.fb.def_var(env.reg_vars[(dst + 1) as usize], hi);
                    }
                }
                Opcode::IntWiden => {
                    let (aux, dst, a, _) = dec_rrr(ins);
                    let sw = code_to_int_width(aux >> 4)
                        .ok_or_else(|| JitCompileError::Ineligible(format!("bad sw at pc={pc}")))?;
                    let dw = code_to_int_width(aux & 0x0F)
                        .ok_or_else(|| JitCompileError::Ineligible(format!("bad dw at pc={pc}")))?;
                    if sw == IntWidth::I128 {
                        // I128 -> I128 无损恒等搬运
                        let lo = env.fb.use_var(env.reg_vars[a as usize]);
                        let hi = env.fb.use_var(env.reg_vars[(a + 1) as usize]);
                        env.fb.def_var(env.reg_vars[dst as usize], lo);
                        env.fb.def_var(env.reg_vars[(dst + 1) as usize], hi);
                    } else {
                        let va = env.fb.use_var(env.reg_vars[a as usize]);
                        if dw == IntWidth::I128 {
                            let hi = if sw.is_signed() {
                                env.fb.ins().sshr_imm_u(va, 63)
                            } else {
                                env.fb.ins().iconst(types::I64, 0)
                            };
                            env.fb.def_var(env.reg_vars[dst as usize], va);
                            env.fb.def_var(env.reg_vars[(dst + 1) as usize], hi);
                        } else {
                            // 寄存器内窄有符号已符号扩展至 i64、窄无符号已零扩展至 u64，无损扩宽恒位等价
                            env.fb.def_var(env.reg_vars[dst as usize], va);
                        }
                    }
                }

                // ---- 4. 布尔、比较与结构相等（9） ----
                Opcode::NotBool => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let c = env.fb.ins().icmp_imm_u(IntCC::Equal, va, 0);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::CmpBool => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let ba = env.fb.ins().icmp_imm_u(IntCC::NotEqual, va, 0);
                    let bb = env.fb.ins().icmp_imm_u(IntCC::NotEqual, vb, 0);
                    let cc = if aux == 0 {
                        IntCC::Equal
                    } else {
                        IntCC::NotEqual
                    };
                    let c = env.fb.ins().icmp(cc, ba, bb);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::CmpI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let c = env.fb.ins().icmp(cmp_i64_cc(aux), va, vb);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::CmpU64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let c = env.fb.ins().icmp(cmp_u64_cc(aux), va, vb);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::CmpNarrow => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let cond = aux >> 4;
                    let w = code_to_int_width(aux & 0x0F).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad CmpNarrow w at pc={pc}"))
                    })?;
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let cc = if w.is_signed() {
                        cmp_i64_cc(cond)
                    } else {
                        cmp_u64_cc(cond)
                    };
                    let c = env.fb.ins().icmp(cc, va, vb);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::StrEq | Opcode::SliceEq | Opcode::OptSliceEq | Opcode::AggEq => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let lid = match op {
                        Opcode::StrEq => 0,
                        Opcode::SliceEq => match func.reg_types[a as usize] {
                            RegTy::Slice(elid) => elid,
                            _ => {
                                return Err(JitCompileError::Ineligible(format!(
                                    "SliceEq bad reg type at pc={pc}"
                                )));
                            }
                        },
                        Opcode::OptSliceEq => match func.reg_types[a as usize] {
                            RegTy::OptSlice(elid) => elid,
                            _ => {
                                return Err(JitCompileError::Ineligible(format!(
                                    "OptSliceEq bad reg type at pc={pc}"
                                )));
                            }
                        },
                        Opcode::AggEq => func.reg_types[a as usize].ptr_layout().ok_or_else(|| {
                            JitCompileError::Ineligible(format!("AggEq bad ptr at pc={pc}"))
                        })?,
                        _ => unreachable!(),
                    };
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, cmp_eq_op));
                    let oa_v = env
                        .fb
                        .ins()
                        .iconst(types::I32, (((op as u32) << 8) | (aux as u32)) as i64);
                    let lid_v = env.fb.ins().iconst(types::I32, lid as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.cmp_eq,
                        fn_ptr,
                        &[env.ctx_ptr, oa_v, lid_v, va, vb, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    let r = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                    env.fb.def_var(env.reg_vars[dst as usize], r);
                }

                // ---- 5. 控制流与融合超指令（18） ----
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(ins);
                    let target = rel_target(pc, imm as i32)
                        .ok_or_else(|| JitCompileError::Ineligible(format!("bad Jmp at pc={pc}")))?;
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    env.emit_edge_jump(pc, target);
                    terminated = true;
                }
                Opcode::BrIfTrue | Opcode::BrIfFalse => {
                    let (rel, a, _) = dec_br(ins);
                    let target = rel_target(pc, rel)
                        .ok_or_else(|| JitCompileError::Ineligible(format!("bad BrIf at pc={pc}")))?;
                    let fall_blk = env.pc_blocks[&(pc + 1)];
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let cc = if op == Opcode::BrIfTrue {
                        IntCC::NotEqual
                    } else {
                        IntCC::Equal
                    };
                    let cond = env.fb.ins().icmp_imm_u(cc, va, 0);
                    let taken_blk = env.fb.create_block();
                    env.fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    env.fb.switch_to_block(taken_blk);
                    env.emit_edge_jump(pc, target);
                    terminated = true;
                }
                Opcode::JmpIfEqI64
                | Opcode::JmpIfNeI64
                | Opcode::JmpIfLtI64
                | Opcode::JmpIfLeI64
                | Opcode::JmpIfGtI64
                | Opcode::JmpIfGeI64 => {
                    let (rel, a, b) = dec_br(ins);
                    let target = rel_target(pc, rel).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad JmpIfI64 at pc={pc}"))
                    })?;
                    let fall_blk = env.pc_blocks[&(pc + 1)];
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let cond = env
                        .fb
                        .ins()
                        .icmp(cmp_i64_cc((op as u8) - (Opcode::JmpIfEqI64 as u8)), va, vb);
                    let taken_blk = env.fb.create_block();
                    env.fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    env.fb.switch_to_block(taken_blk);
                    env.emit_edge_jump(pc, target);
                    terminated = true;
                }
                Opcode::JmpIfEqU64
                | Opcode::JmpIfNeU64
                | Opcode::JmpIfLtU64
                | Opcode::JmpIfLeU64
                | Opcode::JmpIfGtU64
                | Opcode::JmpIfGeU64 => {
                    let (rel, a, b) = dec_br(ins);
                    let target = rel_target(pc, rel).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad JmpIfU64 at pc={pc}"))
                    })?;
                    let fall_blk = env.pc_blocks[&(pc + 1)];
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);
                    let cond = env
                        .fb
                        .ins()
                        .icmp(cmp_u64_cc((op as u8) - (Opcode::JmpIfEqU64 as u8)), va, vb);
                    let taken_blk = env.fb.create_block();
                    env.fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    env.fb.switch_to_block(taken_blk);
                    env.emit_edge_jump(pc, target);
                    terminated = true;
                }
                Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                    let (rel, a, b) = dec_br(ins);
                    let target = rel_target(pc, rel).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad LoopIncLt at pc={pc}"))
                    })?;
                    let fall_blk = env.pc_blocks[&(pc + 1)];
                    let is_signed = op == Opcode::LoopIncLtI64;
                    let lt_cc = if is_signed {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::UnsignedLessThan
                    };
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let vb = env.fb.use_var(env.reg_vars[b as usize]);

                    // 单分支热回边：lim = vb.saturating_sub(1) 可被 Cranelift 外提至环外，
                    // va < lim 严格等价于 (va < vb && va + 1 < vb)，且末轮/越界退出路径归入冷块无分支写回。
                    let is_floor = if is_signed {
                        env.fb.ins().icmp_imm_s(IntCC::Equal, vb, i64::MIN)
                    } else {
                        env.fb.ins().icmp_imm_u(IntCC::Equal, vb, 0)
                    };
                    let vb_minus_1 = env.fb.ins().iadd_imm_s(vb, -1);
                    let lim = env.fb.ins().select(is_floor, vb, vb_minus_1);
                    let keep_looping = env.fb.ins().icmp(lt_cc, va, lim);

                    let cont_loop_blk = env.fb.create_block();
                    let exit_chk_blk = env.fb.create_block();
                    env.fb.set_cold_block(exit_chk_blk);
                    env.fb
                        .ins()
                        .brif(keep_looping, cont_loop_blk, &[], exit_chk_blk, &[]);
                    env.fb.seal_block(cont_loop_blk);
                    env.fb.seal_block(exit_chk_blk);

                    env.fb.switch_to_block(cont_loop_blk);
                    let next_hot = env.fb.ins().iadd_imm_s(va, 1);
                    env.fb.def_var(env.reg_vars[a as usize], next_hot);
                    env.emit_edge_jump(pc, target);

                    env.fb.switch_to_block(exit_chk_blk);
                    let final_inc = env.fb.ins().icmp(lt_cc, va, vb);
                    let next_exit = env.fb.ins().iadd_imm_s(va, 1);
                    let final_val = env.fb.ins().select(final_inc, next_exit, va);
                    env.fb.def_var(env.reg_vars[a as usize], final_val);
                    env.fb.ins().jump(fall_blk, &[]);
                    terminated = true;
                }
                Opcode::JumpTable => {
                    let (_, dst, jt_idx) = dec_ri(ins);
                    let jt = &m.jump_tables[jt_idx as usize];
                    env.add_since((end_pc_excl - last_accounted_pc) as i64);
                    let idx64 = env.fb.use_var(env.reg_vars[dst as usize]);
                    let oob = env
                        .fb
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, idx64, jt.len() as i64);
                    env.emit_leaf_trap_if(oob, TRAP_UNREACHABLE, pc);

                    let def_trap_blk = env.fb.create_block();
                    env.fb.set_cold_block(def_trap_blk);
                    // 对 JumpTable 中所有回边（target <= pc）分配独立去重 Fuel 跳板块（闭环 C-03）
                    let mut back_trampolines: HashMap<usize, Block> = HashMap::new();
                    let mut arm_blocks: Vec<Block> = Vec::with_capacity(jt.len());
                    for &t_u32 in jt {
                        let t = t_u32 as usize;
                        if t <= pc {
                            let tb = *back_trampolines
                                .entry(t)
                                .or_insert_with(|| env.fb.create_block());
                            arm_blocks.push(tb);
                        } else {
                            arm_blocks.push(env.pc_blocks[&t]);
                        }
                    }
                    let def_call = env.fb.func.dfg.block_call(def_trap_blk, &[]);
                    let arm_calls: Vec<_> = arm_blocks
                        .iter()
                        .map(|&b| env.fb.func.dfg.block_call(b, &[]))
                        .collect();
                    let jt_ref = env
                        .fb
                        .create_jump_table(JumpTableData::new(def_call, &arm_calls));
                    let idx32 = env.fb.ins().ireduce(types::I32, idx64);
                    env.fb.ins().br_table(idx32, jt_ref);

                    env.fb.switch_to_block(def_trap_blk);
                    let tc = env.fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
                    let tp = env.fb.ins().iconst(types::I32, pc as i64);
                    env.fb
                        .ins()
                        .jump(env.leaf_trap_blk, &[tc.into(), tp.into()]);

                    for (t, tb) in back_trampolines {
                        env.fb.switch_to_block(tb);
                        env.emit_edge_jump(pc, t);
                    }
                    terminated = true;
                }

                // ---- 6. 栈槽、积类型内存与叶值读写（29） ----
                Opcode::FrameSlotPtr => {
                    let (_, dst, slot_idx) = dec_ri(ins);
                    let slot = func.frame_slots.get(slot_idx as usize).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad FrameSlotPtr at pc={pc}"))
                    })?;
                    let fbase64 = env.cast_u64(env.frame_base_val);
                    let abs_off = env.fb.ins().iadd_imm_u(fbase64, slot.offset as i64);
                    // REGION_STACK == 0，直接编码低 32 位偏移
                    env.fb.def_var(env.reg_vars[dst as usize], abs_off);
                }
                Opcode::FieldMutPtr | Opcode::FieldConstPtr => {
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    let res = env.emit_ptr_add_off(base_v, off24 as u64, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::LoadVal => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let lid = func.reg_types[a as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("LoadVal bad ptr at pc={pc}"))
                    })?;
                    let kind = &m.layouts[lid as usize].kind;
                    let ptr_v = env.fb.use_var(env.reg_vars[a as usize]);
                    env.emit_load_leaf_into(ptr_v, 0, kind, dst, pc)?;
                }
                Opcode::StoreVal => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let lid = func.reg_types[dst as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("StoreVal bad ptr at pc={pc}"))
                    })?;
                    let kind = &m.layouts[lid as usize].kind;
                    let ptr_v = env.fb.use_var(env.reg_vars[dst as usize]);
                    env.emit_store_leaf_from(ptr_v, 0, kind, a, pc)?;
                }
                Opcode::ZeroMem => {
                    let (_, dst, size) = dec_ri(ins);
                    let ptr_v = env.fb.use_var(env.reg_vars[dst as usize]);
                    env.emit_zero_stack_checked(ptr_v, size as usize, pc);
                }
                Opcode::CopyBytes => {
                    let (dst, src, len24) = dec_ptr_off(ins);
                    let dst_v = env.fb.use_var(env.reg_vars[dst as usize]);
                    let src_v = env.fb.use_var(env.reg_vars[src as usize]);
                    env.emit_copy_bytes_checked(dst_v, 0, src_v, 0, len24 as usize, pc);
                }
                Opcode::LoadBoolOff
                | Opcode::LoadI8Off
                | Opcode::LoadI16Off
                | Opcode::LoadI32Off
                | Opcode::LoadI64Off
                | Opcode::LoadU8Off
                | Opcode::LoadU16Off
                | Opcode::LoadU32Off
                | Opcode::LoadU64Off
                | Opcode::LoadI128Off
                | Opcode::LoadStrOff => {
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let kind = match op {
                        Opcode::LoadBoolOff => LayoutKind::Bool,
                        Opcode::LoadI8Off => LayoutKind::Int(IntWidth::I8),
                        Opcode::LoadI16Off => LayoutKind::Int(IntWidth::I16),
                        Opcode::LoadI32Off => LayoutKind::Int(IntWidth::I32),
                        Opcode::LoadI64Off => LayoutKind::Int(IntWidth::I64),
                        Opcode::LoadU8Off => LayoutKind::Int(IntWidth::U8),
                        Opcode::LoadU16Off => LayoutKind::Int(IntWidth::U16),
                        Opcode::LoadU32Off => LayoutKind::Int(IntWidth::U32),
                        Opcode::LoadU64Off => LayoutKind::Int(IntWidth::U64),
                        Opcode::LoadI128Off => LayoutKind::Int(IntWidth::I128),
                        Opcode::LoadStrOff => LayoutKind::Str,
                        _ => unreachable!(),
                    };
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    env.emit_load_leaf_into(base_v, off24 as u64, &kind, dst, pc)?;
                }
                Opcode::StoreBoolOff
                | Opcode::StoreI8Off
                | Opcode::StoreI16Off
                | Opcode::StoreI32Off
                | Opcode::StoreI64Off
                | Opcode::StoreU8Off
                | Opcode::StoreU16Off
                | Opcode::StoreU32Off
                | Opcode::StoreU64Off
                | Opcode::StoreI128Off
                | Opcode::StoreStrOff => {
                    let (val_r, base, off24) = dec_ptr_off(ins);
                    let kind = match op {
                        Opcode::StoreBoolOff => LayoutKind::Bool,
                        Opcode::StoreI8Off => LayoutKind::Int(IntWidth::I8),
                        Opcode::StoreI16Off => LayoutKind::Int(IntWidth::I16),
                        Opcode::StoreI32Off => LayoutKind::Int(IntWidth::I32),
                        Opcode::StoreI64Off => LayoutKind::Int(IntWidth::I64),
                        Opcode::StoreU8Off => LayoutKind::Int(IntWidth::U8),
                        Opcode::StoreU16Off => LayoutKind::Int(IntWidth::U16),
                        Opcode::StoreU32Off => LayoutKind::Int(IntWidth::U32),
                        Opcode::StoreU64Off => LayoutKind::Int(IntWidth::U64),
                        Opcode::StoreI128Off => LayoutKind::Int(IntWidth::I128),
                        Opcode::StoreStrOff => LayoutKind::Str,
                        _ => unreachable!(),
                    };
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    env.emit_store_leaf_from(base_v, off24 as u64, &kind, val_r, pc)?;
                }

                // ---- 7. 原子受检和类型指令（4） ----
                Opcode::ReadTag => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let lid = func.reg_types[a as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("ReadTag bad ptr at pc={pc}"))
                    })?;
                    let lay = &m.layouts[lid as usize];
                    let tb = lay.sum_tag_bytes().unwrap_or(0);
                    let vcnt = lay.sum_variant_count().unwrap_or(0);
                    let base_v = env.fb.use_var(env.reg_vars[a as usize]);
                    let Some(tag) = env.emit_read_sum_tag(base_v, tb, vcnt, pc) else {
                        aborted_early = !is_last;
                        break;
                    };
                    env.fb.def_var(env.reg_vars[dst as usize], tag);
                }
                Opcode::InitVariant => {
                    let (_, dst, var_idx) = dec_ri(ins);
                    let lid = func.reg_types[dst as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("InitVariant bad ptr at pc={pc}"))
                    })?;
                    let lay = &m.layouts[lid as usize];
                    let tb = lay.sum_tag_bytes().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("InitVariant non-sum at pc={pc}"))
                    })?;
                    let ptr_v = env.fb.use_var(env.reg_vars[dst as usize]);
                    env.emit_zero_stack_checked(ptr_v, lay.size as usize, pc);
                    let (addr, _) = env.emit_checked_write_addr(ptr_v, 0, tb as u64, pc);
                    if tb == 1 {
                        let tv = env.fb.ins().iconst(types::I8, var_idx as i64);
                        env.fb.ins().store(env.mem_le, tv, addr, 0);
                    } else {
                        let tv = env.fb.ins().iconst(types::I16, var_idx as i64);
                        env.fb.ins().store(env.mem_le, tv, addr, 0);
                    }
                }
                Opcode::VariantStoreField => {
                    let (src_r, base, var12, fld12) = dec_ptr_var(ins);
                    let sum_lid = func.reg_types[base as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("VariantStoreField bad base at pc={pc}"))
                    })?;
                    let sum_lay = &m.layouts[sum_lid as usize];
                    let tb = sum_lay.sum_tag_bytes().unwrap_or(0);
                    let vcnt = sum_lay.sum_variant_count().unwrap_or(0);
                    let (rel_off, fld_lid) = sum_lay
                        .sum_variant_field(var12 as usize, fld12 as usize)
                        .ok_or_else(|| {
                            JitCompileError::Ineligible(format!(
                                "VariantStoreField bad field ({var12},{fld12}) at pc={pc}"
                            ))
                        })?;
                    let fld_lay = &m.layouts[fld_lid as usize];
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    let Some(cur_tag) = env.emit_read_sum_tag(base_v, tb, vcnt, pc) else {
                        aborted_early = !is_last;
                        break;
                    };
                    let mismatch =
                        env.fb
                            .ins()
                            .icmp_imm_u(IntCC::NotEqual, cur_tag, var12 as i64);
                    env.emit_leaf_trap_if(mismatch, TRAP_UNREACHABLE, pc);

                    if fld_lay.is_leaf() {
                        env.emit_store_leaf_from(base_v, rel_off as u64, &fld_lay.kind, src_r, pc)?;
                    } else {
                        let src_v = env.fb.use_var(env.reg_vars[src_r as usize]);
                        env.emit_copy_bytes_checked(
                            base_v,
                            rel_off as u64,
                            src_v,
                            0,
                            fld_lay.size as usize,
                            pc,
                        );
                    }
                }
                Opcode::VariantLoadField => {
                    let (dst, base, var12, fld12) = dec_ptr_var(ins);
                    let sum_lid = func.reg_types[base as usize].ptr_layout().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("VariantLoadField bad base at pc={pc}"))
                    })?;
                    let sum_lay = &m.layouts[sum_lid as usize];
                    let tb = sum_lay.sum_tag_bytes().unwrap_or(0);
                    let vcnt = sum_lay.sum_variant_count().unwrap_or(0);
                    let (rel_off, fld_lid) = sum_lay
                        .sum_variant_field(var12 as usize, fld12 as usize)
                        .ok_or_else(|| {
                            JitCompileError::Ineligible(format!(
                                "VariantLoadField bad field ({var12},{fld12}) at pc={pc}"
                            ))
                        })?;
                    let fld_lay = &m.layouts[fld_lid as usize];
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    let Some(cur_tag) = env.emit_read_sum_tag(base_v, tb, vcnt, pc) else {
                        aborted_early = !is_last;
                        break;
                    };
                    let mismatch =
                        env.fb
                            .ins()
                            .icmp_imm_u(IntCC::NotEqual, cur_tag, var12 as i64);
                    env.emit_leaf_trap_if(mismatch, TRAP_UNREACHABLE, pc);

                    if fld_lay.is_leaf() {
                        env.emit_load_leaf_into(base_v, rel_off as u64, &fld_lay.kind, dst, pc)?;
                    } else if matches!(func.reg_types[dst as usize], RegTy::ConstPtr(_)) {
                        let proj = env.emit_ptr_add_off(base_v, rel_off as u64, pc);
                        env.fb.def_var(env.reg_vars[dst as usize], proj);
                    } else {
                        let dst_v = env.fb.use_var(env.reg_vars[dst as usize]);
                        env.emit_copy_bytes_checked(
                            dst_v,
                            0,
                            base_v,
                            rel_off as u64,
                            fld_lay.size as usize,
                            pc,
                        );
                    }
                }

                // ---- 8. 数组与切片（9） ----
                Opcode::ArrayAsSlice => {
                    let (dst, base, len24) = dec_ptr_off(ins);
                    let base_v = env.fb.use_var(env.reg_vars[base as usize]);
                    let region = env.fb.ins().ushr_imm_u(base_v, 62);
                    let bad_reg = env.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, region, 1);
                    env.emit_leaf_trap_if(bad_reg, TRAP_UNREACHABLE, pc);
                    let mask32 = env.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
                    let off = env.fb.ins().band(base_v, mask32);
                    let reg_bits = env.fb.ins().ishl_imm_u(region, 62);
                    let len_bits = env
                        .fb
                        .ins()
                        .iconst(types::I64, ((len24 as u64 & 0x3FFF_FFFF) << 32) as i64);
                    let tmp = env.fb.ins().bor(reg_bits, len_bits);
                    let res = env.fb.ins().bor(tmp, off);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::ElemMutPtr | Opcode::ElemConstPtr => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let base_v = env.fb.use_var(env.reg_vars[a as usize]);
                    let idx = env.fb.use_var(env.reg_vars[b as usize]);
                    let region = env.fb.ins().ushr_imm_u(base_v, 62);
                    if !env.valid_region.get(a as usize).copied().unwrap_or(false) {
                        let bad_reg =
                            env.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, region, 1);
                        env.emit_leaf_trap_if(bad_reg, TRAP_UNREACHABLE, pc);
                    }
                    let mask32 = env.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
                    let off = env.fb.ins().band(base_v, mask32);

                    let (len_val, stride) = match func.reg_types[a as usize] {
                        RegTy::Slice(elid) => {
                            let el = &m.layouts[elid as usize];
                            let st = align_up_usize(el.size as usize, (el.align as usize).max(1))
                                .ok_or_else(|| {
                                    JitCompileError::Ineligible(format!("bad slice stride at pc={pc}"))
                                })?;
                            let shifted = env.fb.ins().ushr_imm_u(base_v, 32);
                            let mask30 = env.fb.ins().iconst(types::I64, 0x3FFF_FFFFi64);
                            let slen = env.fb.ins().band(shifted, mask30);
                            (slen, st as u64)
                        }
                        RegTy::MutPtr(lid) | RegTy::ConstPtr(lid) | RegTy::StateView(lid) => {
                            let LayoutKind::Array { cap, stride, .. } = m.layouts[lid as usize].kind
                            else {
                                return Err(JitCompileError::Ineligible(format!(
                                    "ElemPtr non-array at pc={pc}"
                                )));
                            };
                            (env.fb.ins().iconst(types::I64, cap as i64), stride as u64)
                        }
                        _ => {
                            return Err(JitCompileError::Ineligible(format!(
                                "ElemPtr bad reg type at pc={pc}"
                            )));
                        }
                    };

                    let oob = env
                        .fb
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len_val);
                    let oob_blk = env.fb.create_block();
                    let ok_blk = env.fb.create_block();
                    env.fb.set_cold_block(oob_blk);
                    env.fb.ins().brif(oob, oob_blk, &[], ok_blk, &[]);
                    env.fb.seal_block(oob_blk);
                    env.fb.seal_block(ok_blk);

                    env.fb.switch_to_block(oob_blk);
                    env.fb.ins().store(
                        env.mem_trusted,
                        idx,
                        env.ctx_ptr,
                        offset_of!(JitVmCtx, trap_aux0) as i32,
                    );
                    env.fb.ins().store(
                        env.mem_trusted,
                        len_val,
                        env.ctx_ptr,
                        offset_of!(JitVmCtx, trap_aux1) as i32,
                    );
                    let tc = env
                        .fb
                        .ins()
                        .iconst(types::I32, TRAP_INDEX_OUT_OF_BOUNDS as i64);
                    let tp = env.fb.ins().iconst(types::I32, pc as i64);
                    env.fb
                        .ins()
                        .jump(env.leaf_trap_blk, &[tc.into(), tp.into()]);

                    env.fb.switch_to_block(ok_blk);
                    let st_v = env.fb.ins().iconst(types::I64, stride as i64);
                    let delta = env.fb.ins().imul(idx, st_v);
                    let new_off = env.fb.ins().iadd(off, delta);
                    let hi32 = env.fb.ins().ushr_imm_u(new_off, 32);
                    let off_ovf = env.fb.ins().icmp_imm_u(IntCC::NotEqual, hi32, 0);
                    env.emit_leaf_trap_if(off_ovf, TRAP_UNREACHABLE, pc);
                    let reg_bits = env.fb.ins().ishl_imm_u(region, 62);
                    let ptr_res = env.fb.ins().bor(reg_bits, new_off);
                    if env.is_pure_leaf {
                        env.cur_known_ptr_parts.insert(ptr_res, (region, new_off));
                    }
                    env.fb.def_var(env.reg_vars[dst as usize], ptr_res);
                }
                Opcode::SliceLen => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    if !env.valid_region.get(a as usize).copied().unwrap_or(false) {
                        let region = env.fb.ins().ushr_imm_u(va, 62);
                        let bad = env.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, region, 1);
                        env.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);
                    }
                    let shifted = env.fb.ins().ushr_imm_u(va, 32);
                    let mask30 = env.fb.ins().iconst(types::I64, 0x3FFF_FFFFi64);
                    let len = env.fb.ins().band(shifted, mask30);
                    env.fb.def_var(env.reg_vars[dst as usize], len);
                }
                Opcode::SliceSub => {
                    // 越界返回 OPT_SLICE_NONE，绝不抛 TRAP_INDEX_OUT_OF_BOUNDS（闭环 M-02）
                    let (_, dst, a, b) = dec_rrr(ins);
                    let RegTy::Slice(elid) = func.reg_types[a as usize] else {
                        return Err(JitCompileError::Ineligible(format!(
                            "SliceSub non-slice at pc={pc}"
                        )));
                    };
                    let el = &m.layouts[elid as usize];
                    let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
                        .ok_or_else(|| {
                            JitCompileError::Ineligible(format!("bad SliceSub stride at pc={pc}"))
                        })?;
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let start = env.fb.use_var(env.reg_vars[b as usize]);
                    let end = env.fb.use_var(env.reg_vars[(b + 1) as usize]);

                    let region = env.fb.ins().ushr_imm_u(va, 62);
                    let bad = env.fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, region, 1);
                    env.emit_leaf_trap_if(bad, TRAP_UNREACHABLE, pc);

                    let shifted = env.fb.ins().ushr_imm_u(va, 32);
                    let mask30 = env.fb.ins().iconst(types::I64, 0x3FFF_FFFFi64);
                    let len = env.fb.ins().band(shifted, mask30);
                    let mask32 = env.fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
                    let off = env.fb.ins().band(va, mask32);

                    let c1 = env.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, start, end);
                    let c2 = env.fb.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, len);
                    let in_bounds = env.fb.ins().band(c1, c2);

                    let some_blk = env.fb.create_block();
                    let none_blk = env.fb.create_block();
                    let merge_blk = env.fb.create_block();
                    env.fb.append_block_param(merge_blk, types::I64);
                    env.fb.ins().brif(in_bounds, some_blk, &[], none_blk, &[]);

                    env.fb.switch_to_block(some_blk);
                    let st_v = env.fb.ins().iconst(types::I64, stride as i64);
                    let delta = env.fb.ins().imul(start, st_v);
                    let new_off = env.fb.ins().iadd(off, delta);
                    let ovf = env
                        .fb
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThan, new_off, 0xFFFF_FFFFi64);
                    env.emit_leaf_trap_if(ovf, TRAP_UNREACHABLE, pc);
                    let new_len = env.fb.ins().isub(end, start);
                    let reg_bits = env.fb.ins().ishl_imm_u(region, 62);
                    let len_bits = env.fb.ins().ishl_imm_u(new_len, 32);
                    let tmp = env.fb.ins().bor(reg_bits, len_bits);
                    let sl = env.fb.ins().bor(tmp, new_off);
                    env.fb.ins().jump(merge_blk, &[sl.into()]);

                    env.fb.switch_to_block(none_blk);
                    let none_v = env.fb.ins().iconst(types::I64, OPT_SLICE_NONE as i64);
                    env.fb.ins().jump(merge_blk, &[none_v.into()]);

                    env.fb.switch_to_block(merge_blk);
                    let res = env.fb.block_params(merge_blk)[0];
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::OptSliceNone => {
                    let (_, dst, _) = dec_ri(ins);
                    let v = env.fb.ins().iconst(types::I64, OPT_SLICE_NONE as i64);
                    env.fb.def_var(env.reg_vars[dst as usize], v);
                }
                Opcode::OptSliceSome => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    env.fb.def_var(env.reg_vars[dst as usize], va);
                }
                Opcode::OptSliceIsSome => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let top2 = env.fb.ins().ushr_imm_u(va, 62);
                    let c = env.fb.ins().icmp_imm_u(IntCC::NotEqual, top2, 3);
                    let res = env.fb.ins().uextend(types::I64, c);
                    env.fb.def_var(env.reg_vars[dst as usize], res);
                }
                Opcode::OptSliceUnwrap => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    let top2 = env.fb.ins().ushr_imm_u(va, 62);
                    let is_none = env.fb.ins().icmp_imm_u(IntCC::Equal, top2, 3);
                    env.emit_leaf_trap_if(is_none, TRAP_UNREACHABLE, pc);
                    env.fb.def_var(env.reg_vars[dst as usize], va);
                }

                // ---- 9. 不透明容器 FixedStr & RingBuf（14） ----
                Opcode::FixedStrFromStr
                | Opcode::FixedStrFromAscii
                | Opcode::FixedStrLen
                | Opcode::FixedStrByteAt
                | Opcode::FixedStrToUpper
                | Opcode::FixedStrEqStr
                | Opcode::RingBufLen
                | Opcode::RingBufGet
                | Opcode::RingBufLast
                | Opcode::RingBufPushOverwrite
                | Opcode::RingBufTryPush
                | Opcode::RingBufPopFront
                | Opcode::RingBufClear
                | Opcode::RingBufElemConstPtr => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let writes_reg = matches!(
                        op,
                        Opcode::FixedStrLen
                            | Opcode::FixedStrEqStr
                            | Opcode::RingBufLen
                            | Opcode::RingBufTryPush
                            | Opcode::RingBufElemConstPtr
                    );
                    let uses_dst_ptr = matches!(
                        op,
                        Opcode::FixedStrFromStr
                            | Opcode::FixedStrFromAscii
                            | Opcode::FixedStrByteAt
                            | Opcode::FixedStrToUpper
                            | Opcode::RingBufGet
                            | Opcode::RingBufLast
                            | Opcode::RingBufPushOverwrite
                            | Opcode::RingBufPopFront
                    );
                    let uses_b = matches!(
                        op,
                        Opcode::FixedStrByteAt
                            | Opcode::FixedStrEqStr
                            | Opcode::RingBufGet
                            | Opcode::RingBufPushOverwrite
                            | Opcode::RingBufTryPush
                            | Opcode::RingBufElemConstPtr
                    );
                    let dst_lid = if uses_dst_ptr {
                        func.reg_types[dst as usize].ptr_layout().unwrap_or(0)
                    } else {
                        0
                    };
                    let a_lid = func.reg_types[a as usize].ptr_layout().unwrap_or(0);
                    let b_is_i128 = matches!(
                        op,
                        Opcode::RingBufPushOverwrite | Opcode::RingBufTryPush
                    ) && matches!(func.reg_types.get(b as usize), Some(RegTy::I128Lo));

                    let args_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_4_slot, 0);
                    let z = env.fb.ins().iconst(types::I64, 0);
                    let dst_v = if uses_dst_ptr {
                        env.fb.use_var(env.reg_vars[dst as usize])
                    } else {
                        z
                    };
                    let a_v = env.fb.use_var(env.reg_vars[a as usize]);
                    let b_lo = if uses_b {
                        env.fb.use_var(env.reg_vars[b as usize])
                    } else {
                        z
                    };
                    let b_hi = if b_is_i128 {
                        env.fb.use_var(env.reg_vars[(b + 1) as usize])
                    } else {
                        z
                    };
                    env.fb.ins().store(env.mem_trusted, dst_v, args_addr, 0);
                    env.fb.ins().store(env.mem_trusted, a_v, args_addr, 8);
                    env.fb.ins().store(env.mem_trusted, b_lo, args_addr, 16);
                    env.fb.ins().store(env.mem_trusted, b_hi, args_addr, 24);

                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, container_op));
                    let op_v = env.fb.ins().iconst(types::I32, (op as u32) as i64);
                    let dl_v = env.fb.ins().iconst(types::I32, dst_lid as i64);
                    let al_v = env.fb.ins().iconst(types::I32, a_lid as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.container_op,
                        fn_ptr,
                        &[env.ctx_ptr, op_v, dl_v, al_v, args_addr, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if writes_reg {
                        let out_v = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[dst as usize], out_v);
                    }
                }
                Opcode::LayoutDebug
                | Opcode::LayoutToJson
                | Opcode::LayoutFromJson
                | Opcode::LayoutToBytes
                | Opcode::LayoutFromBytes
                | Opcode::StrConcat => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let writes_reg = matches!(
                        op,
                        Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::StrConcat
                    );
                    let z = env.fb.ins().iconst(types::I64, 0);
                    let dst_v = if writes_reg {
                        z
                    } else {
                        env.fb.use_var(env.reg_vars[dst as usize])
                    };
                    let a_is_unit = matches!(
                        op,
                        Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
                    ) && matches!(
                        env.m.layouts.get(b as usize).map(|l| &l.kind),
                        Some(jian_vm::layout::LayoutKind::Unit)
                    );
                    let a_lo = if a_is_unit {
                        z
                    } else {
                        env.fb.use_var(env.reg_vars[a as usize])
                    };
                    let a_is_i128 = !a_is_unit
                        && matches!(
                            op,
                            Opcode::LayoutDebug | Opcode::LayoutToJson | Opcode::LayoutToBytes
                        )
                        && matches!(func.reg_types.get(a as usize), Some(RegTy::I128Lo));
                    let third = if op == Opcode::StrConcat {
                        env.fb.use_var(env.reg_vars[b as usize])
                    } else if a_is_i128 {
                        env.fb.use_var(env.reg_vars[(a + 1) as usize])
                    } else {
                        z
                    };
                    let dst_lid = if writes_reg {
                        0u64
                    } else {
                        func.reg_types[dst as usize].ptr_layout().unwrap_or(0) as u64
                    };
                    let dl_v = env.fb.ins().iconst(types::I64, dst_lid as i64);

                    let args_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_4_slot, 0);
                    env.fb.ins().store(env.mem_trusted, dst_v, args_addr, 0);
                    env.fb.ins().store(env.mem_trusted, a_lo, args_addr, 8);
                    env.fb.ins().store(env.mem_trusted, third, args_addr, 16);
                    env.fb.ins().store(env.mem_trusted, dl_v, args_addr, 24);

                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, derive_or_str_op));
                    let op_aux = (((op as u32) << 8) | (aux as u32)) as i64;
                    let op_aux_v = env.fb.ins().iconst(types::I32, op_aux);
                    let lid_v = env.fb.ins().iconst(
                        types::I32,
                        if op == Opcode::StrConcat { 0 } else { b as i64 },
                    );
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.derive_or_str_op,
                        fn_ptr,
                        &[env.ctx_ptr, op_aux_v, lid_v, args_addr, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if writes_reg {
                        let out_v = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[dst as usize], out_v);
                    }
                }
                Opcode::StrOp => {
                    let (sub, dst, a, b) = dec_rrr(ins);
                    let kind = StrOpKind::from_u8(sub).ok_or_else(|| {
                        JitCompileError::Backend(format!("invalid StrOp sub={sub}"))
                    })?;
                    env.add_since((pc - last_accounted_pc + 1) as i64);
                    env.emit_charge_fuel_inline(pc);
                    last_accounted_pc = pc + 1;

                    let writes_opt = kind.writes_option_ptr();
                    let z = env.fb.ins().iconst(types::I64, 0);
                    let dst_v = if writes_opt {
                        env.fb.use_var(env.reg_vars[dst as usize])
                    } else {
                        z
                    };
                    let opt_lid = if writes_opt {
                        func.reg_types[dst as usize].ptr_layout().unwrap_or(0)
                    } else {
                        0
                    };
                    let a_v = env.fb.use_var(env.reg_vars[a as usize]);
                    let b_v = if matches!(kind, StrOpKind::Len | StrOpKind::IsEmpty | StrOpKind::Trim)
                    {
                        z
                    } else {
                        env.fb.use_var(env.reg_vars[b as usize])
                    };
                    let b1_v = if kind.uses_b_pair() {
                        env.fb.use_var(env.reg_vars[(b + 1) as usize])
                    } else {
                        z
                    };

                    let args_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_4_slot, 0);
                    env.fb.ins().store(env.mem_trusted, dst_v, args_addr, 0);
                    env.fb.ins().store(env.mem_trusted, a_v, args_addr, 8);
                    env.fb.ins().store(env.mem_trusted, b_v, args_addr, 16);
                    env.fb.ins().store(env.mem_trusted, b1_v, args_addr, 24);

                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, derive_or_str_op));
                    let op_aux = (((Opcode::StrOp as u32) << 8) | (sub as u32)) as i64;
                    let op_aux_v = env.fb.ins().iconst(types::I32, op_aux);
                    let lid_v = env.fb.ins().iconst(types::I32, opt_lid as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.derive_or_str_op,
                        fn_ptr,
                        &[env.ctx_ptr, op_aux_v, lid_v, args_addr, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if !writes_opt {
                        let out_v = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[dst as usize], out_v);
                    }
                }

                // ---- 9B. `std::hot` 隔离托管堆指令（v0.4: 0xB0..=0xBB） ----
                Opcode::HotNew
                | Opcode::HotClone
                | Opcode::HotCloneAgg
                | Opcode::HotLen
                | Opcode::HotClear
                | Opcode::HotStrBufOp
                | Opcode::HotListOp
                | Opcode::HotMapOp
                | Opcode::HotSetOp
                | Opcode::HotJsonOp
                | Opcode::HotEq
                | Opcode::HotGcSafepoint => {
                    env.add_since((pc - last_accounted_pc + 1) as i64);
                    env.emit_charge_fuel_inline(pc);
                    last_accounted_pc = pc + 1;
                    env.emit_flush_hot_handles();

                    let slot = env.scratch_args_slot.ok_or_else(|| {
                        JitCompileError::Backend("missing scratch_args_slot for Hot* op".to_string())
                    })?;
                    let args_addr = env.fb.ins().stack_addr(env.ptr_ty, slot, 0);
                    let z64 = env.fb.ins().iconst(types::I64, 0);
                    let mut arg_vals = [z64; 6];
                    let mut extra_u32 = 0u32;
                    let mut writes_reg: Option<u16> = None;

                    let aux_u8 = match op {
                        Opcode::HotGcSafepoint => 0u8,
                        Opcode::HotNew => {
                            let (sub, dst, a, _) = dec_rrr(ins);
                            let kind = HotNewKind::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotNew sub={sub}"))
                            })?;
                            extra_u32 = func.reg_types[dst as usize].hot_layout().ok_or_else(|| {
                                JitCompileError::Ineligible(format!("HotNew dst not HotHandle at pc={pc}"))
                            })?;
                            // 仅按构造子种类判定是否消费源寄存器 `a`（`r0` 亦为合法入参寄存器）。
                            let has_arg = matches!(
                                kind,
                                HotNewKind::StrBufWithCap
                                    | HotNewKind::StrBufFromStr
                                    | HotNewKind::ListWithCap
                                    | HotNewKind::JsonBool
                                    | HotNewKind::JsonInt
                                    | HotNewKind::JsonStr
                            );
                            arg_vals[0] = if has_arg {
                                env.fb.use_var(env.reg_vars[a as usize])
                            } else {
                                z64
                            };
                            writes_reg = Some(dst);
                            sub
                        }
                        Opcode::HotClone => {
                            let (aux, dst, src, _) = dec_rrr(ins);
                            arg_vals[0] = env.fb.use_var(env.reg_vars[src as usize]);
                            writes_reg = Some(dst);
                            aux
                        }
                        Opcode::HotCloneAgg => {
                            let (aux, dst_ptr, src_ptr, _) = dec_rrr(ins);
                            extra_u32 = func.reg_types[dst_ptr as usize]
                                .ptr_layout()
                                .ok_or_else(|| {
                                    JitCompileError::Ineligible(format!(
                                        "HotCloneAgg dst not ptr at pc={pc}"
                                    ))
                                })?;
                            arg_vals[0] = env.fb.use_var(env.reg_vars[dst_ptr as usize]);
                            arg_vals[1] = env.fb.use_var(env.reg_vars[src_ptr as usize]);
                            aux
                        }
                        Opcode::HotLen => {
                            let (aux, dst, handle, _) = dec_rrr(ins);
                            arg_vals[0] = env.fb.use_var(env.reg_vars[handle as usize]);
                            writes_reg = Some(dst);
                            aux
                        }
                        Opcode::HotClear => {
                            let (aux, _, handle, _) = dec_rrr(ins);
                            arg_vals[0] = env.fb.use_var(env.reg_vars[handle as usize]);
                            aux
                        }
                        Opcode::HotStrBufOp => {
                            let (sub, dst, handle, arg) = dec_rrr(ins);
                            let sop = HotStrBufOp::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotStrBufOp sub={sub}"))
                            })?;
                            arg_vals[0] = env.fb.use_var(env.reg_vars[handle as usize]);
                            match sop {
                                HotStrBufOp::PushStr | HotStrBufOp::PushByte => {
                                    arg_vals[1] = env.fb.use_var(env.reg_vars[arg as usize]);
                                }
                                HotStrBufOp::AsStr => {
                                    writes_reg = Some(dst);
                                }
                            }
                            sub
                        }
                        Opcode::HotListOp => {
                            let (sub, dst_or_val, handle, arg) = dec_rrr(ins);
                            let lop = HotListOp::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotListOp sub={sub}"))
                            })?;
                            let hlid = func.reg_types[handle as usize]
                                .hot_layout()
                                .ok_or_else(|| {
                                    JitCompileError::Ineligible(format!(
                                        "HotListOp handle not HotHandle at pc={pc}"
                                    ))
                                })?;
                            let elem_lid = match m.layouts.get(hlid as usize).map(|l| &l.kind) {
                                Some(&LayoutKind::HotList { elem_layout }) => elem_layout,
                                _ => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotListOp bad layout at pc={pc}"
                                    )))
                                }
                            };
                            let elem_is_i128 = matches!(
                                m.layouts.get(elem_lid as usize).map(|l| &l.kind),
                                Some(LayoutKind::Int(IntWidth::I128))
                            );
                            let elem_is_unit = matches!(
                                m.layouts.get(elem_lid as usize).map(|l| &l.kind),
                                Some(LayoutKind::Unit)
                            );
                            let h = env.fb.use_var(env.reg_vars[handle as usize]);
                            match lop {
                                HotListOp::Push => {
                                    extra_u32 = hlid;
                                    arg_vals[0] = h;
                                    arg_vals[1] = if elem_is_unit {
                                        z64
                                    } else {
                                        env.fb.use_var(env.reg_vars[arg as usize])
                                    };
                                    arg_vals[2] = if elem_is_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    } else {
                                        z64
                                    };
                                }
                                HotListOp::Pop => {
                                    extra_u32 = func.reg_types[dst_or_val as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotListOp::Pop dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst_or_val as usize]);
                                    arg_vals[1] = h;
                                }
                                HotListOp::Get => {
                                    extra_u32 = func.reg_types[dst_or_val as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotListOp::Get dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst_or_val as usize]);
                                    arg_vals[1] = h;
                                    arg_vals[2] = env.fb.use_var(env.reg_vars[arg as usize]);
                                }
                                HotListOp::Set => {
                                    extra_u32 = hlid;
                                    arg_vals[0] = h;
                                    arg_vals[1] = env.fb.use_var(env.reg_vars[arg as usize]);
                                    arg_vals[2] = if elem_is_unit {
                                        z64
                                    } else {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    };
                                    arg_vals[3] = if elem_is_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 2) as usize])
                                    } else {
                                        z64
                                    };
                                    writes_reg = Some(dst_or_val);
                                }
                            }
                            sub
                        }
                        Opcode::HotMapOp => {
                            let (sub, dst, handle, arg) = dec_rrr(ins);
                            let mop = HotMapOp::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotMapOp sub={sub}"))
                            })?;
                            let hlid = func.reg_types[handle as usize]
                                .hot_layout()
                                .ok_or_else(|| {
                                    JitCompileError::Ineligible(format!(
                                        "HotMapOp handle not HotHandle at pc={pc}"
                                    ))
                                })?;
                            let (key_lid, val_lid) = match m.layouts.get(hlid as usize).map(|l| &l.kind) {
                                Some(&LayoutKind::HotMap { key_layout, val_layout }) => {
                                    (key_layout, val_layout)
                                }
                                _ => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotMapOp bad layout at pc={pc}"
                                    )))
                                }
                            };
                            let (k_slots, k_i128) = match m.layouts.get(key_lid as usize).map(|l| &l.kind) {
                                Some(LayoutKind::Unit) => (0u16, false),
                                Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                                Some(_) => (1u16, false),
                                None => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotMapOp bad key layout at pc={pc}"
                                    )))
                                }
                            };
                            let (v_slots, v_i128) = match m.layouts.get(val_lid as usize).map(|l| &l.kind) {
                                Some(LayoutKind::Unit) => (0u16, false),
                                Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                                Some(_) => (1u16, false),
                                None => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotMapOp bad val layout at pc={pc}"
                                    )))
                                }
                            };
                            let h = env.fb.use_var(env.reg_vars[handle as usize]);
                            match mop {
                                HotMapOp::Insert => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotMapOp::Insert dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst as usize]);
                                    arg_vals[1] = h;
                                    arg_vals[2] = if k_slots > 0 {
                                        env.fb.use_var(env.reg_vars[arg as usize])
                                    } else {
                                        z64
                                    };
                                    arg_vals[3] = if k_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    } else {
                                        z64
                                    };
                                    let v_base = arg + k_slots;
                                    arg_vals[4] = if v_slots > 0 {
                                        env.fb.use_var(env.reg_vars[v_base as usize])
                                    } else {
                                        z64
                                    };
                                    arg_vals[5] = if v_i128 {
                                        env.fb.use_var(env.reg_vars[(v_base + 1) as usize])
                                    } else {
                                        z64
                                    };
                                }
                                HotMapOp::Get | HotMapOp::Remove => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotMapOp::Get/Remove dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst as usize]);
                                    arg_vals[1] = h;
                                    arg_vals[2] = if k_slots > 0 {
                                        env.fb.use_var(env.reg_vars[arg as usize])
                                    } else {
                                        z64
                                    };
                                    arg_vals[3] = if k_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    } else {
                                        z64
                                    };
                                }
                                HotMapOp::ContainsKey => {
                                    extra_u32 = hlid;
                                    arg_vals[0] = h;
                                    arg_vals[1] = if k_slots > 0 {
                                        env.fb.use_var(env.reg_vars[arg as usize])
                                    } else {
                                        z64
                                    };
                                    arg_vals[2] = if k_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    } else {
                                        z64
                                    };
                                    writes_reg = Some(dst);
                                }
                                HotMapOp::Keys => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .hot_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotMapOp::Keys dst not HotHandle at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = h;
                                    writes_reg = Some(dst);
                                }
                            }
                            sub
                        }
                        Opcode::HotSetOp => {
                            let (sub, dst, handle, arg) = dec_rrr(ins);
                            let sop = HotSetOp::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotSetOp sub={sub}"))
                            })?;
                            let hlid = func.reg_types[handle as usize]
                                .hot_layout()
                                .ok_or_else(|| {
                                    JitCompileError::Ineligible(format!(
                                        "HotSetOp handle not HotHandle at pc={pc}"
                                    ))
                                })?;
                            let elem_lid = match m.layouts.get(hlid as usize).map(|l| &l.kind) {
                                Some(&LayoutKind::HotSet { elem_layout }) => elem_layout,
                                _ => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotSetOp bad layout at pc={pc}"
                                    )))
                                }
                            };
                            let (e_slots, e_i128) = match m.layouts.get(elem_lid as usize).map(|l| &l.kind) {
                                Some(LayoutKind::Unit) => (0u16, false),
                                Some(LayoutKind::Int(IntWidth::I128)) => (2u16, true),
                                Some(_) => (1u16, false),
                                None => {
                                    return Err(JitCompileError::Ineligible(format!(
                                        "HotSetOp bad elem layout at pc={pc}"
                                    )))
                                }
                            };
                            let h = env.fb.use_var(env.reg_vars[handle as usize]);
                            match sop {
                                HotSetOp::Insert | HotSetOp::Contains | HotSetOp::Remove => {
                                    extra_u32 = hlid;
                                    arg_vals[0] = h;
                                    arg_vals[1] = if e_slots > 0 {
                                        env.fb.use_var(env.reg_vars[arg as usize])
                                    } else {
                                        z64
                                    };
                                    arg_vals[2] = if e_i128 {
                                        env.fb.use_var(env.reg_vars[(arg + 1) as usize])
                                    } else {
                                        z64
                                    };
                                    writes_reg = Some(dst);
                                }
                                HotSetOp::ToList => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .hot_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotSetOp::ToList dst not HotHandle at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = h;
                                    writes_reg = Some(dst);
                                }
                            }
                            sub
                        }
                        Opcode::HotJsonOp => {
                            let (sub, dst, handle_or_str, arg) = dec_rrr(ins);
                            let jop = HotJsonOp::from_u8(sub).ok_or_else(|| {
                                JitCompileError::Ineligible(format!("bad HotJsonOp sub={sub}"))
                            })?;
                            let v0 = env.fb.use_var(env.reg_vars[handle_or_str as usize]);
                            match jop {
                                HotJsonOp::Parse | HotJsonOp::DecimalStr => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotJsonOp::Parse dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = v0;
                                    arg_vals[1] = env.fb.use_var(env.reg_vars[dst as usize]);
                                }
                                HotJsonOp::Stringify | HotJsonOp::IsNull => {
                                    arg_vals[0] = v0;
                                    writes_reg = Some(dst);
                                }
                                HotJsonOp::AsBool
                                | HotJsonOp::AsI64
                                | HotJsonOp::AsDecimalStr
                                | HotJsonOp::AsStr => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotJsonOp::As* dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst as usize]);
                                    arg_vals[1] = v0;
                                }
                                HotJsonOp::GetIndex | HotJsonOp::GetField => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .ptr_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotJsonOp::Get* dst not ptr at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = env.fb.use_var(env.reg_vars[dst as usize]);
                                    arg_vals[1] = v0;
                                    arg_vals[2] = env.fb.use_var(env.reg_vars[arg as usize]);
                                }
                                HotJsonOp::Push | HotJsonOp::RemoveField => {
                                    arg_vals[0] = v0;
                                    arg_vals[1] = env.fb.use_var(env.reg_vars[arg as usize]);
                                    writes_reg = Some(dst);
                                }
                                HotJsonOp::SetField => {
                                    arg_vals[0] = v0;
                                    arg_vals[1] = env.fb.use_var(env.reg_vars[arg as usize]);
                                    arg_vals[2] = env.fb.use_var(env.reg_vars[(arg + 1) as usize]);
                                    writes_reg = Some(dst);
                                }
                                HotJsonOp::Keys => {
                                    extra_u32 = func.reg_types[dst as usize]
                                        .hot_layout()
                                        .ok_or_else(|| {
                                            JitCompileError::Ineligible(format!(
                                                "HotJsonOp::Keys dst not HotHandle at pc={pc}"
                                            ))
                                        })?;
                                    arg_vals[0] = v0;
                                    writes_reg = Some(dst);
                                }
                            }
                            sub
                        }
                        Opcode::HotEq => {
                            let (aux, dst, a, b) = dec_rrr(ins);
                            arg_vals[0] = env.fb.use_var(env.reg_vars[a as usize]);
                            arg_vals[1] = env.fb.use_var(env.reg_vars[b as usize]);
                            writes_reg = Some(dst);
                            aux
                        }
                        _ => 0u8,
                    };

                    for (idx, av) in arg_vals.iter().enumerate() {
                        env.fb
                            .ins()
                            .store(env.mem_trusted, *av, args_addr, (idx * 8) as i32);
                    }
                    let out_addr = env.fb.ins().stack_addr(env.ptr_ty, env.scratch_out_slot, 0);
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, hot_heap_op));
                    let op_aux = (((op as u32) << 8) | (aux_u8 as u32)) as i64;
                    let op_aux_v = env.fb.ins().iconst(types::I32, op_aux);
                    let extra_v = env.fb.ins().iconst(types::I32, extra_u32 as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.hot_heap_op,
                        fn_ptr,
                        &[env.ctx_ptr, op_aux_v, extra_v, args_addr, out_addr, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                    if let Some(d) = writes_reg {
                        let out_v = env.fb.ins().load(types::I64, env.mem_trusted, out_addr, 0);
                        env.fb.def_var(env.reg_vars[d as usize], out_v);
                    }
                }

                // ---- 10. 调用、效应、处理器、返回、陷阱与无栈协程（11） ----
                Opcode::Call => {
                    let (dst, arg_base, callee_id) = dec_call(ins);
                    // 闭环 C-03：精确刷入 [last_accounted_pc..=pc] 步数并执行 Call 前安全点 Fuel 扣费
                    env.add_since((pc - last_accounted_pc + 1) as i64);
                    env.emit_charge_fuel_inline(pc);
                    last_accounted_pc = pc + 1;
                    env.emit_flush_hot_handles();
                    env.emit_call(dst, arg_base, callee_id, pc)?;
                }
                Opcode::EffectCall => {
                    let (dst, arg_base, site_id) = dec_call(ins);
                    env.emit_flush_hot_handles();
                    env.emit_effect_call(dst, arg_base, site_id, pc)?;
                }
                Opcode::PushHandler => {
                    let (_, arg_base, hid) = dec_call(ins);
                    let cslots = m
                        .effect_handlers
                        .get(hid as usize)
                        .ok_or_else(|| {
                            JitCompileError::Ineligible(format!("bad PushHandler hid {hid}"))
                        })?
                        .capture_reg_tys
                        .len();
                    let caps_addr = if cslots > 0 {
                        let slot = env.scratch_args_slot.ok_or_else(|| {
                            JitCompileError::Backend("missing args slot for PushHandler".to_string())
                        })?;
                        let addr = env.fb.ins().stack_addr(env.ptr_ty, slot, 0);
                        for k in 0..cslots {
                            let v = env.fb.use_var(env.reg_vars[arg_base as usize + k]);
                            env.fb.ins().store(env.mem_trusted, v, addr, (k * 8) as i32);
                        }
                        addr
                    } else {
                        env.fb.ins().iconst(env.ptr_ty, 0)
                    };
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, push_handler));
                    let hid_v = env.fb.ins().iconst(types::I32, hid as i64);
                    let cs_v = env.fb.ins().iconst(types::I32, cslots as i64);
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env.fb.ins().call_indirect(
                        env.sigs.push_handler,
                        fn_ptr,
                        &[env.ctx_ptr, hid_v, caps_addr, cs_v, pc_v],
                    );
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                }
                Opcode::PopHandler => {
                    let fn_ptr = env.load_rt_fn(offset_of!(JitRtTable, pop_handler));
                    let pc_v = env.fb.ins().iconst(types::I32, pc as i64);
                    let call = env
                        .fb
                        .ins()
                        .call_indirect(env.sigs.pop_handler, fn_ptr, &[env.ctx_ptr, pc_v]);
                    let code_r = env.fb.inst_results(call)[0];
                    env.emit_check_leaf_rt_code(code_r, pc);
                }
                Opcode::Ret => {
                    let (_, _, a, _) = dec_rrr(ins);
                    if env.is_coro {
                        // 闭环 C-03：将含 Ret 自身在内的步数写回 coro_since_safepoint 带回父协程帧
                        env.add_since((pc - last_accounted_pc + 1) as i64);
                        let cur_since = env.fb.use_var(env.v_since);
                        env.fb.ins().store(
                            env.mem_trusted,
                            cur_since,
                            env.ctx_ptr,
                            offset_of!(JitVmCtx, coro_since_safepoint) as i32,
                        );
                    }
                    let va = env.fb.use_var(env.reg_vars[a as usize]);
                    env.fb.ins().store(env.mem_trusted, va, env.ret_out_ptr, 0);
                    let ok = env.fb.ins().iconst(types::I32, EXEC_OK as i64);
                    env.fb.ins().jump(env.ret_epilogue_blk, &[ok.into()]);
                    terminated = true;
                }
                Opcode::RetI128 => {
                    let (_, _, a, _) = dec_rrr(ins);
                    if env.is_coro {
                        env.add_since((pc - last_accounted_pc + 1) as i64);
                        let cur_since = env.fb.use_var(env.v_since);
                        env.fb.ins().store(
                            env.mem_trusted,
                            cur_since,
                            env.ctx_ptr,
                            offset_of!(JitVmCtx, coro_since_safepoint) as i32,
                        );
                    }
                    let lo = env.fb.use_var(env.reg_vars[a as usize]);
                    let hi = env.fb.use_var(env.reg_vars[(a + 1) as usize]);
                    env.fb.ins().store(env.mem_trusted, lo, env.ret_out_ptr, 0);
                    env.fb.ins().store(env.mem_trusted, hi, env.ret_out_ptr, 8);
                    let ok = env.fb.ins().iconst(types::I32, EXEC_OK as i64);
                    env.fb.ins().jump(env.ret_epilogue_blk, &[ok.into()]);
                    terminated = true;
                }
                Opcode::RetVoid => {
                    if env.is_coro {
                        env.add_since((pc - last_accounted_pc + 1) as i64);
                        let cur_since = env.fb.use_var(env.v_since);
                        env.fb.ins().store(
                            env.mem_trusted,
                            cur_since,
                            env.ctx_ptr,
                            offset_of!(JitVmCtx, coro_since_safepoint) as i32,
                        );
                    }
                    let z = env.fb.ins().iconst(types::I64, 0);
                    env.fb.ins().store(env.mem_trusted, z, env.ret_out_ptr, 0);
                    let ok = env.fb.ins().iconst(types::I32, EXEC_OK as i64);
                    env.fb.ins().jump(env.ret_epilogue_blk, &[ok.into()]);
                    terminated = true;
                }
                Opcode::Trap => {
                    let (_, _, kind_raw) = dec_ri(ins);
                    let tc = env
                        .fb
                        .ins()
                        .iconst(types::I32, trap_kind_to_jit_code(kind_raw) as i64);
                    let tp = env.fb.ins().iconst(types::I32, pc as i64);
                    env.fb
                        .ins()
                        .jump(env.leaf_trap_blk, &[tc.into(), tp.into()]);
                    terminated = true;
                }
                Opcode::AssertTrue => {
                    let (_, dst, kind_raw) = dec_ri(ins);
                    let v = env.fb.use_var(env.reg_vars[dst as usize]);
                    let failed = env.fb.ins().icmp_imm_u(IntCC::Equal, v, 0);
                    env.emit_leaf_trap_if(failed, trap_kind_to_jit_code(kind_raw), pc);
                }
                Opcode::AwaitEffect | Opcode::AwaitCall => {
                    // 闭环 C-03：仅计入 pc 之前未结步数（不含 pc 本身），交由 drive_coro 单点 +1 扣费
                    env.emit_coro_suspend_at(pc, (pc - last_accounted_pc) as i64)?;
                    terminated = true;
                }
            }

            env.update_local_consts(func, ins, op);
            if terminated {
                break;
            }
            if is_last {
                env.add_since((end_pc_excl - last_accounted_pc) as i64);
                if let Some(&next_blk) = env.pc_blocks.get(&end_pc_excl) {
                    env.fb.ins().jump(next_blk, &[]);
                } else {
                    let tc = env.fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
                    let tp = env.fb.ins().iconst(types::I32, pc as i64);
                    env.fb
                        .ins()
                        .jump(env.leaf_trap_blk, &[tc.into(), tp.into()]);
                }
            }
        }
        if !aborted_early {
            block_out_const_i64.insert(start_pc, env.const_i64.clone());
            block_out_const_u64.insert(start_pc, env.const_u64.clone());
            if env.is_pure_leaf {
                if !env.cur_checked_reads.is_empty() {
                    block_out_checked_reads.insert(start_pc, env.cur_checked_reads.clone());
                }
                if !env.cur_known_ptr_parts.is_empty() {
                    block_out_known_parts.insert(start_pc, env.cur_known_ptr_parts.clone());
                }
            }
        }
    }

    env.fb.seal_all_blocks();
    env.fb.finalize(target_cfg);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_magic_sdiv(n: i64, d: i64) -> i64 {
        if d == 1 {
            return n;
        }
        if (d as u64).is_power_of_two() {
            let k = d.trailing_zeros();
            let sign = n >> 63;
            let bias = ((sign as u64) >> (64 - k)) as i64;
            return n.wrapping_add(bias) >> k;
        }
        let (m, shift, add_n) = compute_magic_sdiv_i64(d);
        let mut q = (((n as i128) * (m as i128)) >> 64) as i64;
        if add_n {
            q = q.wrapping_add(n);
        }
        if shift > 0 {
            q >>= shift;
        }
        q.wrapping_add(((q as u64) >> 63) as i64)
    }

    fn eval_magic_udiv(n: u64, d: u64) -> u64 {
        if d == 1 {
            return n;
        }
        if d.is_power_of_two() {
            return n >> d.trailing_zeros();
        }
        let (m, shift, add_ind) = compute_magic_udiv_u64(d);
        let mut q = (((n as u128) * (m as u128)) >> 64) as u64;
        if add_ind {
            let t = ((n.wrapping_sub(q)) >> 1).wrapping_add(q);
            if shift > 1 {
                q = t >> (shift - 1);
            } else {
                q = t;
            }
        } else if shift > 0 {
            q >>= shift;
        }
        q
    }

    #[test]
    fn magic_sdiv_and_udiv_exact_across_extremes() {
        let divisors_i64 = [
            2i64,
            3,
            4,
            5,
            7,
            10,
            20,
            100,
            625,
            1500,
            10_000,
            30_000,
            390_625,
            25_000_000,
            100_000_000,
            1_000_000_007,
            2_147_483_647,
            i64::MAX,
        ];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for &d in &divisors_i64 {
            let mut edges = vec![
                i64::MIN,
                i64::MIN + 1,
                i64::MAX,
                i64::MAX - 1,
                -1,
                0,
                1,
                -d,
                d,
                d.saturating_sub(1),
                d.saturating_add(1),
                (-d).saturating_sub(1),
                (-d).saturating_add(1),
            ];
            for _ in 0..500 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                edges.push(s as i64);
            }
            for n in edges {
                assert_eq!(eval_magic_sdiv(n, d), n / d, "sdiv mismatch n={n} d={d}");
                if n >= 0 && d >= 3 && !(d as u64).is_power_of_two() {
                    let (m_nn, sh_nn) = compute_magic_nonneg_i64(d);
                    let q_nn = ((((n as u128) * (m_nn as u128)) >> 64) as u64) >> sh_nn;
                    assert_eq!(q_nn as i64, n / d, "nonneg_sdiv mismatch n={n} d={d}");
                }
            }
        }

        let divisors_u64 = [
            2u64,
            3,
            5,
            7,
            625,
            10_000,
            390_625,
            100_000_000,
            1_000_000_007,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &d in &divisors_u64 {
            let mut edges = vec![0u64, 1, d - 1, d, d.saturating_add(1), u64::MAX - 1, u64::MAX];
            for _ in 0..500 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                edges.push(s);
            }
            for n in edges {
                assert_eq!(eval_magic_udiv(n, d), n / d, "udiv mismatch n={n} d={d}");
            }
        }
    }
}
