//! 单线程有界无栈协程池与显式迭代帧栈驱动器（Step 2B §3.5）。
//!
//! 核心不变量（闭环 Critical-03 & Critical-04）：
//! 1. 每个挂起协程独占私有 `stack_mem`、`reg_stack`、`frames` 与链式 `handler_nodes`，
//!    顶层 `spawn_coro` 的 `sret` 与聚合入参全部分配于该协程私有 `stack_mem` 头部，永不碰共享 `vm.stack_mem`；
//! 2. `CoroHandle { slot, gen }` 带代际计数器杜绝 ABA 错恢复；
//! 3. `in_flight_coroutines()` 精确等于当前 `Suspended` 槽位数，任何 `Ready`/Trap/`cancel_coro` 均无条件回收槽位与内存配额。

use crate::abi::{encode_ptr, REGION_STACK};
use crate::hot_heap::ActiveHotFrame;
use crate::jbc::{dec_br, dec_call, dec_op_raw, dec_ri, dec_rrr, fn_flags, RegTy};
use crate::jit_hook::{JitCoroSegmentOutcome, Tier1Engine};
use crate::layout::LayoutId;
use crate::vm::{
    align_up_usize, eval_cmp_i64, eval_cmp_u64, rel_target, split_i128, CaptureHost, FrameCtx,
    HandlerNode, HostHandler, HostVal, RawRet, TrapFrame, VmArg, VmCore, VmTrap, VmTrapError,
};

/// 代际防 ABA 协程句柄。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoroHandle {
    pub slot: u32,
    pub gen: u32,
}

/// 异步宿主效应单次调用结果（直接就绪或返回 `wait_token` 挂起等待外部唤醒）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AsyncEffectOutcome {
    Ready(HostVal),
    Pending(u64),
}

/// 协程槽位代码来源标记（区分基础槽与双槽热更槽，用于 GC 根隔离与热更替换审计）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoroSlotOrigin {
    Base,
    Hotfix { epoch: u64 },
}

/// 协程单步推进结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoroStep {
    Ready(HostVal),
    Pending { coro: CoroHandle, wait_token: u64 },
}

/// 支持异步效应挂起唤醒的宿主桥接接口（兼容 `TiangZ` `oneshot + host_wake` 与 `std::host` `HostLoop`）。
pub trait AsyncHost: HostHandler {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String>;
}

impl<H: AsyncHost + ?Sized> AsyncHost for &mut H {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        (**self).call_async_effect(effect_id, method, args)
    }
}

impl AsyncHost for CaptureHost {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        self.call_effect(effect_id, method, args)
            .map(AsyncEffectOutcome::Ready)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PendingAwaitTarget {
    pub(crate) dst: u16,
    pub(crate) ret_rt: RegTy,
    pub(crate) sret_ptr_val: Option<u64>,
    pub(crate) sret_lid: LayoutId,
}

type RootSretSlot = (usize, usize, LayoutId);

#[derive(Clone, Debug)]
pub(crate) struct SuspendedFrame {
    pub(crate) f_idx: usize,
    pub(crate) pc: usize,
    pub(crate) reg_base: usize,
    pub(crate) num_regs: usize,
    pub(crate) frame_base: usize,
    pub(crate) saved_reg_top: usize,
    pub(crate) saved_stack_top: usize,
    pub(crate) caller_dst: u16,
    pub(crate) caller_ret_rt: RegTy,
    pub(crate) active_handler: Option<usize>,
    pub(crate) saved_handler_len: usize,
    pub(crate) saved_hot_frames_len: usize,
    pub(crate) pending_await: Option<PendingAwaitTarget>,
}

pub(crate) struct CoroInstance {
    pub(crate) stack_mem: Vec<u8>,
    pub(crate) stack_top: usize,
    pub(crate) reg_stack: Vec<u64>,
    pub(crate) reg_top: usize,
    pub(crate) handler_nodes: Vec<HandlerNode>,
    pub(crate) origin_slot: CoroSlotOrigin,
    pub(crate) active_hot_frames: Vec<ActiveHotFrame>,
    pub(crate) frames: Vec<SuspendedFrame>,
    pub(crate) root_sret: Option<(usize, usize, LayoutId)>,
    pub(crate) root_ret_rt: RegTy,
    pub(crate) fuel_remaining: u64,
    pub(crate) pool_bytes: usize,
}

pub(crate) struct CoroSlot {
    pub(crate) gen: u32,
    pub(crate) instance: Option<CoroInstance>,
}

impl VmCore {
    /// 当前处于挂起等待中的活跃协程数量（热更排空数学判据 `in_flight_coroutines() == 0`）。
    pub fn in_flight_coroutines(&self) -> usize {
        self.in_flight_coros
    }

    /// 取消挂起中的协程并立即释放其帧池槽位与内存配额；若句柄无效/已完结返回 `false`。
    pub fn cancel_coro(&mut self, handle: CoroHandle) -> bool {
        let Some(slot) = self.coro_pool.get_mut(handle.slot as usize) else {
            return false;
        };
        if slot.gen != handle.gen {
            return false;
        }
        if let Some(inst) = slot.instance.take() {
            self.coro_pool_bytes_used = self.coro_pool_bytes_used.saturating_sub(inst.pool_bytes);
            self.in_flight_coros = self.in_flight_coros.saturating_sub(1);
            self.reclaim_dynamic_strings_if_quiescent();
            self.maybe_reset_hot_arena_if_quiescent();
            true
        } else {
            false
        }
    }

    /// 按函数名启动一个有界无栈协程（支持挂载 Tier-1 分段执行）。
    pub(crate) fn spawn_coro_by_name_with_tier1(
        &mut self,
        fn_name: &str,
        args: &[VmArg<'_>],
        host: &mut dyn AsyncHost,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<CoroStep, VmTrapError> {
        let fn_id = self
            .module
            .module()
            .functions
            .iter()
            .position(|f| f.name == fn_name)
            .ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("function '{fn_name}' not found")),
                    Vec::new(),
                )
            })? as u32;
        self.spawn_coro_with_tier1(fn_id, args, host, tier1)
    }

    /// 启动一个 `IS_ASYNC` 函数的有界无栈协程（顶层 `sret` 与聚合入参全部分配于私有 `coro.stack_mem`）。
    pub(crate) fn spawn_coro_with_tier1(
        &mut self,
        fn_id: u32,
        args: &[VmArg<'_>],
        host: &mut dyn AsyncHost,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<CoroStep, VmTrapError> {
        let (pslots, has_sret, sret_lid, ret_rt, param_tys, num_regs, frame_bytes, is_async) = {
            let m = self.module.module();
            let f = m.functions.get(fn_id as usize).ok_or_else(|| {
                VmTrapError::new(
                    VmTrap::HostError(format!("invalid fn_id F{fn_id}")),
                    Vec::new(),
                )
            })?;
            let pslots = f.param_reg_slots as usize;
            (
                pslots,
                f.has_sret,
                f.sret_layout_id,
                f.ret_reg_ty,
                f.reg_types[..pslots].to_vec(),
                f.reg_types.len(),
                f.frame_mem_bytes as usize,
                (f.fn_flags & fn_flags::IS_ASYNC) != 0,
            )
        };
        if !is_async {
            return Err(VmTrapError::new(
                VmTrap::HostError(format!("F{fn_id} is not an async function")),
                Vec::new(),
            ));
        }
        if self.in_flight_coros >= self.config.max_coroutines {
            return Err(VmTrapError::new(VmTrap::CoroPoolExhausted, Vec::new()));
        }

        let reg_cap = self.config.max_coro_regs.saturating_add(256);
        let stack_cap = self.config.max_coro_stack_bytes;
        let needed_bytes = stack_cap.saturating_add(reg_cap.saturating_mul(8));
        if self.coro_pool_bytes_used.saturating_add(needed_bytes) > self.config.max_coro_pool_bytes
        {
            return Err(VmTrapError::new(VmTrap::CoroPoolExhausted, Vec::new()));
        }

        // 分配或复用代际槽位
        let slot_idx = if let Some(idx) = self.coro_pool.iter().position(|s| s.instance.is_none()) {
            let mut next_gen = self.coro_pool[idx].gen.wrapping_add(1);
            if next_gen == 0 {
                next_gen = 1;
            }
            self.coro_pool[idx].gen = next_gen;
            idx
        } else {
            if self.coro_pool.len() >= self.config.max_coroutines {
                return Err(VmTrapError::new(VmTrap::CoroPoolExhausted, Vec::new()));
            }
            self.coro_pool.push(CoroSlot {
                gen: 1,
                instance: None,
            });
            self.coro_pool.len() - 1
        };
        let handle = CoroHandle {
            slot: slot_idx as u32,
            gen: self.coro_pool[slot_idx].gen,
        };

        let mut inst = CoroInstance {
            stack_mem: vec![0u8; stack_cap],
            stack_top: 0,
            reg_stack: vec![0u64; reg_cap],
            reg_top: 0,
            handler_nodes: Vec::new(),
            origin_slot: if self.in_hotfix_slot {
                CoroSlotOrigin::Hotfix {
                    epoch: self.active_hotfix_epoch,
                }
            } else {
                CoroSlotOrigin::Base
            },
            active_hot_frames: Vec::new(),
            frames: Vec::new(),
            root_sret: None,
            root_ret_rt: ret_rt,
            fuel_remaining: self.config.fuel_limit.unwrap_or(0),
            pool_bytes: needed_bytes,
        };

        // 将私有协程内存临时换入 Vm，确保所有顶层 sret 与聚合入参均分配于私有 coro.stack_mem
        let saved_vm = self.swap_in_coro(&mut inst);
        let setup_res: Result<(Vec<u64>, Option<RootSretSlot>), VmTrapError> = (|| {
            let mut marshaled: Vec<u64> = Vec::with_capacity(pslots);
            let mut root_sret = None;
            let mut slot_i = 0usize;
            if has_sret {
                let (sz, al) = {
                    let sret_lay = &self.module.module().layouts[sret_lid as usize];
                    (sret_lay.size as usize, (sret_lay.align as usize).max(1))
                };
                let off = self
                    .alloc_temp_stack(sz, al)
                    .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                root_sret = Some((off, sz, sret_lid));
                marshaled.push(encode_ptr(REGION_STACK, off));
                slot_i = 1;
            }

            let mut arg_idx = 0usize;
            while slot_i < pslots {
                let rt = param_tys[slot_i];
                let Some(arg) = args.get(arg_idx) else {
                    return Err(VmTrapError::new(
                        VmTrap::HostError(format!("F{fn_id}: missing arg #{arg_idx}")),
                        Vec::new(),
                    ));
                };
                arg_idx += 1;
                match (rt, arg) {
                    (RegTy::I128Lo, VmArg::Val(HostVal::I128(v))) => {
                        let (lo, hi) = split_i128(*v);
                        marshaled.push(lo);
                        marshaled.push(hi);
                        slot_i += 2;
                    }
                    (RegTy::ConstPtr(lid) | RegTy::MutPtr(lid), VmArg::Val(hv)) => {
                        let bytes = self
                            .marshal_host_val_to_layout(lid, hv)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        let al = (self.module.module().layouts[lid as usize].align as usize).max(1);
                        let off = self
                            .alloc_temp_stack(bytes.len(), al)
                            .map_err(|t| VmTrapError::new(t, Vec::new()))?;
                        self.stack_mem[off..off + bytes.len()].copy_from_slice(&bytes);
                        marshaled.push(encode_ptr(REGION_STACK, off));
                        slot_i += 1;
                    }
                    (rt, VmArg::Val(hv)) => {
                        let raw = self
                            .marshal_scalar_host_val(rt, hv)
                            .map_err(|msg| VmTrapError::new(VmTrap::HostError(msg), Vec::new()))?;
                        marshaled.push(raw);
                        slot_i += 1;
                    }
                    _ => {
                        return Err(VmTrapError::new(
                            VmTrap::HostError(format!("async arg #{arg_idx} incompatible with {rt:?}")),
                            Vec::new(),
                        ));
                    }
                }
            }
            if arg_idx != args.len() {
                return Err(VmTrapError::new(
                    VmTrap::HostError(format!(
                        "F{fn_id}: too many args (expected {arg_idx}, found {})",
                        args.len()
                    )),
                    Vec::new(),
                ));
            }
            Ok((marshaled, root_sret))
        })();

        let (marshaled, root_sret) = match setup_res {
            Ok(v) => v,
            Err(e) => {
                self.swap_out_coro(&mut inst, saved_vm);
                self.reclaim_dynamic_strings_if_quiescent();
                self.maybe_reset_hot_arena_if_quiescent();
                return Err(e);
            }
        };
        inst.root_sret = root_sret;

        // 压入根异步帧
        let push_res = self.push_coro_frame(
            &mut inst.frames,
            fn_id as usize,
            &marshaled,
            num_regs,
            frame_bytes,
            0,
            ret_rt,
            None,
        );
        if let Err(e) = push_res {
            self.swap_out_coro(&mut inst, saved_vm);
            self.reclaim_dynamic_strings_if_quiescent();
            self.maybe_reset_hot_arena_if_quiescent();
            return Err(e);
        }

        let step = self.drive_coro(handle, inst, saved_vm, false, host, tier1);
        self.reclaim_dynamic_strings_if_quiescent();
        self.maybe_reset_hot_arena_if_quiescent();
        step
    }

    /// 用外部宿主回传结果唤醒挂起中的协程（支持挂载 Tier-1 分段恢复）。
    pub(crate) fn resume_coro_with_tier1(
        &mut self,
        handle: CoroHandle,
        outcome: Result<HostVal, String>,
        host: &mut dyn AsyncHost,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<CoroStep, VmTrapError> {
        let Some(slot) = self.coro_pool.get_mut(handle.slot as usize) else {
            return Err(VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()));
        };
        if slot.gen != handle.gen {
            return Err(VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()));
        }
        let Some(mut inst) = slot.instance.take() else {
            return Err(VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()));
        };
        self.coro_pool_bytes_used = self.coro_pool_bytes_used.saturating_sub(inst.pool_bytes);
        self.in_flight_coros = self.in_flight_coros.saturating_sub(1);

        let saved_vm = self.swap_in_coro(&mut inst);

        // 回写挂起点宿主返回结果并推进 pc += 1
        let apply_res: Result<(), VmTrapError> = (|| {
            let (pending, pc, reg_base, num_regs) = {
                let top = inst
                    .frames
                    .last_mut()
                    .ok_or_else(|| VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()))?;
                let pending = top
                    .pending_await
                    .take()
                    .ok_or_else(|| VmTrapError::new(VmTrap::InvalidCoroHandle, Vec::new()))?;
                (pending, top.pc, top.reg_base, top.num_regs)
            };
            let hv = outcome
                .map_err(|msg| self.build_coro_trap(&inst.frames, VmTrap::HostError(msg)))?;
            self.write_effect_result(&pending, hv, reg_base, num_regs, pc)
                .map_err(|t| self.build_coro_trap(&inst.frames, t))?;
            if let Some(top_mut) = inst.frames.last_mut() {
                top_mut.pc += 1;
            }
            Ok(())
        })();

        if let Err(e) = apply_res {
            self.swap_out_coro(&mut inst, saved_vm);
            self.reclaim_dynamic_strings_if_quiescent();
            self.maybe_reset_hot_arena_if_quiescent();
            return Err(e);
        }

        let step = self.drive_coro(handle, inst, saved_vm, true, host, tier1);
        self.reclaim_dynamic_strings_if_quiescent();
        self.maybe_reset_hot_arena_if_quiescent();
        step
    }

    fn swap_in_coro(&mut self, inst: &mut CoroInstance) -> SavedVmBuffers {
        let mut saved = SavedVmBuffers {
            stack_mem: Vec::new(),
            stack_top: self.stack_top,
            reg_stack: Vec::new(),
            reg_top: self.reg_top,
            handler_nodes: Vec::new(),
            active_hot_frames: Vec::new(),
            active_handler: self.active_handler,
            fuel_remaining: self.fuel_remaining,
            call_depth: self.call_depth,
            max_regs_total: self.config.max_regs_total,
            max_call_depth: self.config.max_call_depth,
        };
        std::mem::swap(&mut self.stack_mem, &mut inst.stack_mem);
        std::mem::swap(&mut saved.stack_mem, &mut inst.stack_mem);
        std::mem::swap(&mut self.reg_stack, &mut inst.reg_stack);
        std::mem::swap(&mut saved.reg_stack, &mut inst.reg_stack);
        std::mem::swap(&mut self.handler_nodes, &mut inst.handler_nodes);
        std::mem::swap(&mut saved.handler_nodes, &mut inst.handler_nodes);
        std::mem::swap(&mut self.active_hot_frames, &mut inst.active_hot_frames);
        std::mem::swap(&mut saved.active_hot_frames, &mut inst.active_hot_frames);
        self.stack_top = inst.stack_top;
        self.reg_top = inst.reg_top;
        self.fuel_remaining = inst.fuel_remaining;
        self.call_depth = inst.frames.len() as u32;
        self.active_handler = inst.frames.last().and_then(|f| f.active_handler);
        self.config.max_regs_total = self.config.max_coro_regs;
        self.config.max_call_depth = self.config.max_coro_call_depth;
        saved
    }

    fn swap_out_coro(&mut self, inst: &mut CoroInstance, mut saved: SavedVmBuffers) {
        inst.stack_top = self.stack_top;
        inst.reg_top = self.reg_top;
        inst.fuel_remaining = self.fuel_remaining;
        std::mem::swap(&mut self.stack_mem, &mut saved.stack_mem);
        std::mem::swap(&mut inst.stack_mem, &mut saved.stack_mem);
        std::mem::swap(&mut self.reg_stack, &mut saved.reg_stack);
        std::mem::swap(&mut inst.reg_stack, &mut saved.reg_stack);
        std::mem::swap(&mut self.handler_nodes, &mut saved.handler_nodes);
        std::mem::swap(&mut inst.handler_nodes, &mut saved.handler_nodes);
        std::mem::swap(&mut self.active_hot_frames, &mut saved.active_hot_frames);
        std::mem::swap(&mut inst.active_hot_frames, &mut saved.active_hot_frames);
        self.stack_top = saved.stack_top;
        self.reg_top = saved.reg_top;
        self.active_handler = saved.active_handler;
        self.fuel_remaining = saved.fuel_remaining;
        self.call_depth = saved.call_depth;
        self.config.max_regs_total = saved.max_regs_total;
        self.config.max_call_depth = saved.max_call_depth;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_coro_frame(
        &mut self,
        frames: &mut Vec<SuspendedFrame>,
        f_idx: usize,
        init_args: &[u64],
        num_regs: usize,
        frame_bytes: usize,
        caller_dst: u16,
        caller_ret_rt: RegTy,
        active_handler: Option<usize>,
    ) -> Result<(), VmTrapError> {
        if (frames.len() as u32) >= self.config.max_coro_call_depth {
            return Err(self.build_coro_trap(frames, VmTrap::StackOverflow));
        }
        let saved_reg_top = self.reg_top;
        let saved_stack_top = self.stack_top;
        let reg_alloc = num_regs.max(1);
        let new_reg_top = saved_reg_top
            .checked_add(reg_alloc)
            .ok_or_else(|| self.build_coro_trap(frames, VmTrap::StackOverflow))?;
        if new_reg_top > self.config.max_coro_regs
            || saved_reg_top.saturating_add(256) > self.reg_stack.len()
        {
            return Err(self.build_coro_trap(frames, VmTrap::StackOverflow));
        }
        let frame_base = if frame_bytes > 0 {
            let aligned = align_up_usize(saved_stack_top, 16)
                .ok_or_else(|| self.build_coro_trap(frames, VmTrap::StackOverflow))?;
            let new_stack_top = aligned
                .checked_add(frame_bytes)
                .ok_or_else(|| self.build_coro_trap(frames, VmTrap::StackOverflow))?;
            if new_stack_top > self.stack_mem.len() {
                return Err(self.build_coro_trap(frames, VmTrap::StackOverflow));
            }
            self.stack_mem[aligned..new_stack_top].fill(0);
            self.stack_top = new_stack_top;
            aligned
        } else {
            saved_stack_top
        };

        if !init_args.is_empty() {
            self.reg_stack[saved_reg_top..saved_reg_top + init_args.len()]
                .copy_from_slice(init_args);
        }
        if init_args.len() < num_regs {
            self.reg_stack[saved_reg_top + init_args.len()..saved_reg_top + num_regs].fill(0);
        }
        self.reg_top = new_reg_top;
        self.call_depth = (frames.len() + 1) as u32;
        self.active_handler = active_handler;

        let saved_hot_frames_len = self.active_hot_frames.len();
        if self.fast_fns.get(f_idx).is_some_and(|m| m.uses_hot_handles) {
            self.active_hot_frames.push(ActiveHotFrame {
                is_hotfix_slot: self.in_hotfix_slot,
                fn_id: f_idx,
                reg_base: saved_reg_top,
                frame_base,
            });
        }

        frames.push(SuspendedFrame {
            f_idx,
            pc: 0,
            reg_base: saved_reg_top,
            num_regs,
            frame_base,
            saved_reg_top,
            saved_stack_top,
            caller_dst,
            caller_ret_rt,
            active_handler,
            saved_handler_len: self.handler_nodes.len(),
            saved_hot_frames_len,
            pending_await: None,
        });
        Ok(())
    }

    fn build_coro_trap(&self, frames: &[SuspendedFrame], trap: VmTrap) -> VmTrapError {
        let mut bt = Vec::with_capacity(frames.len());
        let fns = &self.module.module().functions;
        for fr in frames.iter().rev() {
            if let Some(f) = fns.get(fr.f_idx) {
                bt.push(TrapFrame {
                    fn_name: f.name.clone(),
                    file: f.file.clone(),
                    line: f.lookup_line(fr.pc),
                    pc: fr.pc,
                });
            }
        }
        let mut e = VmTrapError::new(trap, bt);
        if matches!(e.trap, VmTrap::OutOfFuel) {
            e.fuel_limit = self.config.fuel_limit;
        }
        e
    }

    fn write_effect_result(
        &mut self,
        pending: &PendingAwaitTarget,
        host_res: HostVal,
        reg_base: usize,
        num_regs: usize,
        _pc: usize,
    ) -> Result<(), VmTrap> {
        if let Some(sret_ptr) = pending.sret_ptr_val {
            let buf = self.marshal_host_val_to_layout(pending.sret_lid, &host_res)?;
            let (dr, doff) = crate::abi::decode_ptr_raw(sret_ptr).ok_or(VmTrap::Unreachable)?;
            self.mem_write_copy(dr, doff, &buf)?;
            return Ok(());
        }
        match (pending.ret_rt, host_res) {
            (RegTy::Void, HostVal::Unit) => Ok(()),
            (RegTy::I128Lo, HostVal::I128(v)) => {
                let (lo, hi) = split_i128(v);
                if (pending.dst as usize) + 1 >= num_regs {
                    return Err(VmTrap::Unreachable);
                }
                self.reg_stack[reg_base + pending.dst as usize] = lo;
                self.reg_stack[reg_base + pending.dst as usize + 1] = hi;
                Ok(())
            }
            (rt, hv) => {
                let raw = self
                    .marshal_scalar_host_val(rt, &hv)
                    .map_err(VmTrap::HostError)?;
                if (pending.dst as usize) >= num_regs {
                    return Err(VmTrap::Unreachable);
                }
                self.reg_stack[reg_base + pending.dst as usize] = raw;
                Ok(())
            }
        }
    }

    fn drive_coro(
        &mut self,
        handle: CoroHandle,
        mut inst: CoroInstance,
        saved_vm: SavedVmBuffers,
        _resumed: bool,
        host: &mut dyn AsyncHost,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<CoroStep, VmTrapError> {
        let check_fuel = self.config.fuel_limit.is_some();
        let mut since_safepoint: u64 = 0;

        let outcome: Result<CoroLoopResult, VmTrapError> = loop {
            let Some(top_idx) = inst.frames.len().checked_sub(1) else {
                break Err(VmTrapError::new(VmTrap::Unreachable, Vec::new()));
            };
            let (f_idx, mut pc, reg_base, num_regs, frame_base, mut active_handler) = {
                let fr = &inst.frames[top_idx];
                (
                    fr.f_idx,
                    fr.pc,
                    fr.reg_base,
                    fr.num_regs,
                    fr.frame_base,
                    fr.active_handler,
                )
            };
            self.active_handler = active_handler;

            let mut ins = match self.module.module().functions[f_idx].code.get(pc).copied() {
                Some(i) => i,
                None => break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable)),
            };
            let mut op = dec_op_raw(ins);

            // 分段 JIT 恢复：仅在合法分段入口 R = {0} ∪ {await_pc + 1}（且当前指令非 AwaitEffect/AwaitCall）
            // 时检查热计数与分层升级并切入原生码执行，防止 Tiered 模式下在函数体中间 pc 误入分段入口（闭环 C-02 & C-03）。
            let is_coro_segment_entry = pc == 0
                || matches!(
                    self.module.module().functions[f_idx]
                        .code
                        .get(pc - 1)
                        .map(|&prev| dec_op_raw(prev)),
                    Some(0xA7 | 0xA8)
                );
            if is_coro_segment_entry && op != 0xA7 && op != 0xA8 {
                if let Some(eng) = self.maybe_promote_tier1(f_idx, tier1) {
                    match eng.resume_coro_segment(
                        self,
                        f_idx,
                        pc,
                        reg_base,
                        frame_base,
                        since_safepoint,
                        host,
                    ) {
                        Ok(JitCoroSegmentOutcome::SuspendAtAwait {
                            pc: await_pc,
                            since_safepoint: new_since,
                        }) => {
                            inst.frames[top_idx].active_handler = self.active_handler;
                            active_handler = self.active_handler;
                            since_safepoint = new_since;
                            inst.frames[top_idx].pc = await_pc;
                            pc = await_pc;
                            ins = match self.module.module().functions[f_idx].code.get(pc).copied()
                            {
                                Some(i) => i,
                                None => {
                                    break Err(
                                        self.build_coro_trap(&inst.frames, VmTrap::Unreachable)
                                    )
                                }
                            };
                            op = dec_op_raw(ins);
                        }
                        Ok(JitCoroSegmentOutcome::Returned {
                            ret: raw_ret,
                            since_safepoint: new_since,
                        }) => {
                            inst.frames[top_idx].active_handler = self.active_handler;
                            since_safepoint = new_since;
                            let popped = inst.frames.pop().unwrap();
                            self.reg_top = popped.saved_reg_top;
                            self.stack_top = popped.saved_stack_top;
                            self.handler_nodes.truncate(popped.saved_handler_len);
                            self.active_hot_frames.truncate(popped.saved_hot_frames_len);
                            self.call_depth = inst.frames.len() as u32;

                            if let Some(caller) = inst.frames.last() {
                                self.active_handler = caller.active_handler;
                                let cbase = caller.reg_base;
                                match (popped.caller_ret_rt, raw_ret) {
                                    (RegTy::Void, RawRet::Void) => {}
                                    (RegTy::I128Lo, RawRet::I128(lo, hi)) => {
                                        self.reg_stack[cbase + popped.caller_dst as usize] = lo;
                                        self.reg_stack[cbase + popped.caller_dst as usize + 1] = hi;
                                    }
                                    (_, RawRet::Val(v)) => {
                                        self.reg_stack[cbase + popped.caller_dst as usize] = v;
                                    }
                                    _ => {
                                        break Err(self.build_coro_trap(
                                            &inst.frames,
                                            VmTrap::Unreachable,
                                        ))
                                    }
                                }
                                continue;
                            } else {
                                let hv = if let Some((off, sz, lid)) = inst.root_sret {
                                    let bytes = self.stack_mem[off..off + sz].to_vec();
                                    match self.unmarshal_layout_to_host_val(lid, &bytes) {
                                        Ok(v) => v,
                                        Err(t) => break Err(VmTrapError::new(t, Vec::new())),
                                    }
                                } else {
                                    match self.unmarshal_scalar_ret(inst.root_ret_rt, raw_ret) {
                                        Ok(v) => v,
                                        Err(t) => break Err(VmTrapError::new(t, Vec::new())),
                                    }
                                };
                                break Ok(CoroLoopResult::Ready(hv));
                            }
                        }
                        Err(mut e) => {
                            let bt = self
                                .build_coro_trap(&inst.frames[..top_idx], VmTrap::Unreachable)
                                .backtrace;
                            e.backtrace.extend(bt);
                            break Err(*e);
                        }
                    }
                }
            }

            if check_fuel {
                since_safepoint += 1;
            }

            match op {
                0x40 => {
                    let (_, _, rel) = dec_ri(ins);
                    let Some(target) = rel_target(pc, rel as i32) else {
                        break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                    };
                    if check_fuel && target <= pc {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    inst.frames[top_idx].pc = target;
                }
                0x41 | 0x42 => {
                    let (rel, a, _) = dec_br(ins);
                    let cond = self.reg_stack[reg_base + a as usize] != 0;
                    if (op == 0x41) == cond {
                        let Some(target) = rel_target(pc, rel) else {
                            break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                        };
                        if check_fuel && target <= pc {
                            if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                                break Err(e);
                            }
                        }
                        inst.frames[top_idx].pc = target;
                    } else {
                        inst.frames[top_idx].pc = pc + 1;
                    }
                }
                0x43..=0x48 => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.reg_stack[reg_base + a as usize] as i64;
                    let vb = self.reg_stack[reg_base + b as usize] as i64;
                    if eval_cmp_i64(op - 0x43, va, vb) {
                        let Some(target) = rel_target(pc, rel) else {
                            break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                        };
                        if check_fuel && target <= pc {
                            if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                                break Err(e);
                            }
                        }
                        inst.frames[top_idx].pc = target;
                    } else {
                        inst.frames[top_idx].pc = pc + 1;
                    }
                }
                0x49..=0x4E => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.reg_stack[reg_base + a as usize];
                    let vb = self.reg_stack[reg_base + b as usize];
                    if eval_cmp_u64(op - 0x49, va, vb) {
                        let Some(target) = rel_target(pc, rel) else {
                            break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                        };
                        if check_fuel && target <= pc {
                            if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                                break Err(e);
                            }
                        }
                        inst.frames[top_idx].pc = target;
                    } else {
                        inst.frames[top_idx].pc = pc + 1;
                    }
                }
                0x4F => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.reg_stack[reg_base + a as usize] as i64;
                    let vb = self.reg_stack[reg_base + b as usize] as i64;
                    if va < vb {
                        let next = va.wrapping_add(1);
                        self.reg_stack[reg_base + a as usize] = next as u64;
                        if next < vb {
                            let Some(target) = rel_target(pc, rel) else {
                                break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                            };
                            if check_fuel && target <= pc {
                                if let Err(e) =
                                    self.coro_charge_fuel(&inst.frames, &mut since_safepoint)
                                {
                                    break Err(e);
                                }
                            }
                            inst.frames[top_idx].pc = target;
                            continue;
                        }
                    }
                    inst.frames[top_idx].pc = pc + 1;
                }
                0x50 => {
                    let (rel, a, b) = dec_br(ins);
                    let va = self.reg_stack[reg_base + a as usize];
                    let vb = self.reg_stack[reg_base + b as usize];
                    if va < vb {
                        let next = va.wrapping_add(1);
                        self.reg_stack[reg_base + a as usize] = next;
                        if next < vb {
                            let Some(target) = rel_target(pc, rel) else {
                                break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                            };
                            if check_fuel && target <= pc {
                                if let Err(e) =
                                    self.coro_charge_fuel(&inst.frames, &mut since_safepoint)
                                {
                                    break Err(e);
                                }
                            }
                            inst.frames[top_idx].pc = target;
                            continue;
                        }
                    }
                    inst.frames[top_idx].pc = pc + 1;
                }
                0x51 => {
                    let (_, dst, jt_idx) = dec_ri(ins);
                    let idx = self.reg_stack[reg_base + dst as usize] as usize;
                    let Some(target) = self
                        .module
                        .module()
                        .jump_tables
                        .get(jt_idx as usize)
                        .and_then(|jt| jt.get(idx))
                        .copied()
                        .map(|t| t as usize)
                    else {
                        break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable));
                    };
                    if check_fuel && target <= pc {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    inst.frames[top_idx].pc = target;
                }
                // 同步子调用 Call（在当前协程私有栈上执行同步辅助函数）
                0xA0 => {
                    let (dst, arg_base, callee_id) = dec_call(ins);
                    if check_fuel {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    let (pslots, ret_rt) = {
                        let callee = &self.module.module().functions[callee_id as usize];
                        (callee.param_reg_slots as usize, callee.ret_reg_ty)
                    };
                    let ret = match self.exec_subcall_wide(
                        callee_id,
                        reg_base + arg_base as usize,
                        pslots,
                        check_fuel,
                        self.config.track_stats,
                        host,
                        tier1,
                    ) {
                        Ok(r) => r,
                        Err(mut e) => {
                            let bt = self.build_coro_trap(&inst.frames, VmTrap::Unreachable).backtrace;
                            e.backtrace.extend(bt);
                            break Err(e);
                        }
                    };
                    match (ret_rt, ret) {
                        (RegTy::Void, RawRet::Void) => {}
                        (RegTy::I128Lo, RawRet::I128(lo, hi)) => {
                            self.reg_stack[reg_base + dst as usize] = lo;
                            self.reg_stack[reg_base + dst as usize + 1] = hi;
                        }
                        (_, RawRet::Val(v)) => {
                            self.reg_stack[reg_base + dst as usize] = v;
                        }
                        _ => break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable)),
                    }
                    inst.frames[top_idx].pc = pc + 1;
                }
                // 异步子调用 AwaitCall（压入新协程帧继续迭代执行）
                0xA8 => {
                    let (dst, arg_base, callee_id) = dec_call(ins);
                    if check_fuel {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    let (pslots, c_num_regs, c_frame_bytes, c_ret_rt) = {
                        let callee = &self.module.module().functions[callee_id as usize];
                        (
                            callee.param_reg_slots as usize,
                            callee.reg_types.len(),
                            callee.frame_mem_bytes as usize,
                            callee.ret_reg_ty,
                        )
                    };
                    let arg_start = reg_base + arg_base as usize;
                    let args_copy: Vec<u64> =
                        self.reg_stack[arg_start..arg_start + pslots].to_vec();
                    inst.frames[top_idx].pc = pc + 1;
                    if let Err(e) = self.push_coro_frame(
                        &mut inst.frames,
                        callee_id as usize,
                        &args_copy,
                        c_num_regs,
                        c_frame_bytes,
                        dst,
                        c_ret_rt,
                        active_handler,
                    ) {
                        break Err(e);
                    }
                }
                // 异步效应 AwaitEffect（先查链式 with 异步处理器，未命中则调用外部 AsyncHost）
                0xA7 => {
                    let (dst, arg_base, site_id) = dec_call(ins);
                    if check_fuel {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    let cs = self.module.module().effect_call_sites[site_id as usize];
                    // 1. 优先命中当前活跃 with 处理器链（非重入，子帧以 parent 启动）
                    if let Some((h_fn_id, captures, parent_h)) =
                        self.lookup_handler_fn(active_handler, cs.eff_id, cs.method_idx)
                    {
                        let (has_sret, pslots_eff) = {
                            let m = &self.module.module().effects[cs.eff_id as usize].methods
                                [cs.method_idx as usize];
                            (m.has_sret, m.param_reg_tys.len())
                        };
                        let (c_num_regs, c_frame_bytes, c_ret_rt) = {
                            let mf = &self.module.module().functions[h_fn_id as usize];
                            (mf.reg_types.len(), mf.frame_mem_bytes as usize, mf.ret_reg_ty)
                        };
                        let arg_start = reg_base + arg_base as usize;
                        let mut full_args = Vec::with_capacity(captures.len() + pslots_eff);
                        if has_sret {
                            full_args.push(self.reg_stack[arg_start]);
                            full_args.extend_from_slice(&captures);
                            full_args.extend_from_slice(
                                &self.reg_stack[arg_start + 1..arg_start + pslots_eff],
                            );
                        } else {
                            full_args.extend_from_slice(&captures);
                            full_args.extend_from_slice(
                                &self.reg_stack[arg_start..arg_start + pslots_eff],
                            );
                        }
                        inst.frames[top_idx].pc = pc + 1;
                        if let Err(e) = self.push_coro_frame(
                            &mut inst.frames,
                            h_fn_id as usize,
                            &full_args,
                            c_num_regs,
                            c_frame_bytes,
                            dst,
                            c_ret_rt,
                            parent_h,
                        ) {
                            break Err(e);
                        }
                        continue;
                    }

                    // 2. 派发至外部 AsyncHost
                    let (eff_id_str, method_name, host_args, pending) = match self
                        .prepare_effect_call_args(cs, dst, arg_base, reg_base, num_regs)
                    {
                        Ok(v) => v,
                        Err(t) => break Err(self.build_coro_trap(&inst.frames, t)),
                    };
                    match host.call_async_effect(&eff_id_str, &method_name, &host_args) {
                        Ok(AsyncEffectOutcome::Ready(hv)) => {
                            if let Err(t) =
                                self.write_effect_result(&pending, hv, reg_base, num_regs, pc)
                            {
                                break Err(self.build_coro_trap(&inst.frames, t));
                            }
                            inst.frames[top_idx].pc = pc + 1;
                        }
                        Ok(AsyncEffectOutcome::Pending(wait_token)) => {
                            inst.frames[top_idx].pending_await = Some(pending);
                            break Ok(CoroLoopResult::Pending(wait_token));
                        }
                        Err(msg) => {
                            break Err(self.build_coro_trap(&inst.frames, VmTrap::HostError(msg)));
                        }
                    }
                }
                // 词法处理器 PushHandler / PopHandler（操作当前协程帧的链式 HandlerNode）
                0xA9 => {
                    let (_, arg_base, hid) = dec_call(ins);
                    match self.push_handler_node(hid, reg_base, arg_base, active_handler) {
                        Ok(new_h) => {
                            inst.frames[top_idx].active_handler = Some(new_h);
                            self.active_handler = Some(new_h);
                            inst.frames[top_idx].pc = pc + 1;
                        }
                        Err(t) => break Err(self.build_coro_trap(&inst.frames, t)),
                    }
                }
                0xAA => {
                    match active_handler.and_then(|idx| self.handler_nodes.get(idx).map(|n| (idx, n.parent))) {
                        Some((idx, parent)) => {
                            inst.frames[top_idx].active_handler = parent;
                            self.active_handler = parent;
                            // 严格 LIFO 回收顶层 HandlerNode，杜绝协程单帧循环内 `with` 绕过协程池内存配额
                            if idx + 1 == self.handler_nodes.len() {
                                self.handler_nodes.pop();
                            }
                            inst.frames[top_idx].pc = pc + 1;
                        }
                        None => break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable)),
                    }
                }
                // 返回指令 Ret / RetI128 / RetVoid
                0xA2..=0xA4 => {
                    let raw_ret = match op {
                        0xA2 => {
                            let (_, _, a, _) = dec_rrr(ins);
                            RawRet::Val(self.reg_stack[reg_base + a as usize])
                        }
                        0xA3 => {
                            let (_, _, a, _) = dec_rrr(ins);
                            RawRet::I128(
                                self.reg_stack[reg_base + a as usize],
                                self.reg_stack[reg_base + a as usize + 1],
                            )
                        }
                        _ => RawRet::Void,
                    };
                    let popped = inst.frames.pop().unwrap();
                    self.reg_top = popped.saved_reg_top;
                    self.stack_top = popped.saved_stack_top;
                    self.handler_nodes.truncate(popped.saved_handler_len);
                    self.active_hot_frames.truncate(popped.saved_hot_frames_len);
                    self.call_depth = inst.frames.len() as u32;

                    if let Some(caller) = inst.frames.last() {
                        self.active_handler = caller.active_handler;
                        let cbase = caller.reg_base;
                        match (popped.caller_ret_rt, raw_ret) {
                            (RegTy::Void, RawRet::Void) => {}
                            (RegTy::I128Lo, RawRet::I128(lo, hi)) => {
                                self.reg_stack[cbase + popped.caller_dst as usize] = lo;
                                self.reg_stack[cbase + popped.caller_dst as usize + 1] = hi;
                            }
                            (_, RawRet::Val(v)) => {
                                self.reg_stack[cbase + popped.caller_dst as usize] = v;
                            }
                            _ => {
                                break Err(self.build_coro_trap(&inst.frames, VmTrap::Unreachable))
                            }
                        }
                    } else {
                        // 顶层根协程完结，解封返回值
                        let hv = if let Some((off, sz, lid)) = inst.root_sret {
                            let bytes = self.stack_mem[off..off + sz].to_vec();
                            match self.unmarshal_layout_to_host_val(lid, &bytes) {
                                Ok(v) => v,
                                Err(t) => break Err(VmTrapError::new(t, Vec::new())),
                            }
                        } else {
                            match self.unmarshal_scalar_ret(inst.root_ret_rt, raw_ret) {
                                Ok(v) => v,
                                Err(t) => break Err(VmTrapError::new(t, Vec::new())),
                            }
                        };
                        break Ok(CoroLoopResult::Ready(hv));
                    }
                }
                _ => {
                    if check_fuel && (0xB0..=0xBB).contains(&op) {
                        if let Err(e) = self.coro_charge_fuel(&inst.frames, &mut since_safepoint) {
                            break Err(e);
                        }
                    }
                    let res = {
                        let mut ctx = FrameCtx {
                            vm: self,
                            f_idx,
                            reg_base,
                            frame_base,
                            host,
                            tier1,
                        };
                        ctx.exec_non_branch_op(op, ins, pc, num_regs)
                    };
                    if let Err(mut e) = res {
                        let bt = self.build_coro_trap(&inst.frames[..top_idx], VmTrap::Unreachable).backtrace;
                        e.backtrace.extend(bt);
                        break Err(e);
                    }
                    inst.frames[top_idx].pc = pc + 1;
                }
            }
        };

        self.swap_out_coro(&mut inst, saved_vm);
        match outcome {
            Ok(CoroLoopResult::Ready(hv)) => Ok(CoroStep::Ready(hv)),
            Ok(CoroLoopResult::Pending(wait_token)) => {
                self.coro_pool_bytes_used = self.coro_pool_bytes_used.saturating_add(inst.pool_bytes);
                self.in_flight_coros += 1;
                self.coro_pool[handle.slot as usize].instance = Some(inst);
                Ok(CoroStep::Pending {
                    coro: handle,
                    wait_token,
                })
            }
            Err(e) => Err(e),
        }
    }

    fn coro_charge_fuel(
        &mut self,
        frames: &[SuspendedFrame],
        since_safepoint: &mut u64,
    ) -> Result<(), VmTrapError> {
        let cost = (*since_safepoint).max(1);
        *since_safepoint = 0;
        if self.fuel_remaining < cost {
            self.fuel_remaining = 0;
            return Err(self.build_coro_trap(frames, VmTrap::OutOfFuel));
        }
        self.fuel_remaining -= cost;
        Ok(())
    }
}

enum CoroLoopResult {
    Ready(HostVal),
    Pending(u64),
}

struct SavedVmBuffers {
    stack_mem: Vec<u8>,
    stack_top: usize,
    reg_stack: Vec<u64>,
    reg_top: usize,
    handler_nodes: Vec<HandlerNode>,
    active_hot_frames: Vec<ActiveHotFrame>,
    active_handler: Option<usize>,
    fuel_remaining: u64,
    call_depth: u32,
    max_regs_total: usize,
    max_call_depth: u32,
}
