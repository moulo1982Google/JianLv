//! `jian-vm` 供 `jian-jit` 复用的纯安全单源运行期桥接原语（Step 3A §2.2 / §3.3）。
//!
//! 严格 `#![forbid(unsafe_code)]`，所有复杂/慢路径指令（窄位宽、`I128`、结构相等、`FixedStr`、
//! `RingBuf`、`FixedFromInt`、`EffectCall`、`PushHandler`/`PopHandler`、回退 `Call`）直接调用
//! `VmCore` 内部单源实现，彻底消除 Tier-0 与 Tier-1 语义分叉。

use crate::abi::{decode_ptr_raw, encode_ptr, IntWidth, OPT_SLICE_NONE, REGION_STACK};
use crate::jbc::{code_to_int_width, ArithOp, CmpCond, IntMethodOp, JbcModule, Opcode, RegTy};
use crate::jbc_verify::VerifiedModule;
use crate::jit_hook::Tier1Engine;
use crate::layout::{LayoutId, LayoutKind};
use crate::vm::{
    align_up_usize, combine_i128, decode_ptr, decode_slice, encode_i128_for_width,
    eval_int_checked_abs, eval_int_checked_bin, eval_int_method, eval_narrow_bin, eval_narrow_neg,
    read_u64_le, split_i128, HandlerNode, HostHandler, HostVal, RawRet, TrapFrame, VmConfig,
    VmCore, VmTrap, VmTrapError,
};

/// 供 `jit_container_op` 透传越界下标与长度（对齐 `VmTrapError.index_oob`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitOpError {
    Trap(VmTrap),
    IndexOob { idx: u64, len: u64 },
}

impl From<VmTrap> for JitOpError {
    fn from(t: VmTrap) -> Self {
        Self::Trap(t)
    }
}

impl VmCore {
    /// 获取已校验模块只读引用（供 `jian-jit` 按需懒编译）。
    #[inline]
    pub fn verified_module(&self) -> &VerifiedModule {
        &self.module
    }

    /// 获取当前虚拟机配置。
    #[inline]
    pub fn config(&self) -> &VmConfig {
        &self.config
    }

    /// 获取可写 `stack_mem` 固定缓冲切片（仅供 `jian-jit` 构造 `JitVmCtx` 指针）。
    #[inline]
    pub fn stack_mem_mut_slice(&mut self) -> &mut [u8] {
        &mut self.stack_mem
    }

    /// 获取可写 `reg_stack` 固定缓冲切片（仅供 `jian-jit` 协程分段寄存器加载/回写与子调用窗口读取）。
    #[inline]
    pub fn reg_stack_mut_slice(&mut self) -> &mut [u64] {
        &mut self.reg_stack
    }

    /// 获取只读 `reg_stack` 固定缓冲切片。
    #[inline]
    pub fn reg_stack_slice(&self) -> &[u64] {
        &self.reg_stack
    }

    /// 获取可写 `hot_counters` 切片。
    #[inline]
    pub fn hot_counters_mut_slice(&mut self) -> &mut [u64] {
        &mut self.hot_counters
    }

    /// 获取当前字符串池总长度（用于内联 `Str` 句柄越界校验）。
    #[inline]
    pub fn strings_len(&self) -> usize {
        self.strings.len()
    }

    #[inline]
    pub fn stack_top(&self) -> usize {
        self.stack_top
    }

    #[inline]
    pub fn set_stack_top(&mut self, v: usize) {
        self.stack_top = v;
    }

    #[inline]
    pub fn reg_top(&self) -> usize {
        self.reg_top
    }

    #[inline]
    pub fn set_reg_top(&mut self, v: usize) {
        self.reg_top = v;
    }

    #[inline]
    pub fn call_depth(&self) -> u32 {
        self.call_depth
    }

    #[inline]
    pub fn set_call_depth(&mut self, v: u32) {
        self.call_depth = v;
    }

    #[inline]
    pub fn fuel_remaining(&self) -> u64 {
        self.fuel_remaining
    }

    #[inline]
    pub fn set_fuel_remaining(&mut self, v: u64) {
        self.fuel_remaining = v;
    }

    /// 构造指定函数与 `pc` 的单帧陷阱对象。
    #[cold]
    #[inline(never)]
    pub fn build_trap_for_fn(&self, f_idx: usize, trap: VmTrap, pc: usize) -> VmTrapError {
        if let Some(f) = self.module.module().functions.get(f_idx) {
            VmTrapError::new(
                trap,
                vec![TrapFrame {
                    fn_name: f.name.clone(),
                    file: f.file.clone(),
                    line: f.lookup_line(pc),
                    pc,
                }],
            )
        } else {
            VmTrapError::new(trap, Vec::new())
        }
    }

    /// 向已有 `VmTrapError` 追加一层调用方帧。
    #[cold]
    #[inline(never)]
    pub fn push_trap_frame_for_fn(&self, err: &mut VmTrapError, f_idx: usize, pc: usize) {
        if let Some(f) = self.module.module().functions.get(f_idx) {
            err.backtrace.push(TrapFrame {
                fn_name: f.name.clone(),
                file: f.file.clone(),
                line: f.lookup_line(pc),
                pc,
            });
        }
    }

    /// 打包保存当前词法 `with` 处理器双状态：`(saved_handler_len: u32) << 32 | saved_active_handler_plus1: u32`（闭环 C-02）。
    #[inline]
    pub fn save_handler_mark(&self) -> Result<u64, VmTrap> {
        let len_u32 = u32::try_from(self.handler_nodes.len()).map_err(|_| VmTrap::StackOverflow)?;
        let active_plus1: u32 = match self.active_handler {
            None => 0,
            Some(idx) => u32::try_from(idx)
                .ok()
                .and_then(|v| v.checked_add(1))
                .ok_or(VmTrap::StackOverflow)?,
        };
        Ok(((len_u32 as u64) << 32) | (active_plus1 as u64))
    }

    /// 按打包双状态无损恢复 `handler_nodes` 长度与 `active_handler`（严格保全非重入屏蔽不变量）。
    #[inline]
    pub fn restore_handler_mark(&mut self, mark: u64) {
        let saved_len = (mark >> 32) as usize;
        let active_plus1 = (mark & 0xFFFF_FFFF) as usize;
        if self.handler_nodes.len() > saved_len {
            self.handler_nodes.truncate(saved_len);
        }
        self.active_handler = if active_plus1 == 0 {
            None
        } else {
            Some(active_plus1 - 1)
        };
    }

    /// `FixedFromInt (0x1D)` 单源实现：将 `Option<Fixed>` 写入 `dst_ptr` 栈槽，溢出写 `None` 绝不抛陷阱。
    pub fn jit_fixed_from_int(
        &mut self,
        dst_ptr: u64,
        opt_lid: LayoutId,
        val: i64,
        scale: u8,
    ) -> Result<(), VmTrap> {
        let factor = 10_i64.checked_pow(scale as u32).ok_or(VmTrap::Unreachable)?;
        let res = val.checked_mul(factor).map(|v| (v as u64, 0));
        self.write_option_scalar(dst_ptr, opt_lid, res)
    }

    /// 窄位宽整数算术、负号、方法族、`checked_*` 与 `IntTryNarrow` 单源实现。
    pub fn jit_narrow_or_method_op(
        &mut self,
        op_u8: u8,
        aux: u8,
        dst_lid: LayoutId,
        a: u64,
        b: u64,
        opt_dst_ptr: u64,
    ) -> Result<u64, VmTrap> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        match op {
            Opcode::IntBinNarrow => {
                let aop = ArithOp::from_u8(aux >> 4).ok_or(VmTrap::Unreachable)?;
                let w = code_to_int_width(aux & 0x0F).ok_or(VmTrap::Unreachable)?;
                eval_narrow_bin(w, aop, a, b)
            }
            Opcode::IntNegNarrow => {
                let w = code_to_int_width(aux).ok_or(VmTrap::Unreachable)?;
                eval_narrow_neg(w, a)
            }
            Opcode::IntMethod => {
                let mop = IntMethodOp::from_u8(aux >> 4).ok_or(VmTrap::Unreachable)?;
                let w = code_to_int_width(aux & 0x0F).ok_or(VmTrap::Unreachable)?;
                let vb = if mop == IntMethodOp::SatAbs { 0 } else { b };
                eval_int_method(w, mop, a, vb)
            }
            Opcode::IntCheckedBin => {
                let aop = ArithOp::from_u8(aux >> 4).ok_or(VmTrap::Unreachable)?;
                let w = code_to_int_width(aux & 0x0F).ok_or(VmTrap::Unreachable)?;
                let res = eval_int_checked_bin(w, aop, a, b).map(|v| (v, 0));
                self.write_option_scalar(opt_dst_ptr, dst_lid, res)?;
                Ok(0)
            }
            Opcode::IntCheckedAbs => {
                let w = code_to_int_width(aux).ok_or(VmTrap::Unreachable)?;
                let res = eval_int_checked_abs(w, a).map(|v| (v, 0));
                self.write_option_scalar(opt_dst_ptr, dst_lid, res)?;
                Ok(0)
            }
            Opcode::IntTryNarrow => {
                let sw = code_to_int_width(aux >> 4).ok_or(VmTrap::Unreachable)?;
                let dw = code_to_int_width(aux & 0x0F).ok_or(VmTrap::Unreachable)?;
                let v128 = if sw == IntWidth::I128 {
                    combine_i128(a, b)
                } else if sw.is_signed() {
                    (a as i64) as i128
                } else {
                    a as i128
                };
                let (lo_b, hi_b) = dw.bounds_i128();
                let res = if v128 >= lo_b && v128 <= hi_b {
                    Some(encode_i128_for_width(dw, v128))
                } else {
                    None
                };
                self.write_option_scalar(opt_dst_ptr, dst_lid, res)?;
                Ok(0)
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    /// `I128` 全部算术、比较、方法与受检运算单源实现（`args = [a_lo, a_hi, b_lo, b_hi]`）。
    pub fn jit_i128_op(
        &mut self,
        op_u8: u8,
        aux: u8,
        dst_lid: LayoutId,
        args: &[u64; 4],
        opt_dst_ptr: u64,
    ) -> Result<(u64, u64), VmTrap> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        let va = combine_i128(args[0], args[1]);
        let vb = combine_i128(args[2], args[3]);
        match op {
            Opcode::I128Bin => {
                let aop = ArithOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let r = match aop {
                    ArithOp::Add => va.checked_add(vb).ok_or(VmTrap::IntOverflow)?,
                    ArithOp::Sub => va.checked_sub(vb).ok_or(VmTrap::IntOverflow)?,
                    ArithOp::Mul => va.checked_mul(vb).ok_or(VmTrap::IntOverflow)?,
                    ArithOp::Div => {
                        if vb == 0 {
                            return Err(VmTrap::DivByZero);
                        }
                        va.checked_div(vb).ok_or(VmTrap::IntOverflow)?
                    }
                    ArithOp::Rem => {
                        if vb == 0 {
                            return Err(VmTrap::DivByZero);
                        }
                        va.checked_rem(vb).ok_or(VmTrap::IntOverflow)?
                    }
                };
                Ok(split_i128(r))
            }
            Opcode::I128Neg => {
                let r = va.checked_neg().ok_or(VmTrap::IntOverflow)?;
                Ok(split_i128(r))
            }
            Opcode::I128Cmp => {
                let cond = CmpCond::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let res = match cond {
                    CmpCond::Eq => va == vb,
                    CmpCond::Ne => va != vb,
                    CmpCond::Lt => va < vb,
                    CmpCond::Le => va <= vb,
                    CmpCond::Gt => va > vb,
                    CmpCond::Ge => va >= vb,
                };
                Ok((u64::from(res), 0))
            }
            Opcode::I128Method => {
                let mop = IntMethodOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let r = match mop {
                    IntMethodOp::SatAbs => va.saturating_abs(),
                    IntMethodOp::SatAdd => va.saturating_add(vb),
                    IntMethodOp::SatSub => va.saturating_sub(vb),
                    IntMethodOp::SatMul => va.saturating_mul(vb),
                    IntMethodOp::Min => va.min(vb),
                    IntMethodOp::Max => va.max(vb),
                    IntMethodOp::RemEuclid => {
                        if vb == 0 {
                            return Err(VmTrap::DivByZero);
                        }
                        va.checked_rem_euclid(vb).ok_or(VmTrap::IntOverflow)?
                    }
                };
                Ok(split_i128(r))
            }
            Opcode::I128CheckedBin => {
                let aop = ArithOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let res = match aop {
                    ArithOp::Add => va.checked_add(vb),
                    ArithOp::Sub => va.checked_sub(vb),
                    ArithOp::Mul => va.checked_mul(vb),
                    ArithOp::Div => va.checked_div(vb),
                    ArithOp::Rem => None,
                }
                .map(split_i128);
                self.write_option_scalar(opt_dst_ptr, dst_lid, res)?;
                Ok((0, 0))
            }
            Opcode::I128CheckedAbs => {
                let res = va.checked_abs().map(split_i128);
                self.write_option_scalar(opt_dst_ptr, dst_lid, res)?;
                Ok((0, 0))
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    /// `StrEq` / `SliceEq` / `OptSliceEq` / `AggEq` 单源实现。
    pub fn jit_cmp_eq_op(
        &self,
        op_u8: u8,
        aux: u8,
        lid: LayoutId,
        a: u64,
        b: u64,
    ) -> Result<u64, VmTrap> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        let eq = match op {
            Opcode::StrEq => {
                if a == b {
                    if (a as usize) >= self.strings.len() {
                        return Err(VmTrap::Unreachable);
                    }
                    true
                } else {
                    let sa = self.strings.get(a as usize).ok_or(VmTrap::Unreachable)?;
                    let sb = self.strings.get(b as usize).ok_or(VmTrap::Unreachable)?;
                    sa == sb
                }
            }
            Opcode::SliceEq => self.slice_eq(lid, a, b)?,
            Opcode::OptSliceEq => {
                let a_none = a == OPT_SLICE_NONE;
                let b_none = b == OPT_SLICE_NONE;
                if a_none || b_none {
                    a_none == b_none
                } else {
                    self.slice_eq(lid, a, b)?
                }
            }
            Opcode::AggEq => {
                let (ra, oa) = decode_ptr(a)?;
                let (rb, ob) = decode_ptr(b)?;
                self.agg_eq_at(lid, ra, oa, rb, ob)?
            }
            _ => return Err(VmTrap::Unreachable),
        };
        let res = if aux == 0 { eq } else { !eq };
        Ok(u64::from(res))
    }

    /// 栈区清零辅助（`ZeroMem` 与函数序言 `> 64B` 清零共用）。
    #[inline]
    pub fn jit_zero_stack_range(&mut self, off: usize, len: usize) -> Result<(), VmTrap> {
        self.mem_write_fill(REGION_STACK, off, len, 0)
    }

    /// 带区域校验与同区重叠 `memmove` 语义的字节复制辅助（`CopyBytes` `> 64B` 与和类型大聚合字段共用）。
    #[inline]
    pub fn jit_copy_bytes(&mut self, dst_ptr: u64, src_ptr: u64, len: usize) -> Result<(), VmTrap> {
        let (dr, doff) = decode_ptr(dst_ptr)?;
        let (sr, soff) = decode_ptr(src_ptr)?;
        self.copy_mem(dr, doff, sr, soff, len)
    }

    /// 不透明容器 `FixedStr*`(6) 与 `RingBuf*`(8) 单源实现。
    ///
    /// 参数约定：`args = [dst_val, a_val, b_lo, b_hi]`。
    pub fn jit_container_op(
        &mut self,
        op_u8: u8,
        dst_lid: LayoutId,
        a_lid: LayoutId,
        args: &[u64; 4],
    ) -> Result<u64, JitOpError> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        match op {
            Opcode::FixedStrFromStr => {
                let (dr, doff) = decode_ptr(args[0])?;
                let h = args[1] as usize;
                let (opt_size, payload_off, cap) = Self::option_fixed_str_meta(self.module.module(), dst_lid)?;
                let bytes = self
                    .strings
                    .get(h)
                    .ok_or(VmTrap::Unreachable)?
                    .as_bytes()
                    .to_vec();
                if bytes.len() > cap {
                    self.write_init_variant(dr, doff, opt_size, 1, 0)?;
                } else {
                    self.write_init_variant(dr, doff, opt_size, 1, 1)?;
                    let fs_off = doff.checked_add(payload_off).ok_or(VmTrap::Unreachable)?;
                    self.mem_write_copy(dr, fs_off, &(bytes.len() as u64).to_le_bytes())?;
                    if !bytes.is_empty() {
                        self.mem_write_copy(dr, fs_off + 8, &bytes)?;
                    }
                }
                Ok(0)
            }
            Opcode::FixedStrFromAscii => {
                let (dr, doff) = decode_ptr(args[0])?;
                let (sr, slen, soff) = decode_slice(args[1])?;
                let (opt_size, payload_off, cap) = Self::option_fixed_str_meta(self.module.module(), dst_lid)?;
                let bytes = self.mem_read(sr, soff, slen)?.to_vec();
                if bytes.len() > cap || bytes.iter().any(|&b| b > 0x7F) {
                    self.write_init_variant(dr, doff, opt_size, 1, 0)?;
                } else {
                    self.write_init_variant(dr, doff, opt_size, 1, 1)?;
                    let fs_off = doff.checked_add(payload_off).ok_or(VmTrap::Unreachable)?;
                    self.mem_write_copy(dr, fs_off, &(bytes.len() as u64).to_le_bytes())?;
                    if !bytes.is_empty() {
                        self.mem_write_copy(dr, fs_off + 8, &bytes)?;
                    }
                }
                Ok(0)
            }
            Opcode::FixedStrLen => {
                let (sr, soff) = decode_ptr(args[1])?;
                let LayoutKind::FixedStr { cap } = self
                    .module
                    .module()
                    .layouts
                    .get(a_lid as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .kind
                else {
                    return Err(VmTrap::Unreachable.into());
                };
                let len = read_u64_le(self.mem_read(sr, soff, 8)?);
                if len > cap as u64 {
                    return Err(VmTrap::Unreachable.into());
                }
                Ok(len)
            }
            Opcode::FixedStrByteAt => {
                let dst_ptr = args[0];
                let (sr, soff) = decode_ptr(args[1])?;
                let idx = args[2];
                let LayoutKind::FixedStr { cap } = self
                    .module
                    .module()
                    .layouts
                    .get(a_lid as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .kind
                else {
                    return Err(VmTrap::Unreachable.into());
                };
                let len = read_u64_le(self.mem_read(sr, soff, 8)?);
                if len > cap as u64 {
                    return Err(VmTrap::Unreachable.into());
                }
                let val = if idx < len {
                    let byte = self.mem_read(sr, soff + 8 + idx as usize, 1)?[0];
                    Some((byte as u64, 0))
                } else {
                    None
                };
                self.write_option_scalar(dst_ptr, dst_lid, val)?;
                Ok(0)
            }
            Opcode::FixedStrToUpper => {
                let (dr, doff) = decode_ptr(args[0])?;
                let (sr, soff) = decode_ptr(args[1])?;
                let (cap, sz) = {
                    let lay = self
                        .module
                        .module()
                        .layouts
                        .get(dst_lid as usize)
                        .ok_or(VmTrap::Unreachable)?;
                    let LayoutKind::FixedStr { cap } = lay.kind else {
                        return Err(VmTrap::Unreachable.into());
                    };
                    (cap as usize, lay.size as usize)
                };
                let len = read_u64_le(self.mem_read(sr, soff, 8)?) as usize;
                if len > cap {
                    return Err(VmTrap::Unreachable.into());
                }
                let mut content = self.mem_read(sr, soff + 8, len)?.to_vec();
                for ch in &mut content {
                    *ch = ch.to_ascii_uppercase();
                }
                self.mem_write_fill(dr, doff, sz, 0)?;
                self.mem_write_copy(dr, doff, &(len as u64).to_le_bytes())?;
                if !content.is_empty() {
                    self.mem_write_copy(dr, doff + 8, &content)?;
                }
                Ok(0)
            }
            Opcode::FixedStrEqStr => {
                let (sr, soff) = decode_ptr(args[1])?;
                let h = args[2] as usize;
                let LayoutKind::FixedStr { cap } = self
                    .module
                    .module()
                    .layouts
                    .get(a_lid as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .kind
                else {
                    return Err(VmTrap::Unreachable.into());
                };
                let len = read_u64_le(self.mem_read(sr, soff, 8)?) as usize;
                if len > cap as usize {
                    return Err(VmTrap::Unreachable.into());
                }
                let fs_bytes = self.mem_read(sr, soff + 8, len)?;
                let target = self
                    .strings
                    .get(h)
                    .ok_or(VmTrap::Unreachable)?
                    .as_bytes();
                Ok(u64::from(fs_bytes == target))
            }
            Opcode::RingBufLen => {
                let (rr, roff) = decode_ptr(args[1])?;
                let (_, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                Ok(len as u64)
            }
            Opcode::RingBufGet => {
                let (rr, roff) = decode_ptr(args[1])?;
                let idx = args[2];
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                let (cap, stride, slots_off, elem_size, _) = self.ringbuf_meta_by_lid(a_lid)?;
                if idx < len as u64 {
                    let slot = ((head as u64 % cap as u64) + idx) % cap as u64;
                    let eoff = roff + slots_off + (slot as usize) * stride;
                    self.write_option_from_mem_by_lid(args[0], dst_lid, Some((rr, eoff, elem_size)))?;
                } else {
                    self.write_option_from_mem_by_lid(args[0], dst_lid, None)?;
                }
                Ok(0)
            }
            Opcode::RingBufLast => {
                let (rr, roff) = decode_ptr(args[1])?;
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                let (cap, stride, slots_off, elem_size, _) = self.ringbuf_meta_by_lid(a_lid)?;
                if len == 0 {
                    self.write_option_from_mem_by_lid(args[0], dst_lid, None)?;
                } else {
                    let slot = (head + len - 1) % cap;
                    let eoff = roff + slots_off + slot * stride;
                    self.write_option_from_mem_by_lid(args[0], dst_lid, Some((rr, eoff, elem_size)))?;
                }
                Ok(0)
            }
            Opcode::RingBufPushOverwrite => {
                let (rr, roff) = decode_ptr(args[1])?;
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                let (cap, stride, slots_off, elem_size, leaf_kind) = self.ringbuf_meta_by_lid(a_lid)?;
                if len == cap {
                    let old_off = roff + slots_off + head * stride;
                    self.write_option_from_mem_by_lid(args[0], dst_lid, Some((rr, old_off, elem_size)))?;
                    self.write_ringbuf_slot_direct(rr, old_off, elem_size, leaf_kind.as_ref(), args[2], args[3])?;
                    let new_head = (head + 1) % cap;
                    self.mem_write_copy(rr, roff, &(new_head as u64).to_le_bytes())?;
                } else {
                    let slot = (head + len) % cap;
                    let target_off = roff + slots_off + slot * stride;
                    self.write_ringbuf_slot_direct(rr, target_off, elem_size, leaf_kind.as_ref(), args[2], args[3])?;
                    let new_len = len + 1;
                    self.mem_write_copy(rr, roff + 8, &(new_len as u64).to_le_bytes())?;
                    self.write_option_from_mem_by_lid(args[0], dst_lid, None)?;
                }
                Ok(0)
            }
            Opcode::RingBufTryPush => {
                let (rr, roff) = decode_ptr(args[1])?;
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                let (cap, stride, slots_off, elem_size, leaf_kind) = self.ringbuf_meta_by_lid(a_lid)?;
                if len == cap {
                    Ok(0)
                } else {
                    let slot = (head + len) % cap;
                    let target_off = roff + slots_off + slot * stride;
                    self.write_ringbuf_slot_direct(rr, target_off, elem_size, leaf_kind.as_ref(), args[2], args[3])?;
                    let new_len = len + 1;
                    self.mem_write_copy(rr, roff + 8, &(new_len as u64).to_le_bytes())?;
                    Ok(1)
                }
            }
            Opcode::RingBufPopFront => {
                let (rr, roff) = decode_ptr(args[1])?;
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                let (cap, stride, slots_off, elem_size, _) = self.ringbuf_meta_by_lid(a_lid)?;
                if len == 0 {
                    self.write_option_from_mem_by_lid(args[0], dst_lid, None)?;
                } else {
                    let old_off = roff + slots_off + head * stride;
                    self.write_option_from_mem_by_lid(args[0], dst_lid, Some((rr, old_off, elem_size)))?;
                    self.mem_write_fill(rr, old_off, elem_size, 0)?;
                    let new_head = (head + 1) % cap;
                    let new_len = len - 1;
                    let mut hdr = [0u8; 16];
                    hdr[..8].copy_from_slice(&(new_head as u64).to_le_bytes());
                    hdr[8..16].copy_from_slice(&(new_len as u64).to_le_bytes());
                    self.mem_write_copy(rr, roff, &hdr)?;
                }
                Ok(0)
            }
            Opcode::RingBufClear => {
                let (rr, roff) = decode_ptr(args[1])?;
                let sz = self
                    .module
                    .module()
                    .layouts
                    .get(a_lid as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .size as usize;
                self.mem_write_fill(rr, roff, sz, 0)?;
                Ok(0)
            }
            Opcode::RingBufElemConstPtr => {
                let (rr, roff) = decode_ptr(args[1])?;
                let idx = args[2];
                let (head, len) = self.read_ringbuf_header_by_lid(a_lid, rr, roff)?;
                if idx >= len as u64 {
                    return Err(JitOpError::IndexOob {
                        idx,
                        len: len as u64,
                    });
                }
                let (cap, stride, slots_off, _, _) = self.ringbuf_meta_by_lid(a_lid)?;
                let cap_u = cap as u64;
                let slot = ((head as u64 % cap_u) + idx) % cap_u;
                let elem_off = roff
                    .checked_add(slots_off)
                    .and_then(|v| v.checked_add((slot as usize).checked_mul(stride)?))
                    .ok_or(VmTrap::Unreachable)?;
                Ok(encode_ptr(rr, elem_off))
            }
            _ => Err(VmTrap::Unreachable.into()),
        }
    }

    fn option_fixed_str_meta(m: &JbcModule, opt_lid: LayoutId) -> Result<(usize, usize, usize), VmTrap> {
        let opt_lay = m.layouts.get(opt_lid as usize).ok_or(VmTrap::Unreachable)?;
        let LayoutKind::Option {
            payload_off,
            some_layout,
        } = opt_lay.kind
        else {
            return Err(VmTrap::Unreachable);
        };
        let LayoutKind::FixedStr { cap } = m
            .layouts
            .get(some_layout as usize)
            .ok_or(VmTrap::Unreachable)?
            .kind
        else {
            return Err(VmTrap::Unreachable);
        };
        Ok((opt_lay.size as usize, payload_off as usize, cap as usize))
    }

    fn read_ringbuf_header_by_lid(
        &self,
        rb_lid: LayoutId,
        region: u8,
        off: usize,
    ) -> Result<(usize, usize), VmTrap> {
        let LayoutKind::RingBuf { cap, .. } = self
            .module
            .module()
            .layouts
            .get(rb_lid as usize)
            .ok_or(VmTrap::Unreachable)?
            .kind
        else {
            return Err(VmTrap::Unreachable);
        };
        let cap_u = cap as usize;
        if cap_u == 0 {
            return Err(VmTrap::Unreachable);
        }
        let hdr = self.mem_read(region, off, 16)?;
        let head = read_u64_le(&hdr[..8]) as usize;
        let len = read_u64_le(&hdr[8..16]) as usize;
        if head >= cap_u || len > cap_u {
            return Err(VmTrap::Unreachable);
        }
        Ok((head, len))
    }

    fn ringbuf_meta_by_lid(
        &self,
        rb_lid: LayoutId,
    ) -> Result<(usize, usize, usize, usize, Option<LayoutKind>), VmTrap> {
        let m = self.module.module();
        let LayoutKind::RingBuf {
            elem_layout,
            cap,
            stride,
            slots_off,
        } = m.layouts.get(rb_lid as usize).ok_or(VmTrap::Unreachable)?.kind
        else {
            return Err(VmTrap::Unreachable);
        };
        let el = m.layouts.get(elem_layout as usize).ok_or(VmTrap::Unreachable)?;
        let leaf_kind = if el.is_leaf() {
            Some(el.kind.clone())
        } else {
            None
        };
        Ok((
            cap as usize,
            stride as usize,
            slots_off as usize,
            el.size as usize,
            leaf_kind,
        ))
    }

    fn write_ringbuf_slot_direct(
        &mut self,
        rb_region: u8,
        slot_abs_off: usize,
        elem_size: usize,
        leaf_kind: Option<&LayoutKind>,
        val_lo: u64,
        val_hi: u64,
    ) -> Result<(), VmTrap> {
        if let Some(kind) = leaf_kind {
            self.store_leaf_at(rb_region, slot_abs_off, kind, val_lo, val_hi)
        } else {
            let (sr, soff) = decode_ptr(val_lo)?;
            self.copy_mem(rb_region, slot_abs_off, sr, soff, elem_size)
        }
    }

    fn write_option_from_mem_by_lid(
        &mut self,
        dst_ptr: u64,
        opt_lid: LayoutId,
        src_opt: Option<(u8, usize, usize)>,
    ) -> Result<(), VmTrap> {
        let (dr, doff) = decode_ptr(dst_ptr)?;
        let (opt_size, payload_off) = {
            let opt_lay = self
                .module
                .module()
                .layouts
                .get(opt_lid as usize)
                .ok_or(VmTrap::Unreachable)?;
            let LayoutKind::Option { payload_off, .. } = opt_lay.kind else {
                return Err(VmTrap::Unreachable);
            };
            (opt_lay.size as usize, payload_off as usize)
        };
        match src_opt {
            None => self.write_init_variant(dr, doff, opt_size, 1, 0),
            Some((sr, soff, esz)) => {
                self.write_init_variant(dr, doff, opt_size, 1, 1)?;
                let target = doff.checked_add(payload_off).ok_or(VmTrap::Unreachable)?;
                self.copy_mem(dr, target, sr, soff, esz)
            }
        }
    }

    /// 供 Tier-0 与 Tier-1 JIT/AOT 共用的 Step 3B `.jbc` v0.3 单源编解码与字符串拼接入口。
    ///
    /// `args = [dst_ptr, a_lo, a_hi_or_b, dst_lid]`：
    /// - `LayoutDebug (0x9E)` / `LayoutToJson (0x9F)` / `StrConcat (0xAE)` 返回新 `Str` 句柄；
    /// - `LayoutToBytes (0xAC)` / `LayoutFromBytes (0xAD)` / `LayoutFromJson (0xAB)` 强制校验 `dst_ptr` 位于 `REGION_STACK` 后原地写入 `stack_mem`。
    pub fn jit_derive_or_str_op(
        &mut self,
        op_u8: u8,
        aux: u8,
        lid: LayoutId,
        args: [u64; 4],
    ) -> Result<u64, VmTrap> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        match op {
            Opcode::StrConcat => {
                let s1 = self
                    .strings
                    .get(args[1] as usize)
                    .ok_or(VmTrap::Unreachable)?;
                let s2 = self
                    .strings
                    .get(args[2] as usize)
                    .ok_or(VmTrap::Unreachable)?;
                let total = s1
                    .len()
                    .checked_add(s2.len())
                    .ok_or_else(|| VmTrap::HostError("string concat overflow".to_string()))?;
                if total > crate::derive_codec::MAX_SINGLE_STR_BYTES {
                    return Err(VmTrap::HostError(format!(
                        "string length {total} exceeds single-string limit {}",
                        crate::derive_codec::MAX_SINGLE_STR_BYTES
                    )));
                }
                if total == 0 {
                    return Ok(0);
                }
                let mut combined = String::with_capacity(total);
                combined.push_str(s1);
                combined.push_str(s2);
                self.intern_dynamic_str_checked(combined)
            }
            Opcode::LayoutDebug => {
                let rendered = crate::derive_codec::format_layout_debug_entry(
                    &self.module.module().layouts,
                    &self.strings,
                    self.cold_mem_slice(),
                    &self.stack_mem,
                    lid,
                    args[1],
                    args[2],
                    aux != 0,
                )
                .map_err(|msg| {
                    if msg.contains("size limit") {
                        VmTrap::HostError(msg)
                    } else {
                        VmTrap::Unreachable
                    }
                })?;
                self.intern_dynamic_str_checked(rendered)
            }
            Opcode::LayoutToJson => {
                let rendered = crate::derive_codec::encode_layout_json_entry(
                    &self.module.module().layouts,
                    &self.strings,
                    self.cold_mem_slice(),
                    &self.stack_mem,
                    lid,
                    args[1],
                    args[2],
                )
                .map_err(|msg| {
                    if msg.contains("size limit") {
                        VmTrap::HostError(msg)
                    } else {
                        VmTrap::Unreachable
                    }
                })?;
                self.intern_dynamic_str_checked(rendered)
            }
            Opcode::LayoutToBytes => {
                let (dr, doff) = decode_ptr(args[0])?;
                if dr != REGION_STACK {
                    return Err(VmTrap::Unreachable);
                }
                let arr_lid = args[3] as LayoutId;
                let dst_len = match self.module.module().layouts.get(arr_lid as usize).map(|l| &l.kind) {
                    Some(LayoutKind::Array { cap, .. }) => *cap as usize,
                    _ => return Err(VmTrap::Unreachable),
                };
                let cold_len = self.cold_mem_slice().len();
                // 借助局部借用拆分，确保 `encode_layout_bytes_entry` 全程零堆原地读写
                let layouts = &self.module.module().layouts;
                let cold = &self.cold_mem[..cold_len];
                crate::derive_codec::encode_layout_bytes_entry(
                    layouts,
                    cold,
                    &mut self.stack_mem,
                    doff,
                    dst_len,
                    lid,
                    args[1],
                    args[2],
                )
                .map_err(|_| VmTrap::Unreachable)?;
                Ok(0)
            }
            Opcode::LayoutFromBytes => {
                let (dr, doff) = decode_ptr(args[0])?;
                if dr != REGION_STACK {
                    return Err(VmTrap::Unreachable);
                }
                let res_lid = args[3] as LayoutId;
                let (res_size, payload_off, ok_size) = {
                    let layouts = &self.module.module().layouts;
                    let res_lay = layouts.get(res_lid as usize).ok_or(VmTrap::Unreachable)?;
                    let LayoutKind::Result {
                        payload_off,
                        ok_layout,
                        ..
                    } = res_lay.kind
                    else {
                        return Err(VmTrap::Unreachable);
                    };
                    if ok_layout != lid {
                        return Err(VmTrap::Unreachable);
                    }
                    let ok_lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
                    (res_lay.size as usize, payload_off as usize, ok_lay.size as usize)
                };
                let res_end = doff.checked_add(res_size).ok_or(VmTrap::Unreachable)?;
                if res_end > self.stack_mem.len() {
                    return Err(VmTrap::Unreachable);
                }
                let (sr, soff, slen) = decode_slice(args[1])?;
                let src_end = soff.checked_add(slen).ok_or(VmTrap::Unreachable)?;

                let decode_res: Result<(), String> = if sr == crate::abi::REGION_COLD {
                    let src = self
                        .cold_mem
                        .get(soff..src_end)
                        .ok_or(VmTrap::Unreachable)?;
                    self.stack_mem[doff..res_end].fill(0);
                    let pay_start = doff + payload_off;
                    crate::derive_codec::decode_layout_bytes_into(
                        &self.module.module().layouts,
                        lid,
                        src,
                        &mut self.stack_mem[pay_start..pay_start + ok_size],
                    )
                } else if sr == REGION_STACK {
                    if src_end > self.stack_mem.len() {
                        return Err(VmTrap::Unreachable);
                    }
                    let pay_start = doff + payload_off;
                    // 若源切片与目标 Result 槽不重叠则直接原地零堆解码，重叠则退避栈安全报错
                    if src_end <= doff {
                        let (left, right) = self.stack_mem.split_at_mut(doff);
                        let src = &left[soff..src_end];
                        right[..res_size].fill(0);
                        crate::derive_codec::decode_layout_bytes_into(
                            &self.module.module().layouts,
                            lid,
                            src,
                            &mut right[payload_off..payload_off + ok_size],
                        )
                    } else if res_end <= soff {
                        let (left, right) = self.stack_mem.split_at_mut(soff);
                        left[doff..res_end].fill(0);
                        let src = &right[..slen];
                        crate::derive_codec::decode_layout_bytes_into(
                            &self.module.module().layouts,
                            lid,
                            src,
                            &mut left[pay_start..pay_start + ok_size],
                        )
                    } else {
                        return Err(VmTrap::Unreachable);
                    }
                } else {
                    return Err(VmTrap::Unreachable);
                };

                match decode_res {
                    Ok(()) => {
                        self.stack_mem[doff] = 0; // Result::Ok tag
                        Ok(0)
                    }
                    Err(msg) => {
                        let err_h = self.intern_dynamic_str_checked(msg)?;
                        self.stack_mem[doff..res_end].fill(0);
                        self.stack_mem[doff] = 1; // Result::Err tag
                        let pay_start = doff + payload_off;
                        self.stack_mem[pay_start..pay_start + 8]
                            .copy_from_slice(&err_h.to_le_bytes());
                        Ok(0)
                    }
                }
            }
            Opcode::LayoutFromJson => {
                let (dr, doff) = decode_ptr(args[0])?;
                if dr != REGION_STACK {
                    return Err(VmTrap::Unreachable);
                }
                let res_lid = args[3] as LayoutId;
                let (res_size, payload_off, ok_size) = {
                    let layouts = &self.module.module().layouts;
                    let res_lay = layouts.get(res_lid as usize).ok_or(VmTrap::Unreachable)?;
                    let LayoutKind::Result {
                        payload_off,
                        ok_layout,
                        ..
                    } = res_lay.kind
                    else {
                        return Err(VmTrap::Unreachable);
                    };
                    if ok_layout != lid {
                        return Err(VmTrap::Unreachable);
                    }
                    let ok_lay = layouts.get(lid as usize).ok_or(VmTrap::Unreachable)?;
                    (res_lay.size as usize, payload_off as usize, ok_lay.size as usize)
                };
                let res_end = doff.checked_add(res_size).ok_or(VmTrap::Unreachable)?;
                if res_end > self.stack_mem.len() {
                    return Err(VmTrap::Unreachable);
                }
                let input = self
                    .strings
                    .get(args[1] as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .clone();
                self.stack_mem[doff..res_end].fill(0);
                let pay_start = doff + payload_off;
                let mut new_strs: Vec<String> = Vec::new();
                let base_str_idx = self.strings.len();
                let decode_res = crate::derive_codec::decode_layout_json_into(
                    &self.module.module().layouts,
                    lid,
                    &input,
                    &mut self.stack_mem[pay_start..pay_start + ok_size],
                    |s| {
                        if s.is_empty() {
                            return Ok(0);
                        }
                        let idx = (base_str_idx + new_strs.len()) as u64;
                        new_strs.push(s);
                        Ok(idx)
                    },
                );
                match decode_res {
                    Ok(()) => {
                        let add_bytes: usize = new_strs.iter().map(String::len).sum();
                        let dyn_count = self.strings.len().saturating_sub(self.const_string_count);
                        if dyn_count.saturating_add(new_strs.len()) > 1_000_000
                            || self.dynamic_str_bytes.saturating_add(add_bytes) > 64 * 1024 * 1024
                        {
                            return Err(VmTrap::HostError(
                                "string arena limit exceeded".to_string(),
                            ));
                        }
                        for s in new_strs {
                            self.intern_dynamic_str_checked(s)?;
                        }
                        self.stack_mem[doff] = 0; // Result::Ok tag
                        Ok(0)
                    }
                    Err(msg) => {
                        let err_h = self.intern_dynamic_str_checked(msg)?;
                        self.stack_mem[doff..res_end].fill(0);
                        self.stack_mem[doff] = 1; // Result::Err tag
                        self.stack_mem[pay_start..pay_start + 8]
                            .copy_from_slice(&err_h.to_le_bytes());
                        Ok(0)
                    }
                }
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    /// 供 JIT `PushHandler (0xA9)` 直接传入捕获槽切片压入链式处理器。
    pub fn jit_push_handler(&mut self, hid: u32, captures: &[u64]) -> Result<(), VmTrap> {
        let (eff_id, cslots) = {
            let h = self
                .module
                .module()
                .effect_handlers
                .get(hid as usize)
                .ok_or(VmTrap::Unreachable)?;
            (h.eff_id, h.capture_reg_tys.len())
        };
        if captures.len() != cslots {
            return Err(VmTrap::Unreachable);
        }
        let idx = self.handler_nodes.len();
        self.handler_nodes.push(HandlerNode {
            handler_id: hid,
            eff_id,
            captures: captures.to_vec(),
            parent: self.active_handler,
        });
        self.active_handler = Some(idx);
        Ok(())
    }

    /// 供 JIT `PopHandler (0xAA)` 严格 LIFO 弹出当前词法处理器节点。
    pub fn jit_pop_handler(&mut self) -> Result<(), VmTrap> {
        let Some(idx) = self.active_handler else {
            return Err(VmTrap::Unreachable);
        };
        let parent = self
            .handler_nodes
            .get(idx)
            .ok_or(VmTrap::Unreachable)?
            .parent;
        self.active_handler = parent;
        if idx + 1 == self.handler_nodes.len() {
            self.handler_nodes.pop();
        }
        Ok(())
    }

    /// 供 JIT `EffectCall (0xA1)` 统一派发：优先命中活跃 `with` 处理器链（支持重入 Tier-1/Tier-0），
    /// 否则解封参数调用外部 `HostHandler`。
    pub fn jit_effect_call(
        &mut self,
        site_id: u32,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        let cs = *self
            .module
            .module()
            .effect_call_sites
            .get(site_id as usize)
            .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?;

        // 1. 优先命中当前链式活跃 with 处理器（非重入屏蔽：切为 parent_h）
        if let Some((h_fn_id, captures, parent_h)) =
            self.lookup_handler_fn(self.active_handler, cs.eff_id, cs.method_idx)
        {
            let (has_sret, pslots_eff) = {
                let m = &self.module.module().effects[cs.eff_id as usize].methods
                    [cs.method_idx as usize];
                (m.has_sret, m.param_reg_tys.len())
            };
            if raw_args.len() < pslots_eff {
                return Err(Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())));
            }
            let mut full_args = Vec::with_capacity(captures.len() + pslots_eff);
            if has_sret {
                full_args.push(raw_args[0]);
                full_args.extend_from_slice(&captures);
                full_args.extend_from_slice(&raw_args[1..pslots_eff]);
            } else {
                full_args.extend_from_slice(&captures);
                full_args.extend_from_slice(&raw_args[..pslots_eff]);
            }
            let prev_active = self.active_handler;
            self.active_handler = parent_h;
            let call_res = self.invoke_entry(h_fn_id, &full_args, host, tier1);
            self.active_handler = prev_active;
            return call_res.map_err(Box::new);
        }

        // 2. 派发至外部 HostHandler
        let (eff_id_str, method_name, has_sret, sret_lid, param_tys, ret_rt) = {
            let m = self.module.module();
            let eff = m
                .effects
                .get(cs.eff_id as usize)
                .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?;
            let meth = eff
                .methods
                .get(cs.method_idx as usize)
                .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?;
            (
                eff.canonical_id.clone(),
                meth.name.clone(),
                meth.has_sret,
                meth.sret_layout_id,
                meth.param_reg_tys.clone(),
                meth.ret_reg_ty,
            )
        };
        if raw_args.len() < param_tys.len() {
            return Err(Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())));
        }

        let mut sret_ptr_val: Option<u64> = None;
        let mut k = 0usize;
        if has_sret {
            sret_ptr_val = Some(raw_args[0]);
            k = 1;
        }
        let mut host_args = Vec::with_capacity(param_tys.len());
        while k < param_tys.len() {
            match param_tys[k] {
                RegTy::Void => {
                    host_args.push(HostVal::Unit);
                    k += 1;
                }
                RegTy::Bool => {
                    host_args.push(HostVal::Bool(raw_args[k] != 0));
                    k += 1;
                }
                RegTy::I8 => {
                    host_args.push(HostVal::I8(raw_args[k] as i8));
                    k += 1;
                }
                RegTy::I16 => {
                    host_args.push(HostVal::I16(raw_args[k] as i16));
                    k += 1;
                }
                RegTy::I32 => {
                    host_args.push(HostVal::I32(raw_args[k] as i32));
                    k += 1;
                }
                RegTy::I64 => {
                    host_args.push(HostVal::I64(raw_args[k] as i64));
                    k += 1;
                }
                RegTy::U8 => {
                    host_args.push(HostVal::U8(raw_args[k] as u8));
                    k += 1;
                }
                RegTy::U16 => {
                    host_args.push(HostVal::U16(raw_args[k] as u16));
                    k += 1;
                }
                RegTy::U32 => {
                    host_args.push(HostVal::U32(raw_args[k] as u32));
                    k += 1;
                }
                RegTy::U64 => {
                    host_args.push(HostVal::U64(raw_args[k]));
                    k += 1;
                }
                RegTy::I128Lo => {
                    if k + 1 >= raw_args.len() {
                        return Err(Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())));
                    }
                    host_args.push(HostVal::I128(combine_i128(raw_args[k], raw_args[k + 1])));
                    k += 2;
                }
                RegTy::Str => {
                    let s = self
                        .strings
                        .get(raw_args[k] as usize)
                        .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?
                        .clone();
                    host_args.push(HostVal::Str(s));
                    k += 1;
                }
                RegTy::MutPtr(lid) | RegTy::ConstPtr(lid) | RegTy::StateView(lid) => {
                    let (reg, off) = decode_ptr(raw_args[k])
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    let sz = self.module.module().layouts[lid as usize].size as usize;
                    let data = self
                        .mem_read(reg, off, sz)
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    let hv = self
                        .unmarshal_layout_to_host_val(lid, data)
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    host_args.push(hv);
                    k += 1;
                }
                RegTy::Slice(elid) => {
                    let (reg, len, off) = decode_slice(raw_args[k])
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    let el = &self.module.module().layouts[elid as usize];
                    let stride = align_up_usize(el.size as usize, (el.align as usize).max(1))
                        .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?;
                    let total = len
                        .checked_mul(stride)
                        .ok_or_else(|| Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())))?;
                    let data = self
                        .mem_read(reg, off, total)
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    if el.contains_str() {
                        let esz = el.size as usize;
                        let mut items = Vec::with_capacity(len);
                        for i in 0..len {
                            let es = &data[i * stride..i * stride + esz];
                            items.push(
                                self.unmarshal_layout_structured(elid, es)
                                    .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?,
                            );
                        }
                        host_args.push(HostVal::Array(items));
                    } else {
                        host_args.push(HostVal::SliceBytes {
                            elem_stride: stride,
                            len,
                            data: data.to_vec(),
                        });
                    }
                    k += 1;
                }
                RegTy::OptSlice(_) | RegTy::I128Hi => {
                    return Err(Box::new(VmTrapError::new(VmTrap::Unreachable, Vec::new())));
                }
            }
        }

        let host_res = host
            .call_effect(&eff_id_str, &method_name, &host_args)
            .map_err(|msg| Box::new(VmTrapError::new(VmTrap::HostError(msg), Vec::new())))?;

        if let Some(sret_ptr) = sret_ptr_val {
            let buf = self
                .marshal_host_val_to_layout(sret_lid, &host_res)
                .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
            let (dr, doff) = decode_ptr(sret_ptr)
                .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
            self.mem_write_copy(dr, doff, &buf)
                .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
            return Ok(RawRet::Void);
        }

        match (ret_rt, host_res) {
            (RegTy::Void, HostVal::Unit) => Ok(RawRet::Void),
            (RegTy::I128Lo, HostVal::I128(v)) => {
                let (lo, hi) = split_i128(v);
                Ok(RawRet::I128(lo, hi))
            }
            (rt, hv) => {
                let raw = self
                    .marshal_scalar_host_val(rt, &hv)
                    .map_err(|msg| Box::new(VmTrapError::new(VmTrap::HostError(msg), Vec::new())))?;
                Ok(RawRet::Val(raw))
            }
        }
    }

    /// 供 JIT `Call` 未编译槽位回退调用（同时支持在 `Tiered` 模式下触发单函数懒编译升级）。
    pub fn jit_call_fallback(
        &mut self,
        callee_id: u32,
        raw_args: &[u64],
        host: &mut dyn HostHandler,
        tier1: Option<&dyn Tier1Engine>,
    ) -> Result<RawRet, Box<VmTrapError>> {
        self.invoke_entry(callee_id, raw_args, host, tier1)
            .map_err(Box::new)
    }

    /// 供 `Vm::call_raw` 校验单个裸实参是否符合形参 `RegTy` 安全不变量。
    pub(crate) fn validate_raw_arg(&self, rt: RegTy, raw: u64) -> Result<(), VmTrap> {
        match rt {
            RegTy::Void | RegTy::I64 | RegTy::U64 | RegTy::I128Lo | RegTy::I128Hi => Ok(()),
            RegTy::Bool => {
                if raw <= 1 {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!("invalid raw Bool value {raw}")))
                }
            }
            RegTy::I8 => {
                if ((raw as i8) as i64) as u64 == raw {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!(
                        "non-canonical raw I8 value 0x{raw:x}"
                    )))
                }
            }
            RegTy::I16 => {
                if ((raw as i16) as i64) as u64 == raw {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!(
                        "non-canonical raw I16 value 0x{raw:x}"
                    )))
                }
            }
            RegTy::I32 => {
                if ((raw as i32) as i64) as u64 == raw {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!(
                        "non-canonical raw I32 value 0x{raw:x}"
                    )))
                }
            }
            RegTy::U8 => {
                if raw <= u8::MAX as u64 {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!("raw U8 out of range: {raw}")))
                }
            }
            RegTy::U16 => {
                if raw <= u16::MAX as u64 {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!("raw U16 out of range: {raw}")))
                }
            }
            RegTy::U32 => {
                if raw <= u32::MAX as u64 {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!("raw U32 out of range: {raw}")))
                }
            }
            RegTy::Str => {
                if (raw as usize) < self.strings.len() {
                    Ok(())
                } else {
                    Err(VmTrap::HostError(format!(
                        "raw Str handle {raw} out of bounds (len={})",
                        self.strings.len()
                    )))
                }
            }
            RegTy::StateView(lid) => {
                let Some((region, off)) = decode_ptr_raw(raw) else {
                    return Err(VmTrap::HostError("invalid raw StateView pointer bits".to_string()));
                };
                if region != crate::abi::REGION_COLD {
                    return Err(VmTrap::HostError(
                        "raw StateView pointer must target REGION_COLD".to_string(),
                    ));
                }
                if !self.has_cold_schema(lid) {
                    return Err(VmTrap::ColdSchemaMismatch(format!(
                        "StateView(L{lid}) missing cold schema entry"
                    )));
                }
                let lay = self
                    .module
                    .module()
                    .layouts
                    .get(lid as usize)
                    .ok_or_else(|| VmTrap::HostError(format!("invalid layout L{lid}")))?;
                let align = (lay.align as usize).max(1);
                if off % align != 0 {
                    return Err(VmTrap::HostError(format!(
                        "raw StateView offset {off} unaligned for align {align}"
                    )));
                }
                let end = off
                    .checked_add(lay.size as usize)
                    .ok_or_else(|| VmTrap::HostError("raw StateView offset overflow".to_string()))?;
                if end > self.cold_mem_slice().len() {
                    return Err(VmTrap::HostError(format!(
                        "raw StateView range {off}..{end} exceeds cold_mem len {}",
                        self.cold_mem_slice().len()
                    )));
                }
                Ok(())
            }
            RegTy::MutPtr(_) | RegTy::ConstPtr(_) | RegTy::Slice(_) | RegTy::OptSlice(_) => {
                Err(VmTrap::HostError(format!(
                    "call_raw rejects raw pointer/slice parameter {rt:?}; use Vm::call"
                )))
            }
        }
    }
}
