//! `jian-vm` 供 `jian-jit` 复用的纯安全单源运行期桥接原语（Step 3A §2.2 / §3.3）。
//!
//! 严格 `#![forbid(unsafe_code)]`，所有复杂/慢路径指令（窄位宽、`I128`、结构相等、`FixedStr`、
//! `RingBuf`、`FixedFromInt`、`EffectCall`、`PushHandler`/`PopHandler`、回退 `Call`）直接调用
//! `VmCore` 内部单源实现，彻底消除 Tier-0 与 Tier-1 语义分叉。

use crate::abi::{decode_ptr_raw, encode_ptr, IntWidth, OPT_SLICE_NONE, REGION_STACK};
use crate::hot_heap::{
    decode_hot_val_from_key, extract_hot_key_and_val, extract_hot_val_from_reg_or_mem,
    maybe_compact_map, maybe_compact_set, parse_hot_json, parse_hot_json_decimal_lexeme,
    stringify_hot_json, update_json_container_meta, write_hot_val_to_slice, ActiveHotFrame,
    HotGcRoots, HotJsonNode, HotJsonParseErr, HotMapState, HotObjKind, HotSetState, HotVal,
    MAX_HOT_JSON_DEPTH,
};
use crate::jbc::{
    code_to_int_width, ArithOp, CmpCond, HotJsonOp, HotListOp, HotMapOp, HotNewKind, HotSetOp,
    HotStrBufOp, IntMethodOp, JbcModule, Opcode, RegTy, StrOpKind,
};
use crate::jbc_verify::VerifiedModule;
use crate::jit_hook::Tier1Engine;
use crate::layout::{LayoutId, LayoutKind};
use crate::vm::{
    align_up_usize, combine_i128, decode_ptr, decode_slice, encode_i128_for_width,
    eval_int_checked_abs, eval_int_checked_bin, eval_int_method, eval_narrow_bin, eval_narrow_neg,
    read_u64_le, split_i128, HandlerNode, HostHandler, HostVal, RawRet, TrapFrame, VmConfig,
    VmCore, VmTrap, VmTrapError,
};
use std::collections::HashMap;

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
            Opcode::StrOp => {
                let kind = StrOpKind::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                self.exec_str_op(kind, lid, args)
            }
            Opcode::LayoutDebug => {
                let rendered = crate::derive_codec::format_layout_debug_entry_with_hot_heap(
                    &self.module.module().layouts,
                    &self.strings,
                    self.cold_mem_slice(),
                    &self.stack_mem,
                    Some(&self.hot_heap),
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
                let (sr, slen, soff) = decode_slice(args[1])?;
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
                RegTy::HotHandle(lid) => {
                    self.hot_heap
                        .validate_handle(raw_args[k], Some(lid))
                        .map_err(|t| Box::new(VmTrapError::new(t, Vec::new())))?;
                    host_args.push(HostVal::HotHandle(raw_args[k]));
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
                    if el.contains_str() || el.contains_hot_handle() {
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
            RegTy::HotHandle(lid) => self.hot_heap.validate_handle(raw, Some(lid)).map(|_| ()),
            RegTy::MutPtr(_) | RegTy::ConstPtr(_) | RegTy::Slice(_) | RegTy::OptSlice(_) => {
                Err(VmTrap::HostError(format!(
                    "call_raw rejects raw pointer/slice parameter {rt:?}; use Vm::call"
                )))
            }
        }
    }

    // ==================== `std::hot` Shadow Hot Frame Stack 与 0xB0..=0xBB 运行期桥接 ====================

    /// 返回当前执行是否处于双槽热更槽位。
    #[inline]
    pub fn in_hotfix_slot(&self) -> bool {
        self.in_hotfix_slot
    }

    /// 返回当前活跃热句柄影子帧栈长度（供 JIT FFI unwind 回滚标记使用）。
    #[inline]
    pub fn active_hot_frames_len(&self) -> usize {
        self.active_hot_frames.len()
    }

    /// 截断活跃热句柄影子帧栈至给定水位（仅在 FFI 异常 unwind 回滚时调用）。
    #[inline]
    pub fn truncate_active_hot_frames(&mut self, len: usize) {
        self.active_hot_frames.truncate(len);
    }

    /// JIT 同步函数序言入帧：预留 `num_regs` 寄存器镜像槽并压入 `ActiveHotFrame`，返回 `reg_base`。
    pub fn push_active_hot_frame_checked(
        &mut self,
        fn_id: usize,
        num_regs: usize,
        frame_base: usize,
    ) -> Result<usize, VmTrap> {
        let reg_base = self.reg_top;
        let reg_alloc = num_regs.max(1);
        let new_reg_top = reg_base.checked_add(reg_alloc).ok_or(VmTrap::StackOverflow)?;
        if new_reg_top > self.config.max_regs_total || new_reg_top > self.reg_stack.len() {
            return Err(VmTrap::StackOverflow);
        }
        if num_regs > 0 {
            self.reg_stack[reg_base..reg_base + num_regs].fill(0);
        }
        self.reg_top = new_reg_top;
        self.active_hot_frames.push(ActiveHotFrame {
            is_hotfix_slot: self.in_hotfix_slot,
            fn_id,
            reg_base,
            frame_base,
        });
        Ok(reg_base)
    }

    /// JIT 同步函数尾声出帧：按 `saved_reg_top` 精确弹出 `ActiveHotFrame` 并还原 `reg_top`。
    #[inline]
    pub fn pop_active_hot_frame(&mut self, saved_reg_top: usize) {
        if self
            .active_hot_frames
            .last()
            .is_some_and(|f| f.reg_base == saved_reg_top)
        {
            self.active_hot_frames.pop();
        }
        self.reg_top = saved_reg_top;
    }

    #[inline]
    fn charge_hot_work_fuel(&mut self, work: usize) -> Result<(), VmTrap> {
        if self.config.fuel_limit.is_some() && work >= 64 {
            let extra = (work / 64) as u64;
            if self.fuel_remaining < extra {
                self.fuel_remaining = 0;
                return Err(VmTrap::OutOfFuel);
            }
            self.fuel_remaining -= extra;
        }
        Ok(())
    }

    fn write_option_hot_val(
        &mut self,
        opt_ptr: u64,
        opt_lid: LayoutId,
        val_opt: Option<&HotVal>,
    ) -> Result<(), VmTrap> {
        let (dr, doff) = decode_ptr(opt_ptr)?;
        if dr != REGION_STACK {
            return Err(VmTrap::Unreachable);
        }
        let (opt_size, payload_off, some_lid, some_size) = {
            let layouts = &self.module.module().layouts;
            let opt_lay = layouts.get(opt_lid as usize).ok_or(VmTrap::Unreachable)?;
            let LayoutKind::Option {
                payload_off,
                some_layout,
            } = opt_lay.kind
            else {
                return Err(VmTrap::Unreachable);
            };
            let some_lay = layouts.get(some_layout as usize).ok_or(VmTrap::Unreachable)?;
            (
                opt_lay.size as usize,
                payload_off as usize,
                some_layout,
                some_lay.size as usize,
            )
        };
        let end = doff.checked_add(opt_size).ok_or(VmTrap::Unreachable)?;
        if end > self.stack_mem.len() {
            return Err(VmTrap::Unreachable);
        }
        self.stack_mem[doff..end].fill(0);
        let Some(val) = val_opt else {
            return Ok(());
        };
        self.stack_mem[doff] = 1;
        if some_size == 0 {
            return Ok(());
        }
        let pay_start = doff + payload_off;
        if some_size <= 256 {
            let mut tmp = [0u8; 256];
            write_hot_val_to_slice(
                &self.module.module().layouts,
                some_lid,
                val,
                &mut tmp[..some_size],
                |s| {
                    Self::intern_dynamic_str_checked_parts(
                        &mut self.strings,
                        self.const_string_count,
                        &mut self.dynamic_str_bytes,
                        &mut self.stats,
                        s,
                    )
                },
            )?;
            self.stack_mem[pay_start..pay_start + some_size].copy_from_slice(&tmp[..some_size]);
        } else {
            let mut tmp = vec![0u8; some_size];
            write_hot_val_to_slice(
                &self.module.module().layouts,
                some_lid,
                val,
                &mut tmp,
                |s| {
                    Self::intern_dynamic_str_checked_parts(
                        &mut self.strings,
                        self.const_string_count,
                        &mut self.dynamic_str_bytes,
                        &mut self.stats,
                        s,
                    )
                },
            )?;
            self.stack_mem[pay_start..pay_start + some_size].copy_from_slice(&tmp);
        }
        Ok(())
    }

    fn write_result_hot_json(
        &mut self,
        res_ptr: u64,
        res_lid: LayoutId,
        outcome: Result<u64, String>,
    ) -> Result<(), VmTrap> {
        let (dr, doff) = decode_ptr(res_ptr)?;
        if dr != REGION_STACK {
            return Err(VmTrap::Unreachable);
        }
        let (res_size, payload_off) = {
            let res_lay = self
                .module
                .module()
                .layouts
                .get(res_lid as usize)
                .ok_or(VmTrap::Unreachable)?;
            let LayoutKind::Result { payload_off, .. } = res_lay.kind else {
                return Err(VmTrap::Unreachable);
            };
            (res_lay.size as usize, payload_off as usize)
        };
        let end = doff.checked_add(res_size).ok_or(VmTrap::Unreachable)?;
        if end > self.stack_mem.len() || payload_off.saturating_add(8) > res_size {
            return Err(VmTrap::Unreachable);
        }
        self.stack_mem[doff..end].fill(0);
        let pay_start = doff + payload_off;
        match outcome {
            Ok(h) => {
                self.stack_mem[doff] = 0;
                self.stack_mem[pay_start..pay_start + 8].copy_from_slice(&h.to_le_bytes());
            }
            Err(msg) => {
                let err_h = self.intern_dynamic_str_checked(msg)?;
                self.stack_mem[doff] = 1;
                self.stack_mem[pay_start..pay_start + 8].copy_from_slice(&err_h.to_le_bytes());
            }
        }
        Ok(())
    }

    /// `std::hot` 隔离托管堆指令 `0xB0..=0xBB` 单源实现（Tier-0 与 Tier-1 100% 共用）。
    pub fn jit_hot_heap_op(
        &mut self,
        op_u8: u8,
        aux: u8,
        extra_u32: u32,
        args: &[u64],
    ) -> Result<u64, VmTrap> {
        let op = Opcode::from_u8(op_u8).ok_or(VmTrap::Unreachable)?;
        macro_rules! mk_roots {
            ($temp:expr) => {
                HotGcRoots {
                    module: self.module.module(),
                    in_hotfix_slot: self.in_hotfix_slot,
                    active_hot_frames: &self.active_hot_frames,
                    reg_stack: &self.reg_stack,
                    stack_mem: &self.stack_mem,
                    root_hot_stack_slots: &self.root_hot_stack_slots,
                    coro_pool: &self.coro_pool,
                    temp_roots: $temp,
                }
            };
        }

        match op {
            Opcode::HotNew => {
                let kind = HotNewKind::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let dst_lid = extra_u32;
                let a_val = args.first().copied().unwrap_or(0);
                let mut work = 0usize;
                let (approx, obj_kind) = match kind {
                    HotNewKind::StrBufNew => (24, HotObjKind::StrBuf(String::new())),
                    HotNewKind::StrBufWithCap => {
                        let cap = a_val as usize;
                        (
                            24usize.saturating_add(cap),
                            HotObjKind::StrBuf(String::with_capacity(cap.min(64 * 1024))),
                        )
                    }
                    HotNewKind::StrBufFromStr => {
                        let s = self
                            .strings
                            .get(a_val as usize)
                            .ok_or(VmTrap::Unreachable)?
                            .clone();
                        work = s.len();
                        (24usize.saturating_add(s.len()), HotObjKind::StrBuf(s))
                    }
                    HotNewKind::ListNew => (24, HotObjKind::List(Vec::new())),
                    HotNewKind::ListWithCap => {
                        let cap = a_val as usize;
                        (
                            24usize.saturating_add(cap.saturating_mul(8)),
                            HotObjKind::List(Vec::with_capacity(cap.min(4096))),
                        )
                    }
                    HotNewKind::MapNew => (
                        48,
                        HotObjKind::Map(HotMapState {
                            entries: Vec::new(),
                            index: HashMap::new(),
                            live_len: 0,
                            tombstones: 0,
                        }),
                    ),
                    HotNewKind::SetNew => (
                        48,
                        HotObjKind::Set(HotSetState {
                            entries: Vec::new(),
                            index: HashMap::new(),
                            live_len: 0,
                            tombstones: 0,
                        }),
                    ),
                    HotNewKind::JsonNull => (16, HotObjKind::Json(HotJsonNode::Null)),
                    HotNewKind::JsonBool => (16, HotObjKind::Json(HotJsonNode::Bool(a_val != 0))),
                    HotNewKind::JsonInt => (16, HotObjKind::Json(HotJsonNode::Int(a_val as i64))),
                    HotNewKind::JsonStr => {
                        let s = self
                            .strings
                            .get(a_val as usize)
                            .ok_or(VmTrap::Unreachable)?;
                        work = s.len();
                        (
                            16usize.saturating_add(s.len()),
                            HotObjKind::Json(HotJsonNode::Str(s.as_str().into())),
                        )
                    }
                    HotNewKind::JsonArray => (
                        24,
                        HotObjKind::Json(HotJsonNode::Array {
                            items: Vec::new(),
                            height: 1,
                            bytes: 24,
                        }),
                    ),
                    HotNewKind::JsonObject => (
                        24,
                        HotObjKind::Json(HotJsonNode::Object {
                            entries: Vec::new(),
                            height: 1,
                            bytes: 24,
                        }),
                    ),
                };
                let roots = mk_roots!(&[]);
                let h = self
                    .hot_heap
                    .alloc_obj(dst_lid, approx, obj_kind, Some(&roots), true)?;
                self.charge_hot_work_fuel(work)?;
                Ok(h)
            }
            Opcode::HotClone => {
                let src_h = *args.first().ok_or(VmTrap::Unreachable)?;
                let mut temp_roots = Vec::new();
                let mut work = 0usize;
                let roots = mk_roots!(&[]);
                let cloned = self.hot_heap.clone_handle(
                    self.module.module().layouts.as_slice(),
                    src_h,
                    &mut temp_roots,
                    Some(&roots),
                    &mut work,
                )?;
                self.charge_hot_work_fuel(work)?;
                Ok(cloned)
            }
            Opcode::HotCloneAgg => {
                let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                let src_ptr = *args.get(1).ok_or(VmTrap::Unreachable)?;
                let dst_lid = extra_u32;
                let (dr, doff) = decode_ptr(dst_ptr)?;
                if dr != REGION_STACK {
                    return Err(VmTrap::Unreachable);
                }
                let (sr, soff) = decode_ptr(src_ptr)?;
                let sz = self
                    .module
                    .module()
                    .layouts
                    .get(dst_lid as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .size as usize;
                let mut buf = self.mem_read(sr, soff, sz)?.to_vec();
                let mut temp_roots = Vec::new();
                let mut work = 0usize;
                {
                    let roots = mk_roots!(&[]);
                    self.hot_heap.clone_agg_handles_in_bytes(
                        self.module.module().layouts.as_slice(),
                        dst_lid,
                        &mut buf,
                        &mut temp_roots,
                        Some(&roots),
                        &mut work,
                    )?;
                }
                self.mem_write_copy(REGION_STACK, doff, &buf)?;
                self.charge_hot_work_fuel(work)?;
                Ok(0)
            }
            Opcode::HotLen => {
                let h = *args.first().ok_or(VmTrap::Unreachable)?;
                let idx = self.hot_heap.validate_handle(h, None)?;
                let obj = self.hot_heap.get_obj(idx)?;
                let len = match &obj.kind {
                    HotObjKind::StrBuf(s) => s.len(),
                    HotObjKind::List(v) => v.len(),
                    HotObjKind::Map(m) => m.live_len,
                    HotObjKind::Set(s) => s.live_len,
                    HotObjKind::Json(n) => match n {
                        HotJsonNode::Array { items, .. } => items.len(),
                        HotJsonNode::Object { entries, .. } => entries.len(),
                        _ => 0,
                    },
                };
                if aux == 0 {
                    Ok(len as u64)
                } else {
                    Ok(u64::from(len == 0))
                }
            }
            Opcode::HotClear => {
                let h = *args.first().ok_or(VmTrap::Unreachable)?;
                let idx = self.hot_heap.validate_handle(h, None)?;
                let (freed, work) = {
                    let obj = self.hot_heap.get_obj_mut(idx)?;
                    let (freed, work) = match &mut obj.kind {
                        HotObjKind::StrBuf(s) => {
                            let f = s.len();
                            s.clear();
                            (f, 0)
                        }
                        HotObjKind::List(v) => {
                            let w = v.len();
                            let f: usize = v.iter().map(HotVal::approx_bytes).sum();
                            v.clear();
                            (f, w)
                        }
                        HotObjKind::Map(m) => {
                            let w = m.entries.len();
                            let f: usize = m
                                .entries
                                .drain(..)
                                .flatten()
                                .map(|(k, v)| k.approx_bytes().saturating_add(v.approx_bytes()))
                                .sum();
                            m.index.clear();
                            m.live_len = 0;
                            m.tombstones = 0;
                            (f, w)
                        }
                        HotObjKind::Set(s) => {
                            let w = s.entries.len();
                            let f: usize = s
                                .entries
                                .drain(..)
                                .flatten()
                                .map(|(k, v)| k.approx_bytes().saturating_add(v.approx_bytes()))
                                .sum();
                            s.index.clear();
                            s.live_len = 0;
                            s.tombstones = 0;
                            (f, w)
                        }
                        HotObjKind::Json(_) => return Err(VmTrap::Unreachable),
                    };
                    obj.approx_bytes = obj.approx_bytes.saturating_sub(freed);
                    (freed, work)
                };
                self.hot_heap.sub_bytes(freed);
                self.charge_hot_work_fuel(work)?;
                Ok(0)
            }
            Opcode::HotStrBufOp => {
                let sop = HotStrBufOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let h = *args.first().ok_or(VmTrap::Unreachable)?;
                let idx = self.hot_heap.validate_handle(h, None)?;
                match sop {
                    HotStrBufOp::PushStr => {
                        let sh = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let delta = self
                            .strings
                            .get(sh as usize)
                            .ok_or(VmTrap::Unreachable)?
                            .len();
                        let roots = mk_roots!(&[]);
                        self.hot_heap
                            .check_and_add_bytes(delta, Some(&roots), true)?;
                        let s = self
                            .strings
                            .get(sh as usize)
                            .ok_or(VmTrap::Unreachable)?;
                        let obj = self.hot_heap.get_obj_mut(idx)?;
                        let HotObjKind::StrBuf(ref mut buf) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        buf.push_str(s);
                        obj.approx_bytes = obj.approx_bytes.saturating_add(delta);
                        self.charge_hot_work_fuel(delta)?;
                        Ok(0)
                    }
                    HotStrBufOp::PushByte => {
                        let b_raw = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let b = u8::try_from(b_raw).map_err(|_| VmTrap::Unreachable)?;
                        if b > 0x7F {
                            return Err(VmTrap::HostError(
                                "StrBuf::push_byte requires ASCII byte <= 0x7F".to_string(),
                            ));
                        }
                        let roots = mk_roots!(&[]);
                        self.hot_heap.check_and_add_bytes(1, Some(&roots), true)?;
                        let obj = self.hot_heap.get_obj_mut(idx)?;
                        let HotObjKind::StrBuf(ref mut buf) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        buf.push(b as char);
                        obj.approx_bytes = obj.approx_bytes.saturating_add(1);
                        Ok(0)
                    }
                    HotStrBufOp::AsStr => {
                        let (s, work) = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::StrBuf(ref buf) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            (buf.clone(), buf.len())
                        };
                        let sh = self.intern_dynamic_str_checked(s)?;
                        self.charge_hot_work_fuel(work)?;
                        Ok(sh)
                    }
                }
            }
            Opcode::HotListOp => {
                let lop = HotListOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                match lop {
                    HotListOp::Push => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                        let LayoutKind::HotList { elem_layout } =
                            self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let val = extract_hot_val_from_reg_or_mem(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            elem_layout,
                            *args.get(1).ok_or(VmTrap::Unreachable)?,
                            args.get(2).copied().unwrap_or(0),
                        )?;
                        let delta = val.approx_bytes();
                        let roots = mk_roots!(&[]);
                        self.hot_heap
                            .check_and_add_bytes(delta, Some(&roots), true)?;
                        self.hot_heap.write_barrier_val(&val);
                        let obj = self.hot_heap.get_obj_mut(idx)?;
                        let HotObjKind::List(ref mut items) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        items.push(val);
                        obj.approx_bytes = obj.approx_bytes.saturating_add(delta);
                        Ok(0)
                    }
                    HotListOp::Pop => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let popped = {
                            let obj = self.hot_heap.get_obj_mut(idx)?;
                            let HotObjKind::List(ref mut items) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let p = items.pop();
                            if let Some(ref v) = p {
                                obj.approx_bytes = obj.approx_bytes.saturating_sub(v.approx_bytes());
                            }
                            p
                        };
                        if let Some(ref v) = popped {
                            self.hot_heap.sub_bytes(v.approx_bytes());
                            self.hot_heap.read_barrier_val(v);
                        }
                        self.write_option_hot_val(dst_ptr, extra_u32, popped.as_ref())?;
                        Ok(0)
                    }
                    HotListOp::Get => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let pos = *args.get(2).ok_or(VmTrap::Unreachable)? as usize;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let got = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::List(ref items) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            items.get(pos).cloned()
                        };
                        // `List::get` 对可移动克隆元素执行深克隆，维持 MoveCloneable 值语义隔离并覆盖读出屏障。
                        let cloned = if let Some(ref v) = got {
                            let mut temp_roots = Vec::new();
                            let mut work = 0usize;
                            let cloned_v = {
                                let roots = mk_roots!(&[]);
                                self.hot_heap.clone_hot_val(
                                    self.module.module().layouts.as_slice(),
                                    v,
                                    &mut temp_roots,
                                    Some(&roots),
                                    &mut work,
                                )?
                            };
                            self.charge_hot_work_fuel(work)?;
                            Some(cloned_v)
                        } else {
                            None
                        };
                        self.write_option_hot_val(dst_ptr, extra_u32, cloned.as_ref())?;
                        Ok(0)
                    }
                    HotListOp::Set => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let pos = *args.get(1).ok_or(VmTrap::Unreachable)? as usize;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let (hlid, in_bounds, old_bytes) = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::List(ref items) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            if let Some(old) = items.get(pos) {
                                (obj.layout_id, true, old.approx_bytes())
                            } else {
                                (obj.layout_id, false, 0)
                            }
                        };
                        if !in_bounds {
                            return Ok(0);
                        }
                        let LayoutKind::HotList { elem_layout } =
                            self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let val = extract_hot_val_from_reg_or_mem(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            elem_layout,
                            *args.get(2).ok_or(VmTrap::Unreachable)?,
                            args.get(3).copied().unwrap_or(0),
                        )?;
                        let new_bytes = val.approx_bytes();
                        if new_bytes > old_bytes {
                            let roots = mk_roots!(&[]);
                            self.hot_heap.check_and_add_bytes(
                                new_bytes - old_bytes,
                                Some(&roots),
                                true,
                            )?;
                        } else if old_bytes > new_bytes {
                            self.hot_heap.sub_bytes(old_bytes - new_bytes);
                        }
                        self.hot_heap.write_barrier_val(&val);
                        let obj = self.hot_heap.get_obj_mut(idx)?;
                        let HotObjKind::List(ref mut items) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        items[pos] = val;
                        obj.approx_bytes = obj
                            .approx_bytes
                            .saturating_sub(old_bytes)
                            .saturating_add(new_bytes);
                        Ok(1)
                    }
                }
            }
            Opcode::HotMapOp => {
                let mop = HotMapOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                match mop {
                    HotMapOp::Insert => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                        let LayoutKind::HotMap {
                            key_layout,
                            val_layout,
                        } = self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let (key, key_val) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            key_layout,
                            *args.get(2).ok_or(VmTrap::Unreachable)?,
                            args.get(3).copied().unwrap_or(0),
                        )?;
                        let val = extract_hot_val_from_reg_or_mem(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            val_layout,
                            *args.get(4).ok_or(VmTrap::Unreachable)?,
                            args.get(5).copied().unwrap_or(0),
                        )?;
                        let existing_pos = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Map(ref m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            m.index.get(&key).copied()
                        };
                        let old_val = if let Some(pos) = existing_pos {
                            let new_vb = val.approx_bytes();
                            let old_vb = {
                                let obj = self.hot_heap.get_obj(idx)?;
                                let HotObjKind::Map(ref m) = obj.kind else {
                                    return Err(VmTrap::Unreachable);
                                };
                                m.entries[pos]
                                    .as_ref()
                                    .ok_or(VmTrap::Unreachable)?
                                    .1
                                    .approx_bytes()
                            };
                            if new_vb > old_vb {
                                let roots = mk_roots!(&[]);
                                self.hot_heap.check_and_add_bytes(
                                    new_vb - old_vb,
                                    Some(&roots),
                                    true,
                                )?;
                            } else if old_vb > new_vb {
                                self.hot_heap.sub_bytes(old_vb - new_vb);
                            }
                            self.hot_heap.write_barrier_val(&val);
                            let obj = self.hot_heap.get_obj_mut(idx)?;
                            let HotObjKind::Map(ref mut m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let slot = m.entries[pos].as_mut().ok_or(VmTrap::Unreachable)?;
                            let prev = std::mem::replace(&mut slot.1, val);
                            obj.approx_bytes = obj
                                .approx_bytes
                                .saturating_sub(old_vb)
                                .saturating_add(new_vb);
                            self.hot_heap.read_barrier_val(&prev);
                            Some(prev)
                        } else {
                            let delta = key.approx_bytes().saturating_add(val.approx_bytes());
                            let roots = mk_roots!(&[]);
                            self.hot_heap
                                .check_and_add_bytes(delta, Some(&roots), true)?;
                            self.hot_heap.write_barrier_val(&key_val);
                            self.hot_heap.write_barrier_val(&val);
                            let obj = self.hot_heap.get_obj_mut(idx)?;
                            let HotObjKind::Map(ref mut m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let pos = m.entries.len();
                            m.entries.push(Some((key.clone(), val)));
                            m.index.insert(key, pos);
                            m.live_len += 1;
                            obj.approx_bytes = obj.approx_bytes.saturating_add(delta);
                            None
                        };
                        self.write_option_hot_val(dst_ptr, extra_u32, old_val.as_ref())?;
                        Ok(0)
                    }
                    HotMapOp::Get => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                        let LayoutKind::HotMap { key_layout, .. } =
                            self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let (key, _) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            key_layout,
                            *args.get(2).ok_or(VmTrap::Unreachable)?,
                            args.get(3).copied().unwrap_or(0),
                        )?;
                        let got = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Map(ref m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            m.index
                                .get(&key)
                                .and_then(|&pos| m.entries.get(pos))
                                .and_then(|e| e.as_ref())
                                .map(|(_, v)| v.clone())
                        };
                        // `Map::get` 对可移动克隆值执行深克隆，维持值语义零别名并覆盖读出屏障。
                        let cloned = if let Some(ref v) = got {
                            let mut temp_roots = Vec::new();
                            let mut work = 0usize;
                            let cloned_v = {
                                let roots = mk_roots!(&[]);
                                self.hot_heap.clone_hot_val(
                                    self.module.module().layouts.as_slice(),
                                    v,
                                    &mut temp_roots,
                                    Some(&roots),
                                    &mut work,
                                )?
                            };
                            self.charge_hot_work_fuel(work)?;
                            Some(cloned_v)
                        } else {
                            None
                        };
                        self.write_option_hot_val(dst_ptr, extra_u32, cloned.as_ref())?;
                        Ok(0)
                    }
                    HotMapOp::Remove => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                        let LayoutKind::HotMap { key_layout, .. } =
                            self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let (key, _) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            key_layout,
                            *args.get(2).ok_or(VmTrap::Unreachable)?,
                            args.get(3).copied().unwrap_or(0),
                        )?;
                        let (removed, freed) = {
                            let obj = self.hot_heap.get_obj_mut(idx)?;
                            let HotObjKind::Map(ref mut m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            if let Some(pos) = m.index.remove(&key) {
                                if let Some((k, v)) = m.entries[pos].take() {
                                    m.live_len -= 1;
                                    m.tombstones += 1;
                                    let compact_freed = maybe_compact_map(m);
                                    let f = k
                                        .approx_bytes()
                                        .saturating_add(v.approx_bytes())
                                        .saturating_add(compact_freed);
                                    obj.approx_bytes = obj.approx_bytes.saturating_sub(f);
                                    (Some(v), f)
                                } else {
                                    (None, 0)
                                }
                            } else {
                                (None, 0)
                            }
                        };
                        if freed > 0 {
                            self.hot_heap.sub_bytes(freed);
                        }
                        if let Some(ref v) = removed {
                            self.hot_heap.read_barrier_val(v);
                        }
                        self.write_option_hot_val(dst_ptr, extra_u32, removed.as_ref())?;
                        Ok(0)
                    }
                    HotMapOp::ContainsKey => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                        let LayoutKind::HotMap { key_layout, .. } =
                            self.module.module().layouts[hlid as usize].kind
                        else {
                            return Err(VmTrap::Unreachable);
                        };
                        let (key, _) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            key_layout,
                            *args.get(1).ok_or(VmTrap::Unreachable)?,
                            args.get(2).copied().unwrap_or(0),
                        )?;
                        let obj = self.hot_heap.get_obj(idx)?;
                        let HotObjKind::Map(ref m) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        Ok(u64::from(m.index.contains_key(&key)))
                    }
                    HotMapOp::Keys => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let (items, total_bytes, work) = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let hlid = obj.layout_id;
                            let LayoutKind::HotMap { key_layout, .. } =
                                self.module.module().layouts[hlid as usize].kind
                            else {
                                return Err(VmTrap::Unreachable);
                            };
                            let HotObjKind::Map(ref m) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let mut list = Vec::with_capacity(m.live_len);
                            let mut tb = 24usize;
                            for (k, _) in m.entries.iter().flatten() {
                                let v =
                                    decode_hot_val_from_key(&self.module.module().layouts, key_layout, k)?;
                                tb = tb.saturating_add(v.approx_bytes());
                                list.push(v);
                            }
                            let w = list.len();
                            (list, tb, w)
                        };
                        for v in &items {
                            self.hot_heap.read_barrier_val(v);
                        }
                        let roots = mk_roots!(&[]);
                        let out_h = self.hot_heap.alloc_obj(
                            extra_u32,
                            total_bytes,
                            HotObjKind::List(items),
                            Some(&roots),
                            true,
                        )?;
                        self.charge_hot_work_fuel(work)?;
                        Ok(out_h)
                    }
                }
            }
            Opcode::HotSetOp => {
                let sop = HotSetOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                let h = *args.first().ok_or(VmTrap::Unreachable)?;
                let idx = self.hot_heap.validate_handle(h, None)?;
                let hlid = self.hot_heap.get_obj(idx)?.layout_id;
                let LayoutKind::HotSet { elem_layout } =
                    self.module.module().layouts[hlid as usize].kind
                else {
                    return Err(VmTrap::Unreachable);
                };
                match sop {
                    HotSetOp::Insert => {
                        let (key, elem_val) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            elem_layout,
                            *args.get(1).ok_or(VmTrap::Unreachable)?,
                            args.get(2).copied().unwrap_or(0),
                        )?;
                        let exists = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Set(ref s) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            s.index.contains_key(&key)
                        };
                        if exists {
                            return Ok(0);
                        }
                        let delta = key.approx_bytes().saturating_add(elem_val.approx_bytes());
                        let roots = mk_roots!(&[]);
                        self.hot_heap
                            .check_and_add_bytes(delta, Some(&roots), true)?;
                        self.hot_heap.write_barrier_val(&elem_val);
                        let obj = self.hot_heap.get_obj_mut(idx)?;
                        let HotObjKind::Set(ref mut s) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        let pos = s.entries.len();
                        s.entries.push(Some((key.clone(), elem_val)));
                        s.index.insert(key, pos);
                        s.live_len += 1;
                        obj.approx_bytes = obj.approx_bytes.saturating_add(delta);
                        Ok(1)
                    }
                    HotSetOp::Contains => {
                        let (key, _) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            elem_layout,
                            *args.get(1).ok_or(VmTrap::Unreachable)?,
                            args.get(2).copied().unwrap_or(0),
                        )?;
                        let obj = self.hot_heap.get_obj(idx)?;
                        let HotObjKind::Set(ref s) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        Ok(u64::from(s.index.contains_key(&key)))
                    }
                    HotSetOp::Remove => {
                        let (key, _) = extract_hot_key_and_val(
                            &self.module.module().layouts,
                            &self.strings,
                            &self.cold_mem,
                            &self.stack_mem,
                            elem_layout,
                            *args.get(1).ok_or(VmTrap::Unreachable)?,
                            args.get(2).copied().unwrap_or(0),
                        )?;
                        let freed = {
                            let obj = self.hot_heap.get_obj_mut(idx)?;
                            let HotObjKind::Set(ref mut s) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            if let Some(pos) = s.index.remove(&key) {
                                if let Some((k, v)) = s.entries[pos].take() {
                                    s.live_len -= 1;
                                    s.tombstones += 1;
                                    let compact_freed = maybe_compact_set(s);
                                    let f = k
                                        .approx_bytes()
                                        .saturating_add(v.approx_bytes())
                                        .saturating_add(compact_freed);
                                    obj.approx_bytes = obj.approx_bytes.saturating_sub(f);
                                    f
                                } else {
                                    0
                                }
                            } else {
                                0
                            }
                        };
                        if freed > 0 {
                            self.hot_heap.sub_bytes(freed);
                            Ok(1)
                        } else {
                            Ok(0)
                        }
                    }
                    HotSetOp::ToList => {
                        let (items, total_bytes, work) = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Set(ref s) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let mut list = Vec::with_capacity(s.live_len);
                            let mut tb = 24usize;
                            for (_, v) in s.entries.iter().flatten() {
                                tb = tb.saturating_add(v.approx_bytes());
                                list.push(v.clone());
                            }
                            let w = list.len();
                            (list, tb, w)
                        };
                        for v in &items {
                            self.hot_heap.read_barrier_val(v);
                        }
                        let roots = mk_roots!(&[]);
                        let out_h = self.hot_heap.alloc_obj(
                            extra_u32,
                            total_bytes,
                            HotObjKind::List(items),
                            Some(&roots),
                            true,
                        )?;
                        self.charge_hot_work_fuel(work)?;
                        Ok(out_h)
                    }
                }
            }
            Opcode::HotJsonOp => {
                let jop = HotJsonOp::from_u8(aux).ok_or(VmTrap::Unreachable)?;
                match jop {
                    HotJsonOp::Parse => {
                        let sh = *args.first().ok_or(VmTrap::Unreachable)?;
                        let dst_ptr = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let res_lid = extra_u32;
                        let ok_lid = match self.module.module().layouts.get(res_lid as usize).map(|l| &l.kind) {
                            Some(LayoutKind::Result { ok_layout, .. }) => *ok_layout,
                            _ => return Err(VmTrap::Unreachable),
                        };
                        {
                            let roots = mk_roots!(&[]);
                            self.hot_heap.maybe_trigger_incremental_gc(&roots);
                        }
                        let parsed = {
                            let s = self.strings.get(sh as usize).ok_or(VmTrap::Unreachable)?;
                            parse_hot_json(s, self.hot_heap.remaining_bytes())
                        };
                        let parsed = match parsed {
                            Err(HotJsonParseErr::Oom) => {
                                self.step_hot_gc(true);
                                let s = self.strings.get(sh as usize).ok_or(VmTrap::Unreachable)?;
                                parse_hot_json(s, self.hot_heap.remaining_bytes())
                            }
                            other => other,
                        };
                        match parsed {
                            Ok((node, work)) => {
                                let approx = node.approx_bytes().max(16);
                                let roots = mk_roots!(&[]);
                                let new_h = self.hot_heap.alloc_obj(
                                    ok_lid,
                                    approx,
                                    HotObjKind::Json(node),
                                    Some(&roots),
                                    true,
                                )?;
                                self.write_result_hot_json(dst_ptr, res_lid, Ok(new_h))?;
                                self.charge_hot_work_fuel(work)?;
                            }
                            Err(HotJsonParseErr::Oom) => return Err(VmTrap::HotHeapOom),
                            Err(HotJsonParseErr::Syntax(msg)) => {
                                self.write_result_hot_json(dst_ptr, res_lid, Err(msg))?;
                            }
                        }
                        Ok(0)
                    }
                    HotJsonOp::DecimalStr => {
                        let sh = *args.first().ok_or(VmTrap::Unreachable)?;
                        let dst_ptr = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let res_lid = extra_u32;
                        let ok_lid = match self.module.module().layouts.get(res_lid as usize).map(|l| &l.kind) {
                            Some(LayoutKind::Result { ok_layout, .. }) => *ok_layout,
                            _ => return Err(VmTrap::Unreachable),
                        };
                        let lex_res = {
                            let s = self.strings.get(sh as usize).ok_or(VmTrap::Unreachable)?;
                            parse_hot_json_decimal_lexeme(s)
                        };
                        match lex_res {
                            Ok(node) => {
                                let approx = node.approx_bytes().max(16);
                                let roots = mk_roots!(&[]);
                                let new_h = self.hot_heap.alloc_obj(
                                    ok_lid,
                                    approx,
                                    HotObjKind::Json(node),
                                    Some(&roots),
                                    true,
                                )?;
                                self.write_result_hot_json(dst_ptr, res_lid, Ok(new_h))?;
                            }
                            Err(msg) => {
                                self.write_result_hot_json(dst_ptr, res_lid, Err(msg))?;
                            }
                        }
                        Ok(0)
                    }
                    HotJsonOp::Stringify => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let mut out = String::new();
                        {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Json(ref node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            stringify_hot_json(
                                node,
                                &mut out,
                                crate::derive_codec::MAX_SINGLE_STR_BYTES,
                            )
                            .map_err(VmTrap::HostError)?;
                        }
                        let work = out.len();
                        let sh = self.intern_dynamic_str_checked(out)?;
                        self.charge_hot_work_fuel(work)?;
                        Ok(sh)
                    }
                    HotJsonOp::IsNull => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let obj = self.hot_heap.get_obj(idx)?;
                        let HotObjKind::Json(ref node) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        Ok(u64::from(matches!(node, HotJsonNode::Null)))
                    }
                    HotJsonOp::AsBool
                    | HotJsonOp::AsI64
                    | HotJsonOp::AsDecimalStr
                    | HotJsonOp::AsStr => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let val_opt = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Json(ref node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            match (jop, node) {
                                (HotJsonOp::AsBool, HotJsonNode::Bool(b)) => {
                                    Some(HotVal::Bool(*b))
                                }
                                (HotJsonOp::AsI64, HotJsonNode::Int(n)) => {
                                    Some(HotVal::Scalar(*n as u64))
                                }
                                (HotJsonOp::AsDecimalStr, HotJsonNode::Int(n)) => {
                                    Some(HotVal::Str(n.to_string().into()))
                                }
                                (HotJsonOp::AsDecimalStr, HotJsonNode::DecimalStr(s)) => {
                                    Some(HotVal::Str(s.clone()))
                                }
                                (HotJsonOp::AsStr, HotJsonNode::Str(s)) => {
                                    Some(HotVal::Str(s.clone()))
                                }
                                _ => None,
                            }
                        };
                        self.write_option_hot_val(dst_ptr, extra_u32, val_opt.as_ref())?;
                        Ok(0)
                    }
                    HotJsonOp::GetIndex | HotJsonOp::GetField => {
                        let dst_ptr = *args.first().ok_or(VmTrap::Unreachable)?;
                        let h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let arg2 = *args.get(2).ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let json_lid = match self
                            .module
                            .module()
                            .layouts
                            .get(extra_u32 as usize)
                            .map(|l| &l.kind)
                        {
                            Some(LayoutKind::Option { some_layout, .. }) => *some_layout,
                            _ => return Err(VmTrap::Unreachable),
                        };
                        let child_info = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Json(ref node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            match (jop, node) {
                                (HotJsonOp::GetIndex, HotJsonNode::Array { items, .. }) => items
                                    .get(arg2 as usize)
                                    .map(|c| (c.approx_bytes().max(16), c)),
                                (HotJsonOp::GetField, HotJsonNode::Object { entries, .. }) => {
                                    let k = self
                                        .strings
                                        .get(arg2 as usize)
                                        .ok_or(VmTrap::Unreachable)?;
                                    entries
                                        .iter()
                                        .find(|(ek, _)| ek.as_ref() == k.as_str())
                                        .map(|(_, ev)| (ev.approx_bytes().max(16), ev))
                                }
                                _ => None,
                            }
                        };
                        if let Some((c_bytes, _)) = child_info {
                            // 克隆前仅预检配额（不计入 `bytes_since_gc`），由随后 `alloc_obj` 单次记账。
                            let roots = mk_roots!(&[]);
                            self.hot_heap
                                .precheck_bytes_quota(c_bytes, Some(&roots))?;
                            let cloned_node = {
                                let obj = self.hot_heap.get_obj(idx)?;
                                let HotObjKind::Json(ref node) = obj.kind else {
                                    return Err(VmTrap::Unreachable);
                                };
                                match (jop, node) {
                                    (HotJsonOp::GetIndex, HotJsonNode::Array { items, .. }) => {
                                        items.get(arg2 as usize).cloned()
                                    }
                                    (HotJsonOp::GetField, HotJsonNode::Object { entries, .. }) => {
                                        let k = self
                                            .strings
                                            .get(arg2 as usize)
                                            .ok_or(VmTrap::Unreachable)?;
                                        entries
                                            .iter()
                                            .find(|(ek, _)| ek.as_ref() == k.as_str())
                                            .map(|(_, ev)| ev.clone())
                                    }
                                    _ => None,
                                }
                            };
                            if let Some(cnode) = cloned_node {
                                let roots = mk_roots!(&[]);
                                let child_h = self.hot_heap.alloc_obj(
                                    json_lid,
                                    c_bytes,
                                    HotObjKind::Json(cnode),
                                    Some(&roots),
                                    true,
                                )?;
                                let hv = HotVal::HotHandle(child_h);
                                self.write_option_hot_val(dst_ptr, extra_u32, Some(&hv))?;
                                self.charge_hot_work_fuel(c_bytes)?;
                            } else {
                                self.write_option_hot_val(dst_ptr, extra_u32, None)?;
                            }
                        } else {
                            self.write_option_hot_val(dst_ptr, extra_u32, None)?;
                        }
                        Ok(0)
                    }
                    HotJsonOp::Push => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let elem_h = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let arr_idx = self.hot_heap.validate_handle(h, None)?;
                        let elem_idx = self.hot_heap.validate_handle(elem_h, None)?;
                        let is_arr = matches!(
                            self.hot_heap.get_obj(arr_idx)?.kind,
                            HotObjKind::Json(HotJsonNode::Array { .. })
                        );
                        if !is_arr {
                            return Ok(0);
                        }
                        let (elem_hgt, elem_bytes) = {
                            let eobj = self.hot_heap.get_obj(elem_idx)?;
                            let HotObjKind::Json(ref enode) = eobj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            (enode.height(), enode.approx_bytes())
                        };
                        if elem_hgt.saturating_add(1) > MAX_HOT_JSON_DEPTH {
                            return Ok(0);
                        }
                        // 先扣配额再克隆，杜绝 `Push(r0, r0)` 指数克隆炸弹在 OOM 前耗尽宿主机内存
                        let roots = mk_roots!(&[]);
                        self.hot_heap
                            .check_and_add_bytes(elem_bytes, Some(&roots), true)?;
                        let elem_clone = {
                            let eobj = self.hot_heap.get_obj(elem_idx)?;
                            let HotObjKind::Json(ref enode) = eobj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            enode.clone()
                        };
                        let obj = self.hot_heap.get_obj_mut(arr_idx)?;
                        let HotObjKind::Json(ref mut node) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        if let HotJsonNode::Array { ref mut items, .. } = *node {
                            items.push(elem_clone);
                        }
                        update_json_container_meta(node);
                        obj.approx_bytes = node.approx_bytes();
                        self.charge_hot_work_fuel(elem_bytes)?;
                        Ok(1)
                    }
                    HotJsonOp::SetField => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let kh = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let vh = *args.get(2).ok_or(VmTrap::Unreachable)?;
                        let obj_idx = self.hot_heap.validate_handle(h, None)?;
                        let val_idx = self.hot_heap.validate_handle(vh, None)?;
                        let k_str = self
                            .strings
                            .get(kh as usize)
                            .ok_or(VmTrap::Unreachable)?
                            .clone();
                        let (val_hgt, val_bytes) = {
                            let vobj = self.hot_heap.get_obj(val_idx)?;
                            let HotObjKind::Json(ref vnode) = vobj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            (vnode.height(), vnode.approx_bytes())
                        };
                        if val_hgt.saturating_add(1) > MAX_HOT_JSON_DEPTH {
                            return Ok(0);
                        }
                        let old_entry = {
                            let obj = self.hot_heap.get_obj(obj_idx)?;
                            let HotObjKind::Json(ref node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let HotJsonNode::Object { ref entries, .. } = *node else {
                                return Ok(0);
                            };
                            entries
                                .iter()
                                .position(|(k, _)| k.as_ref() == k_str.as_str())
                                .map(|pos| (pos, entries[pos].1.approx_bytes()))
                        };
                        if let Some((_, old_vb)) = old_entry {
                            if val_bytes > old_vb {
                                let roots = mk_roots!(&[]);
                                self.hot_heap.check_and_add_bytes(
                                    val_bytes - old_vb,
                                    Some(&roots),
                                    true,
                                )?;
                            } else if old_vb > val_bytes {
                                self.hot_heap.sub_bytes(old_vb - val_bytes);
                            }
                        } else {
                            let delta = 16usize
                                .saturating_add(k_str.len())
                                .saturating_add(val_bytes);
                            let roots = mk_roots!(&[]);
                            self.hot_heap
                                .check_and_add_bytes(delta, Some(&roots), true)?;
                        }
                        let val_clone = {
                            let vobj = self.hot_heap.get_obj(val_idx)?;
                            let HotObjKind::Json(ref vnode) = vobj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            vnode.clone()
                        };
                        let obj = self.hot_heap.get_obj_mut(obj_idx)?;
                        let HotObjKind::Json(ref mut node) = obj.kind else {
                            return Err(VmTrap::Unreachable);
                        };
                        if let HotJsonNode::Object { ref mut entries, .. } = *node {
                            if let Some((pos, _)) = old_entry {
                                entries[pos].1 = val_clone;
                            } else {
                                entries.push((k_str.into_boxed_str(), val_clone));
                            }
                        }
                        update_json_container_meta(node);
                        obj.approx_bytes = node.approx_bytes();
                        self.charge_hot_work_fuel(val_bytes)?;
                        Ok(1)
                    }
                    HotJsonOp::RemoveField => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let kh = *args.get(1).ok_or(VmTrap::Unreachable)?;
                        let obj_idx = self.hot_heap.validate_handle(h, None)?;
                        let k_str = self
                            .strings
                            .get(kh as usize)
                            .ok_or(VmTrap::Unreachable)?
                            .clone();
                        let freed = {
                            let obj = self.hot_heap.get_obj_mut(obj_idx)?;
                            let HotObjKind::Json(ref mut node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            let HotJsonNode::Object { ref mut entries, .. } = *node else {
                                return Ok(0);
                            };
                            let Some(pos) = entries
                                .iter()
                                .position(|(k, _)| k.as_ref() == k_str.as_str())
                            else {
                                return Ok(0);
                            };
                            let (rk, rv) = entries.remove(pos);
                            let f = 16usize
                                .saturating_add(rk.len())
                                .saturating_add(rv.approx_bytes());
                            update_json_container_meta(node);
                            obj.approx_bytes = node.approx_bytes();
                            f
                        };
                        self.hot_heap.sub_bytes(freed);
                        Ok(1)
                    }
                    HotJsonOp::Keys => {
                        let h = *args.first().ok_or(VmTrap::Unreachable)?;
                        let idx = self.hot_heap.validate_handle(h, None)?;
                        let (items, total_bytes, work) = {
                            let obj = self.hot_heap.get_obj(idx)?;
                            let HotObjKind::Json(ref node) = obj.kind else {
                                return Err(VmTrap::Unreachable);
                            };
                            match node {
                                HotJsonNode::Object { entries, .. } => {
                                    let mut list = Vec::with_capacity(entries.len());
                                    let mut tb = 24usize;
                                    for (k, _) in entries {
                                        let v = HotVal::Str(k.clone());
                                        tb = tb.saturating_add(v.approx_bytes());
                                        list.push(v);
                                    }
                                    let w = list.len();
                                    (list, tb, w)
                                }
                                _ => (Vec::new(), 24, 0),
                            }
                        };
                        let roots = mk_roots!(&[]);
                        let out_h = self.hot_heap.alloc_obj(
                            extra_u32,
                            total_bytes,
                            HotObjKind::List(items),
                            Some(&roots),
                            true,
                        )?;
                        self.charge_hot_work_fuel(work)?;
                        Ok(out_h)
                    }
                }
            }
            Opcode::HotEq => {
                let ha = *args.first().ok_or(VmTrap::Unreachable)?;
                let hb = *args.get(1).ok_or(VmTrap::Unreachable)?;
                let mut work = 0usize;
                let eq = self.hot_heap.hot_eq(
                    &self.module.module().layouts,
                    ha,
                    hb,
                    0,
                    &mut work,
                )?;
                self.charge_hot_work_fuel(work)?;
                Ok(u64::from(if aux == 0 { eq } else { !eq }))
            }
            Opcode::HotGcSafepoint => {
                self.step_hot_gc(false);
                Ok(0)
            }
            _ => Err(VmTrap::Unreachable),
        }
    }

    #[inline]
    fn charge_str_work_fuel(&mut self, work_bytes: usize) -> Result<(), VmTrap> {
        if self.config.fuel_limit.is_some() {
            let extra = (work_bytes / 64) as u64;
            if extra > 0 {
                if self.fuel_remaining < extra {
                    self.fuel_remaining = 0;
                    return Err(VmTrap::OutOfFuel);
                }
                self.fuel_remaining -= extra;
            }
        }
        Ok(())
    }

    fn write_opt_scalar_to_stack(
        &mut self,
        dst_ptr_bits: u64,
        opt_lid: LayoutId,
        val: Option<&[u8]>,
    ) -> Result<(), VmTrap> {
        let (region, base) = decode_ptr(dst_ptr_bits)?;
        if region != REGION_STACK {
            return Err(VmTrap::Unreachable);
        }
        let (sz, payload_off) = {
            let lay = self
                .module
                .module()
                .layouts
                .get(opt_lid as usize)
                .ok_or(VmTrap::Unreachable)?;
            let LayoutKind::Option { payload_off, .. } = lay.kind else {
                return Err(VmTrap::Unreachable);
            };
            (lay.size as usize, payload_off as usize)
        };
        let end = base.checked_add(sz).ok_or(VmTrap::Unreachable)?;
        if end > self.stack_mem.len() {
            return Err(VmTrap::Unreachable);
        }
        self.stack_mem[base..end].fill(0);
        if let Some(bytes) = val {
            let p_start = base.checked_add(payload_off).ok_or(VmTrap::Unreachable)?;
            let p_end = p_start.checked_add(bytes.len()).ok_or(VmTrap::Unreachable)?;
            if p_end > end {
                return Err(VmTrap::Unreachable);
            }
            self.stack_mem[base] = 1;
            self.stack_mem[p_start..p_end].copy_from_slice(bytes);
        }
        Ok(())
    }

    /// 执行 `.jbc` v0.5 `Opcode::StrOp (0xAF)` 全量 12 子码（Tier-0 与 Tier-1/AOT 单源共享）。
    pub(crate) fn exec_str_op(
        &mut self,
        kind: StrOpKind,
        opt_lid: LayoutId,
        args: [u64; 4],
    ) -> Result<u64, VmTrap> {
        let a_h = args[1];
        match kind {
            StrOpKind::Len => {
                let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                Ok(s.len() as u64)
            }
            StrOpKind::IsEmpty => {
                let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                Ok(u64::from(s.is_empty()))
            }
            StrOpKind::StartsWith => {
                let (res, work) = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let p = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    (s.starts_with(p.as_str()), s.len().min(p.len()))
                };
                self.charge_str_work_fuel(work)?;
                Ok(u64::from(res))
            }
            StrOpKind::EndsWith => {
                let (res, work) = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let p = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    (s.ends_with(p.as_str()), s.len().min(p.len()))
                };
                self.charge_str_work_fuel(work)?;
                Ok(u64::from(res))
            }
            StrOpKind::Contains => {
                let (res, work) = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let p = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    (s.contains(p.as_str()), s.len().saturating_add(p.len()))
                };
                self.charge_str_work_fuel(work)?;
                Ok(u64::from(res))
            }
            StrOpKind::StripPrefix => {
                enum Outcome {
                    None(usize),
                    ReuseA(usize),
                    Empty(usize),
                    Alloc(String, usize),
                }
                let out = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let p = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    let scan = s.len().min(p.len());
                    if p.is_empty() {
                        Outcome::ReuseA(scan)
                    } else if let Some(rest) = s.strip_prefix(p.as_str()) {
                        let work = scan.saturating_add(rest.len());
                        if rest.is_empty() {
                            Outcome::Empty(work)
                        } else {
                            Outcome::Alloc(rest.to_string(), work)
                        }
                    } else {
                        Outcome::None(scan)
                    }
                };
                match out {
                    Outcome::None(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, None)?;
                    }
                    Outcome::ReuseA(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&a_h.to_le_bytes()))?;
                    }
                    Outcome::Empty(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&0u64.to_le_bytes()))?;
                    }
                    Outcome::Alloc(rest, w) => {
                        self.charge_str_work_fuel(w)?;
                        let h = self.intern_dynamic_str_checked(rest)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&h.to_le_bytes()))?;
                    }
                }
                Ok(0)
            }
            StrOpKind::StripSuffix => {
                enum Outcome {
                    None(usize),
                    ReuseA(usize),
                    Empty(usize),
                    Alloc(String, usize),
                }
                let out = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let p = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    let scan = s.len().min(p.len());
                    if p.is_empty() {
                        Outcome::ReuseA(scan)
                    } else if let Some(rest) = s.strip_suffix(p.as_str()) {
                        let work = scan.saturating_add(rest.len());
                        if rest.is_empty() {
                            Outcome::Empty(work)
                        } else {
                            Outcome::Alloc(rest.to_string(), work)
                        }
                    } else {
                        Outcome::None(scan)
                    }
                };
                match out {
                    Outcome::None(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, None)?;
                    }
                    Outcome::ReuseA(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&a_h.to_le_bytes()))?;
                    }
                    Outcome::Empty(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&0u64.to_le_bytes()))?;
                    }
                    Outcome::Alloc(rest, w) => {
                        self.charge_str_work_fuel(w)?;
                        let h = self.intern_dynamic_str_checked(rest)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&h.to_le_bytes()))?;
                    }
                }
                Ok(0)
            }
            StrOpKind::Trim => {
                enum Outcome {
                    ReuseA(usize),
                    Empty(usize),
                    Alloc(String, usize),
                }
                let out = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let t = s.trim();
                    if t.len() == s.len() {
                        Outcome::ReuseA(s.len())
                    } else if t.is_empty() {
                        Outcome::Empty(s.len())
                    } else {
                        Outcome::Alloc(t.to_string(), s.len().saturating_add(t.len()))
                    }
                };
                match out {
                    Outcome::ReuseA(w) => {
                        self.charge_str_work_fuel(w)?;
                        Ok(a_h)
                    }
                    Outcome::Empty(w) => {
                        self.charge_str_work_fuel(w)?;
                        Ok(0)
                    }
                    Outcome::Alloc(t, w) => {
                        self.charge_str_work_fuel(w)?;
                        self.intern_dynamic_str_checked(t)
                    }
                }
            }
            StrOpKind::IndexOf => {
                let (pos, work) = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let needle = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    let found = if needle.is_empty() {
                        Some(0u64)
                    } else {
                        s.find(needle.as_str()).map(|i| i as u64)
                    };
                    (found, s.len().saturating_add(needle.len()))
                };
                self.charge_str_work_fuel(work)?;
                match pos {
                    Some(i) => self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&i.to_le_bytes()))?,
                    None => self.write_opt_scalar_to_stack(args[0], opt_lid, None)?,
                }
                Ok(0)
            }
            StrOpKind::ByteAt => {
                let b_opt = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    usize::try_from(args[2])
                        .ok()
                        .and_then(|idx| s.as_bytes().get(idx).copied())
                };
                match b_opt {
                    Some(b) => self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&[b]))?,
                    None => self.write_opt_scalar_to_stack(args[0], opt_lid, None)?,
                }
                Ok(0)
            }
            StrOpKind::SliceBytes => {
                enum Outcome {
                    None,
                    ReuseA(usize),
                    Empty,
                    Alloc(String, usize),
                }
                let out = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    match (usize::try_from(args[2]), usize::try_from(args[3])) {
                        (Ok(st), Ok(en))
                            if st <= en
                                && en <= s.len()
                                && s.is_char_boundary(st)
                                && s.is_char_boundary(en) =>
                        {
                            let len = en - st;
                            if len == 0 {
                                Outcome::Empty
                            } else if st == 0 && en == s.len() {
                                Outcome::ReuseA(len)
                            } else {
                                Outcome::Alloc(s[st..en].to_string(), len)
                            }
                        }
                        _ => Outcome::None,
                    }
                };
                match out {
                    Outcome::None => {
                        self.write_opt_scalar_to_stack(args[0], opt_lid, None)?;
                    }
                    Outcome::Empty => {
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&0u64.to_le_bytes()))?;
                    }
                    Outcome::ReuseA(w) => {
                        self.charge_str_work_fuel(w)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&a_h.to_le_bytes()))?;
                    }
                    Outcome::Alloc(sub, w) => {
                        self.charge_str_work_fuel(w)?;
                        let h = self.intern_dynamic_str_checked(sub)?;
                        self.write_opt_scalar_to_stack(args[0], opt_lid, Some(&h.to_le_bytes()))?;
                    }
                }
                Ok(0)
            }
            StrOpKind::Replace => {
                let s_len = self
                    .strings
                    .get(a_h as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .len();
                let from_len = self
                    .strings
                    .get(args[2] as usize)
                    .ok_or(VmTrap::Unreachable)?
                    .len();
                if from_len == 0 {
                    // `from.is_empty()` 直接复用原句柄且不膨胀
                    self.charge_str_work_fuel(s_len)?;
                    return Ok(a_h);
                }
                // 先在受检上限与燃料配额内分段扫描拼装，彻底防止 `replace` 放大 OOM 或绕过燃料限额
                let fuel_cap = if self.config.fuel_limit.is_some() {
                    Some(self.fuel_remaining)
                } else {
                    None
                };
                enum ReplaceRes {
                    NoMatch,
                    OutOfFuel,
                    TooLarge(usize),
                    Done(String, usize),
                }
                let replaced = {
                    let s = self.strings.get(a_h as usize).ok_or(VmTrap::Unreachable)?;
                    let from = self.strings.get(args[2] as usize).ok_or(VmTrap::Unreachable)?;
                    let to = self.strings.get(args[3] as usize).ok_or(VmTrap::Unreachable)?;
                    if let Some(first_pos) = s.find(from.as_str()) {
                        let max_len = crate::derive_codec::MAX_SINGLE_STR_BYTES;
                        let mut out = String::with_capacity(s.len().min(max_len));
                        let mut cursor = 0usize;
                        let mut next_match = Some(first_pos);
                        let mut early: Option<ReplaceRes> = None;
                        while let Some(pos) = next_match {
                            let prefix = &s[cursor..pos];
                            let needed = out
                                .len()
                                .checked_add(prefix.len())
                                .and_then(|v| v.checked_add(to.len()));
                            if needed.is_none_or(|n| n > max_len) {
                                early = Some(ReplaceRes::TooLarge(max_len));
                                break;
                            }
                            out.push_str(prefix);
                            out.push_str(to);
                            cursor = pos + from.len();
                            if let Some(rem) = fuel_cap {
                                if ((s.len().saturating_add(out.len())) / 64) as u64 > rem {
                                    early = Some(ReplaceRes::OutOfFuel);
                                    break;
                                }
                            }
                            next_match = s[cursor..].find(from.as_str()).map(|rel| cursor + rel);
                        }
                        if let Some(err_res) = early {
                            err_res
                        } else {
                            let tail = &s[cursor..];
                            if out.len().checked_add(tail.len()).is_none_or(|n| n > max_len) {
                                ReplaceRes::TooLarge(max_len)
                            } else {
                                out.push_str(tail);
                                let work = s.len().saturating_add(out.len());
                                ReplaceRes::Done(out, work)
                            }
                        }
                    } else {
                        ReplaceRes::NoMatch
                    }
                };
                match replaced {
                    ReplaceRes::NoMatch => {
                        self.charge_str_work_fuel(s_len)?;
                        Ok(a_h)
                    }
                    ReplaceRes::OutOfFuel => {
                        self.fuel_remaining = 0;
                        Err(VmTrap::OutOfFuel)
                    }
                    ReplaceRes::TooLarge(max_len) => Err(VmTrap::HostError(format!(
                        "string replace output exceeds single-string limit {max_len}"
                    ))),
                    ReplaceRes::Done(out, work) => {
                        self.charge_str_work_fuel(work)?;
                        self.intern_dynamic_str_checked(out)
                    }
                }
            }
        }
    }
}
