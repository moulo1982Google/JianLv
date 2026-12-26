//! 简律 (Jian) Step 3B MIR 降级扩展：
//! - `impl` 方法体（含 `self` 只读借用与 `mut self` 原地修改、标量 `mut self` 临时槽回写、`StateView<S>` 转发）；
//! - 内置派生与契约操作（`Eq::eq` / `Clone::clone` / `Debug::debug_str` / `Json::to_json` / `Json::from_json` / `Bytes::to_bytes` / `Bytes::from_bytes`）；
//! - 双层惰性 `Iterator`（拥有型一等值迭代器合成 `__iter_next_*` 函数 + 借用型非逃逸管道视图纯寄存器零堆内联展开）。

use crate::ast::{Block, Expr, ExprKind, ImplMethodDef, ModuleKind, ReceiverKind};
use crate::jbc::{CmpCond, JbcFunc, Opcode, RegTy, TrapKind};
use crate::layout::LayoutId;
use crate::mir::{
    FnBuilder, LocalVar, LoopCtx, MirModuleBuilder, MirVal, PlaceLoc, RetCarrier, SlotTarget,
    ValKind,
};
use crate::types::{
    FormatArgMode, ImplMethodInfo, IntWidth, IterMethodOp, IterPipeKind, ResolvedMethodTarget, Ty,
};

/// 借用型容器迭代源（同步直接持只读指针；异步落帧槽防指针跨 `await` 存活）。
enum PipeContainerSrc {
    PtrReg(u16),
    FrameSlot { slot_idx: u32, lid: LayoutId },
}

/// 借用型非逃逸管道视图的纯寄存器运行状态（绝不进入 `LayoutTable`，0 堆分配）。
enum BorrowedPipeState {
    ArrayRef {
        src: PipeContainerSrc,
        idx_reg: u16,
        len_reg: u16,
        elem_ty: Ty,
        elem_lid: LayoutId,
    },
    SliceRef {
        slice_reg: u16,
        idx_reg: u16,
        len_reg: u16,
        elem_ty: Ty,
        elem_lid: LayoutId,
    },
    RingBufRef {
        src: PipeContainerSrc,
        idx_reg: u16,
        len_reg: u16,
        elem_ty: Ty,
        elem_lid: LayoutId,
    },
    HotListRef {
        handle_reg: u16,
        idx_reg: u16,
        len_reg: u16,
        elem_ty: Ty,
        opt_elem_lid: LayoutId,
    },
    Range {
        cur_reg: u16,
        end_reg: u16,
        done_reg: u16,
        width: IntWidth,
        inclusive: bool,
    },
    /// 混合管道内嵌的拥有型一等值迭代器（例如 `arr.iter().chain((0..5).iter())`）
    OwnedSlot {
        slot_idx: u32,
        iter_lid: LayoutId,
        next_fn_key: String,
        item_ty: Ty,
    },
    Take {
        inner: Box<BorrowedPipeState>,
        rem_reg: u16,
    },
    Skip {
        inner: Box<BorrowedPipeState>,
        to_skip_reg: u16,
        skipped_reg: u16,
    },
    StepBy {
        inner: Box<BorrowedPipeState>,
        step_reg: u16,
        started_reg: u16,
    },
    Filter {
        inner: Box<BorrowedPipeState>,
        pred_fn: String,
    },
    Map {
        inner: Box<BorrowedPipeState>,
        map_fn: String,
        out_ty: Ty,
    },
    Chain {
        first: Box<BorrowedPipeState>,
        second: Box<BorrowedPipeState>,
        on_second_reg: u16,
        elem_ty: Ty,
    },
}

impl BorrowedPipeState {
    fn item_ty(&self) -> Ty {
        match self {
            Self::ArrayRef { elem_ty, .. }
            | Self::SliceRef { elem_ty, .. }
            | Self::RingBufRef { elem_ty, .. }
            | Self::HotListRef { elem_ty, .. }
            | Self::OwnedSlot { item_ty: elem_ty, .. }
            | Self::Chain { elem_ty, .. } => elem_ty.clone(),
            Self::Range { width, .. } => Ty::Int {
                width: *width,
                range: None,
            },
            Self::Take { inner, .. }
            | Self::Skip { inner, .. }
            | Self::StepBy { inner, .. }
            | Self::Filter { inner, .. } => inner.item_ty(),
            Self::Map { out_ty, .. } => out_ty.clone(),
        }
    }
}

/// 生成拥有型一等值迭代器对应的合成 `next` 规范函数键。
pub(crate) fn owned_iter_next_fn_key(canon_key: &str) -> String {
    format!("__iter_next__{canon_key}")
}

/// 查询任意拥有型迭代器（含用户 `impl Iterator` 结构体与合成值迭代器）的 `next` 函数键。
pub(crate) fn resolve_owned_iter_next_fn_key(
    info: &crate::types::TypeInfo,
    pipe: &IterPipeKind,
) -> Result<String, String> {
    match pipe {
        IterPipeKind::UserOwned { ty, .. } => {
            let tkey = ty.strip_refinement().target_type_key();
            info.impls
                .get(&("Iterator".to_string(), tkey.clone()))
                .and_then(|im| im.methods.get("next"))
                .map(|m| m.fn_key.clone())
                .ok_or_else(|| format!("missing Iterator::next impl for '{tkey}'"))
        }
        other => {
            if other.is_borrowed() {
                return Err("borrowed iterator has no standalone next function".to_string());
            }
            Ok(owned_iter_next_fn_key(&other.canon_key()))
        }
    }
}

impl<'a> MirModuleBuilder<'a> {
    /// 降级单个 `impl` 方法体为标准 `JbcFunc`（支持 `None`/`RefSelf`/`MutSelf`、`requires`/`ensures` 与可变聚合形参）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_impl_method_fn(
        &mut self,
        fn_key: &str,
        target_ty: &Ty,
        file: &str,
        key_prefix: &str,
        module_kind: ModuleKind,
        decl: &ImplMethodDef,
        minfo: &ImplMethodInfo,
    ) -> Result<JbcFunc, String> {
        let sig = self.fn_sigs[fn_key].clone();
        let ret_ty = minfo.ret_ty.clone();
        let mut fb = FnBuilder::new(
            self,
            file,
            key_prefix,
            module_kind,
            &sig,
            &ret_ty,
            !decl.ensures.is_empty(),
        )?;

        let mut slot_cursor = if sig.has_sret { 1usize } else { 0usize };
        let mut param_bindings: Vec<(String, Ty, LocalVar)> = Vec::new();

        // 1. 绑定 `self` 接收者
        match minfo.receiver {
            ReceiverKind::None => {}
            ReceiverKind::RefSelf => {
                let lv = match fb.mb.val_kind_of(target_ty)? {
                    ValKind::Unit => {
                        slot_cursor += 1;
                        LocalVar::Unit
                    }
                    ValKind::Scalar(_) => {
                        let r = slot_cursor as u16;
                        slot_cursor += 1;
                        LocalVar::Reg(r)
                    }
                    ValKind::I128 => {
                        let r = slot_cursor as u16;
                        slot_cursor += 2;
                        LocalVar::I128(r)
                    }
                    ValKind::Agg(lid) => {
                        let r = slot_cursor as u16;
                        slot_cursor += 1;
                        LocalVar::ConstPtr { reg: r, lid }
                    }
                };
                fb.define_var("self", lv);
            }
            ReceiverKind::MutSelf => {
                let target_lid = fb.mb.lb.intern_ty(target_ty)?;
                let lv = if matches!(fb.mb.val_kind_of(target_ty)?, ValKind::Unit) {
                    slot_cursor += 1;
                    LocalVar::Unit
                } else {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    LocalVar::MutPtr {
                        reg: r,
                        lid: target_lid,
                    }
                };
                fb.define_var("self", lv);
            }
        }

        // 2. 绑定普通形参（支持 `mut p: T` 聚合局部槽拷贝）
        for (p, pty) in decl.params.iter().zip(minfo.params.iter()) {
            let vk = fb.mb.val_kind_of(pty)?;
            let lv = match vk {
                ValKind::Unit => {
                    slot_cursor += 1;
                    LocalVar::Unit
                }
                ValKind::Scalar(_) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    LocalVar::Reg(r)
                }
                ValKind::I128 => {
                    let r = slot_cursor as u16;
                    slot_cursor += 2;
                    LocalVar::I128(r)
                }
                ValKind::Agg(lid) => {
                    let r = slot_cursor as u16;
                    slot_cursor += 1;
                    if p.mutable {
                        let sidx = fb.alloc_frame_slot(lid);
                        let dp = fb.alloc_reg(RegTy::MutPtr(lid));
                        fb.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, decl.span.line as u32);
                        let sz = fb.mb.lb.layouts[lid as usize].size;
                        fb.emit_ptr_off(Opcode::CopyBytes, dp, r, sz, decl.span.line as u32);
                        LocalVar::Slot { slot_idx: sidx, lid }
                    } else {
                        LocalVar::ConstPtr { reg: r, lid }
                    }
                }
            };
            fb.define_var(&p.name, lv.clone());
            param_bindings.push((p.name.clone(), pty.clone(), lv));
        }

        // 3. 入口精化参数区间守卫
        for (_, pty, lv) in &param_bindings {
            if !FnBuilder::needs_refinement_guard(pty) {
                continue;
            }
            let val = match lv {
                LocalVar::Reg(r) => MirVal::Reg(*r),
                LocalVar::I128(r) => MirVal::I128(*r),
                LocalVar::Slot { slot_idx, lid } => {
                    let r = fb.alloc_reg(RegTy::MutPtr(*lid));
                    fb.emit_ri(Opcode::FrameSlotPtr, 0, r, *slot_idx, decl.span.line as u32);
                    MirVal::Ptr {
                        reg: r,
                        lid: *lid,
                        is_mut: true,
                    }
                }
                LocalVar::ConstPtr { reg, lid } => MirVal::Ptr {
                    reg: *reg,
                    lid: *lid,
                    is_mut: false,
                },
                LocalVar::MutPtr { reg, lid } => MirVal::Ptr {
                    reg: *reg,
                    lid: *lid,
                    is_mut: true,
                },
                LocalVar::Unit => continue,
            };
            fb.emit_refinement_guard(pty, val, decl.span.line as u32)?;
        }

        // 4. `requires` 前置条件
        for req in &decl.requires {
            let cond = fb.lower_expr_val(req)?;
            let r = fb.expect_reg(cond)?;
            fb.emit_ri(
                Opcode::AssertTrue,
                0,
                r,
                TrapKind::RequiresViolation as u32,
                req.span.line as u32,
            );
        }

        // 5. 方法体
        for stmt in &decl.body {
            if fb.terminated {
                break;
            }
            fb.lower_stmt(stmt)?;
        }

        // 6. `ensures` 尾声或防御性终结符
        if !decl.ensures.is_empty() && !fb.epilogue_patches.is_empty() {
            let ep_pc = fb.cur_pc();
            let patches = std::mem::take(&mut fb.epilogue_patches);
            for p_pc in patches {
                fb.patch_jmp(p_pc, ep_pc);
            }
            fb.terminated = false;
            fb.push_scope();
            let res_var = match fb.ret_carrier {
                RetCarrier::Unit => LocalVar::Unit,
                RetCarrier::Reg(r) => LocalVar::Reg(r),
                RetCarrier::I128(r) => LocalVar::I128(r),
                RetCarrier::Sret(lid) => {
                    let cr = fb.alloc_reg(RegTy::ConstPtr(lid));
                    fb.emit_rrr(Opcode::AsConstPtr, 0, cr, 0, 0, decl.span.line as u32);
                    LocalVar::ConstPtr { reg: cr, lid }
                }
            };
            fb.define_var("result", res_var);
            for ens in &decl.ensures {
                let cond = fb.lower_expr_val(ens)?;
                let r = fb.expect_reg(cond)?;
                fb.emit_ri(
                    Opcode::AssertTrue,
                    0,
                    r,
                    TrapKind::EnsuresViolation as u32,
                    ens.span.line as u32,
                );
            }
            fb.pop_scope();
            fb.emit_real_ret(decl.span.line as u32);
        } else if !fb.terminated {
            if fb.ret_ty == Ty::Unit {
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, decl.span.line as u32);
            } else {
                fb.emit_ri(
                    Opcode::Trap,
                    0,
                    0,
                    TrapKind::Unreachable as u32,
                    decl.span.line as u32,
                );
            }
            fb.terminated = true;
        }

        fb.finish()
    }

    /// 降级单个拥有型一等值迭代器的合成 `__iter_next_<canon>` 函数。
    /// 约定：`r0 = sret: MutPtr(Option<Item>)`，`r1 = self: MutPtr(IterLid)`，返回 `Void`。
    pub(crate) fn lower_owned_iter_next_fn(
        &mut self,
        fn_key: &str,
        pipe: &IterPipeKind,
    ) -> Result<JbcFunc, String> {
        let sig = self.fn_sigs[fn_key].clone();
        let item_ty = pipe.item_ty();
        let opt_ty = Ty::Option(Box::new(item_ty.clone()));
        let iter_ty = Ty::Iter(Box::new(pipe.clone()));
        let iter_lid = self.lb.intern_ty(&iter_ty)?;
        let opt_lid = self.lb.intern_ty(&opt_ty)?;
        let line = 1u32;

        let mkind = if self.is_hotfix_pack {
            ModuleKind::Hotfix
        } else {
            ModuleKind::Normal
        };
        let mut fb = FnBuilder::new(self, "<builtin:iter>", "", mkind, &sig, &opt_ty, false)?;
        let sret_r = 0u16;
        let self_r = 1u16;

        // 辅助：查找合成结构体字段 `(offset, layout_id)`
        let field_info = |fb: &FnBuilder<'_, '_>, lid: LayoutId, name: &str| -> Result<(u32, LayoutId), String> {
            fb.mb.lb.layouts[lid as usize]
                .product_fields()
                .and_then(|fs| fs.iter().find(|f| f.name == name))
                .map(|f| (f.offset, f.layout_id))
                .ok_or_else(|| format!("iter layout L{lid} missing field '{name}'"))
        };

        match pipe {
            IterPipeKind::Range { width, inclusive } => {
                let (cur_off, cur_lid) = field_info(&fb, iter_lid, "cur")?;
                let (end_off, end_lid) = field_info(&fb, iter_lid, "end")?;
                let (done_off, done_lid) = field_info(&fb, iter_lid, "done")?;

                // 1. 读 `self.done`：若 true 直接返回 Option::None
                let done_p = fb.alloc_reg(RegTy::ConstPtr(done_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, done_p, self_r, done_off, line);
                let done_v = fb.load_leaf_from_ptr(done_p, done_lid, line)?;
                let not_done_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfFalse, 0, done_v, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let active_pc = fb.cur_pc();
                fb.patch_br(not_done_br, active_pc);

                // 2. 读 `cur` 与 `end`，先将 `Option::Some(cur)` 写入 `sret`
                let cur_cp = fb.alloc_reg(RegTy::ConstPtr(cur_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, cur_cp, self_r, cur_off, line);
                let cur_raw = fb.load_leaf_from_ptr(cur_cp, cur_lid, line)?;
                let cur_mv = if *width == IntWidth::I128 {
                    MirVal::I128(cur_raw)
                } else {
                    MirVal::Reg(cur_raw)
                };
                let end_cp = fb.alloc_reg(RegTy::ConstPtr(end_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, end_cp, self_r, end_off, line);
                let end_raw = fb.load_leaf_from_ptr(end_cp, end_lid, line)?;
                let end_mv = if *width == IntWidth::I128 {
                    MirVal::I128(end_raw)
                } else {
                    MirVal::Reg(end_raw)
                };

                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 1, line);
                fb.store_val_into_variant_field(sret_r, 1, 0, cur_lid, cur_mv, line)?;

                // 3. 无溢出步进：闭区间先判 `cur == end` 置 `done = true`；开区间 `cur + 1` 安全后判 `>= end`
                let cur_mp = fb.alloc_reg(RegTy::MutPtr(cur_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, cur_mp, self_r, cur_off, line);
                let done_mp = fb.alloc_reg(RegTy::MutPtr(done_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, done_mp, self_r, done_off, line);
                let one_mv = fb.emit_int_const(*width, 1, line);

                if *inclusive {
                    let at_end = fb.emit_int_cmp(*width, CmpCond::Eq, cur_mv, end_mv, line)?;
                    let step_br = fb.cur_pc();
                    fb.emit_br(Opcode::BrIfFalse, 0, at_end, 0, line);
                    let t_r = fb.alloc_reg(RegTy::Bool);
                    fb.emit_ri(Opcode::ConstBool, 0, t_r, 1, line);
                    fb.copy_val_to_mem(done_mp, done_lid, MirVal::Reg(t_r), line)?;
                    fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                    let step_pc = fb.cur_pc();
                    fb.patch_br(step_br, step_pc);
                    fb.emit_int_add_in_place(*width, cur_mv, one_mv, line)?;
                    fb.copy_val_to_mem(cur_mp, cur_lid, cur_mv, line)?;
                    fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                } else {
                    fb.emit_int_add_in_place(*width, cur_mv, one_mv, line)?;
                    fb.copy_val_to_mem(cur_mp, cur_lid, cur_mv, line)?;
                    let ge_end = fb.emit_int_cmp(*width, CmpCond::Ge, cur_mv, end_mv, line)?;
                    let ret_br = fb.cur_pc();
                    fb.emit_br(Opcode::BrIfFalse, 0, ge_end, 0, line);
                    let t_r = fb.alloc_reg(RegTy::Bool);
                    fb.emit_ri(Opcode::ConstBool, 0, t_r, 1, line);
                    fb.copy_val_to_mem(done_mp, done_lid, MirVal::Reg(t_r), line)?;
                    let ret_pc = fb.cur_pc();
                    fb.patch_br(ret_br, ret_pc);
                    fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                }
            }
            IterPipeKind::Take { inner } => {
                let (in_off, in_lid) = field_info(&fb, iter_lid, "inner")?;
                let (rem_off, rem_lid) = field_info(&fb, iter_lid, "rem")?;
                let inner_next_key = resolve_owned_iter_next_fn_key(fb.mb.info, inner)?;

                let rem_cp = fb.alloc_reg(RegTy::ConstPtr(rem_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, rem_cp, self_r, rem_off, line);
                let rem_v = fb.load_leaf_from_ptr(rem_cp, rem_lid, line)?;
                let zero = fb.emit_int_const(IntWidth::U64, 0, line);
                let is_zero = fb.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(rem_v), zero, line)?;
                let cont_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfFalse, 0, is_zero, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let cont_pc = fb.cur_pc();
                fb.patch_br(cont_br, cont_pc);
                let one = fb.emit_int_const(IntWidth::U64, 1, line);
                let one_r = fb.expect_reg(one)?;
                let new_rem = fb.alloc_reg(RegTy::U64);
                fb.emit_rrr(Opcode::SubU64, 0, new_rem, rem_v, one_r, line);
                let rem_mp = fb.alloc_reg(RegTy::MutPtr(rem_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, rem_mp, self_r, rem_off, line);
                fb.copy_val_to_mem(rem_mp, rem_lid, MirVal::Reg(new_rem), line)?;

                let in_mp = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp, self_r, in_off, line);
                let opt_val = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp, lid: in_lid, is_mut: true }, line)?;
                fb.copy_val_to_mem(sret_r, opt_lid, opt_val, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            IterPipeKind::Skip { inner } => {
                let (in_off, in_lid) = field_info(&fb, iter_lid, "inner")?;
                let (ts_off, ts_lid) = field_info(&fb, iter_lid, "to_skip")?;
                let (sk_off, sk_lid) = field_info(&fb, iter_lid, "skipped")?;
                let inner_next_key = resolve_owned_iter_next_fn_key(fb.mb.info, inner)?;

                let sk_cp = fb.alloc_reg(RegTy::ConstPtr(sk_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, sk_cp, self_r, sk_off, line);
                let sk_v = fb.load_leaf_from_ptr(sk_cp, sk_lid, line)?;
                let already_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, sk_v, 0, line);

                // 首次调用：标记 skipped = true 并丢弃 `to_skip` 项
                let sk_mp = fb.alloc_reg(RegTy::MutPtr(sk_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, sk_mp, self_r, sk_off, line);
                let t_r = fb.alloc_reg(RegTy::Bool);
                fb.emit_ri(Opcode::ConstBool, 0, t_r, 1, line);
                fb.copy_val_to_mem(sk_mp, sk_lid, MirVal::Reg(t_r), line)?;

                let ts_cp = fb.alloc_reg(RegTy::ConstPtr(ts_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, ts_cp, self_r, ts_off, line);
                let cnt = fb.load_leaf_from_ptr(ts_cp, ts_lid, line)?;
                let zero = fb.emit_int_const(IntWidth::U64, 0, line);
                let one = fb.emit_int_const(IntWidth::U64, 1, line);
                let one_r = fb.expect_reg(one)?;

                let loop_head = fb.cur_pc();
                let is_done = fb.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(cnt), zero, line)?;
                let loop_exit_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_done, 0, line);

                let in_mp = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp, self_r, in_off, line);
                let disc = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp, lid: in_lid, is_mut: true }, line)?;
                let is_some_r = fb.emit_opt_is_some(disc, line)?;
                let is_some_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_some_r, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let is_some_pc = fb.cur_pc();
                fb.patch_br(is_some_br, is_some_pc);
                fb.emit_rrr(Opcode::SubU64, 0, cnt, cnt, one_r, line);
                let back_jmp = fb.cur_pc();
                fb.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                fb.patch_jmp(back_jmp, loop_head);

                let pull_pc = fb.cur_pc();
                fb.patch_br(already_br, pull_pc);
                fb.patch_br(loop_exit_br, pull_pc);

                let in_mp2 = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp2, self_r, in_off, line);
                let opt_val = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp2, lid: in_lid, is_mut: true }, line)?;
                fb.copy_val_to_mem(sret_r, opt_lid, opt_val, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            IterPipeKind::StepBy { inner } => {
                let (in_off, in_lid) = field_info(&fb, iter_lid, "inner")?;
                let (st_off, st_lid) = field_info(&fb, iter_lid, "step")?;
                let (sd_off, sd_lid) = field_info(&fb, iter_lid, "started")?;
                let inner_next_key = resolve_owned_iter_next_fn_key(fb.mb.info, inner)?;

                let sd_cp = fb.alloc_reg(RegTy::ConstPtr(sd_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, sd_cp, self_r, sd_off, line);
                let sd_v = fb.load_leaf_from_ptr(sd_cp, sd_lid, line)?;
                let started_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, sd_v, 0, line);

                // 首元素：直接置 started = true 并拉 1 次
                let sd_mp = fb.alloc_reg(RegTy::MutPtr(sd_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, sd_mp, self_r, sd_off, line);
                let t_r = fb.alloc_reg(RegTy::Bool);
                fb.emit_ri(Opcode::ConstBool, 0, t_r, 1, line);
                fb.copy_val_to_mem(sd_mp, sd_lid, MirVal::Reg(t_r), line)?;
                let jmp_pull = fb.cur_pc();
                fb.emit_ri(Opcode::Jmp, 0, 0, 0, line);

                let started_pc = fb.cur_pc();
                fb.patch_br(started_br, started_pc);
                let st_cp = fb.alloc_reg(RegTy::ConstPtr(st_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, st_cp, self_r, st_off, line);
                let step_v = fb.load_leaf_from_ptr(st_cp, st_lid, line)?;
                let one = fb.emit_int_const(IntWidth::U64, 1, line);
                let one_r = fb.expect_reg(one)?;
                let skip_cnt = fb.alloc_reg(RegTy::U64);
                fb.emit_rrr(Opcode::SubU64, 0, skip_cnt, step_v, one_r, line);
                let zero = fb.emit_int_const(IntWidth::U64, 0, line);

                let loop_head = fb.cur_pc();
                let is_done = fb.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(skip_cnt), zero, line)?;
                let loop_exit_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_done, 0, line);
                let in_mp = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp, self_r, in_off, line);
                let disc = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp, lid: in_lid, is_mut: true }, line)?;
                let is_some_r = fb.emit_opt_is_some(disc, line)?;
                let is_some_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_some_r, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                let is_some_pc = fb.cur_pc();
                fb.patch_br(is_some_br, is_some_pc);
                fb.emit_rrr(Opcode::SubU64, 0, skip_cnt, skip_cnt, one_r, line);
                let back_jmp = fb.cur_pc();
                fb.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                fb.patch_jmp(back_jmp, loop_head);

                let pull_pc = fb.cur_pc();
                fb.patch_jmp(jmp_pull, pull_pc);
                fb.patch_br(loop_exit_br, pull_pc);
                let in_mp2 = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp2, self_r, in_off, line);
                let opt_val = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp2, lid: in_lid, is_mut: true }, line)?;
                fb.copy_val_to_mem(sret_r, opt_lid, opt_val, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            IterPipeKind::Filter { inner, pred_fn } => {
                let (in_off, in_lid) = field_info(&fb, iter_lid, "inner")?;
                let inner_next_key = resolve_owned_iter_next_fn_key(fb.mb.info, inner)?;

                let loop_head = fb.cur_pc();
                let in_mp = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp, self_r, in_off, line);
                let opt_val = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp, lid: in_lid, is_mut: true }, line)?;
                let is_some_r = fb.emit_opt_is_some(opt_val, line)?;
                let is_some_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_some_r, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let is_some_pc = fb.cur_pc();
                fb.patch_br(is_some_br, is_some_pc);
                let elem_mv = fb.extract_option_some_val(opt_val, &item_ty, line)?;
                let pred_res = fb.call_pure_fn_with_vals(pred_fn, &[elem_mv], line)?;
                let pr = fb.expect_reg(pred_res)?;
                let retry_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfFalse, 0, pr, 0, line);

                fb.copy_val_to_mem(sret_r, opt_lid, opt_val, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
                fb.patch_br(retry_br, loop_head);
            }
            IterPipeKind::Map {
                inner,
                map_fn,
                out_ty,
            } => {
                let (in_off, in_lid) = field_info(&fb, iter_lid, "inner")?;
                let inner_next_key = resolve_owned_iter_next_fn_key(fb.mb.info, inner)?;
                let in_item_ty = inner.item_ty();
                let out_lid = fb.mb.lb.intern_ty(out_ty)?;

                let in_mp = fb.alloc_reg(RegTy::MutPtr(in_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, in_mp, self_r, in_off, line);
                let opt_val = fb.call_next_into_slot(&inner_next_key, MirVal::Ptr { reg: in_mp, lid: in_lid, is_mut: true }, line)?;
                let is_some_r = fb.emit_opt_is_some(opt_val, line)?;
                let is_some_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, is_some_r, 0, line);
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 0, line);
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let is_some_pc = fb.cur_pc();
                fb.patch_br(is_some_br, is_some_pc);
                let elem_mv = fb.extract_option_some_val(opt_val, &in_item_ty, line)?;
                let mapped = fb.call_pure_fn_with_vals(map_fn, &[elem_mv], line)?;
                fb.emit_ri(Opcode::InitVariant, 0, sret_r, 1, line);
                fb.store_val_into_variant_field(sret_r, 1, 0, out_lid, mapped, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            IterPipeKind::Chain { first, second, .. } => {
                let (f_off, f_lid) = field_info(&fb, iter_lid, "first")?;
                let (s_off, s_lid) = field_info(&fb, iter_lid, "second")?;
                let (on_off, on_lid) = field_info(&fb, iter_lid, "on_second")?;
                let first_next = resolve_owned_iter_next_fn_key(fb.mb.info, first)?;
                let second_next = resolve_owned_iter_next_fn_key(fb.mb.info, second)?;

                let on_cp = fb.alloc_reg(RegTy::ConstPtr(on_lid));
                fb.emit_ptr_off(Opcode::FieldConstPtr, on_cp, self_r, on_off, line);
                let on_v = fb.load_leaf_from_ptr(on_cp, on_lid, line)?;
                let go_second_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfTrue, 0, on_v, 0, line);

                let f_mp = fb.alloc_reg(RegTy::MutPtr(f_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, f_mp, self_r, f_off, line);
                let f_opt = fb.call_next_into_slot(&first_next, MirVal::Ptr { reg: f_mp, lid: f_lid, is_mut: true }, line)?;
                let f_some = fb.emit_opt_is_some(f_opt, line)?;
                let f_none_br = fb.cur_pc();
                fb.emit_br(Opcode::BrIfFalse, 0, f_some, 0, line);
                fb.copy_val_to_mem(sret_r, opt_lid, f_opt, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);

                let switch_pc = fb.cur_pc();
                fb.patch_br(f_none_br, switch_pc);
                let on_mp = fb.alloc_reg(RegTy::MutPtr(on_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, on_mp, self_r, on_off, line);
                let t_r = fb.alloc_reg(RegTy::Bool);
                fb.emit_ri(Opcode::ConstBool, 0, t_r, 1, line);
                fb.copy_val_to_mem(on_mp, on_lid, MirVal::Reg(t_r), line)?;

                let second_pc = fb.cur_pc();
                fb.patch_br(go_second_br, second_pc);
                let s_mp = fb.alloc_reg(RegTy::MutPtr(s_lid));
                fb.emit_ptr_off(Opcode::FieldMutPtr, s_mp, self_r, s_off, line);
                let s_opt = fb.call_next_into_slot(&second_next, MirVal::Ptr { reg: s_mp, lid: s_lid, is_mut: true }, line)?;
                fb.copy_val_to_mem(sret_r, opt_lid, s_opt, line)?;
                fb.emit_ri(Opcode::RetVoid, 0, 0, 0, line);
            }
            _ => return Err(format!("invalid owned iterator kind for next synthesis: {pipe:?}")),
        }

        fb.finish()
    }
}

impl<'a, 'b> FnBuilder<'a, 'b> {
    /// 调用纯同步辅助函数（用于 `filter`/`map`/`any`/`all`/`find`/`fold` 回调）。
    pub(crate) fn call_pure_fn_with_vals(
        &mut self,
        fn_key: &str,
        arg_vals: &[MirVal],
        line: u32,
    ) -> Result<MirVal, String> {
        let sig = self
            .mb
            .fn_sigs
            .get(fn_key)
            .cloned()
            .ok_or_else(|| format!("callback fn '{fn_key}' not registered"))?;
        self.emit_call_with_window(
            Opcode::Call,
            sig.fn_id,
            &sig.param_reg_tys,
            sig.has_sret,
            sig.sret_layout_id,
            None,
            sig.ret_reg_ty,
            arg_vals,
            line,
        )
    }

    /// 调用迭代器 `next(mut self) -> Option<Item>` 到临时 sret 槽。
    pub(crate) fn call_next_into_slot(
        &mut self,
        next_fn_key: &str,
        self_mut_ptr: MirVal,
        line: u32,
    ) -> Result<MirVal, String> {
        let sig = self
            .mb
            .fn_sigs
            .get(next_fn_key)
            .cloned()
            .ok_or_else(|| format!("iter next fn '{next_fn_key}' not registered"))?;
        self.emit_call_with_window(
            Opcode::Call,
            sig.fn_id,
            &sig.param_reg_tys,
            sig.has_sret,
            sig.sret_layout_id,
            None,
            sig.ret_reg_ty,
            &[self_mut_ptr],
            line,
        )
    }

    /// 检测 `Option<T>`（含标量 `OptSlice` 与聚合 `Option`）是否为 `Some`，返回 `RegTy::Bool` 寄存器。
    pub(crate) fn emit_opt_is_some(&mut self, opt_val: MirVal, line: u32) -> Result<u16, String> {
        if let MirVal::Reg(r) = opt_val {
            let b = self.alloc_reg(RegTy::Bool);
            self.emit_rrr(Opcode::OptSliceIsSome, 0, b, r, 0, line);
            return Ok(b);
        }
        let (op_p, _, _) = self.expect_ptr(opt_val, line)?;
        let tag_r = self.alloc_reg(RegTy::U64);
        self.emit_rrr(Opcode::ReadTag, 0, tag_r, op_p, 0, line);
        let zero = self.emit_int_const(IntWidth::U64, 0, line);
        self.emit_int_cmp(IntWidth::U64, CmpCond::Ne, MirVal::Reg(tag_r), zero, line)
    }

    /// 从已确认 `Some` 的 `Option<T>` 中提取元素为 `MirVal`。
    pub(crate) fn extract_option_some_val(
        &mut self,
        opt_val: MirVal,
        item_ty: &Ty,
        line: u32,
    ) -> Result<MirVal, String> {
        if let MirVal::Reg(r) = opt_val {
            let elid = match item_ty.strip_refinement() {
                Ty::Slice(elem) => self.mb.lb.intern_ty(&elem)?,
                _ => return Err("OptSlice unwrap requires Slice item type".to_string()),
            };
            let dst = self.alloc_reg(RegTy::Slice(elid));
            self.emit_rrr(Opcode::OptSliceUnwrap, 0, dst, r, 0, line);
            return Ok(MirVal::Reg(dst));
        }
        let (opt_ptr, _, _) = self.expect_ptr(opt_val, line)?;
        self.load_variant_field_as_val(opt_ptr, 1, 0, item_ty, None, line)
    }

    /// 降级全部 `ResolvedMethodTarget`（点号调用与限定路径调用共用单源）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_resolved_method_target(
        &mut self,
        target: &ResolvedMethodTarget,
        receiver: Option<&Expr>,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        match target {
            ResolvedMethodTarget::ImplMethod {
                fn_key,
                receiver: recv_kind,
                target_ty,
                ..
            } => self.lower_impl_method_call(
                fn_key, *recv_kind, target_ty, receiver, args, dst_slot, line,
            ),
            ResolvedMethodTarget::BuiltinDeriveOp {
                trait_key,
                method_name,
                target_ty,
            } => self.lower_builtin_derive_op(
                trait_key,
                method_name,
                target_ty,
                receiver,
                args,
                expr_ty,
                dst_slot,
                line,
            ),
            ResolvedMethodTarget::IterOp { op, pipe } => self.lower_iter_op(
                op,
                pipe,
                receiver.ok_or_else(|| "IterOp requires receiver".to_string())?,
                args,
                expr_ty,
                dst_slot,
                line,
            ),
            ResolvedMethodTarget::GenericTraitMethod {
                param_name,
                method_name,
                ..
            } => Err(format!(
                "unmonomorphized generic trait call '{param_name}::{method_name}' reached MIR"
            )),
        }
    }

    /// 降级用户 `impl` 方法调用（含标量 `mut self` 临时栈槽 `StoreVal -> Call -> LoadVal` 回写与 `StateView<S>` 只读转发）。
    #[allow(clippy::too_many_arguments)]
    fn lower_impl_method_call(
        &mut self,
        fn_key: &str,
        recv_kind: ReceiverKind,
        target_ty: &Ty,
        receiver: Option<&Expr>,
        args: &[Expr],
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let sig = self
            .mb
            .fn_sigs
            .get(fn_key)
            .cloned()
            .ok_or_else(|| format!("impl method '{fn_key}' not registered"))?;

        let mut call_args: Vec<MirVal> = Vec::with_capacity(args.len() + 1);
        // 标量 `mut self` 回写记录：`(orig_var_reg, is_i128, tmp_slot_idx, target_lid)`
        let mut scalar_writeback: Option<(u16, bool, u32, LayoutId)> = None;

        match recv_kind {
            ReceiverKind::None => {}
            ReceiverKind::RefSelf => {
                let recv = receiver.ok_or_else(|| "RefSelf call missing receiver".to_string())?;
                let rv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                call_args.push(rv);
            }
            ReceiverKind::MutSelf => {
                let recv = receiver.ok_or_else(|| "MutSelf call missing receiver".to_string())?;
                let target_lid = self.mb.lb.intern_ty(target_ty)?;
                let vk = self.mb.val_kind_of(target_ty)?;
                if matches!(vk, ValKind::Unit) {
                    let _ = self.lower_expr_val(recv)?;
                    call_args.push(MirVal::Unit);
                } else if crate::checker::Checker::is_place_expr(recv) {
                    let loc = self.lower_place(recv, true)?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    match loc {
                        PlaceLoc::VarReg { reg, is_i128 } => {
                            // 标量/I128 左值 `mut self`：临时帧槽存入 -> 传 MutPtr -> 调毕回写原寄存器！
                            let sidx = self.alloc_frame_slot(target_lid);
                            let mp = self.alloc_reg(RegTy::MutPtr(target_lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, mp, sidx, line);
                            let init_val = if is_i128 {
                                MirVal::I128(reg)
                            } else {
                                MirVal::Reg(reg)
                            };
                            self.copy_val_to_mem(mp, target_lid, init_val, line)?;
                            scalar_writeback = Some((reg, is_i128, sidx, target_lid));
                            call_args.push(MirVal::Slot {
                                slot_idx: sidx,
                                lid: target_lid,
                            });
                        }
                        PlaceLoc::VarSlot { slot_idx, lid } => {
                            call_args.push(MirVal::Slot { slot_idx, lid });
                        }
                        PlaceLoc::MemPtr { ptr, lid, .. } => {
                            call_args.push(MirVal::Ptr {
                                reg: ptr,
                                lid,
                                is_mut: true,
                            });
                        }
                        PlaceLoc::ProductField {
                            base_ptr,
                            off,
                            field_lid,
                            ..
                        } => {
                            let fp = self.alloc_reg(RegTy::MutPtr(field_lid));
                            self.emit_ptr_off(Opcode::FieldMutPtr, fp, base_ptr, off, line);
                            call_args.push(MirVal::Ptr {
                                reg: fp,
                                lid: field_lid,
                                is_mut: true,
                            });
                        }
                        PlaceLoc::VarUnit => call_args.push(MirVal::Unit),
                    }
                } else {
                    // 独立临时右值调 `mut self`（如 `Counter { n: 0 }.next()` 或 `5_i64.bump(1)`）：落临时槽不回写
                    let rv = self.lower_expr_val(recv)?;
                    if self.terminated {
                        return Ok(MirVal::Unit);
                    }
                    match rv {
                        MirVal::Slot { slot_idx, lid } => {
                            call_args.push(MirVal::Slot { slot_idx, lid });
                        }
                        other => {
                            let sidx = self.alloc_frame_slot(target_lid);
                            let mp = self.alloc_reg(RegTy::MutPtr(target_lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, mp, sidx, line);
                            self.copy_val_to_mem(mp, target_lid, other, line)?;
                            call_args.push(MirVal::Slot {
                                slot_idx: sidx,
                                lid: target_lid,
                            });
                        }
                    }
                }
            }
        }

        for a in args {
            let v = self.lower_expr_val(a)?;
            if self.terminated {
                return Ok(MirVal::Unit);
            }
            call_args.push(v);
        }

        let out = self.emit_call_with_window(
            Opcode::Call,
            sig.fn_id,
            &sig.param_reg_tys,
            sig.has_sret,
            sig.sret_layout_id,
            None,
            sig.ret_reg_ty,
            &call_args,
            line,
        )?;

        // 标量/I128 左值 `mut self` 调用后精准回写原寄存器
        if let Some((orig_reg, is_i128, sidx, lid)) = scalar_writeback {
            let mp = self.alloc_reg(RegTy::MutPtr(lid));
            self.emit_ri(Opcode::FrameSlotPtr, 0, mp, sidx, line);
            let cp = self.ensure_const_ptr(mp, lid, true, line);
            let loaded = self.load_leaf_from_ptr(cp, lid, line)?;
            if is_i128 {
                self.emit_rrr(Opcode::MovI128, 0, orig_reg, loaded, 0, line);
            } else {
                self.emit_rrr(Opcode::Mov, 0, orig_reg, loaded, 0, line);
            }
        }

        if sig.has_sret {
            if let Some(target) = dst_slot {
                let (dp, out_val) = self.resolve_target_ptr(Some(target), sig.sret_layout_id, line);
                self.copy_val_to_mem(dp, sig.sret_layout_id, out, line)?;
                return Ok(out_val);
            }
        }
        Ok(out)
    }

    /// 降级内置派生/契约方法调用（统一复用 `.jbc` v0.3 六指令单源引擎）。
    #[allow(clippy::too_many_arguments)]
    fn lower_builtin_derive_op(
        &mut self,
        trait_key: &str,
        method_name: &str,
        target_ty: &Ty,
        receiver: Option<&Expr>,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        let target_lid = self.mb.lb.intern_ty(target_ty)?;
        match (trait_key, method_name) {
            ("Eq", "eq") => {
                let recv = receiver.ok_or_else(|| "Eq::eq missing receiver".to_string())?;
                let lv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let rv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                self.emit_eq_vals(target_ty, lv, rv, false, line)
            }
            ("Clone", "clone") => {
                let recv = receiver.ok_or_else(|| "Clone::clone missing receiver".to_string())?;
                let lv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                match self.mb.val_kind_of(target_ty)? {
                    ValKind::Unit => Ok(MirVal::Unit),
                    ValKind::Scalar(RegTy::HotHandle(_)) => {
                        let sr = self.expect_reg(lv)?;
                        let dr = self.alloc_reg(self.reg_types[sr as usize]);
                        self.emit_rrr(Opcode::HotClone, 0, dr, sr, 0, line);
                        Ok(MirVal::Reg(dr))
                    }
                    ValKind::Scalar(rt) => {
                        let sr = self.expect_reg(lv)?;
                        let dr = self.alloc_reg(rt);
                        self.emit_rrr(Opcode::Mov, 0, dr, sr, 0, line);
                        Ok(MirVal::Reg(dr))
                    }
                    ValKind::I128 => {
                        let sr = self.expect_i128(lv)?;
                        let dr = self.alloc_i128_pair();
                        self.emit_rrr(Opcode::MovI128, 0, dr, sr, 0, line);
                        Ok(MirVal::I128(dr))
                    }
                    ValKind::Agg(lid) => {
                        let (dp, out_val) = self.resolve_target_ptr(dst_slot, lid, line);
                        if self.mb.lb.layouts[lid as usize].contains_hot_handle() {
                            let (src_reg, _, _) = self.expect_ptr(lv, line)?;
                            self.emit_rrr(Opcode::HotCloneAgg, 0, dp, src_reg, 0, line);
                        } else {
                            self.copy_val_to_mem(dp, lid, lv, line)?;
                        }
                        Ok(out_val)
                    }
                }
            }
            ("Debug", "debug_str") => {
                let recv = receiver.ok_or_else(|| "Debug::debug_str missing receiver".to_string())?;
                let rv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let src_r = self.prepare_derive_src_reg(rv, target_ty, target_lid, line)?;
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::LayoutDebug, 0, dst, src_r, target_lid as u16, line);
                Ok(MirVal::Reg(dst))
            }
            ("Json", "to_json") => {
                let recv = receiver.ok_or_else(|| "Json::to_json missing receiver".to_string())?;
                let rv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let src_r = self.prepare_derive_src_reg(rv, target_ty, target_lid, line)?;
                let dst = self.alloc_reg(RegTy::Str);
                self.emit_rrr(Opcode::LayoutToJson, 0, dst, src_r, target_lid as u16, line);
                Ok(MirVal::Reg(dst))
            }
            ("Json", "from_json") => {
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let sr = self.expect_reg(sv)?;
                let res_lid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, res_lid, line);
                self.emit_rrr(Opcode::LayoutFromJson, 0, dp, sr, target_lid as u16, line);
                Ok(out_val)
            }
            ("Bytes", "to_bytes") => {
                let recv = receiver.ok_or_else(|| "Bytes::to_bytes missing receiver".to_string())?;
                let rv = self.lower_expr_val(recv)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let src_r = self.prepare_derive_src_reg(rv, target_ty, target_lid, line)?;
                let arr_lid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, arr_lid, line);
                self.emit_rrr(Opcode::LayoutToBytes, 0, dp, src_r, target_lid as u16, line);
                Ok(out_val)
            }
            ("Bytes", "from_bytes") => {
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let sr = self.expect_reg(sv)?;
                let res_lid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, res_lid, line);
                self.emit_rrr(Opcode::LayoutFromBytes, 0, dp, sr, target_lid as u16, line);
                Ok(out_val)
            }
            _ => Err(format!(
                "unsupported builtin derive op {trait_key}::{method_name}"
            )),
        }
    }

    /// 将任意 `MirVal` 规整为 `LayoutDebug`/`LayoutToJson`/`LayoutToBytes` 的操作数寄存器 `a`（支持 `StateView<S>` 直传）。
    pub(crate) fn prepare_derive_src_reg(
        &mut self,
        val: MirVal,
        ty: &Ty,
        lid: LayoutId,
        line: u32,
    ) -> Result<u16, String> {
        match self.mb.val_kind_of(ty)? {
            ValKind::Unit => Ok(0),
            ValKind::Scalar(_) => self.expect_reg(val),
            ValKind::I128 => self.expect_i128(val),
            ValKind::Agg(_) => {
                if let MirVal::Reg(sr) = val {
                    if matches!(self.reg_types.get(sr as usize), Some(RegTy::StateView(_))) {
                        return Ok(sr);
                    }
                }
                let (p, _, _) = self.expect_ptr(val, line)?;
                let _ = lid;
                Ok(p)
            }
        }
    }

    /// 通用值相等比较（复用 `.jbc` 全部等值指令，供 `Eq::eq` 与 `==` 共享）。
    pub(crate) fn emit_eq_vals(
        &mut self,
        ty: &Ty,
        lv: MirVal,
        rv: MirVal,
        ne: bool,
        line: u32,
    ) -> Result<MirVal, String> {
        let base = ty.strip_refinement();
        let ne_aux = u8::from(ne);
        let dst = self.alloc_reg(RegTy::Bool);
        match self.mb.val_kind_of(&base)? {
            ValKind::Unit => {
                self.emit_ri(Opcode::ConstBool, 0, dst, u32::from(!ne), line);
            }
            ValKind::Scalar(RegTy::Bool) => {
                let a = self.expect_reg(lv)?;
                let b = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::CmpBool, ne_aux, dst, a, b, line);
            }
            ValKind::Scalar(RegTy::Str) => {
                let a = self.expect_reg(lv)?;
                let b = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::StrEq, ne_aux, dst, a, b, line);
            }
            ValKind::Scalar(RegTy::Slice(_)) => {
                let a = self.expect_reg(lv)?;
                let b = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::SliceEq, ne_aux, dst, a, b, line);
            }
            ValKind::Scalar(RegTy::OptSlice(_)) => {
                let a = self.expect_reg(lv)?;
                let b = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::OptSliceEq, ne_aux, dst, a, b, line);
            }
            ValKind::Scalar(RegTy::HotHandle(_)) => {
                let a = self.expect_reg(lv)?;
                let b = self.expect_reg(rv)?;
                self.emit_rrr(Opcode::HotEq, ne_aux, dst, a, b, line);
            }
            ValKind::Scalar(_) => {
                let w = match base {
                    Ty::Int { width, .. } => width,
                    Ty::Fixed { .. } | Ty::Bps { .. } => IntWidth::I64,
                    _ => return Err(format!("non-equatable scalar type {base}")),
                };
                let cond = if ne { CmpCond::Ne } else { CmpCond::Eq };
                let cr = self.emit_int_cmp(w, cond, lv, rv, line)?;
                return Ok(MirVal::Reg(cr));
            }
            ValKind::I128 => {
                let cond = if ne { CmpCond::Ne } else { CmpCond::Eq };
                let cr = self.emit_int_cmp(IntWidth::I128, cond, lv, rv, line)?;
                return Ok(MirVal::Reg(cr));
            }
            ValKind::Agg(_) => {
                let (pa, _, _) = self.expect_ptr(lv, line)?;
                let (pb, _, _) = self.expect_ptr(rv, line)?;
                self.emit_rrr(Opcode::AggEq, ne_aux, dst, pa, pb, line);
            }
        }
        Ok(MirVal::Reg(dst))
    }

    // ==================== 双层惰性迭代器降级 ====================

    #[allow(clippy::too_many_arguments)]
    fn lower_iter_op(
        &mut self,
        op: &IterMethodOp,
        pipe: &IterPipeKind,
        receiver: &Expr,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        // 1. 终端消费者（均作用于完整管道，借用型走纯寄存器循环，拥有型走标准 `next` 循环）
        if matches!(
            op,
            IterMethodOp::Next
                | IterMethodOp::Count
                | IterMethodOp::Sum
                | IterMethodOp::Any(_)
                | IterMethodOp::All(_)
                | IterMethodOp::Find(_)
                | IterMethodOp::Fold(_)
        ) {
            return self.lower_iter_consumer(op, pipe, receiver, args, expr_ty, dst_slot, line);
        }

        // 2. 惰性构造器（入口或组合子）
        // 借用型管道视图本身不落内存，唯有被终端消费者或 `for` 驱动时才沿 AST 递归初始化；
        // 若出现在孤立 `Stmt::Expr`（触发了 `W_UNUSED_ITERATOR`）则仅按需校验动态 `step_by(0)` 后返回 Unit。
        if pipe.is_borrowed() {
            let _ = self.init_borrowed_pipe_state(receiver, pipe, op, args, line)?;
            return Ok(MirVal::Unit);
        }

        // 拥有型一等值迭代器：构造真实 `LayoutTable` 结构体到 `dst_slot`
        let iter_lid = self.mb.lb.intern_ty(&Ty::Iter(Box::new(pipe.clone())))?;
        let (dp, out_val) = self.resolve_target_ptr(dst_slot, iter_lid, line);

        let write_field = |this: &mut Self, name: &str, val: MirVal| -> Result<(), String> {
            let (off, flid) = this.mb.lb.layouts[iter_lid as usize]
                .product_fields()
                .and_then(|fs| fs.iter().find(|f| f.name == name))
                .map(|f| (f.offset, f.layout_id))
                .ok_or_else(|| format!("owned iter L{iter_lid} missing field '{name}'"))?;
            let fp = this.alloc_reg(RegTy::MutPtr(flid));
            this.emit_ptr_off(Opcode::FieldMutPtr, fp, dp, off, line);
            this.copy_val_to_mem(fp, flid, val, line)
        };

        match (op, pipe) {
            (IterMethodOp::EnterRange, IterPipeKind::Range { width, inclusive }) => {
                let ExprKind::Range { start, end, .. } = &receiver.kind else {
                    return Err("EnterRange expects ExprKind::Range receiver".to_string());
                };
                let sv = self.lower_expr_val(start)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let ev = self.lower_expr_val(end)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let done_cond = if *inclusive { CmpCond::Gt } else { CmpCond::Ge };
                let done_r = self.emit_int_cmp(*width, done_cond, sv, ev, line)?;
                write_field(self, "cur", sv)?;
                write_field(self, "end", ev)?;
                write_field(self, "done", MirVal::Reg(done_r))?;
                Ok(out_val)
            }
            (IterMethodOp::Take, _) => {
                let iv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let nv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                write_field(self, "inner", iv)?;
                write_field(self, "rem", nv)?;
                Ok(out_val)
            }
            (IterMethodOp::Skip, _) => {
                let iv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let nv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let f_r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, f_r, 0, line);
                write_field(self, "inner", iv)?;
                write_field(self, "to_skip", nv)?;
                write_field(self, "skipped", MirVal::Reg(f_r))?;
                Ok(out_val)
            }
            (IterMethodOp::StepBy, _) => {
                let iv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let zero = self.emit_int_const(IntWidth::U64, 0, line);
                let nz = self.emit_int_cmp(IntWidth::U64, CmpCond::Ne, sv, zero, line)?;
                self.emit_ri(
                    Opcode::AssertTrue,
                    0,
                    nz,
                    TrapKind::RequiresViolation as u32,
                    line,
                );
                let f_r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, f_r, 0, line);
                write_field(self, "inner", iv)?;
                write_field(self, "step", sv)?;
                write_field(self, "started", MirVal::Reg(f_r))?;
                Ok(out_val)
            }
            (IterMethodOp::Filter(_), _) | (IterMethodOp::Map(_), _) => {
                let iv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                write_field(self, "inner", iv)?;
                Ok(out_val)
            }
            (IterMethodOp::Chain, _) => {
                let fv = self.lower_expr_val(receiver)?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let sv = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let f_r = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, f_r, 0, line);
                write_field(self, "first", fv)?;
                write_field(self, "second", sv)?;
                write_field(self, "on_second", MirVal::Reg(f_r))?;
                Ok(out_val)
            }
            _ => Err(format!("unexpected owned iter constructor op: {op:?}")),
        }
    }

    /// 递归沿 AST 链构建纯寄存器 `BorrowedPipeState`（处理任意借用与拥有型混排管道）。
    fn build_pipe_state_from_expr(
        &mut self,
        expr: &Expr,
        pipe: &IterPipeKind,
        line: u32,
    ) -> Result<BorrowedPipeState, String> {
        if !pipe.is_borrowed() {
            // 拥有型一等值迭代器直接求值到 1 个局部帧槽
            let iter_ty = pipe.as_owned_field_ty();
            let iter_lid = self.mb.lb.intern_ty(&iter_ty)?;
            let sidx = self.alloc_frame_slot(iter_lid);
            let v = self.lower_expr_into(
                expr,
                Some(SlotTarget::Local {
                    slot_idx: sidx,
                    lid: iter_lid,
                }),
            )?;
            let final_slot = match v {
                MirVal::Slot { slot_idx, .. } => slot_idx,
                other => {
                    let dp = self.alloc_reg(RegTy::MutPtr(iter_lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                    self.copy_val_to_mem(dp, iter_lid, other, line)?;
                    sidx
                }
            };
            let next_fn_key = resolve_owned_iter_next_fn_key(self.mb.info, pipe)?;
            return Ok(BorrowedPipeState::OwnedSlot {
                slot_idx: final_slot,
                iter_lid,
                next_fn_key,
                item_ty: pipe.item_ty(),
            });
        }

        let ExprKind::MethodCall {
            receiver, args, ..
        } = &expr.kind
        else {
            return Err("borrowed iterator pipeline must be a method chain expression".to_string());
        };
        let target = self
            .mb
            .info
            .resolved_methods
            .get(&expr.id)
            .cloned()
            .ok_or_else(|| "missing ResolvedMethodTarget on borrowed iterator".to_string())?;
        let ResolvedMethodTarget::IterOp { op, .. } = target else {
            return Err("expected IterOp on borrowed iterator".to_string());
        };
        self.init_borrowed_pipe_state(receiver, pipe, &op, args, line)
    }

    fn init_borrowed_pipe_state(
        &mut self,
        receiver: &Expr,
        pipe: &IterPipeKind,
        op: &IterMethodOp,
        args: &[Expr],
        line: u32,
    ) -> Result<BorrowedPipeState, String> {
        match (op, pipe) {
            (IterMethodOp::EnterArray, IterPipeKind::ArrayRef { elem, cap }) => {
                let src = if self.is_async() {
                    let v = self.lower_expr_val(receiver)?;
                    match v {
                        MirVal::Slot { slot_idx, lid } => PipeContainerSrc::FrameSlot { slot_idx, lid },
                        other => {
                            let (p, lid, _) = self.expect_ptr(other, line)?;
                            let sidx = self.alloc_frame_slot(lid);
                            let dp = self.alloc_reg(RegTy::MutPtr(lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                            let sz = self.mb.lb.layouts[lid as usize].size;
                            self.emit_ptr_off(Opcode::CopyBytes, dp, p, sz, line);
                            PipeContainerSrc::FrameSlot { slot_idx: sidx, lid }
                        }
                    }
                } else {
                    PipeContainerSrc::PtrReg(self.lower_expr_as_const_ptr(receiver)?)
                };
                let idx_reg = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, idx_reg, 0, line);
                let len_reg = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, len_reg, *cap as u32, line);
                let elem_lid = self.mb.lb.intern_ty(elem)?;
                Ok(BorrowedPipeState::ArrayRef {
                    src,
                    idx_reg,
                    len_reg,
                    elem_ty: (**elem).clone(),
                    elem_lid,
                })
            }
            (IterMethodOp::EnterSlice, IterPipeKind::SliceRef { elem }) => {
                let sv = self.lower_expr_val(receiver)?;
                let slice_reg = self.expect_reg(sv)?;
                let idx_reg = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, idx_reg, 0, line);
                let len_reg = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SliceLen, 0, len_reg, slice_reg, 0, line);
                let elem_lid = self.mb.lb.intern_ty(elem)?;
                Ok(BorrowedPipeState::SliceRef {
                    slice_reg,
                    idx_reg,
                    len_reg,
                    elem_ty: (**elem).clone(),
                    elem_lid,
                })
            }
            (IterMethodOp::EnterRingBuf, IterPipeKind::RingBufRef { elem, .. }) => {
                let (src, len_reg) = if self.is_async() {
                    let v = self.lower_expr_val(receiver)?;
                    let (slot_idx, lid) = match v {
                        MirVal::Slot { slot_idx, lid } => (slot_idx, lid),
                        other => {
                            let (p, lid, _) = self.expect_ptr(other, line)?;
                            let sidx = self.alloc_frame_slot(lid);
                            let dp = self.alloc_reg(RegTy::MutPtr(lid));
                            self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                            let sz = self.mb.lb.layouts[lid as usize].size;
                            self.emit_ptr_off(Opcode::CopyBytes, dp, p, sz, line);
                            (sidx, lid)
                        }
                    };
                    let tmp_p = self.alloc_reg(RegTy::MutPtr(lid));
                    self.emit_ri(Opcode::FrameSlotPtr, 0, tmp_p, slot_idx, line);
                    let cp = self.ensure_const_ptr(tmp_p, lid, true, line);
                    let lr = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::RingBufLen, 0, lr, cp, 0, line);
                    (PipeContainerSrc::FrameSlot { slot_idx, lid }, lr)
                } else {
                    let ptr_reg = self.lower_expr_as_const_ptr(receiver)?;
                    let lr = self.alloc_reg(RegTy::U64);
                    self.emit_rrr(Opcode::RingBufLen, 0, lr, ptr_reg, 0, line);
                    (PipeContainerSrc::PtrReg(ptr_reg), lr)
                };
                let idx_reg = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, idx_reg, 0, line);
                let elem_lid = self.mb.lb.intern_ty(elem)?;
                Ok(BorrowedPipeState::RingBufRef {
                    src,
                    idx_reg,
                    len_reg,
                    elem_ty: (**elem).clone(),
                    elem_lid,
                })
            }
            (IterMethodOp::EnterHotList, IterPipeKind::HotListRef { elem }) => {
                let hv = self.lower_expr_val(receiver)?;
                let handle_reg = self.expect_reg(hv)?;
                let idx_reg = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, idx_reg, 0, line);
                let len_reg = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::HotLen, 0, len_reg, handle_reg, 0, line);
                let opt_elem_lid = self.mb.lb.intern_ty(&Ty::Option(elem.clone()))?;
                Ok(BorrowedPipeState::HotListRef {
                    handle_reg,
                    idx_reg,
                    len_reg,
                    elem_ty: (**elem).clone(),
                    opt_elem_lid,
                })
            }
            (IterMethodOp::EnterRange, IterPipeKind::Range { width, inclusive }) => {
                let ExprKind::Range { start, end, .. } = &receiver.kind else {
                    return Err("EnterRange expects Range".to_string());
                };
                let sv = self.lower_expr_val(start)?;
                let ev = self.lower_expr_val(end)?;
                let done_cond = if *inclusive { CmpCond::Gt } else { CmpCond::Ge };
                let done_reg = self.emit_int_cmp(*width, done_cond, sv, ev, line)?;
                let (cur_reg, end_reg) = if *width == IntWidth::I128 {
                    (self.expect_i128(sv)?, self.expect_i128(ev)?)
                } else {
                    (self.expect_reg(sv)?, self.expect_reg(ev)?)
                };
                Ok(BorrowedPipeState::Range {
                    cur_reg,
                    end_reg,
                    done_reg,
                    width: *width,
                    inclusive: *inclusive,
                })
            }
            (IterMethodOp::Take, IterPipeKind::Take { inner }) => {
                let inner_st = self.build_pipe_state_from_expr(receiver, inner, line)?;
                let nv = self.lower_expr_val(&args[0])?;
                let nr = self.expect_reg(nv)?;
                let rem_reg = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::Mov, 0, rem_reg, nr, 0, line);
                Ok(BorrowedPipeState::Take {
                    inner: Box::new(inner_st),
                    rem_reg,
                })
            }
            (IterMethodOp::Skip, IterPipeKind::Skip { inner }) => {
                let inner_st = self.build_pipe_state_from_expr(receiver, inner, line)?;
                let nv = self.lower_expr_val(&args[0])?;
                let nr = self.expect_reg(nv)?;
                let to_skip_reg = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::Mov, 0, to_skip_reg, nr, 0, line);
                let skipped_reg = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, skipped_reg, 0, line);
                Ok(BorrowedPipeState::Skip {
                    inner: Box::new(inner_st),
                    to_skip_reg,
                    skipped_reg,
                })
            }
            (IterMethodOp::StepBy, IterPipeKind::StepBy { inner }) => {
                let inner_st = self.build_pipe_state_from_expr(receiver, inner, line)?;
                let sv = self.lower_expr_val(&args[0])?;
                let zero = self.emit_int_const(IntWidth::U64, 0, line);
                let nz = self.emit_int_cmp(IntWidth::U64, CmpCond::Ne, sv, zero, line)?;
                self.emit_ri(
                    Opcode::AssertTrue,
                    0,
                    nz,
                    TrapKind::RequiresViolation as u32,
                    line,
                );
                let sr = self.expect_reg(sv)?;
                let step_reg = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::Mov, 0, step_reg, sr, 0, line);
                let started_reg = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, started_reg, 0, line);
                Ok(BorrowedPipeState::StepBy {
                    inner: Box::new(inner_st),
                    step_reg,
                    started_reg,
                })
            }
            (IterMethodOp::Filter(pred_fn), IterPipeKind::Filter { inner, .. }) => {
                let inner_st = self.build_pipe_state_from_expr(receiver, inner, line)?;
                Ok(BorrowedPipeState::Filter {
                    inner: Box::new(inner_st),
                    pred_fn: pred_fn.clone(),
                })
            }
            (IterMethodOp::Map(map_fn), IterPipeKind::Map { inner, out_ty, .. }) => {
                let inner_st = self.build_pipe_state_from_expr(receiver, inner, line)?;
                Ok(BorrowedPipeState::Map {
                    inner: Box::new(inner_st),
                    map_fn: map_fn.clone(),
                    out_ty: (**out_ty).clone(),
                })
            }
            (IterMethodOp::Chain, IterPipeKind::Chain { first, second, elem }) => {
                let f_st = self.build_pipe_state_from_expr(receiver, first, line)?;
                let s_st = self.build_pipe_state_from_expr(&args[0], second, line)?;
                let on_second_reg = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, on_second_reg, 0, line);
                Ok(BorrowedPipeState::Chain {
                    first: Box::new(f_st),
                    second: Box::new(s_st),
                    on_second_reg,
                    elem_ty: (**elem).clone(),
                })
            }
            _ => Err(format!("invalid borrowed pipe init: {op:?}")),
        }
    }

    /// 从纯寄存器管道拉取 1 个元素：若耗尽则跳转并将跳转 PC 记入 `done_patches`，否则返回元素 `MirVal`。
    fn emit_pipe_pull(
        &mut self,
        state: &BorrowedPipeState,
        done_patches: &mut Vec<usize>,
        line: u32,
    ) -> Result<MirVal, String> {
        match state {
            BorrowedPipeState::ArrayRef {
                src,
                idx_reg,
                len_reg,
                elem_ty,
                elem_lid,
            } => {
                let done_cmp = self.emit_int_cmp(
                    IntWidth::U64,
                    CmpCond::Ge,
                    MirVal::Reg(*idx_reg),
                    MirVal::Reg(*len_reg),
                    line,
                )?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, done_cmp, 0, line);
                done_patches.push(br);
                let ptr_reg = match src {
                    PipeContainerSrc::PtrReg(r) => *r,
                    PipeContainerSrc::FrameSlot { slot_idx, lid } => {
                        let mp = self.alloc_reg(RegTy::MutPtr(*lid));
                        self.emit_ri(Opcode::FrameSlotPtr, 0, mp, *slot_idx, line);
                        self.ensure_const_ptr(mp, *lid, true, line)
                    }
                };
                let ep = self.alloc_reg(RegTy::ConstPtr(*elem_lid));
                self.emit_rrr(Opcode::ElemConstPtr, 0, ep, ptr_reg, *idx_reg, line);
                let val = self.read_elem_from_const_ptr(ep, elem_ty, *elem_lid, line)?;
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                self.emit_int_add_in_place(IntWidth::U64, MirVal::Reg(*idx_reg), one, line)?;
                Ok(val)
            }
            BorrowedPipeState::SliceRef {
                slice_reg,
                idx_reg,
                len_reg,
                elem_ty,
                elem_lid,
            } => {
                let done_cmp = self.emit_int_cmp(
                    IntWidth::U64,
                    CmpCond::Ge,
                    MirVal::Reg(*idx_reg),
                    MirVal::Reg(*len_reg),
                    line,
                )?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, done_cmp, 0, line);
                done_patches.push(br);
                let ep = self.alloc_reg(RegTy::ConstPtr(*elem_lid));
                self.emit_rrr(Opcode::ElemConstPtr, 0, ep, *slice_reg, *idx_reg, line);
                let val = self.read_elem_from_const_ptr(ep, elem_ty, *elem_lid, line)?;
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                self.emit_int_add_in_place(IntWidth::U64, MirVal::Reg(*idx_reg), one, line)?;
                Ok(val)
            }
            BorrowedPipeState::RingBufRef {
                src,
                idx_reg,
                len_reg,
                elem_ty,
                elem_lid,
            } => {
                let done_cmp = self.emit_int_cmp(
                    IntWidth::U64,
                    CmpCond::Ge,
                    MirVal::Reg(*idx_reg),
                    MirVal::Reg(*len_reg),
                    line,
                )?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, done_cmp, 0, line);
                done_patches.push(br);
                let ptr_reg = match src {
                    PipeContainerSrc::PtrReg(r) => *r,
                    PipeContainerSrc::FrameSlot { slot_idx, lid } => {
                        let mp = self.alloc_reg(RegTy::MutPtr(*lid));
                        self.emit_ri(Opcode::FrameSlotPtr, 0, mp, *slot_idx, line);
                        self.ensure_const_ptr(mp, *lid, true, line)
                    }
                };
                let ep = self.alloc_reg(RegTy::ConstPtr(*elem_lid));
                self.emit_rrr(Opcode::RingBufElemConstPtr, 0, ep, ptr_reg, *idx_reg, line);
                let val = self.read_elem_from_const_ptr(ep, elem_ty, *elem_lid, line)?;
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                self.emit_int_add_in_place(IntWidth::U64, MirVal::Reg(*idx_reg), one, line)?;
                Ok(val)
            }
            BorrowedPipeState::HotListRef {
                handle_reg,
                idx_reg,
                len_reg,
                elem_ty,
                opt_elem_lid,
            } => {
                let done_cmp = self.emit_int_cmp(
                    IntWidth::U64,
                    CmpCond::Ge,
                    MirVal::Reg(*idx_reg),
                    MirVal::Reg(*len_reg),
                    line,
                )?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, done_cmp, 0, line);
                done_patches.push(br);
                let sidx = self.alloc_frame_slot(*opt_elem_lid);
                let opt_p = self.alloc_reg(RegTy::MutPtr(*opt_elem_lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, opt_p, sidx, line);
                self.emit_rrr(
                    Opcode::HotListOp,
                    crate::jbc::HotListOp::Get as u8,
                    opt_p,
                    *handle_reg,
                    *idx_reg,
                    line,
                );
                let is_some = self.emit_opt_is_some(
                    MirVal::Ptr {
                        reg: opt_p,
                        lid: *opt_elem_lid,
                        is_mut: true,
                    },
                    line,
                )?;
                let br_none = self.cur_pc();
                self.emit_br(Opcode::BrIfFalse, 0, is_some, 0, line);
                done_patches.push(br_none);
                let val = self.extract_option_some_val(
                    MirVal::Ptr {
                        reg: opt_p,
                        lid: *opt_elem_lid,
                        is_mut: true,
                    },
                    elem_ty,
                    line,
                )?;
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                self.emit_int_add_in_place(IntWidth::U64, MirVal::Reg(*idx_reg), one, line)?;
                Ok(val)
            }
            BorrowedPipeState::Range {
                cur_reg,
                end_reg,
                done_reg,
                width,
                inclusive,
            } => {
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, *done_reg, 0, line);
                done_patches.push(br);
                let (cur_mv, end_mv, out_mv) = if *width == IntWidth::I128 {
                    let out = self.alloc_i128_pair();
                    self.emit_rrr(Opcode::MovI128, 0, out, *cur_reg, 0, line);
                    (MirVal::I128(*cur_reg), MirVal::I128(*end_reg), MirVal::I128(out))
                } else {
                    let out = self.alloc_reg(RegTy::from_int_width(*width));
                    self.emit_rrr(Opcode::Mov, 0, out, *cur_reg, 0, line);
                    (MirVal::Reg(*cur_reg), MirVal::Reg(*end_reg), MirVal::Reg(out))
                };
                let one = self.emit_int_const(*width, 1, line);
                if *inclusive {
                    let at_end = self.emit_int_cmp(*width, CmpCond::Eq, cur_mv, end_mv, line)?;
                    let step_br = self.cur_pc();
                    self.emit_br(Opcode::BrIfFalse, 0, at_end, 0, line);
                    self.emit_ri(Opcode::ConstBool, 0, *done_reg, 1, line);
                    let after_jmp = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                    let step_pc = self.cur_pc();
                    self.patch_br(step_br, step_pc);
                    self.emit_int_add_in_place(*width, cur_mv, one, line)?;
                    let after_pc = self.cur_pc();
                    self.patch_jmp(after_jmp, after_pc);
                } else {
                    self.emit_int_add_in_place(*width, cur_mv, one, line)?;
                    let ge_end = self.emit_int_cmp(*width, CmpCond::Ge, cur_mv, end_mv, line)?;
                    let skip_br = self.cur_pc();
                    self.emit_br(Opcode::BrIfFalse, 0, ge_end, 0, line);
                    self.emit_ri(Opcode::ConstBool, 0, *done_reg, 1, line);
                    let after_pc = self.cur_pc();
                    self.patch_br(skip_br, after_pc);
                }
                Ok(out_mv)
            }
            BorrowedPipeState::OwnedSlot {
                slot_idx,
                iter_lid,
                next_fn_key,
                item_ty,
            } => {
                let opt_val = self.call_next_into_slot(
                    next_fn_key,
                    MirVal::Slot {
                        slot_idx: *slot_idx,
                        lid: *iter_lid,
                    },
                    line,
                )?;
                let is_some = self.emit_opt_is_some(opt_val, line)?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfFalse, 0, is_some, 0, line);
                done_patches.push(br);
                self.extract_option_some_val(opt_val, item_ty, line)
            }
            BorrowedPipeState::Take { inner, rem_reg } => {
                let zero = self.emit_int_const(IntWidth::U64, 0, line);
                let is_z = self.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(*rem_reg), zero, line)?;
                let br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, is_z, 0, line);
                done_patches.push(br);
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                let one_r = self.expect_reg(one)?;
                self.emit_rrr(Opcode::SubU64, 0, *rem_reg, *rem_reg, one_r, line);
                self.emit_pipe_pull(inner, done_patches, line)
            }
            BorrowedPipeState::Skip {
                inner,
                to_skip_reg,
                skipped_reg,
            } => {
                let already_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, *skipped_reg, 0, line);
                self.emit_ri(Opcode::ConstBool, 0, *skipped_reg, 1, line);
                let zero = self.emit_int_const(IntWidth::U64, 0, line);
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                let one_r = self.expect_reg(one)?;
                let head = self.cur_pc();
                let is_z = self.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(*to_skip_reg), zero, line)?;
                let exit_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, is_z, 0, line);
                let _ = self.emit_pipe_pull(inner, done_patches, line)?;
                self.emit_rrr(Opcode::SubU64, 0, *to_skip_reg, *to_skip_reg, one_r, line);
                let back = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back, head);
                let pull_pc = self.cur_pc();
                self.patch_br(already_br, pull_pc);
                self.patch_br(exit_br, pull_pc);
                self.emit_pipe_pull(inner, done_patches, line)
            }
            BorrowedPipeState::StepBy {
                inner,
                step_reg,
                started_reg,
            } => {
                let started_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, *started_reg, 0, line);
                self.emit_ri(Opcode::ConstBool, 0, *started_reg, 1, line);
                let first_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                let started_pc = self.cur_pc();
                self.patch_br(started_br, started_pc);
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                let one_r = self.expect_reg(one)?;
                let rem = self.alloc_reg(RegTy::U64);
                self.emit_rrr(Opcode::SubU64, 0, rem, *step_reg, one_r, line);
                let zero = self.emit_int_const(IntWidth::U64, 0, line);
                let head = self.cur_pc();
                let is_z = self.emit_int_cmp(IntWidth::U64, CmpCond::Eq, MirVal::Reg(rem), zero, line)?;
                let exit_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, is_z, 0, line);
                let _ = self.emit_pipe_pull(inner, done_patches, line)?;
                self.emit_rrr(Opcode::SubU64, 0, rem, rem, one_r, line);
                let back = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back, head);
                let pull_pc = self.cur_pc();
                self.patch_jmp(first_jmp, pull_pc);
                self.patch_br(exit_br, pull_pc);
                self.emit_pipe_pull(inner, done_patches, line)
            }
            BorrowedPipeState::Filter { inner, pred_fn } => {
                let head = self.cur_pc();
                let item = self.emit_pipe_pull(inner, done_patches, line)?;
                let res = self.call_pure_fn_with_vals(pred_fn, &[item], line)?;
                let pr = self.expect_reg(res)?;
                let retry_br = self.cur_pc();
                self.emit_br(Opcode::BrIfFalse, 0, pr, 0, line);
                self.patch_br(retry_br, head);
                Ok(item)
            }
            BorrowedPipeState::Map { inner, map_fn, .. } => {
                let item = self.emit_pipe_pull(inner, done_patches, line)?;
                self.call_pure_fn_with_vals(map_fn, &[item], line)
            }
            BorrowedPipeState::Chain {
                first,
                second,
                on_second_reg,
                elem_ty,
            } => {
                let out_carrier = self.alloc_iter_carrier(elem_ty, line)?;
                let go_sec_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, *on_second_reg, 0, line);

                let mut first_done = Vec::new();
                let v1 = self.emit_pipe_pull(first, &mut first_done, line)?;
                self.write_iter_carrier(&out_carrier, elem_ty, v1, line)?;
                let merge_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);

                let switch_pc = self.cur_pc();
                for fd in first_done {
                    self.patch_br(fd, switch_pc);
                }
                self.emit_ri(Opcode::ConstBool, 0, *on_second_reg, 1, line);

                let sec_pc = self.cur_pc();
                self.patch_br(go_sec_br, sec_pc);
                let v2 = self.emit_pipe_pull(second, done_patches, line)?;
                self.write_iter_carrier(&out_carrier, elem_ty, v2, line)?;

                let merge_pc = self.cur_pc();
                self.patch_jmp(merge_jmp, merge_pc);
                Ok(out_carrier)
            }
        }
    }

    fn alloc_iter_carrier(&mut self, ty: &Ty, _line: u32) -> Result<MirVal, String> {
        match self.mb.val_kind_of(ty)? {
            ValKind::Unit => Ok(MirVal::Unit),
            ValKind::Scalar(rt) => Ok(MirVal::Reg(self.alloc_reg(rt))),
            ValKind::I128 => Ok(MirVal::I128(self.alloc_i128_pair())),
            ValKind::Agg(lid) => {
                let sidx = self.alloc_frame_slot(lid);
                Ok(MirVal::Slot { slot_idx: sidx, lid })
            }
        }
    }

    fn write_iter_carrier(
        &mut self,
        carrier: &MirVal,
        ty: &Ty,
        val: MirVal,
        line: u32,
    ) -> Result<(), String> {
        match carrier {
            MirVal::Unit => Ok(()),
            MirVal::Reg(dr) => {
                let sr = self.expect_reg(val)?;
                if sr != *dr {
                    self.emit_rrr(Opcode::Mov, 0, *dr, sr, 0, line);
                }
                Ok(())
            }
            MirVal::I128(dr) => {
                let sr = self.expect_i128(val)?;
                if sr != *dr {
                    self.emit_rrr(Opcode::MovI128, 0, *dr, sr, 0, line);
                }
                Ok(())
            }
            MirVal::Slot { slot_idx, lid } => {
                let _ = ty;
                let dp = self.alloc_reg(RegTy::MutPtr(*lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, *slot_idx, line);
                self.copy_val_to_mem(dp, *lid, val, line)
            }
            MirVal::Ptr { reg, lid, .. } => self.copy_val_to_mem(*reg, *lid, val, line),
        }
    }

    fn read_elem_from_const_ptr(
        &mut self,
        ep: u16,
        elem_ty: &Ty,
        elem_lid: LayoutId,
        line: u32,
    ) -> Result<MirVal, String> {
        match self.mb.val_kind_of(elem_ty)? {
            ValKind::Unit => Ok(MirVal::Unit),
            ValKind::Scalar(_) => Ok(MirVal::Reg(self.load_leaf_from_ptr(ep, elem_lid, line)?)),
            ValKind::I128 => Ok(MirVal::I128(self.load_leaf_from_ptr(ep, elem_lid, line)?)),
            ValKind::Agg(lid) => {
                let sidx = self.alloc_frame_slot(lid);
                let dp = self.alloc_reg(RegTy::MutPtr(lid));
                self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                let sz = self.mb.lb.layouts[lid as usize].size;
                self.emit_ptr_off(Opcode::CopyBytes, dp, ep, sz, line);
                Ok(MirVal::Slot { slot_idx: sidx, lid })
            }
        }
    }

    /// 降级 8 类终端消费者（`.next()`/`.count()`/`.sum()`/`.any()`/`.all()`/`.find()`/`.fold()`）。
    #[allow(clippy::too_many_arguments)]
    fn lower_iter_consumer(
        &mut self,
        op: &IterMethodOp,
        pipe: &IterPipeKind,
        receiver: &Expr,
        args: &[Expr],
        expr_ty: &Ty,
        dst_slot: Option<SlotTarget>,
        line: u32,
    ) -> Result<MirVal, String> {
        // 特判：拥有型具名左值直接调 `.next()`（就地修改原槽状态！）
        if matches!(op, IterMethodOp::Next) && !pipe.is_borrowed() {
            let next_key = resolve_owned_iter_next_fn_key(self.mb.info, pipe)?;
            let target_ty = pipe.as_owned_field_ty();
            return self.lower_impl_method_call(
                &next_key,
                ReceiverKind::MutSelf,
                &target_ty,
                Some(receiver),
                &[],
                dst_slot,
                line,
            );
        }

        let state = self.build_pipe_state_from_expr(receiver, pipe, line)?;
        let item_ty = state.item_ty();
        let mut done_patches: Vec<usize> = Vec::new();

        match op {
            IterMethodOp::Next => {
                if let ValKind::Scalar(RegTy::OptSlice(elid)) = self.mb.val_kind_of(expr_ty)? {
                    let out_r = self.alloc_reg(RegTy::OptSlice(elid));
                    let item = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                    let sr = self.expect_reg(item)?;
                    self.emit_rrr(Opcode::OptSliceSome, 0, out_r, sr, 0, line);
                    let end_jmp = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                    let none_pc = self.cur_pc();
                    for p in done_patches {
                        self.patch_br(p, none_pc);
                    }
                    self.emit_ri(Opcode::OptSliceNone, 0, out_r, 0, line);
                    let end_pc = self.cur_pc();
                    self.patch_jmp(end_jmp, end_pc);
                    return Ok(MirVal::Reg(out_r));
                }
                let opt_lid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, opt_lid, line);
                let item_lid = self.mb.lb.intern_ty(&item_ty)?;
                let item = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                self.emit_ri(Opcode::InitVariant, 0, dp, 1, line);
                self.store_val_into_variant_field(dp, 1, 0, item_lid, item, line)?;
                let end_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                let none_pc = self.cur_pc();
                for p in done_patches {
                    self.patch_br(p, none_pc);
                }
                self.emit_ri(Opcode::InitVariant, 0, dp, 0, line);
                let end_pc = self.cur_pc();
                self.patch_jmp(end_jmp, end_pc);
                Ok(out_val)
            }
            IterMethodOp::Count => {
                let acc = self.alloc_reg(RegTy::U64);
                self.emit_ri(Opcode::ConstU32Zero, 0, acc, 0, line);
                let one = self.emit_int_const(IntWidth::U64, 1, line);
                let head = self.cur_pc();
                let _ = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                self.emit_int_add_in_place(IntWidth::U64, MirVal::Reg(acc), one, line)?;
                let back = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back, head);
                let exit_pc = self.cur_pc();
                for p in done_patches {
                    self.patch_br(p, exit_pc);
                }
                Ok(MirVal::Reg(acc))
            }
            IterMethodOp::Sum => {
                let base_ty = expr_ty.strip_refinement();
                let (w, is_fixed_like) = match &base_ty {
                    Ty::Int { width, .. } => (*width, false),
                    Ty::Fixed { .. } | Ty::Bps { .. } => (IntWidth::I64, true),
                    other => return Err(format!("Iterator::sum unsupported type {other}")),
                };
                let acc = self.emit_int_const(w, 0, line);
                let head = self.cur_pc();
                let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                if is_fixed_like {
                    let ar = self.expect_reg(acc)?;
                    let vr = self.expect_reg(v)?;
                    self.emit_rrr(Opcode::AddI64, 1, ar, ar, vr, line);
                } else {
                    self.emit_int_add_in_place(w, acc, v, line)?;
                }
                let back = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back, head);
                let exit_pc = self.cur_pc();
                for p in done_patches {
                    self.patch_br(p, exit_pc);
                }
                Ok(acc)
            }
            IterMethodOp::Any(pred_fn) => {
                let res = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, res, 0, line);
                let head = self.cur_pc();
                let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                let p = self.call_pure_fn_with_vals(pred_fn, &[v], line)?;
                let pr = self.expect_reg(p)?;
                let cont_br = self.cur_pc();
                self.emit_br(Opcode::BrIfFalse, 0, pr, 0, line);
                self.emit_ri(Opcode::ConstBool, 0, res, 1, line);
                let found_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_br(cont_br, head);
                let exit_pc = self.cur_pc();
                self.patch_jmp(found_jmp, exit_pc);
                for dp in done_patches {
                    self.patch_br(dp, exit_pc);
                }
                Ok(MirVal::Reg(res))
            }
            IterMethodOp::All(pred_fn) => {
                let res = self.alloc_reg(RegTy::Bool);
                self.emit_ri(Opcode::ConstBool, 0, res, 1, line);
                let head = self.cur_pc();
                let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                let p = self.call_pure_fn_with_vals(pred_fn, &[v], line)?;
                let pr = self.expect_reg(p)?;
                let cont_br = self.cur_pc();
                self.emit_br(Opcode::BrIfTrue, 0, pr, 0, line);
                self.emit_ri(Opcode::ConstBool, 0, res, 0, line);
                let fail_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_br(cont_br, head);
                let exit_pc = self.cur_pc();
                self.patch_jmp(fail_jmp, exit_pc);
                for dp in done_patches {
                    self.patch_br(dp, exit_pc);
                }
                Ok(MirVal::Reg(res))
            }
            IterMethodOp::Find(pred_fn) => {
                if let ValKind::Scalar(RegTy::OptSlice(elid)) = self.mb.val_kind_of(expr_ty)? {
                    let out_r = self.alloc_reg(RegTy::OptSlice(elid));
                    self.emit_ri(Opcode::OptSliceNone, 0, out_r, 0, line);
                    let head = self.cur_pc();
                    let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                    let p = self.call_pure_fn_with_vals(pred_fn, &[v], line)?;
                    let pr = self.expect_reg(p)?;
                    let cont_br = self.cur_pc();
                    self.emit_br(Opcode::BrIfFalse, 0, pr, 0, line);
                    let sr = self.expect_reg(v)?;
                    self.emit_rrr(Opcode::OptSliceSome, 0, out_r, sr, 0, line);
                    let found_jmp = self.cur_pc();
                    self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                    self.patch_br(cont_br, head);
                    let exit_pc = self.cur_pc();
                    self.patch_jmp(found_jmp, exit_pc);
                    for dp_pc in done_patches {
                        self.patch_br(dp_pc, exit_pc);
                    }
                    return Ok(MirVal::Reg(out_r));
                }
                let opt_lid = self.mb.lb.intern_ty(expr_ty)?;
                let (dp, out_val) = self.resolve_target_ptr(dst_slot, opt_lid, line);
                let item_lid = self.mb.lb.intern_ty(&item_ty)?;
                self.emit_ri(Opcode::InitVariant, 0, dp, 0, line);
                let head = self.cur_pc();
                let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                let p = self.call_pure_fn_with_vals(pred_fn, &[v], line)?;
                let pr = self.expect_reg(p)?;
                let cont_br = self.cur_pc();
                self.emit_br(Opcode::BrIfFalse, 0, pr, 0, line);
                self.emit_ri(Opcode::InitVariant, 0, dp, 1, line);
                self.store_val_into_variant_field(dp, 1, 0, item_lid, v, line)?;
                let found_jmp = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_br(cont_br, head);
                let exit_pc = self.cur_pc();
                self.patch_jmp(found_jmp, exit_pc);
                for dp_pc in done_patches {
                    self.patch_br(dp_pc, exit_pc);
                }
                Ok(out_val)
            }
            IterMethodOp::Fold(fold_fn) => {
                let init_v = self.lower_expr_val(&args[0])?;
                if self.terminated {
                    return Ok(MirVal::Unit);
                }
                let acc = self.alloc_iter_carrier(expr_ty, line)?;
                self.write_iter_carrier(&acc, expr_ty, init_v, line)?;
                let head = self.cur_pc();
                let v = self.emit_pipe_pull(&state, &mut done_patches, line)?;
                let next_acc = self.call_pure_fn_with_vals(fold_fn, &[acc, v], line)?;
                self.write_iter_carrier(&acc, expr_ty, next_acc, line)?;
                let back = self.cur_pc();
                self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
                self.patch_jmp(back, head);
                let exit_pc = self.cur_pc();
                for dp_pc in done_patches {
                    self.patch_br(dp_pc, exit_pc);
                }
                if let Some(target) = dst_slot {
                    if let ValKind::Agg(lid) = self.mb.val_kind_of(expr_ty)? {
                        let (dp, out_val) = self.resolve_target_ptr(Some(target), lid, line);
                        self.copy_val_to_mem(dp, lid, acc, line)?;
                        return Ok(out_val);
                    }
                }
                Ok(acc)
            }
            _ => unreachable!(),
        }
    }

    /// 降级内建 `format("<tpl>", args...)`（`ConstStr` + `LayoutDebug(aux=1)` / 自定义 `Debug::debug_str` + `StrConcat`）。
    pub(crate) fn lower_format_expr(
        &mut self,
        expr_id: usize,
        args: &[Expr],
        line: u32,
    ) -> Result<MirVal, String> {
        let plan = self
            .mb
            .info
            .format_plans
            .get(&expr_id)
            .cloned()
            .ok_or_else(|| format!("missing FormatPlan for expr #{expr_id}"))?;
        let val_args = &args[1..];
        let mut pieces: Vec<u16> = Vec::new();
        for (i, lit) in plan.literals.iter().enumerate() {
            if !lit.is_empty() {
                let sid = self.mb.intern_str(lit);
                let r = self.alloc_reg(RegTy::Str);
                self.emit_ri(Opcode::ConstStr, 0, r, sid, line);
                pieces.push(r);
            }
            if let Some(mode) = plan.args.get(i) {
                let arg = &val_args[i];
                let sr = match mode {
                    FormatArgMode::LayoutDisplay(ty) => {
                        let av = self.lower_expr_val(arg)?;
                        if self.terminated {
                            return Ok(MirVal::Unit);
                        }
                        let lid = self.mb.lb.intern_ty(ty)?;
                        let src_r = self.prepare_derive_src_reg(av, ty, lid, line)?;
                        let dst = self.alloc_reg(RegTy::Str);
                        // aux = 1：Display 模式（顶层 Str / FixedStr 去引号直出）
                        self.emit_rrr(Opcode::LayoutDebug, 1, dst, src_r, lid as u16, line);
                        dst
                    }
                    FormatArgMode::CustomDebugCall { fn_key, target_ty } => {
                        let out = self.lower_impl_method_call(
                            fn_key,
                            ReceiverKind::RefSelf,
                            target_ty,
                            Some(arg),
                            &[],
                            None,
                            line,
                        )?;
                        if self.terminated {
                            return Ok(MirVal::Unit);
                        }
                        self.expect_reg(out)?
                    }
                };
                pieces.push(sr);
            }
        }
        if pieces.is_empty() {
            let sid = self.mb.intern_str("");
            let r = self.alloc_reg(RegTy::Str);
            self.emit_ri(Opcode::ConstStr, 0, r, sid, line);
            return Ok(MirVal::Reg(r));
        }
        let mut acc = pieces[0];
        for &p in &pieces[1..] {
            let nxt = self.alloc_reg(RegTy::Str);
            self.emit_rrr(Opcode::StrConcat, 0, nxt, acc, p, line);
            acc = nxt;
        }
        Ok(MirVal::Reg(acc))
    }

    /// 降级 `for x in iter { body }`（覆盖借用型管道视图、拥有型一等值迭代器与用户 `impl Iterator` 结构体）。
    pub(crate) fn lower_for_iter_pipe(
        &mut self,
        var: Option<&str>,
        iter: &Expr,
        pipe: &IterPipeKind,
        body: &Block,
        line: u32,
    ) -> Result<(), String> {
        let state = self.build_pipe_state_from_expr(iter, pipe, line)?;
        let mut done_patches: Vec<usize> = Vec::new();

        let head_pc = self.cur_pc();
        let elem_val = self.emit_pipe_pull(&state, &mut done_patches, line)?;

        self.loop_stack.push(LoopCtx {
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            entry_handler_depth: self.active_handler_effects.len(),
        });
        self.push_scope();
        if let Some(vn) = var {
            let lv = match elem_val {
                MirVal::Unit => LocalVar::Unit,
                MirVal::Reg(r) => LocalVar::Reg(r),
                MirVal::I128(r) => LocalVar::I128(r),
                MirVal::Slot { slot_idx, lid } => LocalVar::Slot { slot_idx, lid },
                MirVal::Ptr { reg, lid, is_mut } => {
                    if is_mut {
                        let sidx = self.alloc_frame_slot(lid);
                        let dp = self.alloc_reg(RegTy::MutPtr(lid));
                        self.emit_ri(Opcode::FrameSlotPtr, 0, dp, sidx, line);
                        let sz = self.mb.lb.layouts[lid as usize].size;
                        self.emit_ptr_off(Opcode::CopyBytes, dp, reg, sz, line);
                        LocalVar::Slot { slot_idx: sidx, lid }
                    } else {
                        LocalVar::ConstPtr { reg, lid }
                    }
                }
            };
            self.define_var(vn, lv);
        }

        for s in &body.stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(s)?;
        }
        self.pop_scope();
        let lctx = self.loop_stack.pop().unwrap();

        let latch_pc = self.cur_pc();
        let has_continues = !lctx.continue_patches.is_empty();
        for cp in lctx.continue_patches {
            self.patch_jmp(cp, latch_pc);
        }
        if !self.terminated || has_continues {
            self.terminated = false;
            let back = self.cur_pc();
            self.emit_ri(Opcode::Jmp, 0, 0, 0, line);
            self.patch_jmp(back, head_pc);
        }

        let exit_pc = self.cur_pc();
        for dp_pc in done_patches {
            self.patch_br(dp_pc, exit_pc);
        }
        for bp in lctx.break_patches {
            self.patch_jmp(bp, exit_pc);
        }
        self.terminated = false;
        Ok(())
    }
}
