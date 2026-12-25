#![deny(unsafe_op_in_unsafe_fn)]

//! 简律 (`jian-jit`) 独立 Cranelift Tier-1 JIT 冒烟编译后端。
//!
//! 隔离边界：全 Workspace 仅允许本 Crate 引入 `cranelift-*` 依赖与经逐块 `// SAFETY:` 审计的最小 `unsafe` 代码，
//! 与 `jian-vm` 共享统一的 `#[repr(C)]` `JitVmCtx` 及 `jian_vm::abi::decode_ptr_raw` 内存契约。

use jian_vm::jbc::{JbcModule, Opcode, RegTy};

/// Tier-0 / Tier-1 共享的 `#[repr(C)]` 虚拟机执行上下文。
#[repr(C)]
pub struct JitVmCtx {
    pub cold_ptr: *const u8,
    pub cold_len: usize,
    pub stack_ptr: *const u8,
    pub stack_len: usize,
    pub fuel_remaining: u64,
    pub fuel_limit: u64,
    pub check_fuel: u8,
    pub _pad: [u8; 3],
    pub trap_code: u32,
    pub trap_pc: u32,
    pub _pad2: u32,
    pub trap_aux0: u64,
    pub trap_aux1: u64,
}

/// 判定已校验 `.jbc` 模块中的目标函数是否落入 Step 2B 35 指令标量/只读平展冒烟 JIT 子集。
pub fn is_smoke_jit_eligible(module: &JbcModule, fn_id: usize) -> bool {
    let Some(f) = module.functions.get(fn_id) else {
        return false;
    };
    if f.has_sret || f.frame_mem_bytes != 0 || f.reg_types.len() > 256 {
        return false;
    }
    if !matches!(f.ret_reg_ty, RegTy::Void | RegTy::Bool | RegTy::I64 | RegTy::U64) {
        return false;
    }
    let pslots = f.param_reg_slots as usize;
    if f.reg_types.len() < pslots {
        return false;
    }
    for &rt in &f.reg_types[..pslots] {
        if !matches!(
            rt,
            RegTy::Bool | RegTy::I64 | RegTy::U64 | RegTy::StateView(_)
        ) {
            return false;
        }
    }
    for &ins in &f.code {
        let Some(op) = Opcode::from_u8((ins >> 56) as u8) else {
            return false;
        };
        let ok = matches!(
            op,
            Opcode::Nop
                | Opcode::Mov
                | Opcode::ConstBool
                | Opcode::ConstI32Sign
                | Opcode::ConstU32Zero
                | Opcode::Const64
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
                | Opcode::NotBool
                | Opcode::CmpBool
                | Opcode::CmpI64
                | Opcode::CmpU64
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
                | Opcode::LoadBoolOff
                | Opcode::LoadI64Off
                | Opcode::LoadU64Off
                | Opcode::Ret
                | Opcode::RetVoid
                | Opcode::Trap
                | Opcode::AssertTrue
        );
        if !ok {
            return false;
        }
    }
    true
}
