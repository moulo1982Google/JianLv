#![deny(unsafe_op_in_unsafe_fn)]

//! 简律 (`jian-jit`) 隔离式 Cranelift Tier-1 JIT 与 `--aot` 原生后端（Step 3A）。
//!
//! 安全与依赖隔离边界：
//! - 全 Workspace 仅允许本 Crate 引入 `cranelift-*` 依赖与经逐块 `// SAFETY:` 审计的最小 `unsafe` 边界；
//! - 仅接受经 6 阶段强制字节码校验签发的 `&VerifiedModule`；
//! - 向后完整保留 Step 2B `JitSmokeEngine` 兼容门面，确保既有 `step2b_jit_smoke` 套件零回归。

pub mod abi_ctx;
pub mod aot;
pub mod aot_format;
pub mod aot_mem;
pub mod aot_obj;
pub mod bg_compile;
pub mod engine;
pub mod lower;
pub mod rt_helpers;
pub mod sourcemap;

pub use abi_ctx::{
    is_jit_eligible, jit_code_to_vm_trap, trap_kind_to_jit_code, vm_trap_to_jit_code, JitRtTable,
    JitVmCtx, EXEC_OK, EXEC_SUSPEND_AWAIT, MAX_JIT_CALL_ARGS, MAX_JIT_CODE_INSNS, MAX_JIT_REGS,
    TRAP_COLD_SCHEMA_MISMATCH, TRAP_CORO_POOL_EXHAUSTED, TRAP_DIV_BY_ZERO, TRAP_ENSURES_VIOLATION,
    TRAP_FIXED_OVERFLOW, TRAP_HOST_ERROR, TRAP_HOT_HEAP_OOM, TRAP_INDEX_OUT_OF_BOUNDS,
    TRAP_INT_OVERFLOW, TRAP_OUT_OF_FUEL, TRAP_REFINEMENT_VIOLATION, TRAP_REQUIRES_VIOLATION,
    TRAP_STACK_OVERFLOW, TRAP_UNREACHABLE,
};
pub use aot::{build_aot_isa_for_triple, AotCompiler, AotEngine};
pub use aot_format::{
    decode_aot_artifact, encode_aot_artifact, AotArtifact, AotTargetArch, AotTargetOs,
    CompiledFnRecord, JIAN_AOT_ABI_VERSION, JIAN_AOT_MAGIC,
};
pub use bg_compile::BgCompileHandle;
pub use engine::CraneliftJitEngine;

use jian_vm::abi::{encode_ptr, REGION_COLD, REGION_STACK};
use jian_vm::jbc::{fn_flags, JbcModule, Opcode, RegTy};
use jian_vm::jbc_verify::VerifiedModule;
use jian_vm::jit_hook::Tier1Engine;
use jian_vm::layout::{LayoutId, TypeLayout};
use jian_vm::vm::{
    marshal_cold_host_val_for_layouts, HostVal, TrapFrame, VmArg, VmTrap, VmTrapError,
    MAX_VM_ARENA_BYTES,
};
use std::collections::HashMap;

/// JIT / AOT 编译与加载错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitCompileError {
    Ineligible(String),
    Backend(String),
    AotInvalid(String),
}

impl std::fmt::Display for JitCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ineligible(s) => write!(f, "ineligible for JIT: {s}"),
            Self::Backend(s) => write!(f, "Cranelift JIT/AOT backend error: {s}"),
            Self::AotInvalid(s) => write!(f, "invalid AOT artifact: {s}"),
        }
    }
}

impl std::error::Error for JitCompileError {}

/// Step 2B 兼容：保留 `TRAP_NONE` 别名指向 `EXEC_OK`。
pub const TRAP_NONE: u32 = EXEC_OK;

/// Step 2B 兼容：判定目标函数是否落入 Step 2B 35 指令标量/只读平展冒烟子集。
pub fn is_smoke_jit_eligible(module: &JbcModule, fn_id: usize) -> bool {
    let Some(f) = module.functions.get(fn_id) else {
        return false;
    };
    if (f.fn_flags & fn_flags::IS_ASYNC) != 0 {
        return false;
    }
    if f.has_sret || f.frame_mem_bytes != 0 || f.reg_types.len() > 256 || f.code.is_empty() {
        return false;
    }
    if !matches!(
        f.ret_reg_ty,
        RegTy::Void | RegTy::Bool | RegTy::I64 | RegTy::U64
    ) {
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

struct SmokeFnMeta {
    fn_id: usize,
    fn_name: String,
    file: String,
    param_tys: Vec<RegTy>,
    ret_ty: RegTy,
    line_table: Vec<(u32, u32)>,
}

impl SmokeFnMeta {
    fn lookup_line(&self, pc: usize) -> u32 {
        if self.line_table.is_empty() {
            return 0;
        }
        let pc_u32 = pc as u32;
        match self.line_table.binary_search_by_key(&pc_u32, |&(p, _)| p) {
            Ok(i) => self.line_table[i].1,
            Err(0) => self.line_table[0].1,
            Err(i) => self.line_table[i - 1].1,
        }
    }
}

/// Step 2B 向后兼容门面：底层复用全量 `CraneliftJitEngine`，保持原有 `execute` / `execute_raw` 全部行为不变。
pub struct JitSmokeEngine {
    engine: CraneliftJitEngine,
    smoke_meta: HashMap<usize, SmokeFnMeta>,
    name_to_fn_id: HashMap<String, usize>,
    cold_schema_by_layout: HashMap<LayoutId, (String, [u8; 32])>,
    layouts: Vec<TypeLayout>,
}

impl JitSmokeEngine {
    /// 编译已校验 `.jbc` 模块中全部满足 Step 2B 35 指令冒烟子集的函数。
    pub fn compile_module(verified: &VerifiedModule) -> Result<Self, JitCompileError> {
        let m = verified.module();
        let engine = CraneliftJitEngine::new_lazy(verified)?;
        let mut smoke_meta = HashMap::new();
        let mut name_to_fn_id = HashMap::new();

        for (fn_id, f) in m.functions.iter().enumerate() {
            if !is_smoke_jit_eligible(m, fn_id) {
                continue;
            }
            let ok = engine
                .ensure_compiled(verified, fn_id)
                .map_err(JitCompileError::Backend)?;
            if !ok {
                continue;
            }
            let pslots = f.param_reg_slots as usize;
            name_to_fn_id.insert(f.name.clone(), fn_id);
            smoke_meta.insert(
                fn_id,
                SmokeFnMeta {
                    fn_id,
                    fn_name: f.name.clone(),
                    file: f.file.clone(),
                    param_tys: f.reg_types[..pslots].to_vec(),
                    ret_ty: f.ret_reg_ty,
                    line_table: f.line_table.clone(),
                },
            );
        }

        let mut cold_schema_by_layout = HashMap::new();
        for cs in &m.cold_schemas {
            cold_schema_by_layout.insert(cs.layout_id, (cs.canonical_name.clone(), cs.schema_hash));
        }

        Ok(Self {
            engine,
            smoke_meta,
            name_to_fn_id,
            cold_schema_by_layout,
            layouts: m.layouts.clone(),
        })
    }

    pub fn has_compiled_fn(&self, fn_id: usize) -> bool {
        self.smoke_meta.contains_key(&fn_id)
    }

    pub fn compiled_fn_id_by_name(&self, name: &str) -> Option<usize> {
        self.name_to_fn_id.get(name).copied()
    }

    pub fn compiled_count(&self) -> usize {
        self.smoke_meta.len()
    }

    pub fn execute_by_name(
        &self,
        fn_name: &str,
        args: &[VmArg<'_>],
        cold_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> Result<HostVal, VmTrapError> {
        let fn_id = self.compiled_fn_id_by_name(fn_name).ok_or_else(|| VmTrapError {
            trap: VmTrap::HostError(format!("JIT function '{fn_name}' not compiled")),
            backtrace: Vec::new(),
            index_oob: None,
            fuel_limit: None,
        })?;
        self.execute(fn_id, args, cold_mem, fuel_limit)
    }

    pub fn execute(
        &self,
        fn_id: usize,
        args: &[VmArg<'_>],
        cold_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> Result<HostVal, VmTrapError> {
        let cf = self.smoke_meta.get(&fn_id).ok_or_else(|| VmTrapError {
            trap: VmTrap::HostError(format!("JIT function F{fn_id} not compiled")),
            backtrace: Vec::new(),
            index_oob: None,
            fuel_limit: None,
        })?;
        if args.len() != cf.param_tys.len() {
            return Err(VmTrapError {
                trap: VmTrap::HostError(format!(
                    "F{fn_id}: expected {} args, got {}",
                    cf.param_tys.len(),
                    args.len()
                )),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        if cold_mem.len() > MAX_VM_ARENA_BYTES {
            return Err(VmTrapError {
                trap: VmTrap::HostError(format!(
                    "cold_mem len {} exceeds MAX_VM_ARENA_BYTES ({MAX_VM_ARENA_BYTES})",
                    cold_mem.len()
                )),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }

        let mut stack_buf: Vec<u8> = Vec::new();
        let mut raw_args: Vec<u64> = Vec::with_capacity(args.len());
        for (&rt, arg) in cf.param_tys.iter().zip(args.iter()) {
            match (rt, arg) {
                (RegTy::Bool, VmArg::Val(HostVal::Bool(b))) => raw_args.push(u64::from(*b)),
                (RegTy::I64, VmArg::Val(HostVal::I64(v))) => raw_args.push(*v as u64),
                (RegTy::U64, VmArg::Val(HostVal::U64(v))) => raw_args.push(*v),
                (RegTy::StateView(lid), VmArg::ColdView(ch)) => {
                    let ok = self.cold_schema_by_layout.get(&lid).is_some_and(
                        |(exp_name, exp_hash)| {
                            ch.canonical_name == *exp_name
                                && ch.schema_hash == *exp_hash
                                && ch
                                    .offset
                                    .checked_add(ch.size)
                                    .is_some_and(|end| end <= cold_mem.len())
                        },
                    );
                    if !ok {
                        return Err(VmTrapError {
                            trap: VmTrap::ColdSchemaMismatch(format!(
                                "ColdHandle('{}') != StateView(L{lid})",
                                ch.canonical_name
                            )),
                            backtrace: Vec::new(),
                            index_oob: None,
                            fuel_limit: None,
                        });
                    }
                    raw_args.push(encode_ptr(REGION_COLD, ch.offset));
                }
                (RegTy::StateView(lid), VmArg::Val(hv)) => {
                    let b = marshal_cold_host_val_for_layouts(&self.layouts, lid, hv).map_err(
                        |t| VmTrapError {
                            trap: t,
                            backtrace: Vec::new(),
                            index_oob: None,
                            fuel_limit: None,
                        },
                    )?;
                    let align = self
                        .layouts
                        .get(lid as usize)
                        .map_or(8, |l| (l.align as usize).max(1));
                    let rem = stack_buf.len() % align;
                    let pad = if rem == 0 { 0 } else { align - rem };
                    let new_len = stack_buf
                        .len()
                        .checked_add(pad)
                        .and_then(|v| v.checked_add(b.len()))
                        .ok_or_else(|| VmTrapError {
                            trap: VmTrap::HostError("stack_buf size overflow".to_string()),
                            backtrace: Vec::new(),
                            index_oob: None,
                            fuel_limit: None,
                        })?;
                    if new_len > MAX_VM_ARENA_BYTES {
                        return Err(VmTrapError {
                            trap: VmTrap::HostError(format!(
                                "stack_buf len {new_len} exceeds MAX_VM_ARENA_BYTES ({MAX_VM_ARENA_BYTES})"
                            )),
                            backtrace: Vec::new(),
                            index_oob: None,
                            fuel_limit: None,
                        });
                    }
                    if pad != 0 {
                        stack_buf.resize(stack_buf.len() + pad, 0);
                    }
                    let off = stack_buf.len();
                    stack_buf.extend_from_slice(&b);
                    raw_args.push(encode_ptr(REGION_STACK, off));
                }
                _ => {
                    return Err(VmTrapError {
                        trap: VmTrap::HostError(format!(
                            "F{fn_id}: unsupported JIT argument type for {rt:?}"
                        )),
                        backtrace: Vec::new(),
                        index_oob: None,
                        fuel_limit: None,
                    });
                }
            }
        }

        let (raw_ret, trap_opt) =
            self.invoke_smoke_raw(cf, &raw_args, cold_mem, &stack_buf, fuel_limit);
        if let Some(err) = trap_opt {
            return Err(err);
        }
        Ok(match cf.ret_ty {
            RegTy::Void => HostVal::Unit,
            RegTy::Bool => HostVal::Bool(raw_ret != 0),
            RegTy::I64 => HostVal::I64(raw_ret as i64),
            RegTy::U64 => HostVal::U64(raw_ret),
            _ => HostVal::Unit,
        })
    }

    pub fn execute_raw(
        &self,
        fn_id: usize,
        raw_args: &[u64],
        cold_mem: &[u8],
        stack_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> Result<u64, VmTrapError> {
        let cf = self.smoke_meta.get(&fn_id).ok_or_else(|| VmTrapError {
            trap: VmTrap::HostError(format!("JIT function F{fn_id} not compiled")),
            backtrace: Vec::new(),
            index_oob: None,
            fuel_limit: None,
        })?;
        if raw_args.len() != cf.param_tys.len() {
            return Err(VmTrapError {
                trap: VmTrap::HostError(format!(
                    "F{fn_id}: expected {} raw args, got {}",
                    cf.param_tys.len(),
                    raw_args.len()
                )),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        if cold_mem.len() > MAX_VM_ARENA_BYTES || stack_mem.len() > MAX_VM_ARENA_BYTES {
            return Err(VmTrapError {
                trap: VmTrap::HostError(format!(
                    "arena buffer exceeds MAX_VM_ARENA_BYTES ({MAX_VM_ARENA_BYTES})"
                )),
                backtrace: Vec::new(),
                index_oob: None,
                fuel_limit: None,
            });
        }
        let (raw_ret, trap_opt) =
            self.invoke_smoke_raw(cf, raw_args, cold_mem, stack_mem, fuel_limit);
        if let Some(err) = trap_opt {
            return Err(err);
        }
        Ok(raw_ret)
    }

    fn invoke_smoke_raw(
        &self,
        cf: &SmokeFnMeta,
        raw_args: &[u64],
        cold_mem: &[u8],
        stack_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> (u64, Option<VmTrapError>) {
        let Some(addr) = self.engine.fn_code_addr(cf.fn_id) else {
            return (
                0,
                Some(VmTrapError {
                    trap: VmTrap::HostError(format!("JIT function F{} missing", cf.fn_id)),
                    backtrace: Vec::new(),
                    index_oob: None,
                    fuel_limit: None,
                }),
            );
        };
        // SAFETY: `addr` 源自 `self.engine` 中按 `JitSyncEntryFn` 刚刚定型的合法只读冒烟函数入口。
        let entry: abi_ctx::JitSyncEntryFn =
            unsafe { std::mem::transmute::<usize, abi_ctx::JitSyncEntryFn>(addr) };

        let mut ctx = JitVmCtx {
            cold_ptr: cold_mem.as_ptr(),
            cold_len: cold_mem.len(),
            stack_ptr: stack_mem.as_ptr() as *mut u8,
            stack_len: stack_mem.len(),
            stack_top: 0,
            reg_ptr: std::ptr::null_mut(),
            reg_len: 0,
            strings_len: 0,
            fn_table_ptr: std::ptr::null(),
            fn_table_len: 0,
            rt_table: &rt_helpers::JIT_RT_TABLE as *const JitRtTable,
            hot_counters_ptr: std::ptr::null_mut(),
            hot_counters_len: 0,
            call_depth: 0,
            max_call_depth: 1024,
            check_fuel: u8::from(fuel_limit.is_some()),
            enable_hot_counters: 0,
            _pad0: [0; 2],
            fuel_remaining: fuel_limit.unwrap_or(0),
            fuel_limit: fuel_limit.unwrap_or(0),
            coro_since_safepoint: 0,
            trap_code: EXEC_OK,
            trap_pc: 0,
            trap_fn_id: cf.fn_id as u32,
            suspend_pc: 0,
            trap_aux0: 0,
            trap_aux1: 0,
            bridge_ptr: std::ptr::null_mut(),
        };
        let mut ret_out = [0u64; 2];

        // SAFETY:
        // 1. 仅 35 指令冒烟子集可进入本入口，不触及写栈、字符串池或 `bridge_ptr`；
        // 2. `ctx` 与 `ret_out` 均为本帧有效栈变量，`raw_args` 长度等于形参数量。
        let trap_code = unsafe { (entry)(&mut ctx, raw_args.as_ptr(), ret_out.as_mut_ptr()) };

        if trap_code != EXEC_OK {
            let trap = jit_code_to_vm_trap(trap_code);
            let pc = ctx.trap_pc as usize;
            let frame = TrapFrame {
                fn_name: cf.fn_name.clone(),
                file: cf.file.clone(),
                line: cf.lookup_line(pc),
                pc,
            };
            return (
                0,
                Some(VmTrapError {
                    trap,
                    backtrace: vec![frame],
                    index_oob: None,
                    fuel_limit: if trap_code == TRAP_OUT_OF_FUEL {
                        Some(ctx.trap_aux1)
                    } else {
                        None
                    },
                }),
            );
        }
        (ret_out[0], None)
    }
}
