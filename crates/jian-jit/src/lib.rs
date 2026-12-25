#![deny(unsafe_op_in_unsafe_fn)]

//! 简律 (`jian-jit`) 独立 Cranelift Tier-1 JIT 冒烟编译后端（Step 2B §6）。
//!
//! 隔离边界：
//! - 全 Workspace 仅允许本 Crate 引入 `cranelift-*` 依赖与经逐块 `// SAFETY:` 审计的最小 `unsafe` 边界；
//! - 仅接受通过 6 阶段强制字节码校验签发的 `&VerifiedModule`；
//! - 与 Tier-0 `jian-vm` 共享统一的 `#[repr(C)] JitVmCtx`、`decode_ptr_raw`（`REGION_STACK=0`/`REGION_COLD=1`）
//!   及动态基本块 `since_safepoint` 回边 Fuel 语义，保证结果与陷阱码、精确 `trap_pc` 零偏差。

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    types, AbiParam, Block, Endianness, InstBuilder, MemFlagsData, Signature, Value,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use jian_vm::abi::{encode_ptr, REGION_COLD, REGION_STACK};
use jian_vm::jbc::{
    dec_br, dec_ptr_off, dec_ri, dec_rrr, fn_flags, JbcFunc, JbcModule, Opcode, RegTy, TrapKind,
};
use jian_vm::jbc_verify::VerifiedModule;
use jian_vm::layout::{LayoutId, TypeLayout};
use jian_vm::vm::{
    marshal_cold_host_val_for_layouts, HostVal, TrapFrame, VmArg, VmTrap, VmTrapError,
    MAX_VM_ARENA_BYTES,
};
use std::collections::{BTreeSet, HashMap};
use std::mem::offset_of;

/// JIT 陷阱返回码常量（严格一一映射至 `VmTrap`）。
pub const TRAP_NONE: u32 = 0;
pub const TRAP_INT_OVERFLOW: u32 = 1;
pub const TRAP_FIXED_OVERFLOW: u32 = 2;
pub const TRAP_DIV_BY_ZERO: u32 = 3;
pub const TRAP_INDEX_OUT_OF_BOUNDS: u32 = 4;
pub const TRAP_OUT_OF_FUEL: u32 = 5;
pub const TRAP_REQUIRES_VIOLATION: u32 = 6;
pub const TRAP_ENSURES_VIOLATION: u32 = 7;
pub const TRAP_REFINEMENT_VIOLATION: u32 = 8;
pub const TRAP_UNREACHABLE: u32 = 9;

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

/// JIT 冒烟编译错误。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JitCompileError {
    Ineligible(String),
    Backend(String),
}

impl std::fmt::Display for JitCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ineligible(s) => write!(f, "ineligible for smoke JIT: {s}"),
            Self::Backend(s) => write!(f, "Cranelift JIT backend error: {s}"),
        }
    }
}

impl std::error::Error for JitCompileError {}

/// 所有编译函数共享的统一 C-ABI 入口签名（通过 `module.isa().default_call_conv()` 对齐平台 ABI）。
type JitEntryFn =
    unsafe extern "C" fn(ctx: *mut JitVmCtx, args_ptr: *const u64, ret_out: *mut u64) -> u32;

/// 供 JIT 机器码调用的 `MulPriceQty` 定点乘法 `extern "C"` 辅助符号（溢出置 `TRAP_FIXED_OVERFLOW`）。
extern "C" fn jit_rt_mul_price_qty(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64 {
    match jian_vm::vm::fast_mul_price_qty(a, b) {
        Some(v) => v,
        None => {
            // SAFETY: `ctx` 由 `JitSmokeEngine::execute*` 在本次调用栈帧上构造并独占借用，调用期有效且对齐。
            unsafe {
                if !ctx.is_null() {
                    (*ctx).trap_code = TRAP_FIXED_OVERFLOW;
                    (*ctx).trap_pc = pc;
                }
            }
            0
        }
    }
}

/// 供 JIT 机器码调用的 `MulFixedBps` 定点基点乘法 `extern "C"` 辅助符号（溢出置 `TRAP_FIXED_OVERFLOW`）。
extern "C" fn jit_rt_mul_fixed_bps(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64 {
    match jian_vm::vm::fast_mul_fixed_bps(a, b) {
        Some(v) => v,
        None => {
            // SAFETY: `ctx` 由 `JitSmokeEngine::execute*` 在本次调用栈帧上构造并独占借用，调用期有效且对齐。
            unsafe {
                if !ctx.is_null() {
                    (*ctx).trap_code = TRAP_FIXED_OVERFLOW;
                    (*ctx).trap_pc = pc;
                }
            }
            0
        }
    }
}

/// 判定已校验 `.jbc` 模块中的目标函数是否落入 Step 2B 35 指令标量/只读平展冒烟 JIT 子集。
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

fn trap_kind_to_jit_code(raw: u32) -> u32 {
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

fn jit_code_to_vm_trap(code: u32) -> VmTrap {
    match code {
        TRAP_INT_OVERFLOW => VmTrap::IntOverflow,
        TRAP_FIXED_OVERFLOW => VmTrap::FixedOverflow,
        TRAP_DIV_BY_ZERO => VmTrap::DivByZero,
        TRAP_INDEX_OUT_OF_BOUNDS => VmTrap::IndexOutOfBounds,
        TRAP_OUT_OF_FUEL => VmTrap::OutOfFuel,
        TRAP_REQUIRES_VIOLATION => VmTrap::RequiresViolation,
        TRAP_ENSURES_VIOLATION => VmTrap::EnsuresViolation,
        TRAP_REFINEMENT_VIOLATION => VmTrap::RefinementViolation,
        _ => VmTrap::Unreachable,
    }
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

struct CompiledFn {
    entry: JitEntryFn,
    fn_name: String,
    file: String,
    param_tys: Vec<RegTy>,
    ret_ty: RegTy,
    line_table: Vec<(u32, u32)>,
}

impl CompiledFn {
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

/// 隔离式 Cranelift Tier-1 冒烟 JIT 引擎。
///
/// 仅能由经 6 阶段强制校验的 `&VerifiedModule` 构造；析构时安全释放 JIT 可执行代码页。
pub struct JitSmokeEngine {
    module: Option<JITModule>,
    compiled: HashMap<usize, CompiledFn>,
    name_to_fn_id: HashMap<String, usize>,
    cold_schema_by_layout: HashMap<LayoutId, (String, [u8; 32])>,
    layouts: Vec<TypeLayout>,
}

impl Drop for JitSmokeEngine {
    fn drop(&mut self) {
        // 先清空编译函数表确保不再持有任何代码页指针，再安全释放 JIT 内存
        self.compiled.clear();
        if let Some(m) = self.module.take() {
            // SAFETY: 所有源自 `m` 的函数指针均存放在 `self.compiled` 且已被清空，无外部别名存活。
            unsafe {
                m.free_memory();
            }
        }
    }
}

impl JitSmokeEngine {
    /// 编译已校验 `.jbc` 模块中全部满足 35 指令冒烟子集的函数。
    pub fn compile_module(verified: &VerifiedModule) -> Result<Self, JitCompileError> {
        let m = verified.module();

        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|e| JitCompileError::Backend(format!("set opt_level: {e}")))?;
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| JitCompileError::Backend(format!("set use_colocated_libcalls: {e}")))?;
        flag_builder
            .set("is_pic", "false")
            .map_err(|e| JitCompileError::Backend(format!("set is_pic: {e}")))?;

        let isa_builder = cranelift_native::builder()
            .map_err(|e| JitCompileError::Backend(format!("host native ISA unavailable: {e}")))?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| JitCompileError::Backend(format!("finish ISA: {e}")))?;

        let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        jit_builder.symbol("jit_rt_mul_price_qty", jit_rt_mul_price_qty as *const u8);
        jit_builder.symbol("jit_rt_mul_fixed_bps", jit_rt_mul_fixed_bps as *const u8);

        let mut jit_module = JITModule::new(jit_builder);
        let call_conv = jit_module.isa().default_call_conv();
        let ptr_ty = jit_module.target_config().pointer_type();

        // 声明两个 `extern "C"` 定点运行时辅助符号（与 `default_call_conv` 严格一致）
        let mut rt_sig = Signature::new(call_conv);
        rt_sig.params.push(AbiParam::new(ptr_ty)); // ctx: *mut JitVmCtx
        rt_sig.params.push(AbiParam::new(types::I64)); // a: i64
        rt_sig.params.push(AbiParam::new(types::I64)); // b: i64
        rt_sig.params.push(AbiParam::new(types::I32)); // pc: u32
        rt_sig.returns.push(AbiParam::new(types::I64));

        let rt_mul_pq_id = jit_module
            .declare_function("jit_rt_mul_price_qty", Linkage::Import, &rt_sig)
            .map_err(|e| JitCompileError::Backend(format!("declare mul_price_qty: {e}")))?;
        let rt_mul_bps_id = jit_module
            .declare_function("jit_rt_mul_fixed_bps", Linkage::Import, &rt_sig)
            .map_err(|e| JitCompileError::Backend(format!("declare mul_fixed_bps: {e}")))?;

        let mut entry_sig = Signature::new(call_conv);
        entry_sig.params.push(AbiParam::new(ptr_ty)); // ctx: *mut JitVmCtx
        entry_sig.params.push(AbiParam::new(ptr_ty)); // args_ptr: *const u64
        entry_sig.params.push(AbiParam::new(ptr_ty)); // ret_out: *mut u64
        entry_sig.returns.push(AbiParam::new(types::I32)); // trap_code: u32

        let mut pending: Vec<(usize, FuncId)> = Vec::new();
        let mut ctx = jit_module.make_context();
        let mut fb_ctx = FunctionBuilderContext::new();

        for (fn_id, func) in m.functions.iter().enumerate() {
            if !is_smoke_jit_eligible(m, fn_id) {
                continue;
            }
            let sym_name = format!("jian_jit_f{fn_id}");
            let cl_fid = jit_module
                .declare_function(&sym_name, Linkage::Local, &entry_sig)
                .map_err(|e| JitCompileError::Backend(format!("declare {sym_name}: {e}")))?;

            ctx.clear();
            ctx.func.signature = entry_sig.clone();

            lower_jbc_fn_to_cranelift(
                &mut jit_module,
                &mut ctx.func,
                &mut fb_ctx,
                m,
                func,
                ptr_ty,
                rt_mul_pq_id,
                rt_mul_bps_id,
            )?;

            jit_module
                .define_function(cl_fid, &mut ctx)
                .map_err(|e| JitCompileError::Backend(format!("define F{fn_id} ({}): {e}", func.name)))?;
            pending.push((fn_id, cl_fid));
        }

        jit_module
            .finalize_definitions()
            .map_err(|e| JitCompileError::Backend(format!("finalize definitions: {e}")))?;

        let mut compiled = HashMap::new();
        let mut name_to_fn_id = HashMap::new();
        for (fn_id, cl_fid) in pending {
            let code_ptr = jit_module.get_finalized_function(cl_fid);
            // SAFETY: `cl_fid` 按 `entry_sig` 与 `default_call_conv` 由 Cranelift 刚刚完成定型，
            // 且 `JitEntryFn` 与 `entry_sig` 的 ABI/参数/返回值逐项严格一致，指针生命周期由 `self.module` 独占守护。
            let entry: JitEntryFn = unsafe { std::mem::transmute::<*const u8, JitEntryFn>(code_ptr) };
            let f = &m.functions[fn_id];
            let pslots = f.param_reg_slots as usize;
            name_to_fn_id.insert(f.name.clone(), fn_id);
            compiled.insert(
                fn_id,
                CompiledFn {
                    entry,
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
            module: Some(jit_module),
            compiled,
            name_to_fn_id,
            cold_schema_by_layout,
            layouts: m.layouts.clone(),
        })
    }

    /// 查询指定 `fn_id` 是否已编译为 Tier-1 本地机器码。
    pub fn has_compiled_fn(&self, fn_id: usize) -> bool {
        self.compiled.contains_key(&fn_id)
    }

    /// 按函数名查找已编译函数的 `fn_id`。
    pub fn compiled_fn_id_by_name(&self, name: &str) -> Option<usize> {
        self.name_to_fn_id.get(name).copied()
    }

    /// 返回当前已成功编译的 Tier-1 函数数量。
    pub fn compiled_count(&self) -> usize {
        self.compiled.len()
    }

    /// 按函数名执行已编译的 Tier-1 冒烟函数（实参/返回/陷阱格式与 `Vm::call_by_name` 逐项对齐）。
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

    /// 按 `fn_id` 执行已编译的 Tier-1 冒烟函数（自动处理 `VmArg::ColdView` 与 `HostVal::Bytes` 双源 `StateView` 封送）。
    pub fn execute(
        &self,
        fn_id: usize,
        args: &[VmArg<'_>],
        cold_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> Result<HostVal, VmTrapError> {
        let cf = self.compiled.get(&fn_id).ok_or_else(|| VmTrapError {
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
                (RegTy::Bool, VmArg::Val(HostVal::Bool(b))) => {
                    raw_args.push(u64::from(*b));
                }
                (RegTy::I64, VmArg::Val(HostVal::I64(v))) => {
                    raw_args.push(*v as u64);
                }
                (RegTy::U64, VmArg::Val(HostVal::U64(v))) => {
                    raw_args.push(*v);
                }
                (RegTy::StateView(lid), VmArg::ColdView(ch)) => {
                    let expected = self.cold_schema_by_layout.get(&lid);
                    let ok = match expected {
                        Some((exp_name, exp_hash)) => {
                            ch.canonical_name == *exp_name
                                && ch.schema_hash == *exp_hash
                                && ch
                                    .offset
                                    .checked_add(ch.size)
                                    .is_some_and(|end| end <= cold_mem.len())
                        }
                        None => false,
                    };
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
                    // 与 Tier-0 `Vm::call` 共用同一无状态封送与精化校验函数（支持 Bytes 与结构化 Record）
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
            self.invoke_raw_inner(cf, &raw_args, cold_mem, &stack_buf, fuel_limit);
        if let Some(trap_err) = trap_opt {
            return Err(trap_err);
        }

        let val = match cf.ret_ty {
            RegTy::Void => HostVal::Unit,
            RegTy::Bool => HostVal::Bool(raw_ret != 0),
            RegTy::I64 => HostVal::I64(raw_ret as i64),
            RegTy::U64 => HostVal::U64(raw_ret),
            _ => HostVal::Unit,
        };
        Ok(val)
    }

    /// 底层原始调用入口（直接传入 64 位原始寄存器实参及冷/栈字节缓冲，专供底层指针/越界/非法 Bool 攻防测试）。
    pub fn execute_raw(
        &self,
        fn_id: usize,
        raw_args: &[u64],
        cold_mem: &[u8],
        stack_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> Result<u64, VmTrapError> {
        let cf = self.compiled.get(&fn_id).ok_or_else(|| VmTrapError {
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
            self.invoke_raw_inner(cf, raw_args, cold_mem, stack_mem, fuel_limit);
        if let Some(trap_err) = trap_opt {
            return Err(trap_err);
        }
        Ok(raw_ret)
    }

    fn invoke_raw_inner(
        &self,
        cf: &CompiledFn,
        raw_args: &[u64],
        cold_mem: &[u8],
        stack_mem: &[u8],
        fuel_limit: Option<u64>,
    ) -> (u64, Option<VmTrapError>) {
        let mut ctx = JitVmCtx {
            cold_ptr: cold_mem.as_ptr(),
            cold_len: cold_mem.len(),
            stack_ptr: stack_mem.as_ptr(),
            stack_len: stack_mem.len(),
            fuel_remaining: fuel_limit.unwrap_or(0),
            fuel_limit: fuel_limit.unwrap_or(0),
            check_fuel: u8::from(fuel_limit.is_some()),
            _pad: [0; 3],
            trap_code: TRAP_NONE,
            trap_pc: 0,
            _pad2: 0,
            trap_aux0: 0,
            trap_aux1: 0,
        };
        let mut ret_out: u64 = 0;

        // SAFETY:
        // 1. `cf.entry` 源自 `self.module` 中已定型的合法 Cranelift JIT 函数，签名与 `JitEntryFn` 完全一致；
        // 2. `ctx`、`ret_out` 均为本帧有效可写栈变量；`raw_args` 长度已校验等于 `cf.param_tys.len()`；
        // 3. JIT 代码对 `cold_ptr`/`stack_ptr` 仅执行经长度边界校验的只读加载，无任何越界写入。
        let trap_code = unsafe { (cf.entry)(&mut ctx, raw_args.as_ptr(), &mut ret_out) };

        if trap_code != TRAP_NONE {
            let trap = jit_code_to_vm_trap(trap_code);
            let pc = ctx.trap_pc as usize;
            let frame = TrapFrame {
                fn_name: cf.fn_name.clone(),
                file: cf.file.clone(),
                line: cf.lookup_line(pc),
                pc,
            };
            let err = VmTrapError {
                trap,
                backtrace: vec![frame],
                index_oob: None,
                fuel_limit: if trap_code == TRAP_OUT_OF_FUEL {
                    Some(ctx.trap_aux1)
                } else {
                    None
                },
            };
            return (0, Some(err));
        }

        (ret_out, None)
    }
}

// ==================== Cranelift IR 精确降级器 ====================

#[allow(clippy::too_many_arguments)]
fn lower_jbc_fn_to_cranelift(
    jit_module: &mut JITModule,
    cl_func: &mut cranelift_codegen::ir::Function,
    fb_ctx: &mut FunctionBuilderContext,
    m: &JbcModule,
    func: &JbcFunc,
    ptr_ty: types::Type,
    rt_mul_pq_id: FuncId,
    rt_mul_bps_id: FuncId,
) -> Result<(), JitCompileError> {
    let code = &func.code;
    let num_regs = func.reg_types.len();
    let pslots = func.param_reg_slots as usize;

    // 1. 扫描基本块首领（leaders），精确切分控制流图
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    leaders.insert(0);
    for (pc, &ins) in code.iter().enumerate() {
        let op = Opcode::from_u8((ins >> 56) as u8)
            .ok_or_else(|| JitCompileError::Ineligible(format!("invalid opcode at pc={pc}")))?;
        match op {
            Opcode::Jmp => {
                let (_, _, imm) = dec_ri(ins);
                let target = rel_target(pc, imm as i32)
                    .filter(|&t| t < code.len())
                    .ok_or_else(|| JitCompileError::Ineligible(format!("bad Jmp target at pc={pc}")))?;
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
                    .ok_or_else(|| JitCompileError::Ineligible(format!("bad branch target at pc={pc}")))?;
                leaders.insert(target);
                if pc + 1 < code.len() {
                    leaders.insert(pc + 1);
                }
            }
            Opcode::Ret | Opcode::RetVoid | Opcode::Trap if pc + 1 < code.len() => {
                leaders.insert(pc + 1);
            }
            _ => {}
        }
    }

    let leader_vec: Vec<usize> = leaders.into_iter().collect();

    let target_cfg = jit_module.target_config();
    let mut fb = FunctionBuilder::new(cl_func, fb_ctx);
    let mem_trusted = MemFlagsData::trusted();
    let mem_le = MemFlagsData::new().with_endianness(Endianness::Little);
    let rt_mul_pq_ref = jit_module.declare_func_in_func(rt_mul_pq_id, fb.func);
    let rt_mul_bps_ref = jit_module.declare_func_in_func(rt_mul_bps_id, fb.func);

    let entry_block = fb.create_block();
    fb.append_block_params_for_function_params(entry_block);

    let mut pc_blocks: HashMap<usize, Block> = HashMap::with_capacity(leader_vec.len());
    for &lpc in &leader_vec {
        pc_blocks.insert(lpc, fb.create_block());
    }

    // 统一陷阱出口块：接收 `(trap_code: I32, trap_pc: I32)` 并写回 `ctx` 后返回
    let trap_block = fb.create_block();
    fb.append_block_param(trap_block, types::I32);
    fb.append_block_param(trap_block, types::I32);

    // 2. 入口序言：加载参数槽、初始化局部变量与 `v_since`（动态回边 Fuel 计数器）
    fb.switch_to_block(entry_block);
    let ctx_ptr = fb.block_params(entry_block)[0];
    let args_ptr = fb.block_params(entry_block)[1];
    let ret_out_ptr = fb.block_params(entry_block)[2];

    let off_cold_ptr = offset_of!(JitVmCtx, cold_ptr) as i32;
    let off_cold_len = offset_of!(JitVmCtx, cold_len) as i32;
    let off_stack_ptr = offset_of!(JitVmCtx, stack_ptr) as i32;
    let off_stack_len = offset_of!(JitVmCtx, stack_len) as i32;
    let off_fuel_rem = offset_of!(JitVmCtx, fuel_remaining) as i32;
    let off_fuel_lim = offset_of!(JitVmCtx, fuel_limit) as i32;
    let off_check_fuel = offset_of!(JitVmCtx, check_fuel) as i32;
    let off_trap_code = offset_of!(JitVmCtx, trap_code) as i32;
    let off_trap_pc = offset_of!(JitVmCtx, trap_pc) as i32;
    let off_trap_aux1 = offset_of!(JitVmCtx, trap_aux1) as i32;

    let check_fuel_val = fb
        .ins()
        .load(types::I8, mem_trusted, ctx_ptr, off_check_fuel);

    let zero64 = fb.ins().iconst(types::I64, 0);
    let mut reg_vars: Vec<Variable> = Vec::with_capacity(num_regs);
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

    let v_since = fb.declare_var(types::I64);
    fb.def_var(v_since, zero64);

    let first_blk = pc_blocks[&0];
    fb.ins().jump(first_blk, &[]);

    // 统一陷阱出口块实现
    fb.switch_to_block(trap_block);
    let t_code = fb.block_params(trap_block)[0];
    let t_pc = fb.block_params(trap_block)[1];
    fb.ins().store(mem_trusted, t_code, ctx_ptr, off_trap_code);
    fb.ins().store(mem_trusted, t_pc, ctx_ptr, off_trap_pc);
    fb.ins().return_(&[t_code]);

    // 辅助闭包：将动态指令计数 `delta` 并入 `v_since`
    let add_since = |fb: &mut FunctionBuilder<'_>, delta: i64| {
        if delta > 0 {
            let cur = fb.use_var(v_since);
            let nxt = fb.ins().iadd_imm_s(cur, delta);
            fb.def_var(v_since, nxt);
        }
    };

    // 辅助闭包：发出回边 Fuel 扣减跳转（仅当 `target <= pc` 且该边被实际采取时执行）
    let emit_edge_jump = |fb: &mut FunctionBuilder<'_>, pc: usize, target: usize| {
        let target_blk = pc_blocks[&target];
        if target <= pc {
            let fuel_chk_blk = fb.create_block();
            let oom_blk = fb.create_block();
            let ok_blk = fb.create_block();
            fb.ins()
                .brif(check_fuel_val, fuel_chk_blk, &[], target_blk, &[]);

            fb.switch_to_block(fuel_chk_blk);
            let cur_since = fb.use_var(v_since);
            let one = fb.ins().iconst(types::I64, 1);
            let cost = fb.ins().umax(cur_since, one);
            let z = fb.ins().iconst(types::I64, 0);
            fb.def_var(v_since, z);
            let rem = fb
                .ins()
                .load(types::I64, mem_trusted, ctx_ptr, off_fuel_rem);
            let insufficient = fb.ins().icmp(IntCC::UnsignedLessThan, rem, cost);
            fb.ins().brif(insufficient, oom_blk, &[], ok_blk, &[]);

            fb.switch_to_block(oom_blk);
            let z2 = fb.ins().iconst(types::I64, 0);
            fb.ins().store(mem_trusted, z2, ctx_ptr, off_fuel_rem);
            let lim = fb
                .ins()
                .load(types::I64, mem_trusted, ctx_ptr, off_fuel_lim);
            fb.ins().store(mem_trusted, lim, ctx_ptr, off_trap_aux1);
            let tc = fb.ins().iconst(types::I32, TRAP_OUT_OF_FUEL as i64);
            let tp = fb.ins().iconst(types::I32, pc as i64);
            fb.ins().jump(trap_block, &[tc.into(), tp.into()]);

            fb.switch_to_block(ok_blk);
            let new_rem = fb.ins().isub(rem, cost);
            fb.ins().store(mem_trusted, new_rem, ctx_ptr, off_fuel_rem);
            fb.ins().jump(target_blk, &[]);
        } else {
            fb.ins().jump(target_blk, &[]);
        }
    };

    // 辅助闭包：发出非 Fuel 条件陷阱（`cond != 0` 触发陷阱，否则继续落入新块）
    let emit_trap_if = |fb: &mut FunctionBuilder<'_>, cond: Value, trap_code: u32, pc: usize| {
        let cont_blk = fb.create_block();
        let tc = fb.ins().iconst(types::I32, trap_code as i64);
        let tp = fb.ins().iconst(types::I32, pc as i64);
        fb.ins()
            .brif(cond, trap_block, &[tc.into(), tp.into()], cont_blk, &[]);
        fb.switch_to_block(cont_blk);
    };

    // 3. 逐基本块顺序降级 35 指令冒烟子集
    for (bi, &start_pc) in leader_vec.iter().enumerate() {
        let end_pc_excl = leader_vec.get(bi + 1).copied().unwrap_or(code.len());
        let blk_ins_count = (end_pc_excl - start_pc) as i64;
        let blk = pc_blocks[&start_pc];
        fb.switch_to_block(blk);

        let mut terminated = false;
        for (idx_in_blk, pc) in (start_pc..end_pc_excl).enumerate() {
            let ins = code[pc];
            let op = Opcode::from_u8((ins >> 56) as u8)
                .ok_or_else(|| JitCompileError::Ineligible(format!("invalid opcode at pc={pc}")))?;
            let is_last = pc + 1 == end_pc_excl;
            let _ = idx_in_blk;

            match op {
                Opcode::Nop => {}
                Opcode::Mov => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    fb.def_var(reg_vars[dst as usize], va);
                }
                Opcode::ConstBool => {
                    let (_, dst, imm) = dec_ri(ins);
                    let v = fb.ins().iconst(types::I64, imm as i64);
                    fb.def_var(reg_vars[dst as usize], v);
                }
                Opcode::ConstI32Sign => {
                    let (_, dst, imm) = dec_ri(ins);
                    let v = fb.ins().iconst(types::I64, (imm as i32) as i64);
                    fb.def_var(reg_vars[dst as usize], v);
                }
                Opcode::ConstU32Zero => {
                    let (_, dst, imm) = dec_ri(ins);
                    let v = fb.ins().iconst(types::I64, imm as i64);
                    fb.def_var(reg_vars[dst as usize], v);
                }
                Opcode::Const64 => {
                    let (_, dst, idx) = dec_ri(ins);
                    let c = *m.const64.get(idx as usize).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("const64 oob at pc={pc}"))
                    })?;
                    let v = fb.ins().iconst(types::I64, c as i64);
                    fb.def_var(reg_vars[dst as usize], v);
                }

                // ---- 64 位受检有符号算术（严格区分 aux=0 IntOverflow / aux=1 FixedOverflow） ----
                Opcode::AddI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let (res, ovf) = fb.ins().sadd_overflow(va, vb);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, ovf, tc, pc);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::SubI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let (res, ovf) = fb.ins().ssub_overflow(va, vb);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, ovf, tc, pc);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::MulI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let lo = fb.ins().imul(va, vb);
                    let hi = fb.ins().smulhi(va, vb);
                    let sign_ext = fb.ins().sshr_imm_u(lo, 63);
                    let ovf = fb.ins().icmp(IntCC::NotEqual, hi, sign_ext);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, ovf, tc, pc);
                    fb.def_var(reg_vars[dst as usize], lo);
                }
                Opcode::DivI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let is_zero = fb.ins().icmp_imm_s(IntCC::Equal, vb, 0);
                    emit_trap_if(&mut fb, is_zero, TRAP_DIV_BY_ZERO, pc);
                    let is_min = fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                    let is_neg1 = fb.ins().icmp_imm_s(IntCC::Equal, vb, -1);
                    let is_ovf = fb.ins().band(is_min, is_neg1);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, is_ovf, tc, pc);
                    let res = fb.ins().sdiv(va, vb);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::RemI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let is_zero = fb.ins().icmp_imm_s(IntCC::Equal, vb, 0);
                    emit_trap_if(&mut fb, is_zero, TRAP_DIV_BY_ZERO, pc);
                    let is_min = fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                    let is_neg1 = fb.ins().icmp_imm_s(IntCC::Equal, vb, -1);
                    let is_ovf = fb.ins().band(is_min, is_neg1);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, is_ovf, tc, pc);
                    let res = fb.ins().srem(va, vb);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::NegI64 => {
                    let (aux, dst, a, _) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let is_min = fb.ins().icmp_imm_s(IntCC::Equal, va, i64::MIN);
                    let tc = if aux == 0 {
                        TRAP_INT_OVERFLOW
                    } else {
                        TRAP_FIXED_OVERFLOW
                    };
                    emit_trap_if(&mut fb, is_min, tc, pc);
                    let res = fb.ins().ineg(va);
                    fb.def_var(reg_vars[dst as usize], res);
                }

                // ---- 64 位受检无符号算术 ----
                Opcode::AddU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let (res, ovf) = fb.ins().uadd_overflow(va, vb);
                    emit_trap_if(&mut fb, ovf, TRAP_INT_OVERFLOW, pc);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::SubU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let (res, ovf) = fb.ins().usub_overflow(va, vb);
                    emit_trap_if(&mut fb, ovf, TRAP_INT_OVERFLOW, pc);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::MulU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let lo = fb.ins().imul(va, vb);
                    let hi = fb.ins().umulhi(va, vb);
                    let ovf = fb.ins().icmp_imm_u(IntCC::NotEqual, hi, 0);
                    emit_trap_if(&mut fb, ovf, TRAP_INT_OVERFLOW, pc);
                    fb.def_var(reg_vars[dst as usize], lo);
                }
                Opcode::DivU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let is_zero = fb.ins().icmp_imm_u(IntCC::Equal, vb, 0);
                    emit_trap_if(&mut fb, is_zero, TRAP_DIV_BY_ZERO, pc);
                    let res = fb.ins().udiv(va, vb);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::RemU64 => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let is_zero = fb.ins().icmp_imm_u(IntCC::Equal, vb, 0);
                    emit_trap_if(&mut fb, is_zero, TRAP_DIV_BY_ZERO, pc);
                    let res = fb.ins().urem(va, vb);
                    fb.def_var(reg_vars[dst as usize], res);
                }

                // ---- 定点融合乘法（经统一 C-ABI extern "C" 辅助符号） ----
                Opcode::MulPriceQty | Opcode::MulFixedBps => {
                    let (_, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let pc_val = fb.ins().iconst(types::I32, pc as i64);
                    let callee = if op == Opcode::MulPriceQty {
                        rt_mul_pq_ref
                    } else {
                        rt_mul_bps_ref
                    };
                    let call = fb.ins().call(callee, &[ctx_ptr, va, vb, pc_val]);
                    let res = fb.inst_results(call)[0];
                    let tc_now = fb
                        .ins()
                        .load(types::I32, mem_trusted, ctx_ptr, off_trap_code);
                    let trapped = fb.ins().icmp_imm_u(IntCC::NotEqual, tc_now, 0);
                    emit_trap_if(&mut fb, trapped, TRAP_FIXED_OVERFLOW, pc);
                    fb.def_var(reg_vars[dst as usize], res);
                }

                // ---- 布尔与比较 ----
                Opcode::NotBool => {
                    let (_, dst, a, _) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let c = fb.ins().icmp_imm_u(IntCC::Equal, va, 0);
                    let res = fb.ins().uextend(types::I64, c);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::CmpBool => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let ba = fb.ins().icmp_imm_u(IntCC::NotEqual, va, 0);
                    let bb = fb.ins().icmp_imm_u(IntCC::NotEqual, vb, 0);
                    let cc = if aux == 0 {
                        IntCC::Equal
                    } else {
                        IntCC::NotEqual
                    };
                    let c = fb.ins().icmp(cc, ba, bb);
                    let res = fb.ins().uextend(types::I64, c);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::CmpI64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let c = fb.ins().icmp(cmp_i64_cc(aux), va, vb);
                    let res = fb.ins().uextend(types::I64, c);
                    fb.def_var(reg_vars[dst as usize], res);
                }
                Opcode::CmpU64 => {
                    let (aux, dst, a, b) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let c = fb.ins().icmp(cmp_u64_cc(aux), va, vb);
                    let res = fb.ins().uextend(types::I64, c);
                    fb.def_var(reg_vars[dst as usize], res);
                }

                // ---- 带区标签指针只读加载（严格按 decode_ptr_raw 区分 REGION_STACK/REGION_COLD + LoadBoolOff <= 1） ----
                Opcode::LoadBoolOff | Opcode::LoadI64Off | Opcode::LoadU64Off => {
                    let (dst, base, off24) = dec_ptr_off(ins);
                    let width: i64 = if op == Opcode::LoadBoolOff { 1 } else { 8 };
                    let raw = fb.use_var(reg_vars[base as usize]);
                    let region = fb.ins().ushr_imm_u(raw, 62);
                    let mask32 = fb.ins().iconst(types::I64, 0xFFFF_FFFFi64);
                    let base_off = fb.ins().band(raw, mask32);
                    let abs_off = fb.ins().iadd_imm_u(base_off, off24 as i64);
                    let end_off = fb.ins().iadd_imm_u(abs_off, width);

                    let stack_blk = fb.create_block();
                    let chk_cold_blk = fb.create_block();
                    let cold_blk = fb.create_block();
                    let bounds_blk = fb.create_block();
                    fb.append_block_param(bounds_blk, ptr_ty);
                    fb.append_block_param(bounds_blk, types::I64);
                    let load_blk = fb.create_block();

                    let is_stack = fb.ins().icmp_imm_u(IntCC::Equal, region, REGION_STACK as i64);
                    fb.ins().brif(is_stack, stack_blk, &[], chk_cold_blk, &[]);

                    fb.switch_to_block(stack_blk);
                    let sp = fb
                        .ins()
                        .load(ptr_ty, mem_trusted, ctx_ptr, off_stack_ptr);
                    let sl_raw = fb
                        .ins()
                        .load(ptr_ty, mem_trusted, ctx_ptr, off_stack_len);
                    let sl = if ptr_ty == types::I64 {
                        sl_raw
                    } else {
                        fb.ins().uextend(types::I64, sl_raw)
                    };
                    fb.ins().jump(bounds_blk, &[sp.into(), sl.into()]);

                    fb.switch_to_block(chk_cold_blk);
                    let is_cold = fb.ins().icmp_imm_u(IntCC::Equal, region, REGION_COLD as i64);
                    let tc_unreach = fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
                    let tp_unreach = fb.ins().iconst(types::I32, pc as i64);
                    fb.ins().brif(
                        is_cold,
                        cold_blk,
                        &[],
                        trap_block,
                        &[tc_unreach.into(), tp_unreach.into()],
                    );

                    fb.switch_to_block(cold_blk);
                    let cp = fb
                        .ins()
                        .load(ptr_ty, mem_trusted, ctx_ptr, off_cold_ptr);
                    let cl_raw = fb
                        .ins()
                        .load(ptr_ty, mem_trusted, ctx_ptr, off_cold_len);
                    let cl = if ptr_ty == types::I64 {
                        cl_raw
                    } else {
                        fb.ins().uextend(types::I64, cl_raw)
                    };
                    fb.ins().jump(bounds_blk, &[cp.into(), cl.into()]);

                    fb.switch_to_block(bounds_blk);
                    let buf_ptr = fb.block_params(bounds_blk)[0];
                    let buf_len = fb.block_params(bounds_blk)[1];
                    let oob = fb.ins().icmp(IntCC::UnsignedGreaterThan, end_off, buf_len);
                    let tc_oob = fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
                    let tp_oob = fb.ins().iconst(types::I32, pc as i64);
                    fb.ins().brif(
                        oob,
                        trap_block,
                        &[tc_oob.into(), tp_oob.into()],
                        load_blk,
                        &[],
                    );

                    fb.switch_to_block(load_blk);
                    let off_ptr = if ptr_ty == types::I64 {
                        abs_off
                    } else {
                        fb.ins().ireduce(ptr_ty, abs_off)
                    };
                    let addr = fb.ins().iadd(buf_ptr, off_ptr);
                    if op == Opcode::LoadBoolOff {
                        let b = fb.ins().load(types::I8, mem_le, addr, 0);
                        let bad = fb.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, b, 1);
                        emit_trap_if(&mut fb, bad, TRAP_UNREACHABLE, pc);
                        let val = fb.ins().uextend(types::I64, b);
                        fb.def_var(reg_vars[dst as usize], val);
                    } else {
                        let val = fb.ins().load(types::I64, mem_le, addr, 0);
                        fb.def_var(reg_vars[dst as usize], val);
                    }
                }

                // ---- 守卫指令 ----
                Opcode::AssertTrue => {
                    let (_, dst, kind_raw) = dec_ri(ins);
                    let v = fb.use_var(reg_vars[dst as usize]);
                    let failed = fb.ins().icmp_imm_u(IntCC::Equal, v, 0);
                    emit_trap_if(&mut fb, failed, trap_kind_to_jit_code(kind_raw), pc);
                }

                // ---- 分支、循环与终结指令（必位于基本块尾部） ----
                Opcode::Jmp => {
                    let (_, _, imm) = dec_ri(ins);
                    let target = rel_target(pc, imm as i32).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad Jmp at pc={pc}"))
                    })?;
                    add_since(&mut fb, blk_ins_count);
                    emit_edge_jump(&mut fb, pc, target);
                    terminated = true;
                }
                Opcode::BrIfTrue | Opcode::BrIfFalse => {
                    let (rel, a, _) = dec_br(ins);
                    let target = rel_target(pc, rel).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad BrIf at pc={pc}"))
                    })?;
                    let fall_blk = pc_blocks.get(&(pc + 1)).copied().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("missing fallthrough at pc={pc}"))
                    })?;
                    add_since(&mut fb, blk_ins_count);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let cc = if op == Opcode::BrIfTrue {
                        IntCC::NotEqual
                    } else {
                        IntCC::Equal
                    };
                    let cond = fb.ins().icmp_imm_u(cc, va, 0);
                    let taken_blk = fb.create_block();
                    fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    fb.switch_to_block(taken_blk);
                    emit_edge_jump(&mut fb, pc, target);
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
                    let fall_blk = pc_blocks.get(&(pc + 1)).copied().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("missing fallthrough at pc={pc}"))
                    })?;
                    add_since(&mut fb, blk_ins_count);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let cond_code = (op as u8) - (Opcode::JmpIfEqI64 as u8);
                    let cond = fb.ins().icmp(cmp_i64_cc(cond_code), va, vb);
                    let taken_blk = fb.create_block();
                    fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    fb.switch_to_block(taken_blk);
                    emit_edge_jump(&mut fb, pc, target);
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
                    let fall_blk = pc_blocks.get(&(pc + 1)).copied().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("missing fallthrough at pc={pc}"))
                    })?;
                    add_since(&mut fb, blk_ins_count);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    let cond_code = (op as u8) - (Opcode::JmpIfEqU64 as u8);
                    let cond = fb.ins().icmp(cmp_u64_cc(cond_code), va, vb);
                    let taken_blk = fb.create_block();
                    fb.ins().brif(cond, taken_blk, &[], fall_blk, &[]);
                    fb.switch_to_block(taken_blk);
                    emit_edge_jump(&mut fb, pc, target);
                    terminated = true;
                }
                Opcode::LoopIncLtI64 | Opcode::LoopIncLtU64 => {
                    let (rel, a, b) = dec_br(ins);
                    let target = rel_target(pc, rel).ok_or_else(|| {
                        JitCompileError::Ineligible(format!("bad LoopIncLt at pc={pc}"))
                    })?;
                    let fall_blk = pc_blocks.get(&(pc + 1)).copied().ok_or_else(|| {
                        JitCompileError::Ineligible(format!("missing fallthrough at pc={pc}"))
                    })?;
                    let lt_cc = if op == Opcode::LoopIncLtI64 {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::UnsignedLessThan
                    };
                    add_since(&mut fb, blk_ins_count);
                    let va = fb.use_var(reg_vars[a as usize]);
                    let vb = fb.use_var(reg_vars[b as usize]);
                    // 精确双判断：先判 i < end，再自增写回并判 next < end，避免 i64::MAX/u64::MAX 死循环与末轮多扣 Fuel
                    let cond1 = fb.ins().icmp(lt_cc, va, vb);
                    let inc_blk = fb.create_block();
                    fb.ins().brif(cond1, inc_blk, &[], fall_blk, &[]);

                    fb.switch_to_block(inc_blk);
                    let next = fb.ins().iadd_imm_s(va, 1);
                    fb.def_var(reg_vars[a as usize], next);
                    let cond2 = fb.ins().icmp(lt_cc, next, vb);
                    let taken_blk = fb.create_block();
                    fb.ins().brif(cond2, taken_blk, &[], fall_blk, &[]);

                    fb.switch_to_block(taken_blk);
                    emit_edge_jump(&mut fb, pc, target);
                    terminated = true;
                }
                Opcode::Ret => {
                    let (_, _, a, _) = dec_rrr(ins);
                    let va = fb.use_var(reg_vars[a as usize]);
                    fb.ins().store(mem_trusted, va, ret_out_ptr, 0);
                    let ok = fb.ins().iconst(types::I32, TRAP_NONE as i64);
                    fb.ins().return_(&[ok]);
                    terminated = true;
                }
                Opcode::RetVoid => {
                    let z = fb.ins().iconst(types::I64, 0);
                    fb.ins().store(mem_trusted, z, ret_out_ptr, 0);
                    let ok = fb.ins().iconst(types::I32, TRAP_NONE as i64);
                    fb.ins().return_(&[ok]);
                    terminated = true;
                }
                Opcode::Trap => {
                    let (_, _, kind_raw) = dec_ri(ins);
                    let tc = fb
                        .ins()
                        .iconst(types::I32, trap_kind_to_jit_code(kind_raw) as i64);
                    let tp = fb.ins().iconst(types::I32, pc as i64);
                    fb.ins().jump(trap_block, &[tc.into(), tp.into()]);
                    terminated = true;
                }
                other => {
                    return Err(JitCompileError::Ineligible(format!(
                        "opcode {other:?} at pc={pc} outside 35-op smoke JIT subset"
                    )));
                }
            }

            if is_last && !terminated {
                // 非终结块顺序贯通至下一基本块
                add_since(&mut fb, blk_ins_count);
                if let Some(&next_blk) = pc_blocks.get(&end_pc_excl) {
                    fb.ins().jump(next_blk, &[]);
                } else {
                    let tc = fb.ins().iconst(types::I32, TRAP_UNREACHABLE as i64);
                    let tp = fb.ins().iconst(types::I32, pc as i64);
                    fb.ins().jump(trap_block, &[tc.into(), tp.into()]);
                }
            }
        }
    }

    fb.seal_all_blocks();
    fb.finalize(target_cfg);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn jit_vm_ctx_repr_c_layout_sanity() {
        // 验证 JitVmCtx 64 位对齐和零截断
        assert!(size_of::<JitVmCtx>() >= 64);
        assert_eq!(offset_of!(JitVmCtx, cold_ptr), 0);
        assert_eq!(offset_of!(JitVmCtx, trap_code) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_pc) % 4, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_aux0) % 8, 0);
        assert_eq!(offset_of!(JitVmCtx, trap_aux1) % 8, 0);
    }

    #[test]
    fn trap_code_roundtrip_matches_vm_trap() {
        assert_eq!(jit_code_to_vm_trap(TRAP_INT_OVERFLOW), VmTrap::IntOverflow);
        assert_eq!(
            jit_code_to_vm_trap(TRAP_FIXED_OVERFLOW),
            VmTrap::FixedOverflow
        );
        assert_eq!(jit_code_to_vm_trap(TRAP_DIV_BY_ZERO), VmTrap::DivByZero);
        assert_eq!(
            jit_code_to_vm_trap(TRAP_INDEX_OUT_OF_BOUNDS),
            VmTrap::IndexOutOfBounds
        );
        assert_eq!(jit_code_to_vm_trap(TRAP_OUT_OF_FUEL), VmTrap::OutOfFuel);
        assert_eq!(
            jit_code_to_vm_trap(TRAP_REQUIRES_VIOLATION),
            VmTrap::RequiresViolation
        );
        assert_eq!(
            jit_code_to_vm_trap(TRAP_ENSURES_VIOLATION),
            VmTrap::EnsuresViolation
        );
        assert_eq!(
            jit_code_to_vm_trap(TRAP_REFINEMENT_VIOLATION),
            VmTrap::RefinementViolation
        );
        assert_eq!(jit_code_to_vm_trap(TRAP_UNREACHABLE), VmTrap::Unreachable);
    }
}
