//! 实时分层 Cranelift Tier-1 JIT 引擎（Step 3A §2.1 / §4.1，实现 `Tier1Engine`）。
//!
//! 关键不变量（闭环 C-01 / C-04 / C-05）：
//! - 全方法 `&self` 支持任意深度 `Tier-1 <-> Tier-0 <-> with 处理器` 零别名 UB 重入；
//! - `RefCell<JitCompilerInner>` 仅在 `ensure_compiled` / `compile_all` 纯 CPU 编译阶段短暂借用，
//!   绝不跨越机器码执行或宿主回调持有 `RefMut`；
//! - `fn_table`、`coro_entries`、`fn_states` 采用固定长度 `Box<[AtomicPtr<u8>]>` / `Box<[AtomicU8]>` 永不重迁；
//! - ISA 统一 `is_pic = false`、`use_colocated_libcalls = false`、`enable_probestack = true`、`probestack_strategy = "inline"`；
//! - 析构前先清零全部函数指针表，再安全调用 `JITModule::free_memory()` 回收可执行页。

use crate::abi_ctx::{is_jit_eligible, JitCoroEntryFn, JitSyncEntryFn, MAX_JIT_CALL_ARGS};
use crate::lower::{build_coro_entry_sig, build_sync_entry_sig, lower_jbc_fn_to_cranelift};
use crate::rt_helpers::{invoke_coro_entry, invoke_sync_entry};
use crate::sourcemap::{extract_sourcemap_from_compiled, resolve_addr_in_index, AddrIndexEntry};
use crate::JitCompileError;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use jian_vm::jbc::fn_flags;
use jian_vm::jbc_verify::VerifiedModule;
use jian_vm::jit_hook::{
    FnCompileState, JitCoroSegmentOutcome, JitEngineStats, JitSourceMap, ResolvedJitLocation,
    Tier1Engine,
};
use jian_vm::vm::{HostHandler, RawRet, VmCore, VmTrap, VmTrapError};
use std::cell::RefCell;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

/// 构造 JIT 与 AOT 共用的确定性宿主 ISA（`is_pic = false` + `probestack_strategy = "inline"`，闭环 C-04）。
pub(crate) fn build_host_isa() -> Result<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>, JitCompileError> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| JitCompileError::Backend(format!("set opt_level: {e}")))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| JitCompileError::Backend(format!("set is_pic: {e}")))?;
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| JitCompileError::Backend(format!("set use_colocated_libcalls: {e}")))?;
    flag_builder
        .set("enable_probestack", "true")
        .map_err(|e| JitCompileError::Backend(format!("set enable_probestack: {e}")))?;
    flag_builder
        .set("probestack_strategy", "inline")
        .map_err(|e| JitCompileError::Backend(format!("set probestack_strategy: {e}")))?;

    let isa_builder = cranelift_native::builder()
        .map_err(|e| JitCompileError::Backend(format!("host native ISA unavailable: {e}")))?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| JitCompileError::Backend(format!("finish ISA: {e}")))
}

struct JitCompilerInner {
    module: Option<JITModule>,
    ctx: cranelift_codegen::Context,
    fb_ctx: FunctionBuilderContext,
    sourcemaps: Vec<Option<JitSourceMap>>,
    addr_index: Vec<AddrIndexEntry>,
    compiled_count: usize,
    lazy_compilations: u64,
    compile_time_us: u64,
}

/// 隔离式全量 Cranelift Tier-1 JIT 引擎（支持懒编译、全量急切编译、协程分段恢复与硬件 SourceMap）。
pub struct CraneliftJitEngine {
    module_id: u64,
    fn_count: usize,
    /// 同步函数原生入口表（索引 = `fn_id`，未编译或协程函数槽为 null，永不重迁）。
    fn_table: Box<[AtomicPtr<u8>]>,
    /// 协程分段函数原生入口表（索引 = `fn_id`，独立于 `fn_table` 防止误调）。
    coro_entries: Box<[AtomicPtr<u8>]>,
    /// 单函数编译三态表（`Uncompiled` / `Compiled` / `Ineligible`）。
    fn_states: Box<[AtomicU8]>,
    /// 累计通过 Tier-1 入口执行的次数。
    tier1_entries: AtomicU64,
    /// 可变编译期状态（仅在纯 CPU 编译窗口短时 `borrow_mut`，绝不跨机器码或宿主回调持有）。
    compiler: RefCell<JitCompilerInner>,
}

impl Drop for CraneliftJitEngine {
    fn drop(&mut self) {
        for slot in self.fn_table.iter() {
            slot.store(ptr::null_mut(), Ordering::Relaxed);
        }
        for slot in self.coro_entries.iter() {
            slot.store(ptr::null_mut(), Ordering::Relaxed);
        }
        let inner = self.compiler.get_mut();
        inner.addr_index.clear();
        if let Some(m) = inner.module.take() {
            // SAFETY: 全部源自 `m` 的函数指针均已从 `fn_table`/`coro_entries` 清零且本实例独占 `m`，无任何存活引用。
            unsafe {
                m.free_memory();
            }
        }
    }
}

impl CraneliftJitEngine {
    /// 创建一个空的懒 JIT 引擎（0ms 初始化，待热度触发时再按函数增量编译）。
    pub fn new_lazy(verified: &VerifiedModule) -> Result<Self, JitCompileError> {
        let fn_count = verified.module().functions.len();
        let isa = build_host_isa()?;
        let jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let jit_module = JITModule::new(jit_builder);
        let ctx = jit_module.make_context();

        let fn_table = (0..fn_count)
            .map(|_| AtomicPtr::new(ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let coro_entries = (0..fn_count)
            .map(|_| AtomicPtr::new(ptr::null_mut()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let fn_states = (0..fn_count)
            .map(|_| AtomicU8::new(FnCompileState::Uncompiled as u8))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            module_id: verified.module_id(),
            fn_count,
            fn_table,
            coro_entries,
            fn_states,
            tier1_entries: AtomicU64::new(0),
            compiler: RefCell::new(JitCompilerInner {
                module: Some(jit_module),
                ctx,
                fb_ctx: FunctionBuilderContext::new(),
                sourcemaps: vec![None; fn_count],
                addr_index: Vec::new(),
                compiled_count: 0,
                lazy_compilations: 0,
                compile_time_us: 0,
            }),
        })
    }

    /// 一次性编译模块内全部满足限额的同步与异步函数并返回就绪引擎。
    pub fn compile_all_eager(verified: &VerifiedModule) -> Result<Self, JitCompileError> {
        let eng = Self::new_lazy(verified)?;
        eng.compile_all_internal(verified)?;
        Ok(eng)
    }

    fn fn_table_raw_ptr(&self) -> *const *const u8 {
        // AtomicPtr<u8> 与 *const u8 具有严格相同的 #[repr(transparent)] ABI 布局
        self.fn_table.as_ptr() as *const *const u8
    }

    /// 返回已编译函数在运行期虚拟地址空间中的起始地址（供 `T5` SourceMap 地址反查测试使用）。
    pub fn fn_code_addr(&self, fn_id: usize) -> Option<usize> {
        let p = self
            .fn_table
            .get(fn_id)
            .map(|a| a.load(Ordering::Acquire))
            .filter(|p| !p.is_null())
            .or_else(|| {
                self.coro_entries
                    .get(fn_id)
                    .map(|a| a.load(Ordering::Acquire))
                    .filter(|p| !p.is_null())
            })?;
        Some(p as usize)
    }

    fn compile_one_internal(
        &self,
        verified: &VerifiedModule,
        fn_id: usize,
        is_lazy: bool,
    ) -> Result<bool, JitCompileError> {
        if verified.module_id() != self.module_id {
            return Err(JitCompileError::Backend(
                "CraneliftJitEngine bound to a different VerifiedModule".to_string(),
            ));
        }
        if fn_id >= self.fn_count {
            return Ok(false);
        }
        match FnCompileState::from_u8(self.fn_states[fn_id].load(Ordering::Acquire)) {
            FnCompileState::Compiled => return Ok(true),
            FnCompileState::Ineligible => return Ok(false),
            FnCompileState::Uncompiled => {}
        }

        let m = verified.module();
        if !is_jit_eligible(m, fn_id) {
            self.fn_states[fn_id].store(FnCompileState::Ineligible as u8, Ordering::Release);
            return Ok(false);
        }

        let t0 = Instant::now();
        let mut inner = self.compiler.borrow_mut();
        // 二次检查避免重复编译
        if FnCompileState::from_u8(self.fn_states[fn_id].load(Ordering::Acquire))
            == FnCompileState::Compiled
        {
            return Ok(true);
        }

        let func = &m.functions[fn_id];
        let is_coro = (func.fn_flags & fn_flags::IS_ASYNC) != 0;
        let sym_name = format!("jian_jit_f{fn_id}");

        let (code_ptr, smap) = {
            let InnerSplit {
                module,
                ctx,
                fb_ctx,
            } = inner.split_mut()?;

            let call_conv = module.isa().default_call_conv();
            let ptr_ty = module.target_config().pointer_type();
            let sig = if is_coro {
                build_coro_entry_sig(call_conv, ptr_ty)
            } else {
                build_sync_entry_sig(call_conv, ptr_ty)
            };

            let cl_fid = module
                .declare_function(&sym_name, Linkage::Local, &sig)
                .map_err(|e| JitCompileError::Backend(format!("declare {sym_name}: {e}")))?;

            ctx.clear();
            ctx.func.signature = sig;

            if let Err(err) = lower_jbc_fn_to_cranelift(module, &mut ctx.func, fb_ctx, m, fn_id, is_coro) {
                if matches!(err, JitCompileError::Ineligible(_)) {
                    self.fn_states[fn_id].store(FnCompileState::Ineligible as u8, Ordering::Release);
                    return Ok(false);
                }
                return Err(err);
            }

            module
                .define_function(cl_fid, ctx)
                .map_err(|e| JitCompileError::Backend(format!("define F{fn_id} ({}): {e}", func.name)))?;

            // define_function 完成后、ctx.clear() 前精确提取 Cranelift 0.138 SourceMap（闭环 C-05）
            let base_srcloc = ctx.func.params.base_srcloc();
            let compiled = ctx
                .compiled_code()
                .ok_or_else(|| JitCompileError::Backend(format!("missing compiled code for F{fn_id}")))?;
            let smap = extract_sourcemap_from_compiled(fn_id, func, base_srcloc, compiled);

            module
                .finalize_definitions()
                .map_err(|e| JitCompileError::Backend(format!("finalize F{fn_id}: {e}")))?;

            let ptr = module.get_finalized_function(cl_fid);
            (ptr, smap)
        };

        let start_addr = code_ptr as usize;
        let end_addr = start_addr.saturating_add(smap.code_len as usize);
        let entry_line = func.lookup_line(0);
        inner.sourcemaps[fn_id] = Some(smap);
        inner.addr_index.push(AddrIndexEntry {
            start_addr,
            end_addr,
            fn_id,
            entry_line,
        });
        inner.addr_index.sort_unstable_by_key(|e| e.start_addr);
        inner.compiled_count += 1;
        if is_lazy {
            inner.lazy_compilations += 1;
        }
        inner.compile_time_us = inner
            .compile_time_us
            .saturating_add(t0.elapsed().as_micros() as u64);

        if is_coro {
            self.coro_entries[fn_id].store(code_ptr as *mut u8, Ordering::Release);
        } else {
            self.fn_table[fn_id].store(code_ptr as *mut u8, Ordering::Release);
        }
        self.fn_states[fn_id].store(FnCompileState::Compiled as u8, Ordering::Release);
        Ok(true)
    }

    fn compile_all_internal(&self, verified: &VerifiedModule) -> Result<usize, JitCompileError> {
        if verified.module_id() != self.module_id {
            return Err(JitCompileError::Backend(
                "CraneliftJitEngine bound to a different VerifiedModule".to_string(),
            ));
        }
        let m = verified.module();
        let t0 = Instant::now();
        let mut inner = self.compiler.borrow_mut();

        let mut batch: Vec<(usize, bool, cranelift_module::FuncId, JitSourceMap, u32)> = Vec::new();
        {
            let InnerSplit {
                module,
                ctx,
                fb_ctx,
            } = inner.split_mut()?;

            let call_conv = module.isa().default_call_conv();
            let ptr_ty = module.target_config().pointer_type();
            let sync_sig = build_sync_entry_sig(call_conv, ptr_ty);
            let coro_sig = build_coro_entry_sig(call_conv, ptr_ty);

            for (fn_id, func) in m.functions.iter().enumerate() {
                if FnCompileState::from_u8(self.fn_states[fn_id].load(Ordering::Acquire))
                    != FnCompileState::Uncompiled
                {
                    continue;
                }
                if !is_jit_eligible(m, fn_id) {
                    self.fn_states[fn_id].store(FnCompileState::Ineligible as u8, Ordering::Release);
                    continue;
                }
                let is_coro = (func.fn_flags & fn_flags::IS_ASYNC) != 0;
                let sig = if is_coro { &coro_sig } else { &sync_sig };
                let sym_name = format!("jian_jit_f{fn_id}");
                let cl_fid = module
                    .declare_function(&sym_name, Linkage::Local, sig)
                    .map_err(|e| JitCompileError::Backend(format!("declare {sym_name}: {e}")))?;

                ctx.clear();
                ctx.func.signature = sig.clone();

                if let Err(err) = lower_jbc_fn_to_cranelift(module, &mut ctx.func, fb_ctx, m, fn_id, is_coro) {
                    if matches!(err, JitCompileError::Ineligible(_)) {
                        self.fn_states[fn_id]
                            .store(FnCompileState::Ineligible as u8, Ordering::Release);
                        continue;
                    }
                    return Err(err);
                }

                module
                    .define_function(cl_fid, ctx)
                    .map_err(|e| JitCompileError::Backend(format!("define F{fn_id} ({}): {e}", func.name)))?;
                let base_srcloc = ctx.func.params.base_srcloc();
                let compiled = ctx
                    .compiled_code()
                    .ok_or_else(|| JitCompileError::Backend(format!("missing compiled code for F{fn_id}")))?;
                let smap = extract_sourcemap_from_compiled(fn_id, func, base_srcloc, compiled);
                batch.push((fn_id, is_coro, cl_fid, smap, func.lookup_line(0)));
            }

            if !batch.is_empty() {
                module
                    .finalize_definitions()
                    .map_err(|e| JitCompileError::Backend(format!("finalize batch: {e}")))?;
            }
        }

        let module_ref = inner
            .module
            .as_ref()
            .ok_or_else(|| JitCompileError::Backend("JIT module dropped".to_string()))?;
        let mut finalized_ptrs: Vec<(usize, bool, *const u8, JitSourceMap, u32)> =
            Vec::with_capacity(batch.len());
        for (fn_id, is_coro, cl_fid, smap, entry_line) in batch {
            let ptr = module_ref.get_finalized_function(cl_fid);
            finalized_ptrs.push((fn_id, is_coro, ptr, smap, entry_line));
        }

        for (fn_id, is_coro, code_ptr, smap, entry_line) in finalized_ptrs {
            let start_addr = code_ptr as usize;
            let end_addr = start_addr.saturating_add(smap.code_len as usize);
            inner.sourcemaps[fn_id] = Some(smap);
            inner.addr_index.push(AddrIndexEntry {
                start_addr,
                end_addr,
                fn_id,
                entry_line,
            });
            inner.compiled_count += 1;
            if is_coro {
                self.coro_entries[fn_id].store(code_ptr as *mut u8, Ordering::Release);
            } else {
                self.fn_table[fn_id].store(code_ptr as *mut u8, Ordering::Release);
            }
            self.fn_states[fn_id].store(FnCompileState::Compiled as u8, Ordering::Release);
        }
        inner.addr_index.sort_unstable_by_key(|e| e.start_addr);
        inner.compile_time_us = inner
            .compile_time_us
            .saturating_add(t0.elapsed().as_micros() as u64);
        Ok(inner.compiled_count)
    }
}

struct InnerSplit<'a> {
    module: &'a mut JITModule,
    ctx: &'a mut cranelift_codegen::Context,
    fb_ctx: &'a mut FunctionBuilderContext,
}

impl JitCompilerInner {
    fn split_mut(&mut self) -> Result<InnerSplit<'_>, JitCompileError> {
        let module = self
            .module
            .as_mut()
            .ok_or_else(|| JitCompileError::Backend("JIT module already freed".to_string()))?;
        Ok(InnerSplit {
            module,
            ctx: &mut self.ctx,
            fb_ctx: &mut self.fb_ctx,
        })
    }
}

impl Tier1Engine for CraneliftJitEngine {
    fn fn_state(&self, fn_id: usize) -> FnCompileState {
        self.fn_states
            .get(fn_id)
            .map(|a| FnCompileState::from_u8(a.load(Ordering::Acquire)))
            .unwrap_or(FnCompileState::Ineligible)
    }

    fn ensure_compiled(&self, verified: &VerifiedModule, fn_id: usize) -> Result<bool, String> {
        self.compile_one_internal(verified, fn_id, true)
            .map_err(|e| e.to_string())
    }

    fn compile_all(&self, verified: &VerifiedModule) -> Result<usize, String> {
        self.compile_all_internal(verified)
            .map_err(|e| e.to_string())
    }

    fn execute_sync(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        init_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>> {
        if vm.verified_module().module_id() != self.module_id {
            return Err(Box::new(vm.build_trap_for_fn(
                fn_id,
                VmTrap::HostError("Tier-1 engine bound to a different VerifiedModule".to_string()),
                0,
            )));
        }
        let raw_ptr = self
            .fn_table
            .get(fn_id)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(ptr::null_mut());
        if raw_ptr.is_null() {
            return Err(Box::new(vm.build_trap_for_fn(
                fn_id,
                VmTrap::HostError(format!("JIT sync function F{fn_id} not compiled")),
                0,
            )));
        }
        // SAFETY: `raw_ptr` 为 `self.compiler.module` 按 `build_sync_entry_sig` 定型的合法机器码入口，
        // 生命周期由 `&self` 守护至本次调用返回。
        let entry: JitSyncEntryFn =
            unsafe { std::mem::transmute::<*const u8, JitSyncEntryFn>(raw_ptr as *const u8) };
        self.tier1_entries.fetch_add(1, Ordering::Relaxed);
        invoke_sync_entry(
            self,
            self.module_id,
            entry,
            self.fn_table_raw_ptr(),
            self.fn_count,
            vm,
            fn_id,
            init_args,
            host,
        )
    }

    fn execute_sync_from_reg_window(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        arg_reg_start: usize,
        pslots: usize,
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>> {
        if pslots > MAX_JIT_CALL_ARGS {
            return Err(Box::new(vm.build_trap_for_fn(fn_id, VmTrap::Unreachable, 0)));
        }
        let mut arg_buf = [0u64; MAX_JIT_CALL_ARGS];
        if pslots > 0 {
            let end = arg_reg_start
                .checked_add(pslots)
                .ok_or_else(|| Box::new(vm.build_trap_for_fn(fn_id, VmTrap::Unreachable, 0)))?;
            let slice = vm
                .reg_stack_slice()
                .get(arg_reg_start..end)
                .ok_or_else(|| Box::new(vm.build_trap_for_fn(fn_id, VmTrap::Unreachable, 0)))?;
            arg_buf[..pslots].copy_from_slice(slice);
        }
        self.execute_sync(vm, fn_id, &arg_buf[..pslots], host)
    }

    fn resume_coro_segment(
        &self,
        vm: &mut VmCore,
        f_idx: usize,
        entry_pc: usize,
        reg_base: usize,
        frame_base: usize,
        since_safepoint: u64,
        host: &mut dyn HostHandler,
    ) -> Result<JitCoroSegmentOutcome, Box<VmTrapError>> {
        if vm.verified_module().module_id() != self.module_id {
            return Err(Box::new(vm.build_trap_for_fn(
                f_idx,
                VmTrap::HostError("Tier-1 engine bound to a different VerifiedModule".to_string()),
                entry_pc,
            )));
        }
        let raw_ptr = self
            .coro_entries
            .get(f_idx)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(ptr::null_mut());
        if raw_ptr.is_null() {
            return Err(Box::new(vm.build_trap_for_fn(
                f_idx,
                VmTrap::HostError(format!("JIT coro function F{f_idx} not compiled")),
                entry_pc,
            )));
        }
        // SAFETY: `raw_ptr` 为 `self.compiler.module` 按 `build_coro_entry_sig` 定型的协程分段入口。
        let entry: JitCoroEntryFn =
            unsafe { std::mem::transmute::<*const u8, JitCoroEntryFn>(raw_ptr as *const u8) };
        self.tier1_entries.fetch_add(1, Ordering::Relaxed);
        invoke_coro_entry(
            self,
            self.module_id,
            entry,
            self.fn_table_raw_ptr(),
            self.fn_count,
            vm,
            f_idx,
            entry_pc,
            reg_base,
            frame_base,
            since_safepoint,
            host,
        )
    }

    fn source_map(&self, fn_id: usize) -> Option<JitSourceMap> {
        let inner = self.compiler.borrow();
        inner.sourcemaps.get(fn_id)?.clone()
    }

    fn lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation> {
        let inner = self.compiler.borrow();
        resolve_addr_in_index(&inner.addr_index, &inner.sourcemaps, addr)
    }

    fn stats(&self) -> JitEngineStats {
        let inner = self.compiler.borrow();
        JitEngineStats {
            compiled_functions: inner.compiled_count,
            lazy_compilations: inner.lazy_compilations,
            compile_time_us: inner.compile_time_us,
            tier1_entries: self.tier1_entries.load(Ordering::Relaxed),
            aot_loaded: false,
        }
    }
}
