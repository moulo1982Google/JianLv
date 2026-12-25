//! `cranelift-object` 共用 `--aot` 编译器与 `AotEngine` 运行时引擎（Step 3A §5.1 / §5.4）。
//!
//! 关键不变量：
//! - 100% 复用 `lower_jbc_fn_to_cranelift::<ObjectModule>` 与 `build_host_isa()`（零代码重复）；
//! - 发出 `.jaot` 前强制自检 `validate_aot_object_bytes`，确保每个产物均 100% 符合白名单；
//! - `AotEngine` 实现零编译开销 `Tier1Engine`（`compile_time_us == 0`、`aot_loaded == true`），
//!   复用 `rt_helpers::{invoke_sync_entry, invoke_coro_entry}` 与 `sourcemap::resolve_addr_in_index`。

use crate::abi_ctx::{is_jit_eligible, JitCoroEntryFn, JitSyncEntryFn, MAX_JIT_CALL_ARGS};
use crate::aot_format::{
    decode_aot_artifact, encode_aot_artifact, AotArtifact, AotTargetArch, AotTargetOs,
    CompiledFnRecord, JIAN_AOT_ABI_VERSION,
};
use crate::aot_mem::AotMem;
use crate::aot_obj::validate_aot_object_bytes;
use crate::engine::build_host_isa;
use crate::lower::{build_coro_entry_sig, build_sync_entry_sig, lower_jbc_fn_to_cranelift};
use crate::rt_helpers::{invoke_coro_entry, invoke_sync_entry};
use crate::sourcemap::{extract_sourcemap_from_compiled, resolve_addr_in_index, AddrIndexEntry};
use crate::JitCompileError;
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_module::{Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use jian_vm::jbc::fn_flags;
use jian_vm::jbc_verify::VerifiedModule;
use jian_vm::jit_hook::{
    FnCompileState, JitCoroSegmentOutcome, JitEngineStats, JitSourceMap, ResolvedJitLocation,
    Tier1Engine,
};
use jian_vm::sha256::sha256_bytes;
use jian_vm::vm::{HostHandler, RawRet, VmCore, VmTrap, VmTrapError};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// 构造指定三元组字符串（如 `"x86_64-pc-windows-msvc"` / `"x86_64-unknown-linux-gnu"`）的非 PIC 确定性 AOT ISA。
pub fn build_aot_isa_for_triple(triple: &str) -> Result<Arc<dyn TargetIsa>, JitCompileError> {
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

    let isa_builder = cranelift_codegen::isa::lookup_by_name(triple)
        .map_err(|e| JitCompileError::Backend(format!("lookup target ISA '{triple}' failed: {e}")))?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| JitCompileError::Backend(format!("finish target ISA '{triple}' failed: {e}")))
}

/// 共享 `--aot` 编译器（输出原生 `.o/.obj` 或密封 `JIAN_AOT_V1` `.jaot`）。
pub struct AotCompiler;

impl AotCompiler {
    /// 将已校验 `.jbc` 模块编译为指定目标 ISA 的原生目标文件字节与 `AotArtifact` 元数据。
    pub fn compile_module_for_target(
        verified: &VerifiedModule,
        jbc_sha256: [u8; 32],
        isa: Arc<dyn TargetIsa>,
        target_arch: AotTargetArch,
        target_os: AotTargetOs,
    ) -> Result<AotArtifact, JitCompileError> {
        let m = verified.module();
        let builder = ObjectBuilder::new(isa, "jian_aot", cranelift_module::default_libcall_names())
            .map_err(|e| JitCompileError::Backend(format!("ObjectBuilder::new failed: {e}")))?;
        let mut obj_module = ObjectModule::new(builder);
        let mut ctx = obj_module.make_context();
        let mut fb_ctx = FunctionBuilderContext::new();

        let call_conv = obj_module.isa().default_call_conv();
        let ptr_ty = obj_module.target_config().pointer_type();
        let mut compiled_fns = Vec::new();

        for (fn_id, func) in m.functions.iter().enumerate() {
            if !is_jit_eligible(m, fn_id) {
                continue;
            }
            let is_coro = (func.fn_flags & fn_flags::IS_ASYNC) != 0;
            let sym_name = format!("jian_aot_f{fn_id}");
            let sig = if is_coro {
                build_coro_entry_sig(call_conv, ptr_ty)
            } else {
                build_sync_entry_sig(call_conv, ptr_ty)
            };

            let cl_fid = obj_module
                .declare_function(&sym_name, Linkage::Export, &sig)
                .map_err(|e| JitCompileError::Backend(format!("declare {sym_name}: {e}")))?;

            ctx.clear();
            ctx.func.signature = sig;

            if let Err(err) =
                lower_jbc_fn_to_cranelift(&mut obj_module, &mut ctx.func, &mut fb_ctx, m, fn_id, is_coro)
            {
                if matches!(err, JitCompileError::Ineligible(_)) {
                    continue;
                }
                return Err(err);
            }

            obj_module
                .define_function(cl_fid, &mut ctx)
                .map_err(|e| JitCompileError::Backend(format!("define {sym_name}: {e}")))?;

            let compiled = ctx
                .compiled_code()
                .ok_or_else(|| JitCompileError::Backend("missing compiled code".to_string()))?;
            let smap = extract_sourcemap_from_compiled(
                fn_id,
                func,
                ctx.func.params.base_srcloc(),
                compiled,
            );
            compiled_fns.push(CompiledFnRecord {
                fn_id: fn_id as u32,
                is_coro,
                sym_name,
                code_len: smap.code_len,
                spans: smap.spans,
            });
            ctx.clear();
        }

        let product = obj_module.finish();
        let obj_bytes = product
            .emit()
            .map_err(|e| JitCompileError::Backend(format!("ObjectProduct::emit failed: {e}")))?;

        let artifact = AotArtifact {
            abi_version: JIAN_AOT_ABI_VERSION,
            target_arch,
            target_os,
            jbc_sha256,
            cold_schema_hash: m.cold_schema_hash,
            export_abi_hash: m.export_abi_hash,
            fn_count: m.functions.len() as u32,
            compiled_fns,
            obj_bytes,
        };

        // 发出前自跑一遍跨平台纯安全审计（若目标为支持加载的 x86_64 Windows/Linux 则强制验通过）
        if matches!(
            (target_arch, target_os),
            (AotTargetArch::X86_64, AotTargetOs::Windows | AotTargetOs::Linux)
        ) {
            validate_aot_object_bytes(
                &artifact.obj_bytes,
                artifact.target_arch,
                artifact.target_os,
                &artifact.compiled_fns,
            )?;
        }

        Ok(artifact)
    }

    /// 编译当前宿主平台的标准原生目标文件（`.o` / `.obj`，供 `jian compile --emit obj`）。
    pub fn compile_module_to_object(verified: &VerifiedModule) -> Result<Vec<u8>, JitCompileError> {
        let arch = AotTargetArch::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host arch".to_string()))?;
        let os = AotTargetOs::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host OS".to_string()))?;
        let isa = build_host_isa()?;
        let art = Self::compile_module_for_target(verified, [0u8; 32], isa, arch, os)?;
        Ok(art.obj_bytes)
    }

    /// 编译当前宿主平台的密封 `JIAN_AOT_V1` `.jaot` 字节流（供 `jian compile --emit aot` 与 `build --exe --aot`）。
    pub fn compile_module_to_jaot(
        verified: &VerifiedModule,
        jbc_bytes: &[u8],
    ) -> Result<Vec<u8>, JitCompileError> {
        let arch = AotTargetArch::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host arch".to_string()))?;
        let os = AotTargetOs::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host OS".to_string()))?;
        let isa = build_host_isa()?;
        let jbc_sha = sha256_bytes(jbc_bytes);
        let art = Self::compile_module_for_target(verified, jbc_sha, isa, arch, os)?;
        encode_aot_artifact(&art)
    }
}

/// 零编译启动的 `--aot` 只读可执行原生引擎（实现 `Tier1Engine`）。
pub struct AotEngine {
    module_id: u64,
    _mem: AotMem,
    fn_table: Box<[*const u8]>,
    coro_entries: Box<[*const u8]>,
    fn_states: Box<[FnCompileState]>,
    sourcemaps: Vec<Option<JitSourceMap>>,
    addr_index: Vec<AddrIndexEntry>,
    compiled_count: usize,
    tier1_entries: AtomicU64,
}

// SAFETY: `AotEngine` 仅持有 `Send` 的 `AotMem`（不可变 RX 映射）与只读指针表，指针均指向 `_mem` 内部且随结构体同生死。
unsafe impl Send for AotEngine {}

impl AotEngine {
    /// 经全量 SHA-256、指纹绑定、COFF/ELF 白名单审计与 `W^X` 映射加载 `JIAN_AOT_V1` 产物。
    pub fn load_verified(
        verified: &VerifiedModule,
        jbc_bytes: &[u8],
        aot_bytes: &[u8],
    ) -> Result<Self, JitCompileError> {
        let host_arch = AotTargetArch::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host arch".to_string()))?;
        let host_os = AotTargetOs::host()
            .ok_or_else(|| JitCompileError::AotInvalid("unsupported host OS".to_string()))?;

        let artifact = decode_aot_artifact(aot_bytes)?;
        if artifact.target_arch != host_arch || artifact.target_os != host_os {
            return Err(JitCompileError::AotInvalid(format!(
                "AOT target ({:?}, {:?}) mismatches host ({host_arch:?}, {host_os:?})",
                artifact.target_arch, artifact.target_os
            )));
        }

        let m = verified.module();
        let actual_jbc_sha = sha256_bytes(jbc_bytes);
        if artifact.jbc_sha256 != actual_jbc_sha {
            return Err(JitCompileError::AotInvalid(
                "AOT jbc_sha256 does not match source .jbc".to_string(),
            ));
        }
        if artifact.cold_schema_hash != m.cold_schema_hash {
            return Err(JitCompileError::AotInvalid(
                "AOT cold_schema_hash mismatch".to_string(),
            ));
        }
        if artifact.export_abi_hash != m.export_abi_hash {
            return Err(JitCompileError::AotInvalid(
                "AOT export_abi_hash mismatch".to_string(),
            ));
        }
        if artifact.fn_count as usize != m.functions.len() {
            return Err(JitCompileError::AotInvalid(format!(
                "AOT fn_count {} != module fn_count {}",
                artifact.fn_count,
                m.functions.len()
            )));
        }

        for rec in &artifact.compiled_fns {
            let f = &m.functions[rec.fn_id as usize];
            let mod_is_coro = (f.fn_flags & fn_flags::IS_ASYNC) != 0;
            if rec.is_coro != mod_is_coro {
                return Err(JitCompileError::AotInvalid(format!(
                    "AOT is_coro mismatch for fn_id={}",
                    rec.fn_id
                )));
            }
        }

        // 纯安全 COFF/ELF 白名单审计 -> 薄层 W^X RW -> relocate -> RX 装载
        let plan = validate_aot_object_bytes(
            &artifact.obj_bytes,
            artifact.target_arch,
            artifact.target_os,
            &artifact.compiled_fns,
        )?;
        let mem = AotMem::from_validated_image(&plan)?;

        let fn_count = m.functions.len();
        let mut fn_table = vec![ptr::null::<u8>(); fn_count].into_boxed_slice();
        let mut coro_entries = vec![ptr::null::<u8>(); fn_count].into_boxed_slice();
        let mut fn_states = vec![FnCompileState::Ineligible; fn_count].into_boxed_slice();
        let mut sourcemaps = vec![None; fn_count];
        let mut addr_index = Vec::with_capacity(plan.functions.len());

        for rf in &plan.functions {
            let fid = rf.fn_id as usize;
            let code_ptr = mem.ptr_at(rf.image_offset).ok_or_else(|| {
                JitCompileError::AotInvalid(format!("invalid image_offset for fn_id={fid}"))
            })?;
            if rf.is_coro {
                coro_entries[fid] = code_ptr;
            } else {
                fn_table[fid] = code_ptr;
            }
            fn_states[fid] = FnCompileState::Compiled;
            let func = &m.functions[fid];
            sourcemaps[fid] = Some(JitSourceMap {
                fn_id: rf.fn_id,
                fn_name: func.name.clone(),
                file: func.file.clone(),
                code_len: rf.code_len,
                spans: rf.spans.clone(),
            });
            let start_addr = code_ptr as usize;
            let end_addr = start_addr + rf.code_len as usize;
            addr_index.push(AddrIndexEntry {
                start_addr,
                end_addr,
                fn_id: fid,
                entry_line: func.lookup_line(0),
            });
        }
        addr_index.sort_by_key(|e| e.start_addr);

        Ok(Self {
            module_id: verified.module_id(),
            _mem: mem,
            fn_table,
            coro_entries,
            fn_states,
            sourcemaps,
            addr_index,
            compiled_count: plan.functions.len(),
            tier1_entries: AtomicU64::new(0),
        })
    }

    /// 返回指定已加载 AOT 函数的运行期绝对起始地址（供 `T5-01` 地址反查测试使用）。
    pub fn fn_code_addr(&self, fn_id: usize) -> Option<usize> {
        let p = self
            .fn_table
            .get(fn_id)
            .copied()
            .filter(|p| !p.is_null())
            .or_else(|| {
                self.coro_entries
                    .get(fn_id)
                    .copied()
                    .filter(|p| !p.is_null())
            })?;
        Some(p as usize)
    }
}

impl Tier1Engine for AotEngine {
    fn fn_state(&self, fn_id: usize) -> FnCompileState {
        self.fn_states
            .get(fn_id)
            .copied()
            .unwrap_or(FnCompileState::Ineligible)
    }

    fn ensure_compiled(&self, verified: &VerifiedModule, fn_id: usize) -> Result<bool, String> {
        if verified.module_id() != self.module_id {
            return Err("AotEngine bound to a different VerifiedModule".to_string());
        }
        Ok(self.fn_state(fn_id) == FnCompileState::Compiled)
    }

    fn compile_all(&self, verified: &VerifiedModule) -> Result<usize, String> {
        if verified.module_id() != self.module_id {
            return Err("AotEngine bound to a different VerifiedModule".to_string());
        }
        Ok(self.compiled_count)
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
            .copied()
            .unwrap_or(ptr::null());
        if raw_ptr.is_null() {
            return Err(Box::new(vm.build_trap_for_fn(
                fn_id,
                VmTrap::HostError(format!("AOT sync function F{fn_id} not compiled")),
                0,
            )));
        }
        self.tier1_entries.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `raw_ptr` 指向经 `AotMem` 以 `W^X` 装载的 `build_sync_entry_sig` 只读可执行原生函数，存活期覆盖整个 `self`。
        let entry: JitSyncEntryFn = unsafe { std::mem::transmute(raw_ptr) };
        invoke_sync_entry(
            self,
            self.module_id,
            entry,
            self.fn_table.as_ptr(),
            self.fn_table.len(),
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
            let regs = vm.reg_stack_slice();
            let end = arg_reg_start
                .checked_add(pslots)
                .filter(|&e| e <= regs.len())
                .ok_or_else(|| Box::new(vm.build_trap_for_fn(fn_id, VmTrap::StackOverflow, 0)))?;
            arg_buf[..pslots].copy_from_slice(&regs[arg_reg_start..end]);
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
            .copied()
            .unwrap_or(ptr::null());
        if raw_ptr.is_null() {
            return Err(Box::new(vm.build_trap_for_fn(
                f_idx,
                VmTrap::HostError(format!("AOT coro function F{f_idx} not compiled")),
                entry_pc,
            )));
        }
        self.tier1_entries.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `raw_ptr` 指向经 `AotMem` 以 `W^X` 装载的 `build_coro_entry_sig` 只读可执行原生函数，存活期覆盖整个 `self`。
        let entry: JitCoroEntryFn = unsafe { std::mem::transmute(raw_ptr) };
        invoke_coro_entry(
            self,
            self.module_id,
            entry,
            self.fn_table.as_ptr(),
            self.fn_table.len(),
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
        self.sourcemaps.get(fn_id).and_then(|s| s.clone())
    }

    fn lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation> {
        resolve_addr_in_index(&self.addr_index, &self.sourcemaps, addr)
    }

    fn stats(&self) -> JitEngineStats {
        JitEngineStats {
            compiled_functions: self.compiled_count,
            lazy_compilations: 0,
            compile_time_us: 0,
            tier1_entries: self.tier1_entries.load(Ordering::Relaxed),
            aot_loaded: true,
        }
    }
}
