# Step 3A（`v0.4.0` Phase 1）设计与测试用例规格书：全量 Tier-1 Cranelift JIT、共用 `--aot`、SourceMap、协程分段恢复与 L2/L4 捕虫网

> **文档状态**：Rev.2（已闭环 `Gemini Carbon (High)` 第一阶段独立对抗评审全部 5 项 Critical、5 项 Major 与 2 项 Minor，待复审定稿）  
> **基准提交**：`bf95f11`（`v0.3.0` Step 2B 全量收官）  
> **对应路线图**：[`docs/roadmap-to-1.0.md`](../roadmap-to-1.0.md) §1.1、§1.2（支柱 6–7）、§1.4、§2.3  
> **协作约束**：[`AGENTS.md`](../../AGENTS.md)（零硬编码诊断、四 Crate 隔离、双阶段独立审卷、发版覆盖率门禁）

---

## 1. 目标定位、Step 3A/3B 切分与架构红线

### 1.1 Step 3 拆段边界（聚焦后端与运行期，零语法膨胀）

按 [`docs/roadmap-to-1.0.md`](../roadmap-to-1.0.md) §2.3，Step 3（`v0.4.0`）拆分为两段顺序交付，避免后端编译器与语言前端同时大改导致排错面失控：

| 阶段 | 核心交付范围 | 明确不做的事 |
| :--- | :--- | :--- |
| **Step 3A（本规格书）** | 全量 `Tier-1 Cranelift JIT`（132/132 `.jbc` v0.2 全指令覆盖、按函数懒编译、后台预编译接口、无栈协程分段 JIT 恢复）、`cranelift-object` 共用 `--aot`（`--emit obj` / `--emit aot` / `build --exe --aot` + 跨平台纯安全审计 + `W^X` 加载器）、Cranelift 原生 `JitSourceMap` 双向回溯、**L2 百万轮 Tier-0 vs Tier-1 差分模糊与自动最小复现缩减器**、**L4 Miri 洁净验证 + Counting Allocator 冷路径零堆分配实锤 + B1/B2/B3/`quant_core` 达 `rustc -O` `>= 70%` 基准门禁** | 不修改 `.jian` 语言语法；不改 `.jbc` v0.2 二进制格式；不提前实现 Step 4 在线热更与 `std::hot` GC |
| **Step 3B（下一阶段）** | 极简 `trait`（强制 `uses [...]` 上限子集律、禁效应多态）、惰性 `Iterator`（`next` 锁死 `uses []`、`#[must_use]` 告警）、白名单 `@derive(Eq, Clone, Debug, Bytes, Json)`、VM 纯算沙盒 `const fn`、`embed_bytes`/`embed_str`、零配置幂等 `jian fmt` | 不重复改动已冻结的 `Tier1Engine` / `JitVmCtx` / `JIAN_AOT_V1` ABI |

### 1.2 四 Crate 隔离、依赖清单与零回归铁律

1. **严格隔离边界不变**：
   - `crates/jian-vm`（零外部依赖）、`crates/jian-core`（仅依赖 `jian-vm`）与根包 `jian` 继续强制 **`#![forbid(unsafe_code)]`**，禁止引入任何 Cranelift 或第三方依赖；
   - 全 Workspace 仅 `crates/jian-jit`（经根包可选特性 `jit` 接入）允许引入 Cranelift 与最小 `unsafe` 边界，并强制 `#![deny(unsafe_op_in_unsafe_fn)]`；
   - **`crates/jian-jit/Cargo.toml` 新增依赖清单**：
     - `cranelift-object = "0.138"`（与现有 `cranelift-* = "0.138"` 对齐）；
     - `object`（版本与 `cranelift-object 0.138` 锁定的同主版本一致，仅启用 `default-features = false, features = ["read_core", "elf", "coff"]` 供跨平台纯安全只读审计与重定位解析）；
     - 平台虚拟页 `W^X` 绑定（仅 `crates/jian-jit/src/aot_mem.rs` 约 50 行使用，复用 `Cargo.lock` 既有依赖）：Unix 侧 `libc`，Windows 侧最小 `extern "system"` 声明 `VirtualAlloc` / `VirtualProtect` / `VirtualFree` / `FlushInstructionCache` / `GetCurrentProcess`（零新增重型 Win32 Crate）；
   - 无 `jit` 特性构建 100% 零 Cranelift 依赖编译通过，B4 默认 Tier-0 `.jbc` 冷启动守住 `< 10 ms` 红线。
2. **`.jbc` v0.2 零破坏性改动与向后兼容**：
   - Step 3A 不修改 `.jbc` v0.1/v0.2 线格式与 6 阶段强制校验器，Tier-1 JIT 与 `--aot` 唯一合法输入为 `&VerifiedModule`；
   - Step 2B 的 `JitSmokeEngine` 及 `crates/jian-jit/tests/step2b_jit_smoke.rs`（`T5-01..10`）全部保持源码与行为兼容通过。

---

## 2. 零 `unsafe` 跨 Crate 桥接协议与重入安全分层模型（闭环 C-01 / M-03 / M-04）

### 2.1 `crates/jian-vm/src/jit_hook.rs`（纯安全运行期接口，全程 `&self` 无 `&mut` 别名）

`crates/jian-vm/src/vm.rs` 将 `RawRet` 提升为 `pub` 并派生 `Clone, Copy, Debug, PartialEq, Eq`，并将虚拟机核心运行状态拆分为 `pub struct VmCore`（承载 `module`/`fast_fns`/`config`/`cold_mem`/`stack_mem`/`reg_stack`/`strings`/`handler_nodes`/`coro_pool`/`hot_counters`/`stats`），外层 `pub struct Vm { core: VmCore, tier1: Option<Box<dyn Tier1Engine>> }` 保持全部既有公开 API 100% 源码兼容。

核心设计：**`Tier1Engine` 全部执行与按需编译方法接收 `&self`（而非 `&mut self`）**，通过结构体字段级拆分借用将 `&mut self.core` 与 `self.tier1.as_deref()` 同时传入内层执行路径，彻底消灭 `Option::take()` 导致的重入丢失引擎与双 `&mut` Stacked Borrows UB：

```rust
/// 虚拟机分层执行策略（配置于 VmConfig::exec_tier）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionTier {
    /// 纯 Tier-0 解释器（0ms 启动，零 JIT 编译开销，默认用于 --backend vm 与无 jit 特性构建）
    Tier0,
    /// 分层懒 JIT：以 Tier-0 0ms 启动，函数调用热度达 hot_threshold 时按需编译该单函数并原地升级
    Tiered { hot_threshold: u64 },
    /// 预热急切模式：入口即全量编译或直接执行 AOT 原生码（--backend jit / --aot / 服务端冷核）
    JitEager,
}

/// 单个编译函数内一段连续机器码区间到 `.jbc` PC 与源码行号的映射。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePcSpan {
    /// 相对于该函数机器码起始地址的字节偏移区间 `[native_start, native_end)`
    pub native_start: u32,
    pub native_end: u32,
    /// 对应 `.jbc` 指令索引
    pub jbc_pc: u32,
    /// 经 `JbcFunc::lookup_line(jbc_pc)` 解析后的 1-based 源码行号（无表为 0）
    pub source_line: u32,
}

/// 单函数的硬件精确 JIT/AOT SourceMap（支持 O(log N) 二分查询与序列化）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitSourceMap {
    pub fn_id: u32,
    pub fn_name: String,
    pub file: String,
    pub code_len: u32,
    pub spans: Vec<NativePcSpan>,
}

/// 由原生机器码绝对地址反查得到的完整源码定位。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedJitLocation {
    pub fn_id: u32,
    pub fn_name: String,
    pub file: String,
    pub native_offset: u32,
    pub jbc_pc: u32,
    pub source_line: u32,
}

/// 无栈协程分段 JIT 执行结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitCoroSegmentOutcome {
    /// 协程当前帧正常返回（`Ret`/`RetI128`/`RetVoid`），携带最新 `since_safepoint` 供父帧延续计费
    Returned { ret: RawRet, since_safepoint: u64 },
    /// 推进至 `pc` 处的 `AwaitEffect` 或 `AwaitCall`，全部寄存器已回写 `reg_stack`，
    /// `since_safepoint` 已含 `pc` 之前全部指令步数（不含 `pc` 本身）
    SuspendAtAwait { pc: usize, since_safepoint: u64 },
}

/// 单个函数的编译状态三态（防超限函数反复重试编译）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FnCompileState {
    Uncompiled = 0,
    Compiled = 1,
    Ineligible = 2,
}

/// Tier-1 引擎运行与编译观测计数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitEngineStats {
    pub compiled_functions: usize,
    pub lazy_compilations: u64,
    pub compile_time_us: u64,
    pub tier1_entries: u64,
    pub aot_loaded: bool,
}

/// 供 `jian-jit`（JIT 与 AOT 引擎）实现的纯安全 Tier-1 后端接口（全方法 `&self` 支持任意深度安全重入）。
pub trait Tier1Engine: Send {
    /// 查询 `fn_id` 编译状态（`Uncompiled` / `Compiled` / `Ineligible`）。
    fn fn_state(&self, fn_id: usize) -> FnCompileState;
    /// 按需编译指定函数（幂等）；不适合 JIT 时记为 `Ineligible` 并返回 `Ok(false)`。
    fn ensure_compiled(&self, verified: &VerifiedModule, fn_id: usize) -> Result<bool, String>;
    /// 编译模块内所有符合限额的函数（供 `JitEager` / 预热使用）。
    fn compile_all(&self, verified: &VerifiedModule) -> Result<usize, String>;
    /// 执行单个同步函数入口（入参由调用方切片提供，用于顶层 `Vm::call` / `call_raw`）。
    fn execute_sync(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        init_args: &[u64],
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>>;
    /// 执行单个同步函数子调用（直接从 `vm.reg_stack[arg_reg_start..arg_reg_start+pslots]` 零堆拷贝实参，
    /// 彻底消除 `exec_subcall` 同时借用 `&mut VmCore` 与 `&vm.reg_stack` 的借用冲突）。
    fn execute_sync_from_reg_window(
        &self,
        vm: &mut VmCore,
        fn_id: usize,
        arg_reg_start: usize,
        pslots: usize,
        host: &mut dyn HostHandler,
    ) -> Result<RawRet, Box<VmTrapError>>;
    /// 执行无栈协程当前活跃帧的一段原生代码，从 `entry_pc` 与 `since_safepoint` 起跑，
    /// 直至返回、陷阱或命中 `Await*`。
    #[allow(clippy::too_many_arguments)]
    fn resume_coro_segment(
        &self,
        vm: &mut VmCore,
        f_idx: usize,
        entry_pc: usize,
        reg_base: usize,
        frame_base: usize,
        since_safepoint: u64,
        host: &mut dyn HostHandler,
    ) -> Result<JitCoroSegmentOutcome, Box<VmTrapError>>;
    /// 查询指定函数的 SourceMap。
    fn source_map(&self, fn_id: usize) -> Option<JitSourceMap>;
    /// 按运行时原生机器码绝对地址反查源码位置（O(log N)）。
    fn lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation>;
    /// 返回统计信息。
    fn stats(&self) -> JitEngineStats;
}
```

> **内部可变性安全不变量**：`CraneliftJitEngine` 仅在 `ensure_compiled(&self)` / `compile_all(&self)` 内部短时 `RefCell::borrow_mut()` 持有 `JitCompilerInner`（纯 CPU IR 编译与 `finalize_definitions()`，绝不回调 `VmCore` 或 `HostHandler`），在写完定长 `Box<[AtomicPtr<u8>]>` 函数指针表与 `Box<[AtomicU8]>` 状态表后**立即释放 `RefMut`**。所有运行期机器码执行、重入 `EffectCall`/`with` 处理器、子调用懒升级均只持 `&self`，彻底杜绝 `RefCell` 重入冲突与 Stacked Borrows 双 `&mut` UB。`RefCell<T>` 在 `T: Send` 时天然满足 `Send`，故 `CraneliftJitEngine: Send` 严密成立。

### 2.2 `Vm` 分层调度、子调用升级与冷路径零堆分配入口（闭环 M-04）

1. **`Vm` 挂载接口**：
   - `VmConfig` 新增 `pub exec_tier: ExecutionTier`（默认 `ExecutionTier::Tier0`）；
   - `Vm` 新增 `attach_tier1(&mut self, engine: Box<dyn Tier1Engine>, tier: ExecutionTier)`、`detach_tier1(&mut self) -> Option<Box<dyn Tier1Engine>>`、`tier1_stats(&self) -> Option<JitEngineStats>`、`tier1_source_map(&self, fn_id: usize) -> Option<JitSourceMap>`、`lookup_native_addr(&self, addr: usize) -> Option<ResolvedJitLocation>`；
   - 挂载 `ExecutionTier::Tiered { .. }` 时自动启用内部热计数递增（无需调用方手动额外打开 `enable_hot_counters`）。
2. **全调用点统一分层升级规则**：
   - 全部 5 处函数分发点——`VmCore::exec_fn_dispatch`、`exec_subcall`、`exec_subcall_wide`、`vm_coro.rs::drive_coro` 的同步 `0xA0 (Call)` 与 `jit_rt_call_fallback`——共享同一内联辅助函数 `try_dispatch_tier1`：
     - `Tier0` 或 `tier1.is_none()`：零额外开销直接走 Tier-0；
     - `JitEager`：若 `fn_state(f_idx) == Compiled` 直接走 Tier-1；若 `Uncompiled` 先调 `ensure_compiled`；`Ineligible` 走 Tier-0；
     - `Tiered { hot_threshold }`：若 `fn_state(f_idx) == Compiled` 直接走 Tier-1；若 `fn_state(f_idx) == Uncompiled`，递增 `hot_counters[f_idx]`，一旦 `hot_counters[f_idx] >= hot_threshold` 调 `ensure_compiled`（编译成功立刻原地升级进入 Tier-1；不适合 JIT 则标记 `Ineligible`，后续调用永久跳过不再重试）；
   - 协程 `drive_coro` 在每次迭代推进协程帧 `f_idx` 时亦按同一 `Tiered` / `JitEager` 策略决定是否编译并调用 `resume_coro_segment`。
3. **零堆分配冷路径（同时覆盖 `Vm::call` 与 `Vm::call_raw`）**：
   - **改造 `Vm::call`**：彻底移除首行 `let param_tys: Vec<RegTy> = f.reg_types[..pslots].to_vec();`（改为直接索引借用 `self.core.module.module().functions[f_idx].reg_types[i]`），并对 `pslots <= 16` 使用栈定长数组 `[u64; 16]` 存放实参，使标量与 `VmArg::ColdView(&ColdHandle)` 的常规 `Vm::call` 本身在 Tier-0 / Tier-1 / AOT 三端全部实现 **0 堆分配**；
   - **新增 `Vm::call_raw` 与 `Vm::call_by_name_raw`**：
     - 显式前置安全校验：① `fn_id < functions.len()`；② 拒绝 `IS_ASYNC` 与 `has_sret`；③ `raw_args.len() == pslots`；④ 按每个形参 `RegTy` 严格校验/规范化：`Bool` 必为 `0 | 1`、`Str` 必满足 `h < strings.len()`、窄整数按 `IntWidth` 校验规范符号扩展/零扩展位、`StateView(lid)` 必落入已验证 `cold_mem` 合法偏移与对齐（拒绝未验证 `MutPtr`/`ConstPtr`/`Slice` 原始注入），不合规则返回 `VmTrap::HostError`，杜绝任意裸整数绕过类型安全。
4. **单源原语复用**：
   - `crates/jian-vm/src/abi.rs` 补充 `OPT_SLICE_NONE`、`encode_slice`、`decode_slice` 为唯一真源；
   - `crates/jian-vm/src/vm.rs` 将窄位宽/方法/`I128`/结构相等/`FixedStr`/`RingBuf`/`EffectCall`/`PushHandler`/`PopHandler` 纯运行期内核以 `pub` 方法暴露于 `VmCore`，供 `jian-jit` 的 `rt_helpers.rs` 直接复用，保证 100% 语义单源。

---

## 3. 共享 `Jbc -> Cranelift IR` 全量降级器（132/132 Opcode 全覆盖）

### 3.1 统一泛型翻译器签名（JIT 与 `--aot` 零代码重复）

`crates/jian-jit/src/lower.rs` 暴露唯一泛型降级入口：

```rust
pub fn lower_jbc_fn_to_cranelift<M: cranelift_module::Module>(
    cl_module: &mut M,
    cl_func: &mut cranelift_codegen::ir::Function,
    fb_ctx: &mut FunctionBuilderContext,
    jbc_mod: &JbcModule,
    fn_id: usize,
    is_coro_mode: bool,
) -> Result<(), JitCompileError>
```

- `CraneliftJitEngine`（`M = JITModule`）与 `AotCompiler`（`M = ObjectModule`）100% 调用同一函数；
- 两者共享完全一致的 Cranelift ISA 设置：`opt_level = "speed"`、**`is_pic = false`**、`use_colocated_libcalls = false`、`enable_probestack = true`、`probestack_strategy = "inline"`（闭环 C-04）。

### 3.2 `#[repr(C)] JitVmCtx`、`#[repr(C)] JitRtTable` 与防 UB 铁律（闭环 C-01 / C-02 / C-03 / M-01 / M-02）

```rust
/// 统一执行返回码。
pub const EXEC_OK: u32 = 0;
pub const TRAP_INT_OVERFLOW: u32 = 1;
pub const TRAP_FIXED_OVERFLOW: u32 = 2;
pub const TRAP_DIV_BY_ZERO: u32 = 3;
pub const TRAP_INDEX_OUT_OF_BOUNDS: u32 = 4;
pub const TRAP_OUT_OF_FUEL: u32 = 5;
pub const TRAP_REQUIRES_VIOLATION: u32 = 6;
pub const TRAP_ENSURES_VIOLATION: u32 = 7;
pub const TRAP_REFINEMENT_VIOLATION: u32 = 8;
pub const TRAP_UNREACHABLE: u32 = 9;
pub const TRAP_STACK_OVERFLOW: u32 = 10;
pub const TRAP_HOST_ERROR: u32 = 11;
pub const TRAP_COLD_SCHEMA_MISMATCH: u32 = 12;
pub const TRAP_CORO_POOL_EXHAUSTED: u32 = 13;
/// 仅协程分段执行模式返回：全部寄存器已回写 `reg_stack`、`coro_since_safepoint` 已刷新、停在 `suspend_pc`。
pub const EXEC_SUSPEND_AWAIT: u32 = 0xFFFF_FFFE;

/// 运行时辅助函数指针表（全部经 `ctx.rt_table` 间接调用，使 cranelift-object 产物拥有 0 个外部 C 符号重定位）。
#[repr(C)]
pub struct JitRtTable {
    pub mul_price_qty_slow: extern "C" fn(*mut JitVmCtx, i64, i64, u32) -> i64,
    pub mul_fixed_bps_slow: extern "C" fn(*mut JitVmCtx, i64, i64, u32) -> i64,
    /// `FixedFromInt (0x1D)`：将 `Option<Fixed>`（Some/None）写入 `dst_ptr` 栈槽，绝不抛陷阱。
    pub fixed_from_int_write: extern "C" fn(*mut JitVmCtx, u64, i64, u32, u32) -> u32,
    pub narrow_or_method_op: extern "C" fn(*mut JitVmCtx, u32, u64, u64, u64, *mut u64, u32) -> u32,
    pub i128_op: extern "C" fn(*mut JitVmCtx, u32, *const u64, *mut u64, u32) -> u32,
    pub cmp_eq_op: extern "C" fn(*mut JitVmCtx, u32, u64, u64, u32, *mut u64, u32) -> u32,
    pub zero_stack_range: extern "C" fn(*mut JitVmCtx, usize, usize, u32) -> u32,
    pub copy_bytes: extern "C" fn(*mut JitVmCtx, u64, u64, u32, u32) -> u32,
    pub container_op: extern "C" fn(*mut JitVmCtx, u32, *const u64, *mut u64, u32) -> u32,
    pub call_fallback: extern "C" fn(*mut JitVmCtx, u32, *const u64, *mut u64, u32) -> u32,
    pub effect_call: extern "C" fn(*mut JitVmCtx, u32, *const u64, u32, *mut u64, u32) -> u32,
    pub push_handler: extern "C" fn(*mut JitVmCtx, u32, *const u64, u32, u32) -> u32,
    pub pop_handler: extern "C" fn(*mut JitVmCtx, u32) -> u32,
    /// 打包返回 `(saved_handler_len: u32) << 32 | saved_active_handler_plus1: u32`
    pub save_handler_mark: extern "C" fn(*mut JitVmCtx, *mut u64) -> u32,
    /// 同时恢复 `handler_nodes.truncate(saved_len)` 与精确 `active_handler`（保全非重入屏蔽不变量）
    pub restore_handler_mark: extern "C" fn(*mut JitVmCtx, u64) -> u32,
    /// 冷路径陷阱传播：若 `bridge.pending_trap` 尚空则先按 `ctx.trap_*` 物化最内层帧，再追加 `(caller_fn_id, call_pc)` 帧。
    pub append_trap_frame: extern "C" fn(*mut JitVmCtx, u32, u32),
}

/// Tier-0 / Tier-1 / AOT 共享执行上下文（`#[repr(C)]`）。
#[repr(C)]
pub struct JitVmCtx {
    pub cold_ptr: *const u8,
    pub cold_len: usize,
    pub stack_ptr: *mut u8,
    pub stack_len: usize,
    pub stack_top: usize,
    pub reg_ptr: *mut u64,
    pub reg_len: usize,
    pub strings_len: usize,
    pub fn_table_ptr: *const *const u8,
    pub fn_table_len: usize,
    pub rt_table: *const JitRtTable,
    pub hot_counters_ptr: *mut u64,
    pub hot_counters_len: usize,
    pub call_depth: u32,
    pub max_call_depth: u32,
    pub check_fuel: u8,
    pub enable_hot_counters: u8,
    pub _pad0: [u8; 2],
    pub fuel_remaining: u64,
    pub fuel_limit: u64,
    /// 协程分段执行跨段延续的 `since_safepoint`（闭环 C-03）
    pub coro_since_safepoint: u64,
    pub trap_code: u32,
    pub trap_pc: u32,
    pub trap_fn_id: u32,
    pub suspend_pc: u32,
    pub trap_aux0: u64,
    pub trap_aux1: u64,
    /// 指向栈上 `JitBridgeState`（仅存裸指针 `vm_ptr: *mut VmCore`、`tier1_ptr: *const dyn Tier1Engine`、
    /// `host_ptr: *mut dyn HostHandler` 与 `pending_trap: Option<Box<VmTrapError>>`）
    pub bridge_ptr: *mut std::ffi::c_void,
}
```

**Rust 内存模型与 FFI 防 UB 五条铁律**：
1. **`JitBridgeState` 全裸指针 + 严格刷新顺序（闭环 M-01）**：`JitBridgeState` 不存 `&mut VmCore` 引用，仅存 `vm_ptr: *mut VmCore`、`tier1_ptr: *const dyn Tier1Engine`、`host_ptr: *mut dyn HostHandler` 及 `pending_trap: Option<Box<VmTrapError>>`。每次 `jit_rt_*` 在独立内层块 `{ let vm = unsafe { &mut *bridge.vm_ptr }; ... }` 完成标量同步与操作并**结束 `&mut VmCore` 生命周期后**，再从 `(*bridge.vm_ptr)` 重新派生并写回 `ctx.{cold_ptr, cold_len, stack_ptr, stack_len, reg_ptr, reg_len, strings_len, hot_counters_ptr, hot_counters_len}`。生成的 Cranelift IR 严禁跨任何 `rt_table` 或 `Call` 缓存 `stack_ptr`/`cold_ptr`/`strings_len`。
2. **叶子陷阱 vs 传播陷阱双出口（闭环 C-01）**：
   - `leaf_trap_block(code, pc)`：由本帧指令原生触发陷阱时进入；写 `ctx.trap_code = code`、`ctx.trap_fn_id = this_fn_id`、`ctx.trap_pc = pc`，归还本帧资源后返回 `code`；
   - `propagate_trap_block(code, call_pc)`：由 `Call` 或 `rt_table` 返回非 `EXEC_OK` 时进入；**绝不覆写 `ctx.trap_fn_id`/`ctx.trap_pc`**，而是调用 `rt_table.append_trap_frame(ctx, this_fn_id, call_pc)` 将本帧追加到 `bridge.pending_trap`，归还本帧资源后原样向上返回 `code`。由此保证 `HostError(String)`、`ColdSchemaMismatch(String)` 与任意深度交错 `Tier-0 <-> Tier-1 <-> with` 回溯 100% 无损。
3. **无 Panic + FFI 展开防火墙（闭环 M-01）**：全部 `jit_rt_*` 内部严禁依赖 `catch_unwind` 掩盖逻辑错，一律用 `checked_*`/`.get()` 零 panic 返回陷阱码；顶层 `std::panic::catch_unwind(AssertUnwindSafe(...))` 仅作为下游 `panic = "unwind"` 宿主回调的 FFI 展开防火墙（注意根 `Cargo.toml` `[profile.release]` 为 `panic = "abort"`，任何宿主 panic 防火墙单测均须标注 `#[cfg(panic = "unwind")]`）。
4. **写操作双锁（Fail-Closed Write Barrier）**：所有写入指令严检 `region == REGION_STACK && end_off <= ctx.stack_len`，对 `REGION_COLD` 或越界写企图立即陷阱 `TRAP_UNREACHABLE`。
5. **零隐式 `LibCall` 拷贝与重叠安全（闭环 C-04）**：内联 `ZeroMem`（`<= 64B`）采用显式展开 `store 0`；内联 `CopyBytes`（`<= 64B`）采用显式**先全部读入 SSA 寄存器、再全部写出**的两阶段展开（100% 满足 `memmove` 同区重叠语义且 0 外部 `memcpy`/`memset` 符号）；`> 64B` 统一走 `rt_table.{zero_stack_range, copy_bytes}`。

### 3.3 全部 132 条 `.jbc` v0.2 指令降级矩阵（闭环 C-02 / C-03 / M-02）

| 指令族 | 指令清单（共 132 条） | 降级实现方式 | 语义与性能关键锁点 |
| :--- | :--- | :--- | :--- |
| **1. 常量/搬运/协变（11）** | `Nop`, `Mov`, `MovI128`, `ConstBool`, `ConstI32Sign`, `ConstU32Zero`, `Const64`, `ConstI128`, `ConstStr`, `AsConstPtr`, `AsStateView` | **100% 原生内联 IR** | `ConstStr` 校验 `idx < ctx.strings_len`；`ConstI128` 拆 `(lo, hi)` 写 `dst`/`dst+1` |
| **2. 64 位整数与定点热算术（14）** | `AddI64`, `SubI64`, `MulI64`, `DivI64`, `RemI64`, `NegI64`, `AddU64`, `SubU64`, `MulU64`, `DivU64`, `RemU64`, `MulPriceQty`, `MulFixedBps`, `FixedFromInt` | 除 `FixedFromInt`（写 `Option<Fixed>` 栈槽，内联或走 `rt_table.fixed_from_int_write`，溢出写 `None` 绝不陷阱）外，其余 **100% 原生内联热路径**（`MulPriceQty`/`MulFixedBps` 128 位慢路径回退 `rt_table`） | 严格区分 `aux=0` (`TRAP_INT_OVERFLOW`) 与 `aux=1` (`TRAP_FIXED_OVERFLOW`)；`MulFixedBps` 内联 `imul`+`smulhi` 64 位快速 `sdiv 10_000`；`MulPriceQty` 内联 `ub <= 184_467_440_736` 无 `__divti3` 快速路径；`Div`/`Rem` 零除与 `MIN/-1` 零 SIGFPE |
| **3. 窄位宽/方法/I128/转换（13）** | `IntBinNarrow`, `IntNegNarrow`, `IntMethod`, `IntCheckedBin`, `IntCheckedAbs`, `I128Bin`, `I128Neg`, `I128Cmp`, `I128Method`, `I128CheckedBin`, `I128CheckedAbs`, `IntWiden`, `IntTryNarrow` | `IntWiden`/`I128Cmp` 内联 IR；其余经 `rt_table.{narrow_or_method_op, i128_op}` 调 `jian-vm` 单源实现 | 有符号窄整数符号扩展至 `i64`，无符号窄整数零扩展至 `u64`（与 `vm.rs::encode_i128_for_width` 100% 一致） |
| **4. 布尔/比较/结构相等（9）** | `NotBool`, `CmpBool`, `CmpI64`, `CmpU64`, `CmpNarrow`, `StrEq`, `SliceEq`, `OptSliceEq`, `AggEq` | 前 5 条**原生内联 IR**；后 4 条经 `rt_table.cmp_eq_op` 调 `jian-vm` 单源实现 | `AggEq` 遵循 `POD_BITWISE_EQ`、`CONTAINS_STR`、`CONTAINS_RINGBUF` 逻辑 FIFO 与和类型活跃变体语义 |
| **5. 控制流与超指令（18）** | `Jmp`, `BrIfTrue`, `BrIfFalse`, `JmpIf*I64`(6), `JmpIf*U64`(6), `LoopIncLtI64`, `LoopIncLtU64`, `JumpTable` | **100% 原生内联 IR**（`JumpTable` 用 Cranelift `br_table` + 越界跳 `leaf_trap_block(TRAP_UNREACHABLE, pc)`） | 基本块内按 `last_accounted_pc` 精确切分步数；所有被采取的回边（`target <= pc`，含 `JumpTable` 独立回边扣费跳板块）统一扣减 `v_since`；`LoopIncLt*` 双判断防 `MAX` 死循环 |
| **6. 栈槽/积类型/叶读写（29）** | `FrameSlotPtr`, `FieldMutPtr`, `FieldConstPtr`, `LoadVal`, `StoreVal`, `ZeroMem`, `CopyBytes`, `Load*Off`(11), `Store*Off`(11) | **100% 原生内联 IR**（`ZeroMem`/`CopyBytes` `<= 64B` 两阶段寄存器内联，`> 64B` 走 `rt_table`） | `LoadBoolOff`/`LoadVal(Bool)` 严检 `byte <= 1`；`LoadStrOff`/`StoreStrOff`/`LoadVal(Str)`/`StoreVal(Str)` 严检 `h < ctx.strings_len`；`LoadI8/16/32Off` 符号扩展、`LoadU8/16/32Off` 零扩展；写操作严锁 `REGION_STACK` |
| **7. 原子受检和类型（4）** | `ReadTag`, `InitVariant`, `VariantStoreField`, `VariantLoadField` | **100% 原生内联 IR**（聚合字段复制 `> 64B` 走 `rt_table.copy_bytes`） | `ReadTag` 检 `tag < variant_count`；`InitVariant` 先清零整块再写 `tag`；`VariantLoadField`/`VariantStoreField` 严检当前 `tag == var12` 且 `Str` 句柄校验 `h < ctx.strings_len` |
| **8. 数组与切片（9）** | `ArrayAsSlice`, `ElemMutPtr`, `ElemConstPtr`, `SliceLen`, `SliceSub`, `OptSliceNone`, `OptSliceSome`, `OptSliceIsSome`, `OptSliceUnwrap` | **100% 原生内联 IR** | 共用 `abi::{encode_slice, decode_slice, OPT_SLICE_NONE}`；`Elem*Ptr` 越界写 `ctx.trap_aux0 = idx, ctx.trap_aux1 = len` 并跳 `TRAP_INDEX_OUT_OF_BOUNDS`；**`SliceSub` 越界返回 `OPT_SLICE_NONE`（绝不陷阱，与 `vm.rs:4878` 严格对齐）** |
| **9. 不透明容器（14）** | `FixedStr*`(6), `RingBuf*`(8) | 经 `rt_table.container_op` 调 `jian-vm` 单源容器原语 | `RingBufElemConstPtr` 越界同步回填 `ctx.trap_aux0 = idx, ctx.trap_aux1 = len`；UTF-8 校验、尾清零与 FIFO 语义 100% 位级对齐 |
| **10. 调用/效应/处理器/返回/协程（11）** | `Call`, `EffectCall`, `Ret`, `RetI128`, `RetVoid`, `Trap`, `AssertTrue`, `AwaitEffect`, `AwaitCall`, `PushHandler`, `PopHandler` | `Ret*`/`Trap`/`AssertTrue` 内联；`Call` 走 `ctx.fn_table[callee_id]` 间接直调 + 未编译回退 `rt_table.call_fallback`；`EffectCall`/`PushHandler`/`PopHandler` 走 `rt_table`；`Await*` 走 §4.3 协程分段挂起 | `Call` 前累加 `(pc - last_accounted_pc + 1)` 扣减 Fuel（`trap_pc = pc`）并推进 `last_accounted_pc = pc + 1`；同步函数序言检查 `call_depth < max_call_depth`、16B 对齐清零栈帧、按需 `save_handler_mark`，并在全部退出/陷阱出口无条件归还；协程分段模式不碰主栈与 `handler_mark` |

### 3.4 安全编译限额（防编译期 OOM / DoS）

`is_jit_eligible(m, fn_id)` 对单函数施加如下硬上限，超限函数记为 `FnCompileState::Ineligible` 并安全回退 Tier-0：
- `MAX_JIT_REGS = 4_096`；
- `MAX_JIT_CODE_INSNS = 65_536`；
- `MAX_JIT_CALL_ARGS = 256`（保证 `Call` 复用 `StackSlot <= 2048B`）；
- `code.is_empty()` 拒绝编译。

---

## 4. 懒 JIT、后台异步编译预备与无栈协程分段 JIT 恢复（闭环 C-02 / C-03）

### 4.1 增量按函数懒 JIT（`ExecutionTier::Tiered`）

- `CraneliftJitEngine` 持有 `RefCell<JitCompilerInner>`（包装 `JITModule`、`FunctionBuilderContext`、源码映射表与统计计数）以及无锁固定长度表 `fn_table: Box<[AtomicPtr<u8>]>`、`coro_entries: Box<[AtomicPtr<u8>]>`、`fn_states: Box<[AtomicU8]>`；
- `ensure_compiled(&self, verified, fn_id)` 仅编译单函数 `jian_jit_f{fn_id}` 并调用 `jit_module.finalize_definitions()`，完成后将代码页指针写入 `fn_table[fn_id]` / `coro_entries[fn_id]`、状态置为 `Compiled`，随即释放 `RefMut`；
- 任何后续 `Call` 或 `drive_coro` 均直接命中原生指针，零编译锁与零二次查表。

### 4.2 后台线程异步预编译接口（`crates/jian-jit/src/bg_compile.rs`）

- `BgCompileHandle::spawn(verified: VerifiedModule)` 在独立后台 `std::thread` 上完成 `CraneliftJitEngine::compile_all`（零 `&mut VmCore` 竞争）；
- 提供 `try_take(&mut self) -> Option<Result<CraneliftJitEngine, JitCompileError>>` 与 `join(self) -> Result<CraneliftJitEngine, JitCompileError>`；
- 实现 `Drop for BgCompileHandle`：若调用方未 `join()` 即丢弃句柄，线程句柄被安全分离/回收，后台产物离开作用域时正常触发 `CraneliftJitEngine::drop -> JITModule::free_memory()`，零泄漏、零僵尸线程阻塞。

### 4.3 无栈协程分段 JIT 恢复（`async fn` 原生执行，100% 闭环 `with` 与 Fuel 等价）

1. **静态挂起点与入口路由**：对 `IS_ASYNC` 函数扫描全部 `AwaitEffect`（`0xA7`）与 `AwaitCall`（`0xA8`）指令位置集合 `S`，合法恢复入口固定为 `R = { 0 } ∪ { p + 1 | p ∈ S ∧ p + 1 < code.len() }`；非法 `entry_pc` 直接跳转 `leaf_trap_block(TRAP_UNREACHABLE, 0)`。
2. **分段执行严格不变量（`is_coro_mode = true`）**：
   - 入口从 `ctx.reg_ptr[reg_base..reg_base + num_regs]` 加载全部寄存器，并从 `ctx.coro_since_safepoint` 加载初始 `v_since`；
   - `FrameSlotPtr` 直接使用入参 `frame_base`（指向协程私有 `stack_mem`），**严禁**修改 `ctx.stack_top`、`ctx.call_depth` 或保存/还原 `handler_mark`；
   - **命中 `AwaitEffect`/`AwaitCall`（位于 `pc`）**：
     1. 累加 `pc - last_accounted_pc`（**仅含 `pc` 之前指令，不含 `pc` 本身**）至 `v_since` 并写回 `ctx.coro_since_safepoint`（**绝不在 JIT 内重复扣 Fuel**）；
     2. 将全部 `0..num_regs` 寄存器回写 `ctx.reg_ptr[reg_base..reg_base + num_regs]`；
     3. 写入 `ctx.suspend_pc = pc as u32` 并返回 `EXEC_SUSPEND_AWAIT`；
   - **命中 `Ret` / `RetI128` / `RetVoid`（位于 `pc`）**：
     1. 累加 `pc - last_accounted_pc + 1`（含本条 `Ret*`）至 `v_since` 并写回 `ctx.coro_since_safepoint`（确保跨 `AwaitCall` 子帧返回步数无缝延续到父帧）；
     2. 写 `ret_out` 并返回 `EXEC_OK`。
3. **`vm_coro.rs::drive_coro` 双向同步协议**：
   - 调用 `eng.resume_coro_segment(self, f_idx, pc, reg_base, frame_base, since_safepoint, host)`；
   - 返回 `SuspendAtAwait { pc, since_safepoint: new_since }` 时：**先同步 `inst.frames[top_idx].active_handler = self.active_handler; active_handler = self.active_handler;`（闭环 C-02）、`since_safepoint = new_since`、`inst.frames[top_idx].pc = pc`**，再原样落入 `vm_coro.rs` 既有的单条 `0xA7`/`0xA8` 分发（单点 `+1` 并调 `coro_charge_fuel`、处理 `with` 异步处理器、`AsyncHost`、`WalRecorder`/`WalReplayer`）；
   - 返回 `Returned { ret, since_safepoint: new_since }` 时：同步 `since_safepoint = new_since` 后走既有协程帧出栈与写回逻辑；
   - 返回 `Err(mut e)` 时：`e` 已包含当前帧（及内部同步子调用）的最内层帧，只需逆序追加外层 `inst.frames[0..top_idx]` 的调用帧（不重复压入 `top_idx`），并按既有路径回收协程槽位与内存配额。

---

## 5. `cranelift-object` 共用 `--aot`、`JIAN_AOT_V1` 与跨平台纯安全 `W^X` 加载器（闭环 C-04 / M-03 / M-05）

### 5.1 产物形态与 CLI 边界

| 命令 | 产出格式与约束 |
| :--- | :--- |
| `jian compile --emit obj <in.jian\|dir\|Jian.toml\|in.jbc> -o <out.o/.obj>` | 直接输出 `cranelift_object::ObjectProduct::emit()` 标准原生目标文件（COFF/ELF/Mach-O），允许直接输入 `.jbc` |
| `jian compile --emit aot <in.jian\|dir\|Jian.toml\|in.jbc> -o <out.jaot>` | 输出密封 `JIAN_AOT_V1` 产物；全局 `~/.jian/cache/` 继续严格仅缓存跨平台 `.jbc`，不混存宿主绑定 `.jaot` |
| `jian build --exe --aot <in.jian\|dir\|Jian.toml\|in.jbc> -o <out.exe>` | 输出 `JIAN_EXE_AOT_V1` 单文件可执行体（根包在 `#[cfg(feature = "jit")]` 下先调 `jian-jit` 产出 `.jaot`，再传字节切片给 `jian-core::exe_builder::build_single_file_exe_with_aot` 零 `jian-jit` 依赖拼包） |

- `--aot` 仅允许配合 `jian build --exe --aot`，传给其他子命令报 `ui.err_aot_build_only`（exit 2）；
- 无 `jit` 特性构建下请求 `--emit aot|obj` 或 `--aot` 报 `ui.err_aot_requires_jit`（exit 2）；无 `jit` 特性二进制探测到自身带 `JIAN_EAO_V1\0` 尾标时以 `E_AOT_INVALID` 失败关闭。

### 5.2 `JIAN_AOT_V1` 确定性密封容器（`crates/jian-jit/src/aot_format.rs`，纯安全可 Miri 测试）

全部多字节整数采用小端序，每个变长表均有显式计数帧定界（闭环 M-03）：

| 字段 | 类型 | 约束与说明 |
| :--- | :--- | :--- |
| `magic` | `[u8; 12]` | 固定 `*b"JIAN_AOT_V1\0"` |
| `abi_version` | `u32` | 当前 `1`（覆盖 `JitVmCtx`/`JitRtTable`/入口签名） |
| `target_arch` | `u16` | `1 = x86_64`, `2 = aarch64` |
| `target_os` | `u16` | `1 = windows`, `2 = linux`, `3 = macos` |
| `jbc_sha256` | `[u8; 32]` | 源 `.jbc` 字节流 SHA-256 |
| `cold_schema_hash` | `[u8; 32]` | 冷态布局指纹 |
| `export_abi_hash` | `[u8; 32]` | 公开接口 ABI 哈希 |
| `fn_count` | `u32` | `.jbc` 模块总函数数 |
| `compiled_fn_count` | `u32` | 实际已编译函数数量（强约束 `compiled_fn_count <= fn_count`） |
| `compiled_fns` | `[CompiledFnRecord; compiled_fn_count]` | 严格按 `fn_id` 升序（禁止重复与 `>= fn_count`），每项含：`fn_id: u32`、`is_coro: u8`（仅 `0\|1`）、`sym_len: u16`、`sym_utf8`、`code_len: u32`、`span_count: u32`、`spans: [NativePcSpan; span_count]`（校验 `native_start < native_end <= code_len` 且有序） |
| `obj_len` | `u64` | `cranelift-object` 原始目标字节长度（范围 `[64, 64 MiB]`） |
| `obj_bytes` | `[u8; obj_len]` | 标准 COFF / ELF 目标字节 |
| `payload_sha256` | `[u8; 32]` | 覆盖前面全部字节的 FIPS 180-4 SHA-256 |

### 5.3 `JIAN_EXE_AOT_V1` 60 字节尾标与防下溢探测（`crates/jian-vm/src/exe_pack.rs`，闭环 M-03）

- 物理布局：`[纯净宿主] + [.jbc (jbc_len)] + [.jaot (aot_len)] + [jbc_len: u64] + [aot_len: u64] + [combined_sha256: [u8; 32]] + [magic: *b"JIAN_EAO_V1\0"]`（尾标固定 `60` 字节）；
- 探测算法（严防 `52..=59B` 无符号下溢）：
  1. `file_len < 52` → 立即返回 `Ok(None)`；
  2. 先读取最后 12 字节魔数：
     - 等于 `JIAN_EXE_V1\0` → 按原 Step 2B 路径读取最后 52 字节并校核；
     - 等于 `JIAN_EAO_V1\0` → 若 `file_len < 60` 立即返回 `Err(E_EXE_PACK_INVALID)`；否则读取最后 60 字节，用 `jbc_len.checked_add(aot_len)` 校验 `jbc_len ∈ [120, 64 MiB]`、`aot_len ∈ [128, 64 MiB]`、`jbc_len + aot_len <= file_len - 60` 及 `sha256(jbc || aot) == combined_sha256`；
     - 其余魔数 → 返回 `Ok(None)`。
- `strip_verified_trailer_len` 同步识别并校验上述两种尾标，杜绝自重打包叠加尾标或误剥宿主字节。

### 5.4 跨平台纯安全目标审计器（`aot_obj.rs`）+ 薄层 `W^X` 页映射器（`aot_mem.rs`）（闭环 C-04 / C-05 / M-05）

为确保双平台单测、Ubuntu `llvm-cov`（守住 `crates/jian-jit >= 85%` 红线）与 Miri 均能 100% 实测 COFF 与 ELF 解析及重定位校验逻辑，严格拆分两层：

1. **纯安全跨平台核 `crates/jian-jit/src/aot_obj.rs`（无 `#[cfg]`，Miri 100% 可测）**：
   - 使用 `object::File::parse(obj_bytes)` 解析 COFF 与 ELF；
   - **目标支持矩阵**：Step 3A 原生重定位加载器支持 **`x86_64` Windows COFF** 与 **`x86_64` Linux ELF**；其余宿主架构/OS 在 `AotEngine::load_verified` 确定性返回 `E_AOT_INVALID`；
   - **节区白名单**：仅将代码节（`.text*`）与只读数据节（`.rodata*`/`.rdata*`）纳入单一连续镜像布局（16B 对齐，总长 `<= 64 MiB`），安全跳过非分配/元数据节（`.comment`/`.note*`/`.pdata`/`.xdata`/`.eh_frame`/`.drectve`/`.llvm_addrsig`），**拒绝任何未知可写数据节或 BSS 节**；
   - **符号与尺寸强校验**：
     - 拒绝任何未定义外部符号（0 External Imports）；
     - 校验 `JIAN_AOT_V1` 中每条 `CompiledFnRecord.sym_utf8` 均在代码节中存在且满足 `sym_sec_offset.checked_add(record.code_len as usize) <= Some(sec_len)`，并验证各函数 `[start, end)` 区间互不重叠（**绝不依赖 COFF 恒为 0 的 `Symbol::size()`**，闭环 C-05）；
   - **重定位白名单与纯算术核 `apply_relocations_to_buffer(buf: &mut [u8], base_addr: usize, relocs: &[ValidatedReloc])`**：
     - `x86_64` COFF 仅允许：`IMAGE_REL_AMD64_REL32`、`IMAGE_REL_AMD64_REL32_1..=5`、`IMAGE_REL_AMD64_ADDR64`（**移除 `ADDR32NB`**，闭环 C-04）；
     - `x86_64` ELF 仅允许：`R_X86_64_PC32`、`R_X86_64_PLT32`、`R_X86_64_64`、`R_X86_64_PC64`、`R_X86_64_32`、`R_X86_64_32S`；
     - 所有重定位目标必须落在本对象已加载的代码/只读节内，写入前校验偏移不越界且 32 位有符号/无符号范围无溢出，任何违规立即返回 `E_AOT_INVALID`。
   - `AotCompiler::compile_module` 在发出 `.jaot` 前先自跑一遍 `validate_aot_object_bytes`，确保生成的产物 100% 合法可加载。
2. **薄层 `W^X` 页映射器 `crates/jian-jit/src/aot_mem.rs`（仅 ~50 行 `#[cfg]` `unsafe`）**：
   - 阶段 1：分配页对齐 **RW（非执行）** 内存（Windows `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)` / Unix `mmap(..., PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, ...)`）；
   - 阶段 2：拷入节区字节并调用纯安全 `apply_relocations_to_buffer(rw_slice, base_addr, &plan.relocs)`；若失败立即释放内存返回错误；
   - 阶段 3：切换为 **RX（只读可执行，严禁 `RWX`）**（Windows `VirtualProtect(..., PAGE_EXECUTE_READ)` + `FlushInstructionCache(GetCurrentProcess(), ptr, len)`；Unix `mprotect(..., PROT_READ | PROT_EXEC)`）；
   - `Drop` 确定性调用 `VirtualFree` / `munmap` 释放整块虚拟页；`AotEngine` 实现 `Tier1Engine`（`stats().aot_loaded == true`，`compile_time_us == 0`）。

---

## 6. 硬件精确 `JitSourceMap` 与完整多帧回溯（闭环 C-05）

### 6.1 Cranelift `0.138` 精确采集（`crates/jian-jit/src/sourcemap.rs`）

1. `lower_jbc_fn_to_cranelift` 在每条 `.jbc` 指令 `pc`（`pc < MAX_JIT_CODE_INSNS = 65_536`）前调用 `fb.set_srcloc(SourceLoc::new(pc as u32))`（序言与公共出口使用 `SourceLoc::default()`）。
2. 在 `cl_module.define_function(cl_fid, &mut ctx)` 之后、`ctx.clear()` 之前，调用 `ctx.compiled_code()` 读取 `buffer.total_size()` 与 `buffer.get_srclocs_sorted()`：
   ```rust
   let base = ctx.func.params.base_srcloc();
   for &MachSrcLoc { start, end, loc } in compiled.buffer.get_srclocs_sorted() {
       let srcloc = if loc.is_abs() { loc.as_abs() } else { loc.relocate(base) };
       if srcloc.is_default() || start >= end {
           continue;
       }
       let jbc_pc = srcloc.bits();
       let source_line = jbc_func.lookup_line(jbc_pc as usize);
       // 合并相邻且 (jbc_pc, source_line) 相同的区间
   }
   ```
3. **绝对地址反查（覆盖序言/尾声空洞）**：
   - `CraneliftJitEngine` 与 `AotEngine` 均以 `(start_addr, start_addr + sourcemap.code_len as usize, fn_id)` 维护升序不重叠 `addr_index`；
   - `lookup_native_addr(addr)` 二分定位 `(fn_id, native_offset)` 后，再对 `spans` 二分查找；若 `native_offset` 落在函数体内未映射的序言/尾声空洞，兜底返回 `jbc_pc = 0` 与 `source_line = jbc_func.lookup_line(0)`；函数区间外地址返回 `None`。

---

## 7. CLI、`src/host.rs` 与多语言诊断规格（闭环 m-01 / m-02）

1. **`src/host.rs` 接口扩展**：
   - 保留既有 `run_jbc_bytes_with_std_host(...)`（默认 `tier1 = None` 兼容全部已有测试）；
   - 新增 `run_jbc_bytes_with_std_host_and_tier1(file, jbc_bytes, vm_cfg, wal_mode, allow_builtin_host_effects, tier1: Option<(Box<dyn Tier1Engine>, ExecutionTier)>) -> Result<i64, VmRunError>`，使 `--backend tiered`、`--backend jit` 与 `JIAN_EXE_AOT_V1` 启动入口 100% 统一接入 `StdHost`、`HostLoop`、`--fuel` 与 `JWAL_V1` 录制/回放！
2. **CLI 变更（`src/main.rs`）**：
   - `jian run`：`--backend vm | tiered | jit | rust`（默认 `vm`；`tiered` 默认 `hot_threshold = 32`）；
   - `jian compile`：`--emit rust | jbc | aot | obj`（`aot`/`obj` 支持 `.jbc` 直传且强制 `-o`）；
   - `jian build --exe [--aot]`：产出 `JIAN_EXE_V1` 或 `JIAN_EXE_AOT_V1`；非 `build --exe` 传 `--aot` 报 `ui.err_aot_build_only`（exit 2）。
3. **双语配置表同步（`locales/{zh,en}.messages` 100% 键对齐，英文 0 CJK）**：
   - 新增错误码：`E_AOT_INVALID.msg`、`E_JIT_COMPILE_FAILED.msg`；
   - 新增 UI 键：`ui.aot_compiled`、`ui.obj_compiled`、`ui.exe_aot_built`、`ui.err_aot_requires_jit`、`ui.err_aot_output_required`、`ui.err_aot_build_only`；
   - 更新既有键：`ui.err_invalid_backend`、`ui.err_invalid_emit`、`ui.usage`。

---

## 8. L2 百万轮差分对拍 + 自动缩减器 与 L4 零堆分配 / Miri / 性能红线

### 8.1 L2 差分测试网（`crates/jian-jit/tests/step3a_l2_differential.rs`）

1. **确定性随机合法程序生成器（`RandomJianGen`）**：基于 `SplitMix64` 生成涵盖全部 10 组指令（精确整数/窄位宽/`I128`/定点/`Bps`/`if`/`match`/`JumpTable`/`for`/`struct`/`enum`/`Option`/`Result`/`Array`/`Slice`/`FixedStr`/`RingBuf`/`StateBlock`+`StateView`/多函数调用/`state machine`/`async fn`+`with`+随机 `--fuel`）的合法程序，同时配合低层 `.jbc` 边界指令序列生成器。
2. **三端严格等价校验**：比对 Tier-0 `Vm` vs Tier-1 `CraneliftJitEngine`（并对抽样程序同步校验 `AotEngine`）：正常返回 `HostVal` + 效应日志、陷阱种类 + `HostError` 文本 + `index_oob` + `fuel_limit` + **完整多帧 `backtrace`** 100% 逐字段相等。
3. **自动 1-minimal `ddmin` 缩减器（`reduce_mismatch`）**：支持语句删减、分支折叠、常数/循环上界与输入值收缩；单测 `t6_02` 注入人工合成偏差预言机验证 `>= 25` 语句自动缩减至 `<= 4` 行。
4. **双档轮数**：默认 `cargo test --features jit` 跑 `10,000` 轮（Debug `< 3s`）；独立 `#[ignore]` Release 验收用例 `l2_one_million_rounds_tier0_vs_tier1_differential` 实跑足额 **`1,000,000` 轮**（`500` 随机程序 × `2,000` 组随机输入/燃料/冷态向量，硬门禁 **0 偏差**）。

### 8.2 L4 零堆分配、Miri 洁净验证与性能硬门禁

1. **Counting Allocator（`crates/jian-jit/tests/step3a_l4_zero_alloc.rs`）**：
   - `#[global_allocator]` 封装 `std::alloc::System` + 线程局部计数开关；开启计数窗口前先主动触碰 `thread_local!` 消除首次懒初始化噪声；
   - 预热 B1、B2、B3 与 `quant_core` 冷核函数后，对 **`Vm::call`（标量 + `ColdView`）** 与 **`Vm::call_raw`** 在 Tier-0、Tier-1 JIT、AOT 三端各连续执行 `1,000` 次，**硬断言 `alloc_calls == 0 && realloc_calls == 0`**。
2. **Miri 验证边界（诚实透明）**：
   - `crates/jian-vm` 全仓（100% `#![forbid(unsafe_code)]`）及 `crates/jian-jit` 纯安全核（`abi_ctx` 布局、`sourcemap`、`aot_format`、`aot_obj` 含 COFF 与 ELF 解析/重定位算术校验）均满足 Miri 0 UB / 0 泄漏；
   - 原生机器码执行页与 OS `VirtualAlloc`/`mmap` FFI 不在 Miri 解释范围内，通过 L2 百万轮对拍、W^X 攻防单测与 32 轮分配/释放压测覆证。
3. **性能红线（Windows MSVC Release，同口径 CHECKSUM 一致）**：
   - **B1**（2M 定点结算）、**B2**（1M 5 态 6 事件状态机 `.step()`）、**B3**（1024×1000 冷态扫描）：Tier-1 JIT 与 AOT 均达 `rustc -O` 的 **`>= 70%`（`<= 1.5x`）**；
   - **B4**（默认 Tier-0 `.jbc` 冷启动）：守住 `< 10 ms` 零回归；
   - `AotEngine::load_verified` 准备耗时显著低于同模块 `CraneliftJitEngine::compile_all`（0 次 Cranelift 编译）。

---

## 9. 完整测试用例矩阵（`T1`–`T7`）与分阶段实施排期

### 9.1 测试用例矩阵（已闭环 M-05 全部补充攻防与边界项）

| 组别 | 编号 | 测试场景与输入 | 预期结果 / 诊断码 / 硬断言 |
| :--- | :--- | :--- | :--- |
| **T1 架构与双语** | `T1-01` | 递归扫描 `crates/jian-vm`/`crates/jian-core`/`src/` 全部 `.rs` 与 `crates/jian-jit` `unsafe` 审计 | 非 `jian-jit` 0 `unsafe` token、0 `cranelift` 依赖；`jian-jit` 每处 `unsafe {` 均有紧邻 `// SAFETY:` |
| | `T1-02` | 双语 `locales/{zh,en}.messages` 全键对齐与零 CJK 审计 | 全部 Step 3A 新增/更新键成对存在，`en.messages` 0 CJK |
| | `T1-03` | 无 `jit` 特性构建下测试 `--backend jit|tiered`、`--emit aot|obj`、`build --exe --aot`、`--aot` 误用 | 全部返回 exit 2 及对应本地化提示 |
| **T2 全量 132 Opcode 对拍** | `T2-01` | Group 1–2：64 位整数、溢出（`aux=0/1`）、除零、`MIN/-1`、`MulPriceQty`/`MulFixedBps` 快慢双路径、`FixedFromInt` 正常 `Some` 与溢出 `None`（不陷阱） | Tier-1 与 Tier-0 100% 位级一致 |
| | `T2-02` | Group 3：全窄整数与 `I128` 算术/比较/方法/转换 | 符号/零扩展与溢出陷阱 100% 一致 |
| | `T2-03` | Group 4：布尔、`CmpNarrow`、`StrEq`、`SliceEq`、`OptSliceEq`、`AggEq`（POD/`Str`/`RingBuf`/`Enum`/`StateMachine`） | 100% 一致 |
| | `T2-04` | Group 5：密集 `JumpTable`、越界 tag 陷阱、非对称分支与 `JumpTable` 回边 `--fuel`、块内含 `Call` 的精确 Fuel 切分 | 精确命中相同 `trap_pc` 与 `OutOfFuel(limit)` |
| | `T2-05` | Group 6–7：全宽度 `Load*Off`/`Store*Off`、`ZeroMem`/`CopyBytes`（`<= 64B` 同区重叠与 `> 64B`）、和类型构造/读写；非法 `LoadBoolOff(2)`、非法 `Str` 句柄 `>= strings_len`、写 `REGION_COLD` | 正例 100% 一致；三类非法访问全触发 `TRAP_UNREACHABLE` |
| | `T2-06` | Group 8–9：`Array`/`Slice`/`SliceSub`（含越界返回 `OPT_SLICE_NONE` 不陷阱）、`Elem*Ptr` 越界 `index_oob`、`FixedStr`、`RingBuf`（含 `RingBufElemConstPtr` 越界 `index_oob`） | 正常值与 `index_oob` 100% 一致 |
| | `T2-07` | Group 10：多级 `Call`（含递归 `StackOverflow`、`sret`、`I128` 返回）、`EffectCall`、`with` 嵌套与非重入屏蔽、10,000 次循环 `with` 零泄漏 | 正常值、效应日志、多帧 `backtrace`、`active_handler_node_count == 0` |
| | `T2-08` | 宽寄存器与限额边界：`257..=512` 宽寄存器函数（同步与协程跨 `await` 写回/重载）全速 Tier-1 通过；`> 4096` 超限函数记为 `Ineligible` 自动回退 Tier-0 且不重复尝试编译 | 100% 正确执行且 `lazy_compilations` 不漂移 |
| **T3 懒 JIT、后台与协程** | `T3-01` | `ExecutionTier::Tiered { hot_threshold: 8 }`（含顶层与子调用触发升级） | 第 8 次精准懒编译、`lazy_compilations == 1`、后续直调 Tier-1 |
| | `T3-02` | 重入混调：`Tier-0 -> Tier-1 -> Tier-0 -> Tier-1` 与 `Tier-1 -> EffectCall -> with(Tier-1) -> Tier-1`，含最内层抛出 `HostError("custom msg")` 与 `ColdSchemaMismatch` | 错误文本与 5 层交错 `backtrace` 与纯 Tier-0 逐字逐帧一致；`#[cfg(panic = "unwind")]` 下验证宿主 panic 不跨 FFI 展开 |
| | `T3-03` | `BgCompileHandle` 多线程预编译移交主线程挂载 32 轮压测 + 未 `join()` 直接 `Drop` 句柄安全测试 | 0 竞态、0 泄漏、不挂死 |
| | `T3-04` | 协程分段 JIT 恢复：多处 `await` + 跨 `await` 计算循环 + 嵌套 `AwaitCall` 跨帧 Fuel 延续 + **跨 `await` 嵌套 `with` 同步/异步处理器（含触发陷阱与正常 `PopHandler`）** + `StdHost` `Timer`/`Http` + `JWAL_V1` 录制回放 | 与纯 Tier-0 返回值、Fuel 精确剩余/耗尽、WAL 字节与 `in_flight_coroutines == 0` 100% 一致 |
| | `T3-05` | 协程分段反例：除零 / `OutOfFuel` / `cancel_coro` / 过期 `CoroHandle` ABA / 非法 `entry_pc` | 精准多帧陷阱回溯、完整释放协程池、拒绝 ABA |
| **T4 `--aot`、`JIAN_AOT_V1` 与 `W^X` 攻防** | `T4-01` | `jian compile --emit obj`（分别以 `.jian` 与 `.jbc` 为输入） | 原生目标魔数匹配平台，含预期导出符号、0 未定义外部符号 |
| | `T4-02` | `jian compile --emit aot` + `AotEngine::load_verified` 执行 B1/B2/B3、复杂 `JumpTable`/`Call`/`StateView`/协程程序 | 与 Tier-0/Tier-1 结果、SourceMap、多帧 `backtrace` 100% 一致；`aot_loaded == true && compile_time_us == 0` |
| | `T4-03` | `jian build --exe --aot` 独立进程运行 + 自重打包体积不叠尾标 + `52..=59B` 截断尾标安全拒绝 + 无 `jit` 特性二进制遇 `JIAN_EAO_V1\0` 返回 `E_AOT_INVALID` | 全绿通过、零无符号下溢 |
| | `T4-04` | 双层攻防：① 外层翻转 1 bit / 错 `jbc_sha256` / 错架构/OS / 错 `abi_version`；② **重算合法尾部 `payload_sha256` 穿透外层校验的恶意 COFF 与恶意 ELF 载荷**（未定义外部符号、非法可写节、越界重定位、32 位溢出重定位、`sym_off + code_len > sec_len`、重叠函数区间、重复 `fn_id`） | 100% 在切换 `RX` 前由 `aot_obj`/`aot_format` Fail-Closed 拒绝返回 `E_AOT_INVALID` 并释放内存，双平台（含 Ubuntu CI）同时覆盖 COFF 与 ELF 分支 |
| **T5 硬件 `JitSourceMap`** | `T5-01` | JIT 与 AOT 双引擎查询 `source_map(fn_id)` 与 `lookup_native_addr`（含 `entry_addr + 0` 序言兜底、函数体内部指令偏移、越界地址） | Windows COFF 与 Linux ELF 均精确还原 `(fn_name, file, jbc_pc, source_line)`，越界返回 `None` |
| | `T5-02` | 多层嵌套调用陷阱对比 Tier-0 / Tier-1 / AOT `VmTrapError.backtrace` | 三端每帧 `(fn_name, file, line, pc)` 100% 相等 |
| **T6 L2 差分与缩减** | `T6-01` | 默认集成测试 `10,000` 轮随机合法程序 Tier-0 vs Tier-1（含抽样 AOT） | 0 偏差、0 panic，Debug `< 3s` |
| | `T6-02` | `reduce_mismatch` 人工合成偏差预言机自测 | `>= 25` 语句自动缩减至 `<= 4` 行确定性最小复现 |
| | `T6-03` | Release 门禁 `l2_one_million_rounds_tier0_vs_tier1_differential` 实跑 `1,000,000` 轮 | `1,000,000 / 1,000,000` 0 偏差 |
| **T7 L4 零堆/Miri/性能** | `T7-01` | Counting Allocator（先触碰 `thread_local!`）实测 B1/B2/B3/`quant_core` 冷路径连续 `1,000` 次 `Vm::call`（标量+`ColdView`）与 `Vm::call_raw`（Tier-0 / Tier-1 / AOT） | 严格 `alloc_calls == 0 && realloc_calls == 0` |
| | `T7-02` | Miri 洁净套件覆盖 `jian-vm` 与 `jian-jit` 纯安全核（`abi_ctx`/`sourcemap`/`aot_format`/`aot_obj`） | 0 UB、0 泄漏 |
| | `T7-03` | Release 基准门禁：B1/B2/B3 三端（Tier-0 / Tier-1 JIT / AOT vs `rustc -O` 与 Lua 5.4）+ B4 冷启动 + AOT vs JIT 准备耗时对比 | CHECKSUM 100% 一致；B1/B2/B3 在 Tier-1 & AOT 下均 `<= 1.5x` `rustc -O`（`>= 70%`）；B4 Tier-0 `< 10 ms` 零回归 |

### 9.2 分阶段实施与原子提交排期

- **Phase A（安全桥接、重入拆分与双尾标）**：拆分 `VmCore` + `Vm`、新增 `crates/jian-vm/src/jit_hook.rs`、公开 `RawRet`、补齐 `abi.rs` 切片原语与 `vm.rs` 共享单源原语/零分配 `Vm::call` & `call_raw`、`exe_pack.rs` 防下溢双尾标、`jian-core::exe_builder::build_single_file_exe_with_aot`（零 `jian-jit` 依赖）。
- **Phase B（共享全量 132 指令降级器 + 运行时辅助表 + SourceMap + 协程分段恢复）**：模块化落地 `crates/jian-jit/src/{abi_ctx,rt_helpers,lower,sourcemap,engine,bg_compile,lib}.rs`，通过 `T1`–`T3` & `T5`。
- **Phase C（`cranelift-object` `--aot`、`JIAN_AOT_V1`、跨平台 `aot_obj` + `W^X` `aot_mem`、CLI/`host.rs`/双语收口）**：落地 `aot_format.rs`/`aot_obj.rs`/`aot_mem.rs`/`aot.rs`、`src/host.rs`/`src/main.rs` 与 `locales/{zh,en}.messages`，通过 `T4`。
- **Phase D（L2 百万轮差分 + 自动缩减器 + L4 Counting Allocator / Miri + 性能调优）**：落地 `step3a_l2_differential.rs`、`step3a_l4_zero_alloc.rs`，实跑 Release `1,000,000` 轮对拍与 B1/B2/B3/B4 基准门禁，通过 `T6`–`T7`。
- **Phase E（第二阶段独立对抗审卷与文档同步）**：提交 `Gemini Carbon (High)` 评审实现代码与全部测试并闭环，同步更新 `SKILL.md`、`README.md`、`AGENTS.md` §6（将 `jit_hook` 纳入核心覆盖率清单），通过双配置全量测试与零警告 Clippy 门禁。
