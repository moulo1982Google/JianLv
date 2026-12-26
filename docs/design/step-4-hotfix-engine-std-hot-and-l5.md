# Step 4 (`v0.5.0`) 设计与测试规格说明书：同源在线热更引擎、`std::hot` 隔离托管堆、桌面分级热更新与 L5 混沌压测网（Rev.3）

> **文档状态**：Stage-1 Rev.3 定稿（已获 `Gemini Carbon (High)` 三轮对抗终审 **`【通过】`**，0 Critical / 0 Major，冻结准予进入四切片实现阶段）
> **目标版本**：`v0.5.0`（承接 `v0.4.0` 基线 `d7d347e` / `be39ff5`）
> **上位约束**：[`docs/roadmap-to-1.0.md`](../roadmap-to-1.0.md) §1.2 / §1.4 / §2.4、[`AGENTS.md`](../../AGENTS.md) §2–§6、[`SKILL.md`](../../SKILL.md)

---

## 1. 里程碑目标与不可妥协的架构红线

Step 4 (`v0.5.0`) 交付简律「一核三态」生产化闭环的第四块基石——**同源在线热更引擎**，包含五大支柱：

1. **零依赖纯 Rust RFC 8032 Ed25519 与确定性增量热更包（`.jhf` / `JIAN_HTF_V1`）** 及 CLI 子命令 `jian hotfix keygen | build | verify`；
2. **双槽安全点在线热更运行时（`Vm` / `vm_hotfix.rs`）**：在途协程精确排空（`in_flight_coros == 0`）、后台异步 Tier-1 JIT 编译、安全点 `< 50µs`（远低于 `< 5ms` 门槛）原子换表、Epoch/RCU 回收旧 JIT 代码页、`< 1ms` 单步回滚、`highest_seen_rev` 防故障包重放、冷态 `ColdHandle` 零重迁零丢态；
3. **`std::hot` 隔离托管堆（仅限 `hotfix module`）**：5 大动态集合（`StrBuf`、`List<T>`、`Map<K, V>`、`Set<T>`、`Json`）、`RegTy::HotHandle(LayoutId)` 强类型安全句柄、零冷路径开销精确热帧根栈（Shadow Hot Frame Stack，完整覆盖 Tier-0 与 Tier-1 JIT）、双模回收（单次调用 `O(1)` Arena 归零 + `<= 100µs` 有界三色步进增量 GC）与 `HotHeapOom` / 按工作量计费 Fuel 双重限流；
4. **桌面单文件 `.exe` 分级热更新协议**：3 态防变砖健康检查状态机、基线 `base_jbc_sha256` 整包升级自动清旧槽、内嵌不可覆写信任公钥、单实例锁保护、冷态 Schema 变更确定性返回 `RequiresFullUpgrade`；
5. **三场景端到端验收 + L5 混沌热更压测网**：Web `request handler`、桌面单文件 App、`ATR` 量化策略三场景实测 + 逐项明列的 30 组坏包混沌注入矩阵 + 连续 50 轮热更/回滚 RSS 与页泄漏校验。

### 1.1 硬性安全与隔离红线（违反任一条即【驳】回）

| 红线编号 | 约束内容 |
| :--- | :--- |
| **R-01** | `crates/jian-vm`、`crates/jian-core` 与根包 `jian` 严格保持 **`#![forbid(unsafe_code)]` 且零外部第三方 Cargo 依赖**；仅 `crates/jian-jit` 允许最小审计 `unsafe` 边界（`#![deny(unsafe_op_in_unsafe_fn)]` + 逐块 `// SAFETY:`）。 |
| **R-02** | **冷热物理绝对隔离**：`std::hot` 仅允许在 `hotfix module` 中导入与使用；`state module`、`normal` 模块、`const`/`const fn`、`requires`/`ensures`/`when` 守卫、`effect` 接口签名、`StateBlock` 与 `state machine` 严禁直接或传递包含任何 `HotHandle`（编译期 + `.jbc` 6 阶段 Verifier 双重硬拦）；跨热更版本持久状态仅归 `state module` `cold_mem`，热更切表/回滚时强制清空重置 `HotHeap`。 |
| **R-03** | **冷路径零回归（L4 不变式）**：未导入 `std::hot` 的既有冷路径模块与 `.jbc` v0.1/v0.2/v0.3 保持 100% 向后兼容；`fn_uses_hot_handles == false` 的函数在 Tier-0 / Tier-1 均零新增指令，冷状态调用堆分配次数严格为 `0`。 |
| **R-04** | **零裸浮点铁律**：`std::hot::Json` 严禁引入 `f32`/`f64`；精确落入 `i64` 且非 `-0`、无小数点/指数的整数记为 `Int(i64)`，其余合法 RFC 8259 数字词素原样校验并存为 `DecimalStr`（单词素 `<= 128B`，严禁展开指数）。 |
| **R-05** | **Fail-Closed 签名、应用隔离与防降级**：生产默认强制严格无余因子 Ed25519 验签（`[S]B == R + [k]A`、`S < L`、`y < p`、拒 `x==0 && sign==1`、拒 8 阶小阶公钥）、绑定 `target_app_id`、强制 `new_rev > highest_seen_rev`；未签名包仅在显式 `HotfixTrustPolicy::AllowUnsignedDev` 下放行。 |
| **R-06** | **双语诊断零硬编码**：所有新增诊断码与陷阱文本成对登记至 `locales/zh.messages` 与 `locales/en.messages`（英文零 CJK，`zh_and_en_catalogs_have_exact_key_parity` 全绿）。 |

---

## 2. 支柱 1：零依赖纯 Rust RFC 8032 Ed25519 与 `.jhf`（`JIAN_HTF_V1`）热更包格式

### 2.1 纯 Rust FIPS 180-4 SHA-512 与严格无余因子 Ed25519（`crates/jian-vm/src/ed25519.rs`）

- **零外部依赖、`#![forbid(unsafe_code)]`**（闭环 `M-01`）：
  - `Sha512`：标准 FIPS 180-4 64-bit 流式哈希（与 `sha256.rs` 同构）。
  - 公开接口：`ed25519_public_key_from_seed(seed: &[u8; 32]) -> [u8; 32]`、`ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64]`、`ed25519_verify(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool`、`ed25519_generate_seed() -> Result<[u8; 32], String>`。
  - **严格零可塑性验签规则（严格无余因子）**：
    1. **规范点解码（RFC 8032 §5.1.3 严格版）**：对公钥 `A` 与签名 `R` 均强制校验 `y < p = 2^255 - 19`、平方根存在且在曲线上、并严格拒绝 **`x == 0 && sign_bit == 1`**（非规范负零编码）；
    2. **排除小阶公钥**：校验公钥 `[8]A != O`（拒绝全部 8 个小阶挠点作为公钥）；
    3. **规范标量 `S`**：严格校验 `S < L`（`L = 2^252 + 27742317777372353535851937790883648493`）；
    4. **严格无余因子验证方程**：精确验证 **`[S]B == R + [k]A`**（绝不乘余因子 `[8]`，从数学上彻底根除 `R' = R + T` 8 重小阶挠点可塑性），最终将 `[S]B` 与 `R + [k]A` 规范编码为 32 字节后执行恒时字节比较 `ct_eq_32`。
  - **跨平台高熵密钥种子生成（闭环 `M-01` Windows 单线程 128-bit 熵陷阱）**：
    - `#[cfg(unix)]`：直接从 `/dev/urandom` 读取 32 字节 OS CSPRNG 真随机种子（失败即返回 `Err`，绝不降级到时间戳）；
    - `#[cfg(not(unix))]`（含 Windows）：派生 **8 个独立短生命周期 OS 线程（`std::thread::spawn`）**，每个新线程首次调用 `std::collections::hash_map::RandomState::new()`（在 Windows 上每条新线程的首次 TLS 初始化独立触发一次 OS `BCryptGenRandom` 128-bit 注入，8 线程合计注入 `1024 bits` OS 真随机熵），各线程将 2 次随机哈希输出回传主线程后连同 `Instant` 纳秒差送入 `Sha512` 折叠提取 32 字节种子；同时 `jian hotfix keygen` 支持 `--seed-file <path>` 从外部硬件熵源读取 32 字节。
  - **私钥落盘与防泄露约束**：`jian hotfix keygen -o <prefix>` 默认以 `OpenOptions::new().write(true).create_new(true)` 写 `<prefix>.key` 与 `<prefix>.pub`（已有文件默认拒覆写，除非显式 `--force`）；Unix 下将 `<prefix>.key` 强制设为 `0o600`；任何解析错误诊断严禁回显私钥十六进制明文。

### 2.2 `JIAN_HTF_V1` 确定性线格式与跨服务防重放绑定（`crates/jian-vm/src/hotfix_pack.rs`）

全部小端序，末尾 32 字节 SHA-256 覆盖全部前序字节（闭环 `C-05`、`M-02`）：

```text
Offset      Size    Field
0           12      magic: *b"JIAN_HTF_V1\0"
12          4       format_ver: u32 (= 1)
16          8       hotfix_rev: u64 (>= 1, 严格单调递增)
24          4       min_host_abi: u32 (= 1)
28          32      pack_cold_table_hash: [u8; 32]   // 强绑内嵌 .jbc 的 cold_schema_hash（防篡改）
60          32      pack_export_abi_hash: [u8; 32]   // 强绑内嵌 .jbc 的 export_abi_hash（防篡改）
92          1       sig_alg: u8 (0 = UnsignedDev, 1 = Ed25519)
93          1       flags: u8 (必须为 0)
94          2       app_id_len: u16 (1..=128, UTF-8 非空目标应用/包身份标识，防跨服务重放)
96          A       target_app_id: [u8; app_id_len]
96+A        2       key_id_len: u16 (<= 128, UTF-8; sig_alg==0 时允许为 0)
98+A        K       key_id: [u8; key_id_len]
98+A+K      64      signature: [u8; 64] (sig_alg==0 时必须全零)
162+A+K     8       jbc_len: u64 ([MIN_EMBEDDED_JBC_BYTES ..= MAX_EMBEDDED_JBC_BYTES])
170+A+K     N       jbc_bytes: [u8; jbc_len] (必须置位 jbc_flags::HOTFIX_PACK)
170+A+K+N   32      trailing_sha256: [u8; 32] (SHA-256 of bytes[0..170+A+K+N])
```

- **域分离签名覆盖域**：
  `signing_input = b"JIAN_HTF_V1_SIG\0" || bytes[0..98+A+K] || jbc_len_le8 || sha256(jbc_bytes)`。
  覆盖版本号、宿主最低 ABI、内外双指纹、`sig_alg`、`flags`、`target_app_id`、`key_id` 与完整 `.jbc` 摘要。
- **解包校验硬规则（`decode_and_verify_hotfix_pack`）**：
  1. 校验总长度与 `trailing_sha256`，拒绝任何截断或尾随垃圾字节；
  2. 校验 `magic`、`format_ver == 1`、`hotfix_rev >= 1`、`min_host_abi <= CURRENT_HOST_ABI (1)`、`flags == 0`、`1 <= app_id_len <= 128`（合法 UTF-8 且不含 NUL/`/`/`\`）与 `key_id_len <= 128`（合法 UTF-8）；
  3. 若调用方指定 `expected_app_id: Option<&str>`，强校 `pack.target_app_id == expected_app_id`（不匹配即报 `E_HOTFIX_ABI_INCOMPATIBLE`，彻底阻断跨服务签名重放）；
  4. 按 `HotfixTrustPolicy` 严格验签：
     - `RequireEd25519 { trusted_keys: Vec<(String, [u8; 32])> }`（生产默认）：拒绝 `sig_alg != 1`；若 `key_id` 非空则仅允许匹配对应 `key_id` 的信任公钥，若 `key_id` 为空则遍历信任列表；严格 `ed25519_verify` 不通过即报 `E_HOTFIX_SIGNATURE_INVALID`；
     - `AllowUnsignedDev`（仅限显式开发/测试）：`sig_alg == 0` 强校 `signature == [0; 64]`；若 `sig_alg == 1` 且提供了信任公钥仍强制验签；
  5. 执行完整 `verify_jbc_bytes` 6 阶段校验，并强校 `(verified.module().flags & jbc_flags::HOTFIX_PACK) != 0`；
  6. 强校双指纹内外一致：`verified.module().cold_schema_hash == pack.pack_cold_table_hash` 且 `verified.module().export_abi_hash == pack.pack_export_abi_hash`（注意：此步仅验证包内头与 `.jbc` 载荷防篡改；**与基线冷态的语义兼容性绝不比较整表哈希，一律交由下节 `verify_cold_schema_entries` 校验**，彻底闭环 `C-05`！）。

---

## 3. 支柱 2：同源在线热更引擎（双槽原子换表 + 后台 JIT + RCU 回收 + `< 1ms` 回滚）

### 3.1 `Vm` 双槽架构、冷态兼容校验与版本防回放水位（`crates/jian-vm/src/vm_hotfix.rs`）

```rust
pub struct ActiveHotfixSlot {
    pub rev: u64,
    pub target_app_id: String,
    pub jbc_sha256: [u8; 32],
    pub module: VerifiedModule,
    pub fast_fns: Vec<FastFuncMeta>,
    pub cold_schema_by_layout: HashMap<LayoutId, (String, [u8; 32])>,
    pub strings: Vec<String>,
    pub const_string_count: usize,
    pub dynamic_str_bytes: usize,
    pub tier1: Option<Box<dyn Tier1Engine>>,
    pub hot_counters: Vec<u64>,
    pub fn_name_index: HashMap<String, usize>, // 仅收对外导出热更函数（不含 __hotfix_priv$ 内部辅助）
}
```

`Vm` 与 `VmCore` 新增热更状态（闭环 `C-05`、`C-06`、`M-03`、`M-04`）：
- **`base_slot`（原有 `core.module` + `vm.tier1`）**：启动后永久钉住，独占定义并锚定 `cold_mem`、`cold_top` 与 `base_cold_schemas`；所有非 `Hotfix` / 冷态函数（`IS_COLD_STATE` / `IS_SM_STEP` / `Normal`）永远在 `base_slot` 执行。
- **`hotfix_slot: Option<ActiveHotfixSlot>`**：当前激活热更槽。
- **`prev_hotfix_slot: Option<ActiveHotfixSlot>`** + **`can_rollback_to_base: bool`**：
  - 首次从 `rev 0` 提交 `rev 1` 时，`prev_hotfix_slot = None` 且 `can_rollback_to_base = true`（允许回滚退回基线 `rev 0`）；
  - 后续从 `rev k` 提交 `rev k+1` 时，`prev_hotfix_slot = old_hotfix_slot` 且 `can_rollback_to_base = false`；
  - 执行 `rollback_hotfix()` 后：若 `prev_hotfix_slot` 存在则切回之并置 `prev_hotfix_slot = None, can_rollback_to_base = false`；若 `prev_hotfix_slot` 为 `None` 且 `can_rollback_to_base == true` 则切回 `base_slot` 并置 `can_rollback_to_base = false`；若两者皆空则**确定性返回 `Err(HotfixCommitError::NoRollbackTarget)`**（杜绝连续两次回滚越级跌回远古 `rev 0`！闭环 `M-03`）。
- **`highest_seen_rev: u64`（严格单调不回退水位线）**：每次成功 `commit_hotfix` 更新 `highest_seen_rev = highest_seen_rev.max(new_rev)`，回滚绝不降低 `highest_seen_rev`；新包提交强制要求 **`prepared.rev > self.highest_seen_rev`**（彻底封死回滚后重放故障包的无限死循环！闭环 `M-03`）。
- **`retired_slots: Vec<RetiredHotfixSlot>`**：Epoch/RCU 退役队列；换表或回滚时将淘汰槽推入队列，并在安全点（`call_depth == 0 && in_flight_coros == 0`）立刻 `drop` 释放其 `Tier1Engine`（`JITModule::free_memory()` 零页泄漏）。

### 3.2 两阶段热更提交状态机（Off-Thread Pre-flight + Safepoint Swap）

```text
[阶段 A：后台预检与 JIT 编译（零阻塞业务主线程）]
  PreparedHotfix::prepare(
      jhf_bytes: &[u8],
      trust_policy: &HotfixTrustPolicy,
      expected_app_id: Option<&str>,
      base_module: &VerifiedModule,
      abi_policy: &HotfixAbiPolicy,
      precompile_tier1: Option<fn(&VerifiedModule) -> Result<Box<dyn Tier1Engine>, String>>,
  ) -> Result<PreparedHotfix, HotfixReject>
    1. decode_and_verify_hotfix_pack(jhf_bytes, trust_policy, expected_app_id)
    2. 冷态语义兼容性校验（闭环 C-05）：
       调用 `jian_vm::layout::verify_cold_schema_entries(&base_module.module().cold_schemas, &hotfix_verified.module().cold_schemas)`
       -> 任何热更包引用的 `RequiredByHotfix` 冷态在基线中缺失或逐结构 `schema_hash` 不一致，立即返回 `HotfixReject::ColdSchemaMismatch { ... }`
    3. 导出接口与遮蔽校验（闭环 C-06 / m-02）：
       - 仅扫描热更包非 `__hotfix_priv$` 导出函数：若与 `base_module` 中任何非 `ModuleKind::Hotfix`（如 `State`/`Normal`）函数同名，立即拒绝并返回 `E_HOTFIX_SHADOWS_COLD_FN`
       - 若 `abi_policy` 指定 `RequiredExports(Vec<ExportSigSpec>)` 或 `MatchBaseHotfixExports`，强校热更包导出函数名、参数寄存器类型、`has_sret`、`is_async`、`ret_reg_ty` 与期望契约 100% 匹配，否则报 `E_HOTFIX_ABI_INCOMPATIBLE`
    4. 可选后台 Tier-1 预编译（借助 `BgCompileHandle::spawn` 或独立工作线程生成 `Box<dyn Tier1Engine>`，全过程零持有 `&mut Vm`）

[阶段 B：安全点原子换表（业务主线程，< 50µs）]
  vm.commit_hotfix(prepared: PreparedHotfix, external_inflight: usize) -> Result<HotfixCommitInfo, HotfixCommitError>
    1. 精确排空闸门：`self.call_depth == 0 && self.in_flight_coros == 0 && external_inflight == 0`
       -> 否则 `Err(HotfixCommitError::DrainPending { in_flight_coros, external_inflight })`
    2. 单调防重放：`prepared.rev > self.highest_seen_rev`
       -> 否则 `Err(HotfixCommitError::VersionDowngrade { highest_seen, found })`
    3. 基线绑定复核：`prepared.base_module_id == self.core.module.module_id()`（防跨 VM 误提交）
    4. 清空热更托管堆：`self.core.hot_heap.clear_all_on_hotfix_swap()`（递增全槽 `gen`、清零 `pinned` 与对象槽，彻底根除跨模块 `LayoutId` 与常量串混淆！闭环 C-02）
    5. 原子推进双槽与退役队列：`prev_hotfix_slot` 移入 `retired_slots`，`hotfix_slot` 移入 `prev_hotfix_slot`，装入新槽，更新 `highest_seen_rev` 与 `hotfix_epoch += 1`
    6. 立即 `reclaim_retired_hotfix_slots()` 释放旧 JIT 页

[阶段 C：单步 O(1) 回滚（< 10µs，零重编）]
  vm.rollback_hotfix(external_inflight: usize) -> Result<HotfixRollbackInfo, HotfixCommitError>
    1. 排空闸门：`call_depth == 0 && in_flight_coros == 0 && external_inflight == 0`
    2. 按 3.1 规则检查存在可回滚目标（否则 `Err(HotfixCommitError::NoRollbackTarget)`）
    3. `self.core.hot_heap.clear_all_on_hotfix_swap()`（同样硬清空热堆防跨版本 `LayoutId` 错乱）
    4. 故障槽移入 `retired_slots` 并立即释放，切回 `prev_hotfix_slot`（或 `base_slot`），不降低 `highest_seen_rev`
```

### 3.3 双槽执行路由与多槽协程归属隔离（闭环 `C-06`、`M-04`）

1. **清晰入口路由契约**：
   - **单文件/入口 `hotfix` 应用与桌面 `.exe`**：`Vm::run_main` 与 `HostLoop` 在 `hotfix_slot.is_some()` 且热更包置位 `jbc_flags::HAS_MAIN` 时优先以 `hotfix_slot` 的 `entry_fn_id` 为入口执行；否则运行 `base_slot` 的 `entry_fn_id`；
   - **冷热共存嵌入式宿主（`TiangZ` / `ATR` / Web Server）**：宿主事件循环通过 `vm.call_by_name` / `vm.spawn_coro_by_name` 调度冷态入口（始终在 `base_slot` 执行）与热层逻辑入口（`hotfix_slot` 存在且在 `fn_name_index` 命中时路由至 `hotfix_slot`，未命中则回退 `base_slot`）；明确约定 `base_slot` 内部静态 `Opcode::Call` 仅调用 `base_slot` 内冷态/辅助函数，绝不隐式跨槽跳跃（与 `state` 不可依赖 `hotfix` 的单向分层铁律 100% 对齐）。
2. **协程槽归属标记（`CoroInstance.origin_slot: CoroSlotOrigin`）**：
   - `CoroSlotOrigin::Base | CoroSlotOrigin::Hotfix { epoch: u64 }` 随 `spawn_coro*` 写入 `CoroInstance`；
   - `Vm::resume_coro` 与 `Vm::cancel_coro` 均依据 `inst.origin_slot` 自动套用 `with_active_hotfix_context`（纯安全 `std::mem::swap` RAII 守卫，换入/换出 `(module, fast_fns, cold_schema_by_layout, hot_counters, strings, const_string_count, dynamic_str_bytes)`）；
   - 保证 `cancel_coro` 归零时精确截断 `hotfix_slot.strings`（彻底消除热更协程取消后的动态串泄漏！闭环 `M-04`）；
   - `IncrementalGc` 扫描 `coro_pool` 时严格按 `inst.origin_slot` 跳过 `Base` 协程、仅使用 `hotfix_slot.module` 布局扫描 `Hotfix` 协程。

### 3.4 跨包热更编译调用图剪枝与内部私有重命名（闭环 `C-06`）

修改 `crates/jian-core/src/mir.rs:lower_project_to_jbc` 与单文件编译路径：
1. **单文件 `hotfix module;` 构建**：新增 `compile_hotfix_source_to_jbc(file, src)`，校验文件首行 `ModuleKind::Hotfix` 且无 `DefinedColdState`，**允许保留 `HAS_MAIN | HOTFIX_PACK`**（支撑桌面 `.exe` 与单文件热更工具）。
2. **多包 `hotfix_only_pkg_id = Some(pid)` 可达性闭包**：
   - 以目标 `hotfix` 包全部函数（若该包本身为入口 `hotfix` 应用且含合法 `main` 则保留 `HAS_MAIN`）为根做**静态调用图 BFS 可达闭包**，精确收集：① 目标 `hotfix` 包内全部函数与 `ImplMethod`；② 从根可达的跨包纯算 `Normal` 辅助函数；③ 仅由可达函数引用的 `MonoFn` 泛型单态化函数与 `OwnedIterNext` 拥有型迭代器 `next` 函数（彻底过滤冷态包私有的泛型实例化与迭代器，消除 ICE 与 `E_JBC_HOTFIX_VIOLATION`）；
   - 强校闭包内所有拉入的跨包函数不含 `StateBlock`/`StateMachine` 构造/变更与禁用高危效应；
   - 将**所有跨包拉入的 `Normal` 用户函数、所有跨包 `MonoFn` 泛型单态化函数、所有跨包 `ImplMethod` Trait/固有方法、以及所有合成 `OwnedIterNext` 拥有型迭代器函数**，在 `HOTFIX_PACK` 编译路径下一律强制重写 `module_kind = ModuleKind::Hotfix`（`fn_flags |= IS_HOTFIX`）并统一冠以内部私有合成前缀 **`__hotfix_priv$`**（不入 `hotfix_slot.fn_name_index`，不参与 `E_HOTFIX_SHADOWS_COLD_FN` 检查，彻底闭环 `C-06` / `M-R2-01`）。

---

## 4. 支柱 3：`std::hot` 隔离托管堆（5 大容器 + 零冷开销精确根栈 + Arena/步进 GC）

### 4.1 语言层导入、所有权、深拷贝与借用迭代语义（`crates/jian-core/src/std_hot.rs`）

- **零文件虚拟标准库包 `std::hot`**：
  - 支持 `import std::hot [as alias];`、`import std::hot::List [as L];`、`import std::hot::{ StrBuf, List, Map, Set, Json };`；
  - **强冷热防火墙**：
    - 非 `ModuleKind::Hotfix` 模块导入 `std::hot` 报 **`E_STD_HOT_REQUIRES_HOTFIX`**；
    - `const` / `const fn` / `requires` / `ensures` / `when` 守卫使用 `std::hot` 类型报 **`E_CONST_INVALID_TYPE`** / **`E_STD_HOT_FORBIDDEN_IN_PURE`**；
    - `effect` 方法签名及 `StateBlock` / `state machine` 字段禁止直接或传递携带 `std::hot` 类型（报 **`E_STD_HOT_FORBIDDEN_ELEM`**）；
    - `List<T>` / `Map<K, V>` / `Set<T>` 实参禁止 `StateBlock`、`StateMachine`（`MoveLinear`）、`StateView<S>`、`Slice<T>`、`Iter`（报 **`E_STD_HOT_FORBIDDEN_ELEM`**）；
    - `Map<K, V>` 的键 `K` 与 `Set<T>` 的元素 `T` 必须可哈希/可判等（`Bool`、整数、`Fixed`、`Bps`、`Str`、`FixedStr<N>` 或不含 `HotHandle` 的 `@derive(Eq)` 值结构体/枚举；否则报 **`E_STD_HOT_UNHASHABLE_KEY`**）。
- **所有权与容器访问唯一契约（闭环 `C-03`、`M-06`）**：
  - 5 大 `std::hot` 类型均为 **`OwnershipKind::MoveCloneable`**（按值传递即转移句柄，绝无隐式可变共享别名）；
  - **`List::pop() -> Option<T>`** 与 **`Map::remove(k) -> Option<V>`**：真正从容器移出所有权（零克隆支持任意 `MoveCloneable` 嵌套，如 `List<List<I64>>`）；
  - **`List::get(idx) -> Option<T>`**、**`Map::get(k) -> Option<V>`**、**`for x in list`** 与 **`list.iter()`**：
    - 对 `ValueCopy` 元素零克隆直接拷贝返回值；
    - 对 `MoveCloneable` 元素（如嵌套 `List<List<I64>>`、`Map<Str, Json>`、`List<RingBuf<I64, 4>>`），执行**受 `max_hot_heap_bytes` 与 Fuel 配额保护的深拷贝**（绝不浅复制裸 `HotHandle` 制造双可变别名！）；
  - **`list.iter()` 正式纳入非逃逸借用层 `Iterator`（`IterPipeKind::HotListRef { elem }`）**：接入既有 6 组合子 + 8 终端消费者，严禁跨 `await` / 返回 / 存入结构体，并复用既有 `for_frozen_roots` 在迭代期间静态冻结源 `list` 禁止调用 `.push`/`.pop`/`.set`/`.clear`（彻底杜绝迭代器失效！）。
- **`@derive` 与 `format` 精确边界（闭环 `C-03`）**：
  - **`@derive(Bytes, Json)`**：编译期与 `jbc_verify` 双重**严禁**任何含 `CONTAINS_HOT_HANDLE` 的类型使用（报 `E_DERIVE_UNSUPPORTED_TARGET` / `E_DERIVE_BYTES_UNSUPPORTED_FIELD`），彻底阻断经 `LayoutFromBytes` 伪造 `HotHandle`；
  - **`@derive(Eq)`**：允许，且 `layout_flags::CONTAINS_HOT_HANDLE` **强制清除 `POD_BITWISE_EQ`**，由 `VmCore::agg_eq_at` 深度有界（`<= 64`）递归调用 `hot_eq` 做值相等比较；
  - **`@derive(Clone)`**：允许；`mir_iter.rs` 对单 `HotHandle` 生成 `Opcode::HotClone`，对含 `CONTAINS_HOT_HANDLE` 的复合类型（`Struct`/`Enum`/`Option`/`Result`/`Array`/`RingBuf`）生成 **`Opcode::HotCloneAgg`**（按布局与活跃和类型 `tag` 递归深克隆内部全部 `HotHandle` 到新槽位，100% 保持零共享可变别名不变量！）；
  - **`@derive(Debug)` 与 `format("{}", x)`**：完整支持 5 大 `std::hot` 类型与含 `CONTAINS_HOT_HANDLE` 复合类型，在 `derive_codec::format_layout_debug_*` 中传入 `&HotHeap` 执行深度 `<= 64` 且受单串长度上限约束的确定性格式化。

### 4.2 5 大托管类型规范 API 总表（闭环 `M-05`、`M-06`）

| 类型 | 构造器 | 核心方法 |
| :--- | :--- | :--- |
| **`StrBuf`** | `StrBuf::new()`、`StrBuf::with_cap(cap: U64)`、`StrBuf::from_str(s: Str)` | `.len() -> U64`、`.is_empty() -> Bool`、`.push_str(s: Str) -> Unit`、`.push_byte(b: U8) -> Unit`、`.clear() -> Unit`、`.as_str() -> Str`、`.clone() -> StrBuf`、`==`/`!=`、`Debug` |
| **`List<T>`** | `List::new()`、`List::with_cap(cap: U64)` | `.len() -> U64`、`.is_empty() -> Bool`、`.push(v: T) -> Unit`、`.pop() -> Option<T>`、`.get(idx: U64) -> Option<T>`、`.set(idx: U64, v: T) -> Bool`、`.clear() -> Unit`、`.iter()`（非逃逸借用迭代器）、`for x in list`、`.clone() -> List<T>`、`==`/`!=`、`Debug` |
| **`Map<K, V>`** | `Map::new()` | `.len() -> U64`、`.is_empty() -> Bool`、`.insert(k: K, v: V) -> Option<V>`、`.get(k: K) -> Option<V>`、`.contains_key(k: K) -> Bool`、`.remove(k: K) -> Option<V>`、`.clear() -> Unit`、`.keys() -> List<K>`、`.clone() -> Map<K, V>`、`==`/`!=`、`Debug` |
| **`Set<T>`** | `Set::new()` | `.len() -> U64`、`.is_empty() -> Bool`、`.insert(v: T) -> Bool`、`.contains(v: T) -> Bool`、`.remove(v: T) -> Bool`、`.clear() -> Unit`、`.to_list() -> List<T>`、`.clone() -> Set<T>`、`==`/`!=`、`Debug` |
| **`Json`** | `Json::null()`、`Json::bool(b: Bool)`、`Json::int(n: I64)`、`Json::decimal_str(s: Str) -> Result<Json, Str>`、`Json::str(s: Str)`、`Json::array()`、`Json::object()`、`Json::parse(s: Str) -> Result<Json, Str>` | `.stringify() -> Str`、`.is_null() -> Bool`、`.as_bool() -> Option<Bool>`、`.as_i64() -> Option<I64>`、`.as_decimal_str() -> Option<Str>`、`.as_str() -> Option<Str>`、`.len() -> U64`、`.get_index(i: U64) -> Option<Json>`、`.get_field(k: Str) -> Option<Json>`、`.push(v: Json) -> Bool`、`.set_field(k: Str, v: Json) -> Bool`、`.remove_field(k: Str) -> Bool`、`.keys() -> List<Str>`、`.clone() -> Json`、`==`/`!=`、`Debug` |

- **`Json` 唯一物理表示与 RFC 8259 严格规则（闭环 `M-05`）**：
  - 锁死为**纯内联值树 `HotJsonNode`**（`Null | Bool(bool) | Int(i64) | DecimalStr(Box<str>) | Str(Box<str>) | Array { items: Vec<HotJsonNode>, height: u8, bytes: usize } | Object { entries: Vec<(Box<str>, HotJsonNode)>, height: u8, bytes: usize }`），天然无任何引用环；
  - 全入口硬上限：`Json::parse`、`Json::push`、`Json::set_field` 均强制校验合并后子树高度 **`height <= 64`**（超深 `parse` 返 `Result::Err`，`push`/`set_field` 返 `false`），并在深克隆/写入子值前预检 **`bytes_used + delta <= max_hot_heap_bytes`**（杜绝 `HotJsonOp::Push(r0, r0)` 恶意倍增 OOM 或栈溢出！）；
  - RFC 8259 数字与重复键规则：合法 JSON 数字若无 `.`/`e`/`E`、非 `-0` 且落入 `i64::MIN..=i64::MAX` 存为 `Int(i64)`，其余合法 RFC 8259 数字词素（超 `i64` 大整数、`-0`、小数、指数）原样校验并保留为 `DecimalStr`（单数字词素长度 `<= 128B`，绝不展开指数）；重复对象键采用「保留首次插入位置、后值覆盖前值并精准扣减旧值字节配额」。

### 4.3 `.jbc` v0.4 扩展与 6 阶段 Bytecode Verifier 约束

- **`JBC_FORMAT_MINOR` 升级至 `4`**（完整向后兼容解码 `v0.1` / `v0.2` / `v0.3`）。
- **`layout_flags::CONTAINS_HOT_HANDLE: u16 = 1 << 4`**（`ALL_KNOWN = 0x1F`），传递传播并**强制清除 `POD_BITWISE_EQ`**。
- **`LayoutKind` 新增 5 种叶布局**（`size = 8, align = 8`，`is_leaf() == true`）：`HotStrBuf`、`HotList { elem_layout }`、`HotMap { key_layout, val_layout }`、`HotSet { elem_layout }`、`HotJson`。
- **`RegTy` 新增 `RegTy::HotHandle(LayoutId)`**（wire tag `18` + `u32` `LayoutId`）：`is_handle() == true`（P5B 必初始化校验）、`is_non_suspendable_ptr() == false`（安全跨 `await`）、`is_capturable_pure_val() == false`（禁 `with` 捕获）；同步将 `jbc.rs` 中的 `RegTy::from_leaf_layout_kind(&LayoutKind)` 扩展为 `RegTy::from_leaf_layout(lid: LayoutId, kind: &LayoutKind)`，对 5 种 `LayoutKind::Hot*` 返回 `Some(RegTy::HotHandle(lid))`（闭环 `m-R2-01`）。
- **新增 12 条 `.jbc` v0.4 操作码（`0xB0..=0xBB`）**：
  `HotNew (0xB0)`, `HotClone (0xB1)`, `HotCloneAgg (0xB2)`, `HotLen (0xB3)`, `HotClear (0xB4)`, `HotStrBufOp (0xB5)`, `HotListOp (0xB6)`, `HotMapOp (0xB7)`, `HotSetOp (0xB8)`, `HotJsonOp (0xB9)`, `HotEq (0xBA)`, `HotGcSafepoint (0xBB)`。
  （同时扩展 `disasm` 反汇编器全量支持 `0xB0..=0xBB` 与 `HotHandle(L)`！）
- **6 阶段 Verifier 强拦截规则（`jbc_verify.rs`）**：
  1. P2：`StateBlock`、`StateMachine`、`StateMachineEvent`、`ColdSchemaEntry` 禁止 `CONTAINS_HOT_HANDLE`；`HotList`/`HotMap`/`HotSet` 内部布局禁止 `CONTAINS_STATE_OR_SM` 且**`layout_children` 必须纳入 `HotList`/`HotMap`/`HotSet` 子布局**以保证 `LayoutTable` 严格无环（闭环 `m-R2-01`）；含 `CONTAINS_HOT_HANDLE` 布局禁止置位 `POD_BITWISE_EQ`；
  2. P3：仅 `f.module_kind == ModuleKind::Hotfix` 允许 `RegTy::HotHandle(_)`、含 `CONTAINS_HOT_HANDLE` 的 `frame_slots`/`sret` 与 `0xB0..=0xBB` 指令（违者 `E_JBC_HOT_HANDLE_FORBIDDEN`）；
  3. P4：严格校验所有 `Hot*` 操作码的 `aux`、源/目标寄存器 `HotHandle(L)` 与 `L` 具体种类匹配；严格禁止 `LayoutToBytes` / `LayoutFromBytes` / `LayoutToJson` / `LayoutFromJson` 操作任何 `CONTAINS_HOT_HANDLE` 布局；
  4. P5：所有 `RegTy::HotHandle(_)` 纳入必初始化数据流校验。

### 4.4 `HotHeap` 值语义深驻留、精确热帧根栈与双模回收引擎（闭环 `C-01`、`C-02`、`M-05`、`m-04`）

1. **值语义深驻留与规范 `HotKey`（闭环 `C-02`）**：
   - `HotVal` 枚举（存于 `List` / `Map` 值槽，**绝不存瞬态 `VmCore.strings` 下标**）：
     `Unit | Bool(bool) | Scalar(u64) | I128(i128) | Str(Box<str>) | HotHandle(u64) | AggBytes { raw: Box<[u8]>, strs: Box<[(usize, Box<str>)]>, hot_handles: Box<[(usize, u64)]> }`
     - 入堆时：按 `LayoutId` 递归解析源值（若为 `Enum`/`Option`/`Result` 则按活跃 `tag` 提取），将一切嵌套 `Str` 深拷贝为自持 `Box<str>` 并记录相对偏移，将一切嵌套 `HotHandle` 记入 `hot_handles`（供三色 GC 精准追踪与写屏障保护！）；
     - 出堆时：将自持 `Box<str>` 重新驻留进当前活跃 `VmCore.strings`，并按需深克隆 `hot_handles` 写入目标寄存器/栈槽；
   - **`HotKey` 规范语义键**：构造时按 `LayoutId` 递归标准化编码（`Str` 写 UTF-8 长度+内容、`FixedStr` 仅写有效前缀、`RingBuf` 写逻辑 FIFO 元素、`Struct`/`Enum` 跳过填充字节仅编活跃字段），彻底消除动态串与常量串下标不同导致的哈希失真！
   - **`Map` / `Set` 确定性插入序 + 墓碑自动紧缩（闭环 `m-04`）**：`entries: Vec<Option<(HotKey, HotVal)>>` + `index: HashMap<HotKey, usize>`；删除置 `None` 并递增 `tombstones`；当 **`tombstones > entries.len() / 2 && entries.len() >= 16`** 时，按原相对插入序线性紧缩 `entries`、重建 `index` 并即时释放扣减 `approx_bytes`，杜绝长时增删墓碑膨胀 OOM！

2. **零冷路径开销的精确活跃热帧根栈（Shadow Hot Frame Stack，闭环 `C-01`）**：
   - 编译/预解码期为每个 `JbcFunc` 静态计算布尔标记 `uses_hot_handles: bool`（`reg_types` 含 `HotHandle` 或 `frame_slots`/`sret` 含 `CONTAINS_HOT_HANDLE`）；所有 `State`/`Normal` 及纯标量 `Hotfix` 函数该标记恒为 `false`（0 指令、0 运行期开销！）；
   - `VmCore` 维护预分配栈 **`active_hot_frames: Vec<ActiveHotFrame>`**：
     ```rust
     pub struct ActiveHotFrame {
         pub is_hotfix_slot: bool,
         pub fn_id: usize,
         pub reg_base: usize,   // 镜像寄存器窗起点（位于 VmCore.reg_stack）
         pub frame_base: usize, // 局部帧槽起点（位于 VmCore.stack_mem）
     }
     ```
   - **Tier-0 与运行中协程帧同步（闭环 `C-R2-02`）**：
     - Tier-0 同步函数仅当 `fast_fns[f_idx].uses_hot_handles` 时，入帧 `push`、出帧（含陷阱返回）RAII `pop`；
     - `CoroInstance` 新增 `active_hot_frames: Vec<ActiveHotFrame>`（与 `handler_nodes` 同构）：在 `swap_in_coro` / `swap_out_coro` 中与 `VmCore.active_hot_frames` 成对 `std::mem::swap`，并在 `push_coro_frame` / `inst.frames.pop()` 时按 `uses_hot_handles` 同步推入/弹出——确保 `drive_coro` 通过 `.take()` 将在跑 `CoroInstance` 移出 `coro_pool` 期间，当前运行协程及其外层 `AwaitCall` 异步帧持有的全部 `HotHandle` 始终处于 `VmCore.active_hot_frames` 精确根视图内！
   - **Tier-1 JIT 路径（含同步与协程分段，闭环 `C-R2-02`）**：
     - 仅当 `uses_hot_handles == true` 时，同步函数序言在 `VmCore.reg_stack` 预留本帧 `HotHandle` 镜像区、**同步推进 `VmCore.reg_top`**（防止随后经 `rt.call_fallback` / `with` 处理器回退调用 Tier-0 子函数时被 `.fill(0)` 覆写父帧镜像槽）、将形参中的初始 `HotHandle` 写入镜像槽，并推入 `ActiveHotFrame`；
     - 在 **`lower.rs` `ret_epilogue_blk`**（统一覆盖正常返回与全部 VM Trap 返回：`DivByZero`、`HotHeapOom`、`OutOfFuel` 等）配对弹出 `ActiveHotFrame` 并恢复 `VmCore.reg_top`；`rt_helpers.rs` `UnwindRollbackMark` 额外记录 `(hot_frame_len, reg_top)` 仅作宿主回调 Rust FFI `panic!` 时的兜底清理；
     - 在每个可能触发热堆分配或子调用的站点（`hot_heap_op`、`Call`、`EffectCall`）**之前**，Cranelift IR 将当前活跃的 `RegTy::HotHandle` `Variable` 刷新写入对应 `reg_stack[reg_base + r]` 镜像槽；
     - 协程分段模式同样在调用 `hot_heap_op` / `Call` / `EffectCall` 前同步刷新活跃 `HotHandle` 寄存器至 `coro.reg_stack`；
   - **和类型活跃变体引导扫描**：扫描 `stack_mem[frame_base..]` 中带 `CONTAINS_HOT_HANDLE` 的 `frame_slots` 时，遇 `Option`/`Result`/`Enum` **先读 `tag_bytes` 解出活跃变体 `tag`**，仅沿该激活变体的 `VariantDesc.fields` 递归定位 `HotHandle`，绝不误扫未激活变体中的整数位模式！
   - **单指令原语原子性**：单条 `Hot*` 字节码指令的多对象内部分配阶段（如 `HotCloneAgg`、`Map::keys`）禁止中途推进 `Sweeping` 并显式将中间未挂树句柄传入 `temp_roots: &[u64]`，彻底杜绝原生辅助中途误回收！

3. **双模回收机制与宿主管根 API（闭环 `C-R2-01`、`M-05`、`M-06`）**：
   - **`HotHeapMode::CallArena`（默认）**：顶层返回且 `call_depth == 0 && in_flight_coros == 0 && pinned_count == 0` 时执行 `O(1)` `reset_arena()`（清空 `active_indices`、保留底层缓冲容量上限、归零 `bytes_used`、`arena_resets += 1`）；
   - **`HotHeapMode::IncrementalGc { max_step_us: u64, alloc_trigger_bytes: usize }`（默认 `100µs`, `64 KiB`）**：
     - **完整三色增量标记-清扫状态机（`Idle -> Marking -> Sweeping -> Idle`）**：
       1. **Dijkstra 写屏障（Write Barrier）**：`gc_phase == Marking` 期间，向任意 `HotObj` 写入子句柄若为 `White` 即标 `Gray` 推入 `gray_stack`，新分配对象直接涂 `Black`；
       2. **读出/提取屏障（Read-Out Barrier，0 字节码与 0 JIT 指令开销，闭环 `C-R2-01`）**：`gc_phase == Marking` 期间，凡从 `HotObj` 读出、移出或克隆返回至 VM 寄存器/栈槽的任何 `HotHandle`（涵盖 `List::get/pop/iter`、`Map::get/remove`、`HotClone`/`HotCloneAgg` 提取的子句柄及 `AggBytes.hot_handles`），若对应槽为 `White` 立即标 `Gray` 并推入 `gray_stack`，彻底阻断 `let inner = outer.pop(); outer.clear();` 引发的读出逃逸 UAF；
       3. **增量 `Sweeping` 游标着色不变式（闭环 `C-R2-01`）**：`Sweeping` 推进 `sweep_cursor` 时，遇 `White && pinned == 0` 立即回收，遇 `Black`（或 `pinned > 0`）将其颜色复位回 `White`；在 `gc_phase == Sweeping` 期间新分配槽 `idx` 时，若 **`idx >= sweep_cursor` 必须涂 `Black`**（待本轮游标扫过时自动翻回 `White` 不被误杀），若 **`idx < sweep_cursor` 必须涂 `White`**；
     - 单步 `step_incremental_gc` 受工作量步数与 `Instant::now()` 耗时双重预算限流（`< max_step_us`）；
     - 宿主跨调用钉根 API（仅在当前 `hotfix_rev` 内有效，热更切换时统一清空）：
       `pub fn pin_hot_root(&mut self, handle: u64) -> Result<(), VmTrap>` / `pub fn unpin_hot_root(&mut self, handle: u64) -> bool`。
   - **按工作量比例 Fuel 计费与 Tier-0/Tier-1 同步（闭环 `M-05`）**：
     - 所有 `O(N)` 热堆操作（`HotClone`/`HotCloneAgg`/`HotEq`/`Json::parse`/`Json::stringify`/`Map::keys`/`Set::to_list`/`StrBuf::push_str`）按 `1 + (work_items_or_bytes / 64)` 扣减 `VmCore.fuel_remaining`（配额不足即抛 `VmTrap::OutOfFuel`）；
     - Tier-1 JIT `lower.rs` 在调用 `rt_table.hot_heap_op` 前**强制将 `v_since` 刷新回 `ctx.fuel_remaining`**，保证 Tier-0 与 Tier-1 在完全相同的节点触发 `OutOfFuel`！

### 4.5 Tier-1 Cranelift JIT / `--aot` 同步清单（闭环 `m-03`）

- **`JitRtTable` 扩展至 18 槽**（`JIAN_AOT_ABI_VERSION` 从 `2` 升至 `3`），同步更新 `crates/jian-jit/src/abi_ctx.rs`：
  - 新增第 18 槽 `pub hot_heap_op`；
  - 新增 `TRAP_HOT_HEAP_OOM: u32 = 14`，同步更新 `vm_trap_to_jit_code`、`jit_code_to_vm_trap` 与 `jit_vm_ctx_and_rt_table_repr_c_alignment` 单测（`18 * size_of::<usize>()`）；
  - `AotCompiler` / `AotEngine` 与 `CraneliftJitEngine` 共用 `lower.rs`，完整支持含 `0xB0..=0xBB` 的 `HOTFIX_PACK` 与常规模块编译执行。

---

## 5. 支柱 4：桌面单文件 `.exe` 分级热更新协议与 `jian hotfix` CLI

### 5.1 桌面双槽分级热更新管理器（`crates/jian-vm/src/desktop_update.rs`，闭环 `C-04`、`C-05`、`M-02`、`M-07`）

- **单文件 `.exe` 编译期嵌入信任公钥（闭环 `M-02`、`m-R2-01`）**：
  - 扩展 `exe_pack.rs` 可选嵌入 `EmbeddedHotfixConfig`（受 `trailing_sha256` 保护的只读配置尾块）：`jian build --exe --hotfix-pubkey <pubfile> --app-id <id>` 将 32B 公钥与 `app_id` 焊死在可执行体尾标载荷中；同步更新 `strip_verified_trailer_len` 与 `parse_embedded_payload_from_slice` 支持带 `EmbeddedHotfixConfig` 的完整尾标剥离与解析，杜绝自重打包残留旧尾标；
  - 启动时若可执行体已内嵌信任公钥，**严禁**被外部命令行 `--hotfix-pubkey` 覆写替换（彻底堵死本地快捷方式参数劫持绕过验签！）。
- **`state.meta` 确定性定长格式（`<hotfix_dir>/state.meta`）**：
  - `magic: [u8; 12] = *b"JIAN_DHS_V1\0"`
  - `active_slot: u8`（`0 = EmbeddedBase, 1 = SlotA, 2 = SlotB`）
  - `prev_slot: u8`
  - `health_state: u8`（**3 态防死锁状态机**，闭环 `C-04`：`0 = Healthy`, `1 = StagedPendingFirstBoot`, `2 = TrialBootInProgress`）
  - `reserved: u8 = 0`
  - `active_rev: u64`
  - `prev_rev: u64`
  - `highest_seen_rev: u64`（防故障包重放水位，闭环 `M-03`）
  - `base_jbc_sha256: [u8; 32]`（基线 `.exe` 整包升级识别指纹，闭环 `M-07`）
  - `trailing_sha256: [u8; 32]`
- **全生命周期防变砖闭环（闭环 `C-04`、`M-07`）**：
  1. **并发启动锁保护**：进入 `load_startup_hotfix` / `stage_and_activate` 前获取 `<hotfix_dir>/hotfix.lock` 排他锁（基于 `create_new` + stale PID/超时清理或文件排他尝试），若探测到另一实例正在执行试启动，只读沿用当前已健康槽而不误触发崩溃回滚；
  2. **基线整包升级自清理与损坏自愈**：启动时若 `state.meta` 损坏/SHA-256 失配，或 `state.meta.base_jbc_sha256 != sha256(embedded_base_jbc)`（说明用户安装了新版整包 `.exe`），自动清空旧 `slot_a.jhf`/`slot_b.jhf` 并重置 `state.meta` 回内嵌基线（`active_slot = 0, health_state = 0`）；
  3. **`stage_and_activate(jhf_bytes, trust_policy, expected_app_id, base_verified, base_jbc_bytes, abi_policy)`**：
     - 全量验签 + Verifier + `verify_cold_schema_entries(&base.cold_schemas, &hotfix.cold_schemas)`；
     - 若冷态 Schema 不兼容：返回 **`Ok(DesktopApplyOutcome::RequiresFullUpgrade { state_name, expected_hex, found_hex })`**（不动盘！）；
     - 校验 `pack.hotfix_rev > state.highest_seen_rev`；
     - **未验证槽保护与原子写盘（闭环 `M-R2-02`）**：**仅当旧 `state.health_state == 0 (Healthy)` 时**才将 `prev_slot = old_active, prev_rev = old_active_rev`；若旧 `state.health_state != 0`（说明 `old_active` 尚未经过首帧 `mark_healthy()` 验证），必须保留原已验证健康的 `prev_slot / prev_rev` 不变，直接选取非 `prev_slot` 的另一槽位写入新包（即使覆写未启动的旧暂存槽亦绝不污染健康回滚点）；
     - 写入目标槽临时文件 `<slot>.tmp.<pid>` → `file.sync_all()` → `fs::rename`（读/写均立即释放文件句柄避免 Windows `ERROR_SHARING_VIOLATION`；目录 `sync_all` 仅在 `#[cfg(unix)]` 调用）；
     - 原子更新 `state.meta`：`active_slot = new_slot`, `active_rev = new_rev`, `highest_seen_rev = new_rev`, **`health_state = 1 (StagedPendingFirstBoot)`**（`prev_slot`/`prev_rev` 按上述规则保留或推进）；
  4. **`load_startup_hotfix(...)`**：
     - 读 `state.meta`：
       - 若 `health_state == 1 (StagedPendingFirstBoot)`：先原子推进写盘为 **`health_state = 2 (TrialBootInProgress)`** 并 `sync_all`，随后加载返回新槽 `.jhf` 进入首帧试启动；
       - 若 `health_state == 2 (TrialBootInProgress)`：说明上次试启动未抵达 `mark_healthy()` 即崩/Trap！立即回滚 `active_slot = prev_slot`, `active_rev = prev_rev`, `prev_slot = 0`, `health_state = 0 (Healthy)`（保留 `highest_seen_rev` 永久封禁该故障包）并清理故障槽文件；
       - 若 `health_state == 0 (Healthy)`：直接校验并加载 `active_slot`（若加载失败则自动降级回内嵌基线）；
  5. **`mark_healthy()`**：首帧健康检查通过后原子将 `health_state` 置 `0 (Healthy)`。

### 5.2 新增 CLI 子命令与双语诊断码登记（闭环 `m-01`、`m-02`）

- **`jian hotfix` CLI 子命令组（`src/main.rs`）**：
  - `jian hotfix keygen -o <prefix> [--seed-file <path>] [--force]`
  - `jian hotfix build <file.jian|dir|Jian.toml> [-p <pkg>] --rev <N> [--app-id <id>] [--sign-key <keyfile>] [--key-id <id>] [-o <out.jhf>]`
  - `jian hotfix verify <file.jhf> [--pubkey <pubfile>] [--app-id <id>] [--base <base.jbc>] [--allow-unsigned] [--format text|json] [--lang zh|en]`
  - `jian build --exe` 支持 `--hotfix-pubkey <pubfile>`、`--app-id <id>`；`jian run` / 单文件 `.exe` 支持 `--hotfix-dir <dir>`（未内嵌公钥的开发态方可传 `--hotfix-pubkey`）。
- **新增诊断码（100% 成对登记至 `locales/zh.messages` 与 `locales/en.messages`）**：
  1. `E_STD_HOT_REQUIRES_HOTFIX`
  2. `E_STD_HOT_FORBIDDEN_ELEM`
  3. `E_STD_HOT_UNHASHABLE_KEY`
  4. `E_STD_HOT_FORBIDDEN_IN_PURE`
  5. `E_JBC_HOT_HANDLE_FORBIDDEN`
  6. `E_HOTFIX_INVALID_PACK`
  7. `E_HOTFIX_SIGNATURE_INVALID`
  8. `E_HOTFIX_VERSION_DOWNGRADE`
  9. `E_HOTFIX_SHADOWS_COLD_FN`
  10. `E_HOTFIX_ABI_INCOMPATIBLE`
  11. `E_HOTFIX_DRAIN_PENDING`
  12. `E_VM_HOT_HEAP_OOM`

---

## 6. 完整测试用例规格矩阵（Stage-1 强制配套，闭环 `M-08`）

### 6.1 核心功能、安全与双端对拍矩阵（`T4-01..T4-17`）

| 套件文件 | 编号 | 测试场景与精确硬断言 |
| :--- | :--- | :--- |
| **`tests/step4_ed25519_and_hotfix_pack.rs`** | `T4-01` | **RFC 8032 §7.1 官方向量全对拍**：TV1（空消息）、TV2（1B）、TV3（2B）、TV4（1023B）公钥推导 + 确定性签名 + 验签 100% 字节一致。 |
| | `T4-02` | **Ed25519 严格无余因子抗攻击矩阵**：单比特篡改消息/签名/公钥、非规范 `S >= L`、非规范 `y >= p`、`x == 0 && sign == 1` 负零点、8 个小阶点公钥、**对合法签名 `R` 叠加非零 8 阶挠点 `R' = R + T` 验证严格拒绝（零 8 重可塑性）**。 |
| | `T4-03` | **`JIAN_HTF_V1` 编解码与防跨服务重放**：正常往返、篡改 `hotfix_rev`/`pack_cold_table_hash`/`target_app_id`/`key_id` 重算 SHA-256 仍被 Ed25519 拒绝、跨服务 `app_id` 不匹配被拒绝、未签名包被 `RequireEd25519` 拒绝但被 `AllowUnsignedDev` 放行。 |
| | `T4-04` | **CLI `jian hotfix keygen / build / verify` 端到端**：密钥生成（验证已有文件 `create_new` 拒绝覆盖）→ 5ms 内编出含跨包纯 `normal` 辅助函数的多包热更 `.jhf`（验证 `__hotfix_priv$` 私有重命名且不触发 `E_HOTFIX_SHADOWS_COLD_FN`）→ `verify` 正反双语 JSON 校验。 |
| **`tests/step4_std_hot_and_gc.rs`** | `T4-05` | **`std::hot` 5 大容器全语义 + 确定性 + 墓碑紧缩**：`StrBuf`、`List<T>`（含 `list.iter()` 6 组合子+8 消费者与嵌套 `List<List<I64>>` 深拷贝隔离）、`Map<K, V>`（插入序确定性 + 动态串 `"ab"+"c"` 命中常量串 `"abc"` + 连续增删 1,000 次触发墓碑紧缩不 OOM）、`Set<T>`、`Json`（RFC 8259 转义、`I64` vs 超 `i64`/`-0`/小数/指数 `DecimalStr` 保留不展开、重复键保序覆盖、`stringify` 往返）。 |
| | `T4-06` | **冷热防火墙与 `@derive` 反例矩阵**：`state`/`normal` 导 `std::hot` (`E_STD_HOT_REQUIRES_HOTFIX`)；禁装 `StateView`/`StateMachine`/`Slice` (`E_STD_HOT_FORBIDDEN_ELEM`)；不可哈希键 `Map<List<I64>, I64>` (`E_STD_HOT_UNHASHABLE_KEY`)；`const` 用 `StrBuf` (`E_CONST_INVALID_TYPE`)；`for x in list { list.push(1); }` 借用冲突；含 `HotHandle` 结构体禁 `@derive(Bytes, Json)`；恶意 `.jbc` 在非 `Hotfix` 函数或 `StateBlock` 用 `HotHandle` (`E_JBC_HOT_HANDLE_FORBIDDEN`)。 |
| | `T4-07` | **`@derive(Clone, Eq, Debug)` 与 `HotHandle` 复合深拷贝隔离（闭环 `C-03`）**：包裹 `List`/`Map`/`Json` 的 `Struct`/`Enum`/`Option` 执行 `.clone()` 后修改副本断言原值 100% 未被串改、`==`/`!=` 按结构值判等（非句柄号）、`format("{}", wrap)` 正常输出。 |
| | `T4-08` | **双模回收 + 跨调用 `Str` 安全 + 热更清堆隔离（闭环 `C-02`）**：`CallArena` 连跑 10,000 次验证每次 `bytes_used == 0`、`arena_resets == 10_000`；`IncrementalGc` + `pin_hot_root` 跨调用存取 `List<Str>` / `Map<Str, I64>` / `List<StructWithStr>` 并穿插大量新动态串，验证 0 串台泄密、0 悬垂、`max_gc_step_us <= 100µs`；`commit_hotfix` 后断言旧 `HotHeap` 已清空。 |
| | `T4-09` | **Tier-1 JIT、运行中协程与三色增量 GC 精确根保护（闭环 `C-01`、`C-R2-01`、`C-R2-02`、`m-R2-02`）**：① 在 `--features jit` `JitEager` 模式下运行循环+嵌套子调用（含回退触发 Tier-0 子调用以验证 `VmCore.reg_top` 不覆写镜像槽），调用者帧同时在 Cranelift 硬件寄存器与 `Option<List<I64>>` / `Enum` 栈槽持有活跃 `HotHandle`，中途触发完整 `Marking -> Sweeping` 周期（并包含 `Enum::Int(42)` 伪装整数位模式校验）；② 显式验证 `Marking` 期间执行 `let inner = outer.pop(); outer.clear();` 后 `inner` 经读出屏障 100% 存活；③ 显式验证增量 `Sweeping` 期间穿插在 `sweep_cursor` 前后的新分配对象 100% 不被误杀且 `Black` 正确复位；④ 在运行中的 `async fn` 协程（含外层 `AwaitCall` 帧）内触发 `IncrementalGc`，验证活跃句柄 100% 存活、垃圾对象被清扫。 |
| | `T4-10` | **恶意 `Json` 深度/倍增防炸弹 + 按工作量 Fuel 计费 Tier-0/Tier-1 对拍（闭环 `M-05`）**：手造 `.jbc` 执行 `HotJsonOp::Push(r0, r0)` 自追加、循环构造超 64 层深树被拒、超配额抛 `VmTrap::HotHeapOom`、小 Fuel 下大 `Json`/`List` 克隆在 Tier-0 与 Tier-1 JIT 同点触发 `OutOfFuel`；验证既有冷路径 L4 零堆回归 `== 0`。 |
| | `T4-11` | **L1 UI 双语快照 + `disasm` v0.4 + L2 `std::hot` 差分对拍**：补齐 `tests/ui/fail/` 的 `E_STD_HOT_*` 中英双语黄金快照；验证 `jian disasm` 反汇编含 `0xB0..=0xBB` 的 `.jbc` v0.4；在 Tier-0 与 Tier-1 JIT 对拍随机生成的 `std::hot` 程序 0 偏差。 |
| **`tests/step4_hotfix_runtime_and_l5.rs`** | `T4-12` | **场景 1 — Web `request_handler` 在线热更**：10,000 次高并发模拟请求（实测吞吐 >= 5,000 QPS），后台编译 v2（含 `std::hot::Json`）安全点换表 `< 5ms`、0 丢冷态计数、`< 1ms` 回滚恢复 v1。 |
| | `T4-13` | **场景 2 — 桌面 `.exe` 3 态防变砖 + 双暂存防覆盖 + 整包升级自清旧槽（闭环 `C-04`、`M-02`、`M-07`、`M-R2-02`、`m-R2-02`）**：打包嵌入信任公钥的单文件 `.exe` → 验证 CLI `--hotfix-pubkey` 无法覆写内嵌公钥 → `stage_and_activate(v1)`（`state=1`）→ 首启 `load_startup_hotfix`（推至 `state=2` 并成功执行 v1）→ `mark_healthy`（`state=0`）→ 下发变更冷态 Schema 包返回 `RequiresFullUpgrade` → **未重启前连续两次 `stage_and_activate(v2_bad)` 与 `stage_and_activate(v3_bad)`**（两包皆首帧 Trap），重启后验证 `prev_slot` 仍锁定已验证健康的 `v1` 并成功自动回滚至 `v1`（且永久拉黑 `v3_bad` 维持 `highest_seen_rev = 3`）→ 更换基线 `.exe`（新 `base_jbc_sha256`）自动清空旧热更槽。 |
| | `T4-14` | **场景 3 — `ATR` 量化策略冷热在线热更**：冷态 `state module` 持有 K 线 `RingBuf` 与持仓状态机，热层 `hotfix module` 经 `StateView` 算信号 + `std::hot::Json` 输出诊断；热更 v1 -> v2（故意新增辅助结构体导致 `LayoutId` 重排！）-> 回滚 v1，验证 `ColdHandle` 零失效、K 线逐位无损、冷路径 0 堆分配。 |
| | `T4-15` | **协程精确排空闸门 + 取消协程热更串池零泄漏（闭环 `M-04`）**：2 个 `hotfix_slot` 挂起协程存在时 `commit_hotfix` 返回 `DrainPending { in_flight_coros: 2 }`；1 个 `cancel_coro` + 1 个 `resume_coro` 完结归零后断言 `hotfix_slot.strings` 已精确截断无泄漏，紧接着 `commit_hotfix` 成功。 |
| | `T4-16` | **单调防重放与单步回滚边界（闭环 `M-03`）**：`rev 0 -> rev 1 -> rev 2 -> rollback(-> rev 1)` 后重放 `rev 2` 必报 `E_HOTFIX_VERSION_DOWNGRADE`；再次调用 `rollback_hotfix()` 必报 `NoRollbackTarget`（绝不误跌回 `rev 0`）；随后提交 `rev 3` 成功。 |
| | `T4-17` | **L5 混沌热更压测网（30 组明列坏包 + 连续 50 轮 Tier-1 热更/回滚）**：完整执行下表 6.2 全部 30 组坏包注入并校验精确错误码/陷阱，紧接连续 50 轮热更与回滚循环断言 `retired_slots == 0`、`HotHeap` 水位稳定、冷态数据位级完整、0 崩溃。 |

### 6.2 L5 混沌热更压测 30 组坏包明细表（闭环 `M-08`）

| 序号 | 坏包分类与具体构造 | 期望拦截层与精确错误码 / 陷阱 |
| :---: | :--- | :--- |
| 01 | 空字节流 / 截断 `< 170B` `.jhf` | 解包层 `E_HOTFIX_INVALID_PACK` |
| 02 | 魔数篡改（`JIAN_HTF_V2\0`） | 解包层 `E_HOTFIX_INVALID_PACK` |
| 03 | 未知 `format_ver = 99` | 解包层 `E_HOTFIX_INVALID_PACK` |
| 04 | `hotfix_rev = 0`（非法零版本） | 解包层 `E_HOTFIX_INVALID_PACK` |
| 05 | `min_host_abi = 999`（超宿主能力） | ABI 层 `E_HOTFIX_ABI_INCOMPATIBLE` |
| 06 | 非零保留位 `flags = 1` | 解包层 `E_HOTFIX_INVALID_PACK` |
| 07 | 尾部 SHA-256 翻转 1 bit | 解包层 `E_HOTFIX_INVALID_PACK` |
| 08 | 合法包末尾追加 1 字节垃圾并重算 SHA-256 | 解包层 `E_HOTFIX_INVALID_PACK` |
| 09 | 生产 `RequireEd25519` 下注入未签名包（`sig_alg = 0`） | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 10 | 未知/未授信私钥签发的合法签名包 | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 11 | 签名任意 1 bit 翻转 | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 12 | 非规范 `S >= L` 可塑性 Ed25519 签名 | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 13 | 对合法签名 `R` 叠加非零 8 阶挠点 `R' = R + T` | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 14 | 篡改 `hotfix_rev` 并重算尾部 SHA-256（未重签） | 验签层 `E_HOTFIX_SIGNATURE_INVALID` |
| 15 | 篡改 `target_app_id` / 跨服务合法签名包重放 | 应用绑定层 `E_HOTFIX_ABI_INCOMPATIBLE` |
| 16 | 内嵌 `.jbc` 未置位 `jbc_flags::HOTFIX_PACK` | 解包层 `E_HOTFIX_INVALID_PACK` |
| 17 | 包头 `pack_cold_table_hash` 与内嵌 `.jbc` 不一致 | 解包层 `E_HOTFIX_INVALID_PACK` |
| 18 | 内嵌 `.jbc` 携带 `DefinedColdState` | 6 阶段 Verifier `E_JBC_HOTFIX_VIOLATION` |
| 19 | 内嵌 `.jbc` 携带非 `Hotfix` 模块函数 | 6 阶段 Verifier `E_JBC_HOTFIX_VIOLATION` |
| 20 | 内嵌 `.jbc` 声明禁用高危效应 `std::host::Process` | 6 阶段 Verifier `E_JBC_HOTFIX_VIOLATION` |
| 21 | 内嵌 `.jbc` 携带冷态 `MutPtr` 或 `IS_SM_STEP` | 6 阶段 Verifier `E_JBC_HOTFIX_VIOLATION` |
| 22 | 内嵌 `.jbc` 在 `HotListOp` 中传入类型不匹配的 `HotHandle` | 6 阶段 Verifier `E_JBC_TYPE_MISMATCH` |
| 23 | 内嵌 `.jbc` 冷态字段改动导致 `RequiredByHotfix` `schema_hash` 不匹配 | 兼容层 `E_VM_COLD_SCHEMA_MISMATCH` / `RequiresFullUpgrade` |
| 24 | 热更包导出函数与基线 `State`/`Normal` 函数同名遮蔽 | ABI 层 `E_HOTFIX_SHADOWS_COLD_FN` |
| 25 | 热更包缺失或改签宿主必选入口 `required_exports` | ABI 层 `E_HOTFIX_ABI_INCOMPATIBLE` |
| 26 | 版本号回放/降级（`rev <= highest_seen_rev`） | 提交层 `E_HOTFIX_VERSION_DOWNGRADE` |
| 27 | 在途协程 `in_flight_coros > 0` 强行提交 | 安全点排空层 `E_HOTFIX_DRAIN_PENDING` |
| 28 | 合法签名但逻辑死循环的坏包（Fuel 限流拦截 + 回滚） | 运行期 `VmTrap::OutOfFuel` + 安全回滚 |
| 29 | 合法签名但无限 `List::push` 内存炸弹坏包（配额拦截 + 回滚） | 运行期 `VmTrap::HotHeapOom` + 安全回滚 |
| 30 | 合法签名但首帧除零崩溃坏包（健康探针拦截 + 自动回滚） | 运行期 `VmTrap::DivByZero` + 自动回滚上一健康槽 |

---

## 7. 实施路线与 `/teamwork` 蜂群并行切分蓝图

Stage-1 Rev.3 获 `Gemini Carbon (High)` 终审 **`【通过】`** 后，Step 4 拆分为 4 个高内聚、低冲突的工程切片：

1. **切片 A（零依赖 Ed25519、`.jhf` 热更包与桌面 3 态更新器 — `jian-vm` 独立新文件）**：
   - `crates/jian-vm/src/{ed25519,hotfix_pack,desktop_update}.rs`、`exe_pack.rs` 公钥内嵌与尾标剥离扩展；
   - 测试：`tests/step4_ed25519_and_hotfix_pack.rs`（`T4-01..T4-03`）。
2. **切片 B（`std::hot` 隔离堆、Shadow Hot Frame Stack、`.jbc` v0.4 与 JIT 18 槽桥接 — `jian-vm` + `jian-jit`）**：
   - `crates/jian-vm/src/hot_heap.rs`、扩展 `layout.rs`/`jbc.rs`/`jbc_verify.rs`/`derive_codec.rs`/`vm.rs`/`vm_coro.rs`/`vm_jit_bridge.rs`；
   - `crates/jian-jit/src/{abi_ctx,aot_format,lower,rt_helpers}.rs`（18 槽 `hot_heap_op` + `v_since` Fuel 同步 + `VmCore.reg_top` 推进与 `ret_epilogue_blk` 弹出 + 活跃 `HotHandle` 镜像槽刷新 + `UnwindRollbackMark` FFI 兜底）。
3. **切片 C（编译器前端 `std::hot` + MIR 降级 + 跨包调用图剪枝 + 双语诊断表 — `jian-core` + `locales`）**：
   - `crates/jian-core/src/std_hot.rs`、接入 `types.rs`/`checker.rs`/`checker_move.rs`/`checker_trait.rs`/`const_eval.rs`/`layout_build.rs`/`mir.rs`/`mir_iter.rs`；
   - 同步更新 `locales/{zh,en}.messages`（12 枚新诊断码 1:1 对齐）与 `tests/ui/fail/` 快照。
4. **切片 D（`Vm` 双槽热更运行时 + `jian hotfix` CLI + 三场景与 L5 混沌压测网 — `jian-vm` + `src/main.rs` + `tests/`）**：
   - `crates/jian-vm/src/vm_hotfix.rs`、`src/main.rs`（`jian hotfix keygen/build/verify`、`--hotfix-dir`/`--hotfix-pubkey`/`--app-id`）；
   - 测试：`tests/step4_std_hot_and_gc.rs`（`T4-05..T4-11`）、`tests/step4_hotfix_runtime_and_l5.rs`（`T4-12..T4-17`）与 `T4-04`；
   - 同步更新 `SKILL.md`、`README.md` 与 `editors/vscode`。
