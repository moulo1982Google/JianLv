# 简律 (Jian) `v0.1.0 -> v1.0.0` 工程演进路线图与 `1.0.0` 设计展望（Rev.2）

> **文档定位**：本文档基于 `jian` `v0.1.0` 真实编译器代码库（`src/lexer.rs`、`src/parser.rs`、`src/ast.rs`、`src/checker.rs`、`src/codegen.rs`、`src/diag.rs`、`src/i18n.rs`、`locales/*.messages`、`SKILL.md`）与真实生产级试金石项目 `rust_quant`（`10^8` 定点算术、单线程确定性期货量化交易引擎），制定从 `v0.1.0` 原型迈向 `v1.0.0` 生产就绪的 **9 阶段工程演进路线图**，纳入**「冷状态模块 (`state module`) 与同源可热更逻辑脚本 (`hotfix module` + 隔离轻量 GC 字节码 VM) 原生分离」**核心支柱，并给出 `v1.0.0` 语言、编译器与人机协同工程范式的完整设计展望。

---

## 1. 执行摘要（Executive Summary）

### 1.1 核心演进主线

`jian`（简律）并非另一门追求通用语法表现力的脚本或系统语言，而是一门面向**7×24 常驻高可靠有状态系统（金融量化引擎、游戏服务器核心、实时风控网关）**的 **AI-First 形式化领域系统语言**。其五大核心架构支柱是：

1. **单一规范语法 + 防跑偏宪法卡（Canonical Grammar & `SKILL.md`）**：消除同义语法糖与隐式转换，配合外置多语言诊断配置表（`locales/*.messages`）与仓库级 `SKILL.md`/`AGENTS.md`，使 AI 生成与 AST 补丁修复的搜索空间高度收敛。
2. **能力与副作用显式化（Explicit Capability / Effect Discipline）**：一切外部时钟、存储、网络与内存分配均受控于函数签名中的 `uses [...]`，从根源上保证核心计算与回放的确定性。
3. **一等公民 Typestate 与可判定形式化契约（Typestate & Decidable SMT Contracts）**：将业务中极易出错的状态迁移（如期货委托撤单被拒回退、部分成交数量守恒）与事前硬风控边界提升至编译期静态可证明层。
4. **冷状态与热逻辑原生分离（Cold `state module` + 同源 `hotfix module` VM）**：在语言设计之初即分离“不可热更的冷状态底座（0 GC / 静态编译 / 守恒证明）”与“可毫秒级在线热更的同源逻辑脚本（隔离字节码 VM + Arena/定额步进 GC）”。热更脚本严禁持有持久状态、只读 `StateView` 快照并输出纯值 `Event`/`Command`，彻底终结“改一行策略或活动逻辑就必须停服重启、丢失 K 线或在线热态”的工程痛点。
5. **宿主生态零拷贝共生（Zero-Copy Rust Host Symbiosis）**：不重复发明操作系统内核、异步网络栈或硬件驱动，而是与宿主 Rust（如 `rust_quant` 中的 `rtrb`、`tokio`、`ctp-rs`）实现 `#[repr(C)]` / `#[repr(transparent)]` 零开销双向嵌入。

### 1.2 九阶段演进总览（`v0.1.0 -> v1.0.0`）

从 `v0.1.0` 最小闭环原型到 `v1.0.0` 生产版，共划分为 **9 个严格递进的工程阶段（Step 1 `v0.2.0` 至 Step 9 `v1.0.0`）**。每个阶段均设有明确的准入前提与可量化、可自动执行的硬性准出门槛（Hard Exit Gate），并以逐步接管 `rust_quant` 核心子系统及在线无停机热更策略作为真实工程标尺。

```mermaid
flowchart LR
    B0["v0.1.0 基线: 显式 uses / Typestate / 外置 i18n / SKILL.md / Git"] --> S1["Step 1 (v0.2.0): ADTs / 10^8 定点 / state 与 hotfix 模块边界"]
    S1 --> S2["Step 2 (v0.3.0): 单态化零成本能力 / with 处理器 / 同步核-异步壳"]
    S2 --> S3["Step 3 (v0.4.0): VIR + SMT 精化与契约静态证明 / 属性测试"]
    S3 --> S4["Step 4 (v0.5.0): Typestate 守卫完备互斥证明 / 守恒律与组合状态机"]
    S4 --> S5["Step 5 (v0.6.0): 同源 hotfix 字节码 VM / Arena+步进 GC / 安全点热更"]
    S5 --> S6["Step 6 (v0.7.0): 函数级增量编译器 / LSP / AI JSON 自修复闭环"]
    S6 --> S7["Step 7 (v0.8.0): 零拷贝 Rust 互操作 / rust_quant 冷核+热脚本替换"]
    S7 --> S8["Step 8 (v0.9.0): Jian-MIR / 三轨后端 (Rust+Cranelift+VM) / 跨热更回放"]
    S8 --> S9["Step 9 (v1.0.0): 规范与 ABI 冻结 / 核心自证 / 72h 含热更总验收"]
```

### 1.3 路线图里程碑总表（共 9 个 Step）

| 阶段 (Step) | 目标版本 | 核心主题 (Core Theme) | 关键交付物 (Key Deliverables) | 硬性准出门槛 (Hard Exit Gate) | 风险等级 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `v0.2.0` | 代数类型、定点量纲与冷/热模块语法基座 | `struct`/`enum`/`match`/`Unit`、定长栈集合 (`Array<T,N>`/`FixedStr<N>`)、有界循环、`10^8` 定点量纲、状态机一等类型化、`state module` / `hotfix module` 语法分层、`Jian.toml`、`jian fmt` | 等价重写 `rust_quant::quant_core` 定点原语与交易时段日历，测试向量 100% 位级一致；静态拦截 `hotfix module` 内声明持久状态（`E_HOTFIX_STATEFUL`）；`jian fmt --check` 100% 幂等 | 低-中 |
| **Step 2** | `v0.3.0` | 零成本能力系统、代数效应与确定性 IO 边界 | 单态化静态能力泛型（消除热路径 `&dyn`）、尾恢复效应处理器 (`with Effect => Handler`)、同步纯内核与 `async effect` 边缘壳隔离、效应轨迹录制与回放协议 | 热路径生成代码零虚表间接调用；10 万 Tick + 柜台事件轨迹跨平台位级一致回放；退役 `E_UNSUPPORTED_MAIN_EFFECT` | 中 |
| **Step 3** | `v0.4.0` | SMT 精化类型、静态契约证明与属性测试合成 | 验证中间表示 (`VIR`)、`QF_LIA`/`QF_BV` SMT 求解器集成、调用点 `requires`/`ensures`/`old()`/`invariant` 静态证明与 JSON 反例合成、已证明断言零开销擦除、`jian test --proptest` | 单函数 SMT 求解确定性 `rlimit` 换算耗时 `<= 200ms`；全量重写 `quant-risk` 10+ 重事前风控，实现零运行时 `assert!` 残留与 100% 静态无溢出证明 | 高 |
| **Step 4** | `v0.5.0` | 高阶 Typestate 完备性证明、守恒律与组合状态机 | `when` 守卫互斥性与完备性 SMT 证明（根除运行时 `NoMatchingGuard`）、跨转移数量/资金守恒不变量、无死锁终态可达证明、`shared` 状态头字段与组合状态机 | 编译产物彻底移除 `NoMatchingGuard` 错误分支；完整证明 `rust_quant` OMS 订单生命周期（含部分成交、`CancelRejected` 回退、迟到成交窗口与强平监督器）零透支无死锁 | 高 |
| **Step 5** | `v0.6.0` | 同源可热更脚本引擎（`hotfix` 字节码 VM 与隔离 GC） | 紧凑确定性字节码编译器与嵌入式 `jian-vm`、只读 `StateView` 投影接口、安全点原子热替换函数表与一键版本回滚、单次调用 Arena 归零 + `< 100µs` 有界步进式增量 GC | 在线热更策略阈值与入场逻辑耗时 `< 5ms`、0 丢内存状态（K 线/持仓零重置）；缺陷热更脚本 100% 被冷层风控/沙箱拦截零崩溃；冷层 P99 延迟不受热更 GC 波动影响 | 中-高 |
| **Step 6** | `v0.7.0` | 函数级增量编译器、LSP 与 AI 结构化自修复闭环 | Query 驱动的函数级增量编译与 BLAKE3 SMT 证明缓存、容错解析器、`jian lsp`、含精确 `TextEdit` 与孔洞 (`??`) 的 JSON 修复协议 v2、多语言配置表与 `SKILL.md` 自动同步检查 | 单函数修改增量类型检查 + SMT 重验 P95 `< 50ms`；200 组缺陷语料库上 AI 代理在 `<= 3` 轮交互内自动修复并证明通过率 `>= 95%` | 中-高 |
| **Step 7** | `v0.8.0` | 零开销 Rust 双向互操作与 `rust_quant` 生产替换 | `#[repr(C)]`/`#[repr(transparent)]` ABI 映射、`#![no_std]` 与 `@hot_path(no_alloc, no_panic)` 静态校验、`jian build --rust-crate`、`extern rust` 导入、`jian-vm` 嵌入式宿主桥接 | Jian 冷核风控/OMS + `hotfix` 策略直接链入 `rust_quant::DeterministicEngine`，Criterion 延迟劣化 `<= 2%`，冷层热路径 0 次堆分配，支持盘中热更 `ATR`/网格参数不断连 | 中-高 |
| **Step 8** | `v0.9.0` | 三轨后端落地（Rust / Cranelift / Hotfix VM）与跨热更回放 | 统一确定性中端 `Jian-MIR`、Verified Rust 生产冷核 + Cranelift 亚 10ms 开发快编 + Hotfix 字节码 VM 三轨一致、效应 WAL 附带 `hotfix_rev` 版本锚点实现跨热更时间旅行回放 | `jian test` 较调起外部 `rustc` 提速 `>= 10x`；Rust/Cranelift/Hotfix VM 三端通过 100 万轮差分模糊测试零语义偏差；跨 3 次在线热更的历史 WAL 100% 位级复现 | 高 |
| **Step 9** | `v1.0.0` | 规范/ABI 冻结、核心自证与 72h 含热更总验收 | 冻结语法、JSON 诊断 Schema 1.0 与 Hotfix 字节码 ABI 1.0、核心验证器自举、合规证明审计包 (`jian verify --bundle`)、`rust_quant` 72 小时回放/SimNow 含在线热更总验收 | `rust_quant` 72 小时连续压力回放 + SimNow 实盘演练（穿插 20 次在线热更与回滚）零崩溃、零契约违例、账实守恒 100%、P99 延迟达标 | 中 |

---

## 2. 分阶段工程演进路线图（`v0.1.0 -> v1.0.0`）

### 2.0 演进起点：`v0.1.0` 真实代码库现状与技术边界锚定

路线图的每一步均严格建立在 `jian` `v0.1.0` 当前已实现能力与真实缺口之上，不做任何脱离代码现状的空想假设。

**`v0.1.0` 已落地的核心能力（零外部依赖 Rust 实现，8/8 测试与 `clippy -D warnings` 全绿）：**
- **前端、外置多语言诊断与 AI 防跑偏基建**：手写词法/语法分析器（`src/lexer.rs`、`src/parser.rs`）、外置多语言诊断配置表引擎（`src/i18n.rs` + `locales/zh.messages` + `locales/en.messages`，源码零自然语言报错硬编码，支持 `--lang zh|en`、`JIAN_LANG` 与 `--locale-file` 运行时热覆盖及 100% Key 一致性单测）、零依赖 JSON 诊断序列化器（`src/diag.rs`），以及仓根 `SKILL.md` / `AGENTS.md` AI 编写防跑偏规范与本地 Git 基线。
- **基础类型与金融量纲原型**：内置 `Int`（`i64`）、`Bool`、`Str`（`String`）、`Price`、`Qty` 与区间精化类型 `Bps<min..=max>`；静态拦截量纲混算（`E_TYPE_MISMATCH`）、编译期常量除零（`E_DIV_BY_ZERO`）以及 `Bps` 字面量/子区间越界（`E_INVALID_RANGE`、`E_RANGE_VIOLATION`）。
- **强制副作用声明**：所有 `fn` 必须显式标注 `uses [...]`（缺失报 `E_PARSE_MISSING_USES`），内置 `Console` 效应（`println`/`print`），静态实施直接与传递性副作用封闭检查（`E_EFFECT_VIOLATION`），契约与状态机转移强制在空效应集下求值。
- **一等公民 Typestate 状态机原型**：支持 `initial state`、`state`、`terminal state`、`event`、`on S + E [when guard] -> T { ... }` 与 `deny S + E;`；实施跨状态字段隔离（`E_SM_UNKNOWN_FIELD`）、目标字段完整性校验（`E_SM_MISSING_FIELD`/`E_SM_EXTRA_FIELD`）、非终态×全事件穷尽性检查（`E_SM_NON_EXHAUSTIVE`）与初态 BFS 不可达告警（`W_SM_UNREACHABLE_STATE`）。
- **可执行契约、安全 Rust 后端与一键运行**：`requires`/`ensures`（支持 `result` 绑定）生成运行时 `assert!`，整份输出强制 `#![forbid(unsafe_code)]`，效应编译为 `&dyn Trait` 参数注入，状态机编译为 `State::step(self, event) -> Result<Self, Error>`，支持 `jian check`、`jian compile` 与 `jian run`（含 `examples/hello.jian`）。

**`v0.1.0` 亟待突破的 9 项真实工程边界（Step 1 的精确起点）：**
1. **类型与量纲表达力受限**：仅硬编码 6 种内置类型，缺乏 `Unit`、`struct`、`enum`、模式匹配、定长数组与有界循环；`Price * Qty` 尚未对齐 `rust_quant` 的 `SCALE = 100_000_000`（`10^8`）定点缩放；`Str` 映射为堆分配 `String` 并在读取时调用 `.clone()`。
2. **状态机尚未融入函数类型系统**：`parse_type` 仅识别 6 种内置类型，尚未允许在 `fn` 参数、局部变量或返回值中持有和驱动 `state machine` 实例，且字段访问仅硬编码放行 `state.<f>` 与 `event.<f>`。
3. **单文件架构与冷/热模块未分离**：缺乏多文件模块导入、包清单 `Jian.toml` 以及语言原生的 `state module` / `hotfix module` 边界约束；`Span` 尚无 `FileId` 与字节偏移。
4. **动态分发效应开销与模拟限制**：`&dyn Effect` 虚表调用阻碍热路径内联；`jian run` 仅硬编码注入 `__JianStdConsole`。
5. **契约缺乏静态可满足性与调用点证明**：`E_CONTRACT_UNSAT` 仅匹配字面量 `requires false` / `ensures false`，对算术溢出与动态 `Int -> Bps` 赋值尚无静态求解能力。
6. **状态机 `when` 守卫存在运行时漏洞**：多条 `when` 规则尚不证明覆盖全集与互斥性（兜底生成运行时 `Err(NoMatchingGuard)`）。
7. **尚无在线热更逻辑能力**：修改策略参数或决策逻辑仍需重编并重启整个服务进程，导致内存中积累数小时的 K 线、指标与会话热态重置。
8. **全量批处理编译与文本级修复提示**：解析器遇错按顶层块跳过，无增量缓存、无 LSP，且 `fix_hint` 尚非机器可直接应用的 `TextEdit` 补丁。
9. **缺乏 Cargo/FFI 互操作与快速原生执行后端**：无法直接产出零拷贝接入 `rust_quant` 的 `#![no_std]` crate，且 `jian run` 每次均需调起外部 `rustc` 子进程编译临时文件。

---

### 2.1 Step 1 (`v0.2.0`)：核心代数类型、定点量纲与模块化基座

#### 1) 阶段目标
补齐生产级业务逻辑所需的最小完备数据类型、有界控制流、`10^8` 定点金融算术体系与多文件模块系统，并将 `state machine` 打通为一等值类型，使 Jian 具备独立表达 `rust_quant::quant_core` 全套领域模型的能力。

#### 2) 语言、编译器与运行时新增特性
- **代数数据类型与模式匹配**：
  - 引入 `Unit`（无返回值函数无需再伪造 `-> Int`）、值语义记录类型 `struct Name { field: Type, ... }`、带载荷和类型 `enum Name { Variant { ... }, UnitVariant }`、内置泛型 `Option<T>` 与 `Result<T, E>`。
  - 引入强制穷尽的 `match expr { Pattern => Block, ... }`（缺失分支报新增诊断码 `E_MATCH_NON_EXHAUSTIVE`），同时补齐 `else if` 链式分支与任意 `struct` 实例字段访问（解除 `v0.1.0` 中 `E_UNKNOWN_FIELD_BASE` 仅允许 `state`/`event` 的限制）。
- **零堆分配栈上定长集合与有界循环**：
  - 引入栈分配定长数组 `Array<T, N>`、只读切片视图 `Slice<T>` 以及定长字节串 `FixedStr<N>`（对应 `rust_quant` 中的紧凑 `Symbol`、`ClientOrderId`、`VenueOrderId`，彻底消除热路径 `String::clone()`）。
  - 引入**静态保证终止的有界循环** `for i in start..end { ... }` 与 `for item in collection { ... }`。核心语言在纯函数中刻意不提供无界 `while true`，防止 AI 生成死循环卡死确定性事件循环（事件主循环统一留在边缘宿主驱动层）。
- **可配置定点量纲类型系统（Fixed-Point Dimensional System）**：
  - 将 `v0.1.0` 硬编码的未缩放 `Price`/`Qty` 升级为一等定点量纲声明：
    ```jian
    unit Price = Fixed<scale = 8>;      // 精确对齐 rust_quant::SCALE = 100_000_000
    unit Qty = Fixed<scale = 8>;
    unit Notional = Fixed<scale = 8>;
    ```
  - 定义严格的量纲代数规则：`Price * Qty -> Notional`（底层自动生成 `i128` 中间积并按 `10^8` 精确缩放与溢出检查，消除 `v0.1.0` 中加减用 `saturating_*`、`mul_qty`/`mul_bps` 用 `as i64` 截断、`div_int` 直接 `/` 恐慌的算术策略不一致问题）、`Price * Bps<min..=max> -> Price`（向下兼容 `v0.1.0` 价差与笼子测算）以及 `Notional * Bps<min..=max> -> Notional`（除以 `10_000` 计算费率/保证金）；支持精确十进制字面量（如 `3500.50_px` 编译期直接解析为定点整数 `350_050_000_000_i64`，拒绝任何 `f64` 中转，超精度报 `E_FIXED_PRECISION_OVERFLOW`）。
  - 修复 `v0.1.0` 字面量与精化边界细节：词法/语法层原生收敛 `i64::MIN`（`-9223372036854775808`）边界解析，补齐 `Bps` 一元取负 `Neg` 代码生成，并将区间精化从 `Bps<min..=max>` 推广至所有整数与定点单元（如 `Int<1..=10000>`、`Qty<1..=MAX_QTY>`）。
- **状态机一等公民类型化**：
  - `state machine FuturesOrder` 自动在类型命名空间注册状态机类型 `FuturesOrder`、状态引用类型 `FuturesOrder.Accepted`、事件类型 `FuturesOrder.Event` 与转移结果 `Result<FuturesOrder, FuturesOrder.Error>`，允许在普通 `fn` 内构造初态并调用 `order.step(event)`。
- **多文件模块系统与单一规范格式化器 `jian fmt`**：
  - 引入项目清单 `Jian.toml`、文件级模块树 `mod`、显式符号导入 `import pkg::module::{Type, fn_name};`（禁止通配符 `import *` 以保证 AI 上下文局部可追溯）与 `pub` 可见性。
  - 将 `diag::Span` 升级为 `{ file_id: FileId, start_byte: u32, end_byte: u32, start_line: u32, start_col: u32, end_line: u32, end_col: u32 }`。
  - 交付零配置格式化工具 `jian fmt`：锁死缩进、字段排序、契约子句排版与尾随逗号规则，确保同一 AST 仅有唯一合法文本表示。

#### 3) 准入前提
- `v0.1.0` 现有 6 项端到端测试（`tests/compiler_e2e.rs`）100% 通过。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **领域重写验收**：使用 Jian 多模块工程完整重写 `rust_quant::quant_core` 的 `fixed.rs`（`10^8` 定点加减乘除与边界解析）、`types.rs`（期货手续费 `calc_futures_leg_fee_raw`）及 `session_calendar.rs`（中国期货日夜盘交易时段与节假日判定），与原 Rust 实现跑通 1,000+ 组对照测试向量，结果 100% 位级一致。
2. **零克隆代码生成门禁**：对不涉及动态日志拼接的纯计算模块，生成的 Rust 代码中 `.clone()` 与 `String::from` 出现次数为 `0`。
3. **规范语法幂等门禁**：全仓示例与标准库执行 `jian fmt` 后再执行 `jian fmt --check` 100% 零差异，且解析前后的 AST 哈希完全一致。

#### 5) 架构权衡与避坑指南
- **严格禁止引入浮点数（`f32`/`f64`）**：金融账务、保证金测算与跨平台回放一旦混入 IEEE-754 浮点，不仅导致 x86/ARM 舍入漂移，还会把后续 Step 3 的 SMT 求解推入极慢的 `QF_FP` 浮点理论泥潭。定点算术是核心语言的唯一小数表示。
- **值语义优先，避开显式生命周期标注爆炸**：不在 Jian 语言表面引入 Rust 式的 `'a` 生命周期参数，所有 `struct`/`enum`/`FixedStr<N>` 默认采用不可变值语义（后端对大结构体自动优化为只读引用传递 `&T`），让 AI 与领域工程师零心智负担。

---

### 2.2 Step 2 (`v0.3.0`)：零成本能力系统、代数效应与确定性 IO 边界

#### 1) 阶段目标
消除 `v0.1.0` 中 `&dyn Effect` 虚表分发的性能损耗与 `E_UNSUPPORTED_MAIN_EFFECT` 的宿主绑定限制，建立**单态化零成本能力注入**、**语言内 `with` 效应处理器**以及**“同步纯确定性内核 + 异步边缘 IO 壳”**的并发/副作用分层模型。

#### 2) 语言、编译器与运行时新增特性
- **单态化静态能力泛型降低（Monomorphized Capability Lowering）**：
  - 修改代码生成器：将 `fn submit(...) uses [Clock, BrokerIo]` 从 `v0.1.0` 的动态分发 `__eff_clock: &dyn Clock` 升级为泛型静态分发 `pub fn submit<__E_Clock: Clock, __E_BrokerIo: BrokerIo>(__eff_clock: &__E_Clock, ...)`，并支持 `@inline` 穿透内联；仅在显式标记动态插件边界时才退化为 `&dyn`。同时在 `checker` 层新增 `E_DUP_USES_EFFECT` 静态拦截重复声明同一能力（如 `uses [Clock, Clock]`），修复 `v0.1.0` 检查器去重而代码生成器产出重名形参的不一致。
- **尾恢复代数效应处理器（Tail-Resumptive Effect Handlers）**：
  - 引入 `with EffectName => handler_expr { ... }` 语法，允许在测试、回测与 `main` 入口中直接用纯 Jian 代码拦截并实现任意自定义效应（彻底取代 `v0.1.0` `lib.rs` 中仅能硬编码注入 `__JianStdConsole` 的限制，正式退役 `E_UNSUPPORTED_MAIN_EFFECT`）。
  - 支持细粒度子能力权限拆分，例如 `uses [OrderBook.Read]` 与 `uses [OrderBook.Write]`、`uses [Clock.Monotonic]`。
- **同步内核与异步边缘壳严格分层（Sync-Core / Async-Shell Boundary）**：
  - 引入 `async effect` 声明（例如 `async effect MarketFeed`、`async effect CtpGateway`）。
  - 编译器实施铁律（违反报新增诊断码 `E_ASYNC_IN_DETERMINISTIC_CORE`）：任何 `state machine`、契约表达式以及未显式标注 `async fn` 的核心引擎/风控/策略函数，严禁直接或间接依赖 `async effect`！异步网络收发只能存在于最外层事件泵（Shell），收到的报文解码为纯值 `Event` 后送入同步确定性内核。
- **内置确定性效应轨迹录制与重放（Deterministic Effect Trace WAL）**：
  - 编译器为所有 `effect` 自动派生结构化调用帧（输入参数 + 返回值的定长二进制编码）。开启 `--record-effects` 时自动将外部 `Clock.now_ns()`、`BrokerIo` 返回值写入紧凑 WAL；开启 `--replay-effects` 时完全脱离真实硬件按序重放。

#### 3) 准入前提
- Step 1 (`v0.2.0`) 模块系统、`struct`/`enum` 与定长无堆类型就绪。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **汇编级零开销验证**：对 `uses [Clock]` 的高频信号函数编译为 Release 目标码后，反汇编检查确认 `Clock.now_ns()` 完全内联，`call qword ptr [vtable]` 间接调用指令数为 `0`。
2. **跨平台确定性重放门禁**：录制包含 100,000 条模拟 L2 行情更新、时钟推进与柜台成交/拒单回报的效应轨迹，在 Windows x86_64 与 Linux x86_64/ARM64 上重放，最终账户权益、持仓与订单状态哈希 100% 一致。
3. **自包含测试门禁**：`examples/futures_order.jian` 无需编写任何外部 Rust 测试驱动桩（`FakeClock`/`FakeBroker`），仅凭 Jian 内置 `with Clock => ...` 即可直接通过 `jian test` 与 `jian run` 独立运行验证。

#### 5) 架构权衡与避坑指南
- **拒绝通用多发续延（Multi-Shot Continuations）代数效应**：学术界如 Koka/Eff 的通用代数效应允许在 Handler 中多次捕获并恢复续延（`resume` 多次），这迫使运行时分配分段栈或做全局 CPS 变换，彻底摧毁微秒级量化系统的缓存局部性与尾延迟。Jian 严格限定效应处理器为**单次尾恢复（Tail-Resumptive / Capability-Passing）**，从而 100% 编译为寄存器级静态函数调用。
- **拒绝用 `async/await` 染色核心业务层**：正如 `rust_quant` 核心 `DeterministicEngine` 是纯单线程同步状态机、仅 `quant-gateway` 使用 `tokio` 一样，Jian 在语言层固化“异步只在壳、内核纯同步”，杜绝锁竞争与 `Future` 状态机膨胀。

---

### 2.3 Step 3 (`v0.4.0`)：SMT 精化类型、静态契约证明与属性测试合成

#### 1) 阶段目标
将 `v0.1.0` 中仅能做运行时 `assert!`（以及仅能静态拦截字面量 `false`）的契约与精化类型，升级为**基于可判定 SMT 求解器的编译期形式化证明引擎**，并在已证明路径上安全擦除运行时断言，同时自动合成契约驱动的属性测试（Property-Based Testing）。

#### 2) 语言、编译器与运行时新增特性
- **验证中间表示（Verification IR, `VIR`）与 SMT 求解器集成**：
  - 在类型检查器后新增 `VIR` 降低层：采用 SSA（静态单赋值）形式收集路径条件（`if`/`match` 分支谓词）、类型精化谓词（如 `Bps<0..=1000>`、`Price where self > 0`）、前置条件 `requires`、后置条件 `ensures`（新增 `old(expr)` 引用入参初始快照）、结构体不变量 `invariant` 以及有界循环不变量 `loop_invariant`。
  - 集成可判定逻辑求解后端（默认采用无量词线性整数算术 `QF_LIA` 与定长位向量 `QF_BV` 双引擎，支持内嵌纯 Rust 轻量级区间/线性求解器处理 90% 常规约束 + Z3/Bitwuzla 处理复杂位级定点证明）。
- **调用点契约证明、溢出免检证明与反例生成**：
  - 调用函数 `f(a, b)` 时，编译器自动构造验证条件 $VC \equiv (\text{PathCond} \land \text{TypeInvariants}) \implies f.\text{requires}(a, b)$，对否定式 $\neg VC$ 求可满足性：
    - 若 `UNSAT`：静态证明成立！不仅放行编译，且在生成代码时**零开销擦除（Elide）**对应的运行时 `assert!`，同时对算术加减乘除静态证明无 `i64`/`i128` 溢出与无除零（消除 `v0.1.0` 仅能检查常量除零 `E_DIV_BY_ZERO` 的局限）。
    - 若 `SAT`：编译失败，报新增诊断码 `E_CONTRACT_UNPROVEN` 或 `E_ARITH_OVERFLOW_POSSIBLE`，并从 SMT 模型中直接提取**具体反例赋值**注入 JSON 诊断（例如 `"counterexample": {"px": "3500.00", "qty": "0", "max_notional": "10000.00"}`），让 AI 无需猜测即可一眼定位边界漏洞！
    - 若外部输入边界（如解析网络原始字节）在编译期确实无法静态窄化，要求显式使用窄化构造 `Bps<0..=1000>.try_from(raw)?`，彻底杜绝隐式 `assert!` 恐慌崩溃。
- **契约驱动的属性测试自动合成（`jian test --proptest`）**：
  - 编译器直接读取所有纯函数的参数类型精化区间与 `requires` 谓词，自动生成紧凑的值域采样器（对标 `rust_quant` 使用的 `proptest`），自动运行 10,000 组随机边界输入检验 `ensures` 与不变量，为外部 FFI 交互与复杂非线性算术提供双重保险。

#### 3) 准入前提
- Step 2 (`v0.3.0`) 纯函数效应隔离完备（保证所有进入 `VIR` 的契约表达式 100% 纯净无副作用、确定性可重入）。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **求解器确定性预算门禁**：所有 SMT 查询必须绑定确定性资源步数上限（Solver `rlimit`，严禁使用受 CPU 负载波动影响的墙钟秒数作为唯一判定准则），单函数常规验证在标准开发机上耗时 `<= 200ms`，超时显式报 `E_SMT_BUDGET_EXCEEDED` 并提示拆分引理（`@lemma`）。
2. **`quant-risk` 10+ 重事前硬风控全量形式化重写**：使用 Jian 完整实现 `rust_quant::quant_risk` 的全部事前检查（KillSwitch、TickSize/LotSize 整除对齐、行情过期校验、单笔数量/名义金额上限、乌龙指价格笼子 `price_collar_bps`、`T+1` 可卖仓位校验、自成交防范 STP、报撤单流控、最大回撤熔断、全组合最坏保证金预算），达成 **100% 编译期证明通过、生成的生产 Rust 代码中 `assert!`/`panic!`/`unwrap()` 数量为 `0`**。
3. **反例精确度门禁**：对 50 个故意植入边界缺陷（如漏判 `tick_size == 0`、保证金极端满仓溢出、负价格绕过笼子）的反例测试集，编译器 100% 检出并输出可直接复现违例的具体 JSON 反例值。

#### 5) 架构权衡与避坑指南
- **严防 SMT 不可判定性泥潭（Undecidability Quagmire）**：F* 与早期 Dafny 工程落地的最大痛点是允许任意全称量词（$\forall x.\ P(x)$）和任意非线性变量相乘进入自动证明上下文，导致验证脆弱（“改一行无关代码，Z3 突然超时”）。Jian 在 `v0.4.0` 实施三条铁律：
  1. 规范层禁止无界全称/存在量词（仅允许有界定长数组折叠属性）；
  2. 线性加减比较走极速 `QF_LIA` 通道，涉及定点乘除缩放（`px * qty / 10^8`）优先走编译期区间抽象解释（Interval Abstract Interpretation），仅在区间无法闭合时回退有限位宽 `QF_BV`；
  3. 强制确定性 `rlimit` 与随机种子固定，确保同一源码在任意机器、任意时刻的编译结论 100% 一致（绝不出现薛定谔的编译错误）。

---

### 2.4 Step 4 (`v0.5.0`)：高阶 Typestate 完备性证明、守恒律与组合状态机

#### 1) 阶段目标
利用 Step 3 建立的 SMT 证明引擎，彻底消灭 `v0.1.0` 状态机在 `when` 守卫上的运行时盲区（`NoMatchingGuard` 与守卫重叠歧义），引入跨状态守恒不变量与死锁检测，支撑 `rust_quant` 实盘级复杂 OMS 订单生命周期与强平监督状态机。

#### 2) 语言、编译器与运行时新增特性
- **`when` 守卫完备性与互斥性形式化证明（Guard Completeness & Disjointness）**：
  - 对状态机中任意非终态 $S$ 与事件 $E$，若存在多条带守卫的转移 $on\ S + E\ when\ G_1 \to T_1, \dots, when\ G_k \to T_k$（如 `examples/futures_order.jian` 中 `Accepted + Fill` 的部分成交与全部成交分支），编译器向 SMT 求解器提交两项强制证明义务：
    1. **互斥性（Disjointness）**：对任意 $i \neq j$，证明 $\text{Inv}(S) \land \text{Inv}(E) \implies \neg(G_i \land G_j)$（同时静态禁止同一 `(State, Event)` 混用无守卫 `on` 与有守卫 `on`，修复 `v0.1.0` 中无守卫规则写在有守卫规则之前导致的非法 Rust 代码生成问题）。若存在交集，报新增诊断码 `E_SM_OVERLAPPING_GUARD` 并输出同时满足两条守卫的反例事件（彻底消除书写顺序影响语义的隐蔽 Bug）。
    2. **完备性（Completeness）**：证明 $\text{Inv}(S) \land \text{Inv}(E) \implies (G_1 \lor G_2 \lor \dots \lor G_k)$。若存在未覆盖缺口（例如事件未约束 `fill_qty > 0` 或漏写 `==` 边界），报新增诊断码 `E_SM_INCOMPLETE_GUARDS` 并给出未覆盖反例！
  - **代码生成收益**：由于守卫完备性已在编译期 100% 静态证毕，`v0.1.0` `codegen.rs` 生成的 `Err(<SM>Error::NoMatchingGuard)` 兜底分支被**彻底从生成代码中移除**！状态转移仅可能返回业务显式声明的 `Denied` 或终态拒绝。
- **状态机不变量、跨转移守恒律与共享头字段**：
  - 支持在状态机级与单状态级声明 `invariant`：例如订单全局守恒律 `invariant filled_qty + leaves_qty == order_qty`、`Accepted` 状态局部不变量 `invariant leaves_qty > 0`。每次 `on S + E -> T { ... }` 字段构造均由 SMT 静态证明目标状态满足不变量。
  - 引入 `shared { client_order_id: ClientOrderId, instrument_id: InstrumentId, order_qty: Qty }` 声明所有状态共享的不可变身份字段，既消除 `v0.1.0` 中每个状态重复拷贝公共字段的样板代码，又丝毫不破坏各状态专属字段（如 `PendingNew` 绝无 `venue_order_id`、`Filled` 绝无 `leaves_qty`）的 Typestate 隔离。
  - 支持状态转移伴随纯值动作产出：`on Accepted + RequestCancel -> PendingCancel { ... } emit OutboundCommand.Cancel(state.client_order_id)`，完美贴合 `rust_quant::DeterministicEngine` 的无副作用命令产出架构。
- **时序活性与无死锁证明（Deadlock-Freedom & Terminal Reachability）**：
  - 在 `v0.1.0` 初态正向可达检查（`W_SM_UNREACHABLE_STATE`）基础上，增加反向终态可达图分析与守卫可满足性检查：每个可达的**非终态**必须存在至少一条守卫可满足（`SAT`）的路径通向某个 `terminal state`（除非显式标记 `@cyclic_service` 常驻服务状态机），否则报 `E_SM_DEADLOCK_STATE`（防止订单卡死在永远无法退出的中间僵死态）。
- **层次化与组合状态机（Compositional State Machines）**：
  - 支持父监督状态机（如 `FlattenSupervisor` 紧急强平状态机、`SessionPhaseMachine` 连续交易/集合竞价/休市状态机）通过类型化事件总线驱动子订单状态机集合。

#### 3) 准入前提
- Step 3 (`v0.4.0`) `VIR` 与 `QF_LIA` SMT 求解器稳定运行。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **根除 `NoMatchingGuard` 门禁**：升级后的 `examples/futures_order.jian`（为 `Fill` 事件补齐 `invariant fill_qty > 0 && fill_qty <= MAX_QTY` 及过量成交显式转换/拒绝分支后）生成的 Rust 错误枚举仅含 `Denied` 与 `TerminalState`，零 `NoMatchingGuard`。
2. **`rust_quant` 生产级 OMS 异常场景全覆盖证明**：用 Jian 完整建模并静态证明 `rust_quant` 最棘手的四大真实交易状态机边界：
   - `PendingCancel` 期间先收到部分成交 `Fill`、再收到 `CancelRejected`（错误码 26）正确回退至 `Accepted` 且剩余量精确扣减；
   - `PendingNew` 未收到 `BrokerAck` 前直接收到交易所 `CancelAck` 或成交回报的乱序到达处理；
   - 日内作废（Session Expiry `ForgetOrder`）后迟到成交接纳窗口（对标 `rust_quant` 的 `ExpiredOrderLeaves`）的仓位守恒；
   - 风控触发 `KillSwitch` 后的 `FlattenSupervisor` 最多 `MAX_FLATTEN_RETRIES = 16` 次重试收敛至终态的有界终止证明。

#### 5) 架构权衡与避坑指南
- **模块化“假设-保证”（Assume-Guarantee）验证，拒绝全局笛卡尔积状态爆炸**：不试图把引擎内 256 笔活跃订单与会话日历拼成一张 $7^{256}$ 状态的全局并发自动机（必将引发类似 TLA+/SPIN 的指数级状态空间爆炸），而是严格通过单状态机局部不变量 + 消息接口契约完成线性复杂度的模块化组合证明。

---

### 2.5 Step 5 (`v0.6.0`)：同源可热更脚本引擎（`hotfix module` + 隔离字节码 VM + 轻量 GC）

#### 1) 阶段目标
将「**冷状态不热更、只热更纯逻辑**（State-Code Separation）」落为 Jian 的一等语言与运行期能力：让 7×24 运行的量化引擎、游戏服务器或规则网关在不重启、不丢内存热态（如已累积 5 小时的 K 线缓存、活跃持仓与玩家在线会话）的前提下，以毫秒级速度安全热更策略信号、参数阈值与路由规则，同时确保冷层核心永远零 GC 停顿、零状态破坏。

#### 2) 语言、编译器与运行时新增特性
- **冷/热模块编译期强分离（`state module` vs `hotfix module`）**：
  - `state module`（冷模块）：承载全部持久化内存布局（`state machine`、账本、环形缓存、硬风控红线），编译为 0-GC 原生/Rust 代码并固化内存 ABI 哈希，启动后锁定不热更；
  - `hotfix module`（热模块）：**同源复用 Jian 语法、`uses [...]` 权限检查与 `SKILL.md` 规范**，但在编译器层强制执行三条铁律：
    1. **严禁声明任何持久状态字段或可变全局状态**（违者编译期报 `E_HOTFIX_STATEFUL`）；
    2. **严禁裸写冷层内存**：仅允许通过显式声明 `reads [StateView]` 获取冷层状态的只读快照视图；
    3. **只产出标准化 `Event` / `Command` 纯值**：热更脚本吐出的任何下单/改单/路由指令，仍必须穿过冷层 `state machine` 与 SMT 证毕的事前硬风控闸门。
- **紧凑同源字节码与嵌入式 `jian-vm`**：
  - 为 `hotfix module` 新增极速字节码编译通道（`jian hotfix build` 输出带 ABI 指纹与签名的 `.jbc` 热更包，单模块编译 `< 5ms`，完全不惊动 `rustc`）；
  - 宿主通过嵌入式 `jian-vm` 在两个事件间隙的**安全点（Safepoint）原子切换函数分发表指针**；保留上一版本字节码句柄，热更逻辑表现异常时可 `< 1ms` 原子回滚。
- **与冷层物理隔离的轻量 GC（Arena 优先 + 有界步进式增量 GC）**：
  - `hotfix module` 允许使用动态字符串、动态列表与表结构方便编写复杂业务/活动逻辑，但其内存托管严格隔离在 `jian-vm` 私有堆内，永不触碰冷层堆栈：
    1. **默认单次调用 Arena 归零（Epoch Bump-Reset）**：一次 `on_tick()` / `on_request()` 执行结束，整块临时对象区 `O(1)` 指针复位回收，零扫描开销；
    2. **可选定额步进式增量 GC（Budgeted Incremental GC）**：仅对跨帧轻量临时对象启用，每次事件间隙严格受限于 `<= 100µs` 步进预算，彻底杜绝传统 STW 停顿。
  - 附带指令步数上限（Gas / Fuel Limit），防止错误热更脚本拖慢事件循环。

#### 3) 准入前提
- Step 1–4 就绪（冷层 `state machine`、单态化效应与 SMT 事前风控门禁已完全固化，足以充当热更脚本的绝对安全底座）。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **无感热更零丢态门禁**：对连续运行中的 `ATR` 突破策略热更入场信号条件与动态阈值，验证热替换耗时 `< 5ms`、0 次断连、冷层 20 根 K 线环形缓存与订单状态 100% 保持连续。
2. **故障热更绝对隔离门禁**：向运行中的 `jian-vm` 注入 30 组故意编写的缺陷热更脚本（超限下单、越界价格、耗尽 Fuel 预算、触发除零异常），冷层风控与 VM 沙箱 100% 拦截并自动回滚至上一版健康字节码，主进程 **0 崩溃、账本 0 污染**。
3. **冷层尾延迟无干扰门禁**：在每秒 10,000 次热更脚本决策负载下，冷层无 GC 状态机与硬风控的 P99.9 延迟波动 `< 5%`。

#### 5) 架构权衡与避坑指南
- **拒绝“双语割裂”（如底层 Rust + 上层 Lua/JS）**：双语架构迫使开发者与 AI 维护两套语法、两套类型系统与脆弱的 FFI 桥接代码。同源 `hotfix module` 共享同一前端检查器与 `SKILL.md`，只是后端目标不同（冷层编原生、热层编字节码），让 AI 写完热更逻辑在 10ms 内完成类型/效应校验并安全热推。
- **严禁热更冷层数据结构内存布局**：试图在运行期迁移 `struct` 内存字段布局（类似 Erlang 热代码升级中的 `code_change`）是复杂度与线上事故的无底洞。Jian 坚守“**状态表结构变动走灰度重启，纯逻辑/参数/规则变动走毫秒级热更**”的清晰分界。

---

### 2.6 Step 6 (`v0.7.0`)：函数级增量编译器、LSP 与 AI 结构化自修复闭环

#### 1) 阶段目标
将 `v0.1.0` 的全量单次批处理编译器重构为**按需查询（Query-Driven）的函数级增量编译器**，配备容错语法树、实时语言服务器（`jian lsp`）以及专为 AI 编码代理设计的**机器可应用 JSON 补丁与证明义务孔洞协议**，把“AI 生成 -> 编译器/SMT 校验 -> AI 定向修复”的单轮反馈延迟压缩至 50 毫秒以内。

#### 2) 语言、编译器与运行时新增特性
- **函数级按需增量编译与持久化 SMT 证明缓存**：
  - 引入类似 Salsa 的细粒度查询依赖图：`SourceText -> TokenStream -> TolerantAST -> ModuleItemSigs -> FnTypeAndEffectCheck -> FnVirHash -> SmtProofResult -> MirCodegen`。
  - **接口与实现彻底解耦**：由于 Jian 强制所有函数参数、返回值、效应 `uses [...]` 与 `requires`/`ensures` 显式写在函数签名头，只要某函数签名未变，修改其函数体内部实现**绝不触发任何调用方（Callers）的重新类型检查或重新 SMT 证明**！
  - **持久化证明指纹缓存（`.jian-cache/proofs.db`）**：对每个验证条件（`VC`）规范化命名后计算 BLAKE3 哈希，绑定编译器版本与求解器 `rlimit` 落盘缓存，未改动函数的二次构建 SMT 耗时趋近 `0ms`。
- **容错解析器（Resilient Parser）与 `jian lsp`**：
  - 改造 `src/parser.rs`：不再因局部括号或分号缺失直接丢弃整个顶层函数（`sync_top_level`），而是构造带 `ExprKind::Error` / `Stmt::Error` 占位节点的完整语法树，使未写完的函数体依然能获得局部类型补全、状态机字段提示与效应提示。
  - 交付原生 `jian lsp`：在编辑器内实时高亮未处理的事件组合、效应泄漏点以及 SMT 给出的具体反例悬浮提示。
- **AI 结构化自修复协议 v2（Machine-First JSON Auto-Repair & Typed Holes）**：
  - 扩展 `src/diag.rs` 的 JSON 诊断结构，除保留兼容 `v0.1.0` 的 `code`/`severity`/`file`/`span`/`message`/`symbol`/`expected`/`found`/`fix_hint` 全 9 项字段外，新增机器直接可执行的确定性修复载荷：
    - `suggested_edits`: 精确到字节偏移与行列区间的替换补丁列表（例如发现 `E_SM_NON_EXHAUSTIVE` 漏处理 `PendingCancel + CancelRejected` 时，直接输出插入骨架代码 `deny PendingCancel + CancelRejected;` 或转移模板的精确 `TextEdit`；发现 `E_EFFECT_VIOLATION` 时提供向签名 `uses [...]` 注入对应效应的精确补丁选项）。
    - `counterexample`: 结构化键值反例字典（来自 Step 3/4 SMT 模型）。
    - **类型与证明孔洞（Typed Proof Holes `??`）**：支持 AI 或人类在复杂分支中写 `??`，运行 `jian check --format json` 时，编译器不报模糊语法错，而是返回该位置精确的上下文环境、目标期望类型、可用效应集以及**待满足的剩余 SMT 后置条件谓词**，引导 AI 一次性填入正确表达式。

#### 3) 准入前提
- Step 1–5 的前端语法、类型/效应检查、`VIR`/SMT 证明与 `hotfix` 字节码语义趋于稳定（避免频繁重构增量查询缓存 Schema）。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **毫秒级增量响应门禁**：在包含 50 个模块、15,000 行 Jian 代码与 400 条 SMT 契约的基准工程中，修改单个函数的内部语句后执行增量 `jian check --format json`，P95 响应时间 `< 50ms`，SMT 缓存未失效函数的命中率 `100%`。
2. **AI 闭环自修复基准测试（RepairBench-200）**：构建涵盖量纲混算、效应泄漏、Typestate 非法字段访问、漏处理事件、`when` 守卫缺口、定点溢出与契约违例的 200 道故障题集，仅向 AI Agent 提供结构化 JSON 诊断输出（隐藏编译器源码），要求在 `<= 3` 轮编译反馈内自动修复至零错误并通过契约证明的成功率 `>= 95%`。

#### 5) 架构权衡与避坑指南
- **绝不允许全局类型推导跨函数边界传染**：Haskell/ML 式的全局 Hindley-Milner 类型推导虽然少写几个类型标注，但会导致一处改动引发全图增量缓存雪崩及晦涩的远端报错。Jian 坚守 `v0.1.0` 已确立的**函数签名与 `let` 显式类型标注**设计，既对 AI 局部阅读极其友好，又天然成就了完美的函数级并行增量编译。

---

### 2.7 Step 7 (`v0.8.0`)：零开销 Rust 双向互操作与 `rust_quant` 生产替换

#### 1) 阶段目标
打通 Jian 与宿主 Rust 工程（特别是 `rust_quant`）之间的**零序列化、零拷贝、零堆分配二进制与源码级互操作桥梁**，引入编译期硬实时热路径约束 `@hot_path(no_alloc, no_panic)`，并在 `rust_quant` 真实引擎中完成核心风控、OMS 与量化策略模块的生产级替换验证。

#### 2) 语言、编译器与运行时新增特性
- **编译期硬实时热路径契约 `@hot_path(no_alloc, no_panic)`**：
  - 允许在函数、状态机或整个模块上标注 `@hot_path(no_alloc, no_panic)`：
    - `no_alloc`：编译器静态禁止任何堆分配类型（如动态 `Str`、动态扩容容器）及隐式分配效应（触发 `E_HOT_PATH_ALLOC`）；
    - `no_panic`：强制要求函数内所有算术运算、数组下标访问、契约断言及状态转移均已通过 Step 3/4 的静态 SMT 证明或显式 `Result` 分支处理，确保编译产物中绝无任何隐式 `panic!`/`assert!`/`unwrap()` 分支（触发 `E_HOT_PATH_PANIC_POSSIBLE`）。
  - 支持 `#![no_std]` 代码生成模式，生成完全不依赖操作系统堆分配器的纯净核心库。
- **零拷贝 Rust 双向互操作（Zero-Copy Rust Crate Interop）**：
  - **Jian 导出为标准 Cargo Crate（`jian build --rust-crate`）**：不再仅像 `v0.1.0` 那样输出孤立 `.rs` 文件，而是自动生成完整的 Cargo 库包（含 `Cargo.toml`、`src/lib.rs`），所有导出的定长 `struct`/量纲 newtype 自动标注 `#[repr(C)]` 或 `#[repr(transparent)]`，并可选自动派生 `bytemuck::Pod`、`bytemuck::Zeroable` 与 `serde::{Serialize, Deserialize}`，直接兼容 `rust_quant` 的无锁环形队列（`rtrb`）与二进制 WAL 落盘！
  - **类型安全导入宿主 Rust 原语（`extern rust`）**：允许在 Jian 中声明宿主 Rust crate 的零拷贝值类型与纯函数接口（附带契约假定 `assumes`），编译器自动生成编译期 `const _: () = assert!(size_of::<...>() == ...);` 内存布局静态校验断言，杜绝手工 FFI 签名错位。

#### 3) 准入前提
- Step 3–6 的静态无恐慌证明、完备状态机、同源 `jian-vm` 嵌入式宿主接口与增量构建工具链就绪。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **`rust_quant` 三大核心层无缝嵌入验收**：将用 Jian 编写并经形式化证明的以下三大模块编译为 Rust crate，直接接入 `d:\UGit\Rust\rust_quant` 的 `DeterministicEngine`：
   - 事前硬风控引擎（对标 `crates/quant-risk`）；
   - 订单生命周期状态机与强平状态追踪（对标 `crates/quant-core::order` 与 `quant-engine` OMS）；
   - 三个确定性量化策略：盘口失衡微观结构策略（`ObiSignalStrategy`）、ATR 通道突破策略（`AtrBreakoutStrategy`）与 GLFT 做市报价策略（`GlftMarketMakerStrategy`）。
   原 `rust_quant` 全套工作区回归测试与 `proptest` 属性测试 100% 通过。
2. **微秒级基准性能门禁（Criterion Benchmark Gate）**：在 `rust_quant` 现有的 `pre_trade_risk_10_checks_and_order_init` 等 Criterion 基准测试下，Jian 生成版本相较手写极致优化 Rust 版本的 P50 / P99 延迟差异控制在 `<= 2%` 以内（因消除了冗余运行时边界检查，部分路径预期持平或更优），且自定义全局分配器（Counting Allocator）实测热路径堆分配次数严格为 **`0` 次**。

#### 5) 架构权衡与避坑指南
- **绝不在热路径走 JSON / Protobuf / C 字符串序列化桥接**：许多 DSL 与宿主语言交互采用跨进程 RPC 或字节流序列化，一次调用耗费数百纳秒乃至数微秒，在高频/低延迟量化引擎中完全不可接受。Jian 与 Rust 共享同一内存模型与 `#[repr(C)]`/`#[repr(transparent)]` 值布局，加上 Cargo LTO（`lto = "fat"`）跨 crate 内联，跨语言调用成本真正降为零（`0 ns`）。

---

### 2.8 Step 8 (`v0.9.0`)：三轨后端落地（Rust / Cranelift / Hotfix VM）与跨热更回放调试器

#### 1) 阶段目标
引入统一低级确定性中间表示 `Jian-MIR`，对 **Rust 转译后端 vs Cranelift 原生后端 vs LLVM IR 后端** 进行严谨的量化工程选型，落地**“Verified Rust 生产冷核 + Cranelift 亚 10ms 开发快编 + Hotfix 字节码 VM”三轨架构**，并交付支持跨热更版本回放的时间旅行调试器 `jian replay`。

#### 2) 原生后端技术路线选型评估（Rust Transpiler vs Cranelift vs LLVM IR）

在编译器演进至 `v0.9.0` 时，后端路线是决定团队生死与工具链体验的关键架构分水岭。三类技术路线的工程对比如下：

| 评估维度 | 路线 A：Verified Rust 源码/Crate 后端（由 `rustc`+LLVM 收尾） | 路线 B：纯 Rust Cranelift 原生机器码后端（JIT / Object AOT） | 路线 C：直接绑定 C++ LLVM IR 后端（`llvm-sys` / `inkwell`） |
| :--- | :--- | :--- | :--- |
| **单次增量编译+链接延迟** | 慢（调起外部 `rustc`/`cargo` 通常耗时 `300ms ~ 3s+`，拖慢 AI 高频试错与属性测试内循环） | **极快（内存内直接生成机器码 `< 5ms ~ 15ms`，较外部 `rustc` 快 20~100 倍）** | 较慢（LLVM 优化 Pass 重量级，且进程加载庞大） |
| **峰值运行性能与向量化** | **极高（直接享受 `rustc` + LLVM `-O3`、`lto = "fat"` 与 SIMD 自动向量化）** | 良-优（寄存器分配优秀，标量逻辑接近 LLVM 的 85%~95%，但深度自动向量化弱于 LLVM） | 极高（与 `rustc` Release 同源） |
| **与 `rust_quant` 生态互操作** | **原生完美（源码级泛型单态化穿透、跨 crate LTO 内联、`#![forbid(unsafe_code)]` 可审计）** | 需走 `extern "C"` ABI 边界，无法与宿主 Rust 泛型做源码级跨边界内联 | 需走 `extern "C"` 或脆弱的 LTO bitcode 版本对齐 |
| **构建依赖与跨平台维护成本** | **极低（零 C++ 依赖，仅在产物构建时调用宿主标准 `cargo`）** | **低（Cranelift 为 100% 纯 Rust crate，Windows/Linux/macOS `cargo build` 开箱即用）** | **极高（需捆绑数百 MB 特定版本的 C++ LLVM 静态库，Windows MSVC 环境极易构建破碎）** |

**架构决断结论**：
- **坚决拒绝在 1.0 周期内直接绑定 C++ LLVM（路线 C）**：直接维护 `llvm-sys` 不仅带来沉重的 C++ 构建泥潭和版本碎片化，而且其唯一优势（LLVM `-O3` 峰值优化）已经被路线 A（生成 `#![forbid(unsafe_code)]` Rust 交由 `rustc` 的 LLVM 后端结合 `lto = "fat"` 编译）100% 覆盖且更安全、更易与 `rust_quant` 内联！
- **确立基于统一 `Jian-MIR` 的三轨后端协同架构（路线 A + 路线 B + Step 5 Hotfix VM）**：
  1. **统一中端 `Jian-MIR`**：所有语法糖、泛型单态化、量纲缩放指令、状态机跳转表与已证明断言擦除均在唯一、确定性的基本块控制流图 `Jian-MIR` 层完成。
  2. **开发与 AI 验证快通道 —— Cranelift 原生后端**：驱动 `jian run`、`jian test --proptest`、`jian replay` 与 AI 高频自修复执行验证，彻底摆脱 `v0.1.0` 每次写临时目录调 `rustc.exe` 的进程开销，实现亚 10 毫秒级即改即跑。
  3. **生产发布与宿主融合通道 —— Verified Rust Crate 后端**：驱动 `state module` 生产冷核构建与 `rust_quant` 集成，既保留人类安全审计可读的 `#![forbid(unsafe_code)]` Rust 产物，又获得 `rustc` + LLVM LTO 的极致机器码性能。
  4. **在线热更逻辑通道 —— Hotfix 字节码 VM**：从同一 `Jian-MIR` 降低为 `.jbc` 紧凑字节码，与冷核和开发快编共享 100% 一致的定点/状态机语义。

#### 3) 语言、编译器与运行时新增特性
- **`Jian-MIR` 确定性中端与优化 Pass**：实现基本块 CFG、显式溢出语义指令（`CheckedMulScaled` vs 已由 SMT 证毕的 `ProvenMulScaled`）、状态机二维跳转表（`StateId × EventId` 常数时间分发）与死代码消除。
- **Cranelift JIT/AOT 后端集成**：将 `Jian-MIR` 一一映射至 Cranelift IR，支持 x86_64 与 AArch64 原生内存直跑与独立可执行文件输出。
- **时间旅行回放调试器 `jian replay`**：加载 Step 2 录制的二进制效应 WAL 轨迹（或 `rust_quant` 实盘录制的事件流），依托 Cranelift 后端实现按事件序号任意快进、倒退观察每一步状态机字段快照、契约裕度（如当前离价格笼子触发还剩多少 `bps`）及触发分支。

#### 4) 准入前提
- Step 7 (`v0.8.0`) `#[repr(C)]` 内存布局规则、`@hot_path` 语义与宿主 `jian-vm` 桥接定型。

#### 5) 硬性准出验证门槛（Hard Exit Gate）
1. **三轨后端百万级差分模糊测试（Differential Fuzzing Gate）**：使用随机 AST/MIR 生成器产出 1,000,000 组覆盖定点边界算术、复杂嵌套 `match` 与多状态机联动的合法 Jian 程序，同时在 **Verified Rust (`rustc -O`)**、**Cranelift 原生后端** 与 **Hotfix 字节码 VM** 执行，输出返回值、状态快照与效应调用序列必须 **100% 零差异（Zero Divergence）**！
2. **极速内循环编译性能门禁**：执行含 100 个单元测试用例的模块，`jian test`（Cranelift 后端）从源码变更到全部用例执行完毕的总耗时 `< 80ms`（较调起外部 `rustc` 提速 `>= 10x`）。
3. **跨热更版本确定性回放门禁**：效应 WAL 自动记录每次安全点切换的 `hotfix_rev` 与字节码哈希，针对穿插 3 次在线热更的历史行情轨迹，`jian replay` 100% 位级精确复现线上结果。

#### 6) 架构权衡与避坑指南
- **严禁多后端各自实现语义逻辑**：任何算术舍入、状态机分发或效应参数传递若在 Rust 后端、Cranelift 后端与 Hotfix VM 分别编码，必然滋生微妙的语义分裂（Backend Miscompilation Divergence）。一切高层语义必须在 `Jian-MIR` 完全降级为无歧义的原语指令，三套后端只能是 `Jian-MIR` 的薄机械翻译层，并由 CI 中的差分模糊测试永久锁死一致性。

---

### 2.9 Step 9 (`v1.0.0`)：语言规范与 ABI 冻结、核心自证与正式发布

#### 1) 阶段目标
冻结 Jian `1.0.0` 语言语法、标准能力接口、AI JSON 诊断协议与 Hotfix 字节码 ABI 的向后兼容性承诺，对编译器关键验证 Pass 实施高强度自检与形式化加固，并在 `rust_quant` 上完成对标实盘标准的 72 小时全链路（含多次在线策略热更与回滚）总验收。

#### 2) 语言、编译器与运行时交付特性
- **`Jian 1.0.0` 语言规范与诊断 Schema 冻结**：
  - 正式冻结 EBNF 语法、`jian fmt` 规范化规则、错误/告警码命名空间（`E_*` / `W_*`）以及 `Diagnostic JSON Schema v1.0`，承诺 `1.x` 周期内不破坏既有合法程序与 AI 自动化工具链解析契约。
- **核心编译器自验证与自举组件（Compiler Self-Verification）**：
  - 使用 Jian 自身重写并形式化证明编译器中最核心、最不容出错的纯算法子模块（例如：定点十进制字面量精确解析器、区间精化抽象解释器 `IntervalDomain` 以及状态机可达性/死锁图分析器），编译为零依赖 `#![forbid(unsafe_code)]` Rust crate 反哺链入 `jian` 编译器主干，实现“用简律证明简律验证器”的工程闭环！
- **确定性合规证明审计包（`jian verify --bundle`）**：
  - 面向金融机构风控合规审计需求，一键产出可复现验证包（包含规范化源码哈希、生成的 `VIR` 验证条件集、SMT `UNSAT` 证明证书摘要、属性测试种子报告以及无 `unsafe`/无 `panic` 的目标 Rust 代码哈希），第三方审计环境无需重新运行昂贵搜索即可在秒级独立核验所有风控红线已获数学证明。

#### 3) 准入前提
- Step 1–8 全部硬性准出门槛达成，且在 `v0.9.x-rc` 候选期内至少经历 4 周无语法/IR/字节码 ABI 破坏性变更。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **`rust_quant` 生产级全链路含热更终极验收**：
   - 将 Jian 1.0.0 编译产出的冷核 `quant-core`（定点/日历）、`quant-risk`（全量事前硬风控）、OMS 订单状态机及 `hotfix module` 策略层接入 `rust_quant`；
   - 连续运行 **72 小时** 多品种高压力确定性历史 Tick 重放 + CTP/SimNow 模拟盘故障注入，期间穿插 **20 次在线热更与回滚**：**0 次进程崩溃、0 次内存泄漏、0 次账实不符（仓位/冻结资金守恒率 100%）、K 线热态 0 丢失、Tick-to-Trade P99 延迟满足 `rust_quant` 实盘基线红线**。
2. **编译器可靠性与可复现构建门禁**：
   - 面对 10,000,000 轮随机变异字节流/语法树 Fuzzing（`cargo-fuzz`），`jian` 编译器本身 **0 次 ICE（Internal Compiler Error / `panic!`）**；
   - Windows 与 Linux 构建同一份 Jian 工程产出的 Rust 源码与证明审计包 SHA-256 哈希 **100% 字节级可复现（Bit-for-Bit Reproducible）**。

#### 5) 架构权衡与避坑指南
- **克制全量自举执念，聚焦高价值核心自证**：许多新语言在 1.0 前耗费数年用自己重写整个 CLI、LSP 多线程服务与 Cranelift 代码生成器，既拖垮进度又失去 Rust 生态成熟的并发与工具库支撑。Jian 1.0.0 采取最务实的**核心验证内核自举（Core-Verifier Self-Hosting）**：纯逻辑状态机与算术抽象解释器用 Jian 编写并自证后编译回 Rust 嵌入编译器，外壳工具链继续稳扎在 Rust 之上。

---

## 3. Jian 1.0.0 设计展望（`1.0.0` Design Vision）

### 3.1 生产级 `Jian 1.0.0` 程序全景预览

当演进抵达 `v1.0.0` 时，一份直接嵌入 `rust_quant` 生产引擎的期货事前风控与订单全生命周期模块（`oms_and_risk.jian`）将呈现如下形态——**无一行隐式副作用、无一处模糊状态字段、所有算术与风控边界在编译期获 SMT 静态证毕、热路径零堆分配零恐慌**：

```jian
module quant::oms_and_risk;

// 1. 零拷贝导入宿主 rust_quant 的 #[repr(C)] / Pod 基础身份原语
extern rust "quant_core" {
    type InstrumentId = CopyFixed<bytes = 4>;
    type ClientOrderId = CopyFixed<bytes = 8>;
    type VenueOrderId = FixedStr<24>;
    enum Side { Buy, Sell }
}

// 2. 精确对齐 rust_quant::SCALE (10^8) 的定点金融量纲与精化子类型
unit Price = Fixed<scale = 8>;
unit Qty = Fixed<scale = 8>;
unit Notional = Fixed<scale = 8>;

type PosPrice = Price where self > 0.00_px && self <= 10_000_000.00_px;
type OrderQty = Qty where self > 0.00_qty && self <= 100_000.00_qty;
type NonNegQty = Qty where self >= 0.00_qty && self <= 100_000.00_qty;
type CollarBps = Bps<1..=1000>; // 0.01% ~ 10.00% 价格笼子阈值

// 3. 显式能力边界：同步确定性内核仅允许单调时钟与定长二进制 WAL 审计
effect Clock {
    fn now_ns() -> Int<0..=9_000_000_000_000_000_000>;
}

effect AuditWal {
    fn append_transition(cid: ClientOrderId, ts_ns: Int, tag: FixedStr<16>) -> Unit;
}

pub enum OutboundCmd {
    None,
    SendCancel { cid: ClientOrderId },
    NotifyFilled { cid: ClientOrderId, total_filled: OrderQty },
}

// 4. 硬实时纯函数事前价格笼子校验：
//    - uses [] 静态封死任何 IO 或时钟读取
//    - @hot_path(no_alloc, no_panic) 强制 SMT 静态证明无 i128/i64 溢出且零运行时 panic 分支
@hot_path(no_alloc, no_panic)
pub fn check_price_collar(
    side: Side,
    order_px: PosPrice,
    ref_px: PosPrice,
    max_collar: CollarBps,
) -> Bool
    uses []
    ensures (order_px == ref_px) => (result == true)
{
    let band: Price = ref_px * max_collar;
    match side {
        Side.Buy => {
            // 买单上限不能击穿 ref_px + band
            return order_px <= ref_px + band;
        }
        Side.Sell => {
            // 卖单下限不能击穿 ref_px - band
            return order_px + band >= ref_px;
        }
    }
}

// 5. 经 SMT 完备证明的 Typestate 订单生命周期状态机：
//    - shared 头字段消除样板拷贝，专属字段严格按状态隔离
//    - invariant 仓位守恒律在每次状态迁移时由编译器数学证明
//    - when 守卫互斥且覆盖全集，生成代码中彻底不存在 NoMatchingGuard
@hot_path(no_alloc, no_panic)
pub state machine LiveFuturesOrder {
    shared {
        cid: ClientOrderId,
        instrument_id: InstrumentId,
        target_qty: OrderQty,
    }

    initial state PendingNew {
        leaves_qty: OrderQty,
        invariant leaves_qty == shared.target_qty,
    }

    state Accepted {
        venue_id: VenueOrderId,
        filled_qty: NonNegQty,
        leaves_qty: OrderQty,
        invariant filled_qty + leaves_qty == shared.target_qty,
    }

    state PendingCancel {
        venue_id: VenueOrderId,
        filled_qty: NonNegQty,
        leaves_qty: OrderQty,
        invariant filled_qty + leaves_qty == shared.target_qty,
    }

    terminal state Filled {
        venue_id: VenueOrderId,
        filled_qty: OrderQty,
        invariant filled_qty == shared.target_qty,
    }

    terminal state Canceled {
        filled_qty: NonNegQty,
        canceled_qty: OrderQty,
        invariant filled_qty + canceled_qty == shared.target_qty,
    }

    terminal state Rejected {
        error_code: Int<1..=65535>,
    }

    event BrokerAck { venue_id: VenueOrderId }
    event ValidatedFill { fill_qty: OrderQty }
    event RequestCancel {}
    event CancelAck {}
    event CancelRejected { reason_code: Int<1..=65535> }
    event BrokerReject { error_code: Int<1..=65535> }
    event OverfillAnomaly {}

    // PendingNew 迁移
    on PendingNew + BrokerAck -> Accepted {
        venue_id: event.venue_id,
        filled_qty: 0.00_qty,
        leaves_qty: state.leaves_qty,
    }
    on PendingNew + BrokerReject -> Rejected {
        error_code: event.error_code,
    }
    on PendingNew + CancelAck -> Canceled {
        filled_qty: 0.00_qty,
        canceled_qty: state.leaves_qty,
    }
    deny PendingNew + ValidatedFill;
    deny PendingNew + RequestCancel;
    deny PendingNew + CancelRejected;
    deny PendingNew + OverfillAnomaly;

    // Accepted 迁移：SMT 静态证明 (<, ==, >) 三分支互斥且 100% 穷尽 OrderQty 定义域！
    on Accepted + ValidatedFill when event.fill_qty < state.leaves_qty -> Accepted {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
        leaves_qty: state.leaves_qty - event.fill_qty,
    }
    on Accepted + ValidatedFill when event.fill_qty == state.leaves_qty -> Filled {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
    } emit OutboundCmd.NotifyFilled {
        cid: shared.cid,
        total_filled: shared.target_qty,
    }
    on Accepted + ValidatedFill when event.fill_qty > state.leaves_qty -> Rejected {
        error_code: 9901,
    }
    on Accepted + RequestCancel -> PendingCancel {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty,
        leaves_qty: state.leaves_qty,
    } emit OutboundCmd.SendCancel { cid: shared.cid }
    on Accepted + CancelAck -> Canceled {
        filled_qty: state.filled_qty,
        canceled_qty: state.leaves_qty,
    }
    deny Accepted + BrokerAck;
    deny Accepted + CancelRejected;
    deny Accepted + BrokerReject;
    deny Accepted + OverfillAnomaly;

    // PendingCancel 迁移：撤单被拒安全回退 Accepted，在途成交保持精确数量守恒
    on PendingCancel + CancelAck -> Canceled {
        filled_qty: state.filled_qty,
        canceled_qty: state.leaves_qty,
    }
    on PendingCancel + CancelRejected -> Accepted {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty,
        leaves_qty: state.leaves_qty,
    }
    on PendingCancel + ValidatedFill when event.fill_qty < state.leaves_qty -> PendingCancel {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
        leaves_qty: state.leaves_qty - event.fill_qty,
    }
    on PendingCancel + ValidatedFill when event.fill_qty == state.leaves_qty -> Filled {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
    } emit OutboundCmd.NotifyFilled {
        cid: shared.cid,
        total_filled: shared.target_qty,
    }
    on PendingCancel + ValidatedFill when event.fill_qty > state.leaves_qty -> Rejected {
        error_code: 9901,
    }
    deny PendingCancel + BrokerAck;
    deny PendingCancel + RequestCancel;
    deny PendingCancel + BrokerReject;
    deny PendingCancel + OverfillAnomaly;
}

// 6. 受控副作用驱动层：单态化零开销能力注入，回测与实盘共享同一确定性状态转移
@hot_path(no_alloc)
pub fn process_order_event(
    order: LiveFuturesOrder,
    ev: LiveFuturesOrder.Event,
) -> Result<(LiveFuturesOrder, OutboundCmd), LiveFuturesOrder.Error>
    uses [Clock, AuditWal]
{
    let ts: Int = Clock.now_ns();
    let stepped: (LiveFuturesOrder, OutboundCmd) = order.step_with_cmd(ev, OutboundCmd.None)?;
    AuditWal.append_transition(order.cid, ts, "ORDER_STEP"_fstr);
    return Ok(stepped);
}
```

**同源热更脚本预览（`atr_signal.hotfix.jian` —— 不含任何持久状态，盘中毫秒级热替换，绝不丢 K 线热态）：**

```jian
hotfix module quant::atr_signal_hotfix;

// 只读冷层状态视图（编译器禁止修改冷层内存，违者直接报错）
reads [MarketBarView, PositionView];

// 热更模块内可使用受控临时列表/字符串（由隔离 Arena 在函数返回后 O(1) 归零），
// 但任何输出决策均须封装为纯值 SignalIntent 交回冷层风控与状态机裁决。
pub fn evaluate_breakout(
    last_px: PosPrice,
    bars: MarketBarView,
    pos: PositionView,
) -> Option<SignalIntent>
    uses []
{
    if !bars.is_warmed_up() {
        return None;
    }
    let upper: Price = bars.channel_high() + bars.atr() * 2500_bps;
    let lower: Price = bars.channel_low() - bars.atr() * 2500_bps;
    if pos.net_qty() == 0.00_qty && last_px > upper {
        return Some(SignalIntent.OpenLong { qty: 1.00_qty });
    }
    if pos.net_qty() > 0.00_qty && last_px <= bars.trailing_stop(25000_bps) {
        return Some(SignalIntent.CloseAll { reduce_only: true });
    }
    return None;
}
```

---

### 3.2 人机协同新范式：“人类审查意图与契约，AI + 编译器证明并生成实现”

在传统通用语言（Python / TypeScript / Go 乃至常规命令式 Rust）中，AI 辅助编程面临一个根本性结构矛盾：**AI 生成代码的速度是人类的百倍，但人类逐行审查命令式实现细节以排查隐蔽边界 Bug 的认知带宽并未增长**。在量化交易与资金结算场景下，AI 漏写一条 `CancelRejected` 状态回退、在热路径偷偷调用一次系统时钟或把 `Price` 与 `Qty` 混加，都可能酿成严重生产事故。

`Jian 1.0.0` 通过语言结构彻底重塑了人、AI 与编译器的权责边界：

```mermaid
sequenceDiagram
    participant H as 人类架构师与风控负责人
    participant A as AI 编码代理 (Agent)
    participant C as Jian 增量编译器与 SMT 证明器
    participant R as Cranelift 原生快跑与 Proptest

    H->>A: 1. 定义与冻结规格面 (Unit 量纲 / uses 能力 / Typestate 状态拓扑 / requires 与 ensures 与 invariant)
    A->>C: 2. 合成函数体实现与状态转移代码 (支持 ?? 孔洞查询)
    C-->>A: 3. 50ms 内返回结构化 JSON 诊断 (SMT 具体反例 + 精确 TextEdit 修复补丁)
    A->>C: 4. 依据反例迭代收敛直至类型 + 效应 + 守卫完备 + 契约 UNSAT 全部证毕
    C->>R: 5. 降级 Jian-MIR 执行 10000 组契约驱动属性测试与效应回放校验
    R-->>H: 6. 输出 Verified Rust Crate + 合规证明审计包 (人类仅需审查顶层契约面变更)
```

1. **人类只对高信噪比的“意图与契约面”（~15% 代码量）签字负责**：
   架构师与业务/风控专家只需审查四个声明层——① 量纲与精化值域（`Price`、`CollarBps`）；② 函数允许触碰的外部能力清单（`uses [...]`）；③ 状态机的状态集合、终态定义与守恒不变量（`invariant`）；④ 函数的前后置契约（`requires` / `ensures`）。这四者直接对应业务需求文档，无繁琐控制流噪音，人类可在数分钟内完成高置信度审计。
2. **AI 专注填充受高度约束的“实现体”（~85% 代码量）**：
   繁琐的分支枚举、字段映射、错误处理与边界算术完全交由 AI 代理自动合成。得益于 Jian 的单一规范语法，AI 不会在十种写法与宏魔法之间摇摆。
3. **编译器与 SMT 求解器充当“零信任数学仲裁官”**：
   无论 AI 产生了何种幻觉，只要实现体违背了人类冻结的 `uses []` 纯度、`invariant` 守恒律或 `when` 守卫完备性，编译期静态门禁立即拦截并吐出精确反例与 AST 补丁，直至实现被数学证明满足规格为止。**代码审查从“凭肉眼猜实现有没有 Bug”升维为“核对契约是否准确表达了业务意图”**。

---

### 3.3 `1.0.0` 编译器与生态全景架构

在 `v1.0.0` 终态下，Jian 工具链呈现为一套**前端唯一规范化、中端形式化可证、后端双轨零开销、全链路确定性可回放**的现代编译器架构：

```mermaid
flowchart TD
    SRC["Jian 源码 (.jian) + SKILL.md + locales/*.messages"] --> FE["容错前端 (Lexer / Resilient Parser / Canonical AST)"]
    FE <--> FMT["jian fmt / jian lsp (单一规范语法闭环)"]
    FE --> INC["函数级增量查询引擎 (Salsa-style Query DB)"]
    INC --> CHK["类型 / 定点量纲 / 效应 / Typestate / 冷热分离检查器"]
    CHK --> VIR["验证中间表示 (VIR SSA) + 持久化 BLAKE3 证明缓存"]
    VIR --> SMT["可判定 SMT 引擎 (区间抽象解释 + QF_LIA / QF_BV 固定 rlimit)"]
    SMT -->|"SAT (反例 + TextEdit)"| JSON["Machine-First 多语言 JSON 诊断与自修复协议 v1.0"]
    SMT -->|"UNSAT (100% 证毕)"| MIR["Jian-MIR 确定性中端 (冷/热分离校验 + 已证断言零开销擦除)"]
    MIR -->|"state module (0 GC)"| BE_RS["后端 A: Verified Rust Crate 后端 (no_std / repr-C / Pod / LTO)"]
    MIR -->|"开发与测试"| BE_CL["后端 B: Cranelift 纯 Rust 原生后端 (亚 10ms JIT / AOT)"]
    MIR -->|"hotfix module"| BE_VM["后端 C: 同源 Hotfix 字节码 VM (安全点热替换 + Arena/定额步进 GC)"]
    BE_RS --> QUANT["无缝嵌入 rust_quant 等生产冷核引擎 (0 ns 跨界开销)"]
    BE_VM -->|"只读 StateView / 纯值 Command"| QUANT
    BE_CL --> REPLAY["jian test --proptest / jian replay 跨热更版本时间旅行调试器"]
```

- **三轨后端职责正交互补**：
  - **Verified Rust Crate 后端（冷核生产）**：承载 `state module`，产出 `#![forbid(unsafe_code)]`、0-GC、`#[repr(C)]`/`bytemuck::Pod` 标准 Rust 库，与 `rust_quant` 通过 Cargo `lto = "fat"` 融为一体；
  - **同源 Hotfix 字节码 VM（热逻辑在线演进）**：承载 `hotfix module`，通过只读 `StateView` 与冷核解耦，毫秒级安全点热更与一键回滚，内部采用单次调用 Arena 归零 + 定额步进式增量 GC，绝不拖累冷核延迟；
  - **Cranelift 原生后端（开发与 AI 自修闭环）**：零外部进程调用、亚 10 毫秒编译执行，支撑高频属性测试与跨热更版本时间旅行回放。
- **机器优先的 JSON 契约闭环**：从诊断报错、反例展示、孔洞（`??`）证明义务查询到合规证明包（`jian verify --bundle`），所有编译器输出均以严格版本化的 JSON Schema 为第一公民，人类终端文本仅是其上的渲染视图。
- **端到端确定性重放（Deterministic Replayability）**：因为所有非确定性输入（纳秒时钟、网络报文、随机数、磁盘读取）在语言层被 `uses [...]` 100% 收敛至显式 `effect` 通道，任何一次生产异常均可通过录制的微小型二进制效应日志在 `jian replay` 中实现单步、确定性、跨平台精确复现。

---

### 3.4 明确的非目标（Explicit Non-Goals：`Jian 1.0.0` 刻意拒绝成为什么）

一门领域系统语言的锋利度，首先取决于它**明确拒绝做什么**。为保持极简的语义核心、可判定的毫秒级形式化验证与 AI 生成的零歧义性，`Jian 1.0.0` 确立以下五大永久性非目标：

1. **绝不试图取代宿主 Rust 的底层系统/硬件编程角色（拒绝 `unsafe`、裸指针与复杂生命周期体操）**：
   Jian 不操作裸内存地址、不编写内核/网卡驱动、不实现无锁并发原语（如 `rtrb` 环形队列）或 C++ SDK 绑定（如 `ctp-rs` `cxxbridge`）。底层内存设施与并发容器由宿主 Rust 承担，Jian 专注承载最需要形式化保证的**业务逻辑、风控红线、账务状态机与确定性策略内核**。
2. **绝不在冷状态核心 (`state module`) 引入垃圾回收（GC）或全局 STW 停顿**：
   核心状态机、账本与硬风控底座永远保持 0 GC、0 隐式装箱、0 后台回收线程；仅有物理隔离的 `hotfix module` 字节码 VM 允许使用单次调用 Arena 归零与 `< 100µs` 有界步进式增量 GC，绝不允许热更层内存波动穿透至冷核尾延迟。
3. **绝不引入“同义多写法”的语法糖、隐式魔法与图灵完备宏系统**：
   刻意拒绝用户自定义运算符重载、隐式类型转换（Implicit Coercion）、传统面向对象类继承（Class Inheritance）、未声明异常栈展开（Unchecked Exceptions）、可变全局单例以及复杂过程宏（Procedural Macros）。在 Jian 中，“做同一件事只有唯一规范写法”，永远不为少敲几个字符而牺牲局部可读性与 AI AST 修复的确定性。
4. **绝不滑向不可判定的学术交互式定理证明器（不做 Coq / Lean 4 / Isabelle）**：
   拒绝任意高阶依赖类型（Full Dependent Types）和需要人类手写数百行证明策略脚本（Proof Tactics）的交互式证明体系。Jian 的形式化能力严格收敛在**编译器毫秒级可自动判定**的精化值域、线性/有界位向量算术与有限 Typestate 状态机之内；凡超出自动判定预算的复杂数学性质，一律显式拆分简单引理或交由契约驱动的 `proptest` 边界验证兜底。
5. **绝不在语言核心捆绑有色异步运行时、反射、Web/GUI 全栈或异构双语脚本胶水**：
   不在核心语言内置协程调度器、运行时反射或沉重的通用脚本运行时（拒绝“底层一套语言 + 上层再套 Lua/JS”的双语割裂）；在线热更只通过极简同源 `hotfix module` 字节码 VM 完成，网络通信（如 `tokio` / WebSocket）与界面（`ratatui` / `tauri`）完全留给成熟的宿主生态，经由薄而严格的类型化 `effect` 边界对接。
