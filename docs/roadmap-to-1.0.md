# 简律 (Jian) `v0.1.0 -> v1.0.0` 工程演进路线图与 `1.0.0` 设计展望（Rev.3 · 统一 Rust VM 与分层 JIT 架构）

> **文档定位**：本文档基于 `jian` `v0.1.0` 真实编译器原型代码库（`src/lexer.rs`、`src/parser.rs`、`src/ast.rs`、`src/checker.rs`、`src/codegen.rs`、`src/diag.rs`、`src/i18n.rs`、`locales/*.messages`、`SKILL.md`），确立了**「纯 Rust 宿主运行时 + 统一跨平台 `.jbc` 字节码 VM（Tier-0 解释器 + Tier-1 内置 Cranelift JIT）+ 冷状态与热逻辑原生分离」**的单主干架构路线（对标 .NET CLR / Erlang BEAM / Wasmtime），规划从 `v0.1.0` 到 `v1.0.0` 的 **9 阶段工程演进路线图**，并以 Web 服务（HTTP `request handler`）与 `rust_quant` 确定性量化引擎为双试金石，给出 `v1.0.0` 完整设计展望。

---

## 1. 执行摘要（Executive Summary）

### 1.1 核心架构决断：为什么彻底收拢为「统一 Rust VM + `.jbc` 字节码 + 内置分层 JIT」

在 `v0.1.0` 最小原型中，简律采用“转译成 Rust 源码再调外部 `rustc`”的临时引导路线以快速验证语法、类型、效应与 Typestate 检查器。但如果沿旧方案继续演进，工具链会迅速膨胀为三套割裂后端（Rust 转译器 + 独立原生编译器 + 独立热更虚拟机），维护成本高、语义易分裂，且强依赖本机安装完整的 Rust 工具链。

自 **Rev.3** 起，简律确立单一、轻量、高内聚的主干执行架构：

1. **一份跨平台产物（`.jbc` 静态强类型字节码）**：所有简律源码（无论 `state module` 冷状态底座还是 `hotfix module` 业务逻辑）均由唯一前端与中端 `Jian-MIR` 毫秒级编译为平台无关的紧凑寄存器字节码 `.jbc`（类似 Java `.class` / .NET `.dll`），一次编译，Windows / Linux x86_64 / Linux ARM64 / macOS 通用运行，目标机无需安装 `rustc` 或 C++ 工具链。
2. **一个纯 Rust 宿主与分层执行虚拟机（`jian-vm`）**：
   - **操作系统与重IO能力全部交由 Rust 宿主兜底**：子进程拉起（`Process.spawn`，避开多线程 `fork` 死锁）、HTTP/TCP 网络栈、文件与数据库驱动、CTP 期货 C++ FFI 等全部封装为 Rust 宿主模块，通过显式 `effect` 能力表向 VM 暴露，简律自身不重复造操作系统轮子。
   - **Tier-0 解释器 + Tier-1 内置 Cranelift JIT 双级执行**：因为 `.jbc` 是**静态强类型 + 定长内存布局**（没有 JS/Python 的动态类型猜测与反优化泥潭），纯 Rust 编写的 `cranelift-jit` 只需 **1～5ms** 即可在内存内将 `.jbc` 直接编成当前 CPU 的原生机器码，峰值性能达到 `rustc --release` 的 **70%～85%（1.2～1.5 倍原生速度，稳居 Java HotSpot / .NET RyuJIT 同一梯队）**。
3. **冷状态与热逻辑在同一 VM 内原生分离（零跨界 FFI 桥接）**：
   - **`state module`（冷状态底座）**：存放在 `jian-vm` 管理的平坦定长内存区，**0 GC、启动后锁定内存布局不热更**，承载状态机、账本、环形 K 线缓存与硬风控红线；
   - **`hotfix module`（可热更纯逻辑）**：严禁持有持久状态，仅能通过只读 `StateView` 读取冷层快照并输出纯值 `Event`/`Command`/`HttpResponse`，在独立 Arena/有界步进 GC 沙箱内运行；改完业务代码编出新 `.jbc` → Cranelift JIT 当场编译 → 安全点原子切换函数指针，**`< 5ms` 完成在线热更且跑在原生机器码速度上**。
4. **AI-First 规范语法 + 外置 i18n + 静态可证明护栏**：配合仓根 `SKILL.md`、外置多语言报错表（`locales/*.messages`）、强制 `uses [...]` 权限声明、一等 Typestate 状态机与可判定 SMT 契约证明，把 AI 编码的幻觉消灭在生成 `.jbc` 之前。

### 1.2 九阶段演进总览（`v0.1.0 -> v1.0.0`）

```mermaid
flowchart LR
    B0["v0.1.0 引导原型: 词法/语法/检查器/Typestate/i18n/SKILL.md"] --> S1["Step 1 (v0.2.0): ADTs / 10^8 定点 / state 与 hotfix 语法边界"]
    S1 --> S2["Step 2 (v0.3.0): Jian-MIR 与 .jbc 字节码 / Rust VM Tier-0 / Web Hello World"]
    S2 --> S3["Step 3 (v0.4.0): VM 内置 Tier-1 Cranelift JIT (Java/.NET 性能梯队)"]
    S3 --> S4["Step 4 (v0.5.0): 在线热更引擎 (hotfix JIT 安全点切换 + 隔离 Arena/步进 GC)"]
    S4 --> S5["Step 5 (v0.6.0): VIR + SMT 精化与契约静态证明 / 字节码断言擦除"]
    S5 --> S6["Step 6 (v0.7.0): Typestate 守卫完备互斥证明 / 守恒律与组合状态机"]
    S6 --> S7["Step 7 (v0.8.0): 函数级增量编译器 / LSP / AI JSON 自修复闭环"]
    S7 --> S8["Step 8 (v0.9.0): 嵌入式 Rust Host SDK (jian-vm Crate) / 跨热更回放"]
    S8 --> S9["Step 9 (v1.0.0): 规范与 .jbc ABI 1.0 冻结 / 核心自证 / 72h 总验收"]
```

### 1.3 路线图里程碑总表（共 9 个 Step）

| 阶段 (Step) | 目标版本 | 核心主题 (Core Theme) | 关键交付物 (Key Deliverables) | 硬性准出门槛 (Hard Exit Gate) | 风险等级 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `v0.2.0` | 核心代数类型、定点量纲与冷/热模块语法基座 | `struct`/`enum`/`match`/`Unit`、`Option`/`Result`、定长栈集合 (`Array<T,N>`/`FixedStr<N>`)、有界循环、`10^8` 定点量纲、状态机一等类型化、`state module`/`hotfix module` 语法约束、`Jian.toml`、`jian fmt` | 等价重写 `quant_core` 定点与日历向量 100% 一致；静态拦截 `hotfix module` 持久状态（`E_HOTFIX_STATEFUL`）；`jian fmt --check` 100% 幂等 | 低-中 |
| **Step 2** | `v0.3.0` | `Jian-MIR`、`.jbc` 字节码、`jian-vm` Tier-0 解释器与 Rust 宿主桥（退役 `rustc`） | 紧凑寄存器式 `.jbc` 格式、`Jian-MIR` 降低器、纯 Rust `jian-vm`（Tier-0 解释器 + 0-GC 冷状态区）、Rust 宿主能力接口（`Console`/`Clock`/`Process.spawn`/`HttpServer`）、`with` 效应处理器、同步核/`async effect` 壳、效应 WAL 录制回放 | `jian run` 彻底摆脱外部 `rustc`（编译 `< 5ms`）；跑通真实 **Web Hello World (`examples/web_hello.jian`)** 且支持无端口 Mock 单测；Windows 编 `.jbc` 在 Linux x86_64/ARM64 位级一致运行 | 中 |
| **Step 3** | `v0.4.0` | `jian-vm` 内置 Tier-1 Cranelift JIT（对标 Java / .NET 性能） | 在 `jian-vm` 内部集成纯 Rust `cranelift-jit`，将同一份静态强类型 `.jbc` 在 `1~5ms` 内编译为 x86_64/ARM64 原生机器码；冷热路径统一分层调度 | Tier-0 解释器 vs Tier-1 Cranelift JIT 跑通 **100 万轮差分模糊测试 0 偏差**；`quant_core`/策略热循环基准达原生 `rustc --release` 的 `>= 70%`（`<= 1.5x`），冷路径 0 次堆分配 | 中-高 |
| **Step 4** | `v0.5.0` | 同源在线热更引擎（`hotfix` JIT 安全点切换 + 隔离轻量 GC） | `jian hotfix build`（`< 5ms` 出增量 `.jbc`）、VM 内 JIT 热编译 + 安全点原子切换函数表 + RCU 回收旧代码页 + `< 1ms` 一键回滚；`hotfix` 隔离堆（单次调用 `O(1)` Arena 归零 + `<= 100µs` 有界步进式增量 GC + Fuel 步数限流） | 在线热更运行中的 **Web `request handler`** 与 **`ATR` 突破策略**耗时 `< 5ms`、不断连、0 丢 K 线/内存热态；30 组故障热更脚本 100% 被沙箱/风控拦截并自动回滚，主进程 0 崩溃 | 中-高 |
| **Step 5** | `v0.6.0` | SMT 精化类型、静态契约证明与字节码断言擦除 | 验证中间表示 (`VIR`)、区间抽象解释 + `QF_LIA`/`QF_BV` 固定 `rlimit` SMT 求解器、调用点 `requires`/`ensures`/`old()`/`invariant` 与算术无溢出静态证明、**从 `.jbc` 中零开销擦除已证明检查**、JSON 反例合成、`jian test --proptest` | 单函数 SMT 验证耗时 `<= 200ms`；全量重写 `quant-risk` 10+ 重事前硬风控，`.jbc` 中运行时契约/溢出陷阱指令数为 `0`，50 组边界缺陷集 100% 输出精确 JSON 反例 | 高 |
| **Step 6** | `v0.7.0` | 高阶 Typestate 完备性证明、守恒律与组合状态机 | `when` 守卫互斥性与完备性 SMT 证明（从 `.jbc` 彻底移除 `NoMatchingGuard`）、跨转移数量/资金守恒不变量、无死锁终态可达证明、`shared` 共享不可变头字段、`emit` 纯值命令与组合监督状态机 | 完整证明 `rust_quant` OMS 订单生命周期（含部分成交、`CancelRejected` 回退、迟到成交窗口与强平监督器）零透支、无死锁、零 `NoMatchingGuard` 分支 | 高 |
| **Step 7** | `v0.8.0` | 函数级增量编译器、LSP 与 AI 结构化自修复闭环 | Query 驱动的函数级增量编译与 BLAKE3 SMT 证明缓存、容错解析器、`jian lsp`、含精确 `TextEdit` 补丁与证明孔洞 (`??`) 的 JSON 修复协议 v2、多语言配置表与 `SKILL.md` 自动漂移校验 | 单函数修改增量类型检查 + SMT 重验 + `.jbc` 重编 P95 `< 50ms`；200 组缺陷题集 (`RepairBench-200`) 上 AI 代理在 `<= 3` 轮交互内自动修复并证毕通过率 `>= 95%` | 中-高 |
| **Step 8** | `v0.9.0` | 嵌入式 Rust Host SDK (`jian-vm` Crate)、双宿实测与跨热更时间旅行回放 | 发布可嵌入宿主 Rust 的 `jian-vm` SDK（`extern host` + `#[repr(C)]` 编译期布局断言、`@hot_path(no_alloc, no_panic)` 校验）；直接嵌入 `rust_quant` 与 `axum`/HTTP 宿主；附带 `hotfix_rev` 锚点的跨热更时间旅行调试器 `jian replay` | `jian-vm` 加载冷核风控/OMS `.jbc` + 热更策略 `.jbc` 直接嵌入 `rust_quant::DeterministicEngine`，全量回归测试 100% 通过、冷路径 0 堆分配、P99 延迟达生产红线；穿插 3 次在线热更的历史 WAL 100% 位级复现 | 中-高 |
| **Step 9** | `v1.0.0` | 规范与 `.jbc` ABI 1.0 冻结、核心验证器自证与 72h 总验收 | 冻结语法、`Diagnostic JSON Schema 1.0`、Host Effect ABI 1.0 与 `.jbc` Bytecode ABI 1.0；用简律重写并自证编译器核心纯算法模块；合规证明审计包 (`jian verify --bundle`)；72h 含在线热更生产级总验收 | `rust_quant` 72h 压力回放/SimNow + Web 服务 72h 压测（穿插 20 次在线热更与回滚）0 崩溃、0 契约违例、0 热态丢失、100% 账实守恒；1000 万轮 Fuzzing 0 ICE；跨平台 `.jbc` 哈希 100% 可复现 | 中 |

---

## 2. 分阶段工程演进路线图（`v0.1.0 -> v1.0.0`）

### 2.0 演进起点：`v0.1.0` 真实代码库现状与技术边界锚定

**`v0.1.0` 已落地的核心能力（零外部依赖 Rust 实现，`cargo test` 8/8 与 `clippy -D warnings` 全绿）：**
- **前端、外置多语言诊断与 AI 防跑偏基建**：手写词法/语法分析器（`src/lexer.rs`、`src/parser.rs`）、外置多语言诊断配置表引擎（`src/i18n.rs` + `locales/zh.messages` + `locales/en.messages`，源码零自然语言报错硬编码，支持 `--lang zh|en`、`JIAN_LANG` 与 `--locale-file` 运行时覆盖及 Key 一致性单测）、零依赖 JSON 诊断序列化器（`src/diag.rs`），以及仓根 `SKILL.md` / `AGENTS.md` AI 编写防跑偏规范与本地 Git 仓库。
- **基础类型与金融量纲原型**：内置 `Int`（`i64`）、`Bool`、`Str`、`Price`、`Qty` 与区间精化类型 `Bps<min..=max>`；静态拦截量纲混算、编译期常量除零与 `Bps` 区间越界。
- **强制副作用声明与一等 Typestate 原型**：所有 `fn` 强制显式声明 `uses [...]`，静态实施直接与传递性副作用封闭检查；状态机支持 `initial`/`state`/`terminal`、`event`、`on ... [when ...]` 与 `deny`，实施跨状态字段隔离、非终态×全事件穷尽性与初态可达检查。
- **临时引导后端**：`src/codegen.rs` 将 AST 翻译为 `#![forbid(unsafe_code)]` Rust 并由 `jian run` 调起本机 `rustc` 编译执行（用于 `v0.1.0` 快速闭环验证，将于 Step 2 正式由 `jian-vm` 取代退役）。

**`v0.1.0` 亟待突破的真实工程边界：**
1. **类型与模块表达力不足**：仅 6 种内置类型，缺 `Unit`/`struct`/`enum`/`match`/定长栈数组/有界循环、`10^8` 定点缩放、一等状态机值类型与 `state module`/`hotfix module` 多文件工程体系。
2. **强依赖外部 `rustc` 进程且无自有 VM**：每次 `jian run` 均需落盘 `.rs` 并启动外部 `rustc`（秒级延迟），无法跨平台分发单一字节码产物，也无法接入 `HttpServer`/`Process.spawn` 等自定义宿主能力（`E_UNSUPPORTED_MAIN_EFFECT`）。
3. **尚无在线热更与分层 JIT**：改一行策略或 HTTP 路由仍需全量重编重启进程，内存热态全部丢失。
4. **契约与守卫尚未静态证明**：`requires`/`ensures` 仅做运行时断言，状态机 `when` 守卫存在运行时 `NoMatchingGuard` 盲区。
5. **批处理前端**：无函数级增量查询、无 LSP、无精确 `TextEdit` 自动修复载荷。

---

### 2.1 Step 1 (`v0.2.0`)：核心代数类型、定点量纲与冷/热模块语法基座

#### 1) 阶段目标
补齐生产级业务建模所需的最小完备数据类型、有界控制流、`10^8` 定点金融算术、一等状态机值类型，并在前端语义层正式确立 **`state module`（冷状态）与 `hotfix module`（无状态热逻辑）** 的静态分界，为 Step 2 字节码虚拟机奠定完整的类型与内存布局基座。

#### 2) 语言与编译器新增特性
- **代数数据类型与模式匹配**：
  - 引入 `Unit`、值语义 `struct`、带载荷 `enum`、内置 `Option<T>` 与 `Result<T, E>`；
  - 引入强制穷尽的 `match`（缺失分支报 `E_MATCH_NON_EXHAUSTIVE`）、`else if` 链及通用结构体字段访问（解除 `v0.1.0` 仅允许 `state.*`/`event.*` 的限制）。
- **栈上定长集合与有界循环**：
  - 引入定长数组 `Array<T, N>`、只读切片 `Slice<T>` 与定长字节串 `FixedStr<N>`（零堆分配，直接映射到后续 VM 的冷状态平坦内存块）；
  - 引入静态保证终止的有界循环 `for i in start..end` 与 `for item in slice`，纯内核刻意不提供无界 `while true`。
- **可配置 `10^8` 定点量纲系统**：
  - 支持 `unit Price = Fixed<scale = 8>;`、`unit Qty = Fixed<scale = 8>;`、`unit Notional = Fixed<scale = 8>;`，精确十进制字面量（`3500.50_px` 编译期无浮点直转 `i64` 定点值，超精度报 `E_FIXED_PRECISION_OVERFLOW`）；
  - 统一 `Price * Qty -> Notional`（`i128` 中间积缩放与溢出检查）、`Price * Bps -> Price`、`Notional * Bps -> Notional` 算术规则；修复 `i64::MIN` 字面量边界与 `Bps` 一元取负，推广区间精化至通用整数/定点（`Int<min..=max>`）。
- **状态机一等类型化与冷/热模块声明**：
  - `state machine M` 自动注册类型 `M`、`M.Event`、`M.Error`，可在普通函数内构造并调用 `m.step(ev)`。
  - 引入工程清单 `Jian.toml`、显式导入 `import pkg::mod::{...};`（禁止 `import *`）、`Span` 升级为 `{ file_id, start_byte, end_byte, ... }` 以及零配置规范格式化器 `jian fmt`。
  - 引入 `state module` 与 `hotfix module` 语法修饰及前端检查：
    - `hotfix module` 内声明持久状态字段或 `state machine` 存储直接报 `E_HOTFIX_STATEFUL`；
    - `hotfix module` 只能通过 `reads [StateView]` 声明只读状态投影，且禁止声明高危外部能力（如 `uses [Process]` / `uses [Fs]`，报 `E_HOTFIX_FORBIDDEN_EFFECT`）。

#### 3) 准入前提
- `v0.1.0` 全部测试（8/8）与 `clippy -D warnings` 全绿。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. 使用 Jian 多模块重写 `rust_quant::quant_core` 的定点算术、手续费与交易时段日历，跑通 1,000+ 组对照测试向量 100% 位级一致；
2. 单元测试覆盖 `E_HOTFIX_STATEFUL` 与 `E_HOTFIX_FORBIDDEN_EFFECT` 静态拦截，且 `locales/zh.messages` 与 `locales/en.messages` 100% Key 对齐；
3. 全仓示例执行 `jian fmt` 后再跑 `jian fmt --check` 100% 幂等。

---

### 2.2 Step 2 (`v0.3.0`)：`Jian-MIR`、`.jbc` 字节码、`jian-vm` Tier-0 解释器与 Rust 宿主桥（Web Hello World 里程碑）

#### 1) 阶段目标
打造简律真正的心脏——**用纯 Rust 编写的自研字节码虚拟机 `jian-vm`（Tier-0 寄存器解释器）**、跨平台紧凑字节码 **`.jbc`** 与标准 **Rust 宿主能力桥（Host Effect Bridge）**；彻底退役 `v0.1.0` 调外部 `rustc` 的临时脚手架，正式落地“同步确定性内核 + `async effect` 异步宿主壳”，并交付**第一个可直接在浏览器访问的 Web Hello World（HTTP `request handler`）**。

#### 2) 架构与新增特性
- **统一确定性中端 `Jian-MIR` 与跨平台 `.jbc` 字节码格式**：
  - 将类型检查后的 AST 降级为显式控制流图 `Jian-MIR`（所有定长类型尺寸、字段偏移、定点缩放指令、状态机二维跳转表与 `uses [...]` 能力槽位完全固化）；
  - 编译为紧凑、带版本头与类型签名的**静态强类型寄存器字节码 `.jbc`**（单模块编译 `< 5ms`），天然平台无关（小端定长编码，无宿主指针地址）。
- **纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0 解释器）**：
  - **零 GC 冷状态区（Cold State Store）**：为 `state module` 分配平坦定长内存块与静态字段偏移表，启动加载后锁定布局，无装箱、无 GC 扫描；
  - **高性能寄存器指令集**：相比栈式虚拟机大幅减少派发次数，直接映射定点算术（`AddChecked`、`MulScaled1e8`）、结构体字段读写、状态机表跳转与宿主能力调用指令 `CallEffect(slot_id, fn_id)`；
  - **内置确定性效应 WAL**：在 `CallEffect` 这一唯一边界自动支持 `--record-effects`（录制外部时钟/HTTP 请求/柜台回报）与 `--replay-effects`（脱离真实网络与时钟位级重放）。
- **Rust 宿主能力桥（Host Effect Providers）与同步核/异步壳分离**：
  - 全部操作系统与 IO 能力由 Rust 宿主按能力表注入（正式退役 `E_UNSUPPORTED_MAIN_EFFECT`，并修复 `v0.1.0` 重复 `uses [A, A]` 检测 `E_DUP_USES_EFFECT`）：
    - `Console`：标准输入输出；
    - `Clock`：单调纳秒时钟；
    - `Process`：安全子进程拉起 **`Process.spawn`**（底层封装 `std::process::Command` / `posix_spawn` / `CreateProcess`，严禁暴露易引发多线程死锁的裸 POSIX `fork()`）；
    - `async effect HttpServer`：基于 Rust 宿主 HTTP 运行时监听端口，收到 HTTP 请求后解码为纯值 `HttpRequest`，驱动同步简律 `handle_request(req) -> HttpResponse` 返回响应；
  - **语言内 `with Effect => Handler`**：支持纯 Jian 代码替换任意能力实现（回测、HTTP handler 无端口单测零外部桩）；
  - **同步核铁律（`E_ASYNC_IN_DETERMINISTIC_CORE`）**：禁止任何 `state machine`、契约及纯同步核心直接或间接调用 `async effect`。

#### 3) 准入前提
- Step 1 (`v0.2.0`) 代数类型、定长值语义与冷/热模块前端就绪。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **彻底摆脱外部 `rustc` 依赖**：`jian build` 输出 `.jbc`、`jian run app.jbc` 直接由 `jian-vm` 执行，常规模块编译耗时 `< 5ms`；
2. **Web Hello World 端到端验收（`examples/web_hello.jian`）**：
   - 启动 `jian run examples/web_hello.jian`，真实 HTTP 请求 `GET http://127.0.0.1:8080/hello` 返回 `200 OK` 与预期正文；
   - 同一份 `handle_request` 在 `jian test` 中通过 `with` 注入构造的 `HttpRequest`，**无需监听真实端口**即可完成单元测试与请求轨迹重放；
3. **跨平台 `.jbc` 字节码一致性门禁**：在 Windows 编译产出的同一份 `.jbc` 文件，直接拷贝至 Linux x86_64 与 Linux ARM64 的 `jian` 运行时执行，10 万条效应轨迹重放哈希 100% 一致。

#### 5) 架构权衡与避坑指南
- **为什么选择静态强类型寄存器字节码，而不是动态类型栈式字节码（如 CPython）**：寄存器指令集不仅解释执行速度显著高于栈式 VM，更重要的是每条虚拟寄存器指令携带精确的静态宽度（`i64` / `i128` / 定长槽），这让 Step 3 接入 `cranelift-jit` 成为近乎 1:1 的机械翻译，彻底避免动态类型装箱拆箱开销。

---

### 2.3 Step 3 (`v0.4.0`)：`jian-vm` 内置 Tier-1 Cranelift JIT（对标 Java / .NET 性能梯队）

#### 1) 阶段目标
彻底消除纯解释器的 5～20 倍计算性能短板：在 `jian-vm` 内部集成纯 Rust **`cranelift-jit`** 作为 **Tier-1 即时编译器**，直接消费 Step 2 产出的同一份 `.jbc` 字节码，在毫秒级内将其编译为当前 CPU（x86_64 / ARM64）的原生机器码，使简律在保持**单一跨平台 `.jbc` 分发**的同时，实盘与计算性能稳居 **Java HotSpot / .NET RyuJIT 梯队（原生 Rust 速度的 70%～85%）**。

#### 2) VM 与 JIT 新增特性
- **两级分层执行引擎（Tiered Execution，对标 .NET CLR）**：
  - **Tier-0 解释器**：零额外编译开销，适合极冷路径、一次性初始化脚本、单步调试与反例复现；
  - **Tier-1 内置 Cranelift JIT**：对热函数（或启动时标记 `@jit_eager` / `@hot_path` 的核心策略与风控函数），在内存内直接将 `.jbc` 基本块翻译为 Cranelift IR 并生成原生机器码（典型 200 行模块编译耗时 `1～5ms`）。
- **静态强类型带来的极简 JIT 红利**：
  - 简律没有运行时隐式类变更、无多态动态属性查找、无未声明异常展开，因此**不需要复杂的推测优化（Speculative Optimization）与栈上替换反优化（OSR/Deopt）**，整套 `.jbc -> Cranelift IR` 翻译层紧凑可控、易于审计；
  - `CallEffect` 对单态化的 Rust 宿主能力函数直接生成零虚表直接调用（Direct Call），消除虚函数表跳转损耗；
  - 状态机转移直接编成原生跳转表（Jump Table），冷状态字段读写编成单条基址加固定偏移的机器访存指令。

#### 3) 准入前提
- Step 2 (`v0.3.0`) `.jbc` 字节码规范稳定且 Tier-0 解释器测试全绿。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **Tier-0 vs Tier-1 百万轮差分模糊测试门禁**：随机生成 1,000,000 组覆盖定点溢出边界、嵌套 `match`、有界循环与状态机联动的合法 `.jbc` 程序，分别在 Tier-0 解释器与 Tier-1 Cranelift JIT 上运行，返回值、冷状态内存快照与效应调用序列 **100% 零差异（Zero Divergence）**；
2. **Java / .NET 级性能基准门禁**：在 `quant_core` 定点算术、指标滑动窗口与 HTTP 路由匹配 Criterion 基准中，Tier-1 JIT 吞吐/延迟达到手写 `rustc --release` 的 **`>= 70%`（延迟 `<= 1.5x`）**，且冷状态热路径堆分配次数严格为 `0`；
3. **极速 JIT 编译延迟门禁**：中等规模业务模块（500 行 Jian）从 `.jbc` 加载到 Tier-1 机器码就绪总耗时 `< 10ms`。

#### 5) 架构权衡与避坑指南
- **绝不引入 C++ LLVM 作为运行时 JIT**：在 VM 进程内嵌数百 MB 的 C++ LLVM 库会导致体积臃肿、编译耗时长达数百毫秒且 Windows MSVC 构建极其脆弱。纯 Rust `cranelift-jit` 仅增加几 MB 二进制体积、编译快 10～50 倍、Windows/Linux/ARM64 `cargo build` 开箱即用，完美匹配毫秒级 JIT 与热更需求。

---

### 2.4 Step 4 (`v0.5.0`)：同源在线热更引擎（`hotfix` JIT 安全点热替换 + 隔离轻量 GC）

#### 1) 阶段目标
将“**冷状态底座不热更、业务纯逻辑毫秒级热更**”落地为 `jian-vm` 的一等运行期能力。无论是 7×24 运行的 Web 服务（改 HTTP 接口逻辑不断连）还是量化实盘引擎（改策略信号不丢已蓄满 5 小时的 K 线缓存与持仓状态），都能在 **5 毫秒内** 完成热编译、JIT 生效与无感切换，且异常热更 100% 自动回滚、绝不波及冷层。

#### 2) 运行时与热更机制新增特性
- **热更包构建与安全点原子切换（Safepoint JIT Swap）**：
  - `jian hotfix build` 仅针对 `hotfix module` 产出带冷层 `StateView` ABI 哈希与数字签名的增量 `.jbc` 热更包（`< 5ms`）；
  - 运行中的 `jian-vm` 收到热更指令后，先校验 `StateView` ABI 哈希严格一致（结构不匹配直接拒载，杜绝错位读内存），随后在后台线程用 **Tier-1 Cranelift JIT** 把新 `.jbc` 编成原生机器码（`1～3ms`）；
  - 在事件循环/请求间隙的**安全点（Safepoint）**原子切换函数分发表指针，新请求立即走新原生机器码；旧版 JIT 代码页通过 Epoch/RCU 计数在所有在途调用结束后安全回收；保留上一版快照，支持 **`< 1ms` 一键原子回滚**。
- **与冷状态物理隔离的轻量 GC 沙箱（仅限 `hotfix module`）**：
  - `hotfix module` 允许使用动态字符串、动态列表与 Map 以便高效编写 HTTP 拼装、活动规则与复杂策略判断，但其内存严格限制在 `jian-vm` 的**热更隔离私有堆**，绝不触碰冷状态区：
    1. **默认单次调用 Arena 归零（Epoch Bump-Reset）**：一次 `handle_request()` / `on_tick()` 执行结束，整块临时对象区 `O(1)` 指针复位，零扫描停顿；
    2. **可选有界步进式增量 GC（Budgeted Incremental GC）**：仅对跨帧轻量临时缓存启用，每次事件间隙严格封顶 `<= 100µs` 步进预算，无传统 STW 卡顿；
  - **指令步数油门（Fuel Limit）与异常隔离**：每轮热更函数调用携带可配置 Fuel 上限；一旦超限、越界或产出违规指令，VM 立即中止该次热更调用并按策略自动回滚至上一健康版本。

#### 3) 准入前提
- Step 2–3 的 `jian-vm` 冷状态区、Host Effect 桥接与 Tier-1 Cranelift JIT 稳定运行。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **双场景无感热更门禁**：
   - **Web 场景**：在 5,000 QPS 持续压测下的 HTTP 服务中在线热更 `request handler` 的路由与返回文案，热切换耗时 `< 5ms`、**0 连接断开、0 请求报错**；
   - **量化场景**：在连续运行中的 `ATR` 突破策略中在线热更入场阈值与过滤条件，冷层 20 根 K 线环形缓存与订单状态 **100% 连续无重置**；
2. **故障热更绝对隔离门禁**：向运行中的 `jian-vm` 注入 30 组故意编写的缺陷热更包（死循环耗尽 Fuel、越界访问、非法定价、ABI 哈希不匹配），VM 沙箱与冷层闸门 100% 拦截并自动回滚，主进程 **0 崩溃、冷状态 0 污染**；
3. **冷层尾延迟无干扰门禁**：在每秒 10,000 次热更函数调用下，冷层状态机与风控 P99.9 延迟波动 `< 5%`。

#### 5) 架构权衡与避坑指南
- **坚守“状态布局走灰度重启，纯逻辑走毫秒热更”红线**：不引入 Erlang `code_change` 式的运行期结构体热迁移（极易引发线上数据损毁与版本矩阵爆炸）。只要冷层 `state module` 布局不变，热层 `hotfix module` 可无限次安全热更。

---

### 2.5 Step 5 (`v0.6.0`)：SMT 精化类型、静态契约证明与字节码断言擦除

#### 1) 阶段目标
在前端检查器与 `Jian-MIR` 之间插入**可判定形式化验证引擎（`VIR` + SMT）**，将 `requires`/`ensures`/`invariant` 与算术溢出检查从运行时陷阱升级为编译期数学证明；**凡编译期已证毕的边界检查与断言，直接从 `.jbc` 字节码中零开销擦除**，让 JIT 生成的机器码既更安全又更快。

#### 2) 编译器新增特性
- **验证中间表示（`VIR`）与双层可判定求解器**：
  - 采用 SSA 收集分支路径条件、类型精化谓词、`requires`/`ensures`（支持 `old(expr)` 入参快照）、`invariant` 与有界循环不变量；
  - 90% 常规约束由内置纯 Rust **区间抽象解释器**亚毫秒求解；复杂线性/定点位宽约束交由无量词 `QF_LIA` / `QF_BV` SMT 求解器处理，严格绑定**确定性 `rlimit` 步数预算**（绝不依赖受机器负载影响的墙钟秒数）。
- **调用点静态证明、精确 JSON 反例与字节码擦除**：
  - `UNSAT`（证毕）：放行编译，并在降级为 `Jian-MIR` / `.jbc` 时将对应 `CheckedAdd`/`Assert` 替换为无检查的 `ProvenAdd` 与空操作，消除运行时分支开销；
  - `SAT`（证伪）：编译拦截并报 `E_CONTRACT_UNPROVEN` / `E_ARITH_OVERFLOW_POSSIBLE`，从 SMT 模型提取具体键值对反例写入 JSON 诊断（如 `"counterexample": {"px": "3500.00", "qty": "0"}`）；
  - 外部边界输入强制使用显式窄化构造 `Bps<0..=1000>.try_from(raw)?`。
- **契约驱动属性测试（`jian test --proptest`）**：读取纯函数精化值域与 `requires`，依托 Tier-1 JIT 以极高速度自动运行 10,000 组边界随机测试校验 `ensures`。

#### 3) 准入前提
- Step 1–4 稳定（纯函数效应隔离确保进入 `VIR` 的所有契约 100% 纯净确定）。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. 单函数确定性 `rlimit` 验证耗时 `<= 200ms`，超时显式报 `E_SMT_BUDGET_EXCEEDED`；
2. 用 Jian 完整重写 `rust_quant::quant_risk` 全部 10+ 重事前硬风控，达成 100% 编译期证明通过，生成的 `.jbc` 字节码中运行时契约断言/溢出陷阱指令数为 **`0`**；
3. 对 50 组故意植入边界漏洞的测试集，100% 检出并输出可直接复现违例的 JSON 反例。

#### 5) 架构权衡与避坑指南
- **严防不可判定泥潭**：规范层禁止无界全称/存在量词与任意非线性浮点，固定求解种子与 `rlimit`，彻底杜绝“改一行无关注释导致昨天能编过、今天超时的薛定谔编译”。

---

### 2.6 Step 6 (`v0.7.0`)：高阶 Typestate 完备性证明、守恒律与组合状态机

#### 1) 阶段目标
将 Step 5 的 SMT 证明引擎注入一等公民状态机，彻底消灭 `when` 守卫重叠歧义与未覆盖漏洞（从 `.jbc` 中根除 `NoMatchingGuard`），并证明跨状态资金/仓位守恒与无死锁终态可达，支撑生产级复杂 OMS 与业务工作流引擎。

#### 2) 语言与编译器新增特性
- **`when` 守卫互斥性与完备性静态证明**：
  - 对任意 `(State, Event)` 的多条带守卫转移，SMT 强制证明两两互斥（违者报 `E_SM_OVERLAPPING_GUARD` + 反例，同时禁止同一状态事件混写无守卫与有守卫规则）且并集覆盖全定义域（违者报 `E_SM_INCOMPLETE_GUARDS` + 缺口反例）；
  - 证毕后，`.jbc` 字节码与状态机错误枚举中彻底移除 `NoMatchingGuard` 兜底分支。
- **状态机不变量、守恒律与 `shared` 共享头字段**：
  - 支持全局与单状态 `invariant`（如 `filled_qty + leaves_qty == shared.target_qty`），每次状态迁移构造由 SMT 静态证毕；
  - `shared { ... }` 声明跨状态共享的不可变身份字段，消除样板拷贝同时严守各状态专属字段隔离；
  - 支持转移伴随纯值命令输出 `emit OutboundCmd...`。
- **无死锁终态可达与组合状态机**：
  - 反向图与守卫可满足性检查：每个可达非终态必须存在至少一条 `SAT` 路径通向 `terminal state`（显式标注 `@cyclic_service` 的常驻服务机除外），否则报 `E_SM_DEADLOCK_STATE`；
  - 支持父监督状态机（如 `FlattenSupervisor`、会话状态机）通过类型化事件驱动子订单状态机集合（模块化假设-保证验证，拒绝全局笛卡尔积状态爆炸）。

#### 3) 准入前提
- Step 5 (`v0.6.0`) `VIR` 与 `QF_LIA` SMT 求解器稳定运行。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. 升级后的 `examples/futures_order.jian` 产出的 `.jbc` 错误枚举仅含 `Denied` 与 `TerminalState`，零 `NoMatchingGuard`；
2. 完整建模并静态证明 `rust_quant` 四大真实 OMS 边界：`PendingCancel` 在途成交 + `CancelRejected` 回退、`PendingNew` 乱序回报、日内作废迟到成交窗口守恒，以及 `FlattenSupervisor` 最多 16 次重试收敛至终态。

---

### 2.7 Step 7 (`v0.8.0`)：函数级增量编译器、LSP 与 AI 结构化自修复闭环

#### 1) 阶段目标
将全量批处理编译器升级为 **Query 驱动的函数级增量编译器**，配齐容错语法树、`jian lsp` 与面向 AI 编码代理的 **JSON 补丁与证明孔洞（`??`）协议 v2**，把“AI 写码 → 增量检查/SMT 证明 → 重编 `.jbc` → 自动修复”单轮闭环压缩到 **50 毫秒以内**。

#### 2) 编译器与工具链新增特性
- **函数级按需增量查询图与 BLAKE3 SMT 证明缓存**：
  - 依赖链：`SourceText -> Tokens -> TolerantAST -> ItemSigs -> FnCheck -> FnVirHash -> SmtProofCache -> MirToJbc`；
  - 由于函数签名强制显式声明参数、返回值、`uses [...]` 与契约，修改函数体内部绝不触发调用方重检或重证；未变动函数的 SMT 证明从 `.jian-cache/proofs.db` 零耗时命中。
- **容错解析器与 `jian lsp`**：局部语法缺漏不丢弃整棵顶层 AST，提供实时类型补全、状态机缺口提示与 SMT 反例悬浮窗。
- **AI 结构化自修复协议 v2**：
  - 兼容保留 `v0.1.0` 全 9 项 JSON 字段，新增精确到字节偏移的机器可应用补丁 `suggested_edits`（`TextEdit` 列表）、SMT `counterexample` 字典，以及**类型与证明孔洞 `??`**（返回目标类型、可用能力与剩余待证 SMT 谓词）；
  - 集成 CI 自动门禁检查 `locales/*.messages` 与 `SKILL.md` 语法/诊断码同步，杜绝文档漂移。

#### 3) 准入前提
- Step 1–6 前端语法、字节码与 SMT 证明语义定型。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. 50 模块 / 15,000 行基准工程中修改单函数体，增量检查 + SMT 重验 + `.jbc` 更新 P95 `< 50ms`，未改动函数证明缓存命中率 100%；
2. `RepairBench-200`（200 组覆盖量纲、效应、冷热越界、Typestate、守卫与溢出漏洞的测试集）：AI 代理仅凭 JSON 诊断在 `<= 3` 轮交互内自动修复并证毕通过率 `>= 95%`。

---

### 2.8 Step 8 (`v0.9.0`)：嵌入式 Rust Host SDK (`jian-vm` Crate)、双宿实测与跨热更时间旅行回放

#### 1) 阶段目标
将 `jian-vm` 封装为标准、零拷贝可嵌入任意宿主 Rust 项目的 **`jian-vm` Host SDK Crate**，打通简律与宿主生态（量化引擎 `rust_quant`、Rust Web 服务框架 `axum`/`hyper` 等）的无缝嵌入式共生，并交付支持跨多次在线热更版本的时间旅行回放调试器 `jian replay`。

#### 2) SDK 与运行时新增特性
- **嵌入式 `jian-vm` Host SDK 与零拷贝宿主互操作**：
  - 宿主 Rust 工程只需在 `Cargo.toml` 中引入 `jian-vm`，即可在进程内实例化 VM、注册强类型 Host Effect 实现并加载冷/热 `.jbc` 包；
  - 引入 `extern host` 类型绑定：简律结构体与宿主 Rust `#[repr(C)]` / `bytemuck::Pod` 数据结构共享同一零拷贝内存布局，加载 `.jbc` 时执行严格 ABI 尺寸/对齐/字段偏移哈希校验（杜绝跨界内存错位）；
  - 落地 **`@hot_path(no_alloc, no_panic)`** 静态校验门禁：确保冷层热路径的 `.jbc` 经 Tier-1 JIT 编译后 0 堆分配、0 运行时 panic 陷阱。
- **跨热更版本时间旅行调试器 `jian replay`**：
  - 效应 WAL 在每次安全点热更时自动写入 `hotfix_rev` 与 `.jbc` 内容哈希；
  - `jian replay` 加载历史 WAL 后，可按事件序号任意快进/倒退，精确还原每次在线热更前后任意时刻的冷状态快照、契约裕度与分支轨迹。

#### 3) 准入前提
- Step 3–7 的 Tier-1 JIT、在线热更引擎、SMT 证明与增量编译器全部通过门禁。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **`rust_quant` 嵌入式实测验收**：将 `jian-vm` 嵌入 `d:\UGit\Rust\rust_quant::DeterministicEngine`，加载由 Jian 编写并证毕的冷层风控/OMS `.jbc` 与可热更策略 `.jbc`（`ObiSignal` / `AtrBreakout` / `GlftMarketMaker`），全量回归测试 100% 通过、冷路径 0 次堆分配、Criterion P99 延迟满足实盘生产预算且支持盘中 `< 5ms` 热更策略不断连；
2. **Rust Web 宿主嵌入式验收**：将 `jian-vm` 嵌入真实 `axum`/`hyper` 服务承载业务 `request handler` 热更模块，压测零泄漏；
3. **跨热更回放门禁**：对穿插 3 次在线热更的历史行情与请求 WAL，`jian replay` 100% 位级复现线上全部输出。

---

### 2.9 Step 9 (`v1.0.0`)：规范与 `.jbc` ABI 1.0 冻结、核心验证器自证与 72h 总验收

#### 1) 阶段目标
正式冻结 Jian `1.0.0` 语言规范、JSON 诊断协议、Host Effect ABI 与 `.jbc` 字节码 ABI 1.0，用简律自身完成编译器高危核心验证算法的自证闭环，并通过 72 小时量化 + Web 双场景含在线热更总验收。

#### 2) 交付特性
- **四重 1.0 契约冻结**：EBNF 规范与 `jian fmt` 规则、`Diagnostic JSON Schema 1.0`、`Host Effect ABI 1.0`、`JBC Bytecode Format v1.0`（承诺 `1.x` 周期向后兼容，旧 `.jbc` 可在新版 `jian-vm` 上无缝运行）。
- **核心验证器自证（Core-Verifier Self-Hosting）**：用 Jian 编写并形式化证明编译器最不容出错的纯核心模块（定点十进制精确解析器、区间抽象解释器 `IntervalDomain`、状态机可达性/死锁分析器），作为经过自证的 `.jbc` 部件集成运行，外壳工具链与 VM 引擎继续稳扎在 Rust 之上。
- **合规证明审计包（`jian verify --bundle`）**：一键打包规范化源码哈希、`.jbc` 哈希、`VIR` 验证条件集、SMT `UNSAT` 证明摘要与属性测试报告，支持第三方秒级独立核验。

#### 3) 准入前提
- Step 1–8 全部准出门槛通过，且 `v0.9.x-rc` 经历至少 4 周无语法与 `.jbc` ABI 破坏性变更。

#### 4) 硬性准出验证门槛（Hard Exit Gate）
1. **双场景 72 小时含热更终极验收**：
   - `rust_quant` 72 小时高压力多品种 Tick 重放 + SimNow 实盘演练（期间穿插 **20 次在线热更与回滚**）；
   - 嵌入式 Web 服务 72 小时持续压测（期间穿插 **20 次 `request handler` 热更与回滚**）；
   - 统一达标红线：**0 进程崩溃、0 内存泄漏、0 契约违例、0 热态丢失、100% 账实守恒、P99 延迟达标**；
2. **编译器与 VM 健壮性门禁**：10,000,000 轮随机源码与畸形 `.jbc` 字节码 Fuzzing（`cargo-fuzz`）**0 ICE / 0 VM 内存崩溃**；Windows 与 Linux 构建同一工程产出的 `.jbc` 与证明审计包 SHA-256 哈希 **100% 字节级一致**。

---

## 3. Jian 1.0.0 设计展望（`1.0.0` Design Vision）

### 3.1 技术路线对比：为什么 Rev.3 优于旧三轨方案与 C++ LLVM

| 评估维度 | Rev.3 方案：统一 `.jbc` 字节码 + 纯 Rust VM (解释器 + Cranelift JIT) | 旧方案：Rust 转译冷核 + 独立 Cranelift + 独立热更 VM（三轨并行） | 直接绑定 C++ LLVM IR (`llvm-sys`) |
| :--- | :--- | :--- | :--- |
| **分发与跨平台体验** | **极佳（一份 `.jbc` 跨 Windows/Linux/ARM64，目标机零工具链依赖）** | 割裂（冷核需平台原生重编，热核另发字节码） | 差（捆绑数百 MB C++ LLVM，跨平台构建沉重） |
| **峰值运行性能** | **优（Tier-1 Cranelift JIT 达原生 Rust 的 70%～85%，与 Java/.NET 同级）** | 极高（冷核靠 `rustc -O3`），热核仍走 VM | 极高 |
| **编译与热更延迟** | **极快（`.jbc` 编译 `< 5ms` + JIT `1~5ms` + 安全点热换 `< 1ms`）** | 冷核慢（调 `rustc` 需数秒），热核快 | 慢 |
| **冷/热数据零拷贝共享** | **原生一体（同在 `jian-vm` 内存空间，零跨语言 FFI 摩擦）** | 需维护 Rust 原生冷核与 VM 热核之间的桥接层 | 需手写 ABI 桥接 |
| **长期维护与一致性成本** | **极低（唯一 IR + 唯一字节码格式，仅需对齐 Tier-0/Tier-1）** | 高（同时维护三套代码生成后端与三端语义对齐） | 极高（C++ 版本碎片化与 MSVC 维护泥潭） |

---

### 3.2 `Jian 1.0.0` 双场景程序预览

#### 场景 A：Web 服务 `request handler`（冷状态统计 + 可在线热更路由逻辑）

```jian
// 冷状态底座：由 jian-vm 维护在 0-GC 平坦内存区，热更路由时不丢计数与限流状态
state module web::metrics_state;

pub struct ServiceStats {
    total_requests: Int<0..=9_000_000_000_000>,
    error_count: Int<0..=9_000_000_000_000>,
}

// ------------------------------------------------------------

// 热更模块：改完逻辑 < 5ms 编成 .jbc 并 JIT 热替换，不断连、不丢 ServiceStats
hotfix module web::hello_handler;

reads [ServiceStats];

pub struct HttpRequest {
    method: FixedStr<8>,
    path: FixedStr<128>,
}

pub struct HttpResponse {
    status: Int<100..=599>,
    body: Str, // 热更隔离 Arena 托管，函数返回后 O(1) 归零回收
}

pub fn handle_request(req: HttpRequest, stats: ServiceStats) -> HttpResponse
    uses []
{
    if req.method == "GET"_fstr && req.path == "/hello"_fstr {
        return HttpResponse {
            status: 200,
            body: "Hello from Jian VM (JIT-accelerated, hotfix-ready)!",
        };
    }
    if req.path == "/health"_fstr {
        return HttpResponse {
            status: 200,
            body: "ok",
        };
    }
    return HttpResponse {
        status: 404,
        body: "not found",
    };
}
```

#### 场景 B：嵌入 `rust_quant` 的冷核风控/OMS 与热更量化策略

```jian
state module quant::oms_and_risk;

// 零拷贝绑定宿主 rust_quant 的 #[repr(C)] 基础原语（加载 .jbc 时校验布局哈希）
extern host "quant_core" {
    type InstrumentId = CopyFixed<bytes = 4>;
    type ClientOrderId = CopyFixed<bytes = 8>;
    type VenueOrderId = FixedStr<24>;
    enum Side { Buy, Sell }
}

unit Price = Fixed<scale = 8>;
unit Qty = Fixed<scale = 8>;
unit Notional = Fixed<scale = 8>;

type PosPrice = Price where self > 0.00_px && self <= 10_000_000.00_px;
type OrderQty = Qty where self > 0.00_qty && self <= 100_000.00_qty;
type NonNegQty = Qty where self >= 0.00_qty && self <= 100_000.00_qty;
type CollarBps = Bps<1..=1000>;

// @hot_path(no_alloc, no_panic) 经 SMT 证毕后，.jbc 中擦除全部运行时溢出/断言陷阱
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
        Side.Buy => { return order_px <= ref_px + band; }
        Side.Sell => { return order_px + band >= ref_px; }
    }
}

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
    terminal state Rejected { error_code: Int<1..=65535> }

    event BrokerAck { venue_id: VenueOrderId }
    event ValidatedFill { fill_qty: OrderQty }
    event RequestCancel {}
    event CancelAck {}
    event CancelRejected { reason_code: Int<1..=65535> }
    event BrokerReject { error_code: Int<1..=65535> }

    on PendingNew + BrokerAck -> Accepted {
        venue_id: event.venue_id,
        filled_qty: 0.00_qty,
        leaves_qty: state.leaves_qty,
    }
    on PendingNew + BrokerReject -> Rejected { error_code: event.error_code }
    on PendingNew + CancelAck -> Canceled {
        filled_qty: 0.00_qty,
        canceled_qty: state.leaves_qty,
    }
    deny PendingNew + ValidatedFill;
    deny PendingNew + RequestCancel;
    deny PendingNew + CancelRejected;

    // SMT 证毕三分支互斥且穷尽，.jbc 中彻底无 NoMatchingGuard
    on Accepted + ValidatedFill when event.fill_qty < state.leaves_qty -> Accepted {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
        leaves_qty: state.leaves_qty - event.fill_qty,
    }
    on Accepted + ValidatedFill when event.fill_qty == state.leaves_qty -> Filled {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty + event.fill_qty,
    }
    on Accepted + ValidatedFill when event.fill_qty > state.leaves_qty -> Rejected { error_code: 9901 }
    on Accepted + RequestCancel -> PendingCancel {
        venue_id: state.venue_id,
        filled_qty: state.filled_qty,
        leaves_qty: state.leaves_qty,
    }
    on Accepted + CancelAck -> Canceled {
        filled_qty: state.filled_qty,
        canceled_qty: state.leaves_qty,
    }
    deny Accepted + BrokerAck;
    deny Accepted + CancelRejected;
    deny Accepted + BrokerReject;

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
    }
    on PendingCancel + ValidatedFill when event.fill_qty > state.leaves_qty -> Rejected { error_code: 9901 }
    deny PendingCancel + BrokerAck;
    deny PendingCancel + RequestCancel;
    deny PendingCancel + BrokerReject;
}
```

```jian
// 同源热更策略：仅读冷层 MarketBarView / PositionView，盘中 < 5ms 编 .jbc 并 JIT 热切换
hotfix module quant::atr_signal_hotfix;

reads [MarketBarView, PositionView];

pub fn evaluate_breakout(
    last_px: PosPrice,
    bars: MarketBarView,
    pos: PositionView,
) -> Option<SignalIntent>
    uses []
{
    if !bars.is_warmed_up() { return None; }
    let upper: Price = bars.channel_high() + bars.atr() * 2500_bps;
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

### 3.3 `1.0.0` 编译器与统一 `jian-vm` 全景架构

```mermaid
flowchart TD
    SRC["Jian 源码 (.jian) + SKILL.md + locales/*.messages"] --> FE["容错前端与规范格式化 (Lexer / Parser / jian fmt / jian lsp)"]
    FE --> INC["函数级增量查询引擎 (Salsa-style Query DB)"]
    INC --> CHK["类型 / 定点量纲 / 效应 / Typestate / 冷热分离检查器"]
    CHK --> VIR["验证中间表示 (VIR) + BLAKE3 证明缓存"]
    VIR --> SMT["可判定 SMT 引擎 (区间抽象 + QF_LIA/QF_BV 固定 rlimit)"]
    SMT -->|"SAT (反例 + TextEdit)"| JSON["Machine-First 多语言 JSON 诊断与自修复协议 v1.0"]
    SMT -->|"UNSAT (证毕擦除陷阱)"| MIR["Jian-MIR 确定性中端"]
    MIR --> JBC["唯一跨平台产物: 静态强类型字节码 (.jbc)"]
    JBC --> VM["纯 Rust 虚拟机与宿主 SDK (jian-vm)"]
    subgraph VM_INNER["jian-vm 运行时内部"]
        T0["Tier-0 寄存器解释器 (调试 / 冷路径)"]
        T1["Tier-1 内置 Cranelift JIT (1-5ms 编原生机器码, 1.2-1.5x 原生速度)"]
        COLD["0-GC 冷状态区 (state module 平坦定长内存, 布局锁定)"]
        HOT["隔离热更沙箱 (hotfix module 安全点 JIT 切换 + Arena/定额步进 GC + Fuel)"]
        WAL["效应 WAL 录制与跨热更版本回放 (jian replay)"]
    end
    VM --> VM_INNER
    VM_INNER <-->|"显式 effect 能力表 (Console / Process.spawn / HttpServer / CtpGateway)"| HOST["Rust 宿主生态 (独立 CLI / Web 宿主 / rust_quant)"]
```

---

### 3.4 明确的非目标（Explicit Non-Goals：`Jian 1.0.0` 刻意拒绝成为什么）

1. **绝不替代 Rust 做操作系统底层、硬件驱动或 C++ FFI 胶水**：所有 `unsafe`、裸指针、无锁环形队列、网络协议栈（`tokio`/`hyper`）、子进程系统调用（`Process.spawn`）与柜台 C++ SDK 绑定均由 Rust 宿主兜底，简律专注高可靠业务逻辑、风控红线、状态机与在线热更。
2. **绝不在冷状态底座 (`state module`) 引入 GC 或全局 STW 停顿**：冷状态区永远保持 0 GC、平坦定长内存与布局锁定；轻量 GC（Arena 归零 + `<= 100µs` 步进增量 GC）严格隔离在 `hotfix module` 沙箱内。
3. **绝不同时维护多套分裂的后端产物**：不走“源码转译 Rust + 独立原生 AOT + 独立热更脚本语言”的多轨老路，也不直接绑定沉重的 C++ LLVM；全语言统一为单一 `.jbc` 字节码 + 单一 Rust `jian-vm`（Tier-0 解释器 + Tier-1 内置 Cranelift JIT）。
4. **绝不引入“同义多写法”的语法糖、隐式转换与图灵完备宏**：坚持唯一规范写法，配合 `SKILL.md` 与 `jian fmt` 把 AI 生成搜索空间锁到最窄。
5. **绝不滑向不可判定的交互式学术定理证明器**：形式化证明严格收敛于毫秒级自动可判定区间、线性/位向量算术与有限 Typestate，绝不要求人类手写证明策略脚本。
