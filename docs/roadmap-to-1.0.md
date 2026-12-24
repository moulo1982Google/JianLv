# 简律 (Jian / JianLv) `v0.1.0 -> v1.0.0` 工程演进路线图与 `1.0.0` 架构总纲（Rev.4 · 一核三态与纯 Rust VM/JIT/无栈协程定案版）

> **文档定位**：本文档是 **简律 (`JianLv`, `https://github.com/moulo1982Google/JianLv.git`)** 的唯一架构与演进总纲，旨在保证任何新会话或协作者打开本文件即可完整承接全部架构决断、设计边界与阶段门禁。
>
> **演进靶子（三大真实工程试金石）**：
> 1. **游戏服务端框架 `TiangZ` (`v0.8.2`) + `TiangZ-DBProxy` (`v0.8.1`)**：保留其纯 Rust 网络/邮箱/Native Worker/DBProxy 底座，以纯 Rust `jian-vm`（分层 JIT + 单线程有界无栈协程 + 原生 Model/Hotfix 分离）平替即将停维护的 `deno_core`/V8 + TypeScript 业务层；
> 2. **确定性期货量化引擎 `rust_quant`**：`10^8` 定点算术、零堆分配冷核风控/OMS 与不丢 K 线热态的在线策略热更；
> 3. **通用 Web 服务、桌面单文件 App 与轻量脚本**：一份 `.jbc` + `jian-vm` 内核覆盖单文件可热更桌面 `.exe`、HTTP `request handler` 服务与 `jian run a.jian` 类 Python 极速脚本。

---

## 1. 执行摘要与已定案架构总览

### 1.1 「一核三态」交付模型（统一 `.jbc` 字节码 + 纯 Rust `jian-vm`）

自 Rev.3 起彻底废弃“Rust 转译冷核 + 独立 Cranelift + 独立热更 VM”的三轨后端方案，**Rev.4 正式定案为「唯一跨平台静态强类型字节码 `.jbc` + 唯一纯 Rust 分层虚拟机 `jian-vm`」**，并通过同一内核无缝覆盖三种交付形态：

| 交付形态 | 启动 / 构建方式 | 对标场景 | 核心工程价值 |
| :--- | :--- | :--- | :--- |
| **形态 1：独立单文件 App** | `jian build --exe app.jian -o app.exe`（Rust 运行时底座 + 尾部拼接 `.jbc` + 长度 + 魔数 `"JIAN_EXE_V1"`） | Go 单文件分发 / Tauri / Electron 桌面端 | **5ms 出包、零链接器依赖、Windows 上直接交叉打包 Linux 单文件**；支持**分级热更新**（日常改逻辑/界面脚本只下发几十 KB 签名 `.jbc` 热更包，仅底层 Rust 宿主或冷状态大更时重装 `.exe`） |
| **形态 2：7×24 常驻后台 / 嵌入宿主** | `jian serve` 独立启动，或以 `jian-vm` Crate 零拷贝嵌入 `TiangZ` / `rust_quant` / `axum` | `TiangZ` (Rust+TS) / Java / .NET 游戏服、量化与 Web 服务 | 吃满 **Tier-1 Cranelift JIT** 原生速度（原生 Rust 的 70%～85%）、单线程有界无栈协程与 `< 5ms` 安全点无感热更，彻底摆脱第三方 C++/V8 上游风险 |
| **形态 3：轻量脚本直跑** | `jian run a.jian`（内存编译 `.jbc` 毫秒级直跑） | `python a.py` / 运维脚本 / 数据处理小工具 | 零建工程、零临时文件、不依赖 `rustc`，兼具脚本随手跑的顺手体验与静态类型/量纲/权限护栏 |

### 1.2 六大已锁定核心架构支柱（防跑偏总决断）

1. **冷状态与热逻辑原生分离（`state module` vs `hotfix module`）**：
   - `state module`（冷状态底座）：承载持久内存结构、`state machine`、账本、环形缓存与硬风控，由 `jian-vm` 托管在 **0-GC 平坦定长内存区**，启动后锁定内存布局不热更；
   - `hotfix module`（可热更纯逻辑）：编译器静态禁止声明持久字段、构造器或可变全局状态（`E_HOTFIX_STATEFUL`），仅允许通过只读 `StateView` 投影读取冷状态，且严禁声明高危系统能力（如 `Process` / `Fs`），改完 `< 5ms` 编 `.jbc` → JIT 编译 → 安全点原子切换函数指针，旧版 `< 1ms` 一键回滚。
2. **双模确定性执行 + 单线程有界无栈协程（兼容 `rust_quant` 与 `TiangZ`）**：
   - 纯核心（`state module`、`state machine`、风控、战斗数学、控制面同步 Handler）**100% 禁止 `async`**，零堆分配直跑 Tier-1 JIT；
   - `hotfix` 业务编排允许显式 `async fn` + `await`（承接 `DBProxy`、跨 Scene/Actor RPC、Native Worker v2、`KeyedLock` 四类边界等待），由编译器降级为 **`jian-vm` 托管的有界无栈协程帧池**：精确计入 Rust 内存与并发配额、直接对接 `oneshot + host_wake`、热更排空数学精确判定 `in_flight_coroutines == 0`、`ordered` 控制面邮箱编译期拒接 `async`、跨 `await` 禁止持有冷层裸可变引用，且静态封杀业务 `await sleep`；
   - 多核扩展采用**多 VM 分区模型（Actor / 房间 / 品种分片）**：每分区单线程确定性运行，跨分区只发纯值消息，彻底避开共享可变内存加锁地狱。
3. **语言核心极简铁律（拒绝语法糖膨胀）**：
   - 严禁往核心语法里塞领域魔法注解（**明确拒绝 `@state_timer`、`@http_route`、`@cron` 等写死实现的语法糖**）；
   - 定时器、调度器与网络协议一律归入标准库与普通 `effect` 接口；核心语言仅提供最小通用积木——状态机状态隔离（离态后自动 `deny` 过期事件）、普通代际版本号/令牌字段防幽灵回调、以及可选通用 `on exit` 离场清理钩子，确保用户可自由替换为宿主时间轮、游戏逻辑帧计数器或 Redis 延迟队列。
4. **三层标准库体系（`std::core` / `std::hot` / `std::host`）**：
   - **`std::core`（纯简律编写 · `uses []` · 0 GC · 冷热通用）**：`Option<T>`、`Result<T, E>`、`Array<T, N>`、`Slice<T>`、`FixedStr<N>`、`RingBuf<T, N>`、`Fixed<scale=8>`、`Bps`、显式种子确定性 `Rng`、`Duration`/纯整数日历、字节序/CRC32/BLAKE3/Hex/Base64；
   - **`std::hot`（仅 `hotfix module` 可导 · 隔离 Arena/步进 GC 托管）**：`Str`/`StrBuf`、`List<T>`、`Map<K, V>`、`Set<T>`、`Json`；
   - **`std::host`（标准 `effect` 能力表 · 底层全由 Rust 宿主实现）**：同步能力 `Console`/`Clock`/`Timer`/`Log`/`Process.spawn`（绝不暴露易死锁的裸 POSIX `fork`）与异步外壳能力 `Http`/`Net`/`Fs`/`Sql`/`Kv`；
   - 编译器自动导出 `std` 极简签名索引卡，与 `SKILL.md` 同步供 AI 查表防臆造 API。
5. **大工程模块防火墙（消灭 C++ 头文件与 Rust 级联重编痛点）**：
   - **文件路径即模块名**（无 `.h/.cpp` 分裂，无手动 `mod` 树与 `mod.rs` 双轨）；
   - **三档可见性**（默认模块私有 / `pub(pkg)` 包内可见 / `pub` 对外契约导出）+ **硬禁 `import foo::*` 通配符导入**；
   - **`.jbc` 头部自带导出接口签名与布局哈希**：只要包 B 的 `pub` 接口哈希不变，修改 B 内部实现**下游包零级联重编**；
   - **强制包间无环（DAG）** + **仅允许 `hotfix -> state` 单向依赖** + `Jian.toml` / `Jian.lock` 锁死版本与 `.jbc` SHA-256 哈希。
6. **六层捕虫测试网与生产运维底座（伴随每个 Step 同步落地，绝不后补）**：
   - **L1 UI 正反例快照库 + 覆盖率门禁**（`tests/ui/` 锁死所有报错码与中英文文案 + `cargo-llvm-cov` 盯死每个 opcode 与检查分支）；
   - **L2 Tier-0 vs Tier-1 百万轮差分对拍**（随机合法程序生成器 + 自动缩减最小复现）；
   - **L3 畸形源码与恶意 `.jbc` 模糊测试**（`cargo-fuzz` + 强制字节码校验器，0 崩溃 / 0 越界访存）；
   - **L4 底层内存安全探针**（Miri + ASan/TSan + Counting Allocator 实锤冷状态 0 堆分配）；
   - **L5 混沌热更与长时压测**（持续高 QPS + 周期注入坏热更包/超 Fuel/回滚 + RSS 内存曲线监控）；
   - **L6 独立高强度模型对抗审码** + **生产观测底座**（JIT SourceMap 源码行号回溯、内置热更版本/函数耗时/Arena 水位指标、停服升级冷状态 Schema 版本演进、VS Code DAP 断点调试）。
7. **防 C++ 化膨胀铁律（1.0 核心克制红线）**：
   - **明确收入 1.0 核心的 6 项高杠杆原语**（仅此 6 项，严防特性蔓生）：① `Option<T>`/`Result<T, E>` + `?`；② 面向表达式的 `match`/`if` 直接求值（保留函数末尾显式 `return`）；③ 精确位宽整数 `I8..I64`/`U8..U64`（默认业务别名 `Int = I64`，禁隐式截断）；④ 状态机/句柄/容器的默认 Move 语义（**绝不引入 Rust `'a` 显式生命周期标注**）；⑤ 极简 `trait` 接口组合（**禁 GAT、禁高阶生命周期、禁类继承**）；⑥ 惰性 `Iterator`（适配器/消费者分离 + 未消费 `#[must_use]` 告警，业务链式方法全部留在业务库，不进语言核心）。
   - **新特性准入“三问熔断闸”**：① 能否用库或 `effect` 解决？能就不进核心语法；② 是否会拖复杂单文件前端或破坏单一规范写法？③ 是否会拖慢主线抵达 `1.0.0`（尤其是 Step 1→4 的 `jian-vm` + JIT + 热更闭环）？凡触及膨胀红线，审卷阶段一律直接【驳】，确保简律小而锋利、按期抵达 `1.0.0`。

---

### 1.3 九阶段演进总览（`v0.1.0 -> v1.0.0`）

```mermaid
flowchart LR
    B0["v0.1.0 已落地基线: 前端/Typestate/i18n/SKILL.md/jian lsp + VS Code VSIX"] --> S1["Step 1 (v0.2.0): ADTs / 10^8 定点 / 模块防火墙 / std::core / UI 测试网"]
    S1 --> S2["Step 2 (v0.3.0): Jian-MIR 与 .jbc 校验器 / Rust VM Tier-0 / 无栈协程 / 单文件 exe / Web Hello"]
    S2 --> S3["Step 3 (v0.4.0): VM 内置 Tier-1 Cranelift JIT / SourceMap / 百万轮差分对拍"]
    S3 --> S4["Step 4 (v0.5.0): 在线热更引擎 (JIT 安全点切换 + std::hot Arena/GC + 桌面/Web/策略热更)"]
    S4 --> S5["Step 5 (v0.6.0): VIR + SMT 契约与溢出证明 / .jbc 断言擦除 / Proptest"]
    S5 --> S6["Step 6 (v0.7.0): Typestate 守卫完备互斥证明 / 守恒律与组合状态机"]
    S6 --> S7["Step 7 (v0.8.0): 函数级增量编译器 / 完整 LSP+DAP 断点 / AI JSON 自动修复闭环"]
    S7 --> S8["Step 8 (v0.9.0): 嵌入式 jian-vm SDK / TiangZ 与 rust_quant 双宿实测 / 多核分区与回放"]
    S8 --> S9["Step 9 (v1.0.0): 规范与 .jbc ABI 1.0 冻结 / 核心自证 / 72h 多场景总验收"]
```

### 1.4 里程碑总表（共 9 个 Step）

| 阶段 | 目标版本 | 核心主题 | 关键交付物 | 硬性准出门槛（含对应测试网） |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | `v0.2.0` | 代数类型、定点量纲、模块防火墙与 `std::core` 基座 | `struct`/`enum`/`match`/`Unit`、`Option`/`Result`、`Array<T,N>`/`FixedStr<N>`/`RingBuf<T,N>`、有界 `for`、`10^8` 定点量纲、一等状态机类型、`state module`/`hotfix module` 边界、目录即模块与三档可见性（禁 `*` 导入）、`Jian.toml`/`Jian.lock`、`jian fmt` | `quant_core` 定点与日历向量 100% 一致；静态拦截 `E_HOTFIX_STATEFUL`/`E_HOTFIX_FORBIDDEN_EFFECT` 与包循环依赖；**L1 UI 正反例快照库（>= 60 例）与 `cargo-llvm-cov` 上线**；`jian fmt --check` 100% 幂等 |
| **Step 2** | `v0.3.0` | `Jian-MIR`、`.jbc` 字节码校验器、`jian-vm` Tier-0、无栈协程与单文件 `.exe`（退役 `rustc`） | 静态强类型寄存器 `.jbc` + 强制 **Bytecode Verifier**、纯 Rust `jian-vm`（Tier-0 + 0-GC 冷状态区 + **单线程有界无栈协程池** + `oneshot/host_wake` 桥）、`std::host` 能力表（`Console`/`Clock`/`Timer`/`Process.spawn`/`Http`）、`with` 效应处理器、效应 WAL 录制回放、**`jian run a.jian` 5ms 脚本直跑**、**`jian build --exe` 单文件打包** | 彻底退役外部 `rustc`（编译 `< 5ms`）；跑通 **Web Hello World (`examples/web_hello.jian`)** 与无端口 Mock 单测；实测产出独立 `hello.exe` 并跨平台验证 `.jbc` 位级一致；**L3 畸形源码 & 恶意 `.jbc` Fuzzing 0 崩溃/0 越界** |
| **Step 3** | `v0.4.0` | `jian-vm` 内置 Tier-1 Cranelift JIT 与 SourceMap（Java / .NET 性能梯队） | 在 `jian-vm` 集成纯 Rust `cranelift-jit`，将同一 `.jbc` 在 `1~5ms` 内编译为 x86_64/ARM64 原生机器码；支持同步快路径零分配与无栈协程 JIT 恢复；内嵌 JIT **SourceMap**（异常精准映射 `.jian` 文件与行号） | **L2 Tier-0 vs Tier-1 100 万轮差分模糊测试 0 偏差**；`quant_core`/策略热循环达原生 `rustc --release` 的 `>= 70%`（`<= 1.5x`）；**L4 Miri + 计数分配器实锤冷路径 0 堆分配** |
| **Step 4** | `v0.5.0` | 同源在线热更引擎（`hotfix` JIT 切换 + `std::hot` 隔离 GC + 桌面分级热更新） | `jian hotfix build`（`< 5ms` 出带 ABI 哈希与签名的增量 `.jbc`）、在途协程精确排空 (`in_flight == 0`) + 安全点原子换表 + RCU 回收旧 JIT 页 + `< 1ms` 回滚；`std::hot` 隔离堆（单次调用 `O(1)` Arena 归零 + `<= 100µs` 有界步进 GC + Fuel 限流）；桌面 `.exe` 增量 `.jbc` 热更新协议 | Web `request handler`（5,000 QPS）、桌面单文件 App 与 `ATR` 策略三场景热更耗时 `< 5ms`、不断连、0 丢冷态；**L5 混沌热更压测（30 组坏包注入 + 连续热更回滚）0 崩溃、RSS 稳定无泄漏** |
| **Step 5** | `v0.6.0` | SMT 精化类型、静态契约证明与 `.jbc` 断言擦除 | `VIR`（SSA）+ 内置区间抽象解释 + `QF_LIA`/`QF_BV` 固定 `rlimit` SMT 求解器；调用点 `requires`/`ensures`/`old()`/`invariant` 与算术无溢出证明；**已证明检查直接从 `.jbc` 擦除**；JSON 反例输出；`jian test --proptest` | 单函数确定性验证 `<= 200ms`；全量重写 `quant-risk` 10+ 重事前硬风控，`.jbc` 中运行时契约/溢出陷阱数为 `0`；50 组边界漏洞集 100% 输出精确 JSON 反例 |
| **Step 6** | `v0.7.0` | 高阶 Typestate 完备性证明、守恒律与组合状态机 | `when` 守卫互斥性与完备性 SMT 证明（从 `.jbc` 根除 `NoMatchingGuard`）、跨转移守恒 `invariant`、无死锁终态可达证明、`shared` 共享头字段、`on exit` 通用离场清理钩子、`emit` 纯值命令与组合监督机 | 完整证明 `rust_quant` OMS 生命周期（含 `CancelRejected` 回退、迟到成交、16 次强平收敛）与游戏 `CastBar`/Buff 状态机零幽灵回调、无死锁、零 `NoMatchingGuard` |
| **Step 7** | `v0.8.0` | 函数级增量编译器、全功能 LSP + DAP 断点与 AI 自动修复闭环 | Query 驱动增量编译 + `.jbc` 接口头**零级联重编** + BLAKE3 SMT 证明缓存；容错解析器；升级 `jian lsp`（跨文件跳转/重命名/QuickFix `TextEdit`/SMT 反例悬浮）+ **DAP 断点调试**同步发版 VS Code `.vsix`；证明孔洞 `??` 与 `std`/`SKILL.md` 自动同步门禁 | 50 模块 / 15,000 行工程修改单函数体 P95 `< 50ms`、下游零重编；`RepairBench-200` AI 代理 `<= 3` 轮自动修复证毕率 `>= 95%`；VS Code 实测断点单步查看状态机字段 |
| **Step 8** | `v0.9.0` | 嵌入式 `jian-vm` Rust SDK、`TiangZ` & `rust_quant` 双宿实测、多核分区与观测 | 发布可嵌入宿主 Rust 的 `jian-vm` Crate（`extern host` + `#[repr(C)]` 布局哈希校验、`@hot_path(no_alloc, no_panic)`）；**多 VM 分区模型**与跨分区纯值消息；**线上观测钩子**（热更版本/耗时/Arena 水位/火焰图）；停服冷状态 Schema 版本演进；跨 `hotfix_rev` 时间旅行回放 `jian replay` | **`TiangZ` 无 `deno_core` 业务层原型跑通（`EntryScene` + `DBProxy` 异步登录/存盘 + 帧间排空热更 + `KeyedLock`）**；`rust_quant` 嵌入风控/OMS/策略回归 100% 通过、冷路径 0 堆分配；跨 3 次热更 WAL 100% 位级复现 |
| **Step 9** | `v1.0.0` | 规范与 `.jbc` ABI 1.0 冻结、核心验证器自证与 72h 总验收 | 冻结语法、`Diagnostic JSON Schema 1.0`、`Host Effect ABI 1.0` 与 `JBC Format 1.0`；用简律重写并自证编译器核心纯算法模块；合规审计包 `jian verify --bundle`；多场景 72h 含热更压测总验收 | `TiangZ` 游戏服原型 + `rust_quant` 实盘演练 + Web 服务 72h 持续压测（各穿插 20 次热更与回滚）0 崩溃、0 泄漏、0 热态丢失；1000 万轮 Fuzzing 0 ICE；跨平台 `.jbc` SHA-256 100% 可复现 |

---

## 2. 分阶段工程细则（`v0.1.0 -> v1.0.0`）

### 2.0 当前已落地基线：`v0.1.0` 真实代码库实况

截至本版路线图修订，仓库 `d:\UGit\Rust\jian`（远端 `https://github.com/moulo1982Google/JianLv.git`）已落地并验证通过以下全部基础能力（**Rust 零外部依赖、VS Code 扩展零 `node_modules`、`cargo test` 14/14 与 `clippy -D warnings` 全绿**）：

- **编译器前端与多语言配置表**：手写词法/语法/类型/效应/Typestate 检查器（`src/{lexer,parser,ast,checker,diag,i18n}.rs`）；源码零自然语言报错硬编码，全量诊断词条外置至 `locales/zh.messages` 与 `locales/en.messages`（支持 `--lang zh|en`、`JIAN_LANG`、`--locale-file` 热替换与 100% Key 一致性单测）。
- **已落地基础语义**：6 种基础类型（`Int`/`Bool`/`Str`/`Price`/`Qty`/`Bps<min..=max>`）、强制显式 `uses [...]`（内置 `Console`）、一等 `state machine`（跨状态字段隔离、非终态×全事件穷尽、初态可达告警）、可执行契约 `requires`/`ensures` 与安全 Rust 临时引导后端（`#![forbid(unsafe_code)]`，将于 Step 2 退役）。
- **已提前落地内置 `jian lsp` 与本地 VS Code 插件（V0）**：零依赖 `src/lsp.rs`（标准 stdio JSON-RPC `Content-Length` 帧，支持实时 UTF-16 精准诊断、悬停文档、大纲、跳转定义、`Console.`/自定义 `effect.` 补全）及 `editors/vscode/`（TextMate 高亮、代码片段、右上角一键运行、**`F5` 启动运行与 `launch.json` (`type: "jian"`) 配置生成**、`jian.lang` 热切换与零依赖离线 VSIX 打包脚本 `editors/vscode/scripts/package-vsix.mjs`，实测已产出内置 `jian.exe` 的 `jian-lang-0.1.0.vsix`）。注：当前 `F5` 仅负责运行与输出流展示，真实源码断点与单步调试规划于 Step 7 (`v0.8.0`)。
- **工程防跑偏与规范基建**：仓根 `SKILL.md`、`AGENTS.md`、人性化 `README.md`、本地与 GitHub `JianLv.git` 远端同步，以及全仓简体中文代码注释与 Git 提交规范。

---

### 2.1 Step 1 (`v0.2.0`)：核心代数类型、定点量纲、模块防火墙与 `std::core` 基座

- **类型、表达式与核心原语**：补齐 `Unit`、`struct`、`enum`、`Option<T>`、`Result<T, E>` + `?`、面向表达式的穷尽 `match` / `if` 求值（`E_MATCH_NON_EXHAUSTIVE`，保留函数末尾显式 `return`）、`else if`、通用字段访问、精确位宽整数 `I8..I64 / U8..U64`（`Int` 为 `I64` 别名，禁隐式截断）、定长无堆栈容器 `Array<T, N>` / `Slice<T>` / `FixedStr<N>` / `RingBuf<T, N>`、有界终止循环 `for`（纯内核不提供无界 `while true`）、状态机与句柄的默认 Move 语义（无 `'a` 生命周期标注），以及极简 `trait` 与惰性 `Iterator` 基础协议（适配器/消费者分离 + 未消费 `#[must_use]` 告警）。
- **`10^8` 定点量纲体系**：一等声明 `unit Price = Fixed<scale = 8>;`、`Qty`、`Notional` 与无浮点十进制字面量（`3500.50_px`），统一 `i128` 中间积缩放与溢出检查，修复 `i64::MIN` 边界与 `Bps` 取负，并将精化区间推广至通用整数/定点。
- **状态机一等化与冷/热模块边界**：`state machine` 进入类型命名空间支持值传递与 `step()`；引入 `state module` / `hotfix module` 语法与检查（`E_HOTFIX_STATEFUL`、`E_HOTFIX_FORBIDDEN_EFFECT`），仅允许 `hotfix -> state` 单向只读 `reads [StateView]`。
- **大工程模块防火墙与工具**：文件路径即模块名、三档可见性（私有 / `pub(pkg)` / `pub`）、严禁 `import *`、包间强 DAG 无环、`Jian.toml` / `Jian.lock` 与零配置 `jian fmt`。
- **同步铺设测试网 L1**：建立 `tests/ui/` 正反例快照测试框架（覆盖 >= 60 条诊断与边界用例）并接入 `cargo-llvm-cov` 覆盖率统计。

---

### 2.2 Step 2 (`v0.3.0`)：`Jian-MIR`、`.jbc` 校验器、`jian-vm` Tier-0、无栈协程与单文件 `.exe`

- **统一确定性中端 `Jian-MIR` 与跨平台 `.jbc` 字节码**：固化类型尺寸、字段偏移、定点算术指令、状态机跳转表、能力槽位与**包导出接口签名表（含布局哈希，供下游零级联重编）**；单模块编译 `< 5ms`，正式退役 `v0.1.0` 的外部 `rustc` 转译脚手架。
- **强制字节码校验器（Bytecode Verifier）**：像 JVM 与 Wasmtime 一样，在加载任何 `.jbc`（含网络下发的热更包）前 100% 校验魔数、版本、寄存器类型安全、跳转边界、冷状态偏移与权限表，绝不信任外部字节码。
- **纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0）与三态交付落地**：
  - **0-GC 冷状态区**：平坦定长内存块，启动后锁定布局；
  - **单线程有界无栈协程池**：编译器将显式 `async fn` / `await` 降级为固定尺寸协程帧（仅允许在非冷核编排层使用，严禁在 `state machine`、契约及同步 `ordered` 控制面使用），直接对接 Rust `oneshot + host_wake` 唤醒主循环；
  - **标准 `std::host` 能力桥与 `with` 效应处理器**：提供 `Console`、`Clock`、`Timer`（只发事件不绑闭包）、`Log`、`Process.spawn`（安全拉起进程，严禁裸 `fork`）及 `async effect Http`；正式退役 `E_UNSUPPORTED_MAIN_EFFECT`，内置 `CallEffect` 边界 WAL 录制与回放；
  - **形态 3（极速脚本直跑）**：`jian run a.jian` 内存编译 `.jbc` 直接运行；
  - **形态 1（单文件 `.exe` 打包）**：`jian build --exe` 将 `jian-runtime` 底座与尾部 `[.jbc][len: u64]["JIAN_EXE_V1"]` 拼成独立可执行文件，5ms 出包且支持跨平台交叉打包。
- **双里程碑与测试网 L3**：跑通真实 **Web Hello World (`examples/web_hello.jian`)**（含真实端口响应与 `with` 无端口单测）、产出可独立运行的 `hello.exe`，并上线 `cargo-fuzz` 畸形源码与恶意 `.jbc` 模糊测试（0 崩溃 / 0 越界）。

---

### 2.3 Step 3 (`v0.4.0`)：`jian-vm` 内置 Tier-1 Cranelift JIT 与 SourceMap

- **分层执行引擎（对标 .NET CLR / Wasmtime）**：在 `jian-vm` 内部接入纯 Rust **`cranelift-jit`**（x86_64 + ARM64 开箱即用，零 C++ 依赖），直接把静态强类型 `.jbc` 在 `1~5ms` 内编译为原生机器码，无动态语言推测反优化包袱；宿主 `CallEffect` 编译为直接调用、状态机编译为原生跳转表、无栈协程挂起/恢复直跳 JIT 恢复点。
- **JIT SourceMap 回溯**：每条 JIT 机器码偏移映射回 `.jian` 文件名、行号与函数/状态机上下文，运行时异常或 Fuel 超限输出完整可读调用栈。
- **同步铺设测试网 L2 & L4**：
  - **L2**：随机合法程序生成器跑通 **Tier-0 解释器 vs Tier-1 JIT 100 万轮差分对拍**（0 偏差，异常自动缩减至最小复现）；
  - **L4**：VM 核心通过 Miri / ASan 检查，挂接 Counting Allocator 实锤冷路径堆分配次数 `== 0`，核心基准性能达到原生 `rustc --release` 的 `>= 70%`（`<= 1.5x`）。

---

### 2.4 Step 4 (`v0.5.0`)：同源在线热更引擎（`hotfix` JIT 安全点切换 + `std::hot` 隔离 GC）

- **全链路 `< 5ms` 安全点热更**：`jian hotfix build` 编出带冷状态 ABI 哈希与签名的增量 `.jbc` → 后台预检与 Tier-1 JIT 编译（`1~3ms`）→ 主动暂停新业务入口并精确等待 **`in_flight_coroutines == 0` 且在途定时器/Worker 回调归零** → 安全点原子切换函数分发表指针 → Epoch/RCU 回收旧 JIT 代码页；保留上一健康版本实现 `< 1ms` 一键回滚。
- **`std::hot` 隔离托管堆（仅限 `hotfix module`）**：提供 `Str`/`StrBuf`、`List<T>`、`Map<K, V>`、`Set<T>`、`Json`；默认**单次调用 Arena `O(1)` 归零**，跨帧轻量缓存启用 `<= 100µs` 有界步进式增量 GC，配合指令步数 Fuel 上限彻底隔离坏脚本。
- **桌面 App 分级热更新协议**：针对形态 1 打出的单文件 `.exe`，支持从远端/本地拉取经签名校验的几十 KB `.jbc` 热更包替换逻辑层，大版本变更冷状态/宿主时提示整包升级。
- **三场景验收与测试网 L5**：在 Web 服务（5,000 QPS）、桌面单文件 App 与 `ATR` 量化策略三场景实测热更 `< 5ms` 不断连、0 丢热态；通过混沌热更压测（注入 30 组死循环/越界/ABI 错配坏包自动拦截回滚，RSS 内存曲线无泄漏）。

---

### 2.5 Step 5 (`v0.6.0`)：SMT 精化类型、静态契约证明与 `.jbc` 断言擦除

- **验证中端 `VIR` 与双层可判定求解器**：SSA 收集分支条件、精化谓词、`requires`/`ensures`/`old()`/`invariant` 与有界循环不变量；90% 约束走纯 Rust 区间抽象解释亚毫秒求解，复杂线性/定点位宽约束交由 `QF_LIA`/`QF_BV` SMT 求解器并锁死**确定性 `rlimit` 步数预算**（禁无界量词、禁浮点理论，杜绝薛定谔超时）。
- **已证断言零开销擦除**：`UNSAT` 证毕路径在降级至 `.jbc` 时直接擦除运行时溢出与契约陷阱，进一步加速 JIT；`SAT` 证伪时从模型提取精确键值 `counterexample` 写入 JSON 诊断。
- **契约属性测试**：`jian test --proptest` 借 Tier-1 JIT 自动生成 10,000 组边界向量检验 `ensures`。
- **硬门槛**：`rust_quant::quant_risk` 10+ 重事前硬风控 100% 静态证毕且 `.jbc` 运行时陷阱数为 `0`；50 组边界漏洞集 100% 输出精确反例。

---

### 2.6 Step 6 (`v0.7.0`)：高阶 Typestate 完备性证明、守恒律与组合状态机

- **`when` 守卫互斥与完备证明**：SMT 证明同 `(State, Event)` 守卫两两互斥（`E_SM_OVERLAPPING_GUARD`）且覆盖全定义域（`E_SM_INCOMPLETE_GUARDS`），从 `.jbc` 中彻底移除 `NoMatchingGuard` 兜底分支。
- **守恒律、通用离场钩子与组合机**：支持 `shared` 不可变头字段、全局/单状态 `invariant`、`on exit State` 通用离场清理钩子（配合任意自定义定时器库防幽灵回调）、`emit` 纯值命令、无死锁终态可达证明（`E_SM_DEADLOCK_STATE`）及父子假设-保证组合机。
- **硬门槛**：静态证明 `rust_quant` 四大真实 OMS 边界与游戏 `CastBar`/Buff 状态机零透支、零幽灵回调、无死锁。

---

### 2.7 Step 7 (`v0.8.0`)：函数级增量编译器、完整 LSP + DAP 断点与 AI 自修复闭环

- **函数级增量查询与零级联重编**：构建 Salsa 风格按需查询图 + `.jian-cache/proofs.db`（BLAKE3 SMT 证明缓存）；结合 `.jbc` 头部接口签名表，修改函数体不重检调用方、改包内部实现不重编下游包。
- **编辑器与 AI 闭环全面升级**：
  - 容错解析器改造；
  - 升级既有 `jian lsp` 与 `editors/vscode` `.vsix`：补齐跨文件跳转、重命名、基于精确 `TextEdit` 的一键 QuickFix、SMT 反例悬浮窗，并将 `v0.1.0` 的 `F5` 纯运行启动器平滑升级为**完整 DAP（Debug Adapter Protocol）源码级调试器**（支持源码断点/条件断点、单步步过/步入/跳出、基于 JIT SourceMap 的调用栈回溯、局部变量与冷层 `state machine` 状态字段实时透视、以及挂起中无栈协程帧清单查看）；
  - AI JSON 修复协议 v2：支持 `suggested_edits`、`counterexample` 与证明孔洞 `??`，并接入 CI 门禁自动校验 `locales/*.messages`、`std` 索引卡与 `SKILL.md` 零漂移。
- **硬门槛**：50 模块 / 15,000 行工程单函数改体增量验证 P95 `< 50ms`；`RepairBench-200` 上 AI 代理 `<= 3` 轮修复证毕率 `>= 95%`。

---

### 2.8 Step 8 (`v0.9.0`)：嵌入式 `jian-vm` SDK、`TiangZ` & `rust_quant` 双宿实测、多核分区与观测

- **嵌入式 Rust Host SDK（`jian-vm` Crate）**：支持 `extern host` 与宿主 `#[repr(C)]`/`bytemuck::Pod` 零拷贝内存共享（加载 `.jbc` 时强制校验尺寸/对齐/字段偏移哈希）及 `@hot_path(no_alloc, no_panic)` 静态门禁。
- **多核扩展、线上观测与停服 Schema 演进**：
  - **多 VM 分区运行时**：单宿主按房间/场景/品种开设多隔离 VM 分区，跨分区仅传递纯值消息，吃满多核且零锁竞争；
  - **内置观测与剖析**：原生暴露当前生效 `hotfix_rev`、每函数耗时直方图、Arena/步进 GC 水位、在途协程数与火焰图采样钩子；
  - **停服冷状态 Schema 演进**：为跨版本重启读盘/读库提供冷状态 `struct` 显式版本号与向后兼容反序列化迁移规则；
  - **跨热更时间旅行调试器 `jian replay`**：效应 WAL 附带 `hotfix_rev` 与 `.jbc` 哈希，跨多次热更 100% 位级复现任意时刻状态快照。
- **双宿硬门槛**：
  1. **`TiangZ` 业务层去 `deno_core` 实测**：保留 `TiangZ` 纯 Rust 底座与 `TiangZ-DBProxy`，嵌入 `jian-vm` 跑通 `EntryScene` + `unordered` 邮箱 + `KeyedLock` + `DBProxy` 异步登录存盘 + 帧间 3s 排空热更；
  2. **`rust_quant` 嵌入实测**：加载冷核风控/OMS `.jbc` + 热更策略 `.jbc`，回归 100% 通过、冷路径 0 堆分配、盘中 `< 5ms` 热更不断连。

---

### 2.9 Step 9 (`v1.0.0`)：规范与 `.jbc` ABI 1.0 冻结、核心验证器自证与 72h 总验收

- **四重 1.0 冻结承诺**：EBNF 语法与 `jian fmt`、`Diagnostic JSON Schema 1.0`、`Host Effect ABI 1.0`、`JBC Format 1.0`（`1.x` 向后兼容）。
- **核心验证器自证（Core-Verifier Self-Hosting）**：用简律编写并自证编译器最关键的纯算法组件（定点十进制解析器、区间抽象解释器、状态机可达/死锁图分析器），外围 CLI / VM / JIT 稳扎 Rust。
- **合规证明审计包（`jian verify --bundle`）**：一键打包源码哈希、`.jbc` 哈希、`VIR`、SMT 证明证书摘要与属性测试报告供独立秒级核验。
- **72 小时终极总验收**：`TiangZ` 游戏服原型、`rust_quant` 实盘演练、Web 服务三场景各连续 72 小时高压力压测（各穿插 20 次热更与回滚）0 崩溃、0 泄漏、0 热态丢失、100% 守恒；1,000 万轮 Fuzzing 0 ICE；跨平台 `.jbc` 与审计包 SHA-256 100% 一致。

---

## 3. 1.0.0 全景架构与明确的非目标

### 3.1 `1.0.0` 编译器与 `jian-vm` 全景图

```mermaid
flowchart TD
    SRC["Jian 源码 (.jian) + SKILL.md + std 签名卡 + locales/*.messages"] --> FE["容错前端 / jian fmt / jian lsp + DAP (VS Code VSIX)"]
    FE --> INC["函数级增量查询引擎 + .jbc 接口头零级联重编"]
    INC --> CHK["类型 / 定点量纲 / 效应 / Typestate / 冷热分离 / 无栈协程检查"]
    CHK --> VIR["VIR + BLAKE3 证明缓存 + 可判定 SMT (区间抽象 + QF_LIA/QF_BV)"]
    VIR -->|"SAT (反例 + TextEdit)"| JSON["Machine-First JSON 诊断与 AI 自修复协议 v1.0"]
    VIR -->|"UNSAT (证毕擦除陷阱)"| MIR["Jian-MIR 确定性中端"]
    MIR --> JBC["唯一跨平台静态强类型字节码 (.jbc) + 接口元数据头"]
    JBC --> VER["强制字节码校验器 (Bytecode Verifier)"]
    VER --> VM["纯 Rust 分层虚拟机 (jian-vm)"]
    subgraph VM_BOX["jian-vm 运行时内部"]
        T0["Tier-0 寄存器解释器"]
        T1["Tier-1 内置 Cranelift JIT (1-5ms 编原生码 + SourceMap)"]
        CORO["单线程有界无栈协程池 (oneshot + host_wake)"]
        COLD["0-GC 冷状态区 (state module, 布局锁定)"]
        HOT["隔离热更沙箱 (hotfix module, 安全点 JIT 切换 + Arena/步进 GC + Fuel)"]
        OBS["观测指标 / 火焰图 / 跨热更 WAL 回放"]
    end
    VM --> VM_BOX
    VM_BOX <-->|"std::host 显式 effect 能力表"| MODES["一核三态交付: 单文件可热更 .exe / TiangZ 与 rust_quant 嵌入式后台 / jian run 极速脚本"]
```

### 3.2 明确的非目标（Explicit Non-Goals）

1. **绝不替代 Rust 做操作系统底层、硬件驱动或 C++ FFI 胶水**：所有 `unsafe`、网络协议栈（Tokio/KCP/HTTP）、子进程系统调用（`Process.spawn`）与数据库/柜台驱动均由 Rust 宿主兜底。
2. **绝不在冷状态区 (`state module`) 引入 GC 或运行期结构体热迁移**：冷状态永远 0 GC、平坦布局锁定；结构大改走灰度重启 + Schema 版本演进，纯逻辑变更走 `< 5ms` 热更。
3. **绝不同时维护多套分裂的后端产物**：不走源码转译 Rust + 独立 AOT + 独立脚本 VM 的老路，也不绑定沉重 C++ LLVM；统一为单一 `.jbc` + 单一纯 Rust `jian-vm`（解释器 + Cranelift JIT）。
4. **绝不往核心语言里塞领域语法糖与同义多写法**：明确拒绝 `@state_timer`、`@http_route`、运算符重载、隐式类型转换、类继承、`import *` 通配符与图灵完备过程宏。
5. **绝不滑向不可判定的交互式学术定理证明器**：形式化证明严格收敛于固定 `rlimit` 的毫秒级可自动判定子集。
