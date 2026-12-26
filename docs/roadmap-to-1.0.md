# 简律 (Jian / JianLv) `v0.1.0 -> v1.0.0` 工程演进路线图与 `1.0.0` 架构总纲（Rev.5 · 一核三态、JIT 分层、包防火墙与零过程宏定案版）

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

| 交付形态 | 启动 / 构建方式 | 对标场景 | 核心工程价值与编译触发策略 |
| :--- | :--- | :--- | :--- |
| **形态 1：独立单文件 App** | `jian build --exe app.jian -o app.exe`（默认 `.jbc` 拼尾 + 魔数 `"JIAN_EXE_V1"`，另支持 `--aot` 经 `cranelift-object` 预编冷核原生码） | Go 单文件分发 / 轻量桌面端（1.0+ 外围 `jian-desktop` 壳） | **默认 5ms 出包、零链接器依赖、跨平台交叉打包、目标机零依赖拉取**；`--aot` 零启动 JIT 延迟；支持**分级热更新**（日常改逻辑只下发几十 KB 签名 `.jbc` 热更包） |
| **形态 2：7×24 常驻后台 / 嵌入宿主** | `jian serve` 独立启动，或以 `jian-vm` Crate 零拷贝嵌入 `TiangZ` / `rust_quant` / `axum`（生产默认 `--offline --frozen` 禁隐式联网） | `TiangZ` (Rust+TS) / Java / .NET 游戏服、量化与 Web 服务 | **冷核启动即全量 Tier-1 Cranelift JIT（配磁盘缓存，首帧满速、0 堆分配）**，`hotfix` 走**后台线程异步 JIT + 安全点 `< 1ms` 原子换表**；达原生 Rust 的 70%～85%，彻底摆脱 C++/V8 风险 |
| **形态 3：轻量脚本直跑** | `jian run a.jian`（内存编译 `.jbc`，**Tier-0 0ms 秒启 + 热点按函数懒触发 JIT**） | `python a.py` / 运维脚本 / 数据处理小工具 | `std` 开箱即用，90% 脚本 0 外部依赖 `< 5ms` 跑完；遇大循环自动 0.5ms 懒切 Cranelift JIT 吃满原生速；外部依赖走全局缓存一次浅拉、终生秒开 |

### 1.2 八大已锁定核心架构支柱（防跑偏总决断）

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
5. **大工程模块防火墙与安全包管理器（消灭 C++ / npm / Cargo / `node-gyp` 痛点）**：
   - **文件路径即模块名**（无 `.h/.cpp` 分裂，无手动 `mod` 树与 `mod.rs` 双轨）；
   - **三档可见性**（默认模块私有 / `pub(pkg)` 包内可见 / `pub` 对外契约导出）+ **硬禁 `import *` 通配符导入**；
   - **纯声明式 `Jian.toml` + 强锁 `Jian.lock`（SHA-256 + 效应摘要）**：严禁 `npm postinstall` / `build.rs` 式拉包静默执行代码；原生 `[workspace]`；前期支持 `path` + 浅克隆 `git` + 离线 `vendor/`（不过早搭建中心服），全局 `~/.jian/cache/` 缓存 `.jbc`，生产模式 `--offline --frozen`，最终单文件 `.jbc`/`.exe` 静态合并依赖实现目标机零拉取；
   - **包级能力防火墙（`allow_effects`）与纯简律边界**：三方纯库默认 `effects = []`（纯计算、零 IO/联网），调用受控效应须在消费方 `Jian.toml` 显式放权（越权报 `E_PKG_UNDECLARED_EFFECT`）；`state` 包严禁依赖 `hotfix` / `std::hot` GC 包；包管理器只管 100% 跨平台纯 `.jian`/`.jbc` 包，原生 OS/DB/CTP 绑定归宿主 `Cargo.toml`（杜绝 `node-gyp` / `CGO` 交叉编译地狱）；
   - **菱形依赖分治与零级联重编**：同大版本走 Go 式 **MVS（最小版本选择）** 收敛为一版并支持根 `[override]`；跨大版本私有实现按 `(pkg, major)` 隔离共存、`pub` 接口撞车编译期带版本号与来源包精确报错、含 `state module` 的冷状态包**全仓硬禁双主版本（`E_PKG_DUPLICATE_STATE_MAJOR`）**；配 `jian tree --duplicates` 与可选 `deny_duplicate_majors = true`；`.jbc` 头部自带导出接口签名与布局哈希，包内部修改下游零级联重编；强制包间无环（DAG）与 `hotfix -> state` 单向依赖。
6. **六层捕虫测试网与生产运维底座（伴随每个 Step 同步落地，绝不后补）**：
   - **L1 UI 正反例快照库 + 覆盖率门禁**（`tests/ui/` 锁死所有报错码与中英文文案 + `cargo-llvm-cov` 盯死每个 opcode 与检查分支）；
   - **L2 Tier-0 vs Tier-1 百万轮差分对拍**（随机合法程序生成器 + 自动缩减最小复现）；
   - **L3 畸形源码与恶意 `.jbc` 模糊测试**（`cargo-fuzz` + 强制字节码校验器，0 崩溃 / 0 越界访存）；
   - **L4 底层内存安全探针**（Miri + ASan/TSan + Counting Allocator 实锤冷状态 0 堆分配）；
   - **L5 混沌热更与长时压测**（持续高 QPS + 周期注入坏热更包/超 Fuel/回滚 + RSS 内存曲线监控）；
   - **L6 独立高强度模型对抗审码** + **生产观测底座**（JIT SourceMap 源码行号回溯、内置热更版本/函数耗时/Arena 水位指标、停服升级冷状态 Schema 版本演进、VS Code DAP 断点调试）。
7. **JIT 就绪底盘前置铁律（绝不先写慢玩具 VM 再推翻）**：
   - 自 Step 2 定型 `.jbc` 第一天起，强制锁死四条性能基因：① **无装箱（Unboxed）标量寄存器 + 编译期固定 `repr(C)` 扁平聚合布局**（禁万能装箱 `enum Value`，解释器 / Cranelift JIT / Rust 宿主三方共享同一内存布局）；② **强类型定宽寄存器三地址 `.jbc`**（1:1 直译 Cranelift IR）；③ **统一 `VMContext` 调用约定**（Tier-0 与 Tier-1 函数无缝混调）+ 函数入口/循环回边预留**热计数与安全点**（服务懒 JIT / OSR / Fuel / 热更切表）；④ **`cranelift-jit` 与 `cranelift-object` 共用同一份 `Jian-MIR -> Cranelift IR` 翻译器**，一码通吃懒 JIT、后台热更 JIT 与 `--aot` 预编译。
8. **防 C++ 化膨胀铁律（1.0 核心克制红线 · 零过程宏 · 沙盒代码生成）**：
   - **明确收入 1.0 核心的 6 项高杠杆原语**（仅此 6 项，严防特性蔓生）：① `Option<T>`/`Result<T, E>` + `?`；② 面向表达式的 `match`/`if` 直接求值（保留函数末尾显式 `return`）；③ 精确位宽整数 `I8..I128`/`U8..U64`（默认业务别名 `Int = I64`，禁隐式截断）；④ 状态机/句柄/容器的默认 Move 语义（**绝不引入 Rust `'a` 显式生命周期标注**）；⑤ 极简 `trait` 接口组合（**方法签名强制显式 `uses [...]` 上限子集律、禁 `uses E` 效应多态、禁 GAT、禁高阶生命周期、禁类继承**）；⑥ 惰性 `Iterator`（`Iterator::next` 锁死 `uses []` 纯过滤、带副作用动作留在外层 `for` 循环体 + 未消费 `#[must_use]` 告警，业务链式方法留在业务库）。
   - **宏与 `build.rs` 的零膨胀替代**：严禁 C 文本宏、Rust `macro_rules!`、图灵完备 `proc_macro` 与黑盒 `build.rs`；改用 **编译器原生白名单 `@derive(Eq, Clone, Debug, Bytes, Json)`** + **内建类型安全格式化** + **跑在 `jian-vm` 纯算沙盒的 `const fn`** + **沙盒内建 `embed_bytes`/`embed_str`** + **仅限主工程/Workspace 显式声明 `inputs`/`outputs`/`allow_effects` 的 `[[codegen]]` / `jian gen`**（三方库严禁静默运行构建脚本）。
   - **新特性准入“三问熔断闸”与外围生态划界**：① 能否用外围库或 `effect` 解决？能就不进核心语法；② 是否会拖复杂单文件前端或破坏单一规范写法？③ 是否会拖慢主线抵达 `1.0.0`？凡跨语言协议（`jian-protobuf` + `protoc-gen-jian`，Step 8 前置独立仓）与轻量化桌面 GUI 壳（`jian-desktop` 基于 `tao` + `wry`，1.0+ 远期生态）一律放外围生态，绝不塞进核心语言拖慢 1.0。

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
| **Step 1** | `v0.2.0` | **1A（已完成 `cefd391`）**：代数类型、定点量纲与栈容器；<br>**1B（当前）**：模块防火墙、`Jian.toml`/`Jian.lock`、冷热隔离、一等状态机 Move 与 L1 UI 快照网 | **1A 已落地**：`struct`/`enum`/`match`/`Unit`、`Option`/`Result`+`?`、精确整数、`10^8` 定点、栈容器、有界 `for`、非逃逸 `Slice<T>`、`quant_core` 对拍；<br>**1B 落地**：目录即模块、三档可见性（禁 `*`）、`Jian.toml`/`Jian.lock`（`path`/`git`/`vendor`/MVS/菱形规则/`allow_effects`）、`state module`/`hotfix module` 边界、一等 `state machine` + 默认 Move、L1 `tests/ui/` 快照网 | `quant_core` 向量 100% 一致（1A 已达，83/83 绿灯）；静态拦截 `E_HOTFIX_STATEFUL`/`E_HOTFIX_FORBIDDEN_EFFECT`/`E_PKG_UNDECLARED_EFFECT`/`E_PKG_DUPLICATE_STATE_MAJOR` 与包循环依赖；**L1 `tests/ui/` 正反例快照库（>= 60 例）上线**；1B 落稳后**直进 Step 2 造 VM**（极简 `trait`/惰性 `Iterator` 与 `jian fmt` 挪至 Step 3 贴着 `.jbc` 收口） |
| **Step 2** | `v0.3.0` | `Jian-MIR`、无装箱强类型 `.jbc` 校验器、`jian-vm` Tier-0、Cranelift 冒烟通路、无栈协程与单文件 `.exe`（退役 `rustc`） | 无装箱静态强类型寄存器 `.jbc`（含 `repr(C)` 布局表与接口哈希）+ 强制 **Bytecode Verifier**、纯 Rust `jian-vm`（Tier-0 + 0-GC 冷状态区 + 统一 `VMContext` + 热计数/安全点 + **单线程有界无栈协程池**）、**Cranelift 极简冒烟通路**、`std::host` 能力表、`with` 效应处理器与 WAL 录制回放、全局 `.jbc` 缓存与 `jian tree --duplicates`、**`jian run a.jian` 5ms 脚本直跑**、**`jian build --exe` 单文件打包** | 彻底退役外部 `rustc`（前端 `< 5ms`）；跑通 **Web Hello World (`examples/web_hello.jian`)** 与无端口 Mock 单测；实测产出独立 `hello.exe`；**Cranelift 冒烟基准实锤 `.jbc` 布局与原生性能预期**；**L3 畸形源码 & 恶意 `.jbc` Fuzzing 0 崩溃/0 越界** |
| **Step 3** | `v0.4.0` | `jian-vm` 全量 Tier-1 Cranelift JIT / `--aot` 共用编译、SourceMap、内建 `@derive` / `const fn` / `trait`+`Iterator` 与百万轮对拍 | 全量 `cranelift-jit`（按函数懒 JIT + 后台热更 JIT）与 `cranelift-object`（`--aot` 预编译共用同一翻译器）、JIT **SourceMap** 源码回溯、贴着真实 `.jbc` 落地极简 `trait` + 惰性 `Iterator`（未消费告警）、编译器内建白名单 `@derive(Eq, Clone, Debug, Bytes, Json)`、VM 沙盒 `const fn` 与 `embed_bytes`/`embed_str`、零配置 `jian fmt` | **L2 Tier-0 vs Tier-1 100 万轮差分模糊测试 0 偏差**；`quant_core`/策略热循环达原生 `rustc --release` 的 `>= 70%`（`<= 1.5x`）；**L4 Miri + 计数分配器实锤冷路径 0 堆分配**；`jian fmt --check` 100% 幂等 |
| **Step 4** | `v0.5.0` | 同源在线热更引擎（`hotfix` JIT 切换 + `std::hot` 隔离 GC + 桌面分级热更新） | `jian hotfix build`（`< 5ms` 出带 ABI 哈希与签名的增量 `.jbc`）、在途协程精确排空 (`in_flight == 0`) + 安全点原子换表 + RCU 回收旧 JIT 页 + `< 1ms` 回滚；`std::hot` 隔离堆（单次调用 `O(1)` Arena 归零 + `<= 100µs` 有界步进 GC + Fuel 限流）；桌面 `.exe` 增量 `.jbc` 热更新协议 | Web `request handler`（5,000 QPS）、桌面单文件 App 与 `ATR` 策略三场景热更耗时 `< 5ms`、不断连、0 丢冷态；**L5 混沌热更压测（30 组坏包注入 + 连续热更回滚）0 崩溃、RSS 稳定无泄漏** |
| **Step 5** | `v0.6.0` | SMT 精化类型、静态契约证明与 `.jbc` 断言擦除 | `VIR`（SSA）+ 内置区间抽象解释 + `QF_LIA`/`QF_BV` 固定 `rlimit` SMT 求解器（**原生并行校验 + 函数级 BLAKE3 证明缓存**）；调用点 `requires`/`ensures`/`old()`/`invariant` 与算术无溢出证明；**已证明检查直接从 `.jbc` 擦除**；JSON 反例与**证明擦除率/孔洞统计（`--proof-stats` / `--deny-holes`）**；`jian test --proptest` | 单函数确定性验证 `<= 200ms`；全量重写 `quant-risk` 10+ 重事前硬风控与纯简律二进制编解码/校验样板，`.jbc` 中运行时契约/溢出/越界陷阱数为 `0` 且实测断言擦除后 JIT/AOT 加速收益；50 组边界漏洞集 100% 输出精确 JSON 反例 |
| **Step 6** | `v0.7.0` | 高阶 Typestate 完备性证明、守恒律与组合状态机 | `when` 守卫互斥性与完备性 SMT 证明（从 `.jbc` 根除 `NoMatchingGuard`）、跨转移守恒 `invariant`、无死锁终态可达证明、`shared` 共享头字段、`on exit` 通用离场清理钩子、`emit` 纯值命令与组合监督机 | 完整证明 `rust_quant` OMS 生命周期（含 `CancelRejected` 回退、迟到成交、16 次强平收敛）与游戏 `CastBar`/Buff 状态机零幽灵回调、无死锁、零 `NoMatchingGuard` |
| **Step 7** | `v0.8.0` | 函数级增量编译器、全功能 LSP + DAP 断点与 AI 自动修复闭环 | Query 驱动增量编译 + `.jbc` 接口头**零级联重编** + BLAKE3 SMT 证明缓存；容错解析器；升级 `jian lsp`（跨文件跳转/重命名/QuickFix `TextEdit`/SMT 反例悬浮）+ **DAP 断点调试**同步发版 VS Code `.vsix`；证明孔洞 `??` 与 `std`/`SKILL.md` 自动同步门禁 | 50 模块 / 15,000 行工程修改单函数体 P95 `< 50ms`、下游零重编；`RepairBench-200` AI 代理 `<= 3` 轮自动修复证毕率 `>= 95%`；VS Code 实测断点单步查看状态机字段 |
| **Step 8** | `v0.9.0` | 嵌入式 `jian-vm` Rust SDK、`TiangZ` & `rust_quant` 双宿实测、多核分区、沙盒 `[[codegen]]` 与首个官方生态包 `jian-protobuf` | 发布可嵌入宿主 Rust 的 `jian-vm` Crate（`extern host` + `#[repr(C)]` 布局哈希校验、`@hot_path(no_alloc, no_panic)`）；**多 VM 分区模型**与跨分区纯值消息；**线上观测钩子**；停服冷状态 Schema 版本演进；跨 `hotfix_rev` 回放 `jian replay`；VM 沙盒 `[[codegen]]` / `jian gen`；独立官方生态仓 **`jian-protobuf` + `protoc-gen-jian`**（纯简律 Proto3 零拷贝编解码 + 标准 `protoc` 插件） | **`TiangZ` 无 `deno_core` 业务层原型跑通（`EntryScene` + `jian-protobuf` 协议 + `DBProxy` 异步登录/存盘 + 帧间排空热更 + `KeyedLock`）**；`rust_quant` 嵌入风控/OMS/策略回归 100% 通过、冷路径 0 堆分配；跨 3 次热更 WAL 100% 位级复现 |
| **Step 9** | `v1.0.0` | 规范与 `.jbc` ABI 1.0 冻结、核心验证器自证与 72h 总验收 | 冻结语法、`Diagnostic JSON Schema 1.0`、`Host Effect ABI 1.0` 与 `JBC Format 1.0`；用简律重写并自证编译器核心纯算法模块；合规审计包 `jian verify --bundle`；多场景 72h 含热更压测总验收 | `TiangZ` 游戏服原型 + `rust_quant` 实盘演练 + Web 服务 72h 持续压测（各穿插 20 次热更与回滚）0 崩溃、0 泄漏、0 热态丢失；1000 万轮 Fuzzing 0 ICE；跨平台 `.jbc` SHA-256 100% 可复现 |

---

## 2. 分阶段工程细则（`v0.1.0 -> v1.0.0`）

### 2.0 当前已落地基线：`v0.4.0`（Step 1A–3B 全量封版）真实代码库实况

截至本版路线图修订，仓库 `d:\UGit\Rust\jian`（远端 `https://github.com/moulo1982Google/JianLv.git`）已正式封版 **`v0.4.0`**（含 Step 1A/1B、Step 2A/2B、Step 3A/3B 全部交付，双平台 Rust 1.101 `clippy -D warnings` 零告警、安全审计通过、默认 **444 项** / `--features jit` **448 项**测试全绿、四 Crate 合并行覆盖率全仓 **84.37%** / 核心模块 **85.20%**，所有阶段均通过 `Gemini Carbon (High)` 设计与实现双阶段独立对抗评审签批）：

- **Step 1A/1B（`v0.2.0` ✅）**：精确位宽整数、`10^8` 定点量纲与自定义 `unit`、广义区间精化、ADTs/`Option`/`Result`+`?`、穷尽 `if`/`match`、栈容器、目录即模块防火墙与三档可见性、声明式 `Jian.toml`/`Jian.lock`（MVS/workspace/git/vendor/`allow_effects`）、`state`/`hotfix` 冷热隔离、`StateView<S>`、一等 `state machine` Move 检查器与双语 UI 快照测试网。
- **Step 2A/2B（`v0.3.0` ✅）**：`Jian-MIR` 与跨平台无装箱强类型 `.jbc`、6 阶段强制 Bytecode Verifier、纯 Rust 零依赖 `#![forbid(unsafe_code)]` 的 `jian-vm` Tier-0 虚拟机、有界无栈协程池、词法 `with` 效应处理器与 WAL 录制回放、虚拟标准库 `std::host`、单文件可执行体 `jian build --exe`（`JIAN_EXE_V1`）、全局缓存与 Cranelift 冒烟通路。
- **Step 3A/3B（`v0.4.0` ✅）**：138 指令 `.jbc` v0.3 全量 Cranelift `0.138` Tier-1 JIT（懒编译 `Tiered` / 急切 `JitEager` / 后台异步 `BgCompileHandle` / 协程分段 JIT）、共用翻译器 `--aot`（`JIAN_AOT_V1` / `JIAN_EAO_V1` + 纯安全跨平台 COFF/ELF 白名单审计与 W^X 加载器）、硬件精确 `JitSourceMap`、L2 百万轮 Tier-0/Tier-1 差分对拍与 L4 零堆分配验证；以及极简 `trait`/`impl` 与受限泛型单态化、双层零堆惰性 `Iterator`、编译器内建 `@derive(Eq, Clone, Debug, Bytes, Json)`、`format(...)`、Tier-0 沙盒 `const fn`、`embed_bytes`/`embed_str`、零配置幂等格式化器 `jian fmt`，以及 `SKILL.md` 跨 AI 实战反馈协议。

---

### 2.1 Step 1B (`v0.2.0` ✅ 已完成)：模块防火墙、`Jian.toml` / `Jian.lock`、冷热边界、一等状态机 Move 与 L1 UI 快照网

> **路线乙提速定案**：Step 1A（核心类型/定点/匹配/栈容器）已于 `cefd391` 收官；Step 1B 聚焦 **Step 2 (`Jian-MIR` / `.jbc` / `jian-vm`) 强依赖的四项工程骨架**，完成后即刻直扑 Step 2 造 VM。极简 `trait`、惰性 `Iterator` 与零配置 `jian fmt` 调整至 Step 3 贴着真实 `.jbc` 落地。

- **多文件模块防火墙与包管理器骨头（`Jian.toml` / `Jian.lock`）**：文件路径即模块名、三档可见性（私有 / `pub(pkg)` / `pub`）、严禁 `import *`、包间强 DAG 无环校验；纯声明式 `Jian.toml` / `Jian.lock`（`[workspace]`、`path` 本地依赖、`git` 浅克隆依赖、离线 `vendor/`、生产 `--offline --frozen`）；包级能力防火墙 `allow_effects`（三方库默认纯算 `[]`，越权报 `E_PKG_UNDECLARED_EFFECT`）；菱形依赖 MVS 同主版本收敛 + `[override]` + 跨主版本私有隔离/`pub` 撞车版本化诊断 + 冷状态包硬禁双主版本（`E_PKG_DUPLICATE_STATE_MAJOR`）+ `jian tree --duplicates` / `deny_duplicate_majors`。
- **冷/热模块边界（`state module` vs `hotfix module`）**：静态拦截 `E_HOTFIX_STATEFUL` 与 `E_HOTFIX_FORBIDDEN_EFFECT`；强制 `hotfix -> state` 单向只读 `reads [StateView]`；静态拦截 `state` 包依赖 `hotfix` 包。
- **一等 `state machine` 类型与默认 Move 语义**：`state machine` 进入类型命名空间，支持值传递、存入 `state module` 字段与显式 `step()`；句柄/状态机/大容器默认 Move 语义（零 `'a` 生命周期标注），编译期追踪 use-after-move（`E_USE_AFTER_MOVE`）。
- **同步铺设测试网 L1**：建立 `tests/ui/` 正反例快照测试框架（覆盖 >= 60 条 Step 1A + 1B 中英文诊断与边界用例）并接入覆盖率门禁。

---

### 2.2 Step 2 (`v0.3.0` ✅ 已完成)：`Jian-MIR`、无装箱 `.jbc` 校验器、`jian-vm` Tier-0、Cranelift 冒烟通路、无栈协程与单文件 `.exe`

- **JIT 就绪确定性中端 `Jian-MIR` 与跨平台 `.jbc` 字节码**：从第一天起锁死**无装箱标量寄存器 + 编译期固定 `repr(C)` 扁平聚合布局 + 强类型定宽三地址指令 + 统一 `VMContext` 调用约定 + 热计数/安全点槽位**，并嵌入包导出接口签名哈希与**冷态 `state` 布局指纹（Schema Hash）**——热更加载器硬拒任何变更冷态数据结构的增量包（动结构必须走停机/滚动重启，绝不做在线结构热迁移）；单模块前端 `< 5ms`，正式退役外部 `rustc` 转译脚手架。
- **强制字节码校验器（Bytecode Verifier）**：加载任何 `.jbc`（含网络下发的热更包）前 100% 校验魔数、版本、寄存器类型安全、跳转边界、冷状态偏移与权限表。
- **纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0）+ Cranelift 极简冒烟通路 + 三态交付**：
  - **0-GC 冷状态区** + **单线程有界无栈协程池**（对接 `oneshot + host_wake`）+ **`std::host` 能力表**（`Console`/`Clock`/`Timer`/`Log`/`Process.spawn`/`Http`）+ **`with` 效应处理器与 WAL 录制回放**；
  - **Cranelift 极简冒烟通路**：在 Step 2 末直接拉通核心整数/定点/循环子集从 `.jbc` 到 `cranelift-jit` 原生码执行与基准对拍，当场实锤无装箱架构性能不返工；
  - **三态落地与全局缓存**：`jian run a.jian` 5ms 直跑（Tier-0 秒启）+ `jian build --exe` 5ms 单文件静态合并零依赖分发 + `~/.jian/cache/` 全局 `.jbc` 缓存。
- **双里程碑、性能靶心与测试网 L3**：跑通真实 **Web Hello World (`examples/web_hello.jian`)**（含 `with` 无端口 Mock 单测）、产出独立 `hello.exe`；建立基准测试擂台将 **PUC-Lua 5.4 与 LuaJIT** 列为首要正面靶心（Tier-0 强类型寄存器 VM 先压标准 Lua，Tier-1 Cranelift 方法 JIT 在游戏服真实业务负载下以零 trace 退化、零 GC 抖动正面超越 LuaJIT）；并上线 `cargo-fuzz` 畸形源码与恶意 `.jbc` 模糊测试（0 崩溃 / 0 越界）。

---

### 2.3 Step 3 (`v0.4.0` ✅ 已完成)：`jian-vm` 全量 Tier-1 Cranelift JIT / `--aot` 共用编译、SourceMap、内建 `@derive` / `const fn` / `trait`+`Iterator` 与百万轮对拍

- **全量分层 JIT + `--aot` 共用翻译器（对标 .NET CLR / Wasmtime）**：`cranelift-jit`（支持 `jian run` **按函数懒 JIT** 与后台热更 JIT）与 `cranelift-object`（支持 `jian build --exe --aot` 与冷核预编译缓存）**100% 共用同一份 `Jian-MIR -> Cranelift IR` 翻译器**；支持无栈协程 JIT 恢复与 **JIT SourceMap** 精准行号回溯。
- **贴近 `.jbc` 的语言收口与零过程宏替代**：落地极简 `trait`（方法签名强制 `uses [...]` 上限子集律、禁 `uses E` 效应多态）+ 惰性 `Iterator`（`next` 锁死 `uses []`、含未消费 `#[must_use]` 告警）、编译器原生白名单 `@derive(Eq, Clone, Debug, Bytes, Json)`、跑在 `jian-vm` 纯算沙盒的 `const fn`、沙盒内建 `embed_bytes`/`embed_str`、以及零配置 `jian fmt`（`--check` 100% 幂等）。
- **同步铺设测试网 L2 & L4**：
  - **L2**：随机合法程序生成器跑通 **Tier-0 解释器 vs Tier-1 JIT 100 万轮差分对拍**（0 偏差，异常自动缩减至最小复现）；
  - **L4**：VM 核心通过 Miri / ASan 检查，挂接 Counting Allocator 实锤冷路径堆分配次数 `== 0`，核心基准性能达到原生 `rustc --release` 的 `>= 70%`（`<= 1.5x`）。

---

### 2.4 Step 4 (`v0.5.0`)：同源在线热更引擎（`hotfix` JIT 安全点切换 + `std::hot` 隔离 GC）

- **全链路 `< 5ms` 安全点热更**：`jian hotfix build` 编出带冷状态 ABI 哈希与签名的增量 `.jbc` → 后台预检与 Tier-1 JIT 编译（`1~3ms`）→ 主动暂停新业务入口并精确等待 **`in_flight_coroutines == 0` 且在途定时器/Worker 回调归零** → 安全点原子切换函数分发表指针 → Epoch/RCU 回收旧 JIT 代码页；保留上一健康版本实现 `< 1ms` 一键回滚。
- **`std::hot` 隔离托管堆（仅限 `hotfix module`）**：提供 `Str`/`StrBuf`、`List<T>`、`Map<K, V>`、`Set<T>`、`Json`；默认**单次调用 Arena `O(1)` 归零**，跨帧轻量缓存启用 `<= 100µs` 有界步进式增量 GC，配合指令步数 Fuel 上限彻底隔离坏脚本。
- **桌面 App 分级热更新协议**：针对形态 1 打出的单文件 `.exe`，支持从远端/本地拉取经签名校验的几十 KB `.jbc` 热更包替换逻辑层，大版本变更冷状态/宿主时提示整包升级。
- **三场景验收与测试网 L5**：在 Web 服务（5,000 QPS）、桌面单文件 App 与 `ATR` 量化策略三场景实测热更 `< 5ms` 不断连、0 丢热态；通过混沌热更压测（注入 30 组死循环/越界/ABI 错配坏包自动拦截回滚，RSS 内存曲线无泄漏）。
- **第一波轻量实战倒逼（Step 4 落稳后立即开展）**：基于 `std::hot`（`List`/`Map`/`Set`/`Json`）+ `std::host::Http`/`Fs` + `embed_bytes` + 桌面 `.jbc` 分级热更，以“单文件本地服务 `.exe` + 浏览器 `--app` 无地址栏窗口（零 Tauri / 零 Node 依赖）”形态先行试水重写内部工具域逻辑后端（如地图/配置编辑器）与轻量 Web/KV 原型，趁早检验 `std::hot` 与热更工程手感。

---

### 2.5 Step 5 (`v0.6.0`)：SMT 精化类型、静态契约证明与 `.jbc` 断言擦除

- **验证中端 `VIR`、双层可判定求解器与并行证明缓存**：SSA 收集分支条件、精化谓词、`requires`/`ensures`/`old()`/`invariant` 与有界循环不变量；90% 约束走纯 Rust 区间抽象解释亚毫秒求解，复杂线性/定点位宽约束交由 `QF_LIA`/`QF_BV` SMT 求解器并锁死**确定性 `rlimit` 步数预算**（禁无界量词、禁浮点理论，杜绝薛定谔超时）；自 Step 5 起即原生内置**按函数并行校验与内容寻址证明缓存**（`.jian-cache/proofs.db`，键覆盖规范化 `VIR`、被调契约签名、求解器版本与 `rlimit`），避免大工程反复重证。
- **已证断言零开销擦除与机器可读证明审计指标**：`UNSAT` 证毕路径在降级至 `.jbc` 时直接擦除运行时溢出、越界与契约陷阱，进一步释放 Tier-1 JIT/AOT 性能；`SAT` 证伪时从模型提取精确键值 `counterexample` 写入 JSON 诊断；同时输出机器可读的**证明覆盖审计统计**（`jian verify --proof-stats`：总检查数 / 已静态擦除数 / 剩余运行时守卫数 / 未证孔洞数，生产发版提供 `--deny-holes` 零容忍闸门）。
- **契约属性测试**：`jian test --proptest` 借 Tier-1 JIT 自动生成 10,000 组边界向量检验 `ensures`。
- **硬门槛**：`rust_quant::quant_risk` 10+ 重事前硬风控与一份纯简律二进制编解码/协议帧解析基准（`Slice<U8>` 密集越界与整数热循环）100% 静态证毕、`.jbc` 运行时陷阱数为 `0`，并产出断言擦除前后的 Tier-1 JIT / AOT 对比基准；50 组边界漏洞集 100% 输出精确反例。

---

### 2.6 Step 6 (`v0.7.0`)：高阶 Typestate 完备性证明、守恒律与组合状态机

- **`when` 守卫互斥与完备证明**：SMT 证明同 `(State, Event)` 守卫两两互斥（`E_SM_OVERLAPPING_GUARD`）且覆盖全定义域（`E_SM_INCOMPLETE_GUARDS`），从 `.jbc` 中彻底移除 `NoMatchingGuard` 兜底分支。
- **守恒律、通用离场钩子与组合机**：支持 `shared` 不可变头字段、全局/单状态 `invariant`、`on exit State` 通用离场清理钩子（配合任意自定义定时器库防幽灵回调）、`emit` 纯值命令、无死锁终态可达证明（`E_SM_DEADLOCK_STATE`）及父子假设-保证组合机。
- **硬门槛**：静态证明 `rust_quant` 四大真实 OMS 边界与游戏 `CastBar`/Buff 状态机零透支、零幽灵回调、无死锁。

---

### 2.7 Step 7 (`v0.8.0`)：函数级增量编译器、完整 LSP + DAP 断点与 AI 自修复闭环

- **函数级增量查询与零级联重编**：构建 Salsa 风格按需查询图，复用 Step 5 的 `.jian-cache/proofs.db` 函数级证明缓存并结合 `.jbc` 头部接口签名表，实现修改函数体不重检调用方、改包内部实现不重编下游包。
- **编辑器与 AI 闭环全面升级**：
  - 容错解析器改造；
  - 升级既有 `jian lsp` 与 `editors/vscode` `.vsix`：补齐跨文件跳转、重命名、基于精确 `TextEdit` 的一键 QuickFix、SMT 反例悬浮窗，并将 `v0.1.0` 的 `F5` 纯运行启动器平滑升级为**完整 DAP（Debug Adapter Protocol）源码级调试器**（支持源码断点/条件断点、单步步过/步入/跳出、基于 JIT SourceMap 的调用栈回溯、局部变量与冷层 `state machine` 状态字段实时透视、以及挂起中无栈协程帧清单查看）；
  - AI JSON 修复协议 v2：支持 `suggested_edits`、`counterexample` 与显式开发期证明孔洞 `??`（配合 Step 5 `--deny-holes` 确保生产零孔洞），持续演进仓根 `SKILL.md` 双向实战摩擦反馈协议并接入 CI 门禁自动校验 `locales/*.messages`、`std` 索引卡与 `SKILL.md` 零漂移。
- **硬门槛**：50 模块 / 15,000 行工程单函数改体增量验证 P95 `< 50ms`；`RepairBench-200` 上 AI 代理 `<= 3` 轮修复证毕率 `>= 95%`。

---

### 2.8 Step 8 (`v0.9.0`)：嵌入式 `jian-vm` SDK、`TiangZ` & `rust_quant` 双宿实测、多核分区与观测

- **嵌入式 Rust Host SDK（`jian-vm` Crate）**：支持 `extern host` 与宿主 `#[repr(C)]`/`bytemuck::Pod` 零拷贝内存共享（加载 `.jbc` 时强制校验尺寸/对齐/字段偏移哈希）及 `@hot_path(no_alloc, no_panic)` 静态门禁。
- **多核扩展、线上观测与停服 Schema 演进**：
  - **多 VM 分区运行时**：单宿主按房间/场景/品种开设多隔离 VM 分区，跨分区仅传递纯值消息，吃满多核且零锁竞争；
  - **内置观测与剖析**：原生暴露当前生效 `hotfix_rev`、每函数耗时直方图、Arena/步进 GC 水位、在途协程数与火焰图采样钩子；
  - **停服冷状态 Schema 演进**：为跨版本重启读盘/读库提供冷状态 `struct` 显式版本号与向后兼容反序列化迁移规则；
  - **跨热更时间旅行调试器 `jian replay`**：效应 WAL 附带 `hotfix_rev` 与 `.jbc` 哈希，跨多次热更 100% 位级复现任意时刻状态快照。
- **双宿硬门槛与官方外围生态包（不染核心语法）**：
  1. **沙盒代码生成 `[[codegen]]` / `jian gen`**：仅限当前主工程/Workspace 显式声明 `script`/`inputs`/`outputs`/`allow_effects`（跑在 `jian-vm` 沙盒、自动追踪 `inputs` 哈希、三方库严禁静默运行）；
  2. **首个官方独立生态包 `jian-protobuf` + `protoc-gen-jian`**：独立仓库、标准 `protoc` 外部插件机制（不入 Google 主仓、不染核心语言），纯简律 `Slice<U8>` 零拷贝 Proto3 编解码（对外跨语言协议走 Protobuf，对内热路径走 `#[repr(C)]` 零拷贝，内部 WAL 走 `@derive(Bytes)`）；
  3. **外围便携嵌入底座（零侵入核心，按需外挂）**：
     - **`crates/jian-wasm`（`wasm32` 纯解释器便携包 + 网页在线 Playground）**：直接将零依赖 `#![forbid(unsafe_code)]` 的 `jian-vm` Tier-0（及可选 `jian-core`）编译至 `wasm32-unknown-unknown`，支撑新手教程零后端交互沙盒、浏览器工具校验与 Web/小游戏同源 `.jbc` 逻辑执行（绝不另起分裂的 `MIR -> .wasm` 编译后端）；
     - **`crates/jian-ffi`（薄层 C ABI 静态库 `jian_vm.h` + `.lib/.a`）**：为跨语言/跨引擎嵌入定型最小稳定 C ABI（创建 VM、加载并校验 `.jbc`、注册宿主 `effect` 回调、冷态零拷贝读写与 `< 5ms` 安全点热更），同时为 **Unreal Engine C++ 插件（`jian-ue`）** 与 **Unity C# 插件（`jian-unity`）** 打好无痛接入底座；
  4. **`TiangZ` 业务层去 `deno_core` 实测**：保留 `TiangZ` 纯 Rust 底座与 `TiangZ-DBProxy`，嵌入 `jian-vm` 与 `jian-protobuf` 跑通 `EntryScene` + `unordered` 邮箱 + `KeyedLock` + `DBProxy` 异步登录存盘 + 帧间 3s 排空热更；
  5. **`rust_quant` 嵌入实测**：加载冷核风控/OMS `.jbc` + 热更策略 `.jbc`，回归 100% 通过、冷路径 0 堆分配、盘中 `< 5ms` 热更不断连；
  6. **`1.0` 冻前实战倒逼练兵场（切 `v1.0.0` 前暂停冻结、重型应用检验）**：利用 `v0.9.0` 集中构建 Web 框架、内存 KV、反向代理、`TiangZ` 简律复刻 0.1、Rust/Go/LuaJIT 基准擂台与系统新手教程，依 `SKILL.md` 实战摩擦协议把暴露的 `bug`/`dx`/`stdlib`/`lang` 痛点彻底闭环后再切 `v1.0.0`。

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
4. **绝不往核心语言里塞领域语法糖、C/Rust 宏、黑盒构建脚本与同义多写法**：明确拒绝 `@state_timer`、`@http_route`、运算符重载、隐式类型转换、类继承、`import *` 通配符、C 文本宏、Rust `macro_rules!`/图灵完备过程宏与三方依赖静默 `build.rs`/`postinstall`。
5. **绝不滑向不可判定的交互式学术定理证明器或绑死单一指令集的机器码证明体系**：形式化证明严格收敛于固定 `rlimit` 的毫秒级可自动判定 SMT 子集（配合 `.jbc` 6 阶段 Verifier、百万轮 Tier-0/Tier-1/AOT 差分对拍与 Step 9 核心验证器自证），明确拒绝要求 AI 手写交互式立方/依赖类型证明或将语言绑定至单一 x86-64 Linux 处理器形式模型，守住跨平台、低心智成本、毫秒热更与真实业务可生产底线。
6. **绝不在 `v1.0.0` 前自研跨平台桌面 GUI 框架，也绝不为 3D 渲染/骨骼蒙皮妥协引入裸浮点**：轻量化替代 Electron/Tauri 的桌面壳归为外围生态 `jian-desktop`（`tao + wry` 薄壳），游戏客户端 3D 渲染、物理、骨骼动画与浮点插值留在引擎原生（UE C++/蓝图、Unity C#/HybridCLR、浏览器 Canvas/Rust-WASM），零行代码进语言核心、零妥协破坏零裸浮点确定性根基。

### 3.3 外围宿主生态与跨引擎逻辑核演进表（零侵入核心语法）

> 定位原则：**一核通吃逻辑层，表现与渲染归宿主**。以下生态组件全部以独立外围 Crate/仓库交付，不增加 `jian-vm` / `jian-core` 任何第三方依赖，也不拖慢 `v1.0.0` 主线冻结。

| 外围生态项目 | 切入时机 | 底层机制 | 适用场景与清晰边界 |
| :--- | :--- | :--- | :--- |
| **`jian-protobuf` + `protoc-gen-jian`** | **Step 8（`v0.9.0`）** | 标准 `protoc` 插件 + 纯简律 `Slice<U8>` 零拷贝 Proto3 | 跨语言网络协议（`TiangZ` 客户端/服务端/DBProxy 通信） |
| **`jian-wasm` + 在线 Playground** | **Step 8（`v0.9.0`）** | `jian-vm`（Tier-0）+ `jian-core` 直编 `wasm32` + 薄层 `wasm-bindgen` | 官网新手教程零后端沙盒、浏览器工具校验、Web/小游戏同源 `.jbc` 数值与战斗计算（不替代前端 Canvas/浮点动画数学） |
| **`jian-ffi`（C ABI 静态库）** | **Step 8（`v0.9.0`）定型 ABI，1.0 冻结** | 零依赖 `jian-vm` 导出最小 `extern "C"` 头文件 `jian_vm.h` + `.lib/.a` | 跨语言嵌入底座（C/C++/C#/Swift/Kotlin 统一接入，iOS 默认关 JIT 跑 Tier-0 解释器合法过审） |
| **`jian-desktop`（轻量桌面薄壳）** | **Step 8 后 / `v1.0+`** | Rust 成熟 `tao`（原生窗口）+ `wry`（系统 WebView）约 300 行薄壳 + `jian-vm` | 替代重型 Tauri/Electron 构建链，向简律暴露 `effect Window/WebView/FileDialog`，服务内部桌面工具（如 `MapCreator`）与 5ms `.jbc` 分级热更新 |
| **`jian-ue`（Unreal Engine 逻辑核热更插件）** | **`v1.0+`（依赖 `jian-ffi` 冻结）** | UE C++ 插件直链 `jian-ffi` 静态库 + 定点 `Fixed <-> float` 边界桥接 | **直击 UE 原生 C++ 缺客户端代码热更的痛点**：将战斗结算、技能/BUFF 状态机、数值公式、活动规则与服务端 `TiangZ` 共用同一份 `.jbc` 并 5ms 热更；Actor/物理/动画蓝图/粒子留给 UE 原生 C++ 与蓝图 |
| **`jian-unity`（Unity 同源逻辑核插件）** | **`v1.0+`（按需）** | Unity C# P/Invoke 调 `jian-ffi` 静态库（iOS 走纯 Tier-0） | 仅面向**服务端同为简律**的项目实现前后端 `.jbc` 逐位一致零重写复用；**不与 HybridCLR 竞争** Unity 客户端 UI 与 3D 表现层脚本 |
