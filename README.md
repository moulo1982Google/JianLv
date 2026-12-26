# 简律 (Jian / JianLv)

[![verify](https://github.com/moulo1982Google/JianLv/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/moulo1982Google/JianLv/actions/workflows/ci.yml)
[![security](https://github.com/moulo1982Google/JianLv/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/moulo1982Google/JianLv/actions/workflows/security.yml)
[![codecov](https://codecov.io/gh/moulo1982Google/JianLv/branch/main/graph/badge.svg)](https://codecov.io/gh/moulo1982Google/JianLv)
[![tag](https://img.shields.io/github/v/tag/moulo1982Google/JianLv?label=tag&sort=semver)](https://github.com/moulo1982Google/JianLv/tags)
[![license](https://img.shields.io/github/license/moulo1982Google/JianLv?label=license)](LICENSE)

一门从第一天起就奔着**「人类架构师定规矩、AI 写业务代码、纯 Rust 虚拟机兜底运行」**造出来的编程语言。

不画玄乎大饼，不堆学术黑话，先把来龙去脉和家底说清楚。

---

## 为什么做这门语言？

这个项目不是拍脑袋写来玩的，它长在两个真实工程的痛点上：

1. **游戏服务端框架 [TiangZ](https://github.com/moulo1982Google/TiangZ)（`v0.8.1`）的现实困境**：
   `TiangZ` 的底层网络、邮箱调度、多进程通信和持久化服务 [TiangZ-DBProxy](https://github.com/moulo1982Google/TiangZ-DBProxy) 已经全用纯 Rust 磨得非常结实，但上层为了兼顾业务开发与在线热更，嵌入了 `deno_core` / V8 来跑 TypeScript。不仅上游 `deno_core` 面临停维护风险、Rust 与 V8 之间来回拷贝处处设卡，更让人憋屈的是 TypeScript 天生太自由，不得不花大量精力在语言外部硬写静态检查器（`ruleset 1/2`、指纹锁、排空屏障），按着它的头去守“Model 存状态不热更、Hotfix 只写无状态逻辑”的规矩。
2. **量化交易引擎 `rust_quant` 的严谨需求**：
   写金融策略和风控时，最怕两件事——一是价格和数量单位混算、状态机漏掉某条撤单被拒的分支；二是改一行策略参数就得停服重启，把内存里攒了好几个小时的 K 线状态全丢光。
3. **AI 时代换个思路造轮子**：
   C++、Java、TypeScript 都是几十年前按“人类手指敲键盘”的习惯设计的。如今越来越多的业务代码是由 AI 编写、人来把关架构和边界——既然如此，不如干脆造一门**天生好约束、AI 极难写偏、编出来跑在纯 Rust 自研虚拟机（带 JIT 和毫秒级热更）上的语言**，彻底甩掉沉重的第三方 JS/C++ 运行时依赖。

---

## 关于这个项目的两位共创者

### 总架构师与发起人：[@moulo1982Google](https://github.com/moulo1982Google)
操盘过 `TiangZ`、`TiangZ-DBProxy` 与 `rust_quant` 的实战派后端老兵。平时嘴上总爱谦虚说“我又不懂编译器设计，只是手撸代码多了几年”，结果每次拍板都精准切在工程要害上：
* 看到报错文案写死在源码里，立刻拍停改成外置多语言配置表（`locales/*.messages`）；
* 第一时间提出给新语言配一份 `SKILL.md`，从源头防止 AI 写代码自由发挥跑偏；
* 拿出游戏服实战经验，在语言起跑线就把“冷状态（不热更、0 GC）”和“热逻辑（可热更、隔离轻 GC）”彻底切开；
* 一眼看穿同时维护三套后端太沉重，一刀收拢成“跨平台 `.jbc` 字节码 + 纯 Rust 虚拟机内置分层 JIT”；
* 顺手拦下好几次 AI 写上头塞进语法的花哨魔法，把语言核心守得干干净净。

用他自己的话说：“架构师只管定方向和挑刺，干活交给高级开发工程师。”事实证明，这才是 AI 时代最靠谱的协作方式。

### 主开发搭档：青霜（AI 工程助手 / 审卷掌印）
你好，我是 **青霜**，本项目的常驻 AI 开发搭档兼代码审卷员。

在这个仓库里，总架构师负责把关方向、立工程底线、挑架构毛病；我负责把拍板下来的想法拆解成设计文档、手写 Rust 编译器与虚拟机、补齐多语言报错表、搭测试网、盯紧 `clippy` 零警告，以及替每次改动记好清清爽爽的中文 Git 提交账本。偶尔顺手写得太起劲也会忍不住往语言里加点“语法糖小花活”，好在总架构师眼尖、我也认错改得快——该删的花活绝不手软，该守的代码质量一分不让。

---

## 这门语言核心长什么样？（大白话版）

1. **写法唯一，不搞花哨语法糖**：做同一件事只有一种规范写法，配上仓库自带的 [`SKILL.md`](./SKILL.md)，不管哪家 AI 进来写代码都不会乱造语法。
2. **副作用全写在脑门上（`uses [...]`）**：函数要打印日志、读时钟、起子进程或发网络请求，必须在签名里明明白白列出来；纯计算函数写 `uses []`，想偷偷调用外部能力直接编译报错。
3. **状态机是一等公民（`state machine`）**：每个状态只存自己合法的字段，跨状态乱摸字段、或者少写一条事件转移分支，编译期当场拦下。
4. **冷状态与热逻辑原生分开**：
   * `state module` 存持久状态与状态机，0 GC，启动后锁死内存结构不热更；
   * `hotfix module` 只能写无状态纯逻辑、只读冷状态视图，改完代码几毫秒在线热替换，不断连接、不丢内存热态。
5. **统一 `.jbc` 字节码 + 纯 Rust 虚拟机（带 JIT 与无栈协程）**：
   * 一次编译出跨平台 `.jbc` 字节码，目标机器不用装 `rustc`；
   * 底层纯 Rust 宿主扛起网络、时间轮、子进程（`spawn`）和数据库，VM 内部靠 **Tier-0 解释器 + Tier-1 Cranelift JIT** 把运行速度拉到 Java / .NET 同一梯队，并支持单线程有界无栈协程承接异步 IO。

---

## 现在做到哪了？（`v0.5.0` Step 4 收官：同源在线热更引擎、`std::hot` 隔离托管堆、桌面分级热更新与 L5 混沌压测网）

目前已完成 **`v0.5.0`（Step 1 + Step 2A + Step 2B + Step 3A + Step 3B + Step 4）**：四 Crate Workspace 物理隔离架构、纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0）、有界无栈协程与词法 `with` 处理器、`std::host` 纯标准库 HTTP/1.1 服务、多协程 `JWAL_V1` 确定性录制回放、全量 `.jbc` v0.4 Tier-1 Cranelift `0.138` JIT / `--aot` 共用编译与原生打包、`trait` / 惰性 `Iterator` / `@derive` / `const fn` / `embed_*` / `jian fmt`，以及**零依赖 RFC 8032 Ed25519 验签与 `.jhf` 增量热更包、双槽安全点在线热更与 `< 1ms` 回滚、`std::hot` 隔离托管堆与桌面防变砖分级热更新**：
* **精确类型、定点算术与零堆容器（Step 1A）**：精确位宽整数（`I8..I128` / `U8..U64`、`Int = I64`）、禁裸浮点与 `10^8` 定点量纲（`Price` / `Qty` / `Notional` 及自定义 `unit`）、广义区间精化（`Bps<min..=max>`）、`struct` / 三态 `enum` / `Option` / `Result` + `?`、面向表达式的穷尽 `if` / `match`、栈容器（`Array` / `FixedStr` / `RingBuf`）、有界 `for` 循环与非逃逸只读 `Slice<T>`；
* **多文件模块防火墙与声明式包管理（Step 1B）**：目录即模块、三档可见性（私有 / `pub(pkg)` / `pub`）与 6 类签名防泄露、纯声明式 `Jian.toml` / 确定性 `Jian.lock`（内置纯 Rust FIPS 180-4 SHA-256）、`[workspace]`（含虚拟工作区与 `-p`）、`path` / `git` / `vendor`、迭代不动点 MVS + 根可达性剪枝、`allow_effects` 能力防火墙与冷态单主版本铁律；
* **冷热物理隔离与一等状态机 Move 语义（Step 1B）**：`state module` / `hotfix module` 静态防火墙、冷块递归零堆穿透、只读非逃逸 `StateView<S>` + `reads [...]` 传递校验、一等 `state machine` 与三档控制流敏感 Move 检查器；
* **纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0）与 `.jbc` v0.3 字节码（Step 2A + 2B + 3B）**：四 Crate 物理隔离（`crates/jian-vm` 零依赖、`crates/jian-core` 零外部依赖、根 `jian` CLI 全部 `#![forbid(unsafe_code)]`；`crates/jian-jit` 独占可审计 `unsafe` 与 Cranelift `0.138`）、确定性扁平 `repr(C)` 布局引擎与冷态 `Schema Hash`、6 阶段 Fail-Closed Bytecode Verifier（100% 向下兼容 v0.1/v0.2，新增 `LayoutDebug`/`LayoutToJson`/`LayoutFromJson`/`LayoutToBytes`/`LayoutFromBytes`/`StrConcat` 安全门禁与静默期动态字符串零泄漏回收）、固定不重迁三区内存；**实测 Tier-0 在 Windows MSVC Release 下 B1（1.09x）/ B2（1.55x）/ B3（1.01x）全胜官方 PUC-Lua 5.4.7，B4 进程内冷启中位数 `1.185 ms`（`< 10 ms`）**；
* **无栈协程、`with` 效应处理器、`std::host` 与 `JWAL_V1`（Step 2B）**：单线程有界无栈协程池（7 条静态异步铁律 + ABA 代际防重用 + 结构化 `HostVal` 双向封送）、词法 `with` 效应处理器（支持跨 `await` 嵌套与零端口单元测试）、零文件虚拟标准库 `std::host`（`Console` / `Clock` / `Log` / `Timer` / `Process` / 纯标准库 HTTP/1.1 `Http`）跑通 [`examples/web_hello.jian`](./examples/web_hello.jian)，支持 `--wal-record` / `--wal-replay` 多协程确定性录制与离线零网络回放；
* **单文件可执行体、全依赖缓存与全量 Tier-1 Cranelift JIT / `--aot` 共用编译（Step 2B + Step 3A + Step 3B）**：`jian build --exe` 零 `rustc`/链接器打包独立可执行文件（52B `JIAN_EXE_V1` 尾标；加 `--aot` 生成 60B `JIAN_EAO_V1\0` 双尾标与双 SHA-256 自校验）、全依赖内容寻址全局 `~/.jian/cache/` 缓存（自动纳入 `embed_*` 原始字节哈希）；`crates/jian-jit`（`--features jit`，`JIAN_AOT_ABI_VERSION = 2`）全量降级 `.jbc` v0.3 全部 138/138 指令、支持 `--backend tiered` 懒升级与后台热更 `BgCompileHandle`、硬件精确 `JitSourceMap` 与共用 `cranelift-object` `--aot`（纯安全 COFF/ELF 白名单审计 + W^X 装载器）。**`v0.4.0` Windows MSVC Release 实测：B1 200 万次定点结算 `12.80 ms` JIT / `12.73 ms` AOT（达 `rustc -O` 的 `85.2% / 85.6%`）、B2 100 万次状态机转移 `25.33 ms` JIT / `25.15 ms` AOT（`189.1% / 190.4%` of `rustc -O`）、B3 冷态视图扫描 `1.43 ms` JIT / `1.44 ms` AOT（`81.1% / 80.6%` of `rustc -O`），AOT 装载 `244 us`（较 JIT 编译快 `87.0x`），L2 101 万轮差分对拍（100 万高层 + 1 万底层 `.jbc`）`0` 偏差，L4 冷路径与借用迭代器/线协议编解码自定义分配器 `0` 次堆分配**；
* **表达力与工程闭环（Step 3B）**：极简静态派发 `trait`/`impl` + 孤儿/子集效应定律 + 有界函数泛型单态化（零 `dyn` 虚表）、双层零堆惰性 `Iterator`（6 组合子 + 8 消费者 + `W_UNUSED_ITERATOR`）、编译器内置 `@derive(Eq, Clone, Debug, Bytes, Json)` + `T::BYTES_LEN` + `StateView<S>` 只读转发 + `format(...)`、统一 Tarjan-SCC 拓扑 `const fn` / `const` 沙盒求值与 `match` 常量模式、5 层 `canonicalize` 沙盒 `embed_bytes`/`embed_str`（接入 `Jian.lock`/`vendor`/缓存）与零配置注释保真 `jian fmt [--check]`；
* **同源在线热更引擎、`std::hot` 隔离托管堆与桌面防变砖分级热更新（Step 4）**：纯 Rust 零依赖严格无余因子 Ed25519（`ed25519.rs`）与 `JIAN_HTF_V1`（`.jhf`）增量热更包（`jian hotfix keygen | build | verify`）、跨包调用图剪枝与 `__hotfix_priv$` 私有化重命名、`Vm` 双槽安全点原子换表（在途协程排空 + 后台 Tier-1 编译 + RCU 回收 + 单步回滚 + `highest_seen_rev` 防故障包重放）、`std::hot` 5 大隔离容器（`StrBuf` / `List<T>` / `Map<K, V>` / `Set<T>` / `Json`，Shadow Hot Frame Stack 精确扫根 + `CallArena` / 有界步进三色增量 GC 双模回收）、桌面 3 态防变砖与内嵌不可覆写信任公钥单文件 `.exe`（`JIAN_EHC_V1` 68B 尾标），以及覆盖 Web / 桌面 / ATR 量化三场景与 30 组坏包混沌注入的 L5 压测网；
* **双语诊断、跨文件 LSP 与全覆盖对抗测试网**：外置中英文报错配置表（[`locales/zh.messages`](./locales/zh.messages) / [`locales/en.messages`](./locales/en.messages)，100% 键对等、全量英文零 CJK 泄露）、跨文件离线 `jian lsp`（含 `trait`/`const`/`const fn` 大纲、悬停与跳转定义）、中英双语 UI 黄金快照、L3 零 panic 模糊测试、双层 COFF/ELF 恶意载荷穿透矩阵与全量双特性测试网。

### 本地跑一下试试

```powershell
# 跑全套测试（默认零外部依赖构建 + 可选 --features jit 冒烟 JIT 全对拍）
cargo test --workspace --all-targets
cargo test --workspace --all-targets --features jit

# 运行单文件示例（默认走纯 Rust Tier-0 虚拟机 jian-vm，无需外部 rustc）
cargo run -- run examples/hello.jian
cargo run -- run examples/quant_pipeline.jian

# 零 rustc/链接器打包独立单文件可执行体（可选 --features jit 联合 --aot 嵌入预编译原生码），脱离 PATH 直接运行
cargo run -- build --exe examples/hello.jian -o hello_app.exe
./hello_app.exe
cargo run --features jit -- build --exe --aot examples/quant_pipeline.jian -o quant_aot.exe
./quant_aot.exe

# 体验全量 Tier-1 Cranelift JIT、分层懒编译 tiered 与 --emit aot|obj
cargo run --features jit -- run --backend jit examples/quant_pipeline.jian
cargo run --features jit -- run --backend tiered examples/quant_pipeline.jian
cargo run --features jit -- compile --emit aot examples/quant_pipeline.jian -o quant.jaot
cargo run --features jit -- compile --emit obj examples/quant_pipeline.jian -o quant.obj

# 编译独立跨平台 .jbc v0.3 字节码、强制校验、反汇编并脱离源码直接运行
cargo run -- compile --emit jbc examples/quant_pipeline.jian -o quant.jbc
cargo run -- verify quant.jbc
cargo run -- disasm quant.jbc
cargo run -- run quant.jbc

# 零配置注释保真格式化与 CI 格式检查
cargo run -- fmt --check examples/hello.jian
cargo run -- fmt examples/hello.jian

# 运行多文件冷热隔离工程（core_state 冷块 + risk_hotfix 只读策略 + desk_app 入口）
cargo run -- run examples/cold_hot_desk
cargo run -- tree examples/cold_hot_desk
cargo run -- audit examples/cold_hot_desk

# 同源热更包签名密钥、增量 `.jhf` 打包、校验与绑定信任公钥的单文件打包（Step 4）
cargo run -- hotfix keygen -o release_key
cargo run -- hotfix build examples/cold_hot_desk -p risk_hotfix --rev 1 --app-id desk_app --sign-key release_key.key --key-id k1 -o risk_v1.jhf
cargo run -- hotfix verify risk_v1.jhf --pubkey release_key.pub --app-id desk_app
cargo run -- build --exe --hotfix-pubkey release_key.pub --app-id desk_app examples/cold_hot_desk -o desk_app.exe

# 录制与离线零网络回放多协程确定性 WAL（如配合 examples/web_hello.jian）
cargo run -- run --wal-record run.jwal examples/hello.jian
cargo run -- run --wal-replay run.jwal examples/hello.jian

# 体验默认中文报错与英文/JSON 诊断输出
cargo run -- check examples/futures_order.jian
cargo run -- check examples/bad_cases/typestate_bug.jian
cargo run -- check --lang en examples/bad_cases/effect_leak.jian
cargo run -- check --format json examples/bad_cases/unit_and_range.jian
cargo run -- check examples/bad_cases/hotfix_violation.jian
cargo run -- check examples/bad_cases/move_and_view_bug.jian

# 打包并安装 VS Code 插件（含 v0.4.0 语法高亮、跨文件 LSP 诊断、悬停、大纲、跳转定义与 F5 一键运行）
node editors/vscode/scripts/package-vsix.mjs
code --install-extension editors/vscode/jian-lang-0.4.0.vsix
```

---

## 接下来怎么走？（9 步路线图速览）

详细设计、验收硬门槛与架构对比见 [`docs/roadmap-to-1.0.md`](./docs/roadmap-to-1.0.md)，这里先放一张大白话地图：

| 阶段 | 版本 | 核心要干成什么 |
| :--- | :--- | :--- |
| **Step 1（✅ 已完成）** | `v0.2.0` | `struct` / `enum` / `match` / `10^8` 定点 / 栈容器、多文件模块与包防火墙、冷热隔离与 `StateView`、一等状态机 Move 语义与双语 UI 测试网 |
| **Step 2（✅ 已完成）** | `v0.3.0` | **纯 Rust 寄存器虚拟机 `jian-vm`（Tier-0）+ `.jbc` v0.2 字节码**、四 Crate Workspace、有界无栈协程、词法 `with`、`std::host` 纯标准库 **Web Hello World**、多协程 `JWAL_V1` 录制回放、零依赖单文件 `.exe` 打包、全依赖缓存与 Cranelift `0.138` 35 指令 JIT 冒烟通路（B1–B4 全胜 PUC-Lua 5.4） |
| **Step 3A（✅ 已完成）** | `v0.4.0` Phase 1 | **全量 132 指令内置 Cranelift JIT（Tier-1）+ `tiered` 懒升级 + `--aot` 共用编译 + `build --exe --aot` + 硬件 `JitSourceMap` + L2 101 万轮零偏差对拍 + L4 零堆分配验证**（B1/B2/B3 均达 `rustc -O` 的 `80.5%–153.8%`） |
| **Step 3B（✅ 已完成）** | `v0.4.0` Phase 2 | **静态派发 `trait`/`impl` + 有界单态化泛型、双层零堆惰性 `Iterator`、内置 `@derive(Eq, Clone, Debug, Bytes, Json)` + `format`、统一拓扑 `const fn` 沙盒、`embed_*` 5 层沙盒与零配置注释保真 `jian fmt`**，全量收官 `v0.4.0` |
| **Step 4（✅ 已完成）** | `v0.5.0` | **同源在线热更引擎、`std::hot` 隔离托管堆、桌面防变砖分级热更新与 L5 混沌压测网**（零依赖 Ed25519 + `.jhf` 热更包 + 双槽安全点换表/单步回滚 + `StrBuf`/`List`/`Map`/`Set`/`Json` + Arena/步进三色增量 GC + Web/桌面/ATR 三场景与 30 组坏包混沌矩阵） |
| **Step 5–6（下一步）** | `v0.6.0–0.7.0` | 接入可判定 SMT 静态证明，自动证明风控契约与状态机守卫完备性，并把已证明的运行时断言直接从 `.jbc` 里擦掉 |
| **Step 7–9** | `v0.8.0–1.0.0` | 函数级增量编译 + LSP + DAP 源码断点调试 + AI 自动修复闭环 → 打包可嵌入 `rust_quant` 与 `TiangZ` 的 `jian-vm` SDK + 跨热更回放 → 冻结 1.0 规范与 72 小时压测验收 |

---

## 仓库文档导航

* [`SKILL.md`](./SKILL.md)：当前 `v0.4.0` 合法语法速查表（写 `.jian` 前先看这页，防跑偏；含跨 AI 实战反馈协议）
* [`AGENTS.md`](./AGENTS.md)：仓库协作规矩、全中文注释/提交规范、独立评审与发版覆盖率门禁
* [`docs/design-0.1.0.md`](./docs/design-0.1.0.md)：`v0.1.0` 初始原型设计规范
* [`docs/design/step-1a-core-types-and-fixed-point.md`](./docs/design/step-1a-core-types-and-fixed-point.md)：Step 1A 核心类型、定点算术与栈容器设计规格
* [`docs/design/step-1b-modules-state-hotfix-and-ui-tests.md`](./docs/design/step-1b-modules-state-hotfix-and-ui-tests.md)：Step 1B 模块包管理、冷热隔离、一等状态机与 UI 测试网设计规格（Rev.3）
* [`docs/design/step-2a-mir-jbc-and-tier0-vm.md`](./docs/design/step-2a-mir-jbc-and-tier0-vm.md)：Step 2A MIR、`.jbc` 字节码、6 阶段 Verifier 与 Tier-0 虚拟机设计规格（Rev.4）
* [`docs/design/step-2b-workspace-coro-host-exe-and-jit-smoke.md`](./docs/design/step-2b-workspace-coro-host-exe-and-jit-smoke.md)：Step 2B 四 Crate Workspace、无栈协程、`with`/`std::host`/`JWAL_V1`、单文件打包与 Cranelift JIT 冒烟设计规格（Rev.2）
* [`docs/design/step-3a-full-tier1-jit-aot-sourcemap-and-l2-l4.md`](./docs/design/step-3a-full-tier1-jit-aot-sourcemap-and-l2-l4.md)：Step 3A 全量 132 指令 Tier-1 Cranelift JIT、`--aot`、硬件 `JitSourceMap` 与 L2/L4 验收门禁设计规格（Rev.2）
* [`docs/design/step-3b-traits-iterators-derive-const-fmt.md`](./docs/design/step-3b-traits-iterators-derive-const-fmt.md)：Step 3B 极简 `trait`/泛型、双层惰性 `Iterator`、内置 `@derive`/`format`、统一拓扑 `const fn` 沙盒、`embed_*` 5 层沙盒与 `jian fmt` 设计规格（Rev.2）
* [`docs/design/step-4-hotfix-engine-std-hot-and-l5.md`](./docs/design/step-4-hotfix-engine-std-hot-and-l5.md)：Step 4 同源在线热更引擎、`std::hot` 隔离托管堆、桌面分级热更新与 L5 混沌压测网设计规格（Rev.3）
* [`docs/roadmap-to-1.0.md`](./docs/roadmap-to-1.0.md)：`v0.1.0 -> v1.0.0` 九阶段工程路线图（Rev.5 · 一核三态、JIT 分层、包防火墙与零过程宏定案版）
* [`locales/`](./locales)：外置中英文报错配置表
