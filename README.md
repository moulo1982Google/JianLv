# 简律 (Jian / JianLv)

一门面向 7×24 高可靠有状态系统（游戏服务端、量化交易引擎、实时风控与 Web 服务）的 **AI-First 形式化领域编程语言**。

当前仓库包含 **`v0.1.0` 零外部依赖 Rust 编译器原型**、外置多语言诊断配置表、AI 编写规范卡（`SKILL.md`）以及面向 `1.0.0` 的 **Rev.3 统一纯 Rust VM（`.jbc` 字节码 + 内置分层 Cranelift JIT + 原生冷状态/热更分离）** 演进路线图。

## v0.1.0 已实现能力

- **强制显式能力与副作用检查（`uses [...]`）**：所有函数须显式声明能力集合（纯函数为 `uses []`），静态拦截直接与传递性效应泄漏（`E_EFFECT_VIOLATION`），内置 `Console` 能力。
- **一等公民 Typestate 状态机（`state machine`）**：跨状态字段物理隔离（`E_SM_UNKNOWN_FIELD`）、目标字段完整性校验、非终态×全事件穷尽性检查（`E_SM_NON_EXHAUSTIVE`）与初态可达性告警（`W_SM_UNREACHABLE_STATE`）。
- **金融量纲与区间精化类型**：独立量纲 `Price`、`Qty` 与精化类型 `Bps<min..=max>`，静态阻止量纲混算、常量除零与区间越界。
- **可执行契约（`requires` / `ensures`）**：编译期纯度与布尔类型校验，支持 `result` 绑定。
- **外置多语言诊断配置表与机器优先 JSON 输出**：诊断文案全部外置在 [`locales/zh.messages`](./locales/zh.messages) 与 [`locales/en.messages`](./locales/en.messages)（支持 `--lang zh|en`、`JIAN_LANG` 与 `--locale-file <path>` 运行时热切换，内置中英 Key 一致性单测）。
- **一键运行与安全引导后端**：`v0.1.0` 原型暂由安全 Rust 代码生成（`#![forbid(unsafe_code)]`）引导验证，支持 `jian check`、`jian compile` 与 `jian run`（将于 Step 2 切换至自研纯 Rust 字节码虚拟机 `jian-vm`）。

## 快速上手

```powershell
# 运行端到端测试与中英词条一致性校验
cargo test

# 运行 Hello World 示例
cargo run -- run examples/hello.jian

# 语法/类型/效应/状态机检查（支持中文默认、英文切换与 JSON 输出）
cargo run -- check examples/futures_order.jian
cargo run -- check --lang en examples/bad_cases/typestate_bug.jian
cargo run -- check --format json examples/bad_cases/effect_leak.jian
```

## 文档与 AI 协作规范

- [`SKILL.md`](./SKILL.md)：当前版本合法语法速查、防跑偏边界与错误码索引（AI 编写 `.jian` 代码前必读）
- [`AGENTS.md`](./AGENTS.md)：仓库协作铁律、中文注释与 Git 提交规范及验证门禁
- [`docs/design-0.1.0.md`](./docs/design-0.1.0.md)：`v0.1.0` 原型设计文档
- [`docs/roadmap-to-1.0.md`](./docs/roadmap-to-1.0.md)：`v0.1.0 -> v1.0.0` 九阶段工程路线图（Rev.3：统一跨平台 `.jbc` 字节码 + 纯 Rust `jian-vm` + 内置 Tier-1 Cranelift JIT + 在线安全点热更）
