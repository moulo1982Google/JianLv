---
name: jian-lang
description: 简律 (Jian) v0.1.0 语言编写、静态验证与编译器开发规范。任何 AI 代理编写 `.jian` 程序或演进 `jian` 编译器前必须读取，防止语法幻觉、遗漏副作用/状态机边界或破坏多语言配置表与文档同步。
---

# Jian (简律) v0.1.0 · AI 编写与演进规范 (`SKILL.md`)

> 定位：Jian 是不在大语言模型预训练语料中的新生 AI-First 语言。写 `.jian` 源码或改 `jian` 编译器前，**严格以本文件为唯一速查真源**，禁止凭 Rust / Go / TypeScript / Python 习惯脑补语法。

---

## 一、`.jian` 源码硬语法速查（v0.1.0 唯一合法子集）

### 1. 内置类型（仅限以下 6 种，严禁使用 `f64` / `i64` / `String`）
| 类型 | 语义 | 允许运算与规则 |
| :--- | :--- | :--- |
| `Int` | 64 位有符号整数 | `+ - * /`、比较、一元 `-`；编译期拦截常量 `/ 0` |
| `Bool` | 布尔值 (`true`/`false`) | `&& || ! == !=` |
| `Str` | 字符串字面量 | `== !=`（用于标识、原因、日志） |
| `Price` | 金融价格/名义金额量纲 | `Price ± Price -> Price`；`Price * Qty -> Price`；`Price * Bps -> Price`（自动 `/ 10_000`）；`Price * Int` / `Price / Int`；**禁止 `Price + Qty` 或 `Price + Int`** |
| `Qty` | 数量/手数量纲 | `Qty ± Qty -> Qty`；`Qty * Int` / `Qty / Int`；**禁止与 `Price`/`Int` 直接加减** |
| `Bps<min..=max>` | 基点精化区间（`min <= max`） | 传入整数字面量或子区间时编译期静态检界（越界报 `E_RANGE_VIOLATION`） |

> 零值比较特例：`Price`/`Qty`/`Bps` 允许直接与字面量 `0` 比较（如 `px > 0`、`qty >= 0`）；字面量整数可直接赋给 `Price`/`Qty`/`Bps<min..=max>`。

### 2. 三类顶层声明（禁止裸顶层语句）

1. **副作用能力声明 (`effect`)**：内置 `Console`（`Console.println(msg: Str) -> Int`、`Console.print(msg: Str) -> Int`），自定义效应按如下声明：
   ```jian
   effect Clock {
       fn now_ns() -> Int;
   }
   ```
2. **函数声明 (`fn`)**：**必须显式声明 `uses [...]`**（纯函数写 `uses []`），所有 `let` **必须显式标注类型**：
   ```jian
   fn calc_fee(notional: Price, fee_bps: Bps<0..=1000>) -> Price
       uses []
       requires notional >= 0
       ensures result >= 0
   {
       let fee: Price = notional * fee_bps;
       return fee;
   }
   ```
   - `requires` / `ensures` 必须为纯布尔表达式（不得调用副作用），`ensures` 中固定用 `result` 指代返回值。
   - `jian run` 入口签名固定为 `fn main() -> Int uses [Console]`（或 `uses []`）。
3. **一等公民 Typestate 状态机 (`state machine`)**：
   ```jian
   state machine Order {
       initial state PendingNew { qty: Qty }
       state Accepted { order_sys_id: Str, leaves_qty: Qty }
       terminal state Filled { order_sys_id: Str, filled_qty: Qty }

       event BrokerAck { order_sys_id: Str }
       event Fill { fill_qty: Qty }

       on PendingNew + BrokerAck -> Accepted {
           order_sys_id: event.order_sys_id,
           leaves_qty: state.qty,
       }
       deny PendingNew + Fill;

       on Accepted + Fill when event.fill_qty >= state.leaves_qty -> Filled {
           order_sys_id: state.order_sys_id,
           filled_qty: state.leaves_qty,
       }
       on Accepted + Fill when event.fill_qty < state.leaves_qty -> Accepted {
           order_sys_id: state.order_sys_id,
           leaves_qty: state.leaves_qty - event.fill_qty,
       }
       deny Accepted + BrokerAck;
   }
   ```
   - 必须且只能有 **1 个 `initial state`**；`terminal state` 禁止写 `on` 或 `deny`。
   - **字段隔离**：转移内仅能访问当前源状态的 `state.<field>` 与当前事件的 `event.<field>`。
   - **穷尽铁律**：每个非终态 × 每个事件必须全部显式写出 `on` 或 `deny`，漏掉任意组合必报 `E_SM_NON_EXHAUSTIVE`。
   - **目标字段完整**：`-> TargetState { ... }` 必须不多不少初始化目标状态的全部字段。

---

## 二、防跑偏红线（v0.1.0 禁止脑补的语法）

写 `.jian` 时**严禁**使用以下当前版本尚未实现的语法（详见 `docs/design-0.1.0.md` §9）：
- ❌ `struct` / `enum` / `match` / `for` / `while` / `loop` / `mod` / `import`（留待 Step 1 `v0.2.0`）
- ❌ 省略类型标注的 `let x = 1;`（必须写 `let x: Int = 1;`）
- ❌ 省略 `uses [...]` 的函数（必须显式写 `uses []` 或 `uses [...]`）
- ❌ `else if ...` 裸链式写法（v0.1.0 仅支持 `else { if ... { ... } }` 块级嵌套）
- ❌ 把 `state machine` 当作 `fn` 的参数或返回值类型（v0.1.0 尚不支持）
- ❌ 浮点数字面量（`3.14`）或 `f64`

---

## 三、AI 自修复与验证闭环命令

```powershell
# 1. 结构化 JSON 静态检查（默认中文，可加 --lang en 或 --locale-file <path>）
cargo run --quiet -- check --format json <file.jian>

# 2. 编译为无 unsafe 的 Rust 源码
cargo run --quiet -- compile <file.jian> -o <out.rs>

# 3. 编译并直接运行含 main() 的 .jian 程序
cargo run --quiet -- run <file.jian>

# 4. 启动内置零依赖语言服务器 (LSP over stdio，供 VS Code 插件调用)
cargo run --quiet -- lsp --lang zh
```

拿到 `{"ok":false,"diagnostics":[...]}` 后，优先按 `code` + `span` + `fix_hint` 定点修补，禁止靠删减 `uses`/契约/状态分支来绕过报错。

---

## 四、编译器演进与文档同步铁律（改 `src/*.rs` 时必守）

1. **零硬编码诊断文案**：`src/lexer.rs`、`src/parser.rs`、`src/checker.rs`、`src/lib.rs` 严禁手写中英文报错自然语言；所有报错与修复建议必须使用 `Diagnostic::error_key` / `warning_key` 并在 `locales/zh.messages` 与 `locales/en.messages` 同步登记成对 Key（`i18n` 单测自动锁死 100% Key 一致）。
2. **零外部依赖原则（Phase 0）**：在 `docs/roadmap-to-1.0.md` 明确进入 SMT/Cranelift 阶段前，`Cargo.toml` 保持零外部依赖与秒级编译。
3. **代码与文档双真源同步**：
   - 增删语法、类型、错误码或 CLI 选项后，必须同步更新 `SKILL.md` 与 `docs/design-0.1.0.md`；
   - 推进阶段功能必须严格对照 `docs/roadmap-to-1.0.md` 的 9 个 Step 准出门槛（含冷 `state module` 与热 `hotfix module` 物理分离铁律）；
   - 生成的 Rust 代码必须保持 `#![forbid(unsafe_code)]` 并通过真实 `rustc -D warnings` 端到端编译执行验证。
4. **提交前硬门禁**：
   ```powershell
   cargo test
   cargo clippy --all-targets -- -D warnings
   ```
   严禁将 `/target` 或临时编译产物纳入 Git，每次稳定里程碑及时做本地原子提交。
