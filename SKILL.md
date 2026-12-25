---
name: jian-lang
description: 简律 (Jian) v0.2.0 (Step 1B) 语言编写、多文件工程、冷热状态隔离、一等状态机、默认 Move 语义与编译器开发规范。任何 AI 代理编写 `.jian` 程序或演进 `jian` 编译器前必须读取，防止语法幻觉、遗漏模块防火墙/冷热隔离/Move 边界或破坏多语言配置表与文档同步。
---

# Jian (简律) v0.2.0 (Step 1B) · AI 编写与演进规范 (`SKILL.md`)

> 定位：Jian 是不在大语言模型预训练语料中的新生 AI-First 语言。写 `.jian` 源码、多包工程或改 `jian` 编译器前，**严格以本文件为唯一速查真源**，禁止凭 Rust / Go / TypeScript / Python 习惯脑补语法。

---

## 一、`.jian` 源码硬语法速查（Step 1B 唯一合法子集）

### 1. 内置类型体系与三档所有权（零裸浮点，禁止 `f64` / `f32` / `as` 截断）

| 类别 | 类型与语法 | 所有权档位与核心规则 |
| :--- | :--- | :--- |
| **单元/基础** | `Unit`（`()`）、`Bool`、`Str` | `ValueCopy`；`-> Unit` 函数**必须显式写 `return ();`** |
| **精确位宽整数** | `I8`/`I16`/`I32`/`I64`(`Int`)/`I128`、`U8`/`U16`/`U32`/`U64` | `ValueCopy`；同位宽运算，溢出 trap；无损扩宽 `T::from(x)`，收窄 `T::try_from(x)`；后缀须带 `_`（如 `42_u32`、`-128_i8`） |
| **`10^8` 定点量纲** | `Price`(`_px`)、`Qty`(`_qty`)、`Notional`(`_nt`)；自定义 `unit U = Fixed<scale = S> [suffix tag];`（`0..=12`） | `ValueCopy`；非零裸整数禁止赋给 `Fixed`（唯 `0` 可裸用）；跨模块后缀需显式导入该 `unit` 符号方激活 |
| **广义精化区间** | `T<min..=max>`（整数、定点、`Bps<min..=max>`） | `ValueCopy`；静态子区间校验与运行时形参守卫 |
| **内置代数泛型** | `Option<T>`、`Result<T, E>` | 限定路径 `Option::Some(v)` / `Option::None` / `Result::Ok(v)` / `Result::Err(e)`；支持 `?`；所有权随内部类型上浮 |
| **零堆栈上容器** | `Array<T, N>`、`Slice<T>`、`FixedStr<N>`、`RingBuf<T, N>` | 容量 `N >= 1` 且总栈帧 `<= 256 KB`；纯值 `Array<T, N>` 为 `ValueCopy`，含 Move 元素 `Array` 与 `RingBuf` 为 `MoveCloneable`；**线性 `MoveLinear` 禁止放入任何容器**；`Slice<T>` 非逃逸只读 |
| **冷状态与视图** | `state <Name> { ... }`、`StateView<S>` | `StateBlock` 仅允许零堆冷字段（穿透禁止 `Str`/`Slice`/`StateView`），默认 `MoveCloneable`（含状态机则 `MoveLinear`）；`StateView<S>` 非逃逸只读（禁返回值/字段/容器/`Option`/`Result`），函数接收或传递调用须显式声明 `reads [S]`（位于 `-> Ret` 后、`uses [...]` 前） |
| **一等状态机** | `state machine <Name> { ... }` | `MoveLinear`（严格线性、**禁止 `.clone()`、禁止放入容器**）；仅可构造唯一 `initial state`（`Order::Init { ... }`）；`.step(Order::Event::Ev { ... }) -> Result<Order, Order::Error>` 消费所有权；`.is_terminal()` 只读借用；`Order::Error` 字段均为 `Str` |

### 2. 七类顶层声明与三档可见性（禁止裸顶层语句）

- 默认**文件私有**；可加 `pub`（全公开）或 `pub(pkg)`（包内可见）；严禁 `pub import`、`pub state module` 或在枚举变体/状态机内部字段前写 `pub`。
- 七类声明：`struct`、`state <Name>`、`enum`、`unit`、`effect`、`fn`、`state machine`。
- 公开项签名（含 `fn` 参数/返回/`reads`/`uses`、`struct`/`state` 公开字段、`enum` 变体、`state machine` 字段、`effect` 方法）不得引用更窄可见性符号（`E_VISIBILITY_LEAK`）。

### 3. 目录即模块防火墙与冷热隔离

- **目录即模块**：`src/lib.jian`（库根）、`src/main.jian`（应用入口）、`src/a/b.jian` 对应 `pkg::a::b`；**严禁 `mod.jian`**、**严禁 `src/lib/` / `src/main/` 子目录**、**严禁 `import ...::*`**、**严禁幽灵依赖**（未在 `Jian.toml` `[dependencies]` 声明的包）。
- **导入语法**：`import pkg::a::b [as alias];`、`import dep::a::{ X, Y as Z };`（支持 1–4 段限定路径如 `alias::Order::Event::Fill { ... }`、`alias::Tick<1.0_tk..=5.0_tk>`）。
- **冷热隔离**：文件首行可选 `state module;` 或 `hotfix module;`（无头则继承 `Jian.toml` 的 `layer = "state" | "hotfix" | "mixed"`）；
  - `state` 层严禁直接或经 `normal` 跳板间接依赖 `hotfix`（`E_STATE_DEPENDS_ON_HOTFIX`）；
  - `hotfix` 层严禁声明/构造/按值持有冷态或状态机或调用 `.step()`（须通过 `StateView<S>` 只读观测并返回事件），且严禁直接/别名/传递调用高危效应 `Fs`/`Process`/`Net`/`RawSocket`/`UnsafeHost`（`E_HOTFIX_FORBIDDEN_EFFECT`）。

### 4. 控制流与默认 Move 规则

- 表达式 `if / else if / else`、穷尽 `match`（全 Copy 字段解构 Move 值为只读借用不消费；含 Move 绑定则消费）、有界 `for`（`start..end`、`start..=end`、`item in coll`）。
- Move 类型按值使用即转移；`let mut` 裸变量可整体重赋复活（部分字段赋值不复活）；禁止部分移出 Move 字段（`E_PARTIAL_MOVE_FORBIDDEN`）、禁止容器移出/隐式克隆 Move 元素（`E_MOVE_OUT_OF_CONTAINER`）、禁止 `[expr; N >= 2]` 重复 Move（`E_MOVE_IN_ARRAY_REPEAT`）、禁止借用期移动（`E_MOVE_WHILE_BORROWED`）、禁止在 `requires`/`ensures`/`when` 守卫消费 Move 变量；`let _: MoveTy = x;` 显式消费销毁。

---

## 二、纯声明式包管理（`Jian.toml` / `Jian.lock`）

- 严禁构建/安装钩子（`build` / `postinstall` 等报 `E_MANIFEST_FORBIDDEN_HOOK`），严禁 `http://` 与 `-` 开头 Git URL，Git 依赖须锁定精确 `tag` 或 `rev`。
- 支持 `[workspace]`（含纯虚拟工作区与 `-p <member>`）、MVS 最小版本收敛、跨兼容桶（`major >= 1` 与 `0.y`）并存、冷状态包单主版本独占（`E_PKG_DUPLICATE_STATE_MAJOR`）、根 `[override]` 与包级能力防火墙 `allow_effects = ["Console", "origin_pkg::Effect"]`（默认 `[]`）。

---

## 三、尚未实现边界（禁止脑补）

- ❌ `trait` / `impl` / 惰性 `Iterator` 链式组合（留待后续阶段）
- ❌ 自定义泛型 `struct Foo<T>` / `fn f<T>` / `while` / `loop` / `+=` / `as` 强转 / 裸浮点 `3.14` / 裸 `Some(x)` / 裸 `return;` / 省略类型 `let x = 1;`

---

## 四、AI 自修复与验证闭环命令

```powershell
# 1. 静态检查（支持单文件、工程目录或 Jian.toml）
cargo run --quiet -- check --format json <file.jian|dir|Jian.toml> [--lang zh|en] [--offline] [--frozen]

# 2. 编译为安全 Rust 源码或跨平台 .jbc 字节码
cargo run --quiet -- compile [--emit rust|jbc] <file.jian|dir|Jian.toml> -o <out.rs|out.jbc> [-p <pkg>]

# 3. 直接运行（默认使用纯 Rust Tier-0 虚拟机 jian-vm，可选 --backend rust 与 --fuel N）
cargo run --quiet -- run [--backend vm|rust] [--fuel N] [--format text|json] <file.jian|dir|Jian.toml|file.jbc> [-p <pkg>] [--offline] [--frozen]

# 4. 字节码独立强制校验与人类可读反汇编
cargo run --quiet -- verify [--format json|text] [--lang zh|en] <file.jbc>
cargo run --quiet -- disasm <file.jbc>

# 5. 锁文件、依赖树、效应审计、离线 vendor 与 LSP
cargo run --quiet -- lock [dir|Jian.toml]
cargo run --quiet -- tree [dir|Jian.toml] [--duplicates]
cargo run --quiet -- audit [dir|Jian.toml]
cargo run --quiet -- vendor [dir|Jian.toml]
cargo run --quiet -- lsp --lang zh
```

---

## 五、编译器演进与文档同步铁律（改 `src/*.rs` 时必守）

1. **零硬编码诊断文案**：所有诊断与修复提示必须成对登记至 `locales/zh.messages` 与 `locales/en.messages`。
2. **零外部依赖与 `#![forbid(unsafe_code)]`**：保持 `Cargo.toml` 零第三方依赖，生成 Rust 源码必须通过 `#![forbid(unsafe_code)]` 与 `rustc -D warnings`。
3. **双阶段独立审卷门禁**：严格遵守 `AGENTS.md` §5（设计与测试规格 + 代码与测试均须过 `Gemini Carbon (High)` 独立评审）。
4. **提交前硬门禁**：
   ```powershell
   cargo test
   cargo clippy --all-targets -- -D warnings
   ```
