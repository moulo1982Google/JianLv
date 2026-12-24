---
name: jian-lang
description: 简律 (Jian) v0.2.0-alpha.1 (Step 1A) 语言编写、静态验证与编译器开发规范。任何 AI 代理编写 `.jian` 程序或演进 `jian` 编译器前必须读取，防止语法幻觉、遗漏副作用/状态机/非逃逸 Slice 边界或破坏多语言配置表与文档同步。
---

# Jian (简律) v0.2.0-alpha.1 (Step 1A) · AI 编写与演进规范 (`SKILL.md`)

> 定位：Jian 是不在大语言模型预训练语料中的新生 AI-First 语言。写 `.jian` 源码或改 `jian` 编译器前，**严格以本文件为唯一速查真源**，禁止凭 Rust / Go / TypeScript / Python 习惯脑补语法。

---

## 一、`.jian` 源码硬语法速查（Step 1A 唯一合法子集）

### 1. 内置类型体系（零裸浮点，禁止 `f64` / `f32` / `as` 截断）

| 类别 | 类型与语法 | 核心规则 |
| :--- | :--- | :--- |
| **单元/基础** | `Unit`（唯一值 `()`）、`Bool`、`Str` | `-> Unit` 函数**必须显式写 `return ();`**（严禁裸 `return;` 或省略返回！） |
| **精确位宽整数** | `I8`/`I16`/`I32`/`I64`(`Int`)/`I128`、`U8`/`U16`/`U32`/`U64` | 严格同位宽运算；默认 `+ - * / %` 溢出 trap；无损扩宽用 `T::from(x)`，检查收窄用 `T::try_from(x) -> Option<T>`；后缀必须带 `_`（如 `42_u32`、`-128_i8`） |
| **`10^8` 定点量纲** | 内置 `Price`（`_px`）、`Qty`（`_qty`）、`Notional`（`_nt`）；自定义 `unit U = Fixed<scale = S> [suffix tag];`（`0..=12`） | `Price * Qty -> Notional`（`i128` 缩放 `/ 10^8`）；`U * Bps -> U`；`U / U -> I64`；`U % U -> U`；**非零裸整数禁止赋给 `Fixed`**（须带后缀如 `3500.50_px`，唯独 `0` 可裸用与比较） |
| **广义精化区间** | `T<min..=max>`（支持整数、定点单位、`Bps<min..=max>`） | 子区间包含静态检验；`-Bps` / `-Int` 区间翻转防 `MIN` 溢出 |
| **内置代数泛型** | `Option<T>`、`Result<T, E>` | 一律限定写作 `Option::Some(v)`、`Option::None`、`Result::Ok(v)`、`Result::Err(e)`（或泛型路径 `Option<I32>::None`）；支持 `?` 传播（纯谓词禁用 `?`） |
| **零堆栈上容器** | `Array<T, N>`、`Slice<T>`、`FixedStr<N>`、`RingBuf<T, N>` | 容量 `N >= 1` 且静态总尺寸 `<= 256 KB`；`Slice<T>` **仅由 `Array`/`Slice` 派生、严禁逃逸（不可作返回值/字段/容器元素或越出源数组词法作用域）** |

### 2. 六类顶层声明（禁止裸顶层语句）

1. **`struct`**（纯值结构体）：`struct Quote { px: Price, qty: Qty }`
2. **`enum`**（单元 / 元组 / 结构体变体与空枚举）：`enum Phase { Open, Filled { qty: Qty }, Error(I32) }`
3. **`unit`**（自定义定点量纲）：`unit Tick = Fixed<scale = 4> suffix tk;`
4. **`effect`**（显式副作用能力接口，内置 `Console`）
5. **`fn`**（必须显式 `uses [...]`、显式 `let [mut] x: T = expr;`、全路径显式 `return expr;`）
6. **`state machine`**（一等公民 Typestate 状态机，支持所有 Step 1A 新类型作字段）

### 3. 控制流与面向表达式特性

- **表达式 `if / else if / else`**：语句位可省略 `else`，表达式位必有 `else`；块尾无分号表达式为求值结果。
- **穷尽 `match`**：支持 `_`、布尔、标量/闭区间 `0_u8..=5_u8`、或模式 `A | B`、枚举与结构体解构（含 `..`）；漏分支报 `E_MATCH_NON_EXHAUSTIVE`，不可达分支报 `W_MATCH_UNREACHABLE_ARM`。
- **有界 `for` 循环**：`for i in start..end`、`for i in start..=end`、`for item in coll`（支持 `for _ in ...`、`break;`、`continue;`；遍历期间冻结源容器不可变）。

---

## 二、防跑偏红线（Step 1A 尚未实现，禁止脑补）

- ❌ `trait` / `impl` / 惰性 `Iterator` 链式方法（留待 **Step 1B**）
- ❌ `state module` / `hotfix module` / `import` / 多文件包（留待 **Step 1C**）
- ❌ 自定义泛型 `struct Foo<T>` / `fn f<T>` / `while` / `loop` / `+=` / `as` / 裸浮点 `3.14` / 裸 `Some(x)` / 裸 `return;`
- ❌ 省略类型标注的 `let x = 1;` 或省略 `uses [...]` 的函数

---

## 三、AI 自修复与验证闭环命令

```powershell
# 1. 结构化 JSON 静态检查（默认中文，可加 --lang en 或 --locale-file <path>）
cargo run --quiet -- check --format json <file.jian>

# 2. 编译为无 unsafe 的 Rust 源码
cargo run --quiet -- compile <file.jian> -o <out.rs>

# 3. 编译并直接运行含 main() 的 .jian 程序（main 可返回 Int 或 I64）
cargo run --quiet -- run <file.jian>

# 4. 启动内置零依赖语言服务器 (LSP over stdio，支持 `.` 与 `::` 限定符号)
cargo run --quiet -- lsp --lang zh
```

---

## 四、编译器演进与文档同步铁律（改 `src/*.rs` 时必守）

1. **零硬编码诊断文案**：`src/*.rs` 严禁手写自然语言报错；所有诊断与修复提示必须成对登记至 `locales/zh.messages` 与 `locales/en.messages`。
2. **零外部依赖与 `#![forbid(unsafe_code)]`**：Phase 0 / Step 1 阶段保持 `Cargo.toml` 零第三方依赖，且全部生成 Rust 代码必须通过 `#![forbid(unsafe_code)]` 与 `rustc -D warnings`。
3. **双阶段独立审卷门禁**：严格遵守 `AGENTS.md` §5（设计与测试规格先过 `Gemini Carbon (High)` 评审，代码与测试完成后再次过 `Gemini Carbon (High)` 评审）。
4. **提交前硬门禁**：
   ```powershell
   cargo test
   cargo clippy --all-targets -- -D warnings
   ```
