---
name: jian-lang
description: 简律 (Jian) v0.5.0 语言编写、多文件工程、冷热状态隔离、一等状态机、默认 Move 语义、有界无栈协程、词法 with 处理器、std::host、std::hot 隔离托管堆、同源在线热更引擎、全量 Tier-1 Cranelift JIT / --aot、trait/impl/受限泛型、双层惰性 Iterator、@derive、const fn/embed_*/jian fmt 与四 Crate 编译器/VM 开发规范。任何 AI 代理编写 `.jian` 程序或演进 `jian` 编译器/虚拟机前必须读取，防止语法幻觉、遗漏隔离边界或破坏多语言配置表与文档同步。
---

# Jian (简律) v0.5.0 · AI 编写与演进规范 (`SKILL.md`)

> 定位：Jian 是不在大语言模型预训练语料中的新生 AI-First 语言。写 `.jian` 源码、多包工程或改 `jian` 编译器前，**严格以本文件为唯一速查真源**，禁止凭 Rust / Go / TypeScript / Python 习惯脑补语法。

---

## 一、`.jian` 源码硬语法速查（`v0.5.0` 唯一合法子集）

### 1. 内置类型体系与三档所有权（零裸浮点，禁止 `f64` / `f32` / `as` 截断）

| 类别 | 类型与语法 | 所有权档位与核心规则 |
| :--- | :--- | :--- |
| **单元/基础** | `Unit`（`()`）、`Bool`、`Str` | `ValueCopy`；`-> Unit` 函数**必须显式写 `return ();`**；`Str` 内置 12 个全层可用只读方法：`.len()`、`.is_empty()`、`.starts_with(p)`、`.ends_with(s)`、`.contains(n)`、`.strip_prefix(p)`、`.strip_suffix(s)`、`.trim()`、`.index_of(n)`、`.byte_at(i)`、`.slice_bytes(st, en)`、`.replace(from, to)`（单串与 JSON 上限 8 MiB，支持 `const fn`） |
| **精确位宽整数** | `I8`/`I16`/`I32`/`I64`(`Int`)/`I128`、`U8`/`U16`/`U32`/`U64` | `ValueCopy`；同位宽运算，溢出 trap；无损扩宽 `T::from(x)`，收窄 `T::try_from(x)`；后缀须带 `_`（如 `42_u32`、`-128_i8`） |
| **`10^8` 定点量纲** | `Price`(`_px`)、`Qty`(`_qty`)、`Notional`(`_nt`)；自定义 `unit U = Fixed<scale = S> [suffix tag];`（`0..=12`） | `ValueCopy`；非零裸整数禁止赋给 `Fixed`（唯 `0` 可裸用）；跨模块后缀需显式导入该 `unit` 符号方激活 |
| **广义精化区间** | `T<min..=max>`（整数、定点、`Bps<min..=max>`） | `ValueCopy`；静态子区间校验与运行时形参守卫 |
| **内置代数泛型** | `Option<T>`、`Result<T, E>` | 限定路径 `Option::Some(v)` / `Option::None` / `Result::Ok(v)` / `Result::Err(e)`；支持 `?`；所有权随内部类型上浮 |
| **零堆栈上容器** | `Array<T, N>`、`Slice<T>`、`FixedStr<N>`、`RingBuf<T, N>` | 容量 `N >= 1` 且总栈帧 `<= 256 KB`；纯值 `Array<T, N>` 为 `ValueCopy`，含 Move 元素 `Array` 与 `RingBuf` 为 `MoveCloneable`；**线性 `MoveLinear` 禁止放入任何容器**；`Slice<T>` 非逃逸只读 |
| **冷状态与视图** | `state <Name> { ... }`、`StateView<S>` | `StateBlock` 仅允许零堆冷字段（穿透禁止 `Str`/`Slice`/`StateView`），默认 `MoveCloneable`（含状态机则 `MoveLinear`）；`StateView<S>` 非逃逸只读（禁返回值/字段/容器/`Option`/`Result`），函数接收或传递调用须显式声明 `reads [S]`（位于 `-> Ret` 后、`uses [...]` 前） |
| **一等状态机** | `state machine <Name> { ... }` | `MoveLinear`（严格线性、**禁止 `.clone()`、禁止放入容器**）；仅可构造唯一 `initial state`（`Order::Init { ... }`）；`.step(Order::Event::Ev { ... }) -> Result<Order, Order::Error>` 消费所有权；`.is_terminal()` 只读借用；`Order::Error` 字段均为 `Str` |

### 2. 十类顶层声明、注释与三档可见性（禁止裸顶层语句）

- 支持单行 `// ...` 与非嵌套多行 `/* ... */` 块注释；默认**文件私有**；可加 `pub`（全公开）或 `pub(pkg)`（包内可见）；严禁 `pub import`、`pub impl`、`pub state module` 或在枚举变体/状态机内部字段前写 `pub`。
- 十类声明：`struct`、`state <Name>`、`enum`、`unit`、`effect`、`trait`、`impl`、`const`、`fn`（含 `const fn` / `async fn` / 受限泛型 `fn f<T: Trait>`）、`state machine`。
- 公开项签名（含 `fn` 参数/返回/`reads`/`uses`、`struct`/`state` 公开字段、`enum` 变体、`state machine` 字段、`effect` / `trait` 方法、`const` 类型）不得引用更窄可见性符号（`E_VISIBILITY_LEAK`）。

### 3. 目录即模块防火墙与冷热隔离

- **目录即模块**：`src/lib.jian`（库根）、`src/main.jian`（应用入口）、`src/a/b.jian` 对应 `pkg::a::b`；**严禁 `mod.jian`**、**严禁 `src/lib/` / `src/main/` 子目录**、**严禁 `import ...::*`**、**严禁幽灵依赖**（未在 `Jian.toml` `[dependencies]` 声明的包）。
- **导入语法**：`import pkg::a::b [as alias];`、`import dep::a::{ X, Y as Z };`（支持 1–4 段限定路径如 `alias::Order::Event::Fill { ... }`、`alias::Tick<1.0_tk..=5.0_tk>`）。
- **冷热隔离**：文件首行可选 `state module;` 或 `hotfix module;`（无头则继承 `Jian.toml` 的 `layer = "state" | "hotfix" | "mixed"`）；
  - `state` 层严禁直接或经 `normal` 跳板间接依赖 `hotfix`（`E_STATE_DEPENDS_ON_HOTFIX`）；
  - `hotfix` 层严禁声明/构造/按值持有冷态或状态机或调用 `.step()`（须通过 `StateView<S>` 只读观测并返回事件），且严禁直接/别名/传递调用高危效应 `Fs`/`Process`/`Net`/`RawSocket`/`UnsafeHost`（`E_HOTFIX_FORBIDDEN_EFFECT`）。

### 4. 控制流、默认 Move、无栈协程与词法 `with` 处理器

- 表达式 `if / else if / else`、穷尽 `match`（全 Copy 字段解构 Move 值为只读借用不消费；含 Move 绑定则消费）、有界 `for`（`start..end`、`start..=end`、`item in coll`）。
- Move 类型按值使用即转移；`let mut` 裸变量可整体重赋复活（部分字段赋值不复活）；禁止部分移出 Move 字段（`E_PARTIAL_MOVE_FORBIDDEN`）、禁止容器移出/隐式克隆 Move 元素（`E_MOVE_OUT_OF_CONTAINER`）、禁止 `[expr; N >= 2]` 重复 Move（`E_MOVE_IN_ARRAY_REPEAT`）、禁止借用期移动（`E_MOVE_WHILE_BORROWED`）、禁止在 `requires`/`ensures`/`when` 守卫消费 Move 变量；`let _: MoveTy = x;` 显式消费销毁。
- **有界无栈协程（`async fn` / `await`）**：
  - 仅在普通/`hotfix` 模块声明 `async fn` 及 `effect` 内的 `async fn` 方法；`state module` 与 `state machine` 内严禁 `async fn`/`await`（`E_ASYNC_IN_STATE_MODULE`）；
  - 同步函数及 `requires`/`ensures`/`when` 中严禁 `await`（`E_AWAIT_IN_SYNC_FN`）；调用异步函数或异步效应方法必须紧邻 `await`（`E_ASYNC_CALL_MUST_AWAIT`，无一等 `Future` 值），对同步调用写 `await` 报 `E_AWAIT_NON_ASYNC`；
  - 静态封杀业务 `await *.sleep(...)` / `async fn sleep`（`E_ASYNC_FORBIDDEN_SLEEP`，统一改用 `std::host::Timer` 事件调度）；
  - 非逃逸 `StateView<S>` / `Slice<T>` 严禁作为 `async fn` 形参或跨 `await` 挂起点保持活跃（`E_AWAIT_HOLDING_VIEW_OR_SLICE`）；`async fn` 内严禁声明、构造或持有 `StateBlock` / `state machine`（`E_ASYNC_FORBIDDEN_STATE_OR_SM`）。
- **词法效应处理器（`with <Effect> { ... } in { ... }`）**：
  - 在作用域内局部拦截并消除目标效应依赖，处理器方法必须与效应声明 1:1 匹配（`E_WITH_MISSING_METHOD` / `E_WITH_UNKNOWN_METHOD` / `E_WITH_SIG_MISMATCH`）；
  - 处理器方法**仅允许捕获外层不可变标量原语或 `Str`**，严禁捕获 `let mut`、聚合类型、Move 类型或视图/切片（`E_WITH_CAPTURE_FORBIDDEN`）；
  - `hotfix module` 同样受高危效应防火墙约束，禁止 `with` 拦截或调用 `Process`/`Fs`/`Net`/`RawSocket`/`UnsafeHost`。
- **零文件内置虚拟宿主包 `std::host`**：
  - 仅当显式 `import std::host [as h];`、`import std::host::Sym [as A];` 或 `import std::host::{ Http, HttpReq, Timer };` 时按需激活（与用户自定义同名 `effect` 零冲突）；
  - 提供 `Console`、`Clock`、`Log`、`Timer`（`schedule_ms` / `cancel` / `async next_expired`）、`Process`（`spawn` / `spawn_detached`，`hotfix` 禁入）、`Http`（`bind` / `local_port` / `async next_req` / `respond` / `respond_with_type` / `close`）、`Fs`（`read_text` / `write_text_atomic` / `exists` / `is_dir` / `mkdir_all` / `rename` / `remove_file` / `list_dir` / `file_size` / `mtime_ms` / `sha256` / `read_head_hex` / `cwd` / `respond_http_file`，`hotfix` 禁入）与结构体 `HttpReq { req_id: U64, method: Str, path: Str, body: Str }`。

### 5. `trait` / `impl`、受限泛型、惰性 `Iterator`、`@derive`、`const fn` 与 `embed_*`（Step 3B 新增）

- **极简 `trait` / `impl` 与受限泛型单态化（零 `dyn`、零虚表）**：
  - `trait Name { type Assoc; fn m(self|mut self, ...) -> Ret [reads [...]] uses [...]; }`；方法必须显式标 `uses [...]`（不得用 `async fn`、禁止默认方法体、禁止超特征继承与 `where` 子句）；
  - `impl Trait for Target { type Assoc = ...; fn m(...) -> ... uses [...] { ... } }` 遵守孤儿规则（`trait` 或目标类型须至少一者属于当前包）与子集效应/读集定律（`impl` 的 `uses`/`reads` 须为 `trait` 声明上限的子集）；目标类型禁止顶层或容器内嵌精化区间（`E_IMPL_INVALID_TARGET`）；
  - 函数级受限泛型 `fn f<T: Trait [ , U: Trait2<Assoc = Ty> ]>(...) -> ... uses [...]`（仅支持单特征约束，编译期静态单态化，深度 `<= 16`、总实例 `<= 256`；显式 Turbofish `f::<Ty>(...)` 禁止携带内嵌精化区间）。
- **双层零堆惰性 `Iterator`**：
  - 入口：区间 `(a..b).iter()` / `(a..=b).iter()`（有符号/无符号极值安全）以及容器 `arr.iter()` / `slice.iter()` / `rb.iter()`；
  - 6 组合子：`.take(n)` / `.skip(n)` / `.step_by(n)`（`n == 0` 触发 `E_ITER_STEP_ZERO`）/ `.filter(pred_fn)` / `.map(map_fn)` / `.chain(other)`（链深上限 8）；
  - 8 终端消费者：`.next()` / `.count()` / `.sum()` / `.any(p)` / `.all(p)` / `.find(p)` / `.fold(init, acc)` 与 `for x in iter`；
  - **两层非逃逸**：借用管道（源于 `Array`/`Slice`/`RingBuf`）严禁逃逸返回值/字段/容器/泛型/`await` 点，且直接融合进单层循环实现 **L4 零堆分配**；拥有型迭代器（`Range` 或实现 `Iterator` 的自定义结构）为一等值，可传参、跨 `await`；未消费的惰性管道发出 `W_UNUSED_ITERATOR` 警告。
- **编译器内置 `@derive`、`T::BYTES_LEN`、`StateView<S>` 转发与 `format(...)`**：
  - 仅支持 5 个固定契约：`@derive(Eq, Clone, Debug, Bytes, Json)`（零自定义宏/过程宏）；`Eq`/`Clone`/`Bytes`/`Json` 为派生独占，仅 `Debug` 允许用户手写 `impl Debug` 自定义脱敏输出；
  - `T::BYTES_LEN` 给出小端零填充定长线协议字节数（`Bytes` 支持 `to_bytes() -> Array<U8, T::BYTES_LEN>` / `from_bytes(Slice<U8>) -> Result<T, Str>`；`Json` 支持严格 RFC 8259 `to_json()` / `from_json(Str) -> Result<T, Str>`，最大嵌套深度 64；含顶层或容器直接内嵌精化标量的类型禁止 `from_bytes`/`from_json` 与 `<T: Bytes|Json>`）；
  - `StateView<S>` 支持零拷贝只读转发 `S` 的 `@derive(Debug, Bytes, Json)` 与 `self` 特征方法；`hotfix` 模块禁止调用 `StateBlock::from_bytes` / `from_json`；
  - `format("...{}...{{}}...", args...)` 编译期校验字面量模板、占位符数量与参数 `Debug` 能力（支持 `{{`/`}}` 转义）。
- **统一拓扑 `const fn` / `const` 与编译期资产嵌入**：
  - `const NAME: Ty = expr;` 与 `const fn f(...) -> Ret uses [] { ... }` 在 `jian-vm` Tier-0 隔离沙盒求值（1,000,000 fuel、深度 64、栈 256 KiB、零冷态/零协程/零外部效应），支持递归、定点数、结构体/枚举/数组与 `@derive`；禁止在 `const` 中调用非 `const` 函数或手写 `impl Debug`；
  - 常量可用于数组/`FixedStr`/`RingBuf` 容量、精化区间边界与 `match` 常量/区间模式（`CONST`、`-CONST`、`LO..=HI`）；局部变量/形参/循环变量禁止遮蔽可见顶层 `const`（`E_CONST_SHADOWED`）；
  - `embed_bytes("rel/path") -> Array<U8, N>` 与 `embed_str("rel/path") -> Str` 经 5 层 `canonicalize` 路径沙盒校验（禁绝对路径/`..`/符号链接逃逸，`embed_bytes` 单文件 `<= 64 KiB`、`embed_str` 单文件 `<= 1 MiB`、单模块累计 `<= 4 MiB`、`embed_bytes` 禁 0 字节、`embed_str` 强校验 UTF-8），自动纳入 `Jian.lock` / 离线 `vendor` 与编译缓存哈希。

### 6. `std::hot` 隔离托管堆容器（Step 4 · 仅限 `hotfix module;`）

- **按需导入与冷热物理防火墙**：
  - 仅在声明 `hotfix module;` 的热更模块中允许 `import std::hot [as alias];`、`import std::hot::List [as L];` 或 `import std::hot::{ StrBuf, List, Map, Set, Json };`；非热更模块导入报 `E_STD_HOT_REQUIRES_HOTFIX`；
  - 严禁用于 `const`/`const fn`、`requires`/`ensures`/`when` 守卫（`E_STD_HOT_FORBIDDEN_IN_PURE` / `E_CONST_INVALID_TYPE`）、`effect` 方法签名及 `StateBlock`/`state machine` 字段（`E_STD_HOT_FORBIDDEN_ELEM`）；
  - 5 大类型均为 `OwnershipKind::MoveCloneable`：`.get()` / `for x in list` / `list.iter()` 对内部 `MoveCloneable` 元素执行受热堆配额保护的深克隆，`List::pop()` / `Map::remove()` 直接移出所有权；`list.iter()` 借用迭代期间静态冻结 `list` 禁止原地修改；
  - 支持 `@derive(Eq, Clone, Debug)` 与 `format("...", x)`；**严禁**对含 `std::hot` 容器的类型使用 `@derive(Bytes, Json)`。
- **5 大托管容器唯一规范 API**：
  - `StrBuf`：`StrBuf::new()`、`StrBuf::with_cap(cap: U64)`、`StrBuf::from_str(s: Str)`；方法 `.len() -> U64`、`.is_empty() -> Bool`、`.push_str(s: Str)`、`.push_byte(b: U8)`、`.clear()`、`.as_str() -> Str`、`.clone()`；
  - `List<T>`：`List::new()` / `List::<T>::new()`、`List::with_cap(cap: U64)`（禁止存入 `StateBlock`/`StateMachine`/`StateView`/`Slice`/`Iter`）；方法 `.len()`、`.is_empty()`、`.push(v)`、`.pop() -> Option<T>`、`.get(idx: U64) -> Option<T>`、`.set(idx: U64, v) -> Bool`、`.clear()`、`.iter()`、`.clone()`；
  - `Map<K, V>`：`Map::new()` / `Map::<K, V>::new()`（`K` 须为可哈希值类型如整数/`Bool`/`Fixed`/`Bps`/`Str`/`FixedStr` 或无热句柄 `@derive(Eq)` 值聚合，否则报 `E_STD_HOT_UNHASHABLE_KEY`）；方法 `.len()`、`.is_empty()`、`.insert(k, v) -> Option<V>`、`.get(k) -> Option<V>`、`.contains_key(k) -> Bool`、`.remove(k) -> Option<V>`、`.clear()`、`.keys() -> List<K>`、`.clone()`；
  - `Set<T>`：`Set::new()` / `Set::<T>::new()`（元素 `T` 同样受可哈希约束）；方法 `.len()`、`.is_empty()`、`.insert(v) -> Bool`、`.contains(v) -> Bool`、`.remove(v) -> Bool`、`.clear()`、`.to_list() -> List<T>`、`.clone()`；
  - `Json`（零裸浮点，严格 RFC 8259，最大嵌套深度 64）：`Json::null()`、`Json::bool(b)`、`Json::int(n: I64)`、`Json::decimal_str(s: Str) -> Result<Json, Str>`、`Json::str(s: Str)`、`Json::array()`、`Json::object()`、`Json::parse(s: Str) -> Result<Json, Str>`；方法 `.stringify() -> Str`、`.is_null() -> Bool`、`.as_bool() -> Option<Bool>`、`.as_i64() -> Option<I64>`、`.as_decimal_str() -> Option<Str>`、`.as_str() -> Option<Str>`、`.len() -> U64`、`.get_index(i: U64) -> Option<Json>`、`.get_field(k: Str) -> Option<Json>`、`.push(v: Json) -> Bool`、`.set_field(k: Str, v: Json) -> Bool`、`.remove_field(k: Str) -> Bool`、`.keys() -> List<Str>`、`.clone()`。

---

## 二、纯声明式包管理（`Jian.toml` / `Jian.lock`）

- 严禁构建/安装钩子（`build` / `postinstall` 等报 `E_MANIFEST_FORBIDDEN_HOOK`），严禁 `http://` 与 `-` 开头 Git URL，Git 依赖须锁定精确 `tag` 或 `rev`。
- 支持 `[workspace]`（含纯虚拟工作区与 `-p <member>`）、MVS 最小版本收敛、跨兼容桶（`major >= 1` 与 `0.y`）并存、冷状态包单主版本独占（`E_PKG_DUPLICATE_STATE_MAJOR`）、根 `[override]` 与包级能力防火墙 `allow_effects = ["Console", "origin_pkg::Effect"]`（默认 `[]`）。

---

## 三、尚未实现边界（禁止脑补）

- ❌ 自定义泛型数据结构 `struct Foo<T>` / `enum Bar<T>`、高阶闭包 `|x| x + 1`、`dyn Trait` 动态派发、`where` 子句、特征默认方法体、特征继承
- ❌ `while` / `loop` / `+=` / `as` 强转 / 裸浮点 `3.14` / 裸 `Some(x)` / 裸 `return;` / 省略类型 `let x = 1;` / 用户自定义过程宏

---

## 四、AI 自修复与验证闭环命令

```powershell
# 1. 静态检查（支持单文件、工程目录或 Jian.toml）
cargo run --quiet -- check --format json <file.jian|dir|Jian.toml> [--lang zh|en] [--offline] [--frozen]

# 2. 编译为安全 Rust 源码（仅限旧子集）、跨平台 .jbc v0.5 字节码，或（--features jit 下）AOT .jaot / 原生目标文件 .o/.obj
cargo run --quiet -- compile [--emit rust|jbc|aot|obj] [--no-cache] <file.jian|dir|Jian.toml|file.jbc> -o <out.rs|out.jbc|out.jaot|out.o> [-p <pkg>]

# 3. 零 rustc/链接器打包单文件可执行体（可选 --aot 嵌入原生码；--hotfix-pubkey 焊死只读热更信任公钥）
cargo run --quiet -- build --exe [--aot] [--hotfix-pubkey <pubfile>] [--app-id <id>] [--no-cache] <file.jian|dir|Jian.toml|file.jbc> -o <out_exe> [-p <pkg>] [--offline] [--frozen]

# 4. 直接运行（默认纯 Rust Tier-0 虚拟机 jian-vm + StdHost/HostLoop；支持 --fuel、--wal-record/--wal-replay、--hotfix-dir 与 --backend vm|tiered|jit|rust）
cargo run --quiet -- run [--backend vm|tiered|jit|rust] [--fuel N] [--wal-record <f.jwal>|--wal-replay <f.jwal>] [--hotfix-dir <dir>] [--hotfix-pubkey <pubfile>] [--app-id <id>] [--no-cache] [--format text|json] <file.jian|dir|Jian.toml|file.jbc> [-p <pkg>] [--offline] [--frozen]

# 5. 同源热更包签名密钥生成、确定性 `.jhf` 打包与 Fail-Closed 校验（Step 4）
cargo run --quiet -- hotfix keygen -o <prefix> [--seed-file <path>] [--force]
cargo run --quiet -- hotfix build <file.jian|dir|Jian.toml> [-p <pkg>] --rev <N> [--app-id <id>] [--sign-key <keyfile>] [--key-id <id>] [-o <out.jhf>]
cargo run --quiet -- hotfix verify <file.jhf> [--pubkey <pubfile>] [--app-id <id>] [--base <base.jbc>] [--allow-unsigned] [--format text|json] [--lang zh|en]

# 6. 零配置注释保真确定性格式化与 CI 校验
cargo run --quiet -- fmt [--check] [--lang zh|en] [--format text|json] [file.jian|dir]

# 7. 字节码独立强制校验与人类可读反汇编
cargo run --quiet -- verify [--format json|text] [--lang zh|en] <file.jbc>
cargo run --quiet -- disasm <file.jbc>

# 8. 锁文件、依赖树、效应审计、离线 vendor 与 LSP
cargo run --quiet -- lock [dir|Jian.toml]
cargo run --quiet -- tree [dir|Jian.toml] [--duplicates]
cargo run --quiet -- audit [dir|Jian.toml]
cargo run --quiet -- vendor [dir|Jian.toml]
cargo run --quiet -- lsp --lang zh
```

---

## 五、编译器与虚拟机演进铁律（改 `crates/*/src/*.rs` / `src/*.rs` 时必守）

1. **零硬编码诊断文案**：所有诊断与修复提示必须成对登记至 `locales/zh.messages` 与 `locales/en.messages`（英文目录零 CJK 泄露）。
2. **四 Crate Workspace 安全与依赖隔离**：`crates/jian-vm`（零依赖）、`crates/jian-core`（仅依赖 `jian-vm`）与根 `jian` CLI 强制 `#![forbid(unsafe_code)]` 且零外部第三方依赖（其中冷层 `std::host::Fs` 基于纯 Rust `std` 逐段 `symlink_metadata` 校验，定位为冷层授信宿主能力而非无 TOCTOU 的多租户不可信沙盒）；仅 `crates/jian-jit`（可选 `jit` 特性，承载全量 151 指令 `.jbc` v0.5 `0x00..=0xBB` Cranelift `0.138` Tier-1 JIT、`--aot` / `object` 纯安全审计、W^X 加载器与 `JitSourceMap`）允许最小 `unsafe` 边界，须强制 `#![deny(unsafe_op_in_unsafe_fn)]` 并逐块及 `unsafe impl` 附 `// SAFETY:` 注释。
3. **双阶段独立审卷门禁**：严格遵守 `AGENTS.md` §5（设计与测试规格 + 代码与测试均须过 `Gemini Carbon (High)` 独立对抗评审）。
4. **提交前硬门禁**：
   ```powershell
   cargo test --workspace --all-targets
   cargo test --workspace --all-targets --features jit
   cargo clippy --workspace --all-targets -- -D warnings
   cargo clippy --workspace --all-targets --features jit -- -D warnings
   ```

---

## 六、实战写码摩擦反馈与 GitHub Issue 草稿协议（致所有使用 Jian 的 AI 代理）

> 适用对象：任何在业务仓库或独立对话中使用 Jian 编写 `.jian` 代码的 AI（GPT / Claude / Gemini / Cursor / Codex 等）。好语言靠真实工程演化，而不是固守，但演进必须严格守住简律核心哲学。

1. **先用当前合法语法把任务干稳**：绝不编造未实现语法，也不要因为觉得语言可以更好就卡住当前业务交付。
2. **宁缺毋滥（无真实摩擦保持静默）**：写完代码一切顺畅时**不要**硬凑建议；仅在真实遇到以下 4 类痛点之一时，在回复末尾附加 **最多 1–2 条**可直接提交 GitHub Issue 的精简草稿，由用户审定是否提交：
   - **`bug`（疑似编译器/VM/LSP 缺陷）**：误报、漏报、崩溃或运行结果与本规范不符；
   - **`dx`（诊断或工具链摩擦）**：报错文案含糊、缺修复线索导致多轮试错，或 `lsp`/`fmt`/CLI 体验卡顿；
   - **`stdlib`（标准库 / `std::host` 缺口）**：被迫手写大量重复样板，但极适合收入 `std::core` / `std::host` 或外围库；
   - **`lang`（合规核心语言改进）**：无法靠标准库优雅解决、且能显著降低业务心智/样板成本的极简原语。
3. **提议前强制「简律红线自筛」（撞红线须自行毙掉，严禁提议）**：
   - ❌ 禁止裸浮点（`f32`/`f64`）、隐式数值截断或隐式类型转换；
   - ❌ 禁止 `import *`、类继承、动态 `dyn` 多态、`uses E` 效应多态或隐藏副作用；
   - ❌ 禁止 C 文本宏、`macro_rules!`、图灵完备过程宏、三方静默 `build.rs`/`postinstall`；
   - ❌ 禁止在冷态 `state module` 引入 GC、在线结构体热迁移或破坏一等状态机线性安全；
   - ❌ 禁止同义多写法语法糖（如给已有规范写法再加等价花哨简写）；
   - **三问熔断闸**：① 能否用库或 `effect` 解决？能就不改核心语法；② 会不会破坏唯一规范写法？③ 会不会拖慢编译确定性与可判定验证？
4. **可直接复制的 GitHub Issue 草稿格式**（对应仓库 `.github/ISSUE_TEMPLATE/language-feedback.md`）：
   ```markdown
   ### [Jian Feedback] <类别: bug|dx|stdlib|lang>：<一句话问题标题>
   - **真实场景与痛点**：<当前被迫写的 workaround 或遇到的报错/摩擦>
   - **最小复现（`.jian` / 命令）**：<3–15 行精简片段>
   - **简律哲学自检**：<确认未触红线，且说明为何无法仅靠当前写法/外围库优雅解决>
   - **最小建议方案**：<克制、唯一写法的改进方向>
   ```
