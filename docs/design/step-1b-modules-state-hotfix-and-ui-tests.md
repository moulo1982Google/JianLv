# 简律 (Jian / JianLv) Step 1B（`v0.2.0` 核心骨架）详细设计与测试用例规格书（Rev.3 · 终审定稿）

> **文档状态**：Rev.3 终审定稿（**已通过 `Gemini Carbon (High)` 三轮独立对抗评审并正式签批【通过】**，准予按 §9 阶段 A → E 启动编码实施）  
> **所属里程碑**：`docs/roadmap-to-1.0.md`（Rev.5）Step 1B (`v0.2.0`) — **多文件模块防火墙、`Jian.toml`/`Jian.lock` 包管理基础、`state`/`hotfix` 冷热隔离、一等 `state machine` + 默认 Move 语义、L1 `tests/ui/` 快照测试网**  
> **代码基线**：`d:\UGit\Rust\jian` (`Step 1A`, commit `cefd391`，83/83 绿灯，`#![forbid(unsafe_code)]`，零第三方 Cargo 依赖)  
> **路线定位**：Step 1B 聚焦 Step 2（`Jian-MIR` / 无装箱 `.jbc` / 纯 Rust `jian-vm` / Cranelift 冒烟通路）强依赖的工程骨架与内存语义；完成后直进 Step 2（极简 `trait`、惰性 `Iterator` 与 `jian fmt` 已按 Rev.5 调整至 Step 3 贴合真实 `.jbc` 落地）。

---

## 1. 目标、硬约束与非目标边界

### 1.1 Step 1B 明确交付范围

1. **大工程模块防火墙与安全包管理基础**：
   - 目录文件路径即模块名（禁 `mod.jian`、禁 `src/lib/` 与 `src/main/` 子目录、禁同路径文件与子目录同名符号冲突），三档可见性（私有 / `pub(pkg)` / `pub`）覆盖顶层声明与结构体/冷态字段，递归拦截全部 6 类用户定义符号的可见性泄露（`E_VISIBILITY_LEAK`）；
   - 显式 `import` 语法（硬禁 `import *`、禁幽灵依赖、包内模块与包间依赖双层 DAG 无环检测）；
   - 零外部依赖的纯声明式 `Jian.toml`（带精确行列 `Span` 解析器）+ 确定性 `Jian.lock`（含纯 Rust FIPS 180-4 SHA-256 与 Git 40 位 Commit SHA 固化），支持 `[workspace]`（含纯虚拟工作区）、`path` 本地包、浅克隆 `git` 依赖（含 URL 白名单与硬禁符号链接/子模块逃逸）、离线 `vendor/` 与 `--offline`/`--frozen`；
   - 包级能力防火墙 `allow_effects`（三方库默认 `[]` 纯算，跨包用户效应采用 `<origin_pkg>::<EffectName>` 限定身份防冒名顶替，越权编译期报 `E_PKG_UNDECLARED_EFFECT`）；
   - 菱形依赖分治：同兼容桶（`major >= 1` 按 `major`，`0.y.z` 按 `(0, y)`）Go 式 MVS 收敛 + 同版本异哈希冲突拦截 + 根 `[override]` 同桶强压补丁；跨兼容桶私有依赖按 `(pkg, bucket)` 隔离共存、`pub` 接口撞车输出带版本号与来源包的精确类型错误、含 `state module` 冷状态包全仓硬禁双主版本（`E_PKG_DUPLICATE_STATE_MAJOR`），配套 `jian tree --duplicates`、`jian audit`、`jian lock`、`jian vendor` 与根级 `deny_duplicate_majors`。
2. **`state module` / `hotfix module` 冷热隔离防火墙**：
   - 文件首行可选模块头 `state module;` / `hotfix module;`，与 `Jian.toml` 的 `layer = "state" | "hotfix" | "mixed"` 交叉校验；
   - `state module` 支持顶层冷态持久化块 `state <Name> { ... }`（递归穿透 `Struct`/`Enum`/`StateBlock`/`StateMachine`/`Option`/`Result`/`Array`/`RingBuf` 拦截所有 `Str`/`Slice`/`StateView` 堆/视图字段，受 256 KB 栈尺寸上限与无递归约束）；
   - **`hotfix module` 严格冷态只读防火墙**：不仅禁止声明 `state` 块与 `state machine`，**且严禁按值构造、接收、持有或返回 `Ty::StateBlock` 或 `Ty::StateMachine`（含嵌套），亦严禁调用 `.step()` 推进状态机**（统一报 `E_HOTFIX_STATEFUL`）；`hotfix` 仅允许通过非逃逸只读 `StateView<S>` + 显式 `reads [S]` 观测冷态与内部状态机，并可返回纯值 `Order::Event` 命令交由冷核推进；
   - `hotfix module` 静态禁止声明/导入/调用高危保留系统效应集合 `{"Fs", "Process", "Net", "RawSocket", "UnsafeHost"}`（免疫 `as` 别名与传递调用，`E_HOTFIX_FORBIDDEN_EFFECT`）；强制 `hotfix -> state` 单向依赖（`E_STATE_DEPENDS_ON_HOTFIX`）。
3. **一等 `state machine` 类型化与默认 Move 语义（零 `'a` 生命周期标注）**：
   - `state machine Order { ... }` 正式进入类型命名空间，提供 `Order`（`MoveLinear`，不可 `.clone()`）、`Order::Event`（事件值）、`Order::Error`（固定三变体 `ValueCopy` 错误枚举）；
   - 仅允许经由唯一 `initial state` 构造（`Order::Pending { ... }`），企图构造非初态报 `E_SM_NON_INITIAL_CONSTRUCT`；支持 `match` 穷尽解构、`.is_terminal()` 只读借用查询与消费式 `.step(ev) -> Result<Order, Order::Error>`；
   - **忠实于 Rust `[T; N]` 惯例的三档所有权分类**（`ValueCopy` / `MoveCloneable` / `MoveLinear`）：纯 `ValueCopy` 元素的定长 `Array<T, N>` 保持 `ValueCopy`（令 `quant_core` 日历对拍与 Step 1A 83 组单测零破坏），`RingBuf<T, N>`、`state <Name>` 及含 Move 元素的 `Array`/`Struct`/`Enum` 为 `MoveCloneable`，`state machine` 及含状态机类型为严格 `MoveLinear`；
   - 完整控制流敏感 Move 检查器（覆盖 `if`/`match`/`for` 回边与 `break`/短路 `&&`/`||`/`?`/`requires` 与 `ensures` 契约/`state machine` `when` 守卫与 `field_inits`/方法接收者冻结/只读 `match` 冻结/赋值 RHS-first 后复核 LHS 存活）；
   - Rust 2015/2021 Edition 无关的只读 `match &(...)` 代码生成（显式顶层 `&` + `ref` 绑定重绑值）与多包零碰撞命名空间。
4. **L1 `tests/ui/` 跨平台黄金快照测试网与多文件 LSP 适配**：
   - 零外部依赖的 `tests/ui_harness.rs` + `tests/ui/` 目录（**>= 65 组**中英文双语快照，内置 Windows UNC `\\?\` 剥离与跨平台大小写无关路径归一化）；
   - `src/lsp.rs` 支持带 `Jian.toml` 工程的跨文件诊断、跳转定义与可见性感知补全。

### 1.2 硬约束与明确非目标

- **工程铁律**：`Cargo.toml` 保持 **0 第三方依赖**；编译器全仓与生成 Rust 代码严格 `#![forbid(unsafe_code)]`；`src/*.rs` 零硬编码自然语言诊断（全部入 `locales/{zh,en}.messages` 并保持键 100% 一致）；代码注释与 Git 提交信息全简体中文；打正式 Tag 前须满足全仓行覆盖率 `>= 80%` 且核心模块 `>= 85%`。
- ❌ **不进入 Step 1B**：`pub import` 重导出（Step 1B 明确禁止，跨包直接通过 `import dep::submod::Sym;` 访问 `pub` 项）、极简 `trait` / 惰性 `Iterator` / `jian fmt`（归 Step 3）、`Jian-MIR` / `.jbc` / `jian-vm`（归 Step 2）、远端 HTTP Registry 中心服（归 Step 7+）、`[[codegen]]` / `const fn` / `@derive`（归 Step 3/8）、`async`/`await` 无栈协程（归 Step 2）。

---

## 2. 词法与语法增量（`src/lexer.rs`、`src/ast.rs`、`src/parser.rs`）

### 2.1 关键字增量（新增 5 个硬关键字 + 3 个上下文词）

- **新增硬保留关键字（5 个，总计 33 个）**：
  ```text
  pub    import    as    module    hotfix
  ```
  > 注：`state` 在 v0.1.0 已为硬保留关键字，本次复用为 `state module;` 与顶层 `state <Name> { ... }`，前瞻无歧义。
- **上下文敏感词（3 个，不占全局保留字）**：
  - `pkg`：仅在 `pub(pkg)` 与 `import pkg::...` 首段识别；
  - `reads`：仅在函数返回类型之后、`uses [...]` 之前识别；
  - `StateView`：内置保留泛型类型名（不可用户覆写，触发 `E_RESERVED_TYPE_NAME`）。

### 2.2 形式化 EBNF 增量

```ebnf
Program          ::= ModuleHeader? ImportDecl* TopItem* ;

ModuleHeader     ::= ( "state" | "hotfix" ) "module" ";" ;

ImportDecl       ::= "import" ImportPath
                     ( "::" "*"                                           (* 报错 E_IMPORT_WILDCARD_FORBIDDEN *)
                     | "::" "{" ImportItem ( "," ImportItem )* ","? "}"
                     | "as" IDENT
                     )? ";" ;
ImportPath       ::= IDENT ( "::" IDENT )* ;
ImportItem       ::= "*"                                                  (* 报错 E_IMPORT_WILDCARD_FORBIDDEN *)
                   | IDENT ( "as" IDENT )? ;

Visibility       ::= ( "pub" ( "(" "pkg" ")" )? )? ;

TopItem          ::= Visibility
                     ( EffectDecl
                     | FnDecl
                     | StateMachineDecl
                     | StateBlockDecl
                     | StructDecl
                     | EnumDecl
                     | UnitDecl
                     ) ;

StateBlockDecl   ::= "state" IDENT "{" ( VisFieldDecl ( "," VisFieldDecl )* ","? )? "}" ;
StructDecl       ::= "struct" IDENT "{" ( VisFieldDecl ( "," VisFieldDecl )* ","? )? "}" ;
VisFieldDecl     ::= Visibility IDENT ":" Type ;

FnDecl           ::= "fn" IDENT "(" ParamList? ")" "->" Type
                     ReadsClause?
                     UsesClause
                     RequiresClause*
                     EnsuresClause*
                     Block ;
ReadsClause      ::= "reads" "[" ( TypePathNoRange ( "," TypePathNoRange )* ","? )? "]" ;

(* 类型位置：允许单段或多段路径，精化区间仅允许挂在最后一段类型名之后 *)
TypePathNoRange  ::= IDENT ( "::" IDENT )* ;
Type             ::= "Unit" | "Bool" | "Str"
                   | "Option" "<" Type ">"
                   | "Result" "<" Type "," Type ">"
                   | "Array" "<" Type "," BARE_INT_LIT ">"
                   | "Slice" "<" Type ">"
                   | "FixedStr" "<" BARE_INT_LIT ">"
                   | "RingBuf" "<" Type "," BARE_INT_LIT ">"
                   | "StateView" "<" TypePathNoRange ">"
                   | TypePathNoRange ( "<" ScalarBound "..=" ScalarBound ">" )? ;

(* 模式位置：支持 1~4 段路径，覆盖 alias::Struct、alias::Enum::Var、Order::Pending、alias::Order::Event::Ev 等 *)
PathPattern      ::= PathSegments ( "(" PatternList? ")" | "{" StructPatFields? "}" )? ;
PathSegments     ::= IDENT ( "::" IDENT ){0,3} ;
```

### 2.3 路径语法、空花括号规范与 AST 约束（闭环 M-01 / M-11）

1. **内置泛型路径与模块限定路径严格分层**：
   - 所有带泛型参数的内置类型（`Option`、`Result`、`Array`、`Slice`、`FixedStr`、`RingBuf`、`StateView`）均为全局内置名，**永不带模块前缀**；
   - 因此表达式位的带类型参数路径 **严格限定为 2 段 `Builtin<Args>::member`**（如 `Option<alias::Order>::None`、`FixedStr<8>::from_str`、`RingBuf<alias::Quote, 4>::new`），模块限定路径 `alias::...` 的任意段均禁止挂 `<Args>`（如 `alias<I32>::Foo::Bar` 在解析/检查期直接报 `E_PARSE_EXPECTED`）；
   - 类型位 `TypePathNoRange ( "<" min "..=" max ">" )?` 仅允许在**最后一段类型名**后挂精化区间（如 `alias::Tick<1.0000_tk..=5.0000_tk>`、`Option<alias::Tick<0_tk..=10_tk>>`）。
2. **多段表达式/模式路径（1–4 段）**：
   - `ExprKind` / `PatternKind` 统一支持 1–4 段路径：`T`、`alias::f(...)`、`alias::Struct { ... }`、`Enum::Var`、`alias::Enum::Var`、`Order::Pending { ... }`、`Order::Event::Fill { ... }`、`Order::Error::Denied { ... }`、`alias::Order::Pending { ... }`、`alias::Order::Event::Fill { ... }`、`alias::Order::Error::Denied { ... }`；
   - **单一规范空花括号规则**：状态机所有 `state` 与 `event` 在语法上均为字段块，因此构造与 `match` 模式**一律带花括号**（即便空字段亦写作 `Order::Event::RequestCancel {}` 或 `Order::Event::RequestCancel { .. }`），与 `struct` 语法及既有 `compiler_e2e.rs` 100% 统一。
3. **`state` 顶层前瞻与可见性非法位置**：
   - `state module ;` 仅允许位于文件首条（否则 `E_MOD_HEADER_POSITION`）；`state machine IDENT { ... }` 解析为 `Item::StateMachine`；`state IDENT { ... }` 解析为 `Item::StateBlock`；
   - 在 `import`、`state module`、`hotfix module`、枚举变体字段或状态机状态/事件字段前写 `pub` / `pub(pkg)` → 直接报 **`E_PARSE_INVALID_VISIBILITY`**。
4. **函数子句顺序**：强制 `-> Ret [reads [...]] uses [...] [requires ...]* [ensures ...]* { ... }`；`reads` 错置 `uses` 后报 `E_PARSE_EXPECTED`。

---

## 3. 多文件模块防火墙与安全包管理器（`src/manifest.rs`、`src/pkg.rs`、`src/sha256.rs`）

### 3.1 目录即模块映射与防碰撞铁律（闭环 M-02 / M-07）

- 包源码根目录固定为 `<pkg_root>/src/`：
  - `kind = "lib"` 必须包含 `src/lib.jian` 作为包根模块；`kind = "app"` 必须包含 `src/main.jian`（可同时包含 `src/lib.jian` 供子模块共享根符号）；
  - `src/lib.jian` 内的符号**唯一挂在包根路径**（本包 `pkg::Sym`，跨包 `<dep>::Sym`）；`src/a/b.jian` 映射到 `pkg::a::b` / `<dep>::a::b`。
- **五条硬性防歧义规则**：
  1. 任意层级出现 `mod.jian` → **`E_MOD_FORBIDDEN_MOD_FILE`**；
  2. 任意子目录命名为 `src/lib/` 或 `src/main/`，或任意目录/文件名（去 `.jian`）不满足 `[a-z][a-z0-9_]*` 或命中关键字/`pkg`/`std`/`self`/`super` → **`E_MOD_INVALID_NAME`**；
  3. 导入路径写作 `pkg::lib::...` / `pkg::main::...` / `<dep>::lib::...` / `<dep>::main::...` → **`E_IMPORT_UNKNOWN_MODULE`**；
  4. 同一目录下存在大小写折叠冲突（如 `Risk.jian` 与 `risk.jian`），或**同时存在 `src/a.jian` 与 `src/a/b.jian` 且 `src/a.jian` 顶层声明了名为 `b` 的符号** → **`E_MOD_PATH_CONFLICT`**（彻底消除 `import pkg::a::b;` 的文件 vs 符号二义性！）；
  5. `entry`/`members`/`path` 规范化越界或目录树内含任意符号链接（`fs::symlink_metadata` 检出 `is_symlink()`）→ **`E_MANIFEST_INVALID_PATH`**。

### 3.2 纯声明式 `Jian.toml`（带精确 `Span`）与确定性 `Jian.lock`（闭环 M-03 / M-09 / M-10 / m-03）

#### 3.2.1 Spanned `Jian.toml` Schema

手写零外部依赖 TOML 子集解析器（支持 `#` 注释、字符串、布尔、整数、字符串数组、内联表、标准子表 `[dependencies.<name>]`），**每个节、键、值均携带精确 1-based `Span { line, col, end_col }`**，确保 `Jian.toml` 诊断、`--format json`、UI 快照与 LSP 红波浪线精准落位：

```toml
[package]
name = "order_engine"             # 必填，[a-z][a-z0-9_]*，禁关键字/pkg/std/self/super
version = "0.2.0"                 # 必填，严格 SemVer MAJOR.MINOR.PATCH
kind = "app"                      # 可选，默认 "app"（"app" | "lib"）
layer = "mixed"                   # 可选，默认 "mixed"（"state" | "hotfix" | "mixed"）
entry = "src/main.jian"           # 可选，默认 app="src/main.jian", lib="src/lib.jian"
deny_duplicate_majors = false     # 可选，默认 false；仅根包生效

[workspace]
members = ["crates/core", "crates/strategy"] # 纯工作区可省略 [package]
deny_duplicate_majors = false     # 纯工作区亦可在 [workspace] 配置此开关

[dependencies]
quant_core = { path = "../quant_core", version = "^1.0.0" }
log_kit = { path = "../log_kit", version = "^1.2.0", allow_effects = ["Console"] }
broker_wrap = { path = "../broker_wrap", version = "^1.0.0", allow_effects = ["broker_api::BrokerIo"] }
shared_math = { git = "https://example.com/shared_math.git", tag = "v1.0.0", version = "^1.0.0" }

[override]
quant_core = { path = "../quant_core_v15", version = "1.5.0" }
```

- **安全与合法性铁律**：
  - 含 `build`、`build_script`、`postinstall`、`preinstall`、`scripts`、`hooks` 等脚本键或节 → **`E_MANIFEST_FORBIDDEN_HOOK`**；
  - 含未知节或未知字段 → **`E_MANIFEST_UNKNOWN_KEY`**；
  - 依赖缺失来源、同时写 `path` 与 `git`、或**被加载依赖的 `[package].name` 与依赖表声明键名不一致** → **`E_MANIFEST_INVALID_DEP`**；
  - 相对 `path` 一律相对于**该 `Jian.toml` 所在目录**解析；
  - `git` URL 必须以 `https://`、`ssh://`、`file://` 或 `git@` 开头（Step 1B 明确拒绝明文 `http://` 与 `-` 开头/含空白控制字符 URL）→ 违者报 **`E_MANIFEST_INVALID_GIT_URL`**；必须显式提供 `tag` 或 `rev` → 缺失报 **`E_MANIFEST_GIT_UNPINNED`**；执行 `git` 强制注入 `GIT_TERMINAL_PROMPT=0`、加 `--` 参数分隔符、**严禁 `--recurse-submodules`**。

#### 3.2.2 纯 Rust SHA-256、工作区共享锁文件与 Git Commit 固化

- `src/sha256.rs`（`#![forbid(unsafe_code)]`）实现 FIPS 180-4 SHA-256，通过 NIST 标准向量单测。
- **`content_sha256` 计算**：遍历 `<pkg_root>/Jian.toml` 与 `<pkg_root>/src/**/*.jian`（遇 symlink 直接报 `E_MANIFEST_INVALID_PATH`），相对路径转 `/` 升序排列，内容 `\r\n -> \n`，喂入 `"FILE <rel_path>\n<byte_len>\n<bytes>\n"`。
- **Workspace 共享根锁文件与根 `vendor/`**：若存在 `[workspace]` 根，整个工作区共用根目录单一 `Jian.lock` 与 `vendor/`；`Jian.lock` 中 `path:` 统一存相对于锁文件根目录的 `/` 规范化相对路径；`git:` 依赖除记录原始 URL 与 `tag`/`rev` 外，**同步固化克隆当刻 `git rev-parse HEAD` 产出的 40 位 `git_commit` SHA**（防上游覆盖篡改 `tag`）：
  ```toml
  lock_version = 1

  [[package]]
  name = "shared_math"
  version = "1.0.0"
  bucket = "1"
  source = "git:https://example.com/shared_math.git#tag=v1.0.0"
  git_commit = "0123456789abcdef0123456789abcdef01234567"
  content_sha256 = "e3b0c442..."
  layer = "mixed"
  required_effects = []
  dependencies = []
  ```
- **缓存优先级与离线/冻结模式**：
  - `vendor/<name>-b<bucket>/` → `path` → `<JIAN_CACHE_DIR|~/.jian/cache>/git/<sha256(url)>/<tag_or_rev>/` →（仅非 `--offline`）浅克隆入缓存；
  - `--offline` 缺失本地包 → **`E_PKG_OFFLINE_MISSING`**；
  - `--frozen` 下锁文件缺失、包图/版本漂移 → **`E_LOCK_OUTDATED`**；任意包 `content_sha256`、`git_commit` 或 `required_effects` 不一致 → **`E_LOCK_HASH_MISMATCH`**。

#### 3.2.3 纯虚拟 `[workspace]` CLI 语义（闭环 M-09）

- 在纯 `[workspace]`（无 `[package]`）根目录运行：
  - `jian check` / `jian lock` / `jian tree` / `jian audit` / `jian vendor`：对全部 `members` 联合构图执行并输出单一根锁文件/报告；
  - `jian compile` / `jian run`：支持 `-p <member>` / `--package <member>` 选中目标成员；若省略 `-p`，当工作区恰有 **1 个** `kind = "app"` 成员时自动选中，0 个 `app` 报 **`E_NO_MAIN`**，`>= 2` 个 `app` 报 **`E_WORKSPACE_AMBIGUOUS_TARGET`**。

### 3.3 菱形依赖解析（MVS + 同版本异哈希防御 + `[override]` 明确语义）（闭环 M-03）

1. **兼容桶 `CompatBucket`**：`major >= 1` 按 `Bucket::Major(major)` 分桶；`0.y.z` 按 `Bucket::ZeroMinor(y)` 分桶（避免 `^0.2.0` 与 `^0.3.0` 误合并）。包图节点以 `PkgKey = (name, bucket)` 分组。
2. **同兼容桶 MVS 收敛与安全裁决**：
   - **情形 A（根 `[override]` 命中该兼容桶）**：`[override]` 作为架构师显式强压补丁，接管该兼容桶的唯一源——校验 `[override]` 目标包本身属于**同一兼容桶**且 `package.name` 匹配，允许覆盖下游同桶内的子约束冲突（如将 `B -> A =1.2.0` 与 `C -> A =1.3.0` 统一强压至同桶 `A 1.5.0`）；若 `[override]` 目标跨桶（如拿 `2.0.0` 压桶 `1`），仍报 **`E_PKG_VERSION_CONFLICT`**；
   - **情形 B（无 `[override]`）**：对指向同一 `(name, bucket)` 的全部边，先验证各源实际版本满足对应边约束；再在候选源中按 Go 式 MVS 选取满足所有边约束的**最小可行版本 `v*`**；
   - **同版本异哈希硬防线**：若同桶多个不同来源给出了相同目标版本 `v*` 但 **`content_sha256` 不同**（且无根 `[override]` 裁决），立即报 **`E_PKG_VERSION_CONFLICT`**，杜绝遍历顺序非确定性与同名源码投毒！若无任何候选源同时满足全部边约束（如 `=1.2.0` 撞 `=1.3.0`），同样报 **`E_PKG_VERSION_CONFLICT`**。
3. **跨兼容桶三层裁决**：
   - **冷状态独占红线**：只要同名包 `foo` 的所有跨桶实例中**任意一个**满足 `layer == "state"` 或其源码中含任意 `state module;` / `state <Name>` 声明（哪怕来自 `layer = "mixed"` 或传递依赖），无条件报 **`E_PKG_DUPLICATE_STATE_MAJOR`**；
   - **根严管开关**：若根包或根 `[workspace]` 开启 `deny_duplicate_majors = true`，任意跨桶重复包报 **`E_PKG_DUPLICATE_MAJOR`**；
   - **默认隔离共存**：分配独立 `PkgId(idx)`，跨 `pub` 接口撞车时报 `E_TYPE_MISMATCH` 且类型展示强制附带包名与精确版本号（`foo@1.2.0::Tok` vs `foo@2.0.0::Tok`）。
4. **双层 DAG**：包图环报 **`E_PKG_CYCLE`**，同包模块图环报 **`E_MOD_CYCLE`**。

### 3.4 可见性、导入解析、单位后缀隔离与限定身份 `allow_effects`（闭环 C-06 / M-06 / M-07）

1. **导入解析与伴生符号**：
   - `import` 首段必为 `pkg` 或本包 `[dependencies]` 直接声明的依赖名（否则 **`E_IMPORT_UNDECLARED_DEP`**）；
   - `import a::b::c;` 得益于 §3.1 禁同路径文件/符号冲突，确定性判定为模块 `a/b/c.jian` 或模块 `a/b.jian` 的公开项 `c`；
   - 导入 `state machine Order`（含 `as Ord`）自动带入伴生类型 `Order::Event` / `Order::Error`（或 `Ord::Event` / `Ord::Error`）；
   - 缺失模块报 `E_IMPORT_UNKNOWN_MODULE`，缺失符号报 `E_IMPORT_UNKNOWN_SYMBOL`，越权访问报 `E_VISIBILITY_ITEM`，名称冲突报 `E_IMPORT_NAME_CONFLICT`。
2. **字段可见性与模式 `..` 规则（闭环 M-06）**：
   - 读、写、字面量构造、模式显式点名不可见字段（含 `Foo { priv_f: _ }`）均报 **`E_VISIBILITY_FIELD`**；
   - 模式解构使用 `Foo { pub_f, .. }` 省略不可见字段**合法**。
3. **完整 `E_VISIBILITY_LEAK` 矩阵（闭环 M-06）**：
   - 递归检查全部 6 类用户顶层声明：`Struct`、`StateBlock`、`Enum`、`StateMachine`（含 `::Event`/`::Error`）、**自定义 `Unit`**、**用户 `Effect`**；
   - 检查位置：`fn` 参数/返回值/`reads`/`uses`、`struct`/`state` 字段（以字段有效对外可见性 `min(container_vis, field_vis)` 为泄露基准）、`enum` 变体字段、`state machine` 状态/事件字段、`effect` 方法参数/返回值。
4. **自定义 `unit` 后缀显式激活（闭环 M-07）**：
   - `import pkg::a;`（模块别名）**不**隐式激活 `a` 内自定义 `unit` 的字面量后缀（仍可通过 `a::Tick::from_raw(...)`、`0` 与算术使用）；
   - 唯有显式导入单位符号（`import pkg::a::Tick;` / `import pkg::a::{ Tick as T };`）时，其 `suffix` 在导入模块生效；同模块激活两同后缀单位报 `E_DUP_UNIT_SUFFIX`。
5. **效应全局身份与防冒名 `allow_effects`（闭环 C-06）**：
   - **保留系统效应名**：`Console`（内置，任何模块重定义均报 `E_DUP_EFFECT`）与 5 个高危系统能力名 `{"Fs", "Process", "Net", "RawSocket", "UnsafeHost"}`（在非 `hotfix` 模块声明时均自动标记 `is_forbidden_in_hotfix = true`，其规范效应标识为裸名 `"Console"` / `"Fs"` 等）；
   - **用户自定义效应**：每个用户 `effect` 拥有全局唯一 `EffectId = (PkgId, ModId, def_name)`；在 `Jian.lock` 的 `required_effects` 与 `Jian.toml` 的 `allow_effects` 中，其规范效应标识统一为 **`"<origin_pkg>::<EffectName>"`**（若存在同包跨桶共存则为 `"<origin_pkg>@<bucket>::<EffectName>"`），彻底封死第三方包声明同名假 `effect` 冒名顶替！
   - 拓扑自底向上聚合 `pkg_required_effects(P)`（使用规范效应标识集合）；消费方 `P` 对直接依赖 `D` 缺失任意 `eff ∈ pkg_required_effects(D)` 时，在 `P` 的 `Jian.toml` 对应依赖 `Span` 处报 **`E_PKG_UNDECLARED_EFFECT`**。

---

## 4. `state module` / `hotfix module` 冷热隔离与 `StateView<S>`（闭环 C-02 / C-03 / M-04 / m-01）

### 4.1 冷热防火墙规则全表

| 约束规则 | 触发条件 | 诊断码 |
| :--- | :--- | :--- |
| **包层默认继承与冲突（R2-M01 闭环）** | 包 `Jian.toml` 决定包内无头模块的默认 `ModuleKind`：`layer = "hotfix"` 下无头文件默认归为 `ModuleKind::Hotfix`，`layer = "state"` 下无头文件默认归为 `ModuleKind::State`，仅 `layer = "mixed"` 或单文件模式下无头文件为 `ModuleKind::Normal`；显式头与包层矛盾（`layer = "state"` 含 `hotfix module;` 或 `layer = "hotfix"` 含 `state module;`）即报错 | `E_PKG_LAYER_MISMATCH` |
| **冷禁依热（传递闭包 · R2-M01 闭环）** | `layer = "state"` 包依赖含热模块/热层的包，或在模块 `import` DAG / 包图上从任意 `State` 模块**直接或间接（经 `Normal` 模块跳板）**可达任意 `Hotfix` 模块 | `E_STATE_DEPENDS_ON_HOTFIX` |
| **热模块禁存与禁持有冷态（C-02 / R2-m01 闭环）** | `hotfix module;` 中：① 声明 `state <Name>` 或 `state machine`；② 构造 `state <Name> { ... }` 或状态机初态；③ 在形参、局部绑定、返回值、结构/枚举字段或表达式中按值持有 `Ty::StateBlock` 或 `Ty::StateMachine`（含嵌套；**根植于 `StateView<S>` 的只读借用位左值投影如 `v.order.is_terminal()`、只读 `match v.order`、`v.sub_state.px`、`v.sub_state.as_view()` 除外**）；④ 调用 `.step()` 推进状态机 | `E_HOTFIX_STATEFUL`（分子键 `.decl` / `.construct` / `.direct_value` / `.sm_step`） |
| **热模块禁高危效应（C-06 闭环）** | `hotfix module;` 中声明、导入使用或传递调用高危保留系统效应 `{"Fs", "Process", "Net", "RawSocket", "UnsafeHost"}`（按 `EffectDef` 原始定义判定，免疫 `import ... as` 别名与跨函数间接调用） | `E_HOTFIX_FORBIDDEN_EFFECT` |

> **热模块合法交互闭环**：`hotfix module;` 仅能通过 `StateView<S>` + `reads [S]` 只读观测冷态及其内部状态机（`.is_terminal()`、只读 `match v.order { ... }`），并可构造/返回纯值 `Order::Event` 命令交由 `state module` 冷核执行 `.step(ev)`。

### 4.2 冷态结构块 `state <Name> { ... }` 零堆穿透检查（闭环 C-03）

- 仅允许在 `state module;` 或 `Normal` 模块声明与字面量构造（受字段可见性约束）；
- `src/types.rs` 新增记忆化 `O(V + E)` 谓词 `Ty::contains_non_cold_heap_or_view(&self, structs, enums, state_blocks, state_machines) -> bool`，**完整递归穿透**：
  - `Struct`（全部字段）、`Enum`（全部元组与结构体变体字段）、`StateBlock`（全部字段）、**`StateMachine`（全部 `StateDecl` 字段）**、`Option`、`Result`、`Array`、`RingBuf`；
  - 凡可达 `Ty::Str | Ty::Slice(_) | Ty::StateView(_)`，一律报 **`E_STATE_NON_COLD_FIELD`**；并叠加无递归（`E_RECURSIVE_TYPE`）与 `<= 256 KB` 静态尺寸检查（`E_TYPE_TOO_LARGE`）。

### 4.3 `StateView<S>` 嵌套投影、只读规则与诊断优先级（闭环 M-04 / m-01）

1. **严格类型与 `reads [...]` 契约**：
   - `StateView<T>` 与 `reads [T]` 的 `T` 必须解析为 `Ty::StateBlock`（否则 `E_STATE_VIEW_NON_STATE`）；重复项报 `E_DUP_READS_STATE`；
   - 函数形参含 `StateView<S>`，或直接/间接调用声明 `reads [S]` 的函数，均须在自身 `reads [...]` 中显式列出 `S`（缺失报 `E_READS_VIOLATION`）。
2. **与 `Slice<T>` 统一的 `NonEscapingView` 边界（严格区分 `Option` 放行）**：
   - `Slice<T>` 保持 Step 1A 规则（允许单层 `Option<Slice<T>>` 作局部 `let`）；
   - **`StateView<S>` 更严格**：仅允许裸 `StateView<S>` 作形参或局部 `let` 绑定，**禁止 `Option<StateView<S>>`、`Result<StateView<S>, _>`、返回值、任何复合字段/容器元素、以及越出源根变量 `VarId` 词法作用域** → 违者报 **`E_STATE_VIEW_ESCAPE`**。
3. **穿越 `StateView<S>` 的合法只读投影（含嵌套 `StateBlock`）**：
   - 允许读取 Value-Copy 字段（`v.cash`、`v.sub_state.px`）、只读容器操作（`v.arr.len()` / `.get(i)` / `.as_slice()` / `.slice(s, e)` / `v.rb.len()` / `.get(i)` / `.last()` / `for x in v.arr` / `for x in v.rb`）、状态机只读操作（`v.order.is_terminal()`、只读 `match v.order { ... }`）；
   - **嵌套子冷态投影**：禁止直接按值取 `v.sub_state`（报 `E_STATE_VIEW_IMMUTABLE`），允许调用 **`v.sub_state.as_view() -> StateView<SubState>`**（其根集合与词法边界继承自 `v`；若将其传给声明 `reads [SubState]` 的函数，当前函数须显式声明 `reads [OuterState, SubState]`）；
   - 从 `v.arr.as_slice()` 派生的 `Slice<T>` 继承 `v` 的根集合 `VarId` 与词法边界（含形参 `v` 的 `scope_depth = 0`，仍不可作为返回值逃逸）。
4. **诊断优先级确定性规约（闭环 m-01）**：
   - 任何穿越 `StateView<S>` 的写/变/移操作（含 `v.cash = 0_nt;`、`v.arr[0] = 1;`、`v.rb.push_overwrite(1);`、`v.order.step(ev);`、`let sub = v.sub_state;`）**优先报 `E_STATE_VIEW_IMMUTABLE`**（先于通用 `E_ASSIGN_IMMUTABLE`）；
   - 在视图活跃期对根变量执行修改操作时：按活跃冲突来源分派——先查活跃 `StateView` 报 **`E_STATE_VIEW_ALIAS_MUTATION`**，否则查活跃 `Slice` 报 **`E_SLICE_ALIAS_MUTATION`**；若执行的是消费式移动操作，统一报 **`E_MOVE_WHILE_BORROWED`**。

---

## 5. 一等 `state machine` 类型化与默认 Move 健全性（闭环 C-01 / C-04 / C-05 / M-05 / M-08 / M-11 / m-04）

### 5.1 `state machine` 一等类型与穷尽匹配

- 保留内部名称校验：状态与事件名不得为 `Event` 或 `Error`（`E_SM_RESERVED_NAME`）；
- 类型命名空间：`Order`（`MoveLinear`）、`Order::Event`（按字段组合推导 `OwnershipKind`）、`Order::Error`（`ValueCopy`，三变体字段均为 `Str`：`Denied { state: Str, event: Str }`、`TerminalState { state: Str }`、`NoMatchingGuard { state: Str, event: Str }`）；
- **操作约束**：仅可构造唯一 `initial state`（构造非初态报 `E_SM_NON_INITIAL_CONSTRUCT`）；`.step(ev)` 消费 `self` 返回 `Result<Order, Order::Error>`；`.is_terminal()` 只读借用；`.clone()` 报 `E_SM_NOT_CLONEABLE`；**`Array<T, N>`、`Slice<T>`、`RingBuf<T, N>` 只要元素满足 `T.ownership_kind() == OwnershipKind::MoveLinear`（包括裸 `Order` 以及 `Option<Order>`、`OrderWrap` 等一切含状态机的复合类型），一律禁止装入容器（`E_SM_IN_CONTAINER_FORBIDDEN`，闭环 R2-M02）**；
- **`checker_pat.rs` 穷尽性扩展（闭环 M-11）**：`finite_ctors` 完整支持 `Ty::StateMachine`（要求覆盖**全部声明 `states`**，不受 `W_SM_UNREACHABLE_STATE` 缩减）、`Ty::StateMachineEvent`（全部声明 `events`）、`Ty::StateMachineError`（固定 3 变体）与 `Ty::StateBlock`（单一构造器）。

### 5.2 三档所有权分类 `OwnershipKind`（闭环 C-01，确保 Step 1A 83 测试 100% 零破坏）

遵循 Rust 原生 `[T; N]: Copy where T: Copy` 原则，严格区分 Jian 语言语义的 `OwnershipKind` 与 Rust 后端优化谓词 `is_rust_copy()`：

| Jian `OwnershipKind` | 精确类型成员 | Jian 读/传参语义 | 支持 `.clone()`? | Rust 后端读变量生成（闭环 m-04） |
| :--- | :--- | :--- | :---: | :--- |
| **`ValueCopy`** | `Unit`、`Bool`、`I8..I128`、`U8..U64`、`Fixed`、`Bps`、`FixedStr<N>`、`Str`、`Slice<T>`、`StateView<S>`、`StateMachineError`、`Never`；**元素为 `ValueCopy` 的 `Array<T, N>`**；全部成员均为 `ValueCopy` 的 `Struct` / `Enum` / `Option` / `Result` / `StateMachineEvent` | 透明值语义，不触发 Move 失效 | 是 | 若 `is_rust_copy()` 直接拷贝；若 `!is_rust_copy()`（如 `Str`、`Order::Error`、含 `Str` 复合类型）**继续自动发 `.clone()`** |
| **`MoveCloneable`** | **`RingBuf<T, N>`**、不含 `StateMachine` 的 **`StateBlock`**；元素为 `MoveCloneable` 的 `Array<T, N>`；含至少一个 `MoveCloneable` 且不含 `MoveLinear` 的 `Struct` / `Enum` / `Option` / `Result` / `StateMachineEvent` | **默认 Move**（消费后源变量失效） | **是（显式 `.clone()`）** | **绝不自动发 `.clone()`**，消费位直接 Move；仅用户显式写 `.clone()` 时发 `.clone()` |
| **`MoveLinear`** | **`StateMachine`**；含至少一个 `MoveLinear` 的 `Struct` / `Enum` / `StateBlock` / `Option` / `Result` / `StateMachineEvent` | **默认 Move（严格线性）** | **否（`E_SM_NOT_CLONEABLE`）** | 派生移除 `Clone`，消费位直接 Move，由 `rustc -D warnings` 独立复核线性所有权 |

> **Step 1A 83 组既有测试兼容性核实**：
> - `tests/step1a_quant_core_parity.rs` 中的 `CnHolidayCalendar` / `SessionSchedule` / `CompositeSessionSchedule` 均为纯 `ValueCopy` 元素构成的定长 `Array`，仍属 `ValueCopy`，**零改动 100% 通过**；
> - `tests/step1a_match_containers_slice.rs` 中全部 `RingBuf` 用例仅做借用调用（`push_overwrite`/`for`/`==`/`get`/`len`），**零改动 100% 通过**；
> - 仅 `tests/compiler_e2e.rs` 中测试生成的 Rust 胶水代码（L115 `s0.clone().step(...)` 与 `FuturesOrderError` 字符串字段比较）同步适配无 `Clone` 的 `FuturesOrderState` 与 `String` 字段。

### 5.3 控制流敏感 Move 检查器（闭环 C-04 / M-05）

每个局部绑定与形参 `VarId` 维护 `MoveState::{ Live, Moved(Span), MaybeMoved(Span) }`：
1. **消费位置（`Live -> Moved(span)`）**：`let x = v;`、`let _ = v;`（显式视作消费，防绕过）、函数实参、`.step(ev)`、构造字面量、`return v;`、`v?`、含 Move 绑定的 `match v`。对 `Moved`/`MaybeMoved` 读取/借用/移动报 **`E_USE_AFTER_MOVE`**。
2. **只读借用位置（要求 `Live`，保持 `Live`）**：`==`/`!=`、`.len()`/`.cap()`/`.is_empty()`/`.is_full()`/`.get(i)`/`.last()`/`.as_slice()`/`.slice()`/`.as_view()`/`.is_terminal()`/`.clone()`、只读 `match`、读 Move 复合体的 `ValueCopy` 字段。
3. **赋值求值顺序与重赋复活（闭环 M-05.2）**：
   - `Stmt::Assign` 严格按 Rust 顺序**先检查 RHS**，再检查 LHS：
     - 若 LHS 为裸可变变量 `x = rhs`（无活跃视图冻结）：将 `x` 复活为 `Live`（支持 `x = f(x);` 链式更新）；
     - 若 LHS 为投影路径（`s.f = rhs;` 或 `a[i] = rhs;`）：**检查完 RHS 后必须复核根变量 `s`/`a` 此刻仍为 `Live`**（彻底拦截 `s.f = consume(s);` 且部分赋值不复活已移动变量！）。
4. **方法接收者与只读 `match` 冻结（闭环 M-05.3 / M-05.4）**：
   - 检查方法调用实参 `args` 期间，将接收者根变量 `VarId` 压入 `temp_frozen_roots`（拦截 `rb.try_push(consume(rb))` → **`E_MOVE_WHILE_BORROWED`**）；
   - 检查只读 `match`（`!consumes_scrutinee`）各分支体期间，将 `scrutinee` 根变量 `VarId` 压入 `temp_frozen_roots`（拦截分支内 `sm = other;` 或 `sm.step(ev)` → **`E_MOVE_WHILE_BORROWED`** / **`E_SLICE_ALIAS_MUTATION`**）。
5. **契约与状态机转移规则线性检查（闭环 C-04 / M-05.1）**：
   - **`requires` 与 `ensures` 纯契约内严禁消费任何 Move 变量/形参** → 报 **`E_MOVE_IN_CONTRACT`**；此外若 Move 形参在函数体任意 `return` 路径被消费而 `ensures` 引用该形参 → 报 **`E_ENSURES_MOVED_PARAM`**；
   - **`state machine` 的 `when` 守卫内严禁消费 `state.<f>` 或 `event.<f>`** → 报 **`E_MOVE_IN_GUARD`**；
   - **单条 `on S + E -> T { ... }` 的 `field_inits`**：为每个 `state.<f>` 和 `event.<f>` 建独立虚拟 Move 槽位，同一 Move 字段至多消费 1 次（二次消费报 `E_USE_AFTER_MOVE`，部分移出报 `E_PARTIAL_MOVE_FORBIDDEN`）。
6. **禁止不安全移出与控制流合并（闭环 R2-M02）**：
   - `E_PARTIAL_MOVE_FORBIDDEN` 与 `E_MOVE_OUT_OF_CONTAINER` **仅在消费位置触发**；只读借用位（如 `holder.rb.len()`、`holder.rb.clone()`、`arr_of_rbs[0].len()`、`arr_of_rbs[0].clone()`、`v.order.is_terminal()`）合法放行；
   - 消费位从字段移出 Move 值（含 `holder.opt_order?`、`let _ = holder.order;`）→ **`E_PARTIAL_MOVE_FORBIDDEN`**；
   - 消费位通过容器下标/迭代移出 Move 元素，以及对元素为 `MoveCloneable` 的 `Array`/`Slice`/`RingBuf` 调用按值隐式复制元素的 `.get(i)` / `.last()` → **`E_MOVE_OUT_OF_CONTAINER`**（真正转移所有权而非克隆的 `RingBuf::pop_front()` 与 `RingBuf::push_overwrite()` 正常放行）；`[expr; N]`（`N >= 2`）含 Move 表达式 → **`E_MOVE_IN_ARRAY_REPEAT`**；活跃视图/`for` 冻结期间移动源变量 → **`E_MOVE_WHILE_BORROWED`**；
   - `if`/`match` 仅合并非发散分支；`&&`/`||` RHS 移动合并为 `MaybeMoved`；`for` 循环体外层 Move 变量在回边/`continue` 处未重赋报 **`E_USE_AFTER_MOVE_IN_LOOP`**，`break` 路径移动合并为循环后 `MaybeMoved`。

### 5.4 Rust 临时后端（Edition 2015/2021 无关）与零碰撞多包生成（闭环 C-05 / M-08 / m-04）

1. **Edition 2015/2021 无关的只读 `match` 降级（闭环 C-05）**：
   - 对 `ValueCopy` 的 `scrutinee`：直接生成 `match (scrutinee) { ... }`（若为 `!is_rust_copy()` 变量则自动 `.clone()`）；
   - 对 `MoveCloneable` / `MoveLinear` 的**只读 `match`**：生成 `match &(scrutinee) { ... }`，每条备选模式最外层包裹 `&(<pat>)`（通配 `_` 直接写 `_`），内部所有变量绑定统一发射 `ref <ident>`，并在分支体开头按类型生成值重绑：
     - `is_rust_copy()` → `let <ident> = *<ident>;`
     - `!is_rust_copy()`（如 `Str`、`Order::Error`、含 `Str` 结构）→ `let <ident> = <ident>.clone();`
   - 该方案不依赖 Rust 2018+ Match Ergonomics，在裸 `rustc -D warnings`（Edition 2015）与 `--edition=2021` 下均 100% 零警告通过！
2. **丢弃绑定与状态机字段生成（闭环 C-04 / M-05.6 / R2-m02）**：
   - `let _: MoveTy = expr;` 生成全限定 **`std::mem::drop::<RustTy>(expr);`**（使 Rust 真正消费 `expr` 且免疫用户自定义 `fn drop` 遮蔽）；
   - `ExprKind::StateField`/`EventField` 在 `Move` 消费位直接发 `__s_f`/`__e_f`（绝不发 `.clone()`），`ValueCopy` + `!is_rust_copy()` 发 `.clone()`；
   - `{Name}State` 移除 `#[derive(Clone)]`（含状态机的 `Struct`/`Enum`/`StateBlock` 同步跳过 `Clone`），`{Name}Error` 字段统一为 `std::string::String`。
3. **多文件 / 多包零碰撞命名空间与全局 `EffectId`（闭环 M-08）**：
   - 多包模式采用分命名空间前缀：类型 `__j_p<p>_m<m>_t__<name>`、函数 `__j_p<p>_m<m>_f__<name>`、效应 trait `__j_p<p>_m<m>_e__<name>`、状态机三联枚举 `__j_p<p>_m<m>_sm_s__<name>` / `_sm_e__` / `_sm_err__`（彻底杜绝 `state machine Order` 与 `struct OrderState` 碰撞）；
   - 效应形参一律按全局 `EffectId` 生成 `__eff_Console` 或 `__eff_p<p>_m<m>__<def_name>`（完全免疫 `import ... as` 别名）；
   - 唯有目标根包 `entry` 模块中的 `fn main` 生成 `fn jian_main(...)` + `fn main()`，非入口模块的 `fn main` 按普通函数加前缀修饰。

---

## 6. 新增诊断码完整清册（精确总计：55 个独立诊断码，闭环 m-01）

> 全部 55 个新增诊断码及子键将成对登记至 `locales/zh.messages` 与 `locales/en.messages`，同步更新 `ui.usage` 至 `v0.2.0`（加入 `<工程目录|Jian.toml>`、`-p`/`--offline`/`--frozen` 与 `lock`/`tree`/`audit`/`vendor` 子命令），由 `zh_and_en_catalogs_have_exact_key_parity` 单测强约束。

| 分组（计数） | 精确诊断码清单 |
| :--- | :--- |
| **清单、工作区与包图（17 个）** | `E_MANIFEST_PARSE`、`E_MANIFEST_UNKNOWN_KEY`、`E_MANIFEST_FORBIDDEN_HOOK`、`E_MANIFEST_INVALID_PATH`、`E_MANIFEST_INVALID_DEP`、`E_MANIFEST_INVALID_VERSION`、`E_MANIFEST_INVALID_GIT_URL`、`E_MANIFEST_GIT_UNPINNED`、`E_WORKSPACE_AMBIGUOUS_TARGET`、`E_PKG_CYCLE`、`E_PKG_VERSION_CONFLICT`、`E_PKG_DUPLICATE_MAJOR`、`E_PKG_DUPLICATE_STATE_MAJOR`、`E_PKG_UNDECLARED_EFFECT`、`E_PKG_OFFLINE_MISSING`、`E_LOCK_OUTDATED`、`E_LOCK_HASH_MISMATCH` |
| **模块防火墙与可见性（14 个）** | `E_MOD_FORBIDDEN_MOD_FILE`、`E_MOD_INVALID_NAME`、`E_MOD_PATH_CONFLICT`、`E_MOD_HEADER_POSITION`、`E_MOD_CYCLE`、`E_PARSE_INVALID_VISIBILITY`、`E_IMPORT_WILDCARD_FORBIDDEN`、`E_IMPORT_UNDECLARED_DEP`、`E_IMPORT_UNKNOWN_MODULE`、`E_IMPORT_UNKNOWN_SYMBOL`、`E_IMPORT_NAME_CONFLICT`、`E_VISIBILITY_ITEM`、`E_VISIBILITY_FIELD`、`E_VISIBILITY_LEAK` |
| **冷热隔离与 `StateView`（11 个）** | `E_PKG_LAYER_MISMATCH`、`E_STATE_DEPENDS_ON_HOTFIX`、`E_HOTFIX_STATEFUL`、`E_HOTFIX_FORBIDDEN_EFFECT`、`E_STATE_NON_COLD_FIELD`、`E_STATE_VIEW_NON_STATE`、`E_STATE_VIEW_ESCAPE`、`E_STATE_VIEW_IMMUTABLE`、`E_STATE_VIEW_ALIAS_MUTATION`、`E_READS_VIOLATION`、`E_DUP_READS_STATE` |
| **一等状态机与 Move（13 个）** | `E_SM_RESERVED_NAME`、`E_SM_NON_INITIAL_CONSTRUCT`、`E_SM_NOT_CLONEABLE`、`E_SM_IN_CONTAINER_FORBIDDEN`、`E_USE_AFTER_MOVE`、`E_USE_AFTER_MOVE_IN_LOOP`、`E_PARTIAL_MOVE_FORBIDDEN`、`E_MOVE_OUT_OF_CONTAINER`、`E_MOVE_IN_ARRAY_REPEAT`、`E_MOVE_WHILE_BORROWED`、`E_MOVE_IN_GUARD`、`E_MOVE_IN_CONTRACT`、`E_ENSURES_MOVED_PARAM` |

**校验合计**：`17 + 14 + 11 + 13 = 55` 个独立新增诊断码（零误差）。

---

## 7. L1 `tests/ui/` 跨平台黄金快照测试网设计（闭环 T6 缺口）

### 7.1 零依赖快照驱动与 Windows/Linux 路径归一化铁律（`tests/ui_harness.rs`）

- **目录结构**：
  - `tests/ui/pass/*.jian`（0 错误，可选 `.zh.stderr`/`.en.stderr` 锁死告警）；
  - `tests/ui/fail/*.jian` + `.zh.stderr` + `.en.stderr`；
  - `tests/ui/projects/<case>/`（含 `Jian.toml` + `src/...` + 可选 `deps/...` + `expected.pass` 或 `expected.{zh,en}.stderr`）。
- **跨平台确定性归一化管线（顺序固定，杜绝 Windows UNC 与盘符大小写炸 CI）**：
  1. 将全部 `\r\n` 归一化为 `\n`；
  2. 先剥离 Windows `canonicalize()` 产生的 UNC 前缀 `\\?\` 与 `//?/`，再将全部反斜杠 `\` 统一为 `/`；
  3. 对测试根路径与用例工程根路径分别执行同样规范化，并在 Windows 上采用**不区分大小写前缀匹配**将其替换为 `<ROOT>/`（Linux/macOS 精确前缀替换）；
  4. **严禁快照中出现 OS 本地化 `io::Error` 原文或临时目录随机 PID/时间戳后缀**（全部 UI 用例在确定性相对路径或固定规范化前缀下执行，所有编译器诊断均经 `locales/{zh,en}.messages` 渲染）；
  5. 默认严格比对；设置 `UPDATE_UI_SNAPSHOTS=1` 时自动覆写快照并打印醒目提示（CI 中严禁设置）。
- **发版覆盖率门禁衔接**：`tests/ui_harness.rs` 纳入 `cargo test` 与 `.github/workflows/coverage.yml`（`cargo llvm-cov`），配合 `AGENTS.md` §6 红线（全仓 `>= 80%`、核心模块 `>= 85%`）。

---

## 8. 完整测试用例规格矩阵（精确总计：79 组核心测试 + >= 65 例双语 UI 快照）

### T1：清单解析、SHA-256、包图、菱形依赖与安全（20 组 · `tests/step1b_manifest_pkg.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T1-01` | 纯 Rust `sha256` NIST 标准向量（`""`、`"abc"`、长串、`CRLF/LF` 包哈希一致） | 与 FIPS 180-4 字节一致 |
| `T1-02` | 合法 `Jian.toml`（含 Spanned 错误行列验证）与 `jian lock` | 生成确定性 `Jian.lock`，二次生成字节一致，错误 `Span` 精确到行列 |
| `T1-03` | `Jian.toml` 含 `postinstall` / `build` / 未知字段 / 越界 `entry = "../x.jian"` | 分别精准拦截 `E_MANIFEST_FORBIDDEN_HOOK`、`E_MANIFEST_UNKNOWN_KEY`、`E_MANIFEST_INVALID_PATH` |
| `T1-04` | `git` URL 注入（`--upload-pack=calc.exe`、明文 `http://`）与未锁 `tag`/`rev` | 分别拦截 `E_MANIFEST_INVALID_GIT_URL`、`E_MANIFEST_GIT_UNPINNED` |
| `T1-05` | 本地 `file://` 裸 Git 仓库真实浅克隆（隔离 `JIAN_CACHE_DIR`）+ `git_commit` 40 位 SHA 锁定 | 首次拉取入缓存并写入 `git_commit`；二次 `--offline` 0 联网通过 |
| `T1-06` | `--offline` 下缺失缓存与 `vendor/` | 拦截 `E_PKG_OFFLINE_MISSING` |
| `T1-07` | `jian vendor` 离线打包 + 删除原上游路径 + `--offline --frozen` 编译运行 | 100% 离线编译运行通过 |
| `T1-08` | `--frozen` 下篡改依赖源文件内容、篡改 Git tag 指向、或改动 `Jian.toml` | 分别拦截 `E_LOCK_HASH_MISMATCH`、`E_LOCK_OUTDATED` |
| `T1-09` | 包间直接环与三元间接环（`A -> B -> C -> A`） | 拦截 `E_PKG_CYCLE` 并含完整环路包名 |
| `T1-10` | 菱形依赖同主版本 MVS 收敛（`B -> A ^1.2.0`、`C -> A ^1.5.0`，提供 `1.5.0`） | 收敛为唯一 `A 1.5.0`，跨模块共享同一 `A::Type` 实跑通过 |
| `T1-11` | 菱形依赖冲突（`B -> A =1.2.0`、`C -> A =1.3.0`）与根 `[override]` 同桶强压（`A 1.5.0` 通过 vs 跨桶 `A 2.0.0` 仍拒） | 无 override 报 `E_PKG_VERSION_CONFLICT`；同桶 override 通过；跨桶 override 报 `E_PKG_VERSION_CONFLICT` |
| `T1-12` | `0.x` 兼容桶隔离（`^0.2.0` 与 `^0.3.0` 不得错误合并，`^0.2.1` 与 `^0.2.5` 收敛至 `0.2.5`） | 兼容桶分治准确无误 |
| `T1-13` | 跨兼容桶私有实现共存（`B` 内部用 `A 1.0`，`C` 内部用 `A 2.0`） | 编译与实跑通过，`jian tree --duplicates` 精确报告双版本链路 |
| `T1-14` | 跨兼容桶 `pub` 接口撞车（`B` 返回 `A@1.0.0::Tok`，`C` 期望 `A@2.0.0::Tok`） | 拦截 `E_TYPE_MISMATCH` 且报错含 `a@1.0.0::Tok` 与 `a@2.0.0::Tok` |
| `T1-15` | 含 `state module` 冷状态包双主版本共存（含 `mixed` 间接传递引入） | 无条件拦截 `E_PKG_DUPLICATE_STATE_MAJOR` |
| `T1-16` | 根包/根 `[workspace]` 开启 `deny_duplicate_majors = true` 拦截非冷态双主版本 | 拦截 `E_PKG_DUPLICATE_MAJOR` |
| `T1-17` | 包级效应防火墙（内置 `Console` 与用户限定效应 `broker_api::BrokerIo`；验证同名假 `evil_pkg::BrokerIo` 无法冒名顶替！） | 未放权与冒名顶替均报 `E_PKG_UNDECLARED_EFFECT`；按精确限定名放权后通过 |
| `T1-18` | `jian audit` 输出整棵依赖树的冷热层级与限定效应清单 | 精确列出每个包的 `layer` 与排序后的规范 `required_effects` |
| `T1-19` | **同版本异哈希源冲突与包名伪造反例**（两本地源均称 `foo 1.2.0` 但哈希不同；`foo = { path = "../bar" }` 但目标 `name = "evil"`） | 分别拦截 `E_PKG_VERSION_CONFLICT`、`E_MANIFEST_INVALID_DEP` |
| `T1-20` | **符号链接逃逸拦截**（包 `src/` 内含指向包外文件的 symlink） | `check` / `lock` / `vendor` 均拦截 `E_MANIFEST_INVALID_PATH` |

### T2：模块防火墙、路径与可见性（14 组 · `tests/step1b_modules_visibility.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T2-01` | 目录即模块正例（`src/main.jian` + `src/lib.jian` + `src/math/fixed.jian` + 跨包子模块 `import dep::math::fixed::calc;`） | 符号导入、别名导入、模块别名调用全部端到端实跑通过 |
| `T2-02` | `src/risk/mod.jian`、`src/lib/x.jian`、`src/main/x.jian`、非法文件名、大小写冲突、同路径 `src/a.jian` 声明 `b` 撞 `src/a/b.jian` | 分别拦截 `E_MOD_FORBIDDEN_MOD_FILE`、`E_MOD_INVALID_NAME`、`E_MOD_PATH_CONFLICT` |
| `T2-03` | `import pkg::math::*;`、`import pkg::math::{ * };` 与冗余 `import pkg::lib::x;` | 分别拦截 `E_IMPORT_WILDCARD_FORBIDDEN`、`E_IMPORT_UNKNOWN_MODULE` |
| `T2-04` | 同包模块直接/间接循环导入（`a -> b -> a`） | 拦截 `E_MOD_CYCLE` |
| `T2-05` | 幽灵依赖拦截（`App -> LibA -> LibB`，`App` 未声明 `LibB` 却 `import lib_b::f;`） | 拦截 `E_IMPORT_UNDECLARED_DEP` |
| `T2-06` | 三档顶层可见性（私有、`pub(pkg)`、`pub`） | 越权报 `E_VISIBILITY_ITEM`，合法访问实跑通过 |
| `T2-07` | 三档结构体/冷态字段可见性（读、写、字面量构造、模式解构 4 路径） | 跨边界触碰不可见字段全报 `E_VISIBILITY_FIELD` |
| `T2-08` | 基础可见性泄露（`pub fn` 参数/返回值、`pub struct` 公开字段、`pub enum` 变体、`pub state machine` 字段引用窄可见性类型） | 全部拦截 `E_VISIBILITY_LEAK` |
| `T2-09` | 导入名冲突（与本地声明、二次导入、保留名 `Price`/`StateView` 冲突）与 `as` 消歧 | 冲突报 `E_IMPORT_NAME_CONFLICT`，加 `as` 后通过 |
| `T2-10` | 自定义 `unit` 后缀显式激活隔离（模块别名 `import pkg::a;` 不激活 `_tk`，显式 `import pkg::a::Tick;` 激活，双同后缀报 `E_DUP_UNIT_SUFFIX`） | 全部边界精确通过 |
| `T2-11` | 跨包同名用户 `effect` 独立身份（`PkgA::Bus` 与 `PkgB::Bus` 别名同用并编译为单文件 Rust 实跑） | 互不顶替，全局 `EffectId` 代码生成零冲突 |
| `T2-12` | 非法位置写 `pub`（`pub import`、`pub state module`、枚举变体/状态机内部字段前写 `pub`） | 拦截 `E_PARSE_INVALID_VISIBILITY` |
| `T2-13` | **多段泛型/区间限定路径与模式 `..` 补盲**（正例：`alias::Tick<1.0_tk..=5.0_tk>`、`Option<alias::Order>::None`、4 段模式 `alias::Order::Error::Denied { state, event }`、`Foo { pub_f, .. }` 忽略私有字段；反例：`alias<I32>::Foo::Bar`、`Foo { pub_f, priv_f: _ }`） | 正例全通且实跑正确；反例精准报 `E_PARSE_EXPECTED` / `E_VISIBILITY_FIELD` |
| `T2-14` | **`E_VISIBILITY_LEAK` 完整矩阵补盲**（`pub fn` 返回私有 `unit`、`pub fn` 的 `reads [PrivateState]`、`pub fn` 的 `uses [PrivateEffect]`、`pub state` 公开字段含 `pub(pkg)` 类型） | 4 组反例全部精准拦截 `E_VISIBILITY_LEAK` |

### T3：`state module` / `hotfix module` 冷热隔离与 `StateView<S>`（17 组 · `tests/step1b_state_hotfix.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T3-01` | 完整冷热协同正例（`state module` 冷态含 `Order` 状态机 + `hotfix module` 经 `StateView` + `reads` 观测状态并返回 `Order::Event` + 冷核 `.step()` 实跑） | 0 警告编译且 `rustc -D warnings` 实跑正确 |
| `T3-02` | `state module;` / `hotfix module;` 重复或未置文件首行 | 拦截 `E_MOD_HEADER_POSITION` |
| `T3-03` | `Jian.toml` `layer = "state"` 含 `hotfix module;`、`layer = "hotfix"` 含 `state module;`，以及 `layer = "hotfix"` 下**无头文件**企图声明 `state`/调用 `Fs`（R2-M01） | 显式头冲突报 `E_PKG_LAYER_MISMATCH`；`layer = "hotfix"` 无头文件按热模块拦截 `E_HOTFIX_STATEFUL` / `E_HOTFIX_FORBIDDEN_EFFECT` |
| `T3-04` | `layer = "state"` 包依赖 `layer = "hotfix"` 包、同包 `state module` 直接导入 `hotfix module`，以及 **`state -> normal -> hotfix` 传递跳板导入**（R2-M01） | 全部拦截 `E_STATE_DEPENDS_ON_HOTFIX` |
| `T3-05` | `hotfix module` 中声明 `state Bad { ... }` 或 `state machine BadSm { ... }` | 均拦截 `E_HOTFIX_STATEFUL` |
| `T3-06` | `hotfix module` 直接声明/调用高危效应（`Fs`/`Process`/`Net`/`RawSocket`/`UnsafeHost`） | 全部拦截 `E_HOTFIX_FORBIDDEN_EFFECT` |
| `T3-07` | 高危效应绕过攻击：外部定义 `pub effect Fs` + 热模块 `import pkg::io::Fs as SafeIo;` 或经辅助函数间接调用 | 均被 `E_HOTFIX_FORBIDDEN_EFFECT` 精准拦截 |
| `T3-08` | `state <Name>` 直接堆/视图字段（`Str`、`Slice<I32>`、`StateView<S>`、嵌套含 `Str` 结构体、超 256 KB） | 分别拦截 `E_STATE_NON_COLD_FIELD`、`E_TYPE_TOO_LARGE` |
| `T3-09` | `StateView<NonState>` 与 `reads [NonState]`、重复 `reads [S, S]` | 分别拦截 `E_STATE_VIEW_NON_STATE`、`E_DUP_READS_STATE` |
| `T3-10` | 函数带 `StateView<S>` 形参或传递调用 `reads [S]` 函数却漏写 `reads [S]` | 均拦截 `E_READS_VIOLATION` |
| `T3-11` | `StateView<S>` 逃逸攻击（返回值、`Option<StateView<S>>`、`struct`/`enum`/`Array` 字段、内层冷态逃逸外层） | 全部拦截 `E_STATE_VIEW_ESCAPE` |
| `T3-12` | 通过 `StateView<S>` 修改字段、`v.arr[0] = 1`、调 `RingBuf.push_overwrite` 或 `.step(ev)` | 全部按优先级报 `E_STATE_VIEW_IMMUTABLE` |
| `T3-13` | `StateView<S>` 活跃期间修改/移动源冷态变量（含同调用兄弟参数、RHS 先算赋值、循环回边重绑） | 修改报 `E_STATE_VIEW_ALIAS_MUTATION`，移动报 `E_MOVE_WHILE_BORROWED` |
| `T3-14` | 从 `StateView<S>` 内部数组派生 `Slice<T>`（合法局部读取 vs 逃逸出函数返回值 vs 活跃期修改根冷态优先级） | 合法读取实跑通过；逃逸报 `E_SLICE_ESCAPE`；优先级符合 §4.3.4 |
| `T3-15` | **`hotfix module` 按值窃取/伪造冷态与推进状态机绕过攻击（C-02 闭环）**：`fn sneak(b: OrderBookState)`、字面量构造 `OrderBookState { ... }`、`fn bump(o: Order) -> Result<Order, Order::Error>`、返回 `Option<OrderBookState>` | 全部精准拦截 `E_HOTFIX_STATEFUL` |
| `T3-16` | **`state <Name>` 间接堆字段穿透检查（C-03 闭环）**：`state Bad1 { e: EnumWithStr }`、`state Bad2 { opt: Option<Str> }`、`state Bad3 { sm: SmWithStrState }`、`state Bad4 { rb: RingBuf<Str, 2> }` | 全部精准拦截 `E_STATE_NON_COLD_FIELD` |
| `T3-17` | **嵌套 `StateView` 投影 `v.sub_state.as_view()` 与 `reads` 传递（M-04 闭环）** | 合法链式读与 `v.sub_state.as_view()` 实跑通过；漏写 `reads [SubState]` 报 `E_READS_VIOLATION`；`let sub = v.sub_state;` 报 `E_STATE_VIEW_IMMUTABLE` |

### T4：一等 `state machine` 类型化与默认 Move 健全性（21 组 · `tests/step1b_sm_move.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T4-01` | 纯简律完整驱动一等 `state machine`（初态构造、`step()` 链式推进、`CancelRejected` 回退、终态拒绝、`match Order` 与 `match Order::Error` 解构） | 端到端编译 `rustc -D warnings` 实跑全部断言通过 |
| `T4-02` | `state machine` 作为函数形参、返回值、`Option<Order>`、`struct` 与 `state` 冷态字段传递 | 编译与实跑通过 |
| `T4-03` | 状态机保留名冲突（状态或事件命名为 `Event` / `Error`） | 拦截 `E_SM_RESERVED_NAME` |
| `T4-04` | 直接构造非 `initial state`（如 `Order::Filled { ... }`） | 拦截 `E_SM_NON_INITIAL_CONSTRUCT` |
| `T4-05` | 状态机 `step()` 消费原变量后再次使用原变量 | 拦截 `E_USE_AFTER_MOVE` |
| `T4-06` | 对 `state machine` 及含 `state machine` 的结构体调用 `.clone()` | 拦截 `E_SM_NOT_CLONEABLE` |
| `T4-07` | 将裸 `state machine` 与复合 `MoveLinear`（`Option<Order>`、`struct OrderWrap { o: Order }`）放入 `Array`/`Slice`/`RingBuf`（R2-M02） | 全部拦截 `E_SM_IN_CONTAINER_FORBIDDEN` |
| `T4-08` | `RingBuf<I32, 3>`、`StateBlock` 与 `Array<RingBuf<I32, 2>, 2>` 默认 Move（消费后复用报错；显式 `.clone()` 后双份均可用且实跑正确）；同时验证纯值 `Array<I32, 4>` 保持 `ValueCopy` | Move 复用报 `E_USE_AFTER_MOVE`；`.clone()` 与 `Array<I32, 4>` 均实跑通过 |
| `T4-09` | 同表达式双消费（`pair(sm, sm)`、`[rb, rb]`）与丢弃绑定 `let _: Order = sm; sm.is_terminal();` | 全部拦截 `E_USE_AFTER_MOVE` |
| `T4-10` | `if / else` 单分支移动后使用 vs `let mut` 整体重赋复活（含 `x = f(x);`）vs 发散分支 `return` 不污染活路径 | 单分支后用报 `E_USE_AFTER_MOVE`；重赋复活与发散分支均实跑通过 |
| `T4-11` | `match` 只读解构（全 Copy 字段不消耗 `sm`）vs 含 Move 字段解构（消耗 `sm`） | 只读 `match` 后 `sm.step(...)` 实跑通过；消费 `match` 后复用报 `E_USE_AFTER_MOVE` |
| `T4-12` | `for` 循环体内移动外层变量（回边报错 vs 循环内重赋复活 vs `break` 跳出后 `MaybeMoved`） | 回边报 `E_USE_AFTER_MOVE_IN_LOOP`；重赋通过；`break` 路径循环内通过、循环后未重赋使用报 `E_USE_AFTER_MOVE` |
| `T4-13` | 短路 `&&` / `||` 右侧移动外层变量后继续使用 | 拦截 `E_USE_AFTER_MOVE`（`MaybeMoved`） |
| `T4-14` | 禁止部分移出 Move 字段（`book.order.step(ev)`、`let o = holder.order;`、`holder.opt_order?`）与部分赋值不复活 | 分别拦截 `E_PARTIAL_MOVE_FORBIDDEN`、`E_USE_AFTER_MOVE` |
| `T4-15` | 禁止容器移出与隐式克隆（`arr_of_rbs[0]`、`for r in arr_of_rbs`、`arr_of_rbs.get(0)`、`rb_of_rbs.last()`）与数组重复 `[rb; 2]`；同时验证借用位 `arr_of_rbs[0].len()` / `holder.rb.clone()` 与 `rb_of_rbs.pop_front()` 合法（R2-M02） | 违规移出/隐式克隆报 `E_MOVE_OUT_OF_CONTAINER` / `E_MOVE_IN_ARRAY_REPEAT`；借用位与 `pop_front` 实跑通过 |
| `T4-16` | 活跃 `Slice<T>` / `StateView<S>` / `for` 借用冻结期间移动源变量 | 拦截 `E_MOVE_WHILE_BORROWED` |
| `T4-17` | `ensures` 契约引用已被函数体移动的 Move 形参 | 拦截 `E_ENSURES_MOVED_PARAM` |
| `T4-18` | 只读借用操作（`rb1 == rb2`、`rb.len()`、`sm.is_terminal()`、读 Move 结构体的 `ValueCopy` 字段）不误报 Move | 全部通过且实跑正确 |
| `T4-19` | **`state machine` 转移规则内 Move 字段双花与 `when` 守卫消费拦截（C-04 闭环）**：含嵌套 `ChildSm` / `RingBuf` 状态机——① 单次线性移入下一状态实跑通过；② `when consume(state.sub)` 报 `E_MOVE_IN_GUARD`；③ 同一 `on` 将 `state.sub` 赋给两个字段报 `E_USE_AFTER_MOVE` | 3 条路径全部精确验证且正例通过 `rustc -D warnings` |
| `T4-20` | **只读 `match` 复杂绑定（Edition 2015 `rustc -D warnings`）与分支内借用冻结（C-05 & M-05.4 闭环）**：只读 `match` 绑定 `Str`、精化区间定点、嵌套结构体并实跑；在只读 `match sm` 臂内企图 `sm = other;` 或 `sm.step(ev)` | 正例在裸 `rustc -D warnings` 实跑通过；臂内篡改/移动被 Jian 拦截 `E_MOVE_WHILE_BORROWED` / `E_SLICE_ALIAS_MUTATION` |
| `T4-21` | **赋值求值顺序、方法接收者冻结与 `requires` 契约 Move 陷阱（M-05.1–3 闭环）**：`s.f = consume(s);`、`rb.try_push(consume(rb))`、`requires consume(sm)` | 全部在 Jian 检查期静态拦截（`E_USE_AFTER_MOVE` / `E_MOVE_WHILE_BORROWED` / `E_MOVE_IN_CONTRACT`），绝不漏给 `rustc` |

### T5：多文件 CLI、虚拟工作区、LSP 协同与全量回归（7 组 · `tests/step1b_cli_lsp.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T5-01` | `jian check` / `jian compile` / `jian run` 直接传工程目录与 `Jian.toml`（含 `--format json --lang en`） | 正确退出码与精确 JSON `file`/`span` |
| `T5-02` | `[workspace]` 多成员联动（`state` 核心库 + `hotfix` 策略库 + `app` 入口实跑模拟 `TiangZ`/`rust_quant` 分层） | 全工作区检查、编译与实跑结果 100% 正确 |
| `T5-03` | `jian lsp` 打开带 `Jian.toml` 工程内的子模块，实时推送跨模块可见性/类型诊断 | `publishDiagnostics` 精准定位 URI 与 UTF-16 行列 |
| `T5-04` | `jian lsp` 跨文件跳转定义与补全（`alias::` 成员补全、跨模块 `pub` 符号跳转、不泄露私有项） | 返回目标文件正确 URI 与行号，补全严守可见性过滤 |
| `T5-05` | `zh` / `en` 多语言目录 100% 键一致 + 全仓 `src/*.rs` 零 `unsafe` 静态核验 | 单测强制断言，零漂移 |
| `T5-06` | `tests/compiler_e2e.rs` 与 Step 1A 全量 83 用例（含 `quant_core` 零改动）无回归 | 全部通过，`cargo clippy --all-targets -- -D warnings` 0 警告 |
| `T5-07` | **纯虚拟 `[workspace]` CLI 行为与多包同名符号 Codegen 无碰撞实跑（M-08 & M-09 闭环）**：无 `[package]` 根运行 `check`/`lock`/`tree`/`audit`、多 `app` 无 `-p` 报 `E_WORKSPACE_AMBIGUOUS_TARGET`、传 `-p` 精准运行；两依赖包均定义同名 `pub struct Order` + `pub state machine Flow` + `pub struct FlowState` + `pub unit Tick` + `pub effect Audit` + 非入口 `fn main()` 汇总到同一 `app` 经 `rustc -D warnings` 实跑通过 | 全部断言与编译实跑 100% 通过 |

### T6：L1 `tests/ui/` 双语黄金快照库（>= 65 组 · `tests/ui_harness.rs`）

| 分组 | 快照数量 | 覆盖范围 |
| :--- | :---: | :--- |
| `tests/ui/pass/` | >= 10 | 精确整数/定点/精化、穷尽匹配、栈容器、一等状态机、冷热 `StateView`、Move 重赋复活 |
| `tests/ui/fail/` | >= 40 | 词法/语法/定点精度与溢出/区间越界/非穷尽匹配/不可达告警/`Slice` 逃逸与别名/全部 Move（含契约/`when`/只读 `match` 冻结）与 `state machine` 错误（中英文双快照锁定） |
| `tests/ui/projects/` | >= 15 | 模块防火墙、`import *`、循环依赖、幽灵依赖、可见性泄露全矩阵、冷热违规（含按值窃取冷态）、高危效应别名绕过、菱形 MVS 与跨桶撞车/冷态双版拦截、`allow_effects` 防冒名、`--frozen` 漂移、纯工作区歧义目标 |

**校验合计**：`20 + 14 + 17 + 21 + 7 = 79` 组核心单测/集成测试 + `>= 65` 组跨平台中英文双语 UI 快照。

---

## 9. 实施顺序与门禁计划

1. **先评审再编码**：本 Rev.3 文档提交 **`Gemini Carbon (High)`** 终审；获签 **【通过】** 后即刻动工。
2. **分段落地顺序**：
   - 阶段 A：`src/sha256.rs` + `src/manifest.rs`（Spanned TOML）+ `src/pkg.rs`（Workspace、Git/Vendor、防 symlink、MVS、`[override]`、同版本异哈希拦截、菱形规则、包 DAG）；
   - 阶段 B：`src/lexer.rs` + `src/ast.rs` + `src/parser.rs` + `src/types.rs`（模块头、`import`、三档可见性、`state` 块、`reads`、`StateView`、1–4 段路径、`OwnershipKind`、`contains_non_cold_heap_or_view`）；
   - 阶段 C：`src/checker.rs` + `src/checker_pat.rs`（多模块解析、可见性/6 类泄露、限定身份 `allow_effects`、冷热只读防火墙、统一 `NonEscapingView` 引擎、全覆盖控制流敏感 Move 检查器、状态机穷尽性）；
   - 阶段 D：`src/codegen.rs` + `src/lib.rs` + `src/main.rs` + `src/lsp.rs` + `locales/{zh,en}.messages`（Edition 2015/2021 无关只读 `match`、分命名空间零碰撞 Rust 生成、全局 `EffectId`、CLI `lock`/`tree`/`audit`/`vendor`/`-p`/`--offline`/`--frozen`、更新 `ui.usage` 至 `v0.2.0`、跨文件 LSP）；
   - 阶段 E：全套 T1–T5（79 组）+ L1 `tests/ui/`（>= 65 组跨平台双语快照）+ 同步更新 `SKILL.md` → `cargo clippy --all-targets -- -D warnings` & `cargo test` 全绿 → 提交 **`Gemini Carbon (High)`** 实现与测试对抗复审 → 闭环全部缺陷并本地原子提交。
