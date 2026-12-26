# 简律 (Jian) Step 3B (`v0.4.0` Phase 2) 设计与测试用例规格书（Rev.2）

> **定位与范围**：本文档是 **Step 3B（`v0.4.0` Phase 2 · 语言核心收口与零过程宏替代）** 的唯一架构设计与测试验收规格书，承接已闭环的 Step 3A（全量 132 指令 Tier-1 Cranelift JIT / `--aot` / 硬件 `JitSourceMap` / L2 101 万轮差分 / L4 零堆分配，commit `95e01c3`），补齐路线图 [`docs/roadmap-to-1.0.md`](../roadmap-to-1.0.md) §2.3 约定的剩余五项核心交付物，并完成 `v0.4.0` 完整收官：
> 1. **极简 `trait` 与 `impl Trait for Type`**（静态单态化、零 vtable、方法签名强制 `uses [...]` 上限子集律、按 `pkg_id` 孤儿规则、受限单态化函数 `fn f<T: Trait>` 与零歧义 Turbofish `f::<T>(...)`）；
> 2. **双层惰性 `Iterator`**（`Iterator::next` 锁死 `uses []`、拥有型一等值迭代器 vs 借用型不可命名管道视图、`W_UNUSED_ITERATOR` 未消费告警）；
> 3. **编译器原生白名单 `@derive(Eq, Clone, Debug, Bytes, Json)` 与内建类型安全 `format(...)`**（零过程宏、基于现有 `LayoutTable` + `.jbc` v0.3 最小 6 指令扩展，100% 向下兼容 v0.1/v0.2，Tier-0 / Tier-1 JIT / AOT 单源一致）；
> 4. **跑在 `jian-vm` Tier-0 纯算沙盒的 `const fn` / 顶层 `const` 常量项（统一拓扑 DAG 求值）与 5 层路径沙盒 `embed_bytes` / `embed_str`**（零第二套解释器、Fuel 硬上限防编译期死循环、与 `jian vendor` / `Jian.lock` / `~/.jian/cache/` / `jian lsp` 全链路联动）；
> 5. **零配置注释保留确定性源码格式化器 `jian fmt`**（主词法器同步支持 `/* ... */` 块注释与 UTF-8 BOM、游标式 Trivia 排空 + 写盘前注释零丢失自检、含 `--check` CI 门禁与 `.jbc` SHA-256 语义等价）。
>
> **Rev.2 修订记录（闭环 `Gemini Carbon (High)` 一阶段对抗评审全部 5 Critical + 7 Major + 5 Minor）**：
> - **`[Critical-01]`**：将惰性迭代器明确分层为「拥有型一等值迭代器（合法 `LayoutTable` 结构，可入 `<I: Iterator>`）」与「借用型不可命名管道视图（MIR 直接内联寄存器循环，禁入 `let`/`LayoutTable`/`<I: Iterator>`，防 P5 漏洞）」，同步修正 `T2-06`。
> - **`[Critical-02]`**：显式泛型函数调用改用零歧义 Turbofish `foo::<T>(x)`（彻底保护 `outer(a < b, c > (d + 1))`）；在 `LParen` 分支受控解析 `(a..b)`/`(a..=b)` 区间主表达式（须紧接 `.iter()`），保留 `for i in a..b` 超指令；将所有容量位升级为 `ConstCap`。
> - **`[Critical-03]`**：废除 Pass 1/Pass 2 割裂切分，改为体检查前统一拓扑 DAG（覆盖 `TypeLayout` / `T::BYTES_LEN` / `Const` / `ConstFn`），解决容量与 `match` 常量模式穷尽性时序倒置；锁死单段常量模式与局部变量禁遮蔽规则。
> - **`[Critical-04]`**：禁止 `impl` 目标类型带顶层精化，并强制 `mut self` 接收者不可变不变性（严禁精化左值或精化字段隐式剥离精化后原地写穿）。
> - **`[Critical-05]`**：将 `JitRtTable::derive_or_str_op` 升级为 4 槽 `*const u64` 传参以容纳 `I128` `LayoutToBytes`；补齐全部 6 指令 `format_minor >= 3`、精确 P5 `read_handles`/`def_handles`、`Hotfix`/`IS_ASYNC` 禁 `CONTAINS_STATE_OR_SM`、`REGION_STACK` 写屏障、禁 0 变体空枚举派生 `Bytes`/`Json`，以及 `Debug` 末段简名规则。
> - **`[Major-01..07]` & `[Minor-01..05]`**：打通 `embed_*` 与 `pkg.rs`/`jian vendor`/`lsp.rs`；孤儿规则按精确 `pkg_id` 绑定并补齐 `audit_visibility_leaks` 与 `aggregate_and_verify_pkg_effects`；拦截只读 `self` 内消费型 `match self` 与 `StateMachine` 无 `self` 关联函数；同步升级 `tests/ui_harness.rs`、`v020_coverage_hardening.rs`、`abi_ctx.rs`；内置类型自动实现基础契约并禁止手写 `impl Eq/Clone/Bytes/Json`；常驻 `VmCore::strings` 顶层静默期 `O(1)` 截断回收；主词法器支持 `/* ... */` + BOM 与游标排空自检；统一存量错误码名与 JSON/区间/测试矩阵全部 8 组新增边界用例。

---

## 1. 总架构原则、向后兼容与不可违背硬不变量

1. **四 Crate 物理隔离零退化**：
   - `crates/jian-vm`（零第三方依赖）、`crates/jian-core`（仅依赖 `jian-vm`）、根 `jian` CLI 保持 `#![forbid(unsafe_code)]` 与零外部依赖；
   - `crates/jian-jit` 独占可选 `jit` 特性与最小可审计 `unsafe`（`#![deny(unsafe_op_in_unsafe_fn)]` + 全量 `// SAFETY:`）。
2. **存量 `v0.1.0–v0.3.0` 100% 向后兼容**：
   - 新增 5 个硬关键字（`trait`、`impl`、`const`、`type`、`self`）与 1 个标点（`@`），已全仓排查现有 `examples/`、`tests/` 与 `tests/ui/` 零命名冲突；
   - 既有结构体/枚举/冷态块的 `==`/`!=` 与 `.clone()` 保持 100% 向后兼容；`@derive(Eq)` / `@derive(Clone)` 在此基础上正式登记 `impl Eq` / `impl Clone` 契约并解锁受限泛型 `<T: Eq>` / `<T: Clone>` 与显式 `x.eq(y)`；
   - `.jbc` 升级至 **`v0.3`**（`JBC_FORMAT_MINOR = 3`），解码器与 6 阶段 Verifier **100% 兼容加载校验 v0.1 与 v0.2 旧字节码**；
   - `JIAN_AOT_ABI_VERSION` 由 `1` 升至 **`2`**（因 `JitRtTable` 新增第 17 槽 `derive_or_str_op`），旧版 `.jaot` 产物 Fail-Closed 拒绝。
3. **绝对克制红线（防 C++ 化膨胀）**：
   - 严禁引入：动态派发 `dyn Trait` / vtable、`where` 子句、GAT（泛型关联类型）、trait 继承（`trait B: A`）、多重约束（`T: A + B`）、自定义泛型 `struct`/`enum`、`uses E` 效应多态、`&`/`&mut`/`'a` 显式生命周期标注、固有 `impl Type { ... }`、闭包捕获、C 文本宏、`macro_rules!`、过程宏、`build.rs`。
4. **冷热分离与一等状态机健全性零缺口**：
   - `state module` 不可依赖 `hotfix` 定义的 `trait`/`const`/`const fn`；
   - `hotfix module` 不可为 `StateBlock`/`StateMachine` 编写构造或 `mut self` 的 `impl`，也不可经由 `from_bytes`/`from_json` 构造冷态值；
   - `StateMachine`（`MoveLinear`）严禁 `@derive(Clone, Bytes, Json)`，严禁 `mut self` 与无 `self` 关联函数，仅允许只读 `@derive(Eq, Debug)` 与全只读 `self` 的 `impl Trait for Order`（且返回类型不含 `StateMachine`/`StateBlock`，方法名不可为 `step`/`is_terminal`）。
5. **三端单源等价**：
   - 所有新增特性经 `jian-core::mir` 降级至 `.jbc` v0.3 后，在 Tier-0 解释器、Tier-1 Cranelift JIT、AOT 原生引擎以及 `const fn` 沙盒中**100% 位级与陷阱回溯一致**；
   - 已退役的 `--backend rust` 脚手架沿用 Step 2B 策略，对 Step 3B 新语法清晰报错 `E_RUST_BACKEND_UNSUPPORTED`。
6. **双语零硬编码与覆盖率红线**：
   - 所有新增错误码与警告码成对落入 `locales/zh.messages` 与 `locales/en.messages`（英文零 CJK）；
   - 发版前维持全仓行覆盖率 `>= 80%`、核心模块 `>= 85%`。

---

## 2. 词法与语法增量规范（唯一写法 EBNF）

### 2.1 词法增量（`crates/jian-core/src/lexer.rs`）

- **新增 5 个硬保留关键字**（总计 41 个硬关键字）：
  - `TokenKind::Trait` (`"trait"`)、`TokenKind::Impl` (`"impl"`)、`TokenKind::Const` (`"const"`)、`TokenKind::Type` (`"type"`)、`TokenKind::SelfVal` (`"self"`)
- **新增 1 个标点 Token**：
  - `TokenKind::At` (`"@"`)
- **块注释与 BOM 统一入主词法器（闭环 `Major-07`）**：
  - 主词法器 `tokenize_lossy` 与旁路 `tokenize_with_trivia` 同步支持**非嵌套 `/* ... */` 块注释**（精确推进跨行 `line`/`col`，未闭合报 `E_LEX_UNTERMINATED_COMMENT`），并自动剥离文件开头单个 UTF-8 BOM (`\u{FEFF}`)；
  - `tokenize_with_trivia(src: &str) -> Result<TriviaStream, Vec<Diagnostic>>` 保留全部代码 Token 原文切片（含数字下划线分组与后缀、字符串原始转义）、注释 Token（`LineComment` / `BlockComment` 及字节偏移）与换行计数，供 `jian fmt` 使用，不干扰主编译器热路径。
- **内置保留语义名**：`Self`、`Iterator`、`Eq`、`Clone`、`Debug`、`Bytes`、`Json` 均不可被用户重新定义为同名顶层声明。

### 2.2 顶层声明与表达式完整增量 EBNF（零歧义）

```ebnf
TopItem         ::= AttrList? Vis? ( StructDecl
                                   | StateBlockDecl
                                   | EnumDecl
                                   | StateMachineDecl
                                   | UnitDecl
                                   | EffectDecl
                                   | ConstDecl
                                   | FnDecl
                                   | TraitDecl
                                   | ImplDecl )

AttrList        ::= ( "@" "derive" "(" Ident ( "," Ident )* ","? ")" )+
                    (* 仅允许修饰 struct / state / enum / state machine；非白名单名报错 *)

ConstDecl       ::= "const" Ident ":" TypeRef "=" Expr ";"

FnDecl          ::= "const"? "async"? "fn" Ident TypeParamList? "(" ParamList? ")"
                    "->" TypeRef ReadsClause? UsesClause Contracts* Block
TypeParamList   ::= "<" TypeParam ( "," TypeParam )* ","? ">"
TypeParam       ::= Ident ":" TraitBound
TraitBound      ::= Path ( "<" Ident "=" TypeRef ">" )?
                    (* 仅允许单 Trait 约束与可选单关联类型等式如 I: Iterator<Item = I64>；禁 + 多约束、禁无界 <T> *)

TraitDecl       ::= "trait" Ident "{" TraitItem* "}"
TraitItem       ::= AssocTypeDecl | TraitMethodSig
AssocTypeDecl   ::= "type" Ident ";"
TraitMethodSig  ::= "fn" Ident "(" MethodParamList? ")" "->" TypeRef ReadsClause? UsesClause ";"
MethodParamList ::= ReceiverParam ( "," Param )* ","?
                  | Param ( "," Param )* ","?
ReceiverParam   ::= "mut"? "self"

ImplDecl        ::= "impl" Path "for" TypeRef "{" ImplItem* "}"
                    (* 强制 impl Trait for Type；禁固有 impl Type；禁 pub/pub(pkg) 前缀，违者报 E_PARSE_INVALID_VISIBILITY *)
ImplItem        ::= AssocTypeBind | ImplMethodDef
AssocTypeBind   ::= "type" Ident "=" TypeRef ";"
ImplMethodDef   ::= "fn" Ident "(" MethodParamList? ")" "->" TypeRef ReadsClause? UsesClause Contracts* Block

(* 常量容量表达式：支持字面量或 1~3 段常量路径 CAP / alias::CAP / T::BYTES_LEN / alias::T::BYTES_LEN *)
ConstCap        ::= IntLit | Ident ( "::" Ident ){0,2}

(* 显式泛型函数调用：统一零歧义 Turbofish，绝不劫持 outer(a < b, c > (d + 1)) *)
GenericCall     ::= Path "::" "<" TypeRef ( "," TypeRef )* ","? ">" "(" ArgList? ")"

(* 受控括号区间主表达式：在 LParen 内解析，静态要求紧接 .iter() *)
RangeIterExpr   ::= "(" Expr ( ".." | "..=" ) Expr ")" "." "iter" "(" ")"

(* 内建编译期与格式化原语 *)
EmbedExpr       ::= "embed_bytes" "(" StrLit ")"
                  | "embed_str" "(" StrLit ")"
FormatExpr      ::= "format" "(" StrLit ( "," Expr )* ","? ")"

(* 模式扩展：支持标量常量路径及区间两端 *)
ConstPatAtom    ::= "-"? ( ScalarBound | Ident ( "::" Ident )? )
```

> **歧义消除锁死规则（闭环 `Critical-02`）**：
> 1. **表达式显式泛型函数调用强制 Turbofish `foo::<Bar>(x)` / `alias::foo::<Bar, Baz>(x)`**（支持 1~2 段路径）；表达式中裸 `<` 永远仅作小于号比较（唯既有 2 段内置泛型类型构造 `FixedStr<8>::from_str`、`RingBuf<I64, 4>::new`、`Option<T>::None`、`Result<T, E>::Ok` 沿用旧前瞻，且要求首段为内置泛型关键字，彻底零劫持 `outer(a < b, c > (d + 1))`！）。
> 2. **括号区间主表达式**：`parse_primary` 的 `LParen` 分支解析完 `start` 后，仅当下一 token 为 `DotDot` / `DotDotEq` 时继续解析 `end` 与 `)` 构造 `ExprKind::Range { start, end, inclusive }`；类型检查要求 `ExprKind::Range` 只能作为 `.iter()` 的直接接收者（裸用报 `E_RANGE_REQUIRES_ITER`），`for i in a..b` 100% 维持 `Stmt::ForRange` 与 `LoopIncLt*` 热循环不退化。
> 3. **`const fn` vs `const NAME`**：`const` 后前瞻 1 token，见 `fn` 进 `parse_fn(is_const = true)`，否则进 `parse_const_decl`。
> 4. **容量位置全升级**：`TypeRef::{Array, FixedStr, RingBuf}`、`ExprKind::ArrayRepeat` 与 `PathArg`（`FixedStr<CAP>::from_str`、`RingBuf<I64, CAP>::new`）全部将裸 `u128` 升级为 `ConstCap`。

---

## 3. 支柱 1：极简 `trait`、`impl` 与受限静态单态化

### 3.1 `trait` 与 `impl` 静态语义规则

| 规则类别 | 精确语义约束 | 违反诊断码 |
| :--- | :--- | :--- |
| **禁继承/禁泛型 Trait/禁 GAT** | 严禁 `trait B: A`、`trait Foo<T>`、`type Item<T>;`、`fn m<T>(...)` | `E_TRAIT_SYNTAX_FORBIDDEN` |
| **禁固有 `impl`** | 严禁 `impl MyType { ... }`，必须写 `impl Trait for MyType { ... }` | `E_IMPL_REQUIRES_TRAIT` |
| **禁手写内置派生契约（闭环 `Major-05`）** | `Eq`/`Clone`/`Bytes`/`Json` 四大内置契约仅允许由 `@derive(...)` 生成（内置标量与合格内置容器自动满足），**严禁用户手写 `impl Eq/Clone/Bytes/Json for ...`**；开放 `Iterator`、`Debug` 与用户 `trait` 手写 `impl` | `E_IMPL_BUILTIN_DERIVE_ONLY` |
| **禁 Trait 异步/常量方法** | `trait` / `impl` 方法严禁 `async fn` 与 `const fn` | `E_TRAIT_METHOD_QUALIFIER_FORBIDDEN` |
| **禁效应多态 & 强制上限子集律** | `trait` 方法必显式声明具体 `uses [...]`；`impl` 方法须满足 `impl.uses ⊆ trait.uses` 且 `impl.reads ⊆ trait.reads` | `E_TRAIT_EFFECT_SUPERSET` / `E_TRAIT_READS_SUPERSET` |
| **方法完备与精确签名匹配** | `impl` 须 1:1 覆盖 `trait` 全部关联类型与方法；参数数量/类型/接收者模式（`self` vs `mut self` vs 无 `self`）/返回类型（代入 `Self` 与 `Self::Assoc` 后，含精化区间精确匹配）须一致 | `E_IMPL_MISSING_ITEM` / `E_IMPL_UNKNOWN_ITEM` / `E_IMPL_SIG_MISMATCH` |
| **按精确 `pkg_id` 的孤儿规则（闭环 `Major-02`）** | 在包 `pkg_id` 中写 `impl T for Ty`，须满足 `T` 定义于同一 `pkg_id` **或** `Ty` 主类型定义于同一 `pkg_id`（严格区分多主版本桶 `foo@1` vs `foo@2`，绝不按 `pkg.name` 误判） | `E_IMPL_ORPHAN` |
| **全局唯一性（Coherence）** | 同一规范对 `(TraitKey, TargetTypeKey)`（键均含 `pkg_id` 与规范路径）全局至多 1 份 `impl` | `E_IMPL_DUPLICATE` |
| **合法目标类型边界（闭环 `Critical-04` / `Major-03`）** | 目标类型不得携带顶层精化区间（如禁 `impl T for I64<0..=10>`）；严禁为 `StateView<S>`/`Slice<T>`/`Unit`/`Never`/`Option`/`Result` 实现自定义 `impl`；对 `StateMachine` 实现 `Trait` 时，要求 `Trait` **全部方法均带只读 `self` 接收者**（禁 `mut self`、禁无 `self` 关联函数、禁返回含 `StateMachine`/`StateBlock` 类型、禁方法名为 `step`/`is_terminal`） | `E_IMPL_INVALID_TARGET` / `E_IMPL_SM_MUT_SELF_FORBIDDEN` |
| **可见性泄露全审计（闭环 `Major-02`）** | `audit_visibility_leaks` 全覆盖 `TraitDecl` 签名、`ConstDecl` 类型、`FnDecl.type_params` 约束与关联类型等式，以及 `ImplDecl` 关联类型绑定（须满足 `vis(AssocTy) >= min_vis(Trait, TargetType)`）；`aggregate_and_verify_pkg_effects` 同步扫描全部 `Item::Impl` 方法效应接入 `allow_effects` 与 `jian audit` | `E_VISIBILITY_LEAK` / `E_PKG_UNDECLARED_EFFECT` |
| **方法决议优先级与作用域（闭环 `Minor-04`）** | 仅当 `Trait` 在当前模块可见（本模块定义、已 `import` 或内置预导入）时才可点号调用；内置固有方法（`len`/`as_slice`/`slice`/`iter`/`step`/`is_terminal`/`clone` 等）优先于点号 `trait` 方法；多 `trait` 同名冲突报 `E_METHOD_AMBIGUOUS`，统一以 `Trait::method(recv, args...)` 无歧义限定调用 | `E_TRAIT_NOT_IN_SCOPE` / `E_METHOD_AMBIGUOUS` |

### 3.2 `self` 与 `mut self` 所有权、精化不变性与借用规则

1. **`self`（只读借用接收者，闭环 `Major-03`）**：
   - 点号调用 `x.m(args)` 与限定调用 `Trait::m(x, args)` 共享同一规则：**绝不消费 `x`**（对 `MoveCloneable` 与 `MoveLinear` 均安全），允许协变拓宽精化标量接收者（`I64<0..=10>` 可调 `impl Trait for I64` 的只读 `self` 方法）；
   - 方法体内 `self` 标记 `is_borrowed_self = true`：禁止赋值、禁止移出 `self` 或其 Move 字段、**禁止对 `self` 执行消费型 `match`（`match_arms_bind_any_move == true`）**，违者统一报 **`E_MOVE_OUT_OF_BORROWED_SELF`**；允许只读 `match`、读取字段、调用其他只读 `self` 方法及对 `MoveCloneable` 显式调用 `self.clone()`。
2. **`mut self`（原地可变借用接收者，闭环 `Critical-04`）**：
   - 点号调用 `x.m(args)` 与限定调用 `Trait::m(x, args)` 均要求 `x` 为 `let mut` 可变位置（或独立临时右值），不可变变量报 `E_ASSIGN_IMMUTABLE`；活跃 `Slice` 借用期调用报 **`E_SLICE_ALIAS_MUTATION`**；
   - **精化不变性硬锁**：若接收者左值或字段带精化区间（`recv_ty.is_refined() == true`，例如 `let mut x: I64<0..=10>` 或 `book.fee_bps: Bps<0..=100>`），严禁剥离精化去调用基底类型的 `mut self` 方法，静态报 **`E_TYPE_MISMATCH`**；
   - 标量 `mut self`（如 `let mut n: I64 = 10; n.bump(5);`）在 MIR 降级时由调用方分配 1 个临时 `FrameSlotPtr`：`StoreVal` → `Call(MutPtr(L), ...)` → `LoadVal` 回写原寄存器（若实参为临时右值则仅传临时槽不回写），100% 复用 `.jbc` v0.2 既有指令。
3. **跨 `StateView<S>` 的只读投影**：
   - `hotfix module` 中对 `view: StateView<S>` 允许调用 `S` 派生的只读方法（`view.debug_str()`、`view.to_json()`、`view.to_bytes()`）及作用域内 `S` 实现的只读 `self` `trait` 方法（`StateView(L)` 经 `AsConstPtr` 零拷贝传入，绝不开放 `mut self` 或构造 `S`）。

### 3.3 受限静态多态函数与编译期单态化

- **声明限制**：仅普通同步 `fn` 支持 `<T: Bound>`（最多 4 个类型参数，每参单 `Trait` 约束 + 可选单关联类型等式）；`const fn` 与 `async fn` 写泛型报 `E_GENERIC_FN_QUALIFIER_FORBIDDEN`；
- **声明处先检**：泛型参数 `T` 按默认 Move 语义检查（仅调用约束 `Trait` 上方法与 `T::Assoc`，`uses` 按 `Trait` 方法声明上限记账，若约束为 `Clone` 可显式 `.clone()`）；
- **单态化防线**：工作表按调用点具体实参展开（显式 Turbofish `f::<Quote>(q)` 或实参双向推导 `f(q)`），递归深度上限 `MAX_MONO_DEPTH = 16`、总实例上限 `MAX_MONO_INSTANCES = 1024`，超限报 `E_MONO_LIMIT_EXCEEDED`；具象实例按确定性规范名 `fn_key$__m_<canon_args>` 降级为普通 `.jbc` 函数。

---

## 4. 支柱 2：双层惰性 `Iterator`（零堆、纯 `uses []` 与未消费告警）

### 4.1 内置核心 `trait Iterator` 与双层分类（闭环 `Critical-01`）

预导入内置核心特征（`next` 锁死 `uses []`，用户 `impl Iterator` 妄图带效应必被 `E_TRAIT_EFFECT_SUPERSET` 拦截）：

```jian
pub trait Iterator {
    type Item;
    fn next(mut self) -> Option<Self::Item> uses [];
}
```

严格依据 `.jbc` `LayoutTable` 内存安全不变量（`Slice`/`ConstPtr` 绝不可落入 `stack_mem` 破坏 P5 必初始化数据流），将所有迭代器静态划分为两层：

1. **拥有型一等值迭代器（Value Iterators）**：
   - 包括：用户自定义 `impl Iterator for MyStruct`、`(a..b).iter()` / `(a..=b).iter()`（合成纯标量 `Struct { cur: Int, end: Int, done: Bool }`，初始化 `done = (a >= b)` / `done = (a > b)`，闭区间步进前先判 `cur == end` 置 `done = true` 再 `+1`，**彻底免疫 `(5..=3).iter()` 逆序与 `i64::MAX`/`u64::MAX` 溢出，闭环 `Minor-03`**），以及完全由拥有型源套纯适配器（`take`/`skip`/`step_by`/`filter`/`map`/`chain`，回调编译期固化进类型零函数指针字段）构成的链；
   - **全部字段均为合法 `LayoutTable` 纯值**：拥有真实 `LayoutId`，可作为 `<I: Iterator>` 泛型实参传入（并在泛型函数 `mut it: I` 内循环调用 `it.next()`），支持具名结构体 `let mut c: Counter = ...; c.next()` 与全部终端消费者。
2. **借用型非逃逸管道视图（Borrowed Pipeline Views）**：
   - 包括：`arr.iter()`（`Array<T, N>`，`T` 须 `ValueCopy`）、`sl.iter()`（`Slice<T>`）、`rb.iter()`（`RingBuf<T, N>`，`T` 须 `ValueCopy`，按 FIFO 序）及任一分支含借用源的适配器链（如 `arr.iter().filter(p).chain((0..5).iter())`）；
   - **不可命名、不可落内存、不可逃逸**：严禁作为函数返回值或传入 `<I: Iterator>` 泛型参数（传入泛型函数直接报 **`E_SLICE_ESCAPE`**）、严禁跨 `await`（**`E_AWAIT_HOLDING_VIEW_OR_SLICE`**）、借用期（如 `for x in arr.iter().filter(p) { arr[0] = 1; }`）严禁修改源容器（**`E_SLICE_ALIAS_MUTATION`**）；
   - **`.jbc` 零新增指令降级**：在 `mir.rs` 中不分配 `LayoutTable` 结构体，直接将整条管道内联展开为持有多虚拟寄存器（`RegTy::Slice(L)` / `RegTy::ConstPtr(RingBufL)` + `RegTy::U64` 游标/计数状态）的纯寄存器状态机循环，100% 通过 `.jbc` v0.2 6 阶段 Verifier P5/P5B，且 Tier-1 Cranelift JIT 直接编译为紧致无堆热循环！

### 4.2 6 类惰性组合子、8 类终端消费与 `W_UNUSED_ITERATOR`

- **6 类惰性组合子**（链深度硬上限 `MAX_ITER_CHAIN_DEPTH = 16`，超限报 `E_ITER_CHAIN_TOO_DEEP`）：
  - `.take(n: U64)`（`n == 0` 短路不拉取上游）
  - `.skip(n: U64)`
  - `.step_by(step: U64)`（常量 `0` 静态报 `E_ITER_ZERO_STEP`；运行期动态 `0` 精准触发 `TrapKind::RequiresViolation`）
  - `.filter(pred_fn)`（`pred_fn: fn(Item) -> Bool uses []`，非纯/异步报 `E_ITER_CALLBACK_EFFECT`）
  - `.map(map_fn)`（`map_fn: fn(Item) -> U uses []`）
  - `.chain(other_iter)`（两端 `Item` 剥离精化后基底须一致；合并借用根，任一端为借用视图则整体降格为借用管道视图）
- **8 类终端消费**（全部 `uses []`，`for` 循环体可执行任意 `uses [...]` 与 `await`）：
  - `for x in iter { ... }` / `iter.next() -> Option<Item>` / `iter.count() -> U64` / **`iter.sum() -> Item.strip_refinement()`（闭环 `Minor-03`：对 `Array<I64<1..=10>, 4>` 自动返回基底 `I64`）** / `iter.any(pred) -> Bool`（短路） / `iter.all(pred) -> Bool`（短路） / `iter.find(pred) -> Option<Item>`（短路） / `iter.fold(init: Acc, f) -> Acc`。
- **未消费惰性迭代器告警（`W_UNUSED_ITERATOR`，闭环 `Major-07`）**：
  - 对 `Stmt::Expr` 以及语句态 `Stmt::If` / `Stmt::Match` 丢弃的分支尾表达式，凡求值结果为内置迭代器或实现 `Iterator` 的类型，必发射 **`W_UNUSED_ITERATOR`**（且含警告不落盘静默缓存）。

---

## 5. 支柱 3：编译器原生白名单 `@derive(...)`、内建 `format(...)` 与 `.jbc` v0.3 最小扩展

### 5.1 `@derive` 白名单、内置预实现与静态准入矩阵（闭环 `Major-05` & `Critical-05`）

仅允许 5 个原生白名单项：`Eq`、`Clone`、`Debug`、`Bytes`、`Json`（重复报 `E_DERIVE_DUPLICATE`、未知报 `E_DERIVE_UNKNOWN`、修饰非类型项报 `E_DERIVE_INVALID_TARGET`）。内置标量（`Unit`/`Bool`/`I8..I128`/`U8..U64`/`Fixed`/`Bps`/`Str`）与满足对应字段约束的内置类型（`FixedStr`/`Array`/`RingBuf`/`Option`/`Result`）自动满足基础内置契约。

| 派生名 | 登记契约与方法 | `struct` | `enum`（非空） | 空 `enum {}` | `state` | `state machine` | 递归字段硬约束 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Eq`** | `impl Eq`: `fn eq(self, other: Self) -> Bool uses []`（`other` 只读不消费） | ✅ | ✅ | ✅ | ✅ | ✅ | 无 `StateView`/`Slice` |
| **`Clone`** | `impl Clone`: `fn clone(self) -> Self uses []` | ✅ | ✅ | ✅ | ✅ | ❌ | 禁 `MoveLinear` |
| **`Debug`** | `impl Debug`: `fn debug_str(self) -> Str uses []` | ✅ | ✅ | ✅ | ✅ | ✅ | 全可落内存类型 |
| **`Bytes`** | `impl Bytes`: `type Encoded = Array<U8, N>;` + `T::BYTES_LEN: U64` + `to_bytes(self)` + `from_bytes(buf: Slice<U8>) -> Result<Self, Str>` | ✅ | ✅ | ❌ | ✅ | ❌ | 禁 `MoveLinear`、禁 0 变体空枚举、禁 `Str`（`E_DERIVE_BYTES_UNSUPPORTED_FIELD`）、禁容器内嵌精化、`1 <= N <= MAX_STACK_TYPE_BYTES` |
| **`Json`** | `impl Json`: `to_json(self) -> Str` + `from_json(s: Str) -> Result<Self, Str>` | ✅ | ✅ | ❌ | ✅ | ❌ | 禁 `MoveLinear`、禁 0 变体空枚举、禁容器内嵌精化（字段级精化全额校验） |

### 5.2 确定性规范线协议（闭环 `Minor-02` & `Critical-05`）

1. **`Debug` 规范输出**：
   - `Struct`/`StateBlock`/`Enum`/`StateMachine` 统一经 **`canonical_name.rsplit("::").next()`** 剥离多包前缀取末段简名，确保单文件与多包输出一致；
   - `Unit` -> `"()"`；`Bool` -> `"true"`/`"false"`；整数 -> 十进制；`Fixed<scale=S>` -> 经 `i128` 无溢出格式化恰 `S` 位小数（`S == 0` 无小数点）；`Bps` -> `"{raw}_bps"`；`Str`/`FixedStr` -> 双引号 + 转义；`Struct`/`StateBlock` -> `"Name { f: v }"`（空 `"Name {}"`）；`Enum`/`StateMachine` -> 单元 `"E::V"` / 元组 `"E::V(v0)"` / 结构体 `"E::V { f: v }"`；`Option` -> `"Option::None"` / `"Option::Some(v)"`；`Result` -> `"Result::Ok(v)"` / `"Result::Err(e)"`；`Array`/`RingBuf` -> `"[v0, v1]"`（`RingBuf` 按 FIFO 序）。
2. **`Bytes` 确定性小端定长协议（零堆、零填充）**：
   - 由 `jian_vm::layout::compute_wire_bytes(layouts, lid)` 单源计算：`Unit = 0`（仅对合法非空顶层零字节结构体如 `struct Empty {}` 补 1 字节 `0x00`，0 变体空枚举直接拒绝！）；`Bool/I8/U8 = 1`；`I16/U16 = 2`；`I32/U32 = 4`；`I64/U64/Fixed/Bps = 8`；`I128 = 16`；`FixedStr<N> = 4 + N`（`u32` LE `len <= N` + `N` 字节，尾 `len..N` 严格写 0 且解码严检全 0 + 合法 UTF-8）；`Array<T,N> = N * wire(T)`；`RingBuf<T,N> = 4 + N * wire(T)`（FIFO 序 + 尾清零）；`Struct`/`StateBlock = sum(wire(f))`；`Enum`/`Option`/`Result = tag_bytes + max_v(sum(wire(f)))`（尾清零）；
   - `from_bytes` 强校 `buf.len() == expected`、合法 `Bool`/`tag`/UTF-8/清零尾部与全量 `FieldDesc::refinement`，失败一律返回 `Result::Err(msg)` 绝不 trap/panic，成功路径 **0 堆分配**。
3. **`Json` 确定性无损协议（RFC 8259 严格子集）**：
   - `Unit` -> `null`；`Bool` -> `true`/`false`；全部精确整数与 `Bps` -> 纯整数高精度十进制（绝不经 `f64`）；
   - **`Fixed<scale = S>`**：编码为恰 `S` 位小数带双引号精确字符串（如 `"123.45000000"`）；`from_json` 接受带双引号且含 `0..=S` 位小数的精确十进制字符串（如 `"123"` / `"12.5"` 右侧补零），拒绝 `> S` 位小数、科学计数法、非字符串数字与 `i64` 溢出；
   - **`Str`/`FixedStr<N>`**：RFC 8259 转义；解码器完整支持 UTF-16 代理对（如 `\uD83D\uDE00` -> `😀`），孤立高低代理项（`\uD800`）返回 `Result::Err` 绝不 panic；
   - **`Option<T>`**：当底层满足 `matches!(some_layout.kind, LayoutKind::Option { .. } | LayoutKind::Unit)` 时采用显式无歧义标签 `"None"` / `{"Some":v}`，否则采用自然 `null` / `v`；
   - **`Result<T, E>`** -> `{"Ok":v}` / `{"Err":e}`；**`Struct`/`StateBlock`** -> `{"f":v}`（解码拒未知键、重复键、缺字段）；**`Enum`** -> `"Var"` / `{"Var":[...]}` / `{"Var":{...}}`；**`Array`/`RingBuf`** -> `[...]`；
   - 防 DoS：最大递归深度 `64`、最大输入 `1 MiB`、全量 `FieldDesc::refinement` 校验，任何非法输入安全返回 `Result::Err`。

### 5.3 内建类型安全 `format(...)`

- `format("<fmt_literal>", arg0, ...)` -> `Str`（`uses []`）；首参必字面量（`E_FORMAT_NOT_LITERAL`），校验 `{}` 与 `{{`/`}}`（`E_FORMAT_SYNTAX`）及参数数量（`E_FORMAT_ARG_COUNT`）；参数须为内置可显示类型或实现 `Debug`（`E_FORMAT_ARG_TYPE`）；`Str`/`FixedStr` Display 模式去引号直出，用户自定义 `impl Debug` 调用其 `debug_str()`，由 `ConstStr` + `LayoutDebug(aux=1)` / `Call` + `StrConcat` 降级。

### 5.4 `.jbc` v0.3 最小 6 指令、Verifier P4/P5/P5B 与常驻字符串水位回收（闭环 `Critical-05` & `Major-06`）

- `JBC_FORMAT_MINOR` 升至 **`3`**（100% 兼容解码校验 v0.1/v0.2；`format_minor < 3` 出现以下 6 指令由 Verifier 报错拒绝；`E_JBC_UNSUPPORTED_VERSION.msg` 同步更新至 `0.1 / 0.2 / 0.3`）。

| Opcode (`RRR`) | 操作数 | Verifier P4 规则 | P5 `read_handles` | P5 `def_handles` | 运行期写屏障与说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0x9E` `LayoutDebug` | `dst: Str`, `a: val/ptr/view`, `b: L`, `aux ∈ {0,1}` | `L < len`; `a` 与 `L` 匹配（`I128` 查对） | `a`（若为句柄） | `dst` | `aux=0` Debug / `aux=1` Display |
| `0x9F` `LayoutToJson` | `dst: Str`, `a: val/ptr/view`, `b: L`, `aux = 0` | `L` 非/不含 `StateMachine` 且非 0 变体空枚举；`a` 与 `L` 匹配 | `a`（若为句柄） | `dst` | 编码至 `vm.strings`（受配额保护） |
| `0xAB` `LayoutFromJson` | `dst: MutPtr(ResL)`, `a: Str`, `b: TargetL`, `aux = 0` | `ResL = Result<TargetL, Str>`; `TargetL` 非/不含 `StateMachine` 与空枚举；`Hotfix`/`IS_ASYNC` 禁 `CONTAINS_STATE_OR_SM` | **`dst`, `a`** | `[]` | 强校 `dst.region == REGION_STACK` |
| `0xAC` `LayoutToBytes` | `dst: MutPtr(ArrL)`, `a: val/ptr/view`, `b: SrcL`, `aux = 0` | `SrcL` 不含 `Str`/`StateMachine`/空枚举；`ArrL = Array<U8, max(1, wire(SrcL))>`；`I128` 查对 | **`dst`** + `a`（若句柄） | `[]` | 强校 `dst.region == REGION_STACK`；0 堆分配 |
| `0xAD` `LayoutFromBytes` | `dst: MutPtr(ResL)`, `a: Slice(U8)`, `b: TargetL`, `aux = 0` | `ResL = Result<TargetL, Str>`; `TargetL` 不含 `Str`/`StateMachine`/空枚举；`Hotfix`/`IS_ASYNC` 禁 `CONTAINS_STATE_OR_SM` | **`dst`, `a`** | `[]` | 强校 `dst.region == REGION_STACK`；成功 0 堆分配 |
| `0xAE` `StrConcat` | `dst: Str`, `a: Str`, `b: Str`, `aux = 0` | 三操作数均为 `RegTy::Str` | `a`, `b` | `dst` | 受单串 `1 MiB` 与池上限保护 |

- **常驻 VM 动态字符串池 `O(1)` 静默期回收（闭环 `Major-06`）**：
  - `VmCore` 记录 `const_string_count = module.string_pool.len()`、`max_dynamic_strings = 1_000_000`、`max_dynamic_str_bytes = 64 MiB`、单串上限 `1 MiB`（越限报 `VmTrap::HostError`）；
  - 因冷态区 `cold_mem` 经 Verifier P2 硬保 `CONTAINS_STR == 0`，每次顶层调用完成并物化返回 `HostVal` 后，若 **`call_depth == 0 && in_flight_coros == 0 && active_handler.is_none()`**，立即执行 `O(1)` `strings.truncate(const_string_count); dynamic_str_bytes = 0;`（有在途协程时延后至最后一个协程完成归零时统一回收），确保 7×24 常驻服务高频 `format`/`to_json` 零泄漏！
- **JIT / AOT 桥接（闭环 `Critical-05`）**：
  - `JitRtTable` 新增第 17 槽（同步更新 `abi_ctx.rs` 17 槽布局单测）：
    `pub derive_or_str_op: extern "C" fn(*mut JitVmCtx, u32, u32, *const u64, *mut u64, u32) -> u32`
    （`op_aux = (op << 8) | aux`、`lid`、4 槽 `[dst, a_lo, a_hi_or_b, 0]`、`out_val`、`pc`），经 `catch_unwind` 直接调用 `VmCore::jit_derive_or_str_op` 单源实现；
  - `fn_is_strictly_pure_leaf` 不含此 6 指令，B1/B2/B3 热循环零退化；`JIAN_AOT_ABI_VERSION` 升至 **`2`**；
  - `export_abi_hash` 升至 `JIAN_EXPORT_ABI_V3\0`（纳入排序后的 `pub trait`、`pub const` 与关联公开类型/特征的 `impl`）。

---

## 6. 支柱 4：`const fn` / `const` 统一拓扑沙盒与 `embed_bytes` / `embed_str`

### 6.1 统一按需拓扑 DAG 常量求值（闭环 `Critical-03`）

- **静态约束**：
  - `const NAME: Ty = expr;` 必显式类型，`Ty` 仅允许纯值标量/`Str`/`FixedStr<N>`/`Array<T, N>`/无状态机 `Struct`/`Enum`/`Option`/`Result`（`<= 64 KiB`）；禁止局部变量/函数参数与作用域内可见 `const` 同名遮蔽（`E_CONST_SHADOWED`）；
  - `const fn` 必 `uses []`（`E_CONST_FN_EFFECT_FORBIDDEN`）、非 `async`（`E_CONST_FN_ASYNC_FORBIDDEN`）、无 `reads`/`with`/冷态/状态机（`E_CONST_FN_FORBIDDEN_CONSTRUCT`）、体内仅调 `const fn` 及纯内置方法（`E_CONST_CALL_NON_CONST`）。
- **废除 Pass 1/Pass 2 割裂，改为体检查前统一拓扑 DAG 求值**：
  1. 完成所有模块的符号名、`trait`/`impl`/`fn`/`const fn` 签名与 `const` 声明类型收集（容量槽暂保持 `ConstCap`）；
  2. 构建统一依赖图，节点包含 `TypeDefNode(T)`、`WireBytesNode(T::BYTES_LEN)`、`ConstNode(C)`、`ConstFnNode(F)`；执行三色 DFS 环检测，任何依赖环（如 `C1 -> C2 -> C1` 或 `S -> Array<U8, S::BYTES_LEN>`）立即报 `E_CONST_CYCLE` / `E_RECURSIVE_TYPE`；
  3. 按拓扑序依次解析：`const fn` 体静态检查 → `const` 初始化体检查并经 **`jian-core::mir` → `verify_jbc_bytes` → `jian-vm::Vm`（`fuel_limit = Some(1_000_000)`、`max_call_depth = 64`、`max_stack_bytes = 256 KiB`、`max_cold_bytes = 0`、`max_coroutines = 0`、`ConstNoopHost`）** 沙盒求值 → 将已算出的容量回填进依赖它的 `TypeDefNode(T)` 并计算 `wire_bytes(T)`；
  4. 沙盒遇 `OutOfFuel` 报 `E_CONST_EVAL_FUEL_EXCEEDED`，遇其余陷阱报 `E_CONST_EVAL_TRAP`；
  5. **100% 顶层 `const` 均在进入普通 `check_module_bodies` 前求值完毕**，使 `match` 常量模式（`CONST` / `MIN_C..=MAX_C` / `-CONST`）在 `checker_pat.rs` 中直接享有完整的精确区间穷尽与不可达分析，最终 `.jbc` 直接物化常量值零重复运行。

### 6.2 `embed_bytes` / `embed_str` 5 层路径沙盒与全链路工程联动（闭环 `Major-01`）

- **类型与配额**：`embed_bytes("rel/path")` 要求字面量路径（`E_EMBED_PATH_NOT_LITERAL`）、`1 <= N <= 65_536`（0 字节报 `E_EMBED_EMPTY_FILE`、超限报 `E_EMBED_TOO_LARGE`），返回 `Array<U8, N>`；`embed_str("rel/path")` 要求 `<= 1 MiB` 且合法 UTF-8（`E_EMBED_INVALID_UTF8`），按原始 UTF-8 字节返回 `Str`（不篡改 LF/CRLF）；单模块累计上限 `4 MiB`。
- **5 层路径沙盒**：① 拒空路径、`\0`、`\`、绝对路径与 `..` 段（`E_EMBED_PATH_ESCAPE`）；② 根目录锁死为所属包根目录（多包）或 `.jian` 父目录（单文件），无磁盘基目录报 `E_EMBED_NO_BASE_DIR`；③ 校验存在且为普通文件（`E_EMBED_FILE_NOT_FOUND`）；④ `fs::canonicalize` 强校 `canon_file.starts_with(&canon_root)` 拦软链接/Junction 逃逸（`E_EMBED_PATH_ESCAPE`）；⑤ 拒目录与设备文件。
- **全链路工程联动（闭环 `Major-01`）**：
  - `pkg::load_single_package` 在加载阶段词法扫描提取各模块的 `embed_*` 路径，走 5 层沙盒后以**原始未篡改字节**计算 SHA-256 并入 `content_sha256`（不做二进制 CRLF 替换！），并登记至 `ResolvedPkg::embedded_assets`；
  - `vendor_packages()` 同步复制 `embedded_assets` 至 `vendor/<pkg>-b<bucket>/`（复核零符号链接），保障离线 `--offline --frozen` 100% 自足；
  - `cache.rs` 缓存域升至 `jian-cache-v0.4.0-jbc0.3[-single]\0`，并将全部嵌入文件排序路径与原始字节 SHA-256 纳入缓存键（缺失/越权时跳过缓存直编报错）；
  - 新增 `check_source_with_base_dir(file, src, base_dir: Option<&Path>)`，`src/lsp.rs` 对 `file://` URI 传入真实父目录、对内存 `untitled:` 传 `None`。

---

## 7. 支柱 5：零配置确定性格式化器 `jian fmt`（闭环 `Major-07`）

- **CLI**：`jian fmt [--check] [--lang zh|en] [--locale-file <path>] [file.jian|dir|Jian.toml]`（默认 `.`，递归收集 `.jian` 并跳过 `target/`/`.git/`/`vendor/`/`node_modules/`/隐藏目录）；有语法错误绝不写盘返回非 0；`--check` 不写盘，不规范输出路径列表并返回 `1`；默认仅内容变更时原子写回（临时文件 + rename）。
- **引擎（`crates/jian-core/src/fmt.rs`）**：
  - 统一 4 空格缩进、统一 `\n` 行尾与文末单一 `\n`、剥离 BOM、无尾空白、多空行折为至多 1 空行；
  - **单调偏移游标式 Trivia 排空（Cursor-based Trivia Drain）**：维护单调递增注释游标 `comment_cursor`，在输出每个语法锚点/表达式内部运算符/空块闭合 `}` 及文件末尾 EOF 前排空所有早于当前偏移的 `//` 与 `/* ... */` 注释，保证表达式中间 `a /* mid */ + b`、空块 `{ // todo }` 与 EOF 尾注释 100% 保留；
  - **写盘前强自检不变量**：格式化产出文本后，立即重扫注释序列并与原文注释序列做 100% 文本等价核对，任何偏差直接拒绝写盘报错！
  - 双验证硬门槛：**100% 幂等 `fmt(fmt(s)) == fmt(s)`** + **格式化前后 `.jbc` SHA-256 逐字节一致**。

---

## 8. 诊断码清单、回归治理与分阶段施工计划

### 8.1 新增/更新诊断码（`locales/{zh,en}.messages` 100% 键对等，英文 0 CJK）

- **复用的存量诊断码（严守现有命名，闭环 `Minor-01`）**：`E_PARSE_INVALID_VISIBILITY`、`E_SLICE_ALIAS_MUTATION`、`E_SLICE_ESCAPE`、`E_AWAIT_HOLDING_VIEW_OR_SLICE`、`E_VISIBILITY_LEAK`、`E_PKG_UNDECLARED_EFFECT`、`E_SM_NOT_CLONEABLE`、`E_ASSIGN_IMMUTABLE`、`E_TYPE_MISMATCH`、`E_RECURSIVE_TYPE`、`E_RUST_BACKEND_UNSUPPORTED`；更新 `E_JBC_UNSUPPORTED_VERSION.msg` 支持 `0.1 / 0.2 / 0.3`。
- **新增诊断码**：
  - 词法/语法：`E_LEX_UNTERMINATED_COMMENT`、`E_RANGE_REQUIRES_ITER`
  - `trait`/`impl`/单态化：`E_TRAIT_SYNTAX_FORBIDDEN`、`E_TRAIT_METHOD_QUALIFIER_FORBIDDEN`、`E_TRAIT_EFFECT_SUPERSET`、`E_TRAIT_READS_SUPERSET`、`E_TRAIT_NOT_IN_SCOPE`、`E_IMPL_REQUIRES_TRAIT`、`E_IMPL_BUILTIN_DERIVE_ONLY`、`E_IMPL_ORPHAN`、`E_IMPL_DUPLICATE`、`E_IMPL_INVALID_TARGET`、`E_IMPL_SM_MUT_SELF_FORBIDDEN`、`E_IMPL_MISSING_ITEM`、`E_IMPL_UNKNOWN_ITEM`、`E_IMPL_SIG_MISMATCH`、`E_METHOD_AMBIGUOUS`、`E_MOVE_OUT_OF_BORROWED_SELF`、`E_GENERIC_FN_QUALIFIER_FORBIDDEN`、`E_MONO_LIMIT_EXCEEDED`
  - 惰性 `Iterator`：`E_ITER_ZERO_STEP`、`E_ITER_CALLBACK_EFFECT`、`E_ITER_CHAIN_TOO_DEEP`、`W_UNUSED_ITERATOR`（Warning）
  - `@derive`/`format`：`E_DERIVE_UNKNOWN`、`E_DERIVE_DUPLICATE`、`E_DERIVE_INVALID_TARGET`、`E_DERIVE_UNSUPPORTED_TARGET`、`E_DERIVE_BYTES_UNSUPPORTED_FIELD`、`E_FORMAT_NOT_LITERAL`、`E_FORMAT_SYNTAX`、`E_FORMAT_ARG_COUNT`、`E_FORMAT_ARG_TYPE`
  - `const`/`embed_*`：`E_CONST_SHADOWED`、`E_CONST_FN_EFFECT_FORBIDDEN`、`E_CONST_FN_ASYNC_FORBIDDEN`、`E_CONST_FN_FORBIDDEN_CONSTRUCT`、`E_CONST_CALL_NON_CONST`、`E_CONST_CYCLE`、`E_CONST_INVALID_TYPE`、`E_CONST_EVAL_FUEL_EXCEEDED`、`E_CONST_EVAL_TRAP`、`E_EMBED_PATH_NOT_LITERAL`、`E_EMBED_PATH_ESCAPE`、`E_EMBED_FILE_NOT_FOUND`、`E_EMBED_EMPTY_FILE`、`E_EMBED_TOO_LARGE`、`E_EMBED_INVALID_UTF8`、`E_EMBED_NO_BASE_DIR`

### 8.2 存量回归治理与 `v0.4.0` 收官（闭环 `Major-04`）

- `tests/ui_harness.rs`：`ui_pass_suite` 升级为主验 `compile_source_to_jbc` + `verify_jbc_bytes`（仅对未命中 `E_RUST_BACKEND_UNSUPPORTED` 的历史子集附加跑 `compile_to_rust`）；
- 同步更新 `tests/v020_coverage_hardening.rs` AST 构造字段与 `crates/jian-jit/src/abi_ctx.rs` 17 槽 `JitRtTable` 布局单测；
- 预留 Step 4 `std::hot` 动态 JSON 值命名为 `JsonVal`（避免与内置 `trait Json` 冲突）；
- 收官阶段将 4 个 Crate 与 VS Code 插件升版至 **`0.4.0`**，同步 `SKILL.md`/`README.md`/`AGENTS.md`（不主动 `git push` 或打 Tag）。

### 8.3 分阶段实施计划（Phase A–E）

- **Phase A**：`.jbc` v0.3 6 指令 + `compute_wire_bytes` + `VmCore` 单源编解码器与顶层 `strings` `O(1)` 回收 + `JitRtTable` 17 槽与 `JIAN_AOT_ABI_VERSION = 2` + 主词法器块注释/BOM/5 关键字/`@` + AST/Parser（Turbofish、`(a..b).iter()`、`ConstCap`、常量模式）+ 双语目录全登记。
- **Phase B**：`trait`/`impl`/受限单态化 + 双层惰性 `Iterator` + `W_UNUSED_ITERATOR` + `audit_visibility_leaks` / `aggregate_and_verify_pkg_effects` + MIR 降级与三端对拍。
- **Phase C**：`@derive(Eq, Clone, Debug, Bytes, Json)` + 内置契约预注册 + `T::BYTES_LEN` + `StateView<S>` 只读转发 + `format(...)` + `export_abi_hash` V3。
- **Phase D**：统一拓扑 DAG `const fn`/`const` `jian-vm` 沙盒求值 + 5 层沙盒 `embed_*`（打通 `pkg.rs`/`vendor`/`cache.rs`/`lsp.rs`）+ `crates/jian-core/src/fmt.rs` 游标排空格式化器与 `jian fmt [--check]` + `lsp.rs` 全同步。
- **Phase E**：全量测试矩阵、Release 性能与 L2/L4 复验、`Gemini Carbon (High)` 二阶段对抗评审闭环、升版 `v0.4.0` 与文档同步。

---

## 9. 完整测试用例设计矩阵

落盘于 `tests/step3b_traits_and_iterators.rs`、`tests/step3b_derive_const_embed_fmt.rs`、`crates/jian-jit/tests/step3b_jit_aot_parity.rs` 与扩展 `tests/ui/` 双语快照。

### 9.1 支柱 1：`trait` / `impl` / 受限单态化（T1-01 ~ T1-14）

| 用例编号 | 类型 | 覆盖场景与精确断言 |
| :--- | :---: | :--- |
| `T1-01` | 正例 | `trait` 含关联类型 `type Out;`、只读 `self`、`mut self`、无 `self` 关联函数；`struct`/`enum`/`state` 各自 `impl`，Tier-0 / JIT / AOT 三端结果完全一致 |
| `T1-02` | 正例 | `uses [...]` 上限子集律：`trait` 声明 `uses [Console, Log]`，`impl A` 写 `uses [Log]`、`impl B` 写 `uses []`；受限泛型 `fn run<T: Worker>(x: T)` 效应取上限，实测 `with Log` 拦截正常 |
| `T1-03` | 正例 | 标量 `mut self`（本包 `trait` 实现于 `I64`）原地修改与临时右值调用，验证 `StoreVal`/`LoadVal` 回写三端一致 |
| `T1-04` | 正例 | 受限静态多态函数（单/双类型参数与 `T::Out` 投影）、推导调用与显式 Turbofish **`foo::<Bar>(x)`** / 跨模块 **`alias::foo::<Bar>(x)`**；**多参比较 `outer(a < b, c > (d + 1))` 零误判回归**；多 `trait` 同名歧义消解 `TraitA::foo(x)`（验证 `Trait::m(x)` 同样不消费只读 `self` 且正确写回标量 `mut self`） |
| `T1-05` | 反例 | `E_TRAIT_EFFECT_SUPERSET`、`E_TRAIT_READS_SUPERSET` |
| `T1-06` | 反例 | `E_TRAIT_SYNTAX_FORBIDDEN`（继承/泛型 trait/GAT/无界 `<T>`/`T: A + B`）、`E_TRAIT_METHOD_QUALIFIER_FORBIDDEN`（`async`/`const`）、`E_PARSE_INVALID_VISIBILITY`（`pub impl`） |
| `T1-07` | 反例 | `E_IMPL_REQUIRES_TRAIT`、`E_IMPL_BUILTIN_DERIVE_ONLY`（禁手写 `impl Eq/Clone/Bytes/Json`）、`E_IMPL_DUPLICATE`、`E_IMPL_INVALID_TARGET`（`StateView`/`Slice`/`Option`/带精化 `I64<0..=10>`） |
| `T1-08` | 反例 | `E_IMPL_MISSING_ITEM`、`E_IMPL_UNKNOWN_ITEM`、`E_IMPL_SIG_MISMATCH`、`E_TRAIT_NOT_IN_SCOPE`、`E_METHOD_AMBIGUOUS` |
| `T1-09` | 反例 | Move 与精化不变性：`E_MOVE_OUT_OF_BORROWED_SELF`（含**只读 `self` 内消费型 `match self` 解构 Move 子字段**）、不可变变量调 `mut self`（`E_ASSIGN_IMMUTABLE`）、活跃 `Slice` 借用期调 `mut self`（`E_SLICE_ALIAS_MUTATION`）、**精化左值 `let mut x: I64<0..=10>` 与冷态精化字段调 `mut self` 静态拒绝 `E_TYPE_MISMATCH`** |
| `T1-10` | 反例 | 状态机与冷热隔离：`E_IMPL_SM_MUT_SELF_FORBIDDEN`（含 `mut self`、无 `self` 关联函数、`step`/`is_terminal` 同名方法与返回状态机）、`hotfix` 禁对 `StateBlock` 写 `mut self`/`from_*`、`state` 禁依赖 `hotfix` `trait` |
| `T1-11` | 反例 | 多包防火墙攻防：**跨主版本兼容桶 `(foo@1, foo@2)` 孤儿规则精确按 `pkg_id` 隔离（`E_IMPL_ORPHAN`）**、**依赖包仅在 `impl` 方法中越权使用效应触发 `E_PKG_UNDECLARED_EFFECT`**、**`impl PubTrait for PubType { type Out = PrivTy; }` 与 `pub fn f<T: PrivTrait>` / `pub const C: PrivTy` 均触发 `E_VISIBILITY_LEAK`** |
| `T1-12` | 反例 | `E_MONO_LIMIT_EXCEEDED` 与 `E_GENERIC_FN_QUALIFIER_FORBIDDEN` |
| `T1-13` | 正例 | 内置类型 `I64`/`Price`/`FixedStr<8>`/`Option<I64>` 直接满足 `<T: Eq>` / `<T: Clone>` / `<T: Debug>` / `<T: Bytes>` / `<T: Json>` 泛型调用 |
| `T1-14` | 边界 | `StateMachine` 实现全只读 `self` `trait` 后，调用 `ord.inspect()` 不消费 `ord`，随后正常 `ord.step(...)` |

### 9.2 支柱 2：双层惰性 `Iterator`（T2-01 ~ T2-10）

| 用例编号 | 类型 | 覆盖场景与精确断言 |
| :--- | :---: | :--- |
| `T2-01` | 正例 | `Array`/`Slice`/`RingBuf`（含 wrap-around）/ `(a..b).iter()` / `(a..=b).iter()` 全量三端对拍；含极值边界 **`(5_i64..=3_i64).iter()` 空闭区间、`(i64::MIN..=i64::MIN).iter()`、`(u64::MAX..=u64::MAX).iter()`** |
| `T2-02` | 正例 | 6 类惰性组合子串联（`take`/`skip`/`step_by`/`filter`/`map`/`chain`）+ 8 类终端消费者（含 **`Array<I64<1..=10>, 4>` `.iter().sum()` 返回基底 `I64`**），验证短路不触发后续溢出陷阱 |
| `T2-03` | 正例 | 拥有型一等值迭代器：自定义 `struct FibIter` + `impl Iterator`、`for v in fib.take(10)`（循环体内含 `Console.println` 与 `await`）+ 泛型 `<I: Iterator<Item = I64>>` 传入自定义迭代器与 `(0_i64..10_i64).iter().filter(is_even)` |
| `T2-04` | 警告 | `W_UNUSED_ITERATOR`：覆盖 `Stmt::Expr`、语句态 `Stmt::If` 与 `Stmt::Match` 丢弃的 `Iterator`；验证含告警不写静默缓存；终端消费不告警 |
| `T2-05` | 反例 | `impl Iterator` `next` 声明 `uses [Console]` 报 `E_TRAIT_EFFECT_SUPERSET`；回调含效应/异步报 `E_ITER_CALLBACK_EFFECT`；裸 `(0..5)` 无 `.iter()` 报 `E_RANGE_REQUIRES_ITER` |
| `T2-06` | 反例 | 借用管道视图非逃逸防护：传入泛型 `sum_iter(arr.iter())` 报 **`E_SLICE_ESCAPE`**；`for x in arr.iter().filter(p) { arr[0_u64] = 1; }` 报 **`E_SLICE_ALIAS_MUTATION`**；`for x in arr.iter().filter(p) { let _ = await Ch.ping(x); }` 报 **`E_AWAIT_HOLDING_VIEW_OR_SLICE`** |
| `T2-07` | 反例 | `step_by(0_u64)` 静态报 `E_ITER_ZERO_STEP`；动态 0 步长三端触发 `RequiresViolation`；17 层嵌套链报 `E_ITER_CHAIN_TOO_DEEP` |
| `T2-08` | L4 | `CountingAllocator` 验证冷路径 `arr.iter().filter(...).map(...).sum()` **0 次堆分配** |
| `T2-09` | 边界 | 自定义无限 `Iterator` 在有限 `--fuel` 下于 Tier-0 / JIT / AOT 精确同 PC 触发 `OutOfFuel` |
| `T2-10` | 回归 | `for i in 0..n` 维持 `Stmt::ForRange` `LoopIncLt*` 热循环不退化 |

### 9.3 支柱 3：`@derive`、`format(...)` 与 `.jbc` v0.3（T3-01 ~ T3-13）

| 用例编号 | 类型 | 覆盖场景与精确断言 |
| :--- | :---: | :--- |
| `T3-01` | 正例 | `@derive(Eq, Clone, Debug, Bytes, Json)` 覆盖嵌套 `struct`（含空 `struct Empty {}` 1 字节编码）/ `enum` / `state` / `Fixed`（`scale=0,8,12` 与 `i64::MIN`）/ `Bps` / `I128`（含 `LayoutToBytes` 16 字节 4 槽 FFI 对拍！）/ `U64::MAX` / `FixedStr` / `RingBuf` / `Option<Option<I64>>` / `Option<Unit>` / `Result` / `Array`，全无损往返且多包 `Debug` 简名一致，三端 100% 等价 |
| `T3-02` | 正例 | `T::BYTES_LEN` 用于 `const` 与 `Array<U8, T::BYTES_LEN>`；**固定外部金标字节向量对拍**（手工小端字节与 `to_bytes()` 逐字节匹配、零填充恒 `0x00`） |
| `T3-03` | 正例 | `hotfix module` 经 `StateView<S>` 调 `view.debug_str()` / `view.to_json()` / `view.to_bytes()` 成功且不克隆冷块；`a.eq(b)` 不消费 `MoveCloneable` 实参 |
| `T3-04` | 正例 | `format("id={} px={} name={} {{ok}}", id, px, fs)`、用户自定义 `impl Debug` 脱敏打印与 Display 去引号三端对拍 |
| `T3-05` | 反例 | `from_bytes` 恶意输入全返 `Result::Err`：截断、尾随字节、非法 `Bool=2`、越界 `Enum` tag、非零 padding、非法 UTF-8 `FixedStr`、`RingBuf` `len > cap`、字段精化区间越界 |
| `T3-06` | 反例 | `from_json` 攻防：**UTF-16 代理对 `\uD83D\uDE00` 正例与孤立 `\uD800` 反例**、**`Fixed` 短小数 `"12.5"` 正例与超小数位/非字符串反例**、畸形语法、未知键、重复键、缺字段、整数溢出、65 层嵌套、字段精化越界 |
| `T3-07` | 反例 | `@derive` 静态拦截：`E_DERIVE_UNKNOWN`、`E_DERIVE_DUPLICATE`、`E_DERIVE_INVALID_TARGET`、`StateMachine` 与 **0 变体空枚举 `enum Empty {}`** 禁 `Bytes`/`Json`、`Bytes` 禁 `Str` 字段与容器内嵌精化、`hotfix` 禁调 `StateBlock::from_*` |
| `T3-08` | 反例 | `format(...)` 静态拦截：`E_FORMAT_NOT_LITERAL`、`E_FORMAT_SYNTAX`、`E_FORMAT_ARG_COUNT`、`E_FORMAT_ARG_TYPE` |
| `T3-09` | 兼容/安全 | v0.1 & v0.2 旧 `.jbc` 兼容全过；v0.2 夹带 `0x9E..0xAE` 被 Verifier 拒；v0.3 错配 `ResultLayout` / 未初始化 `MutPtr` / `Hotfix` 或 `IS_ASYNC` 调 `LayoutFromBytes(StateBlock)` / 写 `REGION_COLD` 均被 Verifier 或写屏障 Fail-Closed 拦截；旧 `JIAN_AOT_ABI_VERSION = 1` `.jaot` 必被 `AotEngine` 拒绝 |
| `T3-10` | L4 | `CountingAllocator` 验证冷路径 `to_bytes()` 与 `from_bytes()` 成功路径 **0 次堆分配** |
| `T3-11` | 常驻/防 DoS | 循环 `StrConcat` 超上限安全返回 `VmTrap::HostError`；**连续 5,000 次顶层调用高频 `format`/`to_json` 验证 `VmCore::strings.len()` 恒回卷至 `const_string_count` 零增长（有在途协程时延迟至协程清空后回卷）** |
| `T3-12` | ABI | 修改 `pub trait`、`pub const` 或 `pub impl` 后 `export_abi_hash`（V3）确定性变化 |
| `T3-13` | 布局单测 | `abi_ctx::tests::jit_vm_ctx_and_rt_table_repr_c_alignment` 核验 17 槽 `JitRtTable` `#[repr(C)]` 严格对齐 |

### 9.4 支柱 4：`const fn` / `const` 沙盒与 `embed_bytes` / `embed_str`（T4-01 ~ T4-11）

| 用例编号 | 类型 | 覆盖场景与精确断言 |
| :--- | :---: | :--- |
| `T4-01` | 正例 | `const fn` 递归/循环查表、定点算术、`FixedStr`/`Array`/`struct`/`enum`/`@derive(Bytes/Json)` 与 `const` 用于容量及 `match` 常量模式（含 `MIN_C..=MAX_C` 与 `-CONST` 穷尽性），编译期求值与运行期调用位级一致 |
| `T4-02` | 正例 | **交错 DAG 容量正例**：`const TAG_CAP = 8` → `@derive(Bytes) struct Header { tag: FixedStr<TAG_CAP> }` → `const PKT_CAP = Header::BYTES_LEN + 4` → `struct Packet { raw: Array<U8, PKT_CAP> }` 完整拓扑解算通过；跨包 `pub const` / `pub const fn` 正常导入 |
| `T4-03` | 正例 | `embed_bytes("assets/lut.bin")` 与 `embed_str("assets/msg.txt")` 在单文件、多包工程与 `build --exe [--aot]` 脱离原文件后运行一致 |
| `T4-04` | 缓存/Vendor | 修改嵌入资产后 `~/.jian/cache/` 立即击穿重编且 `Jian.lock` `--frozen` 检出漂移；**含 `embed_bytes`/`embed_str` 的依赖包执行 `jian vendor` 后删除上游并在 `--offline --frozen` 下构建运行通过** |
| `T4-05` | 反例 | `E_CONST_FN_EFFECT_FORBIDDEN`、`E_CONST_FN_ASYNC_FORBIDDEN`、`E_CONST_FN_FORBIDDEN_CONSTRUCT`、`E_CONST_CALL_NON_CONST`、`E_CONST_SHADOWED` |
| `T4-06` | 反例 | `E_CONST_CYCLE`（直接/三节点环与 **`struct Loop { b: Array<U8, Loop::BYTES_LEN> }` 自引用环**）、`E_CONST_INVALID_TYPE` |
| `T4-07` | 反例 | `const fn` 超 100 万步触发 `E_CONST_EVAL_FUEL_EXCEEDED`；溢出/除零/越界/`requires`/精化越界触发 `E_CONST_EVAL_TRAP` 且编译器零崩溃 |
| `T4-08` | 反例 | `embed_*` 5 层沙盒：`E_EMBED_PATH_NOT_LITERAL`、`E_EMBED_PATH_ESCAPE`（绝对路径、`../`、`a\b`、`\0`、目录内软链接逃逸）、`E_EMBED_FILE_NOT_FOUND`、`E_EMBED_EMPTY_FILE`、`E_EMBED_TOO_LARGE`、`E_EMBED_INVALID_UTF8` |
| `T4-09` | 隔离/LSP | 子包 `embed_str("../root_secret.txt")` 拦截；内存 `untitled:` 无基目录报 `E_EMBED_NO_BASE_DIR`；`file://` LSP 单文件正常解析同目录 `embed_*` |
| `T4-10` | 反例 | `--backend rust` 遇到全部 Step 3B 新特性均报 `E_RUST_BACKEND_UNSUPPORTED` |
| `T4-11` | 回归 | `tests/ui_harness.rs` 全量既有 67 组 + 新增 Step 3B UI 双语快照通过 |

### 9.5 支柱 5：`jian fmt`、LSP、双语目录与收官门禁（T5-01 ~ T5-07）

| 用例编号 | 类型 | 覆盖场景与精确断言 |
| :--- | :---: | :--- |
| `T5-01` | 幂等/等价 | 仓内全量 `examples/**/*.jian`、`tests/ui/pass/**/*.jian` 与全部 Step 3B 新语法运行 `jian fmt`：100% 满足 `fmt(fmt(s)) == fmt(s)`，且前后 `.jbc` SHA-256 逐字节一致 |
| `T5-02` | 注释保真 | **表达式内嵌 `a /* mid */ + b`、空块 `{ // todo }`、空结构体 `struct S { /* empty */ }`、文件尾 EOF 注释、UTF-8 BOM 与 CRLF 输入**，验证 100% 注释零丢失、一步幂等且数字下划线/后缀与字符串转义零篡改 |
| `T5-03` | CLI 行为 | `jian fmt --check` 规范返回 `0`、脏格式返回 `1` 且不写盘；语法错误文件返回非 `0` 且原文一字不改；原子写回无 `.tmp` 残留 |
| `T5-04` | LSP | `jian lsp` 对含 `trait`/`impl`/`const`/`const fn`/`@derive`/`embed_*`/`format` 文档返回完整大纲符号、悬浮文档与跳转定义且零 panic |
| `T5-05` | 双语/快照 | `locales/zh.messages` 与 `locales/en.messages` 100% 键对等且英文 0 CJK；`E_LEX_UNTERMINATED_COMMENT` 块注释未闭合双语诊断通过 |
| `T5-06` | 回归/性能 | 全量既有 350+ 测试 + Step 3A Release 基准（B1/B2/B3 `>= 70%` of `rustc -O`、B4 `< 10 ms`、AOT `>= 5x`、L2 101 万轮零偏差、L4 零堆）零退化 |
| `T5-07` | 发版门禁 | 四命令双特性 Clippy 零警告 + 测试全绿 + `cargo-llvm-cov` 核心模块行覆盖率 `>= 85%`、全仓 `>= 80%` |
