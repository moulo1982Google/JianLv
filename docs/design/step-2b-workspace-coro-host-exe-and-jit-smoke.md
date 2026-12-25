# 简律 (Jian / JianLv) Step 2B (`v0.3.0` Phase 2) 设计与测试用例规格书

> **文档状态**：Rev.2 · 对抗审卷全量闭环修订版（逐项闭环 Rev.1 全部 `5 Critical + 6 Major + 3 Minor`，提请 `Gemini Carbon (High)` 二轮复审）
> **前置基线**：Step 2A (`a444e98`) 已全量落地并通过双阶段独立审卷（`Jian-MIR`、`.jbc` v0.1、6 阶段强制校验器、纯 Rust Tier-0 `jian-vm`、PUC-Lua 5.4.7 擂台 B1 `1.25x` / B2 `1.67x` / B3 `1.09x` / B4 `9.61ms`）。
> **对应路线图**：[`docs/roadmap-to-1.0.md`](../roadmap-to-1.0.md) §1.2、§1.4、§2.2（Step 2 下半场，收官后即达成 `v0.3.0` 全部硬准出门槛）。

---

## 1. 目标、硬约束与非目标边界

### 1.1 本阶段五大核心交付

1. **四 Crate Cargo Workspace 架构拆分**：在不破坏任何既有测试、CLI 入口与性能门禁的前提下，将仓内代码切分为 `crates/jian-vm`（纯安全零依赖运行时底座）、`crates/jian-core`（纯安全零依赖编译器前端与 MIR）、`crates/jian-jit`（独立隔离的 Cranelift JIT Crate）与根包 `jian`（CLI + `std::host` + `lsp` + 兼容门面），彻底隔离 `unsafe` 与重型 JIT 依赖。
2. **单线程有界无栈协程（`async fn` / `await`）**：在 `hotfix` 与 `normal` 模块引入直接等待（Direct-Await）无栈协程语法、静态安全检查、MIR 纯帧槽无悬垂指针降级、`.jbc` v0.2 指令与 Verifier P4 跨挂起点反向活性证明，以及 `jian-vm` 有界协程帧池（`spawn_coro` / `resume_coro` / `cancel_coro` / `in_flight_coroutines`）。
3. **词法作用域 `with` 效应处理器、`std::host` 虚拟内置包与确定性 `JWAL_V1`**：实现结构化 `HostVal` 跨边界递归封送（彻底支持含动态 `Str` 的 `HttpReq`/`Result<_, Str>`）、链式非重入 `HandlerNode` 运行期栈、Verifier 精确效应栈权限证明、显式导入的 `import std::host::{ ... }` 零外部依赖宿主驱动（含纯标准库 HTTP/1.1）及支持多协程乱序重放的 `JWAL_V1`；跑通真实 `examples/web_hello.jian`（无端口 Mock + 真实 loopback TCP）。
4. **单文件独立可执行体（`jian build --exe`）与全依赖内容寻址全局缓存（`~/.jian/cache/`）**：尾部拼接 `.jbc` + 52 字节 `"JIAN_EXE_V1\0"` 校验尾标实现 5ms 零链接器出包；上线覆盖全部可达 `Jian.toml` + `.jian` + `Jian.lock` 的零信任并发安全缓存。
5. **Cranelift 极简 JIT 冒烟通路（`crates/jian-jit`）**：基于 `cranelift-* 0.138`（MSRV `1.97.0`）拉通核心 35 条无栈帧标量与只读平展字段子集，精确对齐 Tier-0 的 64 位带区标签指针解码、`IntOverflow`/`FixedOverflow`/`DivByZero`/`Unreachable`/`OutOfFuel` 陷阱码与动态 `since_safepoint` Fuel 计费，完成 Tier-0 vs Tier-1 差分对拍与 B1 加速实锤。

### 1.2 硬约束红线（不可妥协）

| 编号 | 约束内容 | 校验方式 |
| :--- | :--- | :--- |
| **H-01** | `crates/jian-vm`、`crates/jian-core` 与根包 `jian` 必须声明 `#![forbid(unsafe_code)]` 且**零第三方外部依赖**；**全仓仅允许 `crates/jian-jit` 引入 `cranelift-*` 与最小审计 `unsafe` 块**（须开启 `#![deny(unsafe_op_in_unsafe_fn)]` 并逐块标注 `// SAFETY:`） | `T1-01..03` 静态审计 + `cargo clippy --workspace --all-targets -- -D warnings` |
| **H-02** | 默认特性构建的 `jian` CLI（`cargo build --release`，不启用 `jit` feature）仍满足 Step 2A 全部性能红线：体积 `< 2.2 MiB`、B1/B2/B3 `> 1.0x` PUC-Lua 5.4.7、B4 `.jbc` 冷启 Median `< 10ms` | `benchmarks/run_benchmarks.ps1 -StrictGate` |
| **H-03** | 所有诊断码必须成对登记于 `locales/zh.messages` 与 `locales/en.messages`，运行期 `{detail}` 一律使用语言无关 ASCII 技术记号，`--lang en` 零中文泄露 | `zh_and_en_catalogs_have_exact_key_parity` + `T1-04` |
| **H-04** | 所有既有 Step 1A / 1B / 2A 语义测试与示例（含 `examples/futures_order.jian` 自定义 `effect Clock`、`--emit rust` / `--backend rust` 既有子集）100% 绿灯；全仓简体中文注释与中文 Conventional Commits | `cargo test --workspace --all-targets` + `cargo test --features jit` |
| **H-05** | 零信任字节码加载：无论来源是文件、`JIAN_EXE_V1` 尾部载荷、`~/.jian/cache/` 缓存，还是传给 `crates/jian-jit` 的模块，**必须先通过 6 阶段 `verify_jbc_bytes` / `verify_module` 产出 `VerifiedModule`** | Rust 类型系统强制 |

### 1.3 明确非目标（留待 Step 3+）

- ❌ 不引入一等 `Future<T>` 类型、泛型异步组合子（`join!` / `select!`）、多线程 `Work-Stealing` 异步运行时或堆分配 `Box<dyn Future>`；
- ❌ 不引入多发（multi-shot）代数效应续体克隆（`perform` / `resume`）；`with` 严格为词法作用域非重入调用重定向；
- ❌ 不在 `jian-jit` 中实现全量指令集、`async` 协程 JIT 恢复、SourceMap 或 `--aot`（留待 Step 3）；
- ❌ 不引入 `tokio` / `hyper` / `reqwest` / `serde` 等重型第三方依赖。

---

## 2. 四 Crate Cargo Workspace 架构与既有门禁平滑升级（闭环 `Major-01` / `Major-06`）

### 2.1 拓扑与无环依赖图

```text
                  ┌──────────────────────────────────────────┐
                  │  root package: `jian` (v0.3.0)           │
                  │  #![forbid(unsafe_code)]                 │
                  │  src/lib.rs (统一 re-export 门面)         │
                  │  src/main.rs (CLI + JIAN_EXE_V1 自解包)   │
                  │  src/host.rs (std::host + HostLoop)      │
                  │  src/lsp.rs  (离线跨文件 LSP)             │
                  └────────┬──────────────┬─────────────┬────┘
                           │ (必选 path)  │ (必选 path) │ (可选 feature="jit")
                           ▼              ▼             ▼
          ┌───────────────────────┐  ┌──────────────┐  ┌─────────────────────────┐
          │ crates/jian-core      │  │              │  │ crates/jian-jit         │
          │ #![forbid(unsafe_code)]│  │              │  │ #![deny(unsafe_op_...)] │
          │ 0 external deps       │  │              │  │ cranelift-* 0.138       │
          │ ast/lexer/parser/     │  │              │  │ JitVmCtx + Smoke JIT    │
          │ types/checker*/pkg/   │  │              │  └────────────┬────────────┘
          │ manifest/project_check│  │              │               │ (path)
          │ layout_build/mir/     │  │              │               │
          │ codegen/cache/exe_bld │  │              │               │
          └───────────┬───────────┘  │              │               │
                      │ (path)       │              │               │
                      ▼              ▼              ▼               ▼
          ┌──────────────────────────────────────────────────────────────────┐
          │ crates/jian-vm  (#![forbid(unsafe_code)], 0 external deps)       │
          │ abi / diag / i18n / sha256 / layout / jbc / jbc_verify /         │
          │ vm (Tier-0 + 有界无栈协程池 + 链式 HandlerNode + 结构化 HostVal)   │
          │ wal (JWAL_V1) / exe_pack (JIAN_EXE_V1 只读校验解析)               │
          └──────────────────────────────────────────────────────────────────┘
```

### 2.2 精确模块切分、CI 升级与既有测试对齐清单

1. **`crates/jian-vm/src/abi.rs`**：抽离 `ModuleKind`、`IntWidth`、`MAX_FIELDS_PER_RECORD`、`MAX_ENUM_VARIANTS`、`is_forbidden_hotfix_effect_name` 及 `decode_ptr` / `encode_ptr` / `REGION_STACK` / `REGION_COLD` 公共常量与解码函数（同时供 `jian-vm` 与 `jian-jit` 共用，杜绝双份魔数漂移）。
2. **`layout.rs` 清晰一分为二**：
   - `crates/jian-vm/src/layout.rs`：纯运行期布局结构、`validate_layout_table`、`ColdSchemaHash` 与 `verify_cold_schema_entries`（零 AST/`Ty` 依赖）。
   - `crates/jian-core/src/layout_build.rs`：`LayoutBuilder`、`ExportedFnAbi` 与 `compute_export_abi_hash`（闭环 `Major-06`：`compute_export_abi_hash` 同步纳入 `fn.is_async: bool` 以及全部公开 `pub effect` 的方法名、参数/返回规范类型与 `is_async`，杜绝 `pub fn` 与 `pub async fn` 互改碰撞）。
   - 根门面 `src/lib.rs` 中 `pub mod layout { pub use jian_vm::layout::*; pub use jian_core::layout_build::*; }` 保持全部既有 `jian::layout::*` 路径零破坏。
3. **`locales/{zh,en}.messages` 单一真源**：由 `crates/jian-vm/src/i18n.rs` 以 `include_str!("../../../locales/zh.messages")` / `include_str!("../../../locales/en.messages")` 静态嵌入，不复制文件。
4. **既有 5 处仓库测试/CI 的明确平滑升级（闭环 `Major-01`）**：
   - `tests/step1a_match_containers_slice.rs:1318`、`tests/step1b_cli_lsp.rs:315,338`、`tests/step2a_cli_disasm.rs:240`：由原先“单 Crate 根 `Cargo.toml` `[dependencies]` 绝对为空”平滑升级为“校验 `crates/jian-vm` 零依赖、`crates/jian-core` 仅 `path = "../jian-vm"`、根 `Cargo.toml` 仅本地 `path = "crates/..."` 依赖，并递归审计 `crates/jian-vm/src`、`crates/jian-core/src` 与根 `src/` 全量 `#![forbid(unsafe_code)]` 且零 `unsafe` 关键字”。
   - `tests/step2a_cli_disasm.rs:163` 与 `tests/step2a_jbc_verifier.rs:1039`：默认输出版本升至 `JBC v0.2` 后同步更新反汇编版本断言为 `JBC v0.2`，并将 v0.1 向下兼容验证收口至 `T4-08` 固定 v0.1 字节向量。
   - `.github/workflows/ci.yml`：升级为 `cargo test --workspace --all-targets`、`cargo test --features jit --test step2b_jit_smoke` 与 `cargo clippy --workspace --all-targets -- -D warnings`。
   - `.github/workflows/coverage.yml`：将 `cargo llvm-cov --all-targets` 升级为 `cargo llvm-cov --workspace --all-targets`，确保 `crates/jian-vm`、`crates/jian-core`、`crates/jian-jit` 全部纳入发版覆盖率门禁。
5. **`src/lsp.rs` 与 `--emit rust` / `--backend rust` 边界（闭环 `Major-06`）**：
   - `src/lsp.rs`（`parse_source_lossy` 容错解析、符号大纲、悬浮类型签名与补全）同步支持 `async fn`、`await`、`with ... in` 与 `std::host` 虚拟包补全。
   - 旧 Rust 代码生成后端（`--emit rust` / `--backend rust`）继续 100% 兼容 Step 1A/1B/2A 全部同步子集；遇到 Step 2B 新增语法（`async fn`/`await`/`with`）或非 `Console` 的 `std::host` 效应时，返回规范双语诊断 **`E_RUST_BACKEND_UNSUPPORTED`**，严禁 `todo!()` panic 或生成非法 Rust 代码。

---

## 3. 单线程有界无栈协程（`async fn` / `await`）（闭环 `Critical-02` / `Critical-03` / `Major-03` / `Minor-01`）

### 3.1 词法、语法与无歧义解析分层

- **新增关键字**：`async`、`await`（与第 4 节 `with`、`in` 复用既有词法规则）。
- **函数与效应声明**：
  ```ebnf
  FnDecl       ::= Visibility? "async"? "fn" Ident "(" ParamList? ")" "->" Type
                   ("reads" "[" PathList? "]")?
                   "uses" "[" PathList? "]"
                   ("requires" Expr)* ("ensures" Expr)* Block
  EffectMethod ::= "async"? "fn" Ident "(" ParamList? ")" "->" Type ";"
  ```
- **唯一规范 `await` 表达式与精确 `parser.rs` 优先级分层（闭环 `Major-03`）**：
  ```ebnf
  AwaitAtom ::= "await" CallCallee "(" ArgList? ")"
  CallCallee ::= QualifiedPath                       // f(...) 或 pkg::sub::f(...)
               | QualifiedPath "." Ident             // Eff.m(...) 或 alias::Http.next_req(...)
  ```
  - **精确解析分层**：`await` 在 `parse_primary`（原子层）立即解析紧随其后的单个直接调用 `CallCallee(ArgList)`，构造 `ExprKind::Await(Box<Expr>)`；随后交由外层 `parse_postfix` 绑定后续 `?`、`.field`、`.method(...)`、`[idx]`，再交由外层 `parse_unary` 绑定前缀 `!` / `-`！
  - **零歧义效果**：
    - `await alias::Http.next_req(sid)?` 唯一解析为 `(await (alias::Http.next_req(sid)))?`；
    - `!await check_ok(x)` 唯一解析为 `!(await check_ok(x))`；
    - `(await fetch_rec()).id` 合法；`await (f())` 因无一等 `Future` 值在语法层直接报清晰解析诊断，维持唯一规范写法。

### 3.2 七条编译期静态安全铁律（`checker.rs` / `checker_move.rs`）

| 诊断码 | 触发条件（精确无盲区） |
| :--- | :--- |
| **`E_ASYNC_IN_STATE_MODULE`** | 在 `state module` 中声明 `async fn`，或在 `state machine` 转移体/守卫中出现 `await` |
| **`E_AWAIT_IN_SYNC_FN`** | 在非 `async fn` 函数体，或 `requires`/`ensures`/`when` 纯谓词中出现 `await` |
| **`E_ASYNC_CALL_MUST_AWAIT`** | 调用 `async fn` 或 `async` 效应方法时未作为 `ExprKind::Await` 直接子调用 |
| **`E_AWAIT_NON_ASYNC`** | `ExprKind::Await` 的目标为普通同步函数或同步效应方法 |
| **`E_ASYNC_FORBIDDEN_SLEEP`** | ① `await` 调用目标效应方法名为 `sleep`（如 `Timer.sleep` / `Clock.sleep` / 任意 `*.sleep`）；② **（闭环 `Minor-01`）**声明名为 `sleep` 的 `async fn`，或 `await sleep(...)` / `await mod::sleep(...)` 自由异步函数调用 |
| **`E_AWAIT_HOLDING_VIEW_OR_SLICE`** | **（闭环 `Major-03` 四路全覆盖）**：<br>① `async fn` 形参或 `reads [...]` 含 `StateView<S>`、`Slice<T>` 或 `Option<Slice<T>>`；<br>② `async fn` 内局部绑定（含 `let` 与 **`match` 模式绑定**）的 `StateView`/`Slice`/`Option<Slice>` 在某 `await` 前定义且在 `await` 后被使用，或**经 `for` 循环回边在下一轮迭代中被使用**；<br>③ **`for x in <slice_expr> { ... await ... }`** 匿名切片/视图迭代器体内包含任何 `await`；<br>④ **同表达式左到右求值**中，位于某 `await` 之前的子表达式或接收者产出 `StateView`/`Slice`/`Option<Slice>`（如 `f(a.as_slice(), await g())`、`(a.as_slice()).get(await g())`、`Option::Some(a.as_slice())` 与含 `await` 兄弟参数并列） |
| **`E_ASYNC_FORBIDDEN_STATE_OR_SM`** | **（闭环 `Critical-03` 统一前后端规则）**：`async fn` 的签名（参数/返回）、局部变量、`match` 绑定与匿名临时表达式一律静态禁止涉及任何 `CONTAINS_STATE_OR_SM` 类型（`StateBlock`、`state machine` 及嵌套包含它们的 `Struct`/`Enum`/`Option`/`Result`/`Array`/`RingBuf`）。冷状态读取须置于同步辅助函数中提取为纯值快照后再进入 `async fn` 编排——由此从根源消除前后端冲突、匿名临时值跨 `await` 逃逸以及协程取消撕毁线性状态机的可能 |

### 3.3 MIR 纯帧槽重构（闭环 `Critical-02` / `Critical-03`）

为彻底消除跨 `Await*` 存活任何 `MutPtr` / `ConstPtr` 寄存器，Step 2B 对 `crates/jian-core/src/mir.rs` 实施以下确定性重构（对所有同步/异步函数均适用，零运行期开销）：

1. **目标槽位与聚合中间值全面改用纯索引表示**：
   ```rust
   #[derive(Clone, Copy, Debug)]
   enum SlotTarget {
       /// 局部帧槽索引（写入前即时通过 FrameSlotPtr 物化短命 MutPtr）
       Local { slot_idx: u32, lid: LayoutId },
       /// 当前函数的 sret 隐式参数 r0（唯一允许跨 Await* 存活的协程内栈指针）
       Sret { lid: LayoutId },
   }

   enum MirVal {
       Unit,
       Reg(u16),
       I128(u16),
       /// 聚合内存值一律携带帧槽索引而非预先物化的指针寄存器
       Slot { slot_idx: u32, lid: LayoutId },
       /// 仅用于同步函数直接透传的只读视图/切片/非逃逸指针；async 函数中严禁跨 Await* 持有
       Ptr { reg: u16, lid: LayoutId, is_mut: bool },
   }
   ```
   - `Stmt::Let`、`lower_if`、`lower_match`、`lower_struct_lit`、`lower_array_lit` 全部传递 `Option<SlotTarget>`，**绝不在求值子表达式之前预发射 `FrameSlotPtr`**；仅在子表达式（含 `await`）全部完成、紧邻 `CopyBytes` / `Store*` / `InitVariant` / `VariantStoreField` / `Call` 实参窗口装载前即时物化短命 `FrameSlotPtr`（并仅在同一无 `Await*` 的连续指令段内使用）。
   - `Stmt::Assign`（如 `arr[i].f = await g()`）：对可能含 `await` 的赋值，先求值索引 `i`（标量寄存器）与右值 `await g()`（落入临时标量寄存器或临时 `Slot`），**全部 `await` 完成后再物化目标地址 `MutPtr` 并写入**（完全符合左值索引先求值、零指针跨挂起）。
   - `lower_for_iter`（如 `for x in arr { await ... }`）：对本地 `Array`/`RingBuf` 迭代，保存的是 `container_slot: u32` 而非预先物化的 `ConstPtr` 寄存器；每轮循环头读取元素前按需发射短命 `FrameSlotPtr`，读出纯值元素后指针立即死亡（对 `Slice<T>` 迭代，静态规则 `E_AWAIT_HOLDING_VIEW_OR_SLICE` 已禁止循环体内含 `await`）。
2. **`IS_ASYNC` 函数入口聚合形参拷贝序言（闭环 `Critical-03`）**：
   - `IS_ASYNC` 函数合法接受按值传递的纯值聚合形参（ABI 编码为 `RegTy::ConstPtr(lid)`，如 `async fn handle(req: HttpReq)`）；
   - MIR 在函数入口序言（首个语句 / `requires` / `Await*` 之前）立即为每个 `ConstPtr(lid)` 形参分配独立本地 `frame_slot`，执行 `CopyBytes` 将入参字节拷入本帧槽，并将该形参绑定为 `LocalVar::Slot { slot_idx, lid }`（后续 `body` 与 `ensures` 均从本地 `frame_slot` 读取）。入口 `ConstPtr` 形参寄存器在入口序言结束后立即永久失活，永不跨 `Await*` 存活！
3. **`slot_ptr_reg` 缓存策略**：在 `IS_ASYNC` 函数中禁用跨指令缓存 `slot_ptr_reg`（或每次遇到任何基本块边界 / `Await*` 清空），并在 `opt_hoist_loop_invariants` 优化中禁止将任何 `MutPtr`/`ConstPtr` 产生指令（`FrameSlotPtr`/`Field*Ptr`/`Elem*Ptr`）外提到含 `Await*` 的循环外。

### 3.4 `.jbc` v0.2 格式与 Verifier 强校验（闭环 `Critical-03` / `Major-06`）

- **版本号与向下兼容**：`JBC_FORMAT_MAJOR = 0`、`JBC_FORMAT_MINOR = 2`。解码器同时支持 `v0.1` 与 `v0.2`；**当 `format_minor == 1` 时，解码与校验器严格禁止出现 `fn_flags::IS_ASYNC`、非空 `effect_handlers` 及操作码 `0xA7..=0xAA`**（防版本混淆绕过）。
- **新增标志、字段与安全配额（`jbc_limits`）**：
  - `fn_flags::IS_ASYNC: u32 = 1 << 4`；
  - `EffectMethodDesc` 新增 `pub is_async: bool`（v0.1 默认 `false`，v0.2 编码为严格 `0/1` 字节）；
  - `jbc_limits` 新增 `MAX_EFFECT_HANDLERS: usize = 4_096`、`MAX_HANDLER_CAPTURES: usize = 256`、`MAX_HANDLER_DEPTH: usize = 64`，在 `decode_jbc` 预分配前与 `verify_module` 中双重硬检。
- **新增指令**：`AwaitEffect = 0xA7`（`CALL`）、`AwaitCall = 0xA8`（`CALL`）、`PushHandler = 0xA9`（`CALL`）、`PopHandler = 0xAA`（`RRR`）。
- **Bytecode Verifier 异步硬校验（P3/P4/P5）**：
  1. `IS_ASYNC` 函数约束：禁止 `IS_COLD_STATE` / `IS_SM_STEP`；`reads_states` 必须为空；形参禁止 `StateView` / `Slice` / `OptSlice` / `MutPtr`（`has_sret` 的 `r0` 除外）；允许纯值 `ConstPtr(lid)` 形参（要求布局 `lid` 不含 `CONTAINS_STATE_OR_SM`）；全部 `frame_slots` 与 `sret` 布局均禁止含 `CONTAINS_STATE_OR_SM`（`E_JBC_ASYNC_VIOLATION`）。
  2. 指令归属约束：`AwaitEffect`/`AwaitCall` 仅允许在 `IS_ASYNC` 函数中出现；`AwaitEffect` 目标必须 `is_async == true`（同步 `EffectCall` 必须 `is_async == false`）；`AwaitCall` 目标必须 `IS_ASYNC`（同步 `Call` 必须 `!IS_ASYNC`）。
  3. **P4 跨挂起点反向活性证明**：对每个 `IS_ASYNC` 函数执行固定点反向寄存器活性分析（准确建模 `use`/`def` 集合，包括 `Call`/`Await*` 的连续实参窗口与 `I128` 寄存器对）；在每条 `AwaitEffect` 与 `AwaitCall` 的出口活跃寄存器集合 `live_out[pc]` 中，**严禁存在任何 `MutPtr`（`has_sret` 的 `r0` 除外）、`ConstPtr`、`StateView`、`Slice` 或 `OptSlice`**，否则硬拒并报 **`E_JBC_ASYNC_VIOLATION`**！
  4. `HAS_MAIN` 入口 `entry_fn_id` 允许同步 `() -> I64` 或异步 `async () -> I64`（`!has_sret && param_reg_slots == 0 && ret_reg_ty == I64`）。

### 3.5 `jian-vm` 有界无栈协程帧池与隔离内存契约（闭环 `Critical-03`）

- **配额配置（`VmConfig` 新增）**：
  - `max_coroutines: usize = 1024`（硬上限 `65_536`）
  - `max_coro_stack_bytes: usize = 64 * 1024`
  - `max_coro_regs: usize = 4096`
  - `max_coro_call_depth: u32 = 64`
  - `max_coro_pool_bytes: usize = 16 * 1024 * 1024`
- **代际防 ABA 句柄**：`CoroHandle { slot: u32, gen: u32 }`（复用槽位递增 `gen` 跳过 0；过期/已完结/已取消句柄调用 `resume_coro` 返回 `VmTrap::InvalidCoroHandle`）。
- **私有协程栈隔离（闭环 `Critical-03` 关键防线）**：
  - 每个活跃 `CoroInstance` 拥有完全私有的 `reg_stack: Vec<u64>`、`stack_mem: Vec<u8>`（永不重分配，满足单协程上限且计入 `max_coro_pool_bytes`）、嵌套挂起栈 `suspended_frames: Vec<SuspendedFrame>`（每帧记录 `f_idx, pc, reg_base, frame_base, dst, active_handler`）及私有 `handler_nodes: Vec<HandlerNode>`。
  - **顶层 `spawn_coro` 封送规则**：顶层 `sret` 返回槽与全部聚合 `ConstPtr` 实参字节**一律分配在当前 `CoroInstance.stack_mem` 的 `[0..entry_frame_base)` 私有头部区域内**（绝不使用共享 `vm.stack_mem`！），随后通过 `std::mem::swap` 将该 `CoroInstance` 的 `reg_stack`/`stack_mem`/`handler_nodes` 临时换入 `Vm` 寄存器与栈槽上下文执行；挂起或退出（含 Trap）时无条件通过守卫还原 `Vm` 原缓冲区，确保多协程间、以及协程与同步调用间 **0 共享栈别名、0 污染**。
  - **精确热更排空计数**：`Vm::in_flight_coroutines(&self) -> usize` 精确等于当前 `Suspended` 槽位数；`Ready`、Trap 或 `cancel_coro` 立即回收槽位与内存配额并递减计数。

---

## 4. 结构化 `HostVal`、`with` 效应处理器、`std::host` 与 `JWAL_V1`（闭环 `Critical-01` / `Critical-04` / `Major-01` / `Major-03` / `Major-04`）

### 4.1 结构化 `HostVal` 双向递归封送协议（闭环 `Critical-01`）

为使宿主驱动（`Http` / `Process` / `Timer` / 自定义扩展）与离线 `JWAL_V1` 完整支持任意含动态 `Str` 的结构体、`Option`、`Result`、`Enum`、`Array`、`FixedStr` 与 `RingBuf`，扩展 `crates/jian-vm` 的 `HostVal` 为自包含值树：

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVal {
    Unit,
    Bool(bool),
    I8(i8), I16(i16), I32(i32), I64(i64), I128(i128),
    U8(u8), U16(u16), U32(u32), U64(u64),
    Str(String),
    /// 纯 POD 无 Str 快速字节通道（向后兼容既有 CaptureHost 用例与零拷贝场景）
    Bytes(Vec<u8>),
    /// `Slice<T>` 只读切片（若元素不含 Str 则传 SliceBytes，含 Str 则自动解封为 Array(Vec<HostVal>)）
    SliceBytes { elem_stride: usize, len: usize, data: Vec<u8> },
    /// 结构体 / StateBlock 字段顺序列表（与 LayoutKind 字段顺序 1:1 对齐）
    Record(Vec<HostVal>),
    /// Option / Result / Enum / StateMachine / StateMachineError 变体（tag + 变体字段列表）
    Sum { tag: u16, fields: Vec<HostVal> },
    /// 定长数组或含 Str 切片
    Array(Vec<HostVal>),
    /// 固定容量 UTF-8 串
    FixedStr(String),
    /// 逻辑顺序环形缓存（head 起逻辑第 0..len 项）
    RingBuf(Vec<HostVal>),
}
```

- **双向确定性封送（全部封装于 `Vm` 内部，宿主无需碰 `vm.strings`）**：
  - **VM → Host（入参解封 `unmarshal_layout_to_host_val`）**：
    - 当 `Layout` 标志含 `CONTAINS_STR`（如 `HttpReq`、`Result<HttpReq, Str>`、`Slice<Str>`）时，VM 自动按 `LayoutKind` 递归解封为 `Record`/`Sum`/`Array`，并将每个 `LayoutKind::Str` 的 `u64` 句柄还原为真实 `HostVal::Str(self.strings[h].clone())`；
    - 对不含 `Str` 的纯 POD 聚合/切片，沿用既有 `HostVal::Bytes` / `HostVal::SliceBytes` 以保持 Step 2A `t3_19` 等既有宿主测试 100% 兼容（且 WAL 编码层亦对两者统一处理）。
  - **Host → VM（`sret` / `resume_coro` 回写 `marshal_host_val_to_layout`）**：
    - 宿主既可返回结构化 `HostVal::Record` / `HostVal::Sum`（如 `Result::Ok(HttpReq { ... })` = `HostVal::Sum { tag: 0, fields: vec![HostVal::Record(vec![U64, Str, Str, Str])] }`），也可对无 `Str` POD 类型返回 `HostVal::Bytes`；
    - 回写过程递归校验字段数、类型匹配、`Bool <= 1`、UTF-8 合法性与长度 `<= FixedStr::cap`、`RingBuf` 容量、合法和类型 `tag`、**每个 `FieldDesc.refinement` 区间（违约抛 `VmTrap::RefinementViolation`）**，遇到 `HostVal::Str(s)` 时由 VM 自动调用 `self.intern_dynamic_str(&s)` 写入有效 `u64` 句柄，且填充字节全部强制清零（零脏尾字节）！

### 4.2 `with` 词法效应处理器、Verifier 精确效应栈与链式 `HandlerNode`（闭环 `Critical-04` / `Major-03`）

- **语法与静态规则**：
  ```ebnf
  WithExpr   ::= "with" Path "{" WithMethod* "}" "in" Block
  WithMethod ::= "async"? "fn" Ident "(" ParamList? ")" "->" Type Block
  ```
  1. `Path` 必须解析为可见 `effect`（支持 `std::host::Http` 或别名 `Http`）；`hotfix module` 严禁 `with` 绑定任何高危效应（`is_forbidden_hotfix_effect_name` → `E_HOTFIX_FORBIDDEN_EFFECT`）。
  2. 方法集合与目标效应精确 1:1 匹配（`E_WITH_MISSING_METHOD`、`E_WITH_UNKNOWN_METHOD`、`E_WITH_SIG_MISMATCH`）。
  3. **效应消除律**：`in { body }` 内目标效应 `Eff` 由本处理器提供，不再要求外层函数声明 `uses [Eff]`；处理器各方法体自身所调用的效应（含转发同名外层效应）必须包含于外层函数的 `uses [...]`（或外层更外围 `with`）之中。
  4. **严格标量/`Str` 捕获律（闭环 `Major-03` 消除 §4.1/§4.2 冲突）**：处理器方法体仅允许读取外层作用域的不可变**标量原语（`Unit`/`Bool`/`I8..I128`/`U8..U64`/`Fixed`/`Bps`）与 `Str`** 绑定；捕获任何 `let mut` 绑定、任何聚合类型（含 `ValueCopy` 结构体/枚举/数组/`Option`/`Result`/`FixedStr`）、任何 `Move` 类型或任何视图/切片，一律静态报 **`E_WITH_CAPTURE_FORBIDDEN`**。
- **`.jbc` v0.2 `EffectHandlerDesc` 与 Verifier 精确效应栈证明（闭环 `Critical-04`）**：
  - `JbcModule.effect_handlers: Vec<EffectHandlerDesc>` 编码于 `EffectTable` v0.2 末尾（受 `MAX_EFFECT_HANDLERS = 4_096`、`MAX_HANDLER_CAPTURES = 256` 配额硬检）。
  - `PushHandler(arg_base, handler_id)` / `PopHandler` 的 **Verifier P4 强不变量**：
    1. 每个 PC 维护精确的活跃已处理效应栈 **`active_eff_stack: Vec<u16>`**（上限 `MAX_HANDLER_DEPTH = 64`）；任意控制流汇合点的 `active_eff_stack` 必须**逐层 `eff_id` 完全一致**（杜绝 `if` 压 `Clock`、`else` 压 `Http` 同深度混流伪造权限），否则报 **`E_JBC_HANDLER_BALANCE`**！
    2. `PopHandler` 要求栈非空；`Ret`/`RetI128`/`RetVoid` 要求栈为空（`E_JBC_HANDLER_BALANCE`）。
    3. `Call`/`AwaitCall`/`EffectCall`/`AwaitEffect` 的效应放行集合为 `caller.required_effects ∪ active_eff_stack`（满足 `T3-01` 纯函数消除效应！）。
    4. **`PushHandler(hid)` 权限上界强校验（封堵间接效应提权）**：对 `effect_handlers[hid].method_fn_ids` 中每一个目标方法函数 `mf` 强制校验：
       - `mf.required_effects ⊆ caller.required_effects ∪ active_eff_stack_BEFORE_PUSH`（**严禁包含本次新压入的 `handler.eff_id`**，从校验层锁死非重入外层透传语义）；
       - `mf.reads_states ⊆ caller.reads_states`；
       - 若 `caller.module_kind == Hotfix`：必须 `!effects[handler.eff_id].is_forbidden_hotfix` 且对每个 `mf` 施加完整 Hotfix 调用防火墙（`E_JBC_HOTFIX_VIOLATION`）；
       - `mf` 的形参签名精确等于 `[sret?, captures..., method_params...]`、`ret_reg_ty` 匹配且 `IS_ASYNC == method.is_async`。
- **VM 链式 `HandlerNode` 树栈（闭环 `Critical-04` 嵌套处理器不死循环不损毁外层栈）**：
  ```rust
  struct HandlerNode {
      handler_id: u32,
      eff_id: u32,
      captures: Vec<u64>,       // 仅含纯值标量 / I128 / Str 句柄
      parent: Option<usize>,    // 指向压入本层之前的父节点
  }
  ```
  - 每次函数调用帧（含 `SuspendedFrame`）携带 `active_handler: Option<usize>` 与进入帧时的 `saved_node_len: usize`；
  - `PushHandler` 追加新节点 `{ ..., parent: cur_active }` 并令 `cur_active = Some(new_idx)`；`PopHandler` 令 `cur_active = nodes[idx].parent`；
  - 命中某 `HandlerNode` `k` 调度处理器方法时：子帧以 **`active_handler = nodes[k].parent`** 启动！子帧内部即便再次嵌套 `with`（追加指向 `nodes[k].parent` 的新分支节点）或 `await` 挂起恢复，均完全不暴露 `k` 自身且绝不破坏调用方被暂停的外层链；调用方恢复后仍持有原来的 `cur_active`，函数退帧（正常返回或 Trap）时按帧边界安全回收节点。

### 4.3 `std::host` 内置虚拟标准库包（闭环 `Major-01` / `Major-04`）

为 100% 保护既有 `examples/futures_order.jian` 与 `tests/` 中自定义 `effect Clock` 零命名冲突、且杜绝单文件伪造同名宿主效应，**`std::host` 实现为编译器内置零文件虚拟包**：
- **导入语法**：`import std::host::{ Clock, Log, Timer, Process, Http, HttpReq };` 或 `import std::host as host;`（支持 `host::Http.bind(...)`）；`Console` 继续全局默认可见（同时亦支持 `import std::host::Console;`）。
- **规范 `canonical_id`**：内置效应固定为 `"Console"`、`"std::host::Clock"`、`"std::host::Log"`、`"std::host::Timer"`、`"std::host::Process"`、`"std::host::Http"`；`validate_jbc_runnable_main` 仅放行上述精确 `canonical_id` 且方法签名 100% 匹配内置表的效应（用户自定义的 `"Clock"` 或 `"dep@0.1::Http"` 均被严格拒绝！）。
- **完整规范签名表（`src/host.rs`，纯 Rust 标准库 `#![forbid(unsafe_code)]`）**：

| 效应 | Hotfix 允许 | 规范方法签名 | 安全与资源硬边界 |
| :--- | :---: | :--- | :--- |
| `Console` | 是 | `fn print(msg: Str) -> I64;`<br>`fn println(msg: Str) -> I64;` | 同步写 `stdout` |
| `std::host::Clock` | 是 | `fn now_ms() -> I64;`<br>`fn monotonic_ns() -> U64;` | `SystemTime` / 单调 `Instant` |
| `std::host::Log` | 是 | `fn info(msg: Str) -> Unit;`<br>`fn warn(msg: Str) -> Unit;`<br>`fn error(msg: Str) -> Unit;` | 结构化写 `stderr` |
| `std::host::Timer` | 是 | `fn schedule_ms(delay_ms: U64, token: U64) -> U64;`<br>`fn cancel(timer_id: U64) -> Bool;`<br>`async fn next_expired() -> Result<U64, Str>;` | **（闭环 `Major-04`）** 单线程 `BinaryHeap` 定时器队列（上限 4,096 个在途定时器）；`next_expired()` 等待最近到期定时器的 `token`（与 `E_ASYNC_FORBIDDEN_SLEEP` 静默阻塞 `sleep` 清晰区分：业务可显式注册取消令牌并由事件循环统一调度） |
| `std::host::Process` | **禁止** | `fn spawn(cmd: Str, arg: Str) -> Result<I64, Str>;` | `std::process::Command`（零 `fork`），返回退出码或错误描述 |
| `std::host::Http` | 是（受 `allow_effects` 管控） | `fn bind(addr: Str) -> Result<U64, Str>;`<br>`fn local_port(server_id: U64) -> Result<U16, Str>;`<br>`async fn next_req(server_id: U64) -> Result<HttpReq, Str>;`<br>`fn respond(req_id: U64, status: U16, body: Str) -> Result<Unit, Str>;`<br>`fn close(server_id: U64) -> Unit;` | **（闭环 `Major-04`）** 纯 `std::net::TcpListener` HTTP/1.1：`MAX_HTTP_SERVERS = 16`、`MAX_INFLIGHT_HTTP_REQS = 256`、请求头上限 `16 KiB`、请求体上限 `1 MiB`、**单请求总截止时间 `10s`（防 Slowloris）**、`status` 强校核 `100..=599`、`Content-Length` 按 UTF-8 字节长计算、`close` 清理关联监听与挂起连接 |

- 内置结构体 `std::host::HttpReq { pub req_id: U64, pub method: Str, pub path: Str, pub body: Str }`。
- **单线程 `HostLoop` 统一驱动（闭环 `Major-04`）**：`src/host.rs` 提供 `run_jbc_with_std_host(verified, config, wal_mode)`——同步 `main` 直跑 `Vm::run_main`；`IS_ASYNC` `main` 经 `Vm::spawn_coro` → 轮询 `StdHost`（监听 `TcpListener` 非阻塞/短轮询 + `Timer` 最小堆最近到期时间）→ `Vm::resume_coro` 直至 `Ready(I64)`。`jian run`、`jian run foo.jbc` 快路径与 `JIAN_EXE_V1` 独立可执行体三路统一复用同一驱动！

### 4.4 多协程确定性 `JWAL_V1` 录制与离线回放（闭环 `Critical-01` / `Major-04`）

- **文件头（72 字节）**：`magic = *b"JWAL_V1\0"`（8B）+ `jbc_sha256: [u8; 32]` + `cold_schema_hash: [u8; 32]`。
- **四类确定性事件流（单条上限 `16 MiB` 防 OOM）**：
  1. `SyncCall { seq: u64, effect_id, method, args_sha256, outcome: Result<HostVal, String> }`
  2. `AsyncCallReady { seq: u64, effect_id, method, args_sha256, outcome: Result<HostVal, String> }`
  3. `AsyncCallPending { seq: u64, effect_id, method, args_sha256, wait_token: u64 }`
  4. `AsyncResume { seq: u64, wait_token: u64, outcome: Result<HostVal, String> }`
- **自包含确定性值编码**：所有 `outcome` 与 `args_sha256` 均基于 §4.1 结构化 `HostVal`（UTF-8 原文、而非瞬态字符串池句柄）做小端规范编码，离线回放无需任何真实 OS/网络，且支持多协程按原始乱序 `AsyncResume(wait_token)` 序列 100% 位级重放！
- **Fail-Closed 校验**：魔数/截断/越界 → `E_WAL_BAD_FORMAT`；`jbc_sha256` / `cold_schema_hash` / `seq` / 事件种类 / `effect_id` / `method` / `args_sha256` / `wait_token` 任意不符 → `E_WAL_MISMATCH`；条目提前耗尽或运行结束仍有未消费残余条目 → `E_WAL_TRUNCATED`。

---

## 5. 单文件可执行体（`JIAN_EXE_V1`）与全局 `.jbc` 缓存（闭环 `Major-02` / `Minor-02`）

### 5.1 单文件打包协议（`jian build --exe`）

- **CLI**：`jian build --exe <file.jian|dir|Jian.toml|file.jbc> -o <out_exe> [-p <pkg>] [--offline] [--frozen] [--no-cache]`
- **二进制布局**：`[纯净宿主二进制] + [.jbc 字节 (jbc_len)] + [52B 小端尾标: jbc_len: u64, jbc_sha256: [u8; 32], magic: *b"JIAN_EXE_V1\0"]`。
- **加固细则（闭环 `Minor-02`）**：
  1. 启动探测（`src/main.rs` 入口）：先查 `file_len`；若 `file_len < 52` 直接跳过走常规 CLI（杜绝 `SeekFrom::End(-52)` 报错）；命中魔数后校验 `120 <= jbc_len <= file_len - 52 && jbc_len <= 64 MiB`，核算 `sha256 == jbc_sha256`（失配报 `E_EXE_PACK_INVALID` 非零退出），再经强制 `verify_jbc_bytes` + `StdHost`/`HostLoop` 运行；运行期触发 `VmTrap` 时输出双语诊断并以退出码 **`101`** 退出（与 `jian run` 一致）。
  2. 自重打包剥离防误剥：读取 `current_exe()` 时仅在**同时满足** `file_len >= 52 + 120`、`magic == "JIAN_EXE_V1\0"`、`120 <= jbc_len <= file_len - 52` 且旧载荷 `sha256 == jbc_sha256` 时才剥离旧载荷与尾标。
  3. 禁止自覆盖：规范化比较 `-o <out>` 与 `current_exe()`，若指向同一文件立刻拒绝（`E_EXE_PACK_INVALID`）；原子落盘采用 `<out>.<pid>.<seq>.tmp` 写完后 `rename`（Unix 自动设 `0o755`）。

### 5.2 全依赖内容寻址全局 `.jbc` 缓存（闭环 `Major-02`）

- **目录优先级**：`JIAN_CACHE_DIR` > `%USERPROFILE%\.jian\cache`（Windows）/ `$HOME/.jian/cache`（Unix）。
- **严格校验顺序与全输入指纹（堵死防火墙绕过）**：
  1. **多包工程**：必须**先执行 `pkg::resolve_package_graph`**（完整跑完 `--frozen` / `--offline` / MVS / `Jian.toml` 合法性校核），再对 `ResolvedGraph` 中**全部可达包**计算缓存键：
     `key = sha256("jian-cache-v0.3.0-jbc0.2" || target_kind || member_pkg || sorted_all_reachable_packages(pkg_id, manifest_sha256(Jian.toml), sorted_all_src_files(norm_rel_path, sha256(bytes))) || root_jian_lock_sha256)`。
     由此确保修改任意 `Jian.toml`（`layer`、`allow_effects`、`[override]`、`deny_duplicate_majors`）、任意可达依赖源码或 `Jian.lock`，100% 立即击穿旧缓存！
  2. **单文件**：`key = sha256("jian-cache-v0.3.0-jbc0.2-single" || sha256(src_bytes))`。
  3. **Warning 保真原则**：仅当编译输出 `warnings.is_empty()` 时才落盘缓存（含 Warning 的编译不写缓存，保证每次运行不吞告警）。
  4. **零信任与并发安全**：落盘路径 `<cache_dir>/jbc/<key[0..2]>/<key>.jbc`，临时文件命名为 `<key>.<pid>.<atomic_seq>.tmp`；Windows/多线程下若 `rename` 失败且目标 `<key>.jbc` 已存在，自动清理 `.tmp` 视为良性完成；任意缓存 IO 失败降级为内存直编运行不阻塞主流程；命中缓存后**强制通过 `verify_jbc_bytes`**，校验失败自动删坏缓存并透明重编。

---

## 6. Cranelift 极简 JIT 冒烟通路（`crates/jian-jit`）（闭环 `Critical-05` / `Major-05`）

### 6.1 Crate 边界与跨平台 C-ABI 约定

- 仅 `crates/jian-jit` 引入 `cranelift-{codegen,frontend,jit,module,native} = "0.138"`，强制 `#![deny(unsafe_op_in_unsafe_fn)]` 与逐块 `// SAFETY:` 审计注释。
- 所有 JIT 函数与注册进 `JITBuilder` 的运行时辅助符号**统一使用 `module.isa().default_call_conv()`**（在 Windows x64 自动匹配 `WindowsFastcall`，在 Linux x64/aarch64 自动匹配 `SystemV`），彻底消除跨平台 ABI 差异。
- `jian-vm` 导出的纯 Rust `fast_mul_price_qty` / `fast_mul_fixed_bps` 不直接裸传函数指针，而是在 `crates/jian-jit` 内封装为显式 `extern "C"` 符号（溢出直接写 `ctx.trap_code = TRAP_FIXED_OVERFLOW` 并返回 `0`）：
  - `extern "C" fn jit_rt_mul_price_qty(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64`
  - `extern "C" fn jit_rt_mul_fixed_bps(ctx: *mut JitVmCtx, a: i64, b: i64, pc: u32) -> i64`

### 6.2 共享 `JitVmCtx` 精确内存布局与 35 指令冒烟子集

```rust
#[repr(C)]
pub struct JitVmCtx {
    pub cold_ptr: *const u8,
    pub cold_len: usize,
    pub stack_ptr: *const u8,
    pub stack_len: usize,
    pub fuel_remaining: u64,
    pub fuel_limit: u64,
    pub check_fuel: u8,
    pub _pad: [u8; 3],
    pub trap_code: u32, // 0 = Ok; 1..=9 精确一一映射 VmTrap
    pub trap_pc: u32,
    pub _pad2: u32,
    pub trap_aux0: u64,
    pub trap_aux1: u64,
}
```

- **精确陷阱码一一映射（闭环 `Critical-05` 补齐 `FixedOverflow`）**：
  `1 = IntOverflow`、`2 = FixedOverflow`、`3 = DivByZero`、`4 = IndexOutOfBounds`、`5 = OutOfFuel`、`6 = RequiresViolation`、`7 = EnsuresViolation`、`8 = RefinementViolation`、`9 = Unreachable`。
- **准入判定 `is_smoke_jit_eligible(module: &JbcModule, fn_id: usize) -> bool`**：
  - `!has_sret && !IS_ASYNC && frame_mem_bytes == 0 && reg_types.len() <= 256`；
  - 形参仅含 `Bool | I64 | U64 | StateView(_)`，返回仅含 `Void | Bool | I64 | U64`；
  - 全部指令落入以下 **35 条标量与平展只读核心子集**（已剔除需要 `MutPtr` 栈槽的 `FixedFromInt`）：
    - 常量与搬运（6）：`Nop`, `Mov`, `ConstBool`, `ConstI32Sign`, `ConstU32Zero`, `Const64`
    - 64 位受检算术与定点（13）：`AddI64`, `SubI64`, `MulI64`, `DivI64`, `RemI64`, `NegI64`, `AddU64`, `SubU64`, `MulU64`, `DivU64`, `RemU64`, `MulPriceQty`, `MulFixedBps`
    - 比较与融合跳转循环（19 合并统计含全部条件）：`NotBool`, `CmpBool`, `CmpI64`, `CmpU64`, `Jmp`, `BrIfTrue`, `BrIfFalse`, `JmpIfEq/Ne/Lt/Le/Gt/GeI64`, `JmpIfEq/Ne/Lt/Le/Gt/GeU64`, `LoopIncLtI64`, `LoopIncLtU64`
    - 带区标签指针只读字段加载（3）：`LoadBoolOff`, `LoadI64Off`, `LoadU64Off`
    - 终止与守卫（4）：`Ret`, `RetVoid`, `Trap`, `AssertTrue`
- **四条零偏差语义锁死（闭环 `Critical-05` & `Major-05`）**：
  1. **`aux=0` vs `aux=1` 溢出与 `NegI64` / `DivI64` / `RemI64`**：
     - `AddI64`/`SubI64`/`MulI64`/`DivI64`/`RemI64`/`NegI64` 在 `aux == 0` 溢出抛 `IntOverflow(1)`，在 `aux == 1` 溢出抛 `FixedOverflow(2)`；
     - `NegI64` 显式检测 `v == i64::MIN` 触发对应溢出陷阱；
     - `MulI64` 以 `smulhi(a, b)` 与 `(lo >> 63)` 算术右移比对精确检测 64 位有符号乘溢出（零平台差异）；`MulU64` 以 `umulhi(a, b) != 0` 检测无符号乘溢出；
     - `DivI64`/`RemI64` 先检 `rhs == 0`（→ `DivByZero(3)`）再检 `lhs == i64::MIN && rhs == -1`（→ `aux==0 ? IntOverflow : FixedOverflow`），绝不触发硬件 SIGFPE。
  2. **64 位带区标签指针解码（`LoadBoolOff` / `LoadI64Off` / `LoadU64Off`）**：
     - 与 `jian_vm::abi::decode_ptr` 完全一致：`region = raw >> 62`、`base_off = raw & 0xFFFF_FFFF`、`abs_off = base_off + off24`；
     - `region == REGION_STACK (0)` 读 `ctx.stack_ptr/stack_len`，`region == REGION_COLD (1)` 读 `ctx.cold_ptr/cold_len`，其余 `region` 或 `abs_off + width > len` 立即写 `ctx.trap_code = Unreachable(9)` 返回；
     - `LoadBoolOff` 额外校验读出字节 `<= 1`，否则写 `ctx.trap_code = Unreachable(9)` 返回！
  3. **`LoopIncLtI64` / `LoopIncLtU64` 精确双判断**：
     - 先判 `i < end`；若成立，写 `next = i + 1`，再判 **`next < end`**；仅当 `next < end` 成立时才扣减动态回边 Fuel 并跳往 `target`，彻底对齐 Tier-0（末轮不越界多跑、不误扣 Fuel、`i64::MAX`/`u64::MAX` 零死循环）。
  4. **动态 `since_safepoint` 精确 Fuel 对齐**：
     - 在每个基本块出口前按该块实际包含的 `.jbc` 指令条数累加局部 Cranelift 变量 `since_safepoint`；仅在每条**实际被采取的后向跳转边（`target <= pc`）**检查 `ctx.check_fuel != 0`，将 `cost = max(since_safepoint, 1)` 与 `ctx.fuel_remaining` 比较，不足则置 `ctx.fuel_remaining = 0`、`ctx.trap_code = OutOfFuel(5)`、`ctx.trap_pc = pc`、`ctx.trap_aux1 = ctx.fuel_limit` 返回，实现即使在含非对称分支的随机循环中也与 Tier-0 同一 `trap_pc` 精确停机！

---

## 7. 新增诊断码完整清册（共 20 项，成对登记 `locales/{zh,en}.messages`）

| 序号 | 诊断码 | 阶段 | 触发场景 |
| :--- | :--- | :--- | :--- |
| 1 | `E_ASYNC_IN_STATE_MODULE` | 前端 Checker | `state module` 声明 `async fn` 或 `state machine` 内出现 `await` |
| 2 | `E_AWAIT_IN_SYNC_FN` | 前端 Checker | 同步函数或 `requires`/`ensures`/`when` 中使用 `await` |
| 3 | `E_ASYNC_CALL_MUST_AWAIT` | 前端 Checker | 调用 `async fn` / `async` 效应方法未紧邻 `await` |
| 4 | `E_AWAIT_NON_ASYNC` | 前端 Checker | 对同步调用使用 `await` |
| 5 | `E_ASYNC_FORBIDDEN_SLEEP` | 前端 Checker | `await` 调用 `*.sleep` / `sleep(...)` 或声明 `async fn sleep` |
| 6 | `E_AWAIT_HOLDING_VIEW_OR_SLICE` | 前端 Checker | `async fn` 形参、局部/`match` 绑定、匿名 `for` 切片、同式左到右或循环回边跨 `await` 持有视图/切片 |
| 7 | `E_ASYNC_FORBIDDEN_STATE_OR_SM` | 前端 Checker | `async fn` 签名/局部变量/临时值涉及 `StateBlock` 或 `state machine` |
| 8 | `E_WITH_MISSING_METHOD` | 前端 Checker | `with` 块缺失目标效应必选方法 |
| 9 | `E_WITH_UNKNOWN_METHOD` | 前端 Checker | `with` 块含目标效应未声明的方法 |
| 10 | `E_WITH_SIG_MISMATCH` | 前端 Checker | `with` 块方法签名或 `async` 修饰不匹配 |
| 11 | `E_WITH_CAPTURE_FORBIDDEN` | 前端 Checker | `with` 处理器捕获了可变绑定、聚合类型、Move 类型或视图/切片 |
| 12 | `E_RUST_BACKEND_UNSUPPORTED` | Rust 兼容后端 | `--emit rust` / `--backend rust` 遇到 `async`/`await`/`with` 或非 `Console` 的 `std::host` 效应 |
| 13 | `E_JBC_ASYNC_VIOLATION` | Bytecode Verifier | `.jbc` 异步标志、v0.1 违规、指令归属、非纯值异步帧槽或跨 `Await*` 活跃指针/视图寄存器 |
| 14 | `E_JBC_HANDLER_BALANCE` | Bytecode Verifier | `PushHandler`/`PopHandler` 活跃效应栈在汇合/返回点不匹配或超限，或处理器函数权限越界 |
| 15 | `E_VM_CORO_POOL_EXHAUSTED` | VM 运行时 | 活跃协程数、协程池总字节或单协程栈/深度超出配额 |
| 16 | `E_VM_INVALID_CORO_HANDLE` | VM 运行时 | `resume_coro` 传入无效、已完结、已取消或代际过期句柄 |
| 17 | `E_WAL_BAD_FORMAT` | WAL 运行时 | `.jwal` 魔数/版本/截断或值编码非法 |
| 18 | `E_WAL_MISMATCH` | WAL 运行时 | 回放 `.jbc`/冷态哈希、事件序号/类型、效应名、方法名、参数哈希或 `wait_token` 失配 |
| 19 | `E_WAL_TRUNCATED` | WAL 运行时 | 回放条目提前耗尽或运行结束残留未消费条目 |
| 20 | `E_EXE_PACK_INVALID` | 单文件打包/启动 | `JIAN_EXE_V1` 尾标损坏、长度越界、SHA-256 失配或目标覆写当前运行可执行文件 |

同步成对登记 UI 模板键：`ui.err_wal_conflict`、`ui.err_build_missing_exe_flag`、`ui.err_jit_feature_disabled`。

---

## 8. 完整测试用例规格矩阵（T1–T6，闭环 `Minor-03` 全部攻防项）

### T1 · 四 Crate Workspace、安全红线与零回归审计（`tests/step2b_workspace_isolation.rs`，6 组）
- **T1-01**：审计 `crates/jian-vm/Cargo.toml`（零依赖）、`crates/jian-core/Cargo.toml`（仅 `jian-vm` path）、根 `Cargo.toml`（仅 `crates/*` path 依赖）；
- **T1-02**：递归扫描 `crates/jian-vm/src`、`crates/jian-core/src` 与根 `src/`，断言入口均声明 `#![forbid(unsafe_code)]` 且全源码零 `unsafe` 关键字；
- **T1-03**：扫描 `crates/jian-jit/src/` 断言 `#![deny(unsafe_op_in_unsafe_fn)]` 且每个 `unsafe {` 前必有 `// SAFETY:`；
- **T1-04**：全量 `locales/{zh,en}.messages` 100% 键对等，验证全部 20 个新增诊断码在 `Locale::En` 下零中文泄露；
- **T1-05**：`jian-vm` 独立零前端链路测试（仅凭 `jian-vm` 校验并执行 `.jbc`）与 `export_abi_hash` 对 `is_async` 及 `pub effect` 变更敏感性测试；
- **T1-06**：验证既有 `examples/futures_order.jian`（自定义 `effect Clock`）零冲突编译运行，以及 `--emit rust` 对 `async`/`with` 干净返回 `E_RUST_BACKEND_UNSUPPORTED`。

### T2 · 单线程有界无栈协程全矩阵（`tests/step2b_coroutines.rs`，19 组）
- **T2-01**：嵌套 `async fn` + `Ready`/`Pending` 混合多步挂起恢复；
- **T2-02**：8 协程单线程乱序交错 `spawn_coro`/`resume_coro`，断言 `in_flight_coroutines()` 从 `0 -> 8 -> 0`；
- **T2-03**：`cancel_coro` 立即回收槽位与配额，代际复用后旧 `CoroHandle` 报 `VmTrap::InvalidCoroHandle`；
- **T2-04（闭环 `Critical-01/02/03`）**：带聚合形参（`HttpReq` / `Option<I64>`）且返回 `Result<StructWithStr, Str>`（含 `?` 早返与 `ensures` 引用原形参）的顶层 `spawn_coro` 多协程交错挂起恢复（实锤私有 `coro.stack_mem` 零别名污染 + 结构化 `HostVal` 含 `Str` 双向封送）；
- **T2-05（闭环 `Critical-02`）**：验证合法聚合跨 `await` 代码全通过 Verifier 并返回正确结果：`for x in arr { await ... }`、`Pair { a: get_sub(), b: await ... }`、`arr[i] = await ...`、`if`/`match` 产出结构体且分支内含 `await`；
- **T2-06**：协程内 Fuel 耗尽，以及 `resume_coro` 回传越界 `Bps<0..=100>`（含 `Option<Bps<0..=100>>`）与非法 `Bool=2` 时精准触发 `RefinementViolation` / `HostError` 并释放协程槽位；
- **T2-07**：协程池配额耗尽（`max_coroutines` / `max_coro_pool_bytes` → `CoroPoolExhausted`）与超 `max_coro_call_depth` → `StackOverflow` 且不波及其他活跃协程；
- **T2-08 ~ T2-14（前端 7 类反例全覆盖）**：
  - `T2-08`: `state module` 写 `async fn` → `E_ASYNC_IN_STATE_MODULE`；
  - `T2-09`: 同步函数与 `requires`/`ensures` 写 `await` → `E_AWAIT_IN_SYNC_FN`；
  - `T2-10`: 调 `async fn` 漏 `await` → `E_ASYNC_CALL_MUST_AWAIT`；
  - `T2-11`: 对同步函数写 `await` → `E_AWAIT_NON_ASYNC`；
  - `T2-12`: `await Timer.sleep(1)`、`await Fake.sleep(1)`、声明 `async fn sleep()` 及 `await sleep()` → `E_ASYNC_FORBIDDEN_SLEEP`；
  - `T2-13（闭环 Major-03 四路反例 + 合法对照）`: ① `async fn` 形参带 `StateView`/`Slice`；② 局部 `Slice` 跨 `await`；③ `for x in a.as_slice() { await ... }`；④ `f(a.as_slice(), await ...)`；⑤ `match` 绑定 `Slice` 跨 `await`；⑥ 循环回边读 `Slice` 跨 `await` —— 全部报 `E_AWAIT_HOLDING_VIEW_OR_SLICE`（并验证 `await` 前用完不再读的局部 `Slice` 合法通过！）；
  - `T2-14`: `async fn` 中声明/构造/临时传递 `StateBlock` 或 `state machine` → `E_ASYNC_FORBIDDEN_STATE_OR_SM`；
- **T2-15 ~ T2-19（Verifier 恶意 `.jbc` v0.2 攻防）**：
  - `T2-15`: 同步函数含 `Await*`、`AwaitCall` 指同步函数、`Call` 指 `IS_ASYNC` 函数 → `E_JBC_ASYNC_VIOLATION`；
  - `T2-16`: 伪造 `IS_ASYNC` 在 `AwaitEffect` 后继续读挂起前生成的 `MutPtr`/`ConstPtr` 寄存器 → Verifier P4 活性分析报 `E_JBC_ASYNC_VIOLATION`；
  - `T2-17`: 伪造 `IS_ASYNC` 置位 `IS_COLD_STATE`/`IS_SM_STEP` 或含 `StateBlock` 栈槽或含 `StateView` 形参 → `E_JBC_ASYNC_VIOLATION`；
  - `T2-18`: `format_minor == 1` 文件夹带 `IS_ASYNC` 或 `0xA7..=0xAA` 指令 → 解码/校验拒绝；
  - `T2-19`: 验证 `await alias::Http.next_req(sid)?`、`!await pred()` 与嵌套限定路径解析优先级 100% 准确。

### T3 · `with` 处理器、`std::host` 与多协程 `JWAL_V1`（`tests/step2b_with_host_wal.rs`，17 组）
- **T3-01**：纯函数（`uses []`）以 `with std::host::Clock` 传递拦截深层子函数并消除效应需求；
- **T3-02**：嵌套同名 `with` 遮蔽 + 处理器内非重入透传外层处理器；
- **T3-03**：`with` 捕获不可变标量/`Str` 外层变量，验证 `return`、`?` 早返、`break`、VM Trap 退帧后处理器链完全恢复；
- **T3-04（闭环 `Critical-04`）**：异步 `with` 处理器方法体内**再次嵌套 `with` 并 `await` 挂起恢复**，验证链式 `HandlerNode` 不死循环、不破坏外层 `with` 链；
- **T3-05 ~ T3-09（前端反例）**：`E_WITH_MISSING_METHOD`、`E_WITH_UNKNOWN_METHOD`、`E_WITH_SIG_MISMATCH`、`E_WITH_CAPTURE_FORBIDDEN`（覆盖 `let mut`、`ValueCopy` 结构体、Move 类型与 `Slice`）、`hotfix module` 中 `with std::host::Process` → `E_HOTFIX_FORBIDDEN_EFFECT`；
- **T3-10 ~ T3-11（闭环 `Critical-04` Verifier 攻防）**：
  - `T3-10`: `if` 压 `PushHandler(Clock)`、`else` 压 `PushHandler(Http)` 同深度汇合 → `E_JBC_HANDLER_BALANCE`；未 `PopHandler` 即 `Ret` / 空栈 `PopHandler` / 超 `MAX_HANDLER_DEPTH` → `E_JBC_HANDLER_BALANCE`；
  - `T3-11`: `main(uses [])` 伪造 `PushHandler(Clock -> evil_fn_with_Process)` 企图间接效应提权，或处理器函数自声明本次刚压入的 `Clock` 却无外层声明 → Verifier 硬拒 `E_JBC_HANDLER_BALANCE` / `E_JBC_EFFECT_VIOLATION`；
- **T3-12（`std::host` 全套能力实测）**：`Clock`、`Log`、`Timer`（`schedule_ms` + `cancel` + `next_expired` 真实异步到期唤醒）、`Process.spawn` 及 `hotfix` 拦截 `Process`；
- **T3-13（`examples/web_hello.jian` 无端口 Mock 单元测试）**：以 `with std::host::Http` 零端口验证 `/hello` → 200、`/unknown` → 404；
- **T3-14（`examples/web_hello.jian` 真实 Loopback TCP 端到端测试 + Http 防护）**：绑定 `127.0.0.1:0`、`local_port` 查端口、真实 `TcpStream` 发起 HTTP/1.1 请求校验 `200 OK`、并测试超限请求头与非法状态码拒绝；
- **T3-15（含动态 `Str` 聚合的 `JWAL_V1` 录制与离线零网络回放，闭环 `Critical-01`）**：对 `examples/web_hello.jian` 真实一次请求录制 `JWAL_V1`（含 `Result<HttpReq, Str>` 动态字符串载荷），再离线零网络 `WalReplayHost` 回放验证 100% 一致；
- **T3-16（多协程乱序 `AsyncPending`/`AsyncResume` WAL 确定性重放，闭环 `Major-04`）**：录制 4 协程乱序完成异步 IO 的 `.jwal`，离线回放验证最终状态与输出位级一致；
- **T3-17（WAL 篡改攻防）**：坏魔数（`E_WAL_BAD_FORMAT`）、`.jbc` 哈希/参数哈希/`wait_token` 失配（`E_WAL_MISMATCH`）、截断或末尾多条目（`E_WAL_TRUNCATED`）。

### T4 · 单文件 `.exe` 打包与全依赖全局缓存（`tests/step2b_exe_and_cache.rs`，10 组）
- **T4-01**：`jian build --exe examples/hello.jian -o <tmp>/hello_app.exe` 零 `rustc` 出包，清空 `PATH` 独立运行验证退出码 0 与精确输出；
- **T4-02**：多包工程 `examples/cold_hot_desk` 与异步 `main` 单文件 `.exe` 打包运行；
- **T4-03**：无 `main` 库与含非白名单自定义效应拒载；`-o` 指向自身 `current_exe()` 拒载（`E_EXE_PACK_INVALID`）；独立 `.exe` 触发 `VmTrap` 时输出双语诊断并以退出码 `101` 退出；
- **T4-04**：篡改 `.exe` 尾部 `.jbc` 载荷 1 比特 → `JIAN_EXE_V1` SHA-256 校验失败并干净非零退出；
- **T4-05**：对已打包 `.exe` 校验不产生双尾标；
- **T4-06**：隔离 `JIAN_CACHE_DIR` 命中/源码改 1 字符失效 + 含 Warning 的编译不写缓存保证二次运行不吞告警；
- **T4-07（闭环 `Major-02` 防火墙缓存失效关键测试）**：不改 `.jian` 与 `Jian.lock`，仅修改 `Jian.toml` 中 `layer = "hotfix"` 或删减 `allow_effects`，立即击穿缓存并准确触发 `E_HOTFIX_STATEFUL` / `E_PKG_UNDECLARED_EFFECT`；
- **T4-08**：手工损坏缓存 `.jbc` → 强制 Verifier 检出并透明重编自愈；多线程并发同键写缓存零冲突；
- **T4-09**：`--no-cache` 绕过缓存，且 `--frozen` 锁过期时不得因缓存命中而跳过校验；
- **T4-10**：固定 Step 2A v0.1 `.jbc` 字节向量在 v0.2 解码器/校验器/VM 下 100% 向下兼容运行。

### T5 · Cranelift JIT 冒烟通路对拍与原生速实锤（`crates/jian-jit/tests/step2b_jit_smoke.rs`，10 组）
- **T5-01**：64 位有符号/无符号全算术与极值双端一致；
- **T5-02（闭环 `Critical-05`）**：精确陷阱码对齐——`aux=0` 溢出 → `IntOverflow`、`aux=1` 溢出 → `FixedOverflow`、`NegI64(i64::MIN)` 区分 `aux=0/1`、`i64::MIN / -1`、`1 / 0`、`1 % 0`、`AssertTrue` 精化违约、`LoopIncLtI64(i64::MAX)` / `LoopIncLtU64(u64::MAX)` 零死循环与精确循环次数；
- **T5-03**：`MulPriceQty` / `MulFixedBps` 极值与 `B1` 2M 结算基准（`CHECKSUM=63418149`）Tier-0 vs Tier-1 逐位一致；
- **T5-04（闭环 `Critical-05`）**：双源 `StateView` 加载对拍——`VmArg::ColdView`（`REGION_COLD = 1`，非零偏移）与 `VmArg::Val(HostVal::Bytes)`（`REGION_STACK = 0`）均准确解码读取 `LoadI64Off`/`LoadU64Off`/`LoadBoolOff`，越界与非法 `Bool = 2` 统一返 `VmTrap::Unreachable`；
- **T5-05（闭环 `Major-05`）**：含非对称分支指令数的循环在 `--fuel` 下 Tier-0 vs Tier-1 在**完全相同的 `trap_pc`** 触发 `VmTrap::OutOfFuel`；
- **T5-06**：100 组随机生成算术/分支/有界循环程序 Tier-0 vs Tier-1 差分对拍 0 偏差；
- **T5-07**：不满足冒烟子集的函数（`Str`、`IS_ASYNC`、`sret`、`FixedFromInt`）经 `is_smoke_jit_eligible` 返回 `false` 并无缝回退 Tier-0；
- **T5-08**：B1 定点结算同进程 Tier-1 vs Tier-0 性能冒烟实测（实锤无装箱 `.jbc` 架构原生加速红利）；
- **T5-09**：`JitSmokeEngine` 多次编译与 drop 生命周期压力测试（验证无代码页悬垂/泄漏）；
- **T5-10**：验证非法/未校验字节码无法绕过 `VerifiedModule` 构造进入 `JitSmokeEngine`。

### T6 · L3 畸形源码与恶意 `.jbc` v0.2 模糊韧性（`tests/step2b_fuzz_resilience.rs`，3 组）
- **T6-01**：1,000 轮确定性种子畸形 `.jian` 源码模糊测试（重点注入 `async`/`await`/`with`/截断 token），断言 **0 panic**；
- **T6-02**：1,000 轮确定性种子 `.jbc` v0.2 字节突变模糊测试（覆盖 `IS_ASYNC`、`Await*`、`PushHandler`/`PopHandler`、`EffectHandlerDesc` 长度配额炸弹），断言 **0 panic、0 越界、0 OOM abort**；
- **T6-03**：`JWAL_V1` 与 `JIAN_EXE_V1` 500 轮随机字节突变测试，断言 **0 panic** 且全部干净返回错误。

---

## 9. 分步实施顺序与双阶段评审计划

1. **Stage 1（当前）**：提请 `Gemini Carbon (High)` 复审 Rev.2 至正式 **【通过】**。
2. **Phase A — 四 Crate Workspace 拆分 + CI/既有测试同步**：迁出 `crates/jian-vm`、`crates/jian-core`、`crates/jian-jit`（骨架），升级 3 处 Workspace 审计测试与 `ci.yml`/`coverage.yml`，全量 `cargo test --workspace` + `clippy` + `T1` 绿灯 → 原子提交。
3. **Phase B — MIR 纯帧槽重构、`.jbc` v0.2、无栈协程与结构化 `HostVal`**：落地 `SlotTarget` 重构、`async fn`/`await` 全链路、Verifier P4 活性证明、结构化 `HostVal` 与 VM 协程帧池 + `T2` 全绿 → 原子提交。
4. **Phase C — `with` 处理器（链式 `HandlerNode` + 精确效应栈）、`std::host`、`web_hello.jian` 与 `JWAL_V1`**：实现 `with`、`std::host`（含纯 Rust HTTP/1.1 与 `HostLoop`）、`JWAL_V1`、LSP 同步与 `E_RUST_BACKEND_UNSUPPORTED` + `T3` 全绿 → 原子提交。
5. **Phase D — `JIAN_EXE_V1` 单文件打包、全依赖全局缓存与 L3 模糊测试**：落地 `jian build --exe`、`cache.rs` + `T4`、`T6` 全绿 → 原子提交。
6. **Phase E — `crates/jian-jit` Cranelift 冒烟通路**：接入 `cranelift-* 0.138`、精确 35 指令子集、`JitVmCtx` + `T5` 全绿 + B1 加速实测，并复跑默认配置 `benchmarks/run_benchmarks.ps1 -StrictGate` 确认 B1–B4 零回归 → 原子提交。
7. **Stage 2 — 独立代码与测试对抗评审**：将全部实现代码与 T1–T6 测试提交 `Gemini Carbon (High)` 独立复审，闭环至正式 **【通过】** 后同步 `SKILL.md` / `README.md` / `editors/vscode`（`0.3.0`）收官 Step 2B（`v0.3.0`）。
