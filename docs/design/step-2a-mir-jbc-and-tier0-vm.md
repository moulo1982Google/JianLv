# 简律 (Jian / JianLv) Step 2A（`v0.3.0` 纯 Rust 虚拟机内核）详细设计与测试用例规格书（Rev.4 · 终审定稿）

> **文档状态**：Rev.4 终审定稿（**已通过 `Gemini Carbon (High)` 四轮独立对抗评审并正式签批【通过】**，累计闭环 20 项缺陷，0 致命 / 0 要紧 / 0 细枝末节，准予按 §10 阶段 A → E 启动编码实施）  
> **所属里程碑**：`docs/roadmap-to-1.0.md`（Rev.5）Step 2A（`v0.3.0` 第一阶段）— **确定性扁平 `repr(C)` 布局与冷态 `Schema Hash`、无装箱类型化寄存器中端 `Jian-MIR`、跨平台 `.jbc` 二进制格式 v0.1、强制字节码校验器（Bytecode Verifier）、纯 Rust 零依赖 Tier-0 寄存器虚拟机 `jian-vm`、双后端差分对拍神谕与官方 PUC-Lua 5.4 性能基准擂台**  
> **代码基线**：`d:\UGit\Rust\jian`（`v0.2.0`，commit `5a818b6`，177 项测试全绿，全仓行覆盖率 **85.34%**、15 个核心模块全员 **≥ 85.64%**，`#![forbid(unsafe_code)]`，零第三方 Cargo 依赖）  
> **后续衔接**：Step 2A 落稳后即刻进入 Step 2B（`std::host`、`with` 无端口效应 Mock、单线程有界无栈协程池、`examples/web_hello.jian`、`jian build --exe` 单文件打包，以及独立 `jian-jit` crate 拉通 Cranelift Tier-1 冒烟通路正面对拍 **LuaJIT 2.1**）。

---

## 1. 目标、硬约束与非目标边界

### 1.1 Step 2A 明确交付范围

1. **确定性扁平 `repr(C)` 布局引擎与冷态 `Schema Hash`（`src/layout.rs` + 同步对齐 `src/types.rs`）**：
   - 为简律 `v0.2.0` 全量 19 类语义类型计算平台无关的确定性 `(size, align, offsets)` 扁平内存布局，并同步对齐 `src/types.rs::static_layout_inner` 的变体标签宽度规则（闭环 `C-04`），数学保证 `layout.size <= static_size_bytes <= MAX_STACK_TYPE_BYTES`；
   - 基于内置纯 Rust FIPS 180-4 SHA-256（`src/sha256.rs`）为每个 `state <Name>` 冷态块及其传递依赖类型（含 `StateMachineEvent`、字段名、变体/状态名、`is_initial`/`is_terminal`、`Fixed` 精度与字段级精化区间）生成确定性 **冷态布局指纹（`Schema Hash`）**，并生成模块级 `cold_schema_hash` 与公开契约 `export_abi_hash`；
   - 在运行时落地冷态 Schema 兼容性闸门 `verify_cold_schema_compatibility`：**任何修改冷态数据结构的增量/热更包一律硬拒绝（`E_VM_COLD_SCHEMA_MISMATCH`），严禁冷态结构在线热迁移**。
2. **JIT 就绪的类型化寄存器中端 `Jian-MIR`（`src/mir.rs`）**：
   - 消费现有单文件 `(Program, TypeInfo)` 与多包 `ProjectCheckOutput`，全量覆盖 `v0.2.0` 全部语言特性，不修改任何既定前端语法与静态语义；
   - 严格贯彻**无装箱标量寄存器 + 固定静态 `RegTy` + Destination-Passing Style（DPS 非别名隐式返值指针 `sret`）+ 合成普通函数 `SM::step` + 显式指针协变/视图投影（`AsConstPtr`/`AsStateView`）**；
   - 内置纯机械语义等价的局部窥孔优化：比较-跳转融合（`JmpIf*`）、范围循环锁存融合（`LoopIncLt*`）、积类型直偏移标量读写（`Load*Off`/`Store*Off`）、枚举/状态机标签 `JumpTable`。
3. **跨平台 `.jbc` 二进制格式 v0.1 与反汇编器（`src/jbc.rs`）**：
   - 固定 120 字节文件头 + 6 个有序规范段（`StringPool` 强制保留 `pool[0] == ""`、`ConstPool`、完整含语义元数据的 `LayoutTable`、`ColdSchemaTable`、`EffectTable`、`FunctionTable`）；
   - 固定 64 位小端定宽指令字（`u64`），**全指令集操作数严格 `<= 3` 个 16 位寄存器槽**，采用 6 种零歧义编码格式（`RRR`/`RI`/`BR`/`CALL`/`PTR_OFF`/`PTR_VAR`）；
   - 全流程按规范字典序编码（禁直遍历 `HashMap`），保证跨平台 `.jbc` **SHA-256 100% 位级可复现**；提供零 panic 解码器与文本反汇编器 `disasm_module`。
4. **强制字节码校验器 Bytecode Verifier（`src/jbc_verify.rs`）**：
   - **不可绕过类型守卫**：`VerifiedModule` 仅能由 `verify_module` / `verify_jbc_bytes` 构造，`Vm::new` 只接受 `VerifiedModule`；
   - 6 阶段 Fail-Closed 静态校验：容器与 SHA-256 及防 OOM 配额、无环布局与完整元数据重算 `schema_hash`（强制每个 `StateBlock` 必入 `ColdSchemaTable`）、函数签名与独立字符串判定的传递 `Hotfix` 防火墙（同时合法放行 `ConstPtr(ColdState|StateMachine)`）、逐指令类型/积类型字段精确匹配/不透明容器封装/受检和类型指令/粘滞只读污染/`u64::checked_add` 偏移与跳转/终结符校验、可达块 $\top = \text{ALL\_ONES}$ 单调不动点非标量句柄 CFG 必初始化数据流、以及跨函数 `Call`/`reads_states`/`required_effects` 包含核验。
5. **纯 Rust 零依赖 Tier-0 寄存器虚拟机 `jian-vm`（`src/vm.rs`）**：
   - `VMContext` 管理固定容量不重迁的 `cold_mem` 与 `stack_mem`（防 Step 2B/3 Cranelift JIT 指针悬垂，硬上限 `<= 1 GiB`）、入帧全量清零防栈残留伪造、平坦 `reg_stack`（`<= 256` 寄存器窗口特化 `&mut [u64; 256]` + `u8` 索引，LLVM 静态消除越界检查）、`StrHandle(0) == ""` 安全字符串池、全后向跳转 + `Call` 的 Fuel 安全点与预留每函数热计数器；
   - 通过 Const 泛型 `exec_frame<const CHECK_FUEL: bool, const TRACK_STATS: bool>` 在默认运行/基准下零开销擦除 Fuel 与统计分支；
   - 接入 `HostHandler`（支持全类型 `HostVal`、`StdConsoleHost`、`CaptureHost` 与 `EffectCall` 精化返值守卫）及完整局部化 CLI（`jian run [--backend vm|rust] [--fuel N] [--format text|json]`、`jian compile [--emit rust|jbc]`、`jian verify`、`jian disasm`）。
6. **双后端差分对拍神谕 + 官方 PUC-Lua 5.4 性能基准擂台（`benchmarks/`）**：
   - 全部 `examples/`、`quant_core` 8 组金融日历向量与 100 组随机生成合法程序在 `--backend rust`（`rustc -O`）与 `--backend vm`（`jian-vm` Tier-0）间 **100% 零偏差对拍**；
   - 落地 `benchmarks/` 自动化脚本与 4 套同口径真实业务题，以预编译 `.jbc` 对拍官方 `luac` 产出的 `.luac`（stdout 打印完整 64 位校验和、零 `i64` 溢出、Lua 侧使用最优原生 64 位惯用写法），`jian-vm` Tier-0 关 JIT `--release` 必须在 B1/B2/B3 全面快于官方 PUC-Lua 5.4。

### 1.2 硬约束与明确非目标

- **工程铁律**：
  1. `Cargo.toml` 严格保持 **0 第三方依赖**；全仓 `src/*.rs` 严格 `#![forbid(unsafe_code)]`；
  2. 所有新增诊断与 CLI 提示（含参数错误）统一登记至 `locales/zh.messages` 与 `locales/en.messages`（100% 键一致），`src/*.rs` 零硬编码自然语言提示；
  3. 全仓代码注释与 Git 提交信息使用简体中文，客观无旁白；
  4. 保留现有 177 项 `v0.2.0` 测试（含 67 组双语 UI 快照与 Rust 后端 `codegen.rs`）100% 绿灯；
  5. 发版/阶段交付前核验 `cargo-llvm-cov` 覆盖率红线：**全仓行覆盖率 ≥ 80%**，且全部编译器与运行时核心模块（新增 `layout` / `mir` / `jbc` / `jbc_verify` / `vm` 均计入核心模块）**行覆盖率 ≥ 85%**。
- ❌ **明确不进入 Step 2A（划归 Step 2B / Step 3）**：
  - `jian-jit`（Cranelift Tier-1 冒烟通路与 LuaJIT 2.1 对拍，归 Step 2B）；
  - `std::host`（`Clock`/`Timer`/`Log`/`Process`/`Http`）、`with` 效应处理器与 WAL 录制回放、单线程有界无栈协程 `async`/`await`、`examples/web_hello.jian`、`jian build --exe` 单文件打包（归 Step 2B）；
  - `std::hot` 托管堆 GC 与运行中安全点热更代码换表（归 Step 4）；
  - 极简 `trait`、惰性 `Iterator`、`@derive`、`const fn`、`jian fmt`（归 Step 3）。

---

## 2. 确定性扁平 `repr(C)` 布局引擎与冷态 `Schema Hash`（`src/layout.rs`）

### 2.1 全量类型扁平内存布局规范（Canonical JBC `repr(C)` ABI v0.1）

所有多字节数值在平坦内存中统一采用 **小端序（Little-Endian）**，长度/索引头字段一律采用定宽 `u64`（严禁依赖宿主 `usize` 位宽）。同时**同步修改 `src/types.rs::static_layout_inner`** 使和类型变体标签计算与本表 100% 吻合（`0 => 0, 1..=256 => 1, 257..=4096 => 2`），并在前端与布局引擎统一施加 `MAX_ENUM_VARIANTS = 4096` 与 `MAX_FIELDS_PER_RECORD = 4096` 硬上限（闭环 `C-04`）。

| 简律类型 `Ty` | `size` (字节) | `align` (字节) | 精确内存布局与不变量 |
| :--- | :---: | :---: | :--- |
| `Unit` / `Never` | `0` | `1` | 零尺寸占位，不占聚合内存 |
| `Bool` | `1` | `1` | `0u8` = `false`，`1u8` = `true`（读出时若 `> 1` 触发 `Trap(Unreachable)`） |
| `I8` / `U8` | `1` | `1` | 原生单字节补码 / 无符号整数 |
| `I16` / `U16` | `2` | `2` | 小端 2 字节 |
| `I32` / `U32` | `4` | `4` | 小端 4 字节 |
| `I64` / `U64` / `Fixed` / `Bps` | `8` | `8` | 小端 8 字节（`Fixed`/`Bps` 存底层 `i64` raw 值） |
| `I128` | `16` | `16` | 小端 16 字节（`lo: u64` @ 0，`hi: u64` @ 8） |
| `Str`（仅非冷层） | `8` | `8` | 64 位不可变 `StrHandle(u64)`，`StrHandle(0)` 恒指向 `""`（冷状态块严禁包含） |
| `FixedStr<N>`（`1 <= N <= 4096`） | `align_up(8 + N, 8)` | `8` | `len: u64` @ `0`，`buf: [u8; N]` @ `8`；**硬不变量（闭环 `M-02`）：`len <= N` 且偏移 `[8 + len .. size)`（含未用字符字节及尾部对齐填充字节）全区间恒为 `0u8`**；对裸内存偏移指令完全封闭 |
| `Array<T, N>`（`1 <= N <= 65536`） | `stride * N` | `T.align` | `stride = align_up(T.size, T.align)`，第 `i` 元素偏移 `i * stride`（若 `T` 为零尺寸 `Unit`，`stride = 0`，仍严格检查 `i < N`） |
| `RingBuf<T, N>`（`1 <= N <= 65536`） | `align_up(slots_off + stride * N, max(8, T.align))` | `max(8, T.align)` | `head: u64` @ `0`，`len: u64` @ `8`，`slots: [T; N]` @ `slots_off = align_up(16, T.align)`；逻辑第 `k` 元素在槽 `(head + k) % N`，`head < N && len <= N`，空闲槽恒清零；对裸内存偏移指令完全封闭 |
| `Struct` / `StateBlock` | `align_up(off_end, max_align)` | `max(fields.align, 1)` | 严格按**声明序**排列字段，每字段偏移 `off = align_up(off, f.align)`，绝不重排 |
| `Option<T>` | `align_up(payload_off + T.size, align)` | `max(1, T.align)` | `tag: u8` @ `0`（`0 = None`，`1 = Some`），`payload: T` @ `payload_off = align_up(1, align)` |
| `Result<T, E>` | `align_up(payload_off + max(T.size, E.size), align)` | `max(1, T.align, E.align)` | `tag: u8` @ `0`（`0 = Ok`，`1 = Err`），`payload` @ `payload_off = align_up(1, align)` |
| `Enum` / `StateMachine` / `StateMachineEvent` | `align_up(payload_off + max_v_size, align)` | `max(tag_bytes, max_v_align)` | `tag` @ `0`（0 变体 `tag_bytes = 0`；`1..=256` 变体 `tag_bytes = 1`；`257..=4096` 变体 `tag_bytes = 2`），每变体字段按声明序自 `payload_off = align_up(tag_bytes, align)` 起算；**`StateMachine` 固定将唯一 `is_initial == 1` 初态排于 `variants[0]`**，其余状态按声明序紧随其后（闭环 `R2-m01`） |
| `StateMachineError` | `24` | `8` | 固定 3 变体 tagged union：`0 = Denied { state: Str @ 8, event: Str @ 16 }`、`1 = TerminalState { state: Str @ 8 }`、`2 = NoMatchingGuard { state: Str @ 8, event: Str @ 16 }` |
| `Slice<T>` / `StateView<S>` / `Option<Slice<T>>` | 仅寄存器（不落聚合布局） | — | 前端已静态禁止进入任何聚合字段/容器/`Result`；Tier-0 在单 `u64` 寄存器内编码 |

> **两大核心不变量**：
> 1. **零静态超限回退定理**：对齐 `src/types.rs::static_layout_inner` 的 `tag_bytes` 后，对任意合法 `Ty` 恒有 `layout.size <= types::static_size_bytes <= MAX_STACK_TYPE_BYTES`（256 KB）；且对任意 `TypeLayout`，**全零字节均为内存安全、类型合法的初始位模式**（`StrHandle(0) == ""`、`Bool == false`、`FixedStr` `len=0`、`RingBuf` `head=0, len=0`、和类型 `tag=0` 且载荷全零）。
> 2. **结构相等标志 `LayoutFlags::POD_BITWISE_EQ`（闭环 `M-02`）**：仅当布局为纯标量、`FixedStr<N>`（全区间 `[8 + len .. size)` 恒为 `0u8`），或全部直接/传递成员均满足 `POD_BITWISE_EQ` **且零内部/尾部填充字节**（`sum(member_sizes) == total_size`）的 `Struct`/`StateBlock`/`Array` 时置位。其余任何含 `Str`、`RingBuf`、填充字节或和类型的布局，一律走布局表驱动的精确结构相等 `agg_eq`（`Str` 比较 UTF-8 内容、`RingBuf` 按逻辑 FIFO `0..len` 比较、和类型先比 `tag` 再比活跃变体字段）。

### 2.2 冷态布局指纹 `Schema Hash` 与 `export_abi_hash`（闭环 `C-03` / `m-01`）

1. **规范身份名 `canonical_type_name`（闭环 `m-01`）**：
   - 多包工程：当 `mod_path` 为空（`is_lib_root`）时省略模块段，格式为 `"<pkg_name>@<compat_bucket>::<TypeName>"`（如 `"core_state@1::DeskState"`）；当 `mod_path` 非空时格式为 `"<pkg_name>@<compat_bucket>::<mod_path>::<TypeName>"`；
   - 单文件模式：`"<TypeName>"`；绝不依赖内部 `p{pkg_id}_m{mod_id}` 数字编号。
2. **规范结构编码流（域分离前缀 `b"JIAN_COLD_SCHEMA_V1\0"`）**：
   - 完全由 `.jbc` Section 3 `LayoutTable` 序列化的语义元数据独立重算（闭环 `C-03` 盲区 A）：
   - 写入 `canonical_type_name`、总 `size: u32`、`align: u32`、字段数 `u32`；
   - 逐字段按声明序写入：字段名、字节偏移 `offset: u32`、字段精化区间 `Option<(i128, i128)>`、以及字段布局递归编码：
     - 标量写 `IntWidth` / `Bool` / `Unit` / `Bps`；
     - `Fixed` 写单位规范名与 `scale: u8`；
     - `Array` / `FixedStr` / `RingBuf` 写容量 `cap: u32` 与元素递归编码；
     - 嵌套 `Struct` / `StateBlock` 写规范名、尺寸、对齐与全部字段递归编码；
     - 嵌套 `Enum` / `StateMachine` / **`StateMachineEvent`**（显式涵盖，闭环 `C-03`）写规范名、`tag_bytes`、全部变体/状态/事件名、`is_initial`、`is_terminal` 及每变体字段名/偏移/精化区间/类型递归编码；
   - 经 `sha256::sha256_bytes` 得到 32 字节 `schema_hash`。
3. **`ColdSchemaTable` 双角色条目与全覆盖约束**：
   - `ColdSchemaRole::DefinedColdState = 0`：本模块/工程定义的冷态块；
   - `ColdSchemaRole::RequiredByHotfix = 1`：热更模块经 `reads [S]` / `StateView<S>` 引用的外部冷态块；
   - **硬约束**：`LayoutTable` 中**每一个** `LayoutKind::StateBlock` 布局都必须精确登记在 `ColdSchemaTable` 中（禁止遗漏，闭环 `C-03` 盲区 B），按 `(canonical_name, role)` 字典序排序后计算 SHA-256 写入头部 `cold_schema_hash: [u8; 32]`。
4. **运行时兼容性闸门**：
   - `Vm::verify_cold_schema_compatibility(base: &VerifiedModule, incoming: &VerifiedModule) -> Result<(), VmError>`：
     - 若 `incoming` 置位 `FLAG_HOTFIX_PACK`，额外要求其所有函数均为 `ModuleKind::Hotfix` 且 `ColdSchemaTable` 条目角色均为 `RequiredByHotfix`；
     - 对 `incoming` 每条 `RequiredByHotfix`：必须在 `base` 找到同名 `DefinedColdState` 且 `schema_hash` 字节全等；
     - 对 `incoming` 每条 `DefinedColdState`：若 `base` 存在同名 `DefinedColdState`，`schema_hash` 必须字节全等；
     - 任一违背立即返回 `VmError::ColdSchemaMismatch`（`E_VM_COLD_SCHEMA_MISMATCH`）。
5. **公开接口契约指纹 `export_abi_hash: [u8; 32]`**：
   - 域分离前缀 `b"JIAN_EXPORT_ABI_V1\0"`，按规范名排序编码全部 `pub` 函数签名与 `pub` 类型布局，写入 `.jbc` 头部。

---

## 3. 类型化寄存器中端 `Jian-MIR`（`src/mir.rs`）

### 3.1 无装箱寄存器类型体系 `RegTy` 与内存地址编码

`Jian-MIR` 为每个函数维护静态 `reg_types: Vec<RegTy>`（每寄存器终生单一 `RegTy`，支撑线性 `O(N)` 校验与 Step 2B/3 Cranelift SSA 1:1 映射）：

| `RegTy` 编码 | 占用寄存器数 | 底层 `u64` 位语义（Tier-0） | 对应简律类型 |
| :--- | :---: | :--- | :--- |
| `Void` | 1（占位 `0`） | 恒 `0u64` | `Unit`、`Never` |
| `Bool` | 1 | `0u64` (`false`) / `1u64` (`true`) | `Bool` |
| `I8` / `I16` / `I32` / `I64` | 1 | 符号扩展至 `i64` 后按位存 `u64`（窄整数写回强校验并重新符号扩展） | `I8`..`I64`、`Int`、`Fixed`、`Bps` |
| `U8` / `U16` / `U32` / `U64` | 1 | 零扩展至 `u64`（窄整数写回强校验高位为 0） | `U8`..`U64` |
| `I128Lo` + `I128Hi` | **2（相邻 `r, r+1`）** | `r` 存低 64 位，`r+1` 存高 64 位（小端二补码） | `I128` |
| `Str` | 1 | 不可变 `StrHandle(u64)`（`0` 恒为 `""`，`0..const_len` 为常量池，`>= const_len` 为动态池） | `Str` |
| `MutPtr(LayoutId)` | 1 | `(region: 2b = 0, reserved: 30b = 0, byte_off: 32b)` | 本地栈聚合槽、`sret` 返值槽 |
| `ConstPtr(LayoutId)` | 1 | `(region: 2b ∈ {0, 1}, reserved: 30b = 0, byte_off: 32b)` | 只读聚合形参、只读 `match`、衍生只读字段指针（粘滞只读） |
| `StateView(LayoutId)` | 1 | `(region: 2b ∈ {0, 1}, reserved: 30b = 0, byte_off: 32b)` | `StateView<S>`（粘滞只读，仅指向 `StateBlock`） |
| `Slice(ElemLayoutId)` | 1 | `bits[62..64]=region (0\|1)`、`bits[32..62]=len (u30)`、`bits[0..32]=byte_off (u32)` | `Slice<T>`（单寄存器零堆表达） |
| `OptSlice(ElemLayoutId)` | 1 | `region == 3 (0xC000_0000_0000_0000)` 为 `None`；`region ∈ {0, 1}` 为 `Some(Slice)` | `Option<Slice<T>>`（单寄存器零堆表达） |

> **Tier-0 ↔ Tier-1（Step 2B/3 Cranelift JIT）混调边界（闭环 `M-05`）**：`VMContext` 持有固定不重迁的 `stack_mem` 与 `cold_mem`（总容量 `<= 1 GiB << u32::MAX`）。Tier-0 使用相对偏移句柄 `(region, byte_off)` 保持 `#![forbid(unsafe_code)]`；未来 Tier-1 JIT 在边界由 `VMContext` 的固定基址 `base_ptr + byte_off` 直接还原原生指针 `i64`，因执行期严禁 `Vec` 重分配，父 JIT 帧指针永不悬垂。

### 3.2 调用约定（DPS 非别名返值 + 显式指针协变 + 连续寄存器窗口）

1. **聚合返值（DPS / `sret`）**：
   - 返回任何聚合类型（`Option<Slice<T>>` 除外）的函数在 `r0` 隐式接收 `MutPtr(ret_layout_id)`，返回前写入 `r0` 并执行 `RetVoid`（`ret_reg_ty = Void`）；
   - **非别名铁律**：调用方对任意聚合返值调用（含 `sm = sm.step(ev)`、`x = f(x)`）必须先分配独立临时槽 `tmp_ret` 作为 `sret`，返回后再 `CopyBytes` 写回目标。
2. **聚合只读传参与显式协变（闭环 `C-01`）**：
   - 聚合形参统一按 `ConstPtr(LayoutId)` 零拷贝传递；调用方传递本地可变聚合槽（`MutPtr(L)`）前显式发射 `AsConstPtr(tmp, slot_ptr)`；传递 `StateView<S>` 前发射 `AsStateView(view_reg, state_ptr)`。
3. **连续寄存器窗口与 `Call`/`EffectCall` 返回寄存器约定（闭环 `M-01.5`）**：
   - 调用方将实参依次置于连续窗口 `[arg_base .. arg_base + param_reg_slots)`（若 `has_sret == 1`，`arg_base` 即 `sret`）；
   - `callee.ret_reg_ty == Void`（含 `Unit` 返回与 `has_sret == 1`）时，指令 `dst` 字段强制为 `0` 且校验器不查 `reg_types[0]`；
   - `callee.ret_reg_ty == I128Lo` 时，校验器强制检查 `dst + 1 < num_regs` 且 `(reg_types[dst], reg_types[dst + 1]) == (I128Lo, I128Hi)`；
   - 其余标量/`Str`/`Slice`/`OptSlice` 返值，校验器强制检查 `reg_types[dst] == callee.ret_reg_ty`。

### 3.3 关键语义降级铁律（对齐 `codegen.rs` 100% 零偏差）

| 语义场景 | `Jian-MIR` 精确降级规则 |
| :--- | :--- |
| **函数入口精化与 `requires`** | 序言先校验全部精化形参区间（越界 `Trap(RefinementViolation)`），再依次断言 `requires[i]`（假则 `Trap(RequiresViolation)`）。 |
| **`ensures` 统一尾声块（含 `?` 与 `result` 遮蔽）** | 凡 `f.ensures` 非空且存在至少一条可达返回路径，所有 `Stmt::Return` 与 `?` 早返回（含 `arr.slice(a, b)?`）统一写入 `ret_slot`/`ret_reg` 后跳至唯一 `epilogue_bb`；`epilogue_bb` 将返回值绑定为内部专用 `result` 槽（在 `ensures` 作用域中遮蔽同名形参 `result`，而 `requires` 与函数体内仍引用形参 `result`，完全对齐 `codegen.rs`）并断言 `ensures[i]` 后再真实返回；**全路径发散函数不生成 0 前驱死 `epilogue_bb`（闭环 `M-03`）**。 |
| **`EffectCall` 精化返值守卫（闭环 `M-01.4`）** | 凡 `effect` 方法签名返回精化标量（`Int<lo..=hi>`、`Fixed<lo..=hi>`、`Bps<lo..=hi>`），MIR 在 `EffectCall` 后立即发射区间断言 `AssertTrue(..., RefinementViolation)`，防止宿主返值击穿后续精化 `match`。 |
| **满界无溢出 `ForRange`** | `start` 与 `end` 仅求值一次。排他 `start..end`：入口 `if start >= end goto exit`，尾锁存递增并判 `< end`；包含 `start..=end`：入口 `if start > end goto exit`，尾锁存 **`if i == end goto exit; i += 1; goto body`**（`continue` 跳尾锁存），保证 9 种整数位宽满界永不溢出。 |
| **`ForIter` 遍历** | `Array<T, N>` 遍历 `0..N`；`Slice<T>` 遍历 `0..sl.len`；`RingBuf<T, N>` 遍历 `0..rb.len` 经 `RingBufElemConstPtr` 按 FIFO `(head + k) % N` 取值；`var: None` 不拷贝元素但执行精确次数。 |
| **数组 `get` / `set` / `slice` 降级（闭环 `C-01`/`R2-C01`/`R2-M02`）** | `arr.set(i, v)` 降级为 `if i < N { p = ElemMutPtr(arr, i); StoreVal/CopyBytes(p, v); true } else { false }`；`arr.get(i)` 与 `sl.get(i)` 降级为边界分支 + `InitVariant(opt, 1/0)` + `VariantStoreField(opt, 1, 0, val_or_ptr)`；`arr.slice(s, e)` 降级为 `ArrayAsSlice` + `SliceSub`（零 4 操作数指令，零和类型内部指针）。 |
| **短路 `&&` / `||` 与单次求值 `[init; N]`** | `&&` / `||` 严格拆基本块短路；`[init; N]` 仅求值 `init` 一次再循环填充 `0..N`。 |
| **赋值与重叠复制** | `Assign` 先求值下标与右值至临时位置再写入；`CopyBytes` 在同内存区走 `slice::copy_within`，安全支持 `s = s`、`arr[i] = arr[i]`。 |
| **合成 `SM::step` 与 `is_terminal`** | 每个 `state machine` 自动合成普通 `.jbc` 函数 `__sm_step_<id>`（置位 `FN_FLAG_SM_STEP`）：先 `ReadTag(sm)` + `JumpTable`，终态直接 `InitVariant(sret, Err)` + `VariantStoreField` 写 `TerminalState`；非终态再 `ReadTag(ev)` + `JumpTable`，`deny` 写 `Denied`，多 `when` 守卫严格按声明序短路求值（仅首个命中求值 `field_inits` 并 `InitVariant` + `VariantStoreField` 写 `Ok(Target)`），均未命中写 `NoMatchingGuard`；`state`/`event` 字段全经原子 `VariantLoadField` 安全读取（不产生任何联合体内部指针）；错误串直接取常量池 `StrHandle` 零堆分配。`is_terminal()` 内联为 `ReadTag` + 查终态位掩码。 |
| **穷尽 `match` 与或模式 `P1 \| P2`** | 和类型标签顶层分发走 `ReadTag` + `JumpTable`；解构变体字段一律走原子受检 `VariantLoadField`（叶值直读入寄存器、聚合值直接拷入独立非重叠本地槽，彻底消灭联合体内部指针，闭环 `R2-C01`）；`P1 \| P2` 共享预先分配的局部绑定槽；只读 `match` 仅持 `ConstPtr` 提取 `ValueCopy` 字段；`refined_match_needs_fallback` 兜底发射 `Trap(RefinementViolation)`。 |
| **`Fixed`/`Bps` 与整数算术边界（闭环 `M-01.2/3`）** | `I64` 算术指令通过 `aux` 区分 `0 = Int`（溢出报 `IntOverflow`）与 `1 = Fixed/Bps`（溢出报 `FixedOverflow`），除 `0` 统一报 `DivByZero`；`Fixed.raw()` 与 `U::from_raw()` 零成本 `Mov`；`Fixed.checked_add/sub/abs` 复用 `IntCheckedBin`/`IntCheckedAbs` 写入 `MutPtr(Option<Fixed>)`；`Fixed.saturating_add/sub/abs` 复用 `IntMethod`；`Price * Qty` 走 `MulPriceQty`；`Fixed * Bps` 走 `MulFixedBps`；`U::from_int` 走 `FixedFromInt`。 |
| **同类型 `==` / `!=` 全覆盖（闭环 `M-01.1`）** | `Unit` 常量化 `ConstBool(true/false)`（保留两侧求值）；`Bool` 走 `CmpBool`；整数/`Fixed`/`Bps` 走 `CmpI64`/`CmpU64`/`CmpNarrow`/`I128Cmp`；`Str` 走 `StrEq`；`Slice<T>` 走 `SliceEq`；`Option<Slice<T>>` 走 `OptSliceEq`；一切聚合走 `AggEq`（`POD_BITWISE_EQ` 快速切片比对，其余递归 `agg_eq`）。 |

### 3.4 局部窥孔与超指令融合（100% 校验器兼容）

1. **比较-跳转融合**：`Cmp{Eq,Ne,Lt,Le,Gt,Ge}{I64,U64}` + 紧邻单消费 `BrIfTrue`/`BrIfFalse` → `JmpIf{Eq,Ne,Lt,Le,Gt,Ge}{I64,U64}`（12 条全集完整对齐，闭环 `m-02`）；
2. **计数循环融合**：排他 `for i in start..end` 步长 `+1` 尾锁存 → `LoopIncLtI64` / `LoopIncLtU64`；
3. **积类型直偏移读写**：仅限 `Struct`/`StateBlock` 字段的 `Field*Ptr` + `LoadVal`/`StoreVal` → `Load*Off` / `Store*Off`；
4. **密集标签分发**：`>= 3` 变体的和类型 `match` 与 `SM::step` → `JumpTable`。

---

## 4. 跨平台 `.jbc` 二进制格式 v0.1 与指令集规范（`src/jbc.rs`）

### 4.1 二进制容器布局（固定 120 字节文件头 + 6 个规范段）

全部多字节整数统一 **小端序（Little-Endian）**：

| 偏移 | 长度 | 字段名 | 语义与校验规则 |
| :---: | :---: | :--- | :--- |
| `0` | `4` | `magic` | 固定 ASCII `b"JBC\0"` |
| `4` | `2` | `format_major` | 当前锁定 `0` |
| `6` | `2` | `format_minor` | 当前锁定 `1` |
| `8` | `4` | `flags` | `bit 0 = HAS_MAIN`，`bit 1 = HAS_SOURCE_MAP`，`bit 2 = HOTFIX_PACK`，其余 29 位保留必须为 `0` |
| `12` | `4` | `entry_fn_id` | 若 `HAS_MAIN` 置位则为入口 `main` 的 `FnId`；否则必须为 `0xFFFF_FFFF` |
| `16` | `32` | `cold_schema_hash` | 规范排序后 `ColdSchemaTable` 的 SHA-256 摘要 |
| `48` | `32` | `export_abi_hash` | 规范排序后公开接口契约的 SHA-256 摘要 |
| `80` | `8` | `payload_len` | 头部之后 6 段总字节数（必须严格等于 `file.len() - 120`） |
| `88` | `32` | `payload_sha256` | `sha256(&file[120..])`，防篡改/截断 |

紧随文件头按固定顺序编码 6 个段（每段前缀 `section_tag: u8` + `section_byte_len: u32`）：
1. **Section 1 · `StringPool` (`tag = 1`)**：`count: u32`（必须 `>= 1`）+ 逐条 `(byte_len: u32, utf8_bytes)`；**强制规定索引 `0` 必须为空串 `""`**（其余字符串按字典序去重入池，闭环 `C-02`）；
2. **Section 2 · `ConstPool` (`tag = 2`)**：`const64: Vec<u64>`、`const128: Vec<i128>`、`jump_tables: Vec<Vec<u32>>`；
3. **Section 3 · `LayoutTable` (`tag = 3`，完整语义元数据，闭环 `C-03`)**：按拓扑序排列的 `TypeLayout` 描述符，每条完整编码：
   - `canonical_name_str_id: u32`、`kind: u8`（17 种具体类型，区分 `Int(width)`、`Fixed { unit_str_id, scale }`、`Bps`、`Struct`、`StateBlock`、`Enum`、`Option`、`Result`、`Array`、`FixedStr`、`RingBuf`、`StateMachine`、`StateMachineEvent`、`StateMachineError`、`Str`、`Bool`、`Unit`）、`size: u32`、`align: u32`、`flags: u16`（`POD_BITWISE_EQ`、`CONTAINS_STR`、`CONTAINS_RINGBUF`、`CONTAINS_STATE_OR_SM`）；
   - `Struct`/`StateBlock`：`fields: Vec<FieldDesc { name_str_id: u32, offset: u32, layout_id: u32, refinement: Option<(i128, i128)> }>`；
   - 和类型：`tag_bytes: u8`、`payload_off: u32`、`variants: Vec<VariantDesc { name_str_id: u32, is_initial: u8, is_terminal: u8, fields: Vec<FieldDesc> }>`，以及 `StateMachine` 专有 `step_fn_id: u32`；
   - `Array`/`RingBuf`：`elem_layout_id: u32`、`cap: u32`、`stride: u32`、`slots_off: u32`；
   - `FixedStr`：`cap: u32`。
4. **Section 4 · `ColdSchemaTable` (`tag = 4`)**：按 `(canonical_name, role)` 排序的 `ColdSchemaEntry { name_str_id: u32, role: u8, layout_id: u32, size: u32, align: u32, schema_hash: [u8; 32] }`；
5. **Section 5 · `EffectTable` (`tag = 5`，完整聚合/精化 ABI，闭环 `M-01.4`)**：按规范 `EffectId` 排序的 `EffectDesc { canonical_id_str_id: u32, is_forbidden_hotfix: u8, methods: Vec<EffectMethodDesc { name_str_id, has_sret, sret_layout_id, param_reg_tys, ret_reg_ty }> }` + 扁平化 `EffectCallSite { eff_id: u16, method_idx: u16 }` 表；
6. **Section 6 · `FunctionTable` (`tag = 6`)**：按规范函数键排序的 `JbcFunc`（`name_str_id`、`file_str_id`、`module_kind`、`fn_flags`、`param_reg_slots`、`has_sret`、`ret_reg_ty`、`sret_layout_id`、`frame_mem_bytes`、`frame_slots: Vec<FrameSlotDesc { offset: u32, layout_id: u32 }>`、`reg_types`、`required_effects`、`reads_states`、`code: Vec<u64>`、`line_table: Vec<(pc: u32, line: u32)>`）。

### 4.2 固定 64 位指令编码格式与完整指令集（ISA v0.1，闭环 `C-01`/`C-02`/`M-01`/`m-02`）

所有指令严格装入单条 64 位小端整数 `u64`（高位 `bits[56..64]` 为 8 位 `Opcode`，共 6 种零歧义格式）：

```text
Format RRR     (三寄存器):   [ op:8 | aux:8       | dst:16 | a:16  | b:16         ]
Format RI      (寄存器+32b): [ op:8 | aux:8       | dst:16 | imm32:32             ]
Format BR      (比较跳转):   [ op:8 | rel24:i24   | a:16   | b:16                 ]  // target = pc + 1 + rel24
Format CALL    (调用/效应):  [ op:8 | dst:16      | arg_base:16 | id24:24         ]
Format PTR_OFF (积类型偏移): [ op:8 | dst_or_val:16 | base:16   | off24:24        ]
Format PTR_VAR (和类型变体): [ op:8 | dst:16      | base:16 | var12:12 | fld12:12 ]
```

| 类别 | 完整指令清单与格式 | 精确语义、寄存器类型与陷阱规则 |
| :--- | :--- | :--- |
| **常量与搬运** | `Nop(RI)`、`Mov(RRR)`、`MovI128(RRR)`、`ConstBool(RI)`、`ConstI32Sign(RI)`、`ConstU32Zero(RI)`、`Const64(RI)`、`ConstI128(RI)`、`ConstStr(RI)` | `ConstI32Sign` 符号扩展 `imm32` 写入 `I8..I64`（需在目标位宽值域内）；`ConstU32Zero` 零扩展写入 `U8..U64`；`Const64`/`ConstI128`/`ConstStr` 查池；`Mov` 仅允许同 `RegTy` 标量/`Str`/`Slice`/`OptSlice`（指针协变必须走专用指令） |
| **指针协变与视图投影** | `AsConstPtr(RRR: dst=ConstPtr(L), a=MutPtr\|ConstPtr\|StateView(L))`、`AsStateView(RRR: dst=StateView(L), a=MutPtr\|ConstPtr\|StateView(L))` | `AsConstPtr` 显式降级为只读指针；`AsStateView` 要求 `layout(L).kind == StateBlock`；均保留原 `region` |
| **64 位整数/定点热算术** | `AddI64`/`SubI64`/`MulI64`/`DivI64`/`RemI64`/`NegI64`(RRR, `aux=0:Int \| 1:Fixed`)、`AddU64`/`SubU64`/`MulU64`/`DivU64`/`RemU64`(RRR) | 常规热路径不读 `aux`；仅溢出冷分支按 `aux` 区分报 `IntOverflow` 或 `FixedOverflow`，除 `0` 统一报 `DivByZero`（含 `MIN / -1` 与 `MIN % -1` 报溢出） |
| **窄位宽整数与全方法族** | `IntBinNarrow(RRR, aux=op\|width)`、`IntNegNarrow(RRR, aux=width)`、`IntMethod(RRR, aux=method\|width)`（`SatAdd`/`SatSub`/`SatMul`/`Min`/`Max`/`RemEuclid`/`SatAbs`）、`IntCheckedBin(RRR: dst=MutPtr(Option<T>), a=T, b=T, aux=op\|width)`、`IntCheckedAbs(RRR: dst=MutPtr(Option<T>), a=T, aux=width)` | `IntChecked*` 固定写入 `dst: MutPtr(Option<T>)`（`Option::Some`/`None`，闭环 `M-01.2`）；`RemEuclid` 遇除 `0` 或 `MIN.rem_euclid(-1)` 报陷阱 |
| **128 位整数算术** | `I128Bin(RRR, aux=op)`、`I128Neg(RRR)`、`I128Cmp(RRR, aux=cond)`、`I128Method(RRR, aux=method)`、`I128CheckedBin(RRR: dst=MutPtr(Option<I128>), a=I128Lo, b=I128Lo, aux=op)`、`I128CheckedAbs(RRR: dst=MutPtr(Option<I128>), a=I128Lo)` | 读写相邻 `(r, r+1)` 寄存器对，精确对齐 Rust `i128` 语义 |
| **整数安全转换** | `IntWiden(RRR, aux=src_w\|dst_w)`、`IntTryNarrow(RRR: dst=MutPtr(Option<Dst>), a=Src, aux=src_w\|dst_w)` | `IntWiden` 仅允许 `dst_w.is_lossless_from(src_w)`；`IntTryNarrow` 固定写 `MutPtr(Option<Dst>)` |
| **定点专算** | `MulPriceQty(RRR)`、`MulFixedBps(RRR)`、`FixedFromInt(RRR: dst=MutPtr(Option<Fixed>), a=I64, aux=scale)` | `MulPriceQty` / `MulFixedBps` 经 `i128` 缩放向零截断除 `10^8` / `10_000` 并校验 `i64` 范围（越界报 `FixedOverflow`）；`FixedFromInt` 写 `Option<Fixed>` |
| **布尔、比较与相等** | `NotBool(RRR)`、`CmpBool(RRR, aux=Eq\|Ne)`、`CmpI64`/`CmpU64`(RRR, `aux=cond`)、`CmpNarrow(RRR, aux=cond\|width)`、`StrEq(RRR, aux=Eq\|Ne)`、`SliceEq(RRR, aux=Eq\|Ne)`、`OptSliceEq(RRR, aux=Eq\|Ne)`、`AggEq(RRR: dst=Bool, a=Ptr(L), b=Ptr(L), aux=Eq\|Ne)` | 完整覆盖全部 19 类类型的 `==`/`!=` 与有序标量比较（闭环 `M-01.1`） |
| **控制流与超指令** | `Jmp(RI: imm32 as i32)`、`BrIfTrue(BR: a=Bool)`、`BrIfFalse(BR: a=Bool)`、`JmpIf{Eq,Ne,Lt,Le,Gt,Ge}I64`(BR)、`JmpIf{Eq,Ne,Lt,Le,Gt,Ge}U64`(BR)、`LoopIncLtI64`/`LoopIncLtU64`(BR)、`JumpTable(RI: dst=U64, imm32=jt_idx)` | **`LoopIncLt*` 必须先判 `va < vb` 再安全计算 `next = va + 1` 写回 `regs[a]` 并于 `next < vb` 时回跳**（闭环 `C-02` 路径 D）；**任意后向跳转（`target <= pc`）在 `CHECK_FUEL` 模式下必触发 Fuel 安全点（闭环 `M-04`）** |
| **栈槽与积类型内存** | `FrameSlotPtr(RI: dst=MutPtr(L), imm32=slot_idx)`、`FieldMutPtr`/`FieldConstPtr`(PTR_OFF)、`Load{Bool,I8,I16,I32,I64,U8,U16,U32,U64,I128,Str}Off`(PTR_OFF)、`Store{Bool,I8,I16,I32,I64,U8,U16,U32,U64,I128,Str}Off`(PTR_OFF)、`LoadVal(RRR: dst=val, a=Ptr(LeafL), b=0)`、`StoreVal(RRR: dst=MutPtr(LeafL), a=val, b=0)`、`ZeroMem(RI: dst=MutPtr(L), imm32=size)`、`CopyBytes(PTR_OFF: dst=MutPtr(L), base=Ptr(L), off24=size)` | **`FrameSlotPtr` 按索引查 `frame_slots[slot_idx]`（栈槽严格互不重叠，彻底杜绝异类型叠槽别名伪造）；`Field*Ptr` 与 `Load*Off`/`Store*Off` 仅限积类型 `Struct`/`StateBlock` 且 `off24` 必须命中精确声明字段与类型（闭环 `C-02`）；`LoadVal`/`StoreVal` 统一覆盖全部叶类型 `Unit`/`Bool`/`I8..I64`/`U8..U64`/`Fixed`/`Bps`/`I128` 寄存器对与 `Str`（闭环 `R2-M02`），`StoreVal` 中 `dst` 为 `MutPtr`、`a` 为待写值**；`CopyBytes` 同区走 `copy_within` 支持重叠复制 |
| **原子受检和类型指令（零可变内部指针，闭环 `R2-C01`/`R2-M02`/`R3-M01`）** | `ReadTag(RRR: dst=U64, a=Ptr(SumL))`、`InitVariant(RI: dst=MutPtr(SumL), imm32=var_idx)`、`VariantStoreField(PTR_VAR: src=dst_slot, base=MutPtr(SumL), var12, fld12)`、`VariantLoadField(PTR_VAR: dst=dst_slot, base=Ptr(SumL), var12, fld12)` | **全指令集对一切可变和类型严禁产出内部指针，彻底根除 TOCTOU 切变体类型混淆**：`ReadTag` 遇 0 变体空枚举（`tag_bytes == 0`）零内存读取直接返回 `Trap(Unreachable)`；`InitVariant` **先全量清零 `[0..size)` 再写 `tag = var_idx`**；`VariantStoreField` 原子验签 `tag == var12` 后将叶值（含 `Str`/`I128` 对）或聚合源 `Ptr(FieldL)` 字节立即拷入字段偏移；`VariantLoadField` 原子验签 `tag == var12` 后：① 叶值直接读入目标寄存器（含 `Bool <= 1` 与 `Str` 句柄核验）；② 常规聚合字段立即拷入独立非重叠本地槽 `dst: MutPtr(FieldL)`；③ **仅当 `caller.module_kind == Hotfix` 且 `FieldL` 含 `CONTAINS_STATE_OR_SM` 时，允许 `base: ConstPtr(SumL)` 原子验签后派生只读 `dst: ConstPtr(FieldL)`**（因 P3 在 `Hotfix` 内 100% 封杀一切 `CONTAINS_STATE_OR_SM` 可变指针，该冷态在调用期内数学保证绝对不可变，零 TOCTOU 风险） |
| **数组与 `Slice` 专算** | `ArrayAsSlice(PTR_OFF: dst=Slice(E), base=Ptr(Array<E,N>), off24=N)`、`ElemMutPtr`/`ElemConstPtr`(RRR: `dst=Ptr(E)`, `a=Ptr(Array)\|Slice(E)`, `b=U64`)、`SliceLen(RRR: dst=U64, a=Slice(E))`、`SliceSub(RRR: dst=OptSlice(E), a=Slice(E), b=pair_u64)`、`OptSliceNone(RI)`、`OptSliceSome(RRR)`、`OptSliceIsSome(RRR)`、`OptSliceUnwrap(RRR)` | `SliceSub` 读 `(b, b+1) = (start, end)`（闭环 `C-01`）；`Elem*Ptr` 越界触发 `IndexOutOfBounds`（对 `Array<Unit, N>` 仍严格检查 `idx < N`）；`OptSliceUnwrap` 对 `None` 触发 `Trap(Unreachable)` |
| **不透明容器 `FixedStr` / `RingBuf`** | `FixedStrFromStr(RRR: dst=MutPtr(Option<FixedStr<N>>), a=Str)`、`FixedStrFromAscii(RRR: dst=MutPtr(Option<FixedStr<N>>), a=Slice(U8))`、`FixedStrLen(RRR: dst=U64, a=Ptr(FixedStr<N>))`、`FixedStrByteAt(RRR: dst=MutPtr(Option<U8>), a=Ptr(FixedStr<N>), b=U64)`、`FixedStrToUpper(RRR: dst=MutPtr(FixedStr<N>), a=Ptr(FixedStr<N>))`、`FixedStrEqStr(RRR: dst=Bool, a=Ptr(FixedStr<N>), b=Str)`；`RingBufLen(RRR: dst=U64, a=Ptr(RB))`、`RingBufGet`/`RingBufLast`/`RingBufPushOverwrite`/`RingBufTryPush`/`RingBufPopFront`/`RingBufClear`/`RingBufElemConstPtr`(RRR) | 全部通过专用指令维护 `FixedStr` 尾区 `[8+len..size)` 全零及 `RingBuf` `head < N && len <= N` 不变量，外部严禁通过裸偏移读写内部字段（闭环 `C-02` 路径 B）；**`RingBufElemConstPtr(dst=ConstPtr(T), a=Ptr(RB), b=U64)` 运行期严格校验 `b < rb.len`（越界触发 `IndexOutOfBounds`），槽位按 `((rb.head % N) + b) % N` 无溢出寻址（闭环 `R2-m01`）** |
| **调用、效应与陷阱** | `Call(CALL)`、`EffectCall(CALL)`、`Ret(RRR: a=val)`、`RetI128(RRR: a=lo)`、`RetVoid(RI)`、`Trap(RI: imm32=trap_kind)`、`AssertTrue(RI: dst=Bool, imm32=trap_kind)` | `Call` 检查 `call_depth < max_call_depth` 与 Fuel；`AssertTrue` 假即触发对应精确 `VmTrap` |

---

## 5. 强制字节码校验器 Bytecode Verifier（`src/jbc_verify.rs`）

### 5.1 不可绕过安全契约与 6 阶段 Fail-Closed 校验流水线

任何外部 `.jbc` 文件或编译器内存产物进入 `jian-vm` 前，必须经 `verify_jbc_bytes(bytes) -> Result<VerifiedModule, Vec<Diagnostic>>`。`VerifiedModule` 字段全私有，无其他构造入口。

| 阶段 | 精确校验内容（全部偏移/尺寸计算强制使用 `u64::checked_add` / `checked_mul`） | 失败诊断码 |
| :---: | :--- | :--- |
| **P1 · 容器、完整性与防 DoS** | 检查 `len >= 120`、魔数 `JBC\0`、版本 `0.1`、保留 `flags` 位全 `0`、`payload_len == len - 120`、6 段标签/长度吻合且零尾部垃圾、`sha256(&bytes[120..]) == payload_sha256`；校验配额上限（`MAX_STRING_POOL_BYTES = 16 MiB`、`MAX_CONST_COUNT = 65_536`、`MAX_LAYOUT_COUNT = 16_384`、`MAX_ENUM_VARIANTS = 4_096`、`MAX_FIELDS_PER_RECORD = 4_096`、`MAX_FN_COUNT = 65_536`、`MAX_CODE_LEN_PER_FN = 1_000_000`、`MAX_REGS_PER_FN = 65_535`、`MAX_FRAME_MEM_BYTES = 2 MiB`）；校验 `StringPool` 非空、全 UTF-8 且 **`pool[0] == ""`**。 | `E_JBC_BAD_MAGIC`、`E_JBC_UNSUPPORTED_VERSION`、`E_JBC_TRUNCATED`、`E_JBC_BAD_CHECKSUM`、`E_JBC_LIMIT_EXCEEDED`、`E_JBC_INVALID_UTF8` |
| **P2 · 布局与冷态 Schema 闭环（闭环 `C-03`/`R2-m01`）** | 三色 DFS 拒绝 `LayoutTable` 递归环；按 §2.1 逐条重算并核验 `size`/`align`（2 的幂 `1..=16`）、字段偏移对齐与边界、容量合法、`size <= 256 KB`、`POD_BITWISE_EQ`/`CONTAINS_STR`/`CONTAINS_RINGBUF`/`CONTAINS_STATE_OR_SM` 四项传递标志；**核验所有 `StateMachine` 布局满足 `variants.len() >= 1 && variants[0].is_initial == 1` 且 `variants[1..]` 均 `is_initial == 0`**；核验 **`LayoutTable` 中每一个 `LayoutKind::StateBlock` 必在 `ColdSchemaTable` 有对应项且无重复**；核验每个冷态布局递归零 `Str`/句柄/视图，并依据 Section 3 完整元数据独立重算每条 `schema_hash` 及头部 `cold_schema_hash`，失配即拒。 | `E_JBC_INVALID_LAYOUT`、`E_JBC_RECURSIVE_LAYOUT`、`E_JBC_COLD_SCHEMA_INVALID` |
| **P3 · 函数签名、栈槽分区、`reads_states` 与传递 `Hotfix` 防火墙（闭环 `C-03`/`R3-M01`）** | 核验 `entry_fn_id`（若 `HAS_MAIN`：有效、无 `sret`、`param_reg_slots == 0`、`ret_reg_ty == I64`）；核验每函数 `reg_types.len() <= MAX_REGS_PER_FN`、`frame_mem_bytes <= 2 MiB`、**`frame_slots` 按升序排列且严格互不重叠（`prev_end <= cur.offset`）、逐槽对齐且 `last_end <= frame_mem_bytes`（根绝异类型同偏移叠槽伪造）**、全部形参 `StateView(L)` 必在 `reads_states` 中、全部 `reads_states` 必指向 `ColdSchemaTable`；**独立依据 `EffectDesc.canonical_id` 末段字符串判定高危效应集合 `{"Fs","Process","Net","RawSocket","UnsafeHost"}` 并校验与 `is_forbidden_hotfix` 一致（防篡改置 0）**；若 `module_kind == Hotfix`：**100% 严禁高危效应，100% 严禁在 `frame_slots`、`reg_types` 的 `MutPtr(L)`、`sret` 或返回值中出现任何携带 `CONTAINS_STATE_OR_SM` 标志的布局**（彻底封死 `FrameSlotPtr` 凭空零值伪造冷态，与 `T2-11`/`T2-25 ②` 100% 统一；同时显式放行 `StateView(L)` 与 `ConstPtr(L)` 支撑只读 `match view.order` 与 `.is_terminal()`）；若 `flags & HOTFIX_PACK != 0`：强制包内全函数均为 `Hotfix` 且冷表全为 `RequiredByHotfix`。 | `E_JBC_INVALID_FN`、`E_JBC_OFFSET_OOB`、`E_JBC_HOTFIX_VIOLATION` |
| **P4 · 逐指令类型、常量池/值域、积/和分离与边界（闭环 `C-01`/`C-02`/`R2-C01`/`R2-M01`/`R2-M02`/`R3-M01`）** | 核验 `Opcode` 与保留位；**核验全部池索引上界与立即数值域（闭环 `R2-M01`）**：`ConstStr` 核验 `imm32 < string_pool.len()`、`Const64` 核验 `imm32 < const64.len()` 且 `dst ∈ {I64, U64}`、`ConstI128` 核验 `imm32 < const128.len()`、`JumpTable` 核验 `jt_idx < jump_tables.len()`、`EffectCall` 核验 `id24 < effect_call_sites.len()`、`Trap`/`AssertTrue` 核验 `trap_kind` 枚举有效、`ConstBool` 核验 `imm32 <= 1`、`ConstI32Sign`/`ConstU32Zero` 核验立即数严格落在 `reg_types[dst]` 位宽值域内；核验寄存器越界及相邻对（`I128` `(I128Lo, I128Hi)`、`SliceSub` `(U64, U64)`）；**积/和/容器严格隔离**：`Field*Ptr`/`Load*Off`/`Store*Off` 仅允许用于 `Struct`/`StateBlock` 且 `off24` 必须精确命中某声明字段偏移与类型，严禁用于 `FixedStr`/`RingBuf`/`Array` 或和类型；`LoadVal`/`StoreVal` 仅允许用于全部叶类型（含 `Unit`/`I128`/`Str`）；和类型仅允许 `ReadTag`/`InitVariant`/`VariantStoreField`/`VariantLoadField`（其中 `VariantLoadField` 常规聚合必须拷入 `dst: MutPtr(FieldL)`，**唯当 `caller.module_kind == Hotfix` 且 `FieldL` 携带 `CONTAINS_STATE_OR_SM` 时允许 `base: ConstPtr(SumL)` 派生只读 `dst: ConstPtr(FieldL)`**；对 `StateMachine` 布局，除所属 `step_fn_id` 外 `InitVariant` 仅允许构造 `variants[0]` 初态，且禁止对 `StateMachine` 执行 `ZeroMem`）；**粘滞只读**：一切写入指令（含 `StoreVal` `dst`、`VariantStoreField` `base`）与 `MutPtr` 派生指令严禁接受 `ConstPtr`/`StateView`；`FrameSlotPtr` 核验 `slot_idx < frame_slots.len()` 且 `frame_slots[slot_idx].layout_id == L`；核验全部跳转与 `JumpTable` 目标在 `0..code.len()` 且末指令为无条件终结符。 | `E_JBC_INVALID_OPCODE`、`E_JBC_REG_OOB`、`E_JBC_TYPE_MISMATCH`、`E_JBC_WRITE_THROUGH_READONLY`、`E_JBC_OFFSET_OOB`、`E_JBC_BAD_JUMP`、`E_JBC_MISSING_TERMINATOR`、`E_JBC_HOTFIX_VIOLATION` |
| **P5 · 可达块 $\top$ 必初始化数据流（闭环 `M-03`/`R2-C01`/`R2-M02`/`R3-M01`）** | 从 `pc = 0` 划分基本块并标记 `reachable`；入口块 `in[0] = param_handle_mask`，**所有非入口可达块初值 `in[b] = out[b] = ALL_ONES` ($\top$)**，按多前驱位与 `&` 求最大不动点；收敛后仅对可达块检查每条指令读取的全部非标量句柄（`MutPtr`/`ConstPtr`/`StateView`/`Slice`/`OptSlice`/`Str`）均已 `Init`（明确包含：`LoadVal` 当 `LeafL == Str` 时定义 `dst`、`StoreVal` 读取 `dst` 且当 `LeafL == Str` 时读取 `a`、`VariantLoadField` 当字段为 `Str` 或 `Hotfix` 只读冷态 `ConstPtr(FieldL)` 投影时定义 `dst`、当常规聚合拷出至 `dst: MutPtr(FieldL)` 时读取 `dst`、`VariantStoreField` 读取 `base` 及句柄源 `src`）。 | `E_JBC_UNINIT_HANDLE` |
| **P6 · 跨函数调用、效应、`reads` 与热更隔离（闭环 `C-03`/`M-01.5`）** | 核验 `Call` 的 `fn_id` 有效、连续实参窗口 `arg_base + param_reg_slots <= num_regs` 且逐槽 `RegTy` 严格吻合、按 §3.2 规则核验 `dst`（`Void` 时 `dst == 0`、`I128Lo` 时核验对）、`callee.required_effects ⊆ caller.required_effects`、**`callee.reads_states ⊆ caller.reads_states`**；若 `caller.module_kind == Hotfix`，**禁止调用 `callee.fn_flags & FN_FLAG_SM_STEP != 0` 或 `sret` / 返回值含 `CONTAINS_STATE_OR_SM` 的有状态函数**（合法放行冷/普通模块中的纯计算与只读 `StateView` 查询辅助函数，与 `v0.2.0` 100% 一致）；核验 `EffectCall` 的 `eff_id ∈ caller.required_effects` 与 `EffectMethodDesc` 签名全等。 | `E_JBC_CALL_MISMATCH`、`E_JBC_EFFECT_VIOLATION`、`E_JBC_HOTFIX_VIOLATION` |

---

## 6. 纯 Rust 零依赖 Tier-0 寄存器虚拟机 `jian-vm`（`src/vm.rs`）

### 6.1 `VMContext` 与固定容量内存布局（零 `unsafe` + 防 JIT 悬垂，闭环 `C-02`/`M-05`）

```rust
pub const MAX_VM_ARENA_BYTES: usize = 1024 * 1024 * 1024; // 1 GiB 硬上限（严守 < u32::MAX）

pub struct VmConfig {
    pub max_call_depth: u32,       // 默认 1024
    pub max_stack_bytes: usize,    // 默认 4 * 1024 * 1024 (4 MiB，上限 1 GiB)，初始化即固定分配不重迁
    pub max_cold_bytes: usize,     // 默认 4 * 1024 * 1024 (4 MiB，上限 1 GiB)，初始化即固定分配不重迁
    pub max_regs_total: usize,     // 默认 128 * 1024 (1 MiB u64 寄存器栈)，尾部额外保留 256 护垫槽
    pub fuel_limit: Option<u64>,   // 默认 None（沙盒/防死循环可设有限配额）
    pub enable_hot_counters: bool, // 默认 false（Step 2B/3 懒 JIT 预留）
    pub track_stats: bool,         // 默认 false
}
```

- **固定不重迁三区内存（闭环 `M-05` & `C-02`）**：
  1. `cold_mem: Vec<u8>`：初始化即定长分配，宿主经 `Vm::alloc_cold_state(layout_id) -> ColdHandle { canonical_name, schema_hash, offset, size }` 按对齐初始化冷态；`Vm::call` 绑定 `ColdHandle` 到 `StateView(L)` 形参时强制核对 `canonical_name`、`schema_hash` 与 `offset + size <= cold_mem.len()`；
  2. `stack_mem: Vec<u8>` + `stack_top: usize`：初始化即固定分配 `max_stack_bytes`，执行期**严禁重分配**（触顶立即 `VmTrap::StackOverflow`）；**每次函数入帧若 `frame_mem_bytes > 0`，立即执行 `stack_mem[saved_top..new_top].fill(0)` 全量清零防栈残留伪造（闭环 `C-02`）**；返回时 `stack_top = saved_top` O(1) 回收；
  3. `reg_stack: Vec<u64>` + `reg_top: usize`：初始化即固定分配 `max_regs_total + 256`；对 `num_regs <= 256` 函数入口切出 `&mut [u64; 256]`，配合 `u8` 索引让 LLVM 在 `#![forbid(unsafe_code)]` 下静态消除热循环全部寄存器越界检查；`> 256` 寄存器大函数走通用 `&mut [u64]` 回退路径。
- **VM 纵深防御（闭环 `R2-C01`）**：`StringPool::get`、`FixedStr`、`RingBuf`、`stack_mem` 与 `cold_mem` 全部访问统一使用 `.get(...).ok_or(VmTrap::Unreachable)`，严禁裸 `[]` 下标引发 Rust panic。
- **单态化派发与完整 Fuel 安全点（闭环 `M-04`）**：
  - `exec_frame<const CHECK_FUEL: bool, const TRACK_STATS: bool>` 在默认运行与基准下以 `<false, false>` 编译，Fuel 与统计分支在编译期 100% 擦除；
  - 当 `CHECK_FUEL == true` 时，**所有后向跳转（任意 `Jmp`/`BrIf*`/`JmpIf*`/`LoopIncLt*`/`JumpTable` 满足 `target <= pc`）与所有 `Call`** 均触发安全点扣减步数（至少扣 1），耗尽立即返回 `VmTrap::OutOfFuel`。

### 6.2 宿主能力接口 `HostHandler`、`HostVal` 与结构化陷阱 `VmTrap`（闭环 `M-01.4`）

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVal {
    Unit,
    Bool(bool),
    I8(i8), I16(i16), I32(i32), I64(i64), I128(i128),
    U8(u8), U16(u16), U32(u32), U64(u64),
    Str(String),
    /// 聚合参数/返回值或 StateView 只读投影（按 Canonical JBC repr(C) 字节传输）
    Bytes(Vec<u8>),
    /// Slice<T> 只读视图字节与元素步长
    SliceBytes { elem_stride: usize, len: usize, data: Vec<u8> },
}

pub trait HostHandler {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String>;
}
```

- 内置 `StdConsoleHost`（直接写入 `std::io::stdout`，`Console.println` / `Console.print` 返回 `HostVal::I64(0)`）与 `CaptureHost`（捕获 stdout 文本并支持测试注册自定义 `effect` 闭包，如 `Clock`/`BrokerIo`/返回动态 `Str` 或聚合/精化值的宿主方法）；
- 若 `EffectMethodDesc.has_sret == 1`，VM 校验宿主返回的 `HostVal::Bytes(buf)` 长度精确等于 `sret_layout.size` 后写入 `sret`（失配报 `VmTrap::HostError`）；
- 结构化陷阱 `VmTrap`（附带 `fn_name` + `file:line` SourceMap 回溯栈，映射至 `E_VM_*`）：`IntOverflow`、`FixedOverflow`、`DivByZero`、`IndexOutOfBounds`、`RefinementViolation`、`RequiresViolation`、`EnsuresViolation`、`OutOfFuel`、`StackOverflow`、`HostError(String)`、`Unreachable`。

### 6.3 CLI 与公共 API 演进（闭环 `M-06` / `m-03`）

| 命令 / API | Step 2A 精确行为与边界规则 | 向后兼容与多语言保证 |
| :--- | :--- | :--- |
| `jian run [--backend vm\|rust] [--fuel N] [--format text\|json] [--lang zh\|en] [-p pkg] [--offline] [--frozen] <file.jian\|dir\|Jian.toml\|file.jbc>` | 默认 `--backend vm`；传入 `.jbc` 时先走强制 Verifier，再复核 `HAS_MAIN`（缺则报 `E_NO_MAIN`）、签名 `() -> I64`（错则报 `E_INVALID_MAIN`）与仅含 `Console` 效应（越界报 `E_UNSUPPORTED_MAIN_EFFECT`）；正常退出返回 `main` 返回值 `code as i32`；**触发 `VmTrap` 统一以退出码 `101` 退出**（`text` 模式向 `stderr` 打印双语陷阱与 SourceMap 回溯，`--format json` 向 `stdout` 打印规范 `Diagnostic` JSON `"ok":false`）。 | 现有 `t5_01`/`t5_02` 零改动无缝切上 `jian-vm`；所有 `--backend`/`--fuel` 非法值均走 `locales/{zh,en}.messages`（退出码 `2`） |
| `jian compile [--emit rust\|jbc] [-o out] ...` | 默认 `--emit rust`（若显式 `--emit jbc` 或 `-o` 以 `.jbc` 结尾则产出 `.jbc`）；库文件或非标准 `main` 签名以 `HAS_MAIN = 0` 正常编译出库 `.jbc`；**若产出 `.jbc` 却未传 `-o <路径>`，严禁向终端倾倒二进制，直接打印本地化错误 `ui.err_jbc_output_required` 并退出 `2`**。 | 现有 `jian compile Jian.toml -o gen.rs` 100% 兼容 |
| `jian verify [--format json\|text] [--lang zh\|en] <file.jbc>` | 独立执行强制 Bytecode Verifier，通过打印 `ui.jbc_verify_ok`（`json` 模式 `{"ok":true,"diagnostics":[]}`），失败退出 `1` 并输出全部 `E_JBC_*` 诊断。 | 新增子命令 |
| `jian disasm <file.jbc>` | 解码并输出 `.jbc` 头部摘要、`cold_schema_hash`、`export_abi_hash`、布局表、效应表与每函数反汇编清单。 | 新增子命令 |
| 版本号同步策略（闭环 `m-03`） | Step 2A 阶段保持 `Cargo.toml` 与 `ui.usage` 同步为 **`v0.2.0`**（确保 `--help` 与 `--version` 绝不分裂），待 Step 2B 完整收官封版时统一升级至 `v0.3.0`。 | 零版本号漂移 |
| 公共 Rust 库 API (`src/lib.rs`) | 新增 `compile_to_jbc`、`compile_project_to_jbc`、`run_source_on_vm`、`run_project_on_vm`、`run_jbc_bytes_on_vm`；原 `compile_to_rust*`/`check_*` 签名全保留。 | 100% 兼容 |

---

## 7. 新增诊断码完整清册（精确总计：33 个独立诊断码 + 8 个 UI 模板键）

> 全部成对登记至 `locales/zh.messages` 与 `locales/en.messages`，由 `zh_and_en_catalogs_have_exact_key_parity` 强制校验。

| 分组（精确计数） | 精确诊断码 / 模板键清单 |
| :--- | :--- |
| **容器、完整性与布局校验（9 个）** | `E_JBC_BAD_MAGIC`、`E_JBC_UNSUPPORTED_VERSION`、`E_JBC_TRUNCATED`、`E_JBC_BAD_CHECKSUM`、`E_JBC_LIMIT_EXCEEDED`、`E_JBC_INVALID_UTF8`、`E_JBC_INVALID_LAYOUT`、`E_JBC_RECURSIVE_LAYOUT`、`E_JBC_COLD_SCHEMA_INVALID` |
| **函数、指令、只读、CFG 与调用校验（12 个）** | `E_JBC_INVALID_FN`、`E_JBC_HOTFIX_VIOLATION`、`E_JBC_INVALID_OPCODE`、`E_JBC_REG_OOB`、`E_JBC_TYPE_MISMATCH`、`E_JBC_WRITE_THROUGH_READONLY`、`E_JBC_OFFSET_OOB`、`E_JBC_BAD_JUMP`、`E_JBC_MISSING_TERMINATOR`、`E_JBC_UNINIT_HANDLE`、`E_JBC_CALL_MISMATCH`、`E_JBC_EFFECT_VIOLATION` |
| **VM 运行时陷阱与 Schema 闸门（12 个）** | `E_VM_COLD_SCHEMA_MISMATCH`、`E_VM_INT_OVERFLOW`、`E_VM_FIXED_OVERFLOW`、`E_VM_DIV_BY_ZERO`、`E_VM_INDEX_OUT_OF_BOUNDS`、`E_VM_REFINEMENT_VIOLATION`、`E_VM_REQUIRES_VIOLATION`、`E_VM_ENSURES_VIOLATION`、`E_VM_OUT_OF_FUEL`、`E_VM_STACK_OVERFLOW`、`E_VM_HOST_ERROR`、`E_VM_UNREACHABLE` |
| **新增 CLI 与陷阱 UI 模板键（8 个）** | `ui.jbc_compiled`、`ui.jbc_verify_ok`、`ui.vm_trap_header`、`ui.vm_trap_frame`、`ui.err_invalid_backend`、`ui.err_invalid_emit`、`ui.err_invalid_fuel`、`ui.err_jbc_output_required` |

**校验合计**：`9 + 12 + 12 = 33` 个独立新增诊断码 + `8` 个 UI 模板键（零误差）。

---

## 8. 官方 PUC-Lua 5.4 性能对拍擂台设计（`benchmarks/`，闭环 `M-07`）

### 8.1 公平性、防溢出与可复现铁律

1. **三方真刀真枪同口径（`.jbc` vs `.luac`）**：
   - B1–B3 正式跑分统一对比 **预编译字节码执行时间**：`target/release/jian run bench.jbc` vs 官方 `-O2` 编译的 `lua54 bench.luac`（由官方 `luac -o bench.luac bench.lua` 预编译，消除 Lua 源码解析时间不对等）；B4 单独同时测 `.jbc` vs `.luac` 及 `.jian` vs `.lua` 源码冷启动；
   - **完整 64 位校验和经 `stdout` 输出**：每个 `.jian` 基准自带 15 行纯简律逐位打印函数 `print_i64(v: I64)` 输出 `CHECKSUM=<decimal>\n` 并 `return 0;`（规避 Linux/macOS 8 位退出码截断），与 Lua 5.4 的 `print("CHECKSUM=" .. checksum)` 做精确字符串比对，**差 1 位即判失败**；
   - **不设人为残障**：Lua 5.4 侧一律使用官方最地道的高性能 64 位原生整数写法（如 `fee = (notional * 5) // 10000` 直算，严禁人为套慢速代码），且所有中间值与累加器均严格非负且数学证明 `< i64::MAX`（消除 Lua 5.4 负数 `//` 向下取整与简律向零截断分歧，并杜绝 `i64` 溢出）；
   - 单题迭代次数调校至单轮耗时 `>= 100ms`（压低进程启动噪声），每题 `1` 轮预热 + `7` 轮实测取 Median / P95（ms）与加速比（`Lua54 / Jian-VM`），附列 `jian --backend rust`（`rustc -O`）作为原生上界参照；
2. **工具链管理**：提供 `benchmarks/run_benchmarks.{ps1,sh}` 与一键拉取/编译官方 Lua 5.4.7 脚本 `benchmarks/fetch_lua54.{ps1,sh}`，下载目录 `benchmarks/.tools/` 列入 `.gitignore`（不向 Git 夹带二进制）。

### 8.2 四道同口径真实业务题

| 编号 | 题目与业务场景 | 防溢出精确算法与 stdout 校验和 | 重点对拍优势 |
| :--- | :--- | :--- | :--- |
| **B1** | **64 位定点密集结算** (`bench_fixed_settlement`) | `2,000,000` 次迭代：Park-Miller LCG `seed = (seed * 48271) % 2_147_483_647`（最大积 `~1.03 × 10^14 << i64::MAX`）；构造 `px = (3000 + seed % 1500) + (sub * 0.25)`（`10^8` `Price`）与 `qty = (1 + (seed / 1500) % 20) + (half * 0.5)`（`10^8` `Qty`）；计算 `notional = px * qty`（简律直用 `Price * Qty`；Lua 5.4 用最优 2 步整数算 `(px_int * qty_raw) + ((px_frac * qty_raw) // 100000000)` 零浮点误差）、`fee = notional * 5_bps`（Lua 5.4 直接 `(notional * 5) // 10000`）、按 `0.25_px` 取整；累加 `acc = (acc + notional.raw() + fee.raw() + rounded.raw()) % 1_000_000_007`（恒非负且 `< 10^14` 永不溢出），打印 `CHECKSUM=<acc>`。 | 强类型无装箱 64 位寄存器 + `MulPriceQty`/`MulFixedBps` 单指令 vs Lua `TValue` 拆箱与防 64 位乘溢拆分 |
| **B2** | **多分支状态机百万次 `.step()`** (`bench_sm_million_steps`) | 驱动 5 态 6 事件带 `when` 守卫与 `deny` 规则的 `OrderTicket` 状态机完成 **`1,000,000` 次状态转移**（由同款无溢出 LCG 驱动 Submit / PartialFill / RequestCancel / CancelRejected / FullFill / Denied 非法事件），终态后重建初态继续；汇总 `(filled_cnt * 1_000_003 + canceled_cnt * 1009 + denied_cnt * 37 + total_filled_raw) % 1_000_000_007` 打印 `CHECKSUM=...`；Lua 5.4 用地道表结构状态机与最优局部变量缓存分发。 | 扁平 `stack_mem` + `JumpTable` O(1) 分发 + 零 GC 分配 vs Lua 表分配与哈希查键 |
| **B3** | **冷态扁平结构体/定长数组批量扫描** (`bench_array_struct_scan`) | 冷态块 `state DeskBook` 内含 `Array<OrderEntry, 1024>`（`id: I64, px: Price, qty: Qty, side: Side, active: Bool`），经 `StateView<DeskBook>` 与 `Slice<OrderEntry>` 执行 `1,000` 轮全表扫描（`1,024,000` 次结构体过滤筛选），对满足 `active && px >= threshold` 的条目累加 `(acc + id + px.raw() / 10000 + qty.raw() / 10000) % 1_000_000_007` 打印 `CHECKSUM=...`；Lua 5.4 为 1,024 项记录数组表执行同逻辑扫描。 | 无哈希直偏移 `LoadI64Off` + `LoopIncLt` 超指令 + L1 紧凑连续内存 vs Lua 表数组指针跳转 |
| **B4** | **冷启动延迟与峰值内存** (`bench_cold_start_mem`) | 连续 20 次冷进程拉起 `jian run bench_cold_start.jbc` / `.jian` vs `lua54 bench_cold_start.luac` / `.lua` 测 Median/P95 墙钟耗时（ms），并记录运行 B3 时的进程峰值工作集 / Max RSS（KB）。 | 实锤 `< 10ms` 级脚本秒启与极低静态内存水位 |

### 8.3 Step 2A 擂台硬准出门槛

- **结果一致性**：B1–B4 在 `jian-vm` Tier-0、`jian --backend rust` 与官方 `PUC-Lua 5.4` 三端 stdout `CHECKSUM=...` **100% 一致**；
- **纯解释器性能红线**：`jian-vm` Tier-0（关 JIT，`--release`）在 **B1、B2、B3 三道核心题上全面快于官方 PUC-Lua 5.4（`luac` 预编译版，加速比 > 1.0x）**，且 B4 `.jbc` 冷启动 Median `< 10ms`；**若任一核心题跑输官方 Lua 5.4，必须剖析热点并优化派发/融合直至全面反超方可收官**。

---

## 9. 完整测试用例规格矩阵（精确总计：89 组核心测试 + 100 组随机差分 + 500 轮畸形 `.jbc` 模糊回归 + 4 组基准擂台）

### T1：扁平 `repr(C)` 布局、冷态 `Schema Hash` 与 `.jbc` 确定性（12 组 · `tests/step2a_layout_schema.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T1-01` | 全部 9 种整数位宽、`Bool`、`Unit`、`Fixed`、`Bps`、`I128` 尺寸与对齐 | 与 §2.1 表 100% 一致（`I128` 为 `(16, 16)`） |
| `T1-02` | `Struct` / `StateBlock` 混合对齐（`U8, I64, U16, I128, Bool`）声明序偏移与尾对齐 | 偏移严格按 C `repr(C)` 对齐，绝不重排 |
| `T1-03` | `FixedStr<N>`（`N = 1, 7, 8, 16, 65`）与 `RingBuf<T, N>`（`I8`/`I64`/`Struct`）布局计算 | `FixedStr` `len@0, buf@8, size=align_up(8+N, 8)`；`RingBuf` `head@0, len@8, slots@align_up(16, T.align)` |
| `T1-04` | `Option<T>`、`Result<T, E>`、`Enum`（含 1 变体与 `>256` 变体）、`StateMachine`、`StateMachineEvent`、`StateMachineError` 标签与载荷偏移，并核对 `layout.size <= types::static_size_bytes`（闭环 `C-04`） | `types.rs` 与 `layout.rs` 标签宽度完全一致，零静通过但布局超限 |
| `T1-05` | `POD_BITWISE_EQ` 标志精确判定（无填充纯标量 `Struct`/`Array`/`FixedStr` 为 `true`；含填充字节、`Str`、`RingBuf`、和类型均为 `false`） | 杜绝填充位误比或 `RingBuf` 物理误比 |
| `T1-06` | 冷态 `Schema Hash` 无关变动稳定性（改动无关模块注释、函数体或调整无关文件顺序，覆盖 `is_lib_root` 规范名无双冒号空段 `m-01`） | `schema_hash` 与 `cold_schema_hash` 字节完全不变 |
| `T1-07` | 冷态 `Schema Hash` 变更灵敏度（改字段名、顺序、`I32->I64`、`Fixed` scale、`Array` 容量、精化区间、嵌套 `StateMachine` 与 `StateMachineEvent` 字段） | 8 种结构变更 100% 产生不同 `schema_hash` |
| `T1-08` | `hotfix` 模块 `RequiredByHotfix` 条目生成与 `verify_cold_schema_compatibility` 放行正例 | 相同冷态下热更包改逻辑返回 `Ok(())` |
| `T1-09` | `verify_cold_schema_compatibility` 拒绝结构篡改（冷态新增字段/改类型/改精化区间，或 `HOTFIX_PACK` 夹带非热更函数） | 精准拦截 `E_VM_COLD_SCHEMA_MISMATCH` / `E_JBC_HOTFIX_VIOLATION` |
| `T1-10` | `export_abi_hash` 灵敏度（改 `pub fn` 函数体不变；改签名/`reads`/`uses` 必变） | 精准反映公开契约变化 |
| `T1-11` | `.jbc` 编码/解码往返无损性（单文件 + 多包工程 + 完整 Section 3 语义元数据） | 往返全部字段与指令流 100% 相等 |
| `T1-12` | `.jbc` 跨调用确定性（同一多包工程连续编译两次与不同路径顺序解析） | 两次产出 `.jbc` 字节流 SHA-256 100% 相同 |

### T2：强制字节码校验器安全攻防矩阵（27 组 · `tests/step2a_jbc_verifier.rs`）

| 编号 | 攻击向量 / 边界目标 | 预期拦截诊断码 |
| :--- | :--- | :--- |
| `T2-01` | 坏魔数（`b"ELF\0"`）与过短文件（`< 120` 字节） | `E_JBC_BAD_MAGIC`、`E_JBC_TRUNCATED` |
| `T2-02` | 不支持版本号（`major = 1, minor = 0`）与非零保留标志位 | `E_JBC_UNSUPPORTED_VERSION`、`E_JBC_TRUNCATED` |
| `T2-03` | 截断段负载与合法 `.jbc` 末尾追加 1 字节垃圾 | `E_JBC_TRUNCATED` |
| `T2-04` | 翻转指令流中任意 1 bit（不更新 `payload_sha256`） | `E_JBC_BAD_CHECKSUM` |
| `T2-05` | 恶意超限计数炸弹（`string_pool_bytes = 200 MiB`、`reg_count = 65536`、`frame_mem_bytes = 10 MiB`、`variants = 5000`） | `E_JBC_LIMIT_EXCEEDED`（零 OOM 崩溃） |
| `T2-06` | 字符串池非法 UTF-8（`[0xFF, 0xFE]`）、空字符串池或 `pool[0] != ""` | `E_JBC_INVALID_UTF8` |
| `T2-07` | 伪造 `LayoutTable` 递归引用环（`L0 -> L1 -> L0`） | `E_JBC_RECURSIVE_LAYOUT` |
| `T2-08` | 篡改字段偏移未对齐、字段越出 `size`、超 256 KB、伪造 `POD_BITWISE_EQ` 或 `CONTAINS_STATE_OR_SM` | `E_JBC_INVALID_LAYOUT` |
| `T2-09` | 冷态 `StateBlock` 偷塞 `Str` 字段，或篡改 `ColdSchemaTable` 哈希与 Section 3 重算值不符 | `E_JBC_COLD_SCHEMA_INVALID` |
| `T2-10` | 篡改 `entry_fn_id` 越界或 `main` 签名返回 `Bool` / 带参数 | `E_JBC_INVALID_FN` |
| `T2-11` | `Hotfix` 函数直接声明高危效应 `Fs`/`Net` 或直接持冷态 `MutPtr` 槽 | `E_JBC_HOTFIX_VIOLATION` |
| `T2-12` | 未定义 `Opcode = 0xFF`、非零保留指令位、非法 `TrapKind`、`ConstBool(imm=2)` 与 `ConstI32Sign(I8, 1000)` / `ConstU32Zero(U8, 300)`（闭环 `R2-M01`） | `E_JBC_INVALID_OPCODE` / `E_JBC_TYPE_MISMATCH` |
| `T2-13` | 指令访问 `reg >= num_regs`、`I128` 奇数尾寄存器或 `SliceSub` 尾寄存器对越界 | `E_JBC_REG_OOB` |
| `T2-14` | 类型混淆攻击（`AddI64` 读 `Str`、`StrEq` 读 `I64`、`Const64` 写 `U8`、`LoadI64Off` 命中 `Str` 字段） | `E_JBC_TYPE_MISMATCH` |
| `T2-15` | **粘滞只读越权写**：`StoreI64Off`/`StoreVal`/`ZeroMem`/`CopyBytes`/`VariantStoreField` 写入 `StateView`/`ConstPtr`，或 `FieldMutPtr` 从 `StateView`/`ConstPtr` 派生可变指针 | `E_JBC_WRITE_THROUGH_READONLY` |
| `T2-16` | `frame_slots` 异类型重叠偏移、未对齐、`u32` 回绕（`0xFFFF_FFF0 + 32`）、`FrameSlotPtr` 越界槽索引、`Field*Off` 未命中声明字段，以及 `ConstStr`/`Const64`/`ConstI128`/`JumpTable`/`EffectCall` 池索引越界（闭环 `R2-M01`） | `E_JBC_OFFSET_OOB` |
| `T2-17` | `Jmp` / `JmpIf*` / `LoopIncLt*` 跳出 `0..code.len()`（正/负溢）与 `JumpTable` 含越界目标 | `E_JBC_BAD_JUMP` |
| `T2-18` | 空函数体或末指令为非终结指令（落空出界） | `E_JBC_MISSING_TERMINATOR` |
| `T2-19` | **未初始化句柄 CFG 数据流（含循环头 $\top$ 检验）**：入口未赋值读 `MutPtr`/`Str`/`Slice`、单分支初始化后合流读均拒；合法循环内读取外层 `StateView`/`Str` 形参放行 | 违规报 `E_JBC_UNINIT_HANDLE`，循环合法读取 `Ok` |
| `T2-20` | 跨函数 `Call` 实参窗口越界、实参 `RegTy` 不符或 `Void` 返回时 `dst != 0` / `I128` 返回 `dst` 非配对 | `E_JBC_CALL_MISMATCH` |
| `T2-21` | `uses []` 函数偷调带 `Console` 效应子函数或直接发射 `EffectCall` | `E_JBC_EFFECT_VIOLATION` |
| `T2-22` | **确定性字节突变模糊测试（500 轮）**：随机截断、随机字节翻转、重算 SHA-256 后篡改指令段 | 500 轮 100% 返回 `Ok`/`Err`，**0 panic、0 OOM、0 死循环** |
| `T2-23` | **内存与变体 TOCTOU 混淆攻防（闭环 `C-02`/`R2-C01`/`R2-M02`）**：① 企图对 `FixedStr`/`RingBuf`/`Enum` 执行 `Load*Off`/`Store*Off`（静态拒）；② 对 `Enum(I64\|Str)` 执行 `InitVariant(1) -> InitVariant(0) -> VariantStoreField(0, 0xDEAD_BEEF) -> VariantLoadField(1)` 触发原子验签 `Trap(Unreachable)`（零悬留内部指针）；③ 子帧写 `0xDEAD_BEEF` 返回后新帧读零初始化含 `Str` 槽得合法 `""`；④ 0 变体空枚举执行 `ReadTag` 零越界返回 `Trap(Unreachable)` | 全部拦截或安全返回，零 panic、零伪造句柄 |
| `T2-24` | **冷表空置与 `reads_states` 漏传绕过（闭环 `C-03` 盲区 B）**：① `LayoutTable` 含 `StateBlock` 但 `ColdSchemaTable` 留空；② 形参含 `StateView(L)` 但 `reads_states` 留空；③ `caller` 漏 `reads_states` 调用 `callee`；④ 宿主向 `Vm::call` 传错 `ColdHandle` 哈希或越界偏移 | 分别拦截 `E_JBC_COLD_SCHEMA_INVALID`、`E_JBC_INVALID_FN`、`E_JBC_CALL_MISMATCH`、`E_VM_COLD_SCHEMA_MISMATCH` |
| `T2-25` | **`Hotfix` 穿透攻防（闭环 `C-03`/`R3-M01`）**：① 手工篡改 `"Fs"` 的 `is_forbidden_hotfix = 0`；② `Hotfix` 在 `frame_slots`/`reg_types` 声明 `StateBlock`/`Struct`/`Result<SM, Err>` 等任意 `CONTAINS_STATE_OR_SM` `MutPtr`（企图凭空零值伪造 `StateView`）；③ `Hotfix` 企图 `Call` `__sm_step_*` 或返回冷态的有状态函数；④ `Hotfix` 合法使用 `ConstPtr(StateMachine)`、经 `VariantLoadField` 只读投影嵌套子状态机 `ConstPtr(ChildSm)` 及调用冷模块只读 `StateView` 查询辅助函数 | 攻击 ①②③ 全部拦截 `E_JBC_HOTFIX_VIOLATION`；合法 ④ 通过 |
| `T2-26` | **`LoopIncLtI64(I64::MAX)` 防溢出与恶意 `Jmp(-1)` Fuel 熔断（闭环 `C-02`/`M-04`）**：① 手写 `.jbc` 令 `a = I64::MAX` 执行 `LoopIncLtI64`；② 手写 `0: Jmp(-1)` 在 `fuel_limit = Some(100)` 下执行 | ① 零溢出零死循环正常落出；② 精准触发 `VmTrap::OutOfFuel` |
| `T2-27` | **`EffectCall` 精化返值越界守卫（闭环 `M-01.4`）**：恶意/故障 `CaptureHost` 返回超出 `Bps<0..=1000>` 的值 `9999` | MIR 守卫精准触发 `VmTrap::RefinementViolation` |

### T3：`jian-vm` Tier-0 完整运行语义与边界矩阵（29 组 · `tests/step2a_vm_semantics.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T3-01` | 全部 9 种整数位宽四则/取余/一元负/比较与极端值 `I8::MIN`/`I64::MIN`/`I128::MIN`/`U64::MAX` | 精确结果 100% 匹配 |
| `T3-02` | 整数与定点溢出/除零陷阱精准分界（`I8::MAX+1`、`I64::MIN/-1`、`I128::MIN.neg()` -> `IntOverflow`；`Price::MAX + 1`、`Price*Qty` 溢出、`-Bps(MIN)` -> `FixedOverflow`；`/ 0` -> `DivByZero`） | 精准触发对应 `VmTrap` 且含源码行号 |
| `T3-03` | 整数全方法族（`checked_*`/`saturating_*`/`min`/`max`/`abs`/`rem_euclid`）与 `from`/`try_from` | 覆盖全部正常、`None` 与陷阱分支 |
| `T3-04` | 定点 `Price`/`Qty`/`Notional` 与自定义 `unit`（`scale = 0, 4, 8, 12`）全运算与全方法（`raw`/`from_raw`/`from_int`/`checked_*`/`saturating_*`/`abs`/`mul_qty`/`mul_bps`/除单位/向零取余） | 与 Rust 后端 100% 位级一致 |
| `T3-05` | 精化形参运行期守卫、`requires` 与 `ensures`（含 `?` 早返回必须仍经 `ensures` 校验） | 精准触发 `RefinementViolation`/`RequiresViolation`/`EnsuresViolation` |
| `T3-06` | `Option<T>` 与 `Result<T, E>` 构造、`is_some`/`is_none`/`unwrap_or`/`is_ok`/`is_err` 与嵌套 `?` 链式传播 | 全分支正确 |
| `T3-07` | `Array<T, N>`（含 `Array<Str, N>`、`Array<I128, N>`、`Array<Struct, N>`）字面量、`[init; N]`（副作用计数器证 `init` 仅求值 1 次）、`a[i]`/`a[i]=v` 越界陷阱、`len`/`get`/`set`/`as_slice`/`slice`/`clone`（闭环 `R2-M02`） | 全部正常与越界行为 100% 一致 |
| `T3-08` | `Slice<T>` 与 `Option<Slice<T>>`（`None`/`Some`、二次切片、越界与 `start > end` 返回 `None`、`sl[i]` 越界陷阱、`for x in sl`） | 零堆单寄存器运行 100% 正确 |
| `T3-09` | `FixedStr<N>` 全方法（含多字节 UTF-8、超长返回 `None`、`from_ascii` 拒非 ASCII、`byte_at`/`to_ascii_uppercase`/`eq_str`） | 100% 对齐 `JianFixedStr` |
| `T3-10` | `RingBuf<T, N>` 全方法（`try_push`/`push_overwrite` 返旧值/`pop_front`/`get`/`last`/`clear`/`for x in rb` FIFO/异 `head` 逻辑 `==`） | 100% 对齐 `JianRingBuf` |
| `T3-11` | 短路逻辑 `&&` / `||`（右侧含 `1 / 0` 与副作用计数） | 零陷阱、副作用计数精确 |
| `T3-12` | **满界无溢出 `ForRange`**（`0_u8..=255_u8` 恰好 256 次、`(I64::MAX - 2)..=I64::MAX`、`5..3` 空范围、`break`/`continue`、`I128` 范围循环） | 零溢出、迭代次数精确 |
| `T3-13` | 复杂 `match`（三态 `Enum`/`Option`/`Result`/标量区间/或模式 `P1 \| P2`/只读 Move `match`/块遮蔽） | 全路径精确匹配 |
| `T3-14` | 一等 `state machine` 完整生命周期（含 `terminal state` 写在 `initial state` 之前的非首项声明序回归 `R2-m01`、初态、`step()` 声明序多守卫、`CancelRejected` 回退、`Denied`/`NoMatchingGuard`/`TerminalState`、`is_terminal()`、匹配 `Order::Error`） | 全部状态与错误枚举完全等价 |
| `T3-15` | 嵌套结构体与聚合结构相等（含动态 `Str` 句柄与常量池相等、含填充字节 `Struct`、含 `Enum` 切变体、含 `RingBuf`） | 100% 语义相等无脏字节污染 |
| `T3-16` | DPS 非别名自赋与重叠复制（`sm = sm.step(ev)`、`s = transform(s)`、`s = s`、`arr[i] = arr[j]` 当 `i == j`） | 零读写冲突与数据损坏 |
| `T3-17` | 冷热 `StateBlock` 与 `StateView<S>` 嵌套读取及派生 `Slice<T>`（覆盖 `stack_mem` 与宿主 `cold_mem` 双区） | 双区 `StateView` + `Slice` 100% 正确 |
| `T3-18` | 宿主 `cold_mem` 零堆分配实锤：挂接冷态块热循环 10,000 次 `StateView` 观测与计算，验证 `dynamic_str_allocs == 0` 且固定容量 `stack_mem`/`reg_stack` 指针地址全程零变更 | 实锤冷路径零堆分配与地址稳定 |
| `T3-19` | `CaptureHost` 注入自定义效应（含 `Clock`/`BrokerIo`/返回动态 `Str`/收发聚合 `HostVal::Bytes` 与 `SliceBytes`） | 全类型效应参数与返值 100% 正确 |
| `T3-20` | 递归函数与超 `max_call_depth` / 超固定 `max_stack_bytes` 触发 `VmTrap::StackOverflow` | 正常递归准确、超限优雅陷阱无 Rust 栈溢出 |
| `T3-21` | `fuel_limit` 配额执法（覆盖 `..`、`..=` 与 `I128` 循环超配额触发 `VmTrap::OutOfFuel`，放宽后跑通） | 全类循环沙盒熔断有效 |
| `T3-22` | `> 256` 寄存器大函数回退路径（300 个活跃标量局部变量的合法函数） | 通用 `&mut [u64]` 路径与快速路径结果 0 偏差 |
| `T3-23` | `Never` 发散控制流（全路径发散函数配 `ensures`、臂内 `return`/`break`/`continue` 与死代码剔除） | MIR/Verifier 均过（不误报 `E_JBC_UNINIT_HANDLE`）且运行正确 |
| `T3-24` | 精化无通配 `match` 兜底验证 | 正常精化值命中、异常值安全触发 `RefinementViolation` |
| `T3-25` | **`Slice`/`OptSlice`/`Bool` 等值比较（闭环 `M-01.1`）**：异偏移同内容 `Slice<I64>` 与 `Slice<Struct>` 判 `==` 为 `true`、异长/异元素判 `false`、`OptSlice` `None/Some` 交叉比对、`Bool` `==`/`!=` | 全分支精确匹配 Rust 后端 |
| `T3-26` | **`arr.slice(a, b)?` 触发 `ensures`（闭环 `m-04`）**：返回 `Option<I64>` 函数带 `ensures` 并在内部以 `arr.slice(a, b)?` 越界早返回 `Option::None` | 早返回准确经过 `ensures` 校验 |
| `T3-27` | **`Array<Unit, N>` 与非 8 字节对齐 `FixedStr<7>` 尾填充相等（闭环 `M-02`/`m-04`）**：`Array<Unit, 4>` 合法索引通过与下标 `4` 越界陷阱；`FixedStr<7>` 在 `Enum` 复用槽后构造同串判 `==` 为 `true` | 零尺寸越界精准拦截、非对齐 `FixedStr` 零脏填充误判 |
| `T3-28` | **`Hotfix` 只读观测冷态内嵌状态机（闭环 `C-03`/`m-04`）**：`hotfix module` 经 `StateView<Desk>` 调用 `view.order.is_terminal()` 并执行只读 `match view.order` 解构 `ValueCopy` 字段 | Verifier 放行且运行结果与 Rust 后端 100% 一致 |
| `T3-29` | **形参名 `result` 遮蔽回归（闭环 `m-04`）**：`fn f(result: I64) -> I64 requires result > 0 ensures result == 100` | `requires` 与函数体读形参 `result`，`ensures` 读返回值 `result` |

### T4：双后端差分对拍神谕（`--backend rust` vs `jian-vm` Tier-0，12 组 · `tests/step2a_differential_parity.rs`）

| 编号 | 对拍目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T4-01` | `examples/hello.jian` | 退出码与 stdout 字节级一致 |
| `T4-02` | `examples/quant_pipeline.jian` | 退出码与 stdout 字节级一致 |
| `T4-03` | `examples/cold_hot_desk/` 三层冷热工作区工程 | 退出码与 stdout 字节级一致 |
| `T4-04` | `examples/futures_order.jian` 完整驱动（`CaptureHost` 模拟 `FakeClock`/`FakeBroker`） | 与 `compiler_e2e.rs` 实跑结果 100% 等价 |
| `T4-05` | `quant_core` 向量组 1–4（零浮点误差、Tick/Lot 对齐、大额 Notional、手续费 bps 与多品种净值） | 4 组退出码 `0` 且输出一致 |
| `T4-06` | `quant_core` 向量组 5–8（交易日历分段、夜盘跨零点、涨跌停板裁剪、RingBuf 滑动均线） | 4 组退出码 `0` 且输出一致 |
| `T4-07` | 多包同名符号工作区（同 `T5-07` 双依赖同名 `Order`/`Flow`/`Tick`/`Audit`） | 两后端退出码与输出 100% 一致 |
| `T4-08` | 全整数位宽混合转换与饱和/欧几里得余数矩阵 | 输出校验和位级一致 |
| `T4-09` | 复杂嵌套 `Struct`/`Enum`/`Option`/`Result`/`RingBuf`/`FixedStr` 综合程序 | 输出校验和位级一致 |
| `T4-10` | 状态机含嵌套 Move 字段（`RingBuf` + 子状态机）转移与回退对拍 | 两后端 100% 一致 |
| `T4-11` | 陷阱语义对拍（除零、整数溢出、定点溢出、数组越界、`requires`/`ensures` 失败） | Rust 后端非零 panic，VM 精准返回对应 `VmTrap` |
| `T4-12` | **确定性伪随机合法程序生成器（100 组）**：覆盖嵌套 `if`/`match`/`for`/checked 算术/定点/结构体/数组/函数调用 | **100 / 100 组返回值与陷阱状态 0 偏差** |

### T5：CLI 子命令、反汇编、双语与安全守卫（9 组 · `tests/step2a_cli_disasm.rs`）

| 编号 | 用例目标 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T5-01` | `jian run examples/hello.jian`（默认 VM）与 `jian run --backend rust examples/hello.jian` | 两者均成功且输出一致 |
| `T5-02` | `jian run examples/cold_hot_desk`（多包工程默认 VM）与 `-p` 指定成员 | 毫秒级完成且输出 `cold_hot_desk v0.2.0 approved` |
| `T5-03` | `jian compile --emit jbc -o out.jbc` → `jian verify out.jbc` → `jian run out.jbc` 全链路 | 全步退出码 `0`，`.jbc` 脱离源码独立运行 |
| `T5-04` | `jian disasm out.jbc` 输出头部、`cold_schema_hash`、`export_abi_hash` 与指令反汇编 | 包含全部预期段且零 panic |
| `T5-05` | `jian verify bad.jbc --format json --lang zh` 与 `--lang en` | 退出码 `1` 并输出规范双语 JSON `E_JBC_*` |
| `T5-06` | `jian run --fuel 500 loop.jian` 超配额（`text` 与 `--format json`、中英文） | **退出码 `101`** 并精准报 `E_VM_OUT_OF_FUEL` 与源码行号 |
| `T5-07` | 既有 `jian compile Jian.toml -o gen.rs` 兼容性回归 + 177 项 `v0.2.0` 全量测试零回归 | 全部绿灯 |
| `T5-08` | `locales/{zh,en}.messages` 100% 键一致 + 全仓 `#![forbid(unsafe_code)]` 与零第三方依赖核验 | 强制断言通过 |
| `T5-09` | **CLI 异常与边界闭环（闭环 `M-06`）**：① `jian compile --emit jbc a.jian` 缺 `-o` 拒输出二进制报 `ui.err_jbc_output_required`（退出 `2`）；② `jian run lib_no_main.jbc` 报 `E_NO_MAIN`；③ `jian run custom_eff_main.jbc` 报 `E_UNSUPPORTED_MAIN_EFFECT`；④ 非法 `--backend foo`/`--fuel abc` 输出双语本地化提示（退出 `2`） | 4 项边界 100% 精确退出码与双语文案 |

### T6：基准擂台校验和一致与 PUC-Lua 5.4 实跑门禁（4 组 · `benchmarks/`）

| 编号 | 验证方式 | 预期结果 / 精确断言 |
| :--- | :--- | :--- |
| `T6-01` | `bench_fixed_settlement.{jian,lua}`（CI 轻量集成测试 + Release `.jbc` vs `.luac` 满载 2M 次） | 三端 stdout `CHECKSUM=...` 位级一致，Release VM 快于 Lua 5.4 |
| `T6-02` | `bench_sm_million_steps.{jian,lua}`（CI 轻量集成测试 + Release `.jbc` vs `.luac` 满载 1M 次） | 三端 stdout `CHECKSUM=...` 位级一致，Release VM 快于 Lua 5.4 |
| `T6-03` | `bench_array_struct_scan.{jian,lua}`（CI 轻量集成测试 + Release `.jbc` vs `.luac` 满载 1,024 × 1,000 次） | 三端 stdout `CHECKSUM=...` 位级一致，Release VM 快于 Lua 5.4 |
| `T6-04` | `bench_cold_start.{jian,lua}` + `run_benchmarks.{ps1,sh}` 生成 Markdown 战报 | `.jbc` 冷启动 Median `< 10ms`，战报含版本/环境/Median/P95/加速比/校验和 |

**校验合计**：`12 + 27 + 29 + 12 + 9 = 89` 组核心单测/集成测试 + `100` 组随机差分程序 + `500` 轮畸形 `.jbc` 突变模糊 + `4` 组真实基准擂台。

---

## 10. 实施顺序与双阶段评审门禁计划

1. **阶段一设计终审（已通过）**：本 Rev.4 规格书已获 **`Gemini Carbon (High)`** 正式签批 **【通过】**，准予立即进入阶段 A → E 实现。
2. **分段实施路线（阶段 A → E）**：
   - **阶段 A**：同步对齐 `src/types.rs` 变体标签宽度与上限 + 实现 `src/layout.rs`（扁平 `repr(C)` 布局引擎、`POD_BITWISE_EQ`、冷态 `Schema Hash`、`export_abi_hash`）+ T1（12 组）；
   - **阶段 B**：实现 `src/jbc.rs`（`.jbc` v0.1 容器、完整元数据、64 位 ISA 编解码与反汇编器）+ `src/jbc_verify.rs`（6 阶段 Fail-Closed Bytecode Verifier + 可达块 $\top$ 必初始化数据流 + 传递 `Hotfix` 防火墙）+ T2（27 组安全攻防 + 500 轮模糊）；
   - **阶段 C**：实现 `src/mir.rs`（单文件与多包 `Jian-MIR` 降级、合成 `SM::step`、统一 `ensures` 尾声、`EffectCall` 精化守卫、满界无溢出循环、窥孔超指令融合）+ `src/vm.rs`（固定不重迁 `VMContext`、入帧全量清零、`[u64; 256]` 快速路径、单态化全后向跳转 Fuel 安全点、`HostHandler`/`HostVal`、冷态 Schema 兼容闸门）+ T3（29 组）；
   - **阶段 D**：接入 `src/lib.rs`、`src/main.rs`、`locales/{zh,en}.messages`、`SKILL.md`、`README.md` + T4（12 组 + 100 组随机差分）与 T5（9 组 CLI 回归）；
   - **阶段 E**：落地 `benchmarks/` 4 题与自动化脚本，在本地获取/编译官方 **PUC-Lua 5.4** 与 `luac` 真刀真枪对拍（若任一核心题未压过即剖析优化直至全面反超）→ 全量 `cargo test` + `cargo clippy --all-targets -- -D warnings` 绿灯 → 提交 **`Gemini Carbon (High)`** 阶段二代码与测试对抗复审至 **【通过】** → 核验核心模块行覆盖率 ≥ 85% / 全仓 ≥ 80% → 原子提交。
