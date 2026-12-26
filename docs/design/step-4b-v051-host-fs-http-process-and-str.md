# Step 4B（`v0.5.1`）设计与测试用例规格书（Rev.2）：`std::host::Fs`、`Http`/`Process` 实用扩展、`Str` 只读原语与常驻异步内存回收

> **定位**：由第一波真实自举狗粮（纯 Jian 重写 `MapCreator` 单文件桌面工具）直接倒逼产出的通用语言与宿主基建小版本，不引入任何业务专用接口。
> **目标版本**：`v0.5.1`（承接 `v0.5.0` 基线 `2d4c460`）
> **修订说明（Rev.2）**：完整闭环 Stage-1 独立对抗审卷全部 `Critical-01..03`、`Major-01..04` 与 `Minor-01..03` 发现。
> **核心铁律**：沿用四 Crate 隔离（`jian-vm`/`jian-core`/根 `jian` 严格 `#![forbid(unsafe_code)]` 且零外部第三方依赖）、冷热隔离防火墙（`Fs` / `Process` 严禁进入 `hotfix module`）、零裸浮点、诊断全走 `locales/{zh,en}.messages`、`Tier-0`/`Tier-1`/`AOT`/`--emit rust` 字节级语义一致。

---

## 一、背景与动机（Dogfood 需求抽象）

在用 Jian `v0.5.0` 编写首个真实本地桌面/Web 工具（单文件 `.exe` 内嵌前端 SPA + 本地 HTTP API/静态瓦片服务 + 本地工程读写与导出校验 + `.jhf` 热更）时，暴露出 5 项所有 Web / 桌面 / CLI 工具均会遇到的通用基础缺口：

1. **`std::host` 尚无文件系统效应 `Fs`**：无法完成读文本、原子写盘、列目录、查元数据/SHA-256、读文件头或流式回传静态二进制文件；
2. **`std::host::Http` 仅支持 `text/plain` 文本响应**：无法指定 HTML/CSS/JS/JSON 的 `Content-Type`，也无法向浏览器回传 `.jpg`/`.png` 二进制资产，且 1 MiB 请求体/单串上限偏紧；
3. **`std::host::Process.spawn` 同步阻塞**：无法非阻塞拉起桌面浏览器 `--app=` 独立窗口或后台子进程；
4. **`Str` 缺少基础只读操作**：无法进行 `.len()`、前缀/后缀判定与剥离、子串查找、UTF-8 安全切片、单字节访问与替换；
5. **常驻 `async fn main` 内存回收**：不仅默认 `HotHeapMode::CallArena` 仅在顶层返回时重置，且 `VmCore::strings` 动态字符串池仅在 `in_flight_coros == 0` 时截断，常驻事件循环（`in_flight_coros >= 1` 恒成立）若无协程挂起期动态串压缩，数轮大请求后即必然触发 `string arena limit exceeded`。

---

## 二、核心设计规格

### 2.1 `Str` 12 个内置只读方法与 `.jbc` v0.5 `Opcode::StrOp (0xAF)`

#### 1. 语法与类型检查（`crates/jian-core/src/checker.rs`）
在 `Ty::Str` 上提供 12 个固有只读方法（`ValueCopy` 接收者、零新关键字、零语法糖、**允许在 `const fn` / `requires` / `ensures` / `when` / `state` / `normal` / `hotfix` 全层调用**）：

| 方法签名 | 语义与边界约束 | 确定性燃料 `work_bytes` |
| :--- | :--- | :--- |
| `s.len() -> U64` | 返回 UTF-8 字节长度 | `0`（仅扣基础 1 步） |
| `s.is_empty() -> Bool` | `s.len() == 0_u64` | `0` |
| `s.starts_with(prefix: Str) -> Bool` | 按 UTF-8 字节判断前缀 | `s.len().min(prefix.len())` |
| `s.ends_with(suffix: Str) -> Bool` | 按 UTF-8 字节判断后缀 | `s.len().min(suffix.len())` |
| `s.contains(needle: Str) -> Bool` | 按 UTF-8 字节判断包含（空 `needle` 返回 `true`） | `s.len().saturating_add(needle.len())` |
| `s.strip_prefix(prefix: Str) -> Option<Str>` | 匹配返回 `Option::Some(rest)`（`prefix.is_empty()` 直接复用句柄 `a`；`rest.is_empty()` 复用 `0`），否则 `Option::None` | `s.len().min(prefix.len()) + 命中时 rest.len()` |
| `s.strip_suffix(suffix: Str) -> Option<Str>` | 匹配返回 `Option::Some(rest)`（`suffix.is_empty()` 复用句柄 `a`；`rest.is_empty()` 复用 `0`），否则 `Option::None` | `s.len().min(suffix.len()) + 命中时 rest.len()` |
| `s.trim() -> Str` | 去除首尾 Unicode 空白（对齐 Rust `str::trim()`）；若首尾无空白直接复用原句柄 `a`，结果为空复用 `0` | `s.len() + 新分配时 out.len()` |
| `s.index_of(needle: Str) -> Option<U64>` | 返回 `needle` 首次出现的字节下标（**`index_of("")` 确定性返回 `Option::Some(0_u64)`**）；未找到返回 `Option::None` | `s.len().saturating_add(needle.len())` |
| `s.byte_at(idx: U64) -> Option<U8>` | 使用 `usize::try_from(idx)`（严禁 `as usize` 截断）取第 `idx` 字节；越界或转换失败返回 `Option::None` | `0` |
| `s.slice_bytes(start: U64, end: U64) -> Option<Str>` | 使用 `usize::try_from` 转换 `start`/`end`；仅当 `start <= end <= len` 且 `is_char_boundary(start)` 与 `is_char_boundary(end)` 均成立时返回 `Option::Some(sub)`（`(0, len)` 复用原句柄 `a`，空区间复用 `0`），否则 `Option::None` | `命中时 (end - start)` |
| `s.replace(from: Str, to: Str) -> Str` | 替换全部非重叠匹配；**`from.is_empty()` 或零匹配时直接复用原句柄 `a` 不分配**；采用手动 `find` 分段拼装，每段写入前检查 `out.len().checked_add(seg) <= MAX_SINGLE_STR_BYTES`，超限立即中止并报 `VmTrap::HostError`（杜绝放大 OOM） | `s.len().saturating_add(out_written_bytes)` |

- 诊断约束：所有参数个数不符发 `E_ARG_COUNT`，实参类型不符发 `E_TYPE_MISMATCH`，未知方法发 `E_UNKNOWN_METHOD`（全部复用现有双语目录键）。

#### 2. `.jbc` v0.5 字节码编码与 Verifier / MIR / JIT 精确槽位契约
- `JBC_FORMAT_MINOR` 由 `4` 升级为 **`5`**；解码器与 Verifier 保持完全向后兼容 `format_minor` `1..=5`。
- `crates/jian-core/src/cache.rs` 缓存域升至 `jian-cache-v0.5.1-jbc0.5*`。
- `crates/jian-vm/src/jbc.rs::disasm_module` 为 `0xAF (Opcode::StrOp)` 输出 `; <StrOpKind> dst=r.. a=r.. b=r..` 可读注释。
- 新增唯一操作码 **`Opcode::StrOp = 0xAF`**，采用 `enc_rrr(Opcode::StrOp, sub, dst, a, b)` 编码，`StrOpKind` 12 子码精确读写与句柄流表：

| `sub` | `StrOpKind` | `dst` 角色与类型 | `a` | `b`（及 `b+1`） | Verifier `read_handles` | Verifier `def_handles` | MIR `inst_reg_rw` (`reads` / `writes` / `window`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `Len` | 写 `RegTy::U64` | `Str` | `0` | `[a]` | `[]` | `reads:[a]`, `writes:[dst]`, `None` |
| `1` | `IsEmpty` | 写 `RegTy::Bool` | `Str` | `0` | `[a]` | `[]` | `reads:[a]`, `writes:[dst]`, `None` |
| `2` | `StartsWith` | 写 `RegTy::Bool` | `Str` | `Str` | `[a, b]` | `[]` | `reads:[a, b]`, `writes:[dst]`, `None` |
| `3` | `EndsWith` | 写 `RegTy::Bool` | `Str` | `Str` | `[a, b]` | `[]` | `reads:[a, b]`, `writes:[dst]`, `None` |
| `4` | `Contains` | 写 `RegTy::Bool` | `Str` | `Str` | `[a, b]` | `[]` | `reads:[a, b]`, `writes:[dst]`, `None` |
| `5` | `StripPrefix` | **读** `MutPtr(Option<Str>)` | `Str` | `Str` | **`[dst, a, b]`** | **`[]`** | `reads:[dst, a, b]`, `writes:[]`, `None` |
| `6` | `StripSuffix` | **读** `MutPtr(Option<Str>)` | `Str` | `Str` | **`[dst, a, b]`** | **`[]`** | `reads:[dst, a, b]`, `writes:[]`, `None` |
| `7` | `Trim` | 写 `RegTy::Str` | `Str` | `0` | `[a]` | `[dst]` | `reads:[a]`, `writes:[dst]`, `None` |
| `8` | `IndexOf` | **读** `MutPtr(Option<U64>)` | `Str` | `Str` | **`[dst, a, b]`** | **`[]`** | `reads:[dst, a, b]`, `writes:[]`, `None` |
| `9` | `ByteAt` | **读** `MutPtr(Option<U8>)` | `Str` | `U64` | **`[dst, a]`** | **`[]`** | `reads:[dst, a, b]`, `writes:[]`, `None` |
| `10` | `SliceBytes` | **读** `MutPtr(Option<Str>)` | `Str` | `b:U64, b+1:U64` | **`[dst, a]`** | **`[]`** | `reads:[dst, a, b, b+1]`, `writes:[]`, **`Some((b, 2))`** |
| `11` | `Replace` | 写 `RegTy::Str` | `Str` | `b:Str, b+1:Str` | **`[a, b, b+1]`** | `[dst]` | `reads:[a, b, b+1]`, `writes:[dst]`, **`Some((b, 2))`** |

- **闭环 Critical-03 严格校验细则**：
  1. **Verifier P4**：`format_minor < 5` 出现 `Opcode::StrOp` → `E_JBC_INVALID_OPCODE`；非法 `sub` 或 `Len`/`IsEmpty`/`Trim` 的 `b != 0` → `E_JBC_INVALID_OPCODE`；`SliceBytes`/`Replace` 同时校验 `b.checked_add(1)` 无溢出且 `(b + 1) as usize < f.reg_types.len()`（否则报 `E_JBC_REG_OOB`）；`sub in {5,6,8,9,10}` 强校 `dst` 为 `RegTy::MutPtr(opt_lid)`（`ConstPtr` 报 `E_JBC_WRITE_THROUGH_READONLY`，内部 `some_layout` 须精确匹配 `Str`/`U64`/`U8`）且 **`dst` 仅入 `read_handles` 绝不入 `def_handles`**（保障 P5A 初始化与 P5B 跨 `Await*` 指针活性拦截）；`Replace` 须将 `a`、`b`、`b+1` 三者全入 `read_handles`；
  2. **MIR 优化器（`crates/jian-core/src/mir.rs`）**：
     - `inst_reg_rw` 严格按上表登记 `reads` / `writes` / `window`；
     - `rewrite_ins_regs` 对 `sub in {5,6,8,9,10}` 的 `dst` 使用 `mr(dst)`（读槽），对 `sub in {0,1,2,3,4,7,11}` 使用 `mw(dst)`（写槽）；对 `SliceBytes`/`Replace` 的 `b` 严格采用 `let nb = if rewrite_writes { mr(b) } else { b };`（禁止拷贝传播拆散 `[b, b+1]` 连续窗）；
     - `try_rewrite_dst` 仅放行 `sub in {0,1,2,3,4,7,11}`，严禁改写 `MutPtr` 读槽 `dst`；
  3. **Tier-1 `mark_inst_read_regs`（`crates/jian-jit/src/lower.rs`）**：对 `sub in {5,6,8,9,10}` 调 `mark(dst as usize)`，对所有子码调 `mark(a as usize)`，对 `sub not in {0,1,7}` 调 `mark(b as usize)`，对 `sub in {10,11}` 调 `mark(b as usize + 1)`。

#### 3. 燃料计费、嵌套 JIT 陷阱回溯与统一执行桥（闭环 Critical-02）
- **统一复用现有 18 槽 `JitRtTable::derive_or_str_op`**：`JitRtTable` 尺寸与 `JIAN_AOT_ABI_VERSION = 3` **零破坏**；`args = [dst_or_0, a_val, b_val, b_next_or_0]`，`lid` 在 `sub in {5,6,8,9,10}` 传入 `opt_lid` 否则 `0`。
- **燃料块前同步**：
  1. Tier-0 三处执行循环（`vm.rs:3527`、`vm.rs:4878`、`vm_coro.rs:1135`）先行刷入燃料的操作码区间由 `(0xB0..=0xBB)` 扩至 **`(0xAF..=0xBB)`**；
  2. Tier-1 `lower.rs` 在 `Opcode::StrOp` 调用 `derive_or_str_op` 前同步执行 `add_since` + `emit_charge_fuel_inline(pc)` + `last_accounted_pc = pc + 1`；
  3. `jit_derive_or_str_op` 中 `StrOp` 内部若 `self.config.fuel_limit.is_some()` 且 `extra = (work_bytes / 64) as u64 > 0`，立即按 `fuel_remaining < extra` 触发 `VmTrap::OutOfFuel` 或扣减 `fuel_remaining -= extra`（并在执行 `Replace` 分段拼装时实时计入 `work_bytes`）。
- **修复 Tier-1 `OutOfFuel` 与嵌套 JIT `HostError` 栈帧定位**：
  1. `crates/jian-jit/src/rt_helpers.rs::jit_rt_derive_or_str_op` 捕获 `Err(VmTrap::OutOfFuel)` 时补写 `(*ctx).trap_aux1 = (*ctx).fuel_limit`（与 `jit_rt_hot_heap_op` 对齐）；
  2. 在 `JitBridgeState` 中新增 `pub pending_host_error_msg: Option<String>`：`jit_rt_derive_or_str_op` / `jit_rt_hot_heap_op` 等 C 辅助遇到 `VmTrap::HostError(msg)` 时仅暂存 `bridge.pending_host_error_msg = Some(msg)` 并返回 `TRAP_HOST_ERROR`（不再在辅助函数内提前读可能过期的 `(*ctx).trap_fn_id` 物化 `pending_trap`），交由生成代码的 `leaf_trap_blk` 写入当前精确 `(ctx.trap_fn_id, ctx.trap_pc)` 后，在 `materialize_ctx_leaf_trap`（以及 `jit_rt_append_trap_frame` 首帧物化）统一取走 `pending_host_error_msg` 物化精确最内层栈帧，彻底消除嵌套 JIT->JIT 直接调用时 `HostError` 帧错位！

#### 4. `codegen.rs`（`--emit rust` 后端）语义精确对齐（闭环 Major-04）
- 在 `crates/jian-core/src/codegen.rs` 中对 `Ty::Str` 的 12 个方法发射内联纯安全 Rust 辅助函数调用（接收者按只读借用 `&(...)` 传递不消费 `String` 变量、参数 `Str` 按 `&(...)` 借用）：
  - `len` → `((s).len() as u64)`、`is_empty` → `(s).is_empty()`、`starts_with` / `ends_with` / `contains` → 借用参数调用；
  - `strip_prefix` / `strip_suffix` → `.map(str::to_string)`、`trim` → `.trim().to_string()`、`index_of` → `.find(&needle).map(|i| i as u64)`；
  - `byte_at` → `usize::try_from(idx).ok().and_then(|i| s.as_bytes().get(i).copied())`；
  - `slice_bytes` → `usize::try_from` + `start <= end && end <= s.len() && s.is_char_boundary(start) && s.is_char_boundary(end)`；
  - `replace` → 内联辅助 `__jian_str_replace(&s, &from, &to)`：显式处理 `from.is_empty()` 返回 `s.to_string()`（与 Rust `str::replace` 区分！）并在分段拼装时强检 `8 MiB` 上限。

---

### 2.2 动态字符串池 Mark-Compact 压缩与全域配额协调（闭环 Critical-01 & Major-02）

1. **四方配额协同升级（消除配额倒挂）**：
   - `crates/jian-vm/src/derive_codec.rs`：`MAX_SINGLE_STR_BYTES = 8 * 1024 * 1024`（8 MiB）、`MAX_JSON_INPUT_BYTES = 8 * 1024 * 1024`（8 MiB）；
   - `src/host.rs`：`MAX_HTTP_BODY_BYTES = 8 * 1024 * 1024`（8 MiB）；
   - `crates/jian-vm/src/vm.rs`：`MAX_DYNAMIC_STR_BYTES = 256 * 1024 * 1024`（256 MiB）、`VmConfig::default().max_hot_heap_bytes = 64 * 1024 * 1024`（64 MiB，惰性按需分配不影响冷启动）；
   - `crates/jian-vm/src/wal.rs`：`MAX_WAL_RECORD_BYTES = 32 * 1024 * 1024`（32 MiB）。
2. **宿主封送全面收口受检驻留**：
   - `crates/jian-vm/src/vm.rs:1950`（`marshal_scalar_arg`）与 `crates/jian-vm/src/vm_marshal.rs:398`（`write_host_val_to_mem`）全部改走 `intern_dynamic_str_checked` / `intern_dynamic_str_checked_parts`，严禁任何路径无配额写入 `VmCore::strings`；同时在写盘/封送前遇单串超 `8 MiB` 或池满返回结构化错误而非 OS OOM。
3. **挂起静默点动态字符串精确 Mark-Compact（彻底根治常驻 `async fn main` 串池泄漏）**：
   - 在 `VmCore` 新增 `compact_dynamic_strings_if_needed(&mut self)`，仅在顶层静默点（`self.call_depth == 0 && self.active_handler.is_none()`）调用（挂接在 `drive_coro` 将 `inst` 放回 `coro_pool` 后、`cancel_coro` 及顶层 `invoke_entry` 结束后）：
     - 若归属当前上下文（匹配 `self.in_hotfix_slot`：`false -> CoroSlotOrigin::Base`，`true -> CoroSlotOrigin::Hotfix { .. }`）的存活协程数 `== 0`：直接 `O(1)` 截断 `strings.truncate(const_string_count); dynamic_str_bytes = 0;`；
     - 否则，若 `self.dynamic_str_bytes >= 4 * 1024 * 1024` 或 `self.strings.len().saturating_sub(self.const_string_count) >= 16_384`：
       1. **标记（Mark）**：遍历所有归属当前上下文的 `coro_pool` 存活协程 `inst`：
          - 每个 `SuspendedFrame` 的 `inst.reg_stack[fr.reg_base + r]`（当 `func.reg_types[r] == RegTy::Str`）；
          - 每个 `SuspendedFrame` 的 `func.frame_slots`（当 `layout.contains_str()`，按 `LayoutKind` 递归精确遍历 `Str`/`Struct`/`Array`/`RingBuf(head..len)`/`Option(tag==1)`/`Result(tag==0|1)`/`Enum(活跃 tag)`/`StateMachine(活跃 tag)`/`StateMachineEvent(活跃 tag)`/`StateMachineError`）；
          - `inst.root_sret`（当 `layout.contains_str()`）；
          - `inst.handler_nodes` 中每个活跃 `HandlerNode` 的 `captures`（当 `effect_handlers[node.handler_id].capture_reg_tys[k] == RegTy::Str`）；
          - 注：所有新帧入栈时 `reg_stack` 与 `stack_mem` 均初始化清零（`0` 属常量空串槽），P5B 保证跨 `Await*` 无指针/切片别名，`HotHeap` 仅存自有 `Box<str>` 不持有 `VmCore::strings` 索引，冷态 `StateBlock` 穿透禁止 `Str`；仅收集 `const_string_count <= h < strings.len()` 的存活动态句柄；
       2. **重映射与压缩（Compact）**：将存活句柄按升序分配连续新索引 `const_string_count..new_len`，构建 `remap: Vec<u64>`（`0` 表示死槽），二次遍历上述完全相同的根集合原地改写旧句柄为新索引；随后原位移动存活 `String` 至 `strings[const_string_count..new_len]`、`strings.truncate(new_len)` 并精确重算 `self.dynamic_str_bytes`。
   - 同步确保 `vm_coro.rs` 新推入协程帧时对 `reg_stack[reg_base..reg_base+num_regs]` 显式清零，保证未初始化 `RegTy::Str` 槽恒为 `0`。

---

### 2.3 新增冷层内置效应 `std::host::Fs`（`forbidden_in_hotfix = true`）

- **注册与三道冷热防火墙**：
  - 规范 `canonical_id`：`KEY_FS = "std::host::Fs"`；
  - 在 `std_host_module_items()` 注册 `("Fs", KEY_FS, SymKind::Effect)`，`ItemMeta::forbidden_in_hotfix = true`；因末段 `"Fs"` 位于 `jian_vm::abi::FORBIDDEN_HOTFIX_EFFECTS`，编译期 (`E_HOTFIX_FORBIDDEN_EFFECT`)、包级 `allow_effects = ["std::host::Fs"]` (`E_PKG_UNDECLARED_EFFECT`) 与 Verifier P3/P4 (`E_JBC_HOTFIX_VIOLATION`) 三重防线自动生效。
  - **正交设计**：将 `respond_http_file` 归于 `Fs` 而非 `Http`，确保 `Http` 保持纯内存响应、`hotfix` 永无法借 `Http` 偷读磁盘文件，且任何磁盘发文件均在 `jian audit` 中显式呈现 `std::host::Fs`。

- **统一安全原则（闭环 Major-01 与 Stage-2 复审）**：
  - **全路径逐段拒绝符号链接 / Junction**：所有 `Fs` 方法均先经 `fs_reject_symlinks_in_path` 逐段检查祖先目录与末端组件（遇 `NotFound` 不提前 `break`，拦截 Windows 下 `ghost/../link_dir` 词法折叠穿透；macOS 仅豁免系统顶层别名 `/tmp`、`/var`、`/etc`）；`exists` 与 `is_dir` 对软链或经软链穿透路径均返回 `false`，`mkdir_all` / `rename` / `remove_file` / `read_text` / `write_text_atomic` / `list_dir` / `file_size` / `mtime_ms` / `sha256` / `read_head_hex` / `respond_http_file` 一律拒绝符号链接与非法目标类型，`list_dir` 跳过符号链接项；受 `#![forbid(unsafe_code)]` 与零外部依赖约束，纯跨平台 `std` 无 `O_NOFOLLOW`，`std::host::Fs` 定位为冷层授信宿主能力而非无 TOCTOU 的多租户不可信沙盒；
  - **硬限流防设备/并发增长 OOM**：凡读文件方法（`read_text`、`sha256`、`read_head_hex`）一律先 `File::open` 后检查 `file.metadata()?.is_file()`，再以 `(&file).take(limit + 1)` 有界读取，若读出超过 `limit` 字节立即返回 `Result::Err`；
  - **流式 SHA-256 复用**：直接复用 `crates/jian-vm/src/sha256.rs` 现有流式 `Sha256`（`new`/`update`/`finalize_hex`），64 KiB 分块读取上限 `64 MiB`。

- **14 个规范方法签名与运行时契约（`src/host.rs`）**：

| 方法签名 | 精确实现与安全边界 |
| :--- | :--- |
| `fn read_text(path: Str) -> Result<Str, Str>;` | 逐段 `fs_reject_symlinks_in_path` + `symlink_metadata` 拒符号链接/目录 → `File::open` + `file.metadata().is_file()` → `take(MAX_SINGLE_STR_BYTES + 1)` 读满检验 `<= 8 MiB` → `String::from_utf8` |
| `fn write_text_atomic(path: Str, contents: Str) -> Result<Unit, Str>;` | 逐段 `fs_reject_symlinks_in_path`；拒 `contents.len() > MAX_SINGLE_STR_BYTES`；目标若已存在则 `symlink_metadata` 拒符号链接/目录；将 `Path::new(path).parent()` 的 `None` 或空路径 `""` **归一化为 `Path::new(".")`**；在父目录用 `OpenOptions::new().write(true).create_new(true)` 创建唯一临时文件 `.jian-tmp-<pid>-<seq>` → `write_all` → `sync_all` → 关闭后直接调用 **`fs::rename(&tmp, &target)`**（Rust 标准库在 Windows 底层使用 `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` 原子替换，**严禁先删目标再重命名**）；任一步失败均 `let _ = fs::remove_file(&tmp);` |
| `fn exists(path: Str) -> Bool;` | `fs_reject_symlinks_in_path(path).is_ok() && fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink())` |
| `fn is_dir(path: Str) -> Bool;` | `fs_reject_symlinks_in_path(path).is_ok() && fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())` |
| `fn mkdir_all(path: Str) -> Result<Unit, Str>;` | `fs_reject_symlinks_in_path(path)` 拒软链父目录穿透后 `fs::create_dir_all(path)` |
| `fn rename(from: Str, to: Str) -> Result<Unit, Str>;` | 源与目标双路 `fs_reject_symlinks_in_path` + `symlink_metadata` 拒软链与覆写目录后 `fs::rename(from, to)` |
| `fn remove_file(path: Str) -> Result<Unit, Str>;` | `fs_reject_symlinks_in_path` + `symlink_metadata` 确认非软链普通文件后 `fs::remove_file(path)` |
| `fn list_dir(path: Str) -> Result<Str, Str>;` | `symlink_metadata` 拒符号链接、确认为目录；读直接子项（跳过符号链接项与非 UTF-8 名称，上限 `65_536` 项），按字节字典序排序；输出严格 RFC 8259 JSON 字符串数组，拼装期间实时校验 `out.len() <= MAX_SINGLE_STR_BYTES`（超限返回 `Result::Err`） |
| `fn file_size(path: Str) -> Result<U64, Str>;` | `symlink_metadata` 拒符号链接/目录，返回 `meta.len()` |
| `fn mtime_ms(path: Str) -> Result<I64, Str>;` | `symlink_metadata` 拒符号链接/目录，返回修改时间相对 `UNIX_EPOCH` 毫秒时间戳（`i64`） |
| `fn sha256(path: Str) -> Result<Str, Str>;` | `symlink_metadata` 拒符号链接/目录 → `File::open` + `file.metadata().is_file()` → 64 KiB 分块流式读取上限 `64 MiB`（超限报 `Err`）→ `Sha256::finalize_hex()` |
| `fn read_head_hex(path: Str, max_bytes: U64) -> Result<Str, Str>;` | `symlink_metadata` 拒符号链接/目录 → `File::open` + `file.metadata().is_file()` → `take(max_bytes.min(65_536))` 读入并编码为小写 hex |
| `fn cwd() -> Result<Str, Str>;` | `std::env::current_dir()` 转 UTF-8 并剥离 Windows `\\?\` 扩展前缀（`\\?\UNC\` → `\\`） |
| `fn respond_http_file(req_id: U64, status: U16, content_type: Str, path: Str) -> Result<Unit, Str>;` | **严格顺序**：① 校 `status in 100..=599`、`!content_type.is_empty()` 且不含 `\r`/`\n`/`\0`；② 校 `self.inflight_reqs.contains_key(&req_id)`（暂不 `remove`）；③ `symlink_metadata` 拒符号链接/目录；④ `File::open` + `file.metadata()` 锁 `expected_len <= 64 MiB` 且 `is_file()`；⑤ 全部通过后再 `inflight_reqs.remove(&req_id)`；⑥ 写出 `HTTP/1.1 <status> <reason>\r\nContent-Type: <content_type>\r\nContent-Length: <expected_len>\r\nConnection: close\r\n\r\n` 后用 `(&file).take(expected_len)` 按 64 KiB 分块流式写出并校验 `written == expected_len`（提前 EOF 则关闭连接并返回 `Result::Err`，绝不帧撕裂或静默截断） |

---

### 2.4 `std::host::Http`、`std::host::Process` 扩展与常驻异步入口默认配置

1. **`std::host::Http` 新增 `respond_with_type`**：
   - `fn respond_with_type(req_id: U64, status: U16, content_type: Str, body: Str) -> Result<Unit, Str>;`
   - 先校验 `status in 100..=599`、`!content_type.is_empty()` 且不含 `\r`/`\n`/`\0`（防 CRLF 响应头注入；**校验失败不消费 `req_id`**）；通过后移除 `inflight_reqs` 并写出 HTTP/1.1 响应。
   - 既有 `Http.respond` 委托给 `respond_with_type(..., "text/plain; charset=utf-8", body)`。
2. **`std::host::Process` 新增 `spawn_detached`（闭环 Minor-01）**：
   - `fn spawn_detached(cmd: Str, arg: Str) -> Result<I64, Str>;`（`forbidden_in_hotfix = true`）
   - 空 `cmd` 或 `.spawn()` OS 失败均返回简律层 `Ok(Result::Err(Str))`（绝不抛宿主 trap）；
   - 重定向 `stdin`/`stdout`/`stderr` 为 `Stdio::null()`；
   - 在 `StdHost` 维护 `detached_children: Vec<std::process::Child>`，每次 `spawn_detached` 前与事件循环空闲期执行 `self.detached_children.retain_mut(|c| matches!(c.try_wait(), Ok(None)))` 非阻塞收割已退出子进程，零 `unsafe` 杜绝 Unix `<defunct>` 僵尸进程。
3. **入口白名单（`is_valid_std_host_effect_desc`）**：精确白名单校验 `KEY_FS` 全 14 方法、`KEY_HTTP.respond_with_type` 与 `KEY_PROCESS.spawn_detached`。
4. **常驻异步入口默认配置唯一收口（闭环 Major-03）**：
   - `Vm::new` 与 `run_vm_with_host_loop(&mut Vm, ...)` **绝不静默篡改已构造的 `Vm` 配置**；
   - 在 `src/host.rs` 提供唯一公开辅助 `pub fn default_cli_vm_config(verified: &VerifiedModule, fuel_limit: Option<u64>) -> VmConfig`：
     - 查入口函数是否带 `fn_flags::IS_ASYNC`：若是，则 `hot_heap_mode = HotHeapMode::IncrementalGc { max_step_us: 200, alloc_trigger_bytes: 256 * 1024 }`；否则保持 `HotHeapMode::CallArena`；`max_hot_heap_bytes` 统一采用默认值 `64 * 1024 * 1024`。
   - `src/main.rs` 全部 4 处运行入口（单文件自包含 `.exe`、热更启动与普通 `jian run`）统一使用 `default_cli_vm_config`。

---

## 三、测试用例设计矩阵（正例、反例、安全防线、WAL 与四后端对拍）

新增集成测试文件 `tests/step4b_v051_host_fs_http_str.rs`：

| 用例编号 | 覆盖目标 | 正例 / 反例与断言点 |
| :--- | :--- | :--- |
| **`T4B-01`** | `Str` 12 方法全语义 + UTF-8 + `const fn`/契约 + Tier-0/Tier-1/AOT/`--emit rust` 四路对拍 + 燃料与嵌套 JIT 栈回溯 | ASCII 与多字节中文（`"简律/新世界/17_03.jpg"`）全 12 方法验证；`index_of("") == Option::Some(0_u64)`、`byte_at(u64::MAX) == Option::None`、`slice_bytes(0, u64::MAX) == Option::None`、`slice_bytes` 切多字节中间返回 `Option::None`、`replace("", "x")` 返回原串不膨胀；`const fn` 与 `requires`/`ensures` 守卫内调用 `Str` 方法；`const` 求值超燃料报 `E_CONST_EVAL_FUEL_EXCEEDED`；`Tier-0` / `Tier-1` / `AOT` / `compile_to_rust` 结果一致；`replace` 恶意放大超 `8 MiB` 触发 `VmTrap::HostError` 且**在嵌套 JIT 子函数内精确断言最内层函数名与行号**；燃料耗尽在 Tier-0/Tier-1 均报 `OutOfFuel` 且 `fuel_limit` 非零一致 |
| **`T4B-02`** | `Str` 前端诊断 & `.jbc` v0.5 Verifier P4/P5A/P5B 负例矩阵 | 前端：`Str` 错参数个数 (`E_ARG_COUNT`)、错类型 (`E_TYPE_MISMATCH`)、未知方法 (`E_UNKNOWN_METHOD`)；Verifier：`format_minor = 4` 拒绝 `StrOp`、`sub = 99`、`Len`/`IsEmpty`/`Trim` `b != 0`、`SliceBytes`/`Replace` `b = 0xFFFF` 与 `b = num_regs - 1` (`E_JBC_REG_OOB`)、`Replace` `b+1` 未初始化 `Str` (`E_JBC_UNINIT_HANDLE`)、`ConstPtr` 只读目标 (`E_JBC_WRITE_THROUGH_READONLY`)、错误 `Option` 布局 (`E_JBC_TYPE_MISMATCH`)、`async fn` 中 `StrOp` `MutPtr` 跨 `Await*` 存活 (`E_JBC_ASYNC_VIOLATION`) |
| **`T4B-03`** | `std::host::Fs` 三重防火墙 + `allow_effects` + 符号链接拒绝 + 全 14 方法闭环 | 反例：`hotfix module` 直接/别名/经 `normal` 跳板/`with` 触碰 `Fs` → `E_HOTFIX_FORBIDDEN_EFFECT`；手造 `.jbc` 热更包携带 `std::host::Fs` → Verifier `E_JBC_HOTFIX_VIOLATION`；多包 `Jian.toml` 未授权或仅写 `allow_effects = ["Fs"]` 报 `E_PKG_UNDECLARED_EFFECT`，写 `["std::host::Fs"]` 方放行；`is_valid_std_host_effect_desc` 错签名拒绝；正例：临时目录内完整跑通全部 13 个文件方法（含裸相对文件名覆盖、特殊字符文件名 JSON 转义、`sha256` 与 `sha256_bytes` 一致、`read_head_hex` 解析真实 PNG IHDR 宽高，以及若平台支持符号链接则验证 `read_text`/`sha256`/`read_head_hex`/`write_text_atomic`/`list_dir` 拒绝或跳过） |
| **`T4B-04`** | `Http.respond_with_type` + `Fs.respond_http_file` + 安全拒止 + 大请求体 + WAL 录制回放 | 回环 TCP 集成测试：`/index.html`（`text/html; charset=utf-8`）、`/api/echo`（`application/json` 含 `2 MiB` 请求体）、`/tile.jpg`（`Fs.respond_http_file` 流式回传含非 UTF-8 字节二进制负载逐字节比对）；安全反例：非法状态码 (`99`/`600`)、空 `content_type`、含 `\r\n` 或 `\0` 的 `content_type`、目录或缺失文件路径均返回 `Result::Err` 且 **`req_id` 未被消费**（路由随即合法回复 400/404）；补充 `> 1 MiB` 请求体 + `Fs` 效应的 `JWAL_V1` 录制与离线确定性回放对拍 |
| **`T4B-05`** | `Process.spawn_detached` 非阻塞 + 常驻 `async fn main` 增量 GC 与动态字符串 Mark-Compact 零泄漏压测 | 反例：`hotfix module` 调用 `Process.spawn_detached` → `E_HOTFIX_FORBIDDEN_EFFECT`；空命令返回 `Result::Err` 不 trap；正例：冷层 `Process.spawn_detached` 非阻塞立即返回 `Ok(pid > 0)`；常驻 `async fn main`（经 `default_cli_vm_config`）在挂起唤醒循环中连续跑 400 轮大块 `StrBuf.as_str()` / `Json.stringify()` / `Str.replace()`（累计产生 `> 80 MiB` 动态 `Str` 与大量托管对象），校验挂起协程跨 `await` 持有的 `Str` 与 `HotHandle` 完好无损，且结束后 `hot_heap_stats().bytes_used` 与 `vm.dynamic_str_bytes()` 均稳定回落、零 `HotHeapOom`、零 `string arena limit exceeded` |

---

## 四、文档、单测与工具链同步清单（闭环 Minor-02）

- 更新 [`SKILL.md`](../../SKILL.md)：补充 `Str` 12 个内置方法、`std::host::Fs`、`Http.respond_with_type`、`Process.spawn_detached` 与 `.jbc` v0.5 说明；
- 更新 [`src/lsp.rs`](../../src/lsp.rs)：补充 `std::host::Fs` / `Http.respond_with_type` / `Process.spawn_detached` 悬停文档与 `Ty::Str` 12 方法补全项；
- 同步 3 处 `"JBC v0.5"` 断言：[`tests/step2a_cli_disasm.rs`](../../tests/step2a_cli_disasm.rs)、[`tests/step2a_jbc_verifier.rs`](../../tests/step2a_jbc_verifier.rs)、[`tests/step4_std_hot_and_gc.rs`](../../tests/step4_std_hot_and_gc.rs)；
- 版本号同步至 `0.5.1`（完成 Stage-2 `Gemini Carbon (High)` 独立代码与测试评审 + 四道双特性门禁后）。
