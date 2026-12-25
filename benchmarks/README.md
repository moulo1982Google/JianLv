# Jian-VM (Tier-0) vs 官方 PUC-Lua 5.4.7 性能对拍擂台

本目录存放 **Jian (简律) Step 2A (`v0.3.0` Phase 1)** 纯 Rust 零依赖 Tier-0 寄存器虚拟机（`jian-vm`，`#![forbid(unsafe_code)]`，关闭 JIT，启动前强制运行 6 阶段 Bytecode Verifier）与**官方 PUC-Lua 5.4.7（`-O2` 源码编译，`luac` 预编译 `.luac`）**及原生 `rustc -O` 的同口径性能对拍套件。

---

## 一、公平性与可复现规则

1. **预编译字节码同口径对比（`.jbc` vs `.luac`）**：
   - B1–B3 统一测量预编译字节码执行耗时：`jian run <bench>.jbc` vs `lua54 <bench>.luac`（由官方 `luac54 -o` 预编译，消除 Lua 源码解析差异）；
   - B4 同时对比预编译（`.jbc` vs `.luac`）与源码直跑（`.jian` vs `.lua`）的 20 轮冷进程启动延迟，并采集运行 B3 时的进程峰值工作集 / Max RSS。
2. **完整 64 位校验和强断言**：
   - 每道题均向 `stdout` 输出 `CHECKSUM=<decimal>`，`run_benchmarks` 在每轮采样后强制断言 `jian-vm`、`PUC-Lua 5.4.7`、`rustc -O` 三端输出**逐字符 100% 一致**，差 1 位立即判败。
3. **无人工残障**：
   - Lua 5.4.7 侧采用官方原生 64 位整型（`//`、`%`）与局部变量缓存等最地道高性能写法，中间值与累加器严格非负且无 64 位溢出，消除负数整除语义差异。
4. **工具链隔离**：
   - 官方 Lua 5.4.7 源码与编译产物落盘于 `benchmarks/.tools/`，基准中间产物落盘于 `benchmarks/.out/`，均已加入 `.gitignore`，不向仓库提交二进制。

---

## 二、一键复现命令

### Windows (PowerShell 5.1+，需已安装 MSVC / gcc / clang)

```powershell
# 自动拉取编译官方 PUC-Lua 5.4.7 (-O2)、编译 Release 版 jian、验证三端 CHECKSUM 并执行严格门槛
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/run_benchmarks.ps1 -StrictGate
```

### Linux / macOS (Bash + `cc` + `python3`)

```bash
bash benchmarks/run_benchmarks.sh --strict-gate
```

### CI 轻量正确性回归（不依赖外部 `lua54`）

```powershell
cargo test --test step2a_benchmarks_parity
```

---

## 三、实测战报（2026-12-25）

- **操作系统**: Microsoft Windows 10 Pro
- **CPU**: AMD Ryzen 9 7950X 16-Core Processor
- **Rust 工具链**: `rustc 1.97.1 (8bab26f4f 2026-07-14)` (`cargo build --release`，产物 `jian.exe` `1.86 MiB` / `1.95 MB`)
- **官方 Lua 基线**: `Lua 5.4.7  Copyright (C) 1994-2024 Lua.org, PUC-Rio`（MSVC `/O2` 编译，`luac54` 预编译 `.luac`）
- **采样规则**: B1–B3 为 1 轮预热 + 7 轮实测；B4 为 20 轮冷进程启动

### B1–B3 核心负载（预编译 `.jbc` vs `.luac`，含完整进程启动与强制 Verifier 校验）

| 编号 | 场景 | Jian-VM `.jbc` Median / P95 (ms) | PUC-Lua 5.4 `.luac` Median / P95 (ms) | 端到端加速比 (`Lua54 / Jian-VM`) | 扣冷启纯计算加速比 | `rustc -O` 参照 Median (ms) | 三端一致 `CHECKSUM` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **B1** | 64 位定点密集结算 (2M) | **107.03** / 113.59 | 133.41 / 161.05 | **1.25x** | ~1.32x | 16.87 | `63418149` |
| **B2** | 5 态 6 事件状态机 `.step()` (1M) | **117.17** / 120.12 | 195.95 / 204.08 | **1.67x** | ~1.78x | 46.54 | `69041171` |
| **B3** | 冷态扁平结构体/数组扫描 (1024×1000) | **25.20** / 25.90 | 27.54 / 32.12 | **1.09x** | ~1.46x | 6.15 | `178788823` |

### B4 冷启动延迟（20 轮）与 B3 峰值内存（Peak Working Set）

| 目标 | Median (ms) | P95 (ms) | 校验和 |
| :--- | ---: | ---: | :--- |
| `jian-vm (.jbc)` | **9.61** | 10.47 | `42` |
| `lua54 (.luac)` | 4.82 | 5.74 | `42` |
| `jian-vm (.jian)` | **9.99** | 10.49 | `42` |
| `lua54 (.lua)` | 4.76 | 6.02 | `42` |

- **B3 Peak Working Set (`jian-vm .jbc`)**: **3,788 KB**（约 3.70 MiB，低于官方 Lua 5.4，零 GC 停顿）
- **B3 Peak Working Set (`lua54 .luac`)**: **3,888 KB**
- **Step 2A 硬门禁核验**: B1/B2/B3 端到端与纯计算均全面快于官方 PUC-Lua 5.4.7（`1.25x` / `1.67x` / `1.09x`），B4 `.jbc` 冷启动 Median `9.61ms < 10ms`，三端 `CHECKSUM` 100% 精确一致。
