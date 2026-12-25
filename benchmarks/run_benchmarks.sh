#!/usr/bin/env bash
# Jian-VM (Tier-0) vs 官方 PUC-Lua 5.4.7 (-O2) 同口径性能擂台（Linux / macOS）
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/.." && pwd)"
OUT_DIR="$BENCH_DIR/.out"
TOOLS_BIN="$BENCH_DIR/.tools/bin"
RUNS="${RUNS:-7}"
COLD_RUNS="${COLD_RUNS:-20}"
STRICT_GATE=0
if [[ "${1:-}" == "--strict-gate" ]]; then
  STRICT_GATE=1
fi

mkdir -p "$OUT_DIR"

echo "[bench] 1/4 构建 Release 版 jian ..."
(cd "$REPO_ROOT" && cargo build --release)
JIAN_BIN="$REPO_ROOT/target/release/jian"

LUA_BIN="$TOOLS_BIN/lua54"
LUAC_BIN="$TOOLS_BIN/luac54"
if [[ ! -x "$LUA_BIN" || ! -x "$LUAC_BIN" ]]; then
  echo "[bench] 2/4 自动拉取并编译官方 PUC-Lua 5.4 ..."
  bash "$BENCH_DIR/fetch_lua54.sh"
fi

echo "[bench] 3/4 预编译 .jbc / .luac / rustc -O 产物并执行强制 Verifier 校验 ..."
for name in bench_fixed_settlement bench_sm_million_steps bench_array_struct_scan bench_cold_start; do
  "$JIAN_BIN" compile --emit jbc "$BENCH_DIR/$name.jian" -o "$OUT_DIR/$name.jbc"
  "$JIAN_BIN" verify "$OUT_DIR/$name.jbc" >/dev/null
  "$LUAC_BIN" -o "$OUT_DIR/$name.luac" "$BENCH_DIR/$name.lua"
  "$JIAN_BIN" compile --emit rust "$BENCH_DIR/$name.jian" -o "$OUT_DIR/$name.rs"
  cat >> "$OUT_DIR/$name.rs" <<'RS'

struct __JianStdConsole;
impl Console for __JianStdConsole {
    fn println(&self, msg: std::string::String) -> i64 {
        println!("{msg}");
        0
    }
    fn print(&self, msg: std::string::String) -> i64 {
        print!("{msg}");
        0
    }
}
fn main() {
    let code = jian_main(&__JianStdConsole);
    std::process::exit(code as i32);
}
RS
  rustc -O "$OUT_DIR/$name.rs" -o "$OUT_DIR/${name}_rs"
done

python3 - "$REPO_ROOT" "$BENCH_DIR" "$OUT_DIR" "$JIAN_BIN" "$LUA_BIN" "$RUNS" "$COLD_RUNS" "$STRICT_GATE" <<'PY'
import math, os, platform, re, resource, subprocess, sys, time

repo_root, bench_dir, out_dir, jian_bin, lua_bin = sys.argv[1:6]
runs = int(sys.argv[6])
cold_runs = int(sys.argv[7])
strict_gate = sys.argv[8] == "1"

def run_timed(cmd):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    m = re.search(r"CHECKSUM=(\d+)", p.stdout)
    if not m:
        raise RuntimeError(f"missing CHECKSUM in output of {cmd}: {p.stdout!r}")
    return dt_ms, m.group(1)

def stats(arr):
    s = sorted(arr)
    n = len(s)
    mid = (n - 1) // 2
    med = s[mid] if n % 2 == 1 else (s[mid] + s[mid + 1]) / 2.0
    p95 = s[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    return med, p95

def measure_rss_kb(cmd):
    if platform.system() == "Darwin":
        p = subprocess.run(["/usr/bin/time", "-l", *cmd], cwd=repo_root, capture_output=True, text=True, check=True)
        m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
        return int(m.group(1)) // 1024 if m else -1
    if os.path.exists("/usr/bin/time"):
        p = subprocess.run(["/usr/bin/time", "-f", "%M", *cmd], cwd=repo_root, capture_output=True, text=True, check=True)
        lines = [ln.strip() for ln in p.stderr.splitlines() if ln.strip().isdigit()]
        return int(lines[-1]) if lines else -1
    return -1

lua_ver = subprocess.run([lua_bin, "-v"], capture_output=True, text=True).stdout.strip()
rustc_ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()

cases = [
    ("B1", "bench_fixed_settlement", "64 位定点密集结算 (2M)"),
    ("B2", "bench_sm_million_steps", "5 态 6 事件状态机 .step() (1M)"),
    ("B3", "bench_array_struct_scan", "冷态扁平结构体/数组扫描 (1024x1000)"),
]

gate_ok = True
lines = [
    "## Jian-VM (Tier-0) vs 官方 PUC-Lua 5.4.7 性能对拍战报",
    "",
    f"- **系统**: {platform.platform()}",
    f"- **Rust 工具链**: {rustc_ver}",
    f"- **官方 Lua 基线**: {lua_ver}",
    "",
    "| 编号 | 场景 | Jian-VM `.jbc` Median / P95 (ms) | PUC-Lua 5.4 `.luac` Median / P95 (ms) | 加速比 | `rustc -O` Median (ms) | 三端 `CHECKSUM` |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
]

for cid, name, title in cases:
    j_cmd = [jian_bin, "run", os.path.join(out_dir, f"{name}.jbc")]
    l_cmd = [lua_bin, os.path.join(out_dir, f"{name}.luac")]
    r_cmd = [os.path.join(out_dir, f"{name}_rs")]
    _, ck_j = run_timed(j_cmd)
    _, ck_l = run_timed(l_cmd)
    _, ck_r = run_timed(r_cmd)
    if not (ck_j == ck_l == ck_r):
        raise SystemExit(f"[{cid}] checksum mismatch: jian={ck_j}, lua={ck_l}, rust={ck_r}")
    js, ls, rs = [], [], []
    for _ in range(runs):
        dt, c = run_timed(j_cmd); assert c == ck_j; js.append(dt)
        dt, c = run_timed(l_cmd); assert c == ck_l; ls.append(dt)
        dt, c = run_timed(r_cmd); assert c == ck_r; rs.append(dt)
    jm, jp = stats(js); lm, lp = stats(ls); rm, _ = stats(rs)
    sp = lm / jm
    if sp <= 1.0:
        gate_ok = False
    lines.append(f"| **{cid}** | {title} | {jm:.2f} / {jp:.2f} | {lm:.2f} / {lp:.2f} | **{sp:.2f}x** | {rm:.2f} | `{ck_j}` |")

cold_targets = [
    ("jian-vm (.jbc)", [jian_bin, "run", os.path.join(out_dir, "bench_cold_start.jbc")]),
    ("lua54 (.luac)", [lua_bin, os.path.join(out_dir, "bench_cold_start.luac")]),
    ("jian-vm (.jian)", [jian_bin, "run", os.path.join(bench_dir, "bench_cold_start.jian")]),
    ("lua54 (.lua)", [lua_bin, os.path.join(bench_dir, "bench_cold_start.lua")]),
]
lines += ["", "| 目标 | Median (ms) | P95 (ms) | 校验和 |", "| :--- | ---: | ---: | :--- |"]
for label, cmd in cold_targets:
    arr = []
    for _ in range(cold_runs):
        dt, ck = run_timed(cmd)
        assert ck == "42"
        arr.append(dt)
    med, p95 = stats(arr)
    if label == "jian-vm (.jbc)" and med >= 10.0:
        gate_ok = False
    lines.append(f"| {label} | {med:.2f} | {p95:.2f} | `42` |")

b3_j_rss = measure_rss_kb([jian_bin, "run", os.path.join(out_dir, "bench_array_struct_scan.jbc")])
b3_l_rss = measure_rss_kb([lua_bin, os.path.join(out_dir, "bench_array_struct_scan.luac")])
lines += ["", f"- **B3 Max RSS (jian-vm .jbc)**: {b3_j_rss} KB", f"- **B3 Max RSS (lua54 .luac)**: {b3_l_rss} KB"]

report = "\n".join(lines) + "\n"
print(report)
with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
    f.write(report)
if strict_gate and not gate_ok:
    raise SystemExit("Strict gate failed: Jian-VM must beat PUC-Lua 5.4 on B1-B3 and B4 .jbc < 10ms")
PY
