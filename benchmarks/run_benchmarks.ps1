# Jian-VM (Tier-0) vs 官方 PUC-Lua 5.4.7 (-O2) 同口径性能擂台（Windows PowerShell 5.1+）
param(
    [switch]$StrictGate,
    [int]$Runs = 7,
    [int]$ColdRuns = 20,
    [string]$ReportPath = ""
)

$ErrorActionPreference = "Stop"

$BenchDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $BenchDir
$OutDir = Join-Path $BenchDir ".out"
$ToolsBin = Join-Path $BenchDir ".tools\bin"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# 通过 Win32 GetProcessMemoryInfo 在子进程退出后、关闭句柄前精确读取 PeakWorkingSetSize
if (-not ("JianBenchNative" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class JianBenchNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_MEMORY_COUNTERS {
        public uint cb;
        public uint PageFaultCount;
        public UIntPtr PeakWorkingSetSize;
        public UIntPtr WorkingSetSize;
        public UIntPtr QuotaPeakPagedPoolUsage;
        public UIntPtr QuotaPagedPoolUsage;
        public UIntPtr QuotaPeakNonPagedPoolUsage;
        public UIntPtr QuotaNonPagedPoolUsage;
        public UIntPtr PagefileUsage;
        public UIntPtr PeakPagefileUsage;
    }

    [DllImport("psapi.dll", SetLastError = true)]
    public static extern bool GetProcessMemoryInfo(
        IntPtr hProcess,
        out PROCESS_MEMORY_COUNTERS counters,
        uint cb
    );

    public static long GetPeakWorkingSetKb(IntPtr hProcess) {
        PROCESS_MEMORY_COUNTERS pmc = new PROCESS_MEMORY_COUNTERS();
        uint cb = (uint)Marshal.SizeOf(typeof(PROCESS_MEMORY_COUNTERS));
        pmc.cb = cb;
        if (GetProcessMemoryInfo(hProcess, out pmc, cb)) {
            return (long)(pmc.PeakWorkingSetSize.ToUInt64() / 1024UL);
        }
        return -1;
    }
}
"@
}

function Invoke-TimedProcess {
    param(
        [string]$FilePath,
        [string]$Arguments
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = $Arguments
    $psi.WorkingDirectory = $RepoRoot
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $false

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    [void]$proc.Start()
    $stdout = $proc.StandardOutput.ReadToEnd()
    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()
    $sw.Stop()

    $peakKb = [JianBenchNative]::GetPeakWorkingSetKb($proc.Handle)
    $exitCode = $proc.ExitCode
    $proc.Dispose()

    if ($exitCode -ne 0) {
        throw "命令执行失败（exit=$exitCode）: $FilePath $Arguments`nSTDOUT:`n$stdout`nSTDERR:`n$stderr"
    }
    return [PSCustomObject]@{
        ElapsedMs = $sw.Elapsed.TotalMilliseconds
        Stdout    = $stdout
        Stderr    = $stderr
        PeakKb    = $peakKb
    }
}

function Extract-Checksum {
    param([string]$Text, [string]$Label)
    if ($Text -match "CHECKSUM=(\d+)") {
        return $Matches[1]
    }
    throw "未在 $Label 输出中找到 CHECKSUM=<digits>，实际输出：`n$Text"
}

function Get-Stats {
    param([double[]]$Samples)
    $sorted = $Samples | Sort-Object
    $n = $sorted.Count
    if ($n -eq 0) { throw "空采样数组" }
    $mid = [int][Math]::Floor(($n - 1) / 2)
    $median = if (($n % 2) -eq 1) { [double]$sorted[$mid] } else { ([double]$sorted[$mid] + [double]$sorted[$mid + 1]) / 2.0 }
    $p95Idx = [int][Math]::Ceiling(0.95 * $n) - 1
    if ($p95Idx -lt 0) { $p95Idx = 0 }
    if ($p95Idx -ge $n) { $p95Idx = $n - 1 }
    $p95 = [double]$sorted[$p95Idx]
    return [PSCustomObject]@{
        Median = $median
        P95    = $p95
        Min    = [double]$sorted[0]
        Max    = [double]$sorted[$n - 1]
    }
}

# 1. 构建 Release 版 jian（若 target\release\jian.exe 被 IDE LSP 占用，自动使用隔离 target-dir）
Write-Host "[bench] 1/4 构建 Release 版 jian ..."
$DefaultJianExe = Join-Path $RepoRoot "target\release\jian.exe"
$DefaultLocked = $false
if (Test-Path $DefaultJianExe) {
    $normDefault = [System.IO.Path]::GetFullPath($DefaultJianExe).ToLowerInvariant()
    $running = Get-Process -Name "jian" -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -and ([System.IO.Path]::GetFullPath($_.Path).ToLowerInvariant() -eq $normDefault) } catch { $false }
    }
    if ($running) { $DefaultLocked = $true }
}
Push-Location $RepoRoot
try {
    if ($DefaultLocked) {
        $BenchTargetDir = Join-Path $OutDir "cargo_target"
        Write-Host "[bench] 检测到 $DefaultJianExe 正在运行（如 IDE LSP），改用隔离目录 $BenchTargetDir 构建"
        & cargo build --release --target-dir $BenchTargetDir
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release 失败" }
        $JianExe = Join-Path $BenchTargetDir "release\jian.exe"
    } else {
        & cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release 失败" }
        $JianExe = $DefaultJianExe
    }
} finally {
    Pop-Location
}
if (-not (Test-Path $JianExe)) { throw "未找到 $JianExe" }

# 2. 定位或自动拉取编译官方 PUC-Lua 5.4
$LuaExe = Join-Path $ToolsBin "lua54.exe"
$LuacExe = Join-Path $ToolsBin "luac54.exe"
if ((-not (Test-Path $LuaExe)) -or (-not (Test-Path $LuacExe))) {
    Write-Host "[bench] 2/4 自动拉取并编译官方 PUC-Lua 5.4 ..."
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $BenchDir "fetch_lua54.ps1")
    if ($LASTEXITCODE -ne 0) { throw "fetch_lua54.ps1 执行失败" }
} else {
    Write-Host "[bench] 2/4 复用已编译官方 PUC-Lua 5.4: $ToolsBin"
}

$LuaVersion = (& $LuaExe -v 2>&1 | Out-String).Trim()
$RustcVersion = (& rustc --version 2>&1 | Out-String).Trim()
$CpuName = (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name).Trim()
$OsName = (Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 -ExpandProperty Caption).Trim()

# 3. 预编译 .jbc、校验 .jbc、预编译 .luac、编译 rustc -O 参照
Write-Host "[bench] 3/4 预编译 .jbc / .luac / rustc -O 产物并执行强制 Verifier 校验 ..."
$BenchNames = @(
    "bench_fixed_settlement",
    "bench_sm_million_steps",
    "bench_array_struct_scan",
    "bench_cold_start"
)

foreach ($name in $BenchNames) {
    $jianSrc = Join-Path $BenchDir "$name.jian"
    $luaSrc  = Join-Path $BenchDir "$name.lua"
    $jbcOut  = Join-Path $OutDir "$name.jbc"
    $luacOut = Join-Path $OutDir "$name.luac"
    $rsOut   = Join-Path $OutDir "$name.rs"
    $rsExe   = Join-Path $OutDir "${name}_rs.exe"

    [void](Invoke-TimedProcess -FilePath $JianExe -Arguments "compile --emit jbc `"$jianSrc`" -o `"$jbcOut`"")
    [void](Invoke-TimedProcess -FilePath $JianExe -Arguments "verify `"$jbcOut`"")
    [void](Invoke-TimedProcess -FilePath $LuacExe -Arguments "-o `"$luacOut`" `"$luaSrc`"")
    [void](Invoke-TimedProcess -FilePath $JianExe -Arguments "compile --emit rust `"$jianSrc`" -o `"$rsOut`"")
    $harness = @"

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
"@
    Add-Content -Path $rsOut -Value $harness -Encoding UTF8
    [void](Invoke-TimedProcess -FilePath "rustc" -Arguments "-O `"$rsOut`" -o `"$rsExe`"")
}

# 4. 执行 B1-B3 核心跑分（1 轮预热 + $Runs 轮实测）
Write-Host "[bench] 4/4 执行核心基准（1 预热 + $Runs 轮实测）与 B4 冷启动（$ColdRuns 轮）..."
$CoreCases = @(
    @{ Id = "B1"; Name = "bench_fixed_settlement";  Title = "64 位定点密集结算 (2M)" },
    @{ Id = "B2"; Name = "bench_sm_million_steps";  Title = "5 态 6 事件状态机 .step() (1M)" },
    @{ Id = "B3"; Name = "bench_array_struct_scan"; Title = "冷态扁平结构体/数组扫描 (1024x1000)" }
)

$CoreResults = @()
$B3JianPeakKb = 0
$B3LuaPeakKb = 0

foreach ($c in $CoreCases) {
    $name = $c.Name
    $jbcOut  = Join-Path $OutDir "$name.jbc"
    $luacOut = Join-Path $OutDir "$name.luac"
    $rsExe   = Join-Path $OutDir "${name}_rs.exe"

    Write-Host "  -> [$($c.Id)] $($c.Title)"

    # 预热 + 校验和首检
    $wJian = Invoke-TimedProcess -FilePath $JianExe -Arguments "run `"$jbcOut`""
    $wLua  = Invoke-TimedProcess -FilePath $LuaExe  -Arguments "`"$luacOut`""
    $wRs   = Invoke-TimedProcess -FilePath $rsExe   -Arguments ""

    $ckJian = Extract-Checksum -Text $wJian.Stdout -Label "$name (jian-vm)"
    $ckLua  = Extract-Checksum -Text $wLua.Stdout  -Label "$name (lua54)"
    $ckRs   = Extract-Checksum -Text $wRs.Stdout   -Label "$name (rustc -O)"

    if (($ckJian -ne $ckLua) -or ($ckJian -ne $ckRs)) {
        throw "[$($c.Id)] 校验和不一致！jian-vm=$ckJian, lua54=$ckLua, rustc=$ckRs"
    }

    $jianSamples = New-Object System.Collections.Generic.List[double]
    $luaSamples  = New-Object System.Collections.Generic.List[double]
    $rsSamples   = New-Object System.Collections.Generic.List[double]
    $jianPeaks   = New-Object System.Collections.Generic.List[long]
    $luaPeaks    = New-Object System.Collections.Generic.List[long]

    for ($r = 1; $r -le $Runs; $r++) {
        $rj = Invoke-TimedProcess -FilePath $JianExe -Arguments "run `"$jbcOut`""
        if ((Extract-Checksum -Text $rj.Stdout -Label "$name jian #$r") -ne $ckJian) {
            throw "[$($c.Id)] jian-vm 第 $r 轮校验和漂移"
        }
        $jianSamples.Add($rj.ElapsedMs)
        $jianPeaks.Add($rj.PeakKb)

        $rl = Invoke-TimedProcess -FilePath $LuaExe -Arguments "`"$luacOut`""
        if ((Extract-Checksum -Text $rl.Stdout -Label "$name lua #$r") -ne $ckLua) {
            throw "[$($c.Id)] lua54 第 $r 轮校验和漂移"
        }
        $luaSamples.Add($rl.ElapsedMs)
        $luaPeaks.Add($rl.PeakKb)

        $rr = Invoke-TimedProcess -FilePath $rsExe -Arguments ""
        if ((Extract-Checksum -Text $rr.Stdout -Label "$name rust #$r") -ne $ckRs) {
            throw "[$($c.Id)] rustc 第 $r 轮校验和漂移"
        }
        $rsSamples.Add($rr.ElapsedMs)
    }

    $sj = Get-Stats -Samples $jianSamples.ToArray()
    $sl = Get-Stats -Samples $luaSamples.ToArray()
    $sr = Get-Stats -Samples $rsSamples.ToArray()
    $speedup = $sl.Median / $sj.Median

    if ($c.Id -eq "B3") {
        $B3JianPeakKb = ($jianPeaks | Measure-Object -Maximum).Maximum
        $B3LuaPeakKb  = ($luaPeaks  | Measure-Object -Maximum).Maximum
    }

    $CoreResults += [PSCustomObject]@{
        Id          = $c.Id
        Title       = $c.Title
        Checksum    = $ckJian
        JianMedian  = $sj.Median
        JianP95     = $sj.P95
        LuaMedian   = $sl.Median
        LuaP95      = $sl.P95
        RustMedian  = $sr.Median
        RustP95     = $sr.P95
        Speedup     = $speedup
    }
}

# B4 冷启动延迟（20 次冷进程拉起）
Write-Host "  -> [B4] 冷启动延迟（$ColdRuns 轮冷启）"
$coldTargets = @(
    @{ Label = "jian-vm (.jbc)";  Exe = $JianExe; Args = "run `"$(Join-Path $OutDir 'bench_cold_start.jbc')`"" },
    @{ Label = "lua54 (.luac)";   Exe = $LuaExe;  Args = "`"$(Join-Path $OutDir 'bench_cold_start.luac')`"" },
    @{ Label = "jian-vm (.jian)"; Exe = $JianExe; Args = "run `"$(Join-Path $BenchDir 'bench_cold_start.jian')`"" },
    @{ Label = "lua54 (.lua)";    Exe = $LuaExe;  Args = "`"$(Join-Path $BenchDir 'bench_cold_start.lua')`"" }
)

$ColdResults = @()
foreach ($t in $coldTargets) {
    $samples = New-Object System.Collections.Generic.List[double]
    for ($r = 1; $r -le $ColdRuns; $r++) {
        $res = Invoke-TimedProcess -FilePath $t.Exe -Arguments $t.Args
        $ck = Extract-Checksum -Text $res.Stdout -Label "$($t.Label) #$r"
        if ($ck -ne "42") {
            throw "[B4] $($t.Label) 校验和错误：$ck（期望 42）"
        }
        $samples.Add($res.ElapsedMs)
    }
    $st = Get-Stats -Samples $samples.ToArray()
    $ColdResults += [PSCustomObject]@{
        Label  = $t.Label
        Median = $st.Median
        P95    = $st.P95
    }
}

# 生成 Markdown 战报
$sb = New-Object System.Text.StringBuilder
[void]$sb.AppendLine("## Jian-VM (Tier-0) vs 官方 PUC-Lua 5.4.7 性能对拍战报")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("- **操作系统**: $OsName")
[void]$sb.AppendLine("- **CPU**: $CpuName")
[void]$sb.AppendLine("- **Rust 工具链**: $RustcVersion (``cargo build --release``)")
[void]$sb.AppendLine("- **官方 Lua 基线**: $LuaVersion (``MSVC /O2`` 编译，``luac54`` 预编译 ``.luac``)")
[void]$sb.AppendLine("- **采样规则**: B1–B3 为 1 轮预热 + $Runs 轮实测；B4 为 $ColdRuns 轮冷进程启动")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("### B1–B3 核心计算/状态机/冷态扫描（预编译字节码 ``.jbc`` vs ``.luac``）")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("| 编号 | 场景 | Jian-VM ``.jbc`` Median / P95 (ms) | PUC-Lua 5.4 ``.luac`` Median / P95 (ms) | 加速比 (``Lua54 / Jian-VM``) | ``rustc -O`` 参照 Median (ms) | 三端一致 ``CHECKSUM`` |")
[void]$sb.AppendLine("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")

$gateOk = $true
foreach ($r in $CoreResults) {
    $jm = "{0:F2} / {1:F2}" -f $r.JianMedian, $r.JianP95
    $lm = "{0:F2} / {1:F2}" -f $r.LuaMedian, $r.LuaP95
    $rm = "{0:F2}" -f $r.RustMedian
    $sp = "{0:F2}x" -f $r.Speedup
    $ck = $r.Checksum
    if ($r.Speedup -le 1.0) { $gateOk = $false }
    [void]$sb.AppendLine("| **$($r.Id)** | $($r.Title) | $jm | $lm | **$sp** | $rm | ``$ck`` |")
}

[void]$sb.AppendLine("")
[void]$sb.AppendLine("### B4 冷启动延迟（$ColdRuns 轮）与 B3 峰值内存（Peak Working Set）")
[void]$sb.AppendLine("")
[void]$sb.AppendLine("| 目标 | Median (ms) | P95 (ms) | 校验和 |")
[void]$sb.AppendLine("| :--- | ---: | ---: | :--- |")
foreach ($cr in $ColdResults) {
    $cm = "{0:F2}" -f $cr.Median
    $cp = "{0:F2}" -f $cr.P95
    if (($cr.Label -eq "jian-vm (.jbc)") -and ($cr.Median -ge 10.0)) { $gateOk = $false }
    [void]$sb.AppendLine("| $($cr.Label) | $cm | $cp | ``42`` |")
}
[void]$sb.AppendLine("")
[void]$sb.AppendLine("- **B3 Peak Working Set (``jian-vm .jbc``)**: **$B3JianPeakKb KB**")
[void]$sb.AppendLine("- **B3 Peak Working Set (``lua54 .luac``)**: **$B3LuaPeakKb KB**")

$report = $sb.ToString()
Write-Host ""
Write-Host $report

$targetReport = if ($ReportPath) { $ReportPath } else { Join-Path $OutDir "report.md" }
[System.IO.File]::WriteAllText($targetReport, $report, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[bench] 战报已写入: $targetReport"

if ($StrictGate -and (-not $gateOk)) {
    throw "未达 Step 2A 擂台硬准出门槛（需 B1/B2/B3 加速比 > 1.0x 且 B4 .jbc Median < 10ms）"
}
