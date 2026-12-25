# 拉取并编译官方 PUC-Lua 5.4.7（-O2 优化），产物落盘于 benchmarks/.tools/bin/（已 .gitignore）
param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$BenchDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ToolsDir = Join-Path $BenchDir ".tools"
$BinDir = Join-Path $ToolsDir "bin"
$LuaExe = Join-Path $BinDir "lua54.exe"
$LuacExe = Join-Path $BinDir "luac54.exe"
$Version = "5.4.7"
$TarName = "lua-$Version.tar.gz"
$TarPath = Join-Path $ToolsDir $TarName
$SrcRoot = Join-Path $ToolsDir "lua-$Version"
$SrcDir = Join-Path $SrcRoot "src"
$BuildDir = Join-Path $ToolsDir "build"
$Url = "https://www.lua.org/ftp/$TarName"

if ((-not $Force) -and (Test-Path $LuaExe) -and (Test-Path $LuacExe)) {
    Write-Host "[fetch_lua54] 已存在官方 PUC-Lua 5.4 二进制: $BinDir"
    & $LuaExe -v
    exit 0
}

New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

if ((-not (Test-Path $TarPath)) -or $Force) {
    Write-Host "[fetch_lua54] 正在从官方源下载 $Url ..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Url -OutFile $TarPath -UseBasicParsing
}

if (Test-Path $SrcRoot) {
    Remove-Item -Recurse -Force $SrcRoot
}
Write-Host "[fetch_lua54] 正在解压 $TarName ..."
& tar -xzf $TarPath -C $ToolsDir
if ($LASTEXITCODE -ne 0) {
    throw "解压 $TarPath 失败（exit=$LASTEXITCODE）"
}

if (Test-Path $BuildDir) {
    Remove-Item -Recurse -Force $BuildDir
}
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

# 优先探测 Visual Studio MSVC (cl.exe /O2)，其次探测 gcc / clang
function Find-VcVars64 {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($inst) {
            $cand = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { return $cand }
        }
    }
    $roots = @(
        "C:\Program Files\Microsoft Visual Studio",
        "D:\Program Files\Microsoft Visual Studio",
        "C:\Program Files (x86)\Microsoft Visual Studio"
    )
    foreach ($root in $roots) {
        if (-not (Test-Path $root)) { continue }
        $found = Get-ChildItem -Path $root -Recurse -Filter "vcvars64.bat" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return $null
}

$coreFiles = Get-ChildItem -Path $SrcDir -Filter "*.c" |
    Where-Object { $_.Name -notin @("lua.c", "luac.c", "onelua.c") } |
    Sort-Object Name

$vcvars = Find-VcVars64
if ($vcvars) {
    Write-Host "[fetch_lua54] 使用 MSVC /O2 编译官方 PUC-Lua $Version ($vcvars) ..."
    $coreList = ($coreFiles | ForEach-Object { "`"$($_.FullName)`"" }) -join " "
    $luaMain = "`"$(Join-Path $SrcDir 'lua.c')`""
    $luacMain = "`"$(Join-Path $SrcDir 'luac.c')`""
    $batPath = Join-Path $BuildDir "build_lua54.bat"
    $batContent = @"
@echo off
call "$vcvars" >nul
if errorlevel 1 exit /b 1
cd /d "$BuildDir"
cl /nologo /O2 /MD /W0 /D_CRT_SECURE_NO_WARNINGS /c $coreList
if errorlevel 1 exit /b 1
lib /nologo /OUT:lua54core.lib *.obj
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /W0 /D_CRT_SECURE_NO_WARNINGS $luaMain lua54core.lib /Fe:"$LuaExe"
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /W0 /D_CRT_SECURE_NO_WARNINGS $luacMain lua54core.lib /Fe:"$LuacExe"
if errorlevel 1 exit /b 1
"@
    Set-Content -Path $batPath -Value $batContent -Encoding Ascii
    & cmd.exe /c "`"$batPath`""
    if ($LASTEXITCODE -ne 0) {
        throw "MSVC 编译 PUC-Lua 5.4 失败（exit=$LASTEXITCODE）"
    }
} elseif ((Get-Command gcc -ErrorAction SilentlyContinue) -or (Get-Command clang -ErrorAction SilentlyContinue)) {
    $cc = if (Get-Command gcc -ErrorAction SilentlyContinue) { "gcc" } else { "clang" }
    Write-Host "[fetch_lua54] 使用 $cc -O2 编译官方 PUC-Lua $Version ..."
    $corePaths = $coreFiles | ForEach-Object { $_.FullName }
    & $cc -O2 -o $LuaExe (Join-Path $SrcDir "lua.c") @corePaths -lm
    if ($LASTEXITCODE -ne 0) { throw "$cc 编译 lua54 失败" }
    & $cc -O2 -o $LuacExe (Join-Path $SrcDir "luac.c") @corePaths -lm
    if ($LASTEXITCODE -ne 0) { throw "$cc 编译 luac54 失败" }
} else {
    throw "未找到 MSVC (vcvars64.bat)、gcc 或 clang，无法编译官方 PUC-Lua 5.4"
}

Write-Host "[fetch_lua54] 编译完成，核验版本："
& $LuaExe -v
& $LuacExe -v
