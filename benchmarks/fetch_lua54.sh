#!/usr/bin/env bash
# 拉取并编译官方 PUC-Lua 5.4.7（-O2 优化），产物落盘于 benchmarks/.tools/bin/（已 .gitignore）
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$BENCH_DIR/.tools"
BIN_DIR="$TOOLS_DIR/bin"
LUA_BIN="$BIN_DIR/lua54"
LUAC_BIN="$BIN_DIR/luac54"
VERSION="5.4.7"
TAR_NAME="lua-${VERSION}.tar.gz"
TAR_PATH="$TOOLS_DIR/$TAR_NAME"
SRC_ROOT="$TOOLS_DIR/lua-${VERSION}"
SRC_DIR="$SRC_ROOT/src"
URL="https://www.lua.org/ftp/$TAR_NAME"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
fi

if [[ "$FORCE" -eq 0 && -x "$LUA_BIN" && -x "$LUAC_BIN" ]]; then
  echo "[fetch_lua54] 已存在官方 PUC-Lua 5.4 二进制: $BIN_DIR"
  "$LUA_BIN" -v
  exit 0
fi

mkdir -p "$TOOLS_DIR" "$BIN_DIR"

if [[ "$FORCE" -eq 1 || ! -f "$TAR_PATH" ]]; then
  echo "[fetch_lua54] 正在从官方源下载 $URL ..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL "$URL" -o "$TAR_PATH"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$TAR_PATH" "$URL"
  else
    echo "错误：未找到 curl 或 wget" >&2
    exit 1
  fi
fi

rm -rf "$SRC_ROOT"
tar -xzf "$TAR_PATH" -C "$TOOLS_DIR"

CC_BIN="${CC:-cc}"
PLATFORM_FLAG="-DLUA_USE_POSIX"
UNAME_S="$(uname -s)"
if [[ "$UNAME_S" == "Linux" ]]; then
  PLATFORM_FLAG="-DLUA_USE_LINUX"
elif [[ "$UNAME_S" == "Darwin" ]]; then
  PLATFORM_FLAG="-DLUA_USE_MACOSX"
fi

CORE_SRCS=()
for f in "$SRC_DIR"/*.c; do
  base="$(basename "$f")"
  case "$base" in
    lua.c|luac.c|onelua.c) ;;
    *) CORE_SRCS+=("$f") ;;
  esac
done

echo "[fetch_lua54] 使用 $CC_BIN -O2 ($PLATFORM_FLAG) 编译官方 PUC-Lua $VERSION ..."
"$CC_BIN" -O2 $PLATFORM_FLAG -o "$LUA_BIN" "$SRC_DIR/lua.c" "${CORE_SRCS[@]}" -lm
"$CC_BIN" -O2 $PLATFORM_FLAG -o "$LUAC_BIN" "$SRC_DIR/luac.c" "${CORE_SRCS[@]}" -lm

echo "[fetch_lua54] 编译完成，核验版本："
"$LUA_BIN" -v
"$LUAC_BIN" -v
