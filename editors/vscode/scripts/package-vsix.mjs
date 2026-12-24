#!/usr/bin/env node
// 简律 (Jian) VS Code 插件零依赖本地 VSIX 打包脚本。
// 自动编译 release 版 jian 可执行文件并打入规范 OPC ZIP 结构 (.vsix)，无需安装 vsce 或联网下载依赖。

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const extDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(extDir, "..", "..");
const pkg = JSON.parse(fs.readFileSync(path.join(extDir, "package.json"), "utf8"));

const exeName = process.platform === "win32" ? "jian.exe" : "jian";
// 使用独立 target-dir 构建打包用二进制，避免 Windows 下本仓正在运行的 VS Code `jian lsp` 锁住 target/release/jian.exe。
const vsixTargetDir = path.join(repoRoot, "target", "vsix-release");
console.log("[package-vsix] 1/3 构建 release 版 jian 二进制...");
execFileSync("cargo", ["build", "--release", "--target-dir", vsixTargetDir], {
  cwd: repoRoot,
  stdio: "inherit",
});

const builtBin = path.join(vsixTargetDir, "release", exeName);
if (!fs.existsSync(builtBin)) {
  throw new Error(`未找到编译产物: ${builtBin}`);
}

const binDir = path.join(extDir, "bin");
fs.mkdirSync(binDir, { recursive: true });
try {
  fs.copyFileSync(builtBin, path.join(binDir, exeName));
} catch {
  // 若本地调试 bin 正在被占用则跳过覆盖，直接从 vsixTargetDir 打入 .vsix
}

// 准备打包进入 extension/ 目录的文件白名单
const relativeFiles = [
  "package.json",
  "README.md",
  "extension.js",
  "language-configuration.json",
  "syntaxes/jian.tmLanguage.json",
  "snippets/jian.json",
];

const binOverride =
  exeName === "jian"
    ? '  <Override PartName="/extension/bin/jian" ContentType="application/octet-stream" />\n'
    : "";

const contentTypesXml = `<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json" />
  <Default Extension=".js" ContentType="application/javascript" />
  <Default Extension=".md" ContentType="text/markdown" />
  <Default Extension=".exe" ContentType="application/octet-stream" />
  <Default Extension=".vsixmanifest" ContentType="text/xml" />
${binOverride}</Types>
`;

const xmlEscape = (s) =>
  String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

const vsixManifestXml = `<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="${xmlEscape(pkg.name)}" Version="${xmlEscape(pkg.version)}" Publisher="${xmlEscape(pkg.publisher)}" />
    <DisplayName>${xmlEscape(pkg.displayName)}</DisplayName>
    <Description xml:space="preserve">${xmlEscape(pkg.description)}</Description>
    <Tags>${xmlEscape((pkg.keywords || []).join(","))}</Tags>
    <Categories>${xmlEscape((pkg.categories || []).join(","))}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="${xmlEscape(pkg.engines.vscode)}" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace" />
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code" />
  </Installation>
  <Dependencies />
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/README.md" Addressable="true" />
  </Assets>
</PackageManifest>
`;

// 计算标准 CRC32
const crcTable = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  crcTable[i] = c >>> 0;
}

function crc32(buf) {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc = crcTable[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * 构建符合 PKZIP / OPC 规范的 ZIP 归档字节流（使用 Deflate 压缩）。
 * @param {Array<{ name: string, data: Buffer, mode?: number }>} entries
 */
function buildZip(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  const now = new Date();
  const dosTime =
    ((now.getHours() & 0x1f) << 11) |
    ((now.getMinutes() & 0x3f) << 5) |
    ((now.getSeconds() >> 1) & 0x1f);
  const dosDate =
    (((Math.max(now.getFullYear(), 1980) - 1980) & 0x7f) << 9) |
    (((now.getMonth() + 1) & 0x0f) << 5) |
    (now.getDate() & 0x1f);

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name.replace(/\\/g, "/"), "utf8");
    const raw = entry.data;
    const compressed = zlib.deflateRawSync(raw, { level: 9 });
    const crc = crc32(raw);

    // 本地文件头 (30 字节 + 文件名)
    const local = Buffer.alloc(30 + nameBuf.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4); // version needed: 2.0
    local.writeUInt16LE(0x0800, 6); // UTF-8 文件名标记
    local.writeUInt16LE(8, 8); // compression: deflate
    local.writeUInt16LE(dosTime, 10);
    local.writeUInt16LE(dosDate, 12);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(compressed.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28);
    nameBuf.copy(local, 30);

    localParts.push(local, compressed);

    // 中央目录条目 (46 字节 + 文件名)
    const central = Buffer.alloc(46 + nameBuf.length);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE((3 << 8) | 20, 4); // version made by: Unix 2.0 (保留可执行权限位)
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(8, 10);
    central.writeUInt16LE(dosTime, 12);
    central.writeUInt16LE(dosDate, 14);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(compressed.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    const unixMode = entry.mode ?? 0o100644;
    central.writeUInt32LE((unixMode << 16) >>> 0, 38);
    central.writeUInt32LE(offset, 42);
    nameBuf.copy(central, 46);

    centralParts.push(central);
    offset += local.length + compressed.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

console.log("[package-vsix] 2/3 组装 OPC VSIX 清单与文件...");
const zipEntries = [
  { name: "[Content_Types].xml", data: Buffer.from(contentTypesXml, "utf8") },
  { name: "extension.vsixmanifest", data: Buffer.from(vsixManifestXml, "utf8") },
];

for (const rel of relativeFiles) {
  const full = path.join(extDir, rel);
  const data = fs.readFileSync(full);
  zipEntries.push({
    name: `extension/${rel}`,
    data,
    mode: 0o100644,
  });
}

zipEntries.push({
  name: `extension/bin/${exeName}`,
  data: fs.readFileSync(builtBin),
  mode: 0o100755,
});

const outPath = path.join(extDir, `${pkg.name}-${pkg.version}.vsix`);
fs.writeFileSync(outPath, buildZip(zipEntries));
const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
console.log(`[package-vsix] 3/3 打包完成: ${outPath} (${kb} KB)`);
