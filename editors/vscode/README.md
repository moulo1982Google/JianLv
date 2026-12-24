# Jian (简律) VS Code 插件

为 **简律 (Jian / JianLv)** 编程语言提供开箱即用的 VS Code 支持：

- **语法高亮**：完整高亮 `fn`、`uses`、`requires` / `ensures`、`effect`、`state machine`、`initial` / `terminal`、`on` / `when` / `deny`、`Price` / `Qty` / `Bps` 与 `Console`。
- **实时 LSP 诊断**：内置零依赖 `jian lsp`（支持中英文即时切换，设置 `jian.lang` 为 `zh` 或 `en`），编辑时实时标出红/黄波浪线与修复建议。
- **悬停文档、跳转定义（`F12`）、大纲（`Ctrl+Shift+O`）与点号补全**（如 `Console.`）。
- **一键运行**：编辑器右上角点击播放按钮（或执行命令 `Jian (简律): 运行当前 .jian 文件`）即可运行含 `main()` 的 `.jian` 程序。

## 本地打包与安装

```powershell
# 在 JianLv 仓库根目录执行，会自动构建 release 版 jian.exe 并打出本地 .vsix
node editors/vscode/scripts/package-vsix.mjs

# 命令行安装，或在 VS Code 扩展视图右上角选择「从 VSIX 安装...」
code --install-extension editors/vscode/jian-lang-0.1.0.vsix
```
