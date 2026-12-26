# Jian (简律) VS Code 插件

为 **简律 (Jian / JianLv)** 编程语言提供开箱即用的 VS Code 支持：

- **语法高亮**：完整高亮 `v0.5.0` 全部关键字（`pub`、`import`、`as`、`module`、`hotfix`、`reads`、`struct`、`enum`、`unit`、`match`、`for`、`in`、`mut`、`fn`、`uses`、`requires` / `ensures`、`effect`、`state machine`、`initial` / `terminal`、`on` / `when` / `deny`、`trait` / `impl`、`async` / `await`、`with`）及定宽整数、`Price` / `Qty` / `Notional` / `Bps`、`StateView` / `Slice` / `Array` / `FixedStr` / `RingBuf`、`std::hot` 隔离容器（`StrBuf` / `List` / `Map` / `Set` / `Json`）、`Option` / `Result` 与 `Console` / `Http` / `Timer`。
- **实时 LSP 诊断**：内置零依赖跨文件离线 `jian lsp`（支持中英文即时切换，设置 `jian.lang` 为 `zh` 或 `en`），编辑时实时标出红/黄波浪线与修复建议，支持未存盘内存叠加与同工程多文件联动刷新。
- **悬停文档、跨文件跳转定义（`F12`）、大纲（`Ctrl+Shift+O`）与限定符补全**（如 `Console.`、`Order::`、`alias::` 按可见性过滤）。
- **一键运行与 `F5` 启动配置**：
  - 打开任意 `.jian` 文件直接按 **`F5`** 即可运行（无需提前创建 `launch.json`，输出实时流式打印到调试控制台，点击红色停止按钮可随时终止）；
  - 也可在「运行和调试」面板点击 **创建 `launch.json` → 选择 `Jian (简律)`**，自定义 `program`、`cwd`、`lang` 与 `console`（`debugConsole` / `integratedTerminal`）；
  - 编辑器右上角同样提供一键播放按钮（`Jian (简律): 运行当前 .jian 文件`）。
  - *注：当前 `v0.2.0` `F5` 为运行启动器；源码级断点、单步执行、状态机字段与协程帧调试器（完整 DAP）规划于路线图 Step 7（`v0.8.0`）。*

## 本地打包与安装

```powershell
# 在 JianLv 仓库根目录执行，会自动构建 release 版 jian.exe 并打出本地 .vsix
node editors/vscode/scripts/package-vsix.mjs

# 命令行安装，或在 VS Code 扩展视图右上角选择「从 VSIX 安装...」
code --install-extension editors/vscode/jian-lang-0.2.0.vsix
```
