// 简律 (Jian / JianLv) VS Code 零依赖语言插件客户端。
// 通过标准 stdio JSON-RPC (Content-Length 帧协议) 与 `jian lsp` 通信，
// 提供实时中英文诊断、悬停文档、大纲、跳转定义、补全与一键运行。

const vscode = require("vscode");
const cp = require("child_process");
const fs = require("fs");
const path = require("path");

/** @type {JianLspClient | null} */
let client = null;
/** @type {vscode.OutputChannel | null} */
let outputChannel = null;
/** @type {vscode.DiagnosticCollection | null} */
let diagCollection = null;
/** @type {vscode.Terminal | null} */
let runTerminal = null;

/**
 * 按优先级自动定位 jian 可执行文件：
 * 1. 用户配置 jian.binaryPath
 * 2. 当前工作区 target/release/jian(.exe) 或 target/debug/jian(.exe)
 * 3. 插件随包打包的 bin/jian(.exe)
 * 4. 系统 PATH 中的 jian
 * @param {vscode.ExtensionContext} context
 * @returns {string}
 */
function resolveJianBinary(context) {
  const cfg = vscode.workspace.getConfiguration("jian");
  const custom = (cfg.get("binaryPath") || "").trim();
  if (custom) {
    return custom;
  }

  const exeName = process.platform === "win32" ? "jian.exe" : "jian";
  const folders = vscode.workspace.workspaceFolders || [];
  for (const folder of folders) {
    const releaseBin = path.join(folder.uri.fsPath, "target", "release", exeName);
    if (fs.existsSync(releaseBin)) {
      return releaseBin;
    }
    const debugBin = path.join(folder.uri.fsPath, "target", "debug", exeName);
    if (fs.existsSync(debugBin)) {
      return debugBin;
    }
  }

  const bundled = path.join(context.extensionPath, "bin", exeName);
  if (fs.existsSync(bundled)) {
    return bundled;
  }

  return exeName;
}

/**
 * 构造传递给 `jian lsp` 的语言与词典参数。
 * @returns {string[]}
 */
function buildLspArgs() {
  const cfg = vscode.workspace.getConfiguration("jian");
  const lang = cfg.get("lang") || "zh";
  const localeFile = (cfg.get("localeFile") || "").trim();
  const args = ["lsp", "--lang", lang];
  if (localeFile) {
    args.push("--locale-file", localeFile);
  }
  return args;
}

class JianLspClient {
  /**
   * @param {string} binaryPath
   * @param {string[]} args
   * @param {vscode.OutputChannel} log
   * @param {vscode.DiagnosticCollection} diagnostics
   */
  constructor(binaryPath, args, log, diagnostics) {
    this.binaryPath = binaryPath;
    this.args = args;
    this.log = log;
    this.diagnostics = diagnostics;
    this.proc = null;
    this.nextId = 1;
    /** @type {Map<number, { resolve: Function, reject: Function }>} */
    this.pending = new Map();
    /** @type {Buffer} */
    this.rxBuffer = Buffer.alloc(0);
    this.ready = false;
    this.disposed = false;
  }

  async start() {
    this.log.appendLine(`[jian-lsp] 启动: ${this.binaryPath} ${this.args.join(" ")}`);
    this.proc = cp.spawn(this.binaryPath, this.args, {
      stdio: ["pipe", "pipe", "pipe"],
    });

    this.proc.on("error", (err) => {
      this.log.appendLine(`[jian-lsp] 启动失败: ${err.message}`);
      vscode.window.showErrorMessage(
        `无法启动简律语言服务器 (${this.binaryPath}): ${err.message}。可在设置中配置 jian.binaryPath。`
      );
      this.rejectAll(err);
    });

    this.proc.on("exit", (code, signal) => {
      this.log.appendLine(`[jian-lsp] 进程退出: code=${code} signal=${signal}`);
      this.ready = false;
      this.rejectAll(new Error(`jian lsp exited (${code})`));
    });

    this.proc.stderr.on("data", (chunk) => {
      this.log.appendLine(`[jian-lsp stderr] ${chunk.toString("utf8").trimEnd()}`);
    });

    this.proc.stdout.on("data", (chunk) => {
      this.onData(chunk);
    });

    await this.sendRequest("initialize", {
      processId: process.pid,
      rootUri: vscode.workspace.workspaceFolders?.[0]?.uri.toString() || null,
      capabilities: {},
    });
    this.sendNotification("initialized", {});
    this.ready = true;
    this.log.appendLine("[jian-lsp] 初始化完成，已就绪。");

    // 同步当前编辑器里已打开的所有 .jian 文档
    for (const doc of vscode.workspace.textDocuments) {
      if (doc.languageId === "jian") {
        this.didOpen(doc);
      }
    }
  }

  /** @param {Buffer} chunk */
  onData(chunk) {
    this.rxBuffer = Buffer.concat([this.rxBuffer, chunk]);
    while (true) {
      const headerEnd = this.rxBuffer.indexOf("\r\n\r\n");
      if (headerEnd === -1) {
        return;
      }
      const headerText = this.rxBuffer.slice(0, headerEnd).toString("ascii");
      let contentLength = -1;
      for (const line of headerText.split("\r\n")) {
        const idx = line.indexOf(":");
        if (idx !== -1 && line.slice(0, idx).trim().toLowerCase() === "content-length") {
          contentLength = parseInt(line.slice(idx + 1).trim(), 10);
        }
      }
      if (contentLength < 0 || Number.isNaN(contentLength)) {
        this.rxBuffer = this.rxBuffer.slice(headerEnd + 4);
        continue;
      }
      const bodyStart = headerEnd + 4;
      if (this.rxBuffer.length < bodyStart + contentLength) {
        return;
      }
      const bodyBuf = this.rxBuffer.slice(bodyStart, bodyStart + contentLength);
      this.rxBuffer = this.rxBuffer.slice(bodyStart + contentLength);
      try {
        const msg = JSON.parse(bodyBuf.toString("utf8"));
        this.handleMessage(msg);
      } catch (err) {
        this.log.appendLine(`[jian-lsp] 解析响应失败: ${err.message}`);
      }
    }
  }

  /** @param {any} msg */
  handleMessage(msg) {
    if (msg.id !== undefined && this.pending.has(msg.id)) {
      const entry = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (msg.error) {
        entry.reject(new Error(msg.error.message || "LSP error"));
      } else {
        entry.resolve(msg.result);
      }
      return;
    }

    if (msg.method === "textDocument/publishDiagnostics" && msg.params) {
      const uri = vscode.Uri.parse(msg.params.uri);
      const list = (msg.params.diagnostics || []).map((d) => {
        const range = toVscodeRange(d.range);
        const sev =
          d.severity === 2
            ? vscode.DiagnosticSeverity.Warning
            : vscode.DiagnosticSeverity.Error;
        const diag = new vscode.Diagnostic(range, d.message || "", sev);
        diag.code = d.code;
        diag.source = d.source || "jian";
        return diag;
      });
      this.diagnostics.set(uri, list);
    }
  }

  /** @param {any} obj */
  writeFrame(obj) {
    if (!this.proc || !this.proc.stdin.writable) {
      return;
    }
    const json = JSON.stringify(obj);
    const bytes = Buffer.byteLength(json, "utf8");
    const frame = `Content-Length: ${bytes}\r\n\r\n${json}`;
    this.proc.stdin.write(frame, "utf8");
  }

  /**
   * @param {string} method
   * @param {any} params
   * @returns {Promise<any>}
   */
  sendRequest(method, params) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.writeFrame({ jsonrpc: "2.0", id, method, params });
    });
  }

  /**
   * @param {string} method
   * @param {any} params
   */
  sendNotification(method, params) {
    this.writeFrame({ jsonrpc: "2.0", method, params });
  }

  /** @param {vscode.TextDocument} doc */
  didOpen(doc) {
    this.sendNotification("textDocument/didOpen", {
      textDocument: {
        uri: doc.uri.toString(),
        languageId: doc.languageId,
        version: doc.version,
        text: doc.getText(),
      },
    });
  }

  /** @param {vscode.TextDocument} doc */
  didChange(doc) {
    this.sendNotification("textDocument/didChange", {
      textDocument: {
        uri: doc.uri.toString(),
        version: doc.version,
      },
      contentChanges: [{ text: doc.getText() }],
    });
  }

  /** @param {vscode.TextDocument} doc */
  didSave(doc) {
    this.sendNotification("textDocument/didSave", {
      textDocument: { uri: doc.uri.toString() },
      text: doc.getText(),
    });
  }

  /** @param {vscode.TextDocument} doc */
  didClose(doc) {
    this.sendNotification("textDocument/didClose", {
      textDocument: { uri: doc.uri.toString() },
    });
  }

  rejectAll(err) {
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }

  async stop() {
    this.disposed = true;
    this.ready = false;
    if (!this.proc) {
      return;
    }
    try {
      await Promise.race([
        this.sendRequest("shutdown", null),
        new Promise((r) => setTimeout(r, 800)),
      ]);
      this.sendNotification("exit", null);
    } catch {
      // 退出阶段的通信错误可安全忽略
    }
    try {
      this.proc.kill();
    } catch {
      // 忽略已退出进程
    }
    this.proc = null;
  }
}

function toVscodeRange(r) {
  if (!r || !r.start || !r.end) {
    return new vscode.Range(0, 0, 0, 1);
  }
  return new vscode.Range(
    new vscode.Position(r.start.line || 0, r.start.character || 0),
    new vscode.Position(r.end.line || 0, r.end.character || 0)
  );
}

function mapSymbolKind(kind) {
  switch (kind) {
    case 6:
      return vscode.SymbolKind.Method;
    case 10:
      return vscode.SymbolKind.Enum;
    case 11:
      return vscode.SymbolKind.Interface;
    case 12:
      return vscode.SymbolKind.Function;
    case 23:
      return vscode.SymbolKind.Struct;
    case 24:
      return vscode.SymbolKind.Event;
    default:
      return vscode.SymbolKind.Variable;
  }
}

function toVscodeSymbols(items) {
  return (items || []).map((item) => {
    const sym = new vscode.DocumentSymbol(
      item.name || "",
      item.detail || "",
      mapSymbolKind(item.kind),
      toVscodeRange(item.range),
      toVscodeRange(item.selectionRange || item.range)
    );
    if (Array.isArray(item.children) && item.children.length > 0) {
      sym.children = toVscodeSymbols(item.children);
    }
    return sym;
  });
}

function mapCompletionKind(kind) {
  switch (kind) {
    case 2:
      return vscode.CompletionItemKind.Method;
    case 3:
      return vscode.CompletionItemKind.Function;
    case 7:
      return vscode.CompletionItemKind.Class;
    case 8:
      return vscode.CompletionItemKind.Interface;
    case 14:
      return vscode.CompletionItemKind.Keyword;
    case 25:
      return vscode.CompletionItemKind.TypeParameter;
    default:
      return vscode.CompletionItemKind.Text;
  }
}

/** @param {vscode.ExtensionContext} context */
async function startOrRestartClient(context) {
  if (client) {
    await client.stop();
    client = null;
  }
  if (diagCollection) {
    diagCollection.clear();
  }
  const binary = resolveJianBinary(context);
  const args = buildLspArgs();
  client = new JianLspClient(binary, args, outputChannel, diagCollection);
  try {
    await client.start();
  } catch (err) {
    outputChannel.appendLine(`[jian-lsp] 启动异常: ${err.message}`);
  }
}

/** @param {vscode.ExtensionContext} context */
async function activate(context) {
  outputChannel = vscode.window.createOutputChannel("Jian Language Server");
  diagCollection = vscode.languages.createDiagnosticCollection("jian");
  context.subscriptions.push(outputChannel, diagCollection);

  await startOrRestartClient(context);

  /** @type {Map<string, NodeJS.Timeout>} */
  const debounceTimers = new Map();

  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument((doc) => {
      if (doc.languageId === "jian" && client && client.ready) {
        client.didOpen(doc);
      }
    }),
    vscode.workspace.onDidChangeTextDocument((e) => {
      const doc = e.document;
      if (doc.languageId !== "jian" || !client || !client.ready) {
        return;
      }
      const key = doc.uri.toString();
      if (debounceTimers.has(key)) {
        clearTimeout(debounceTimers.get(key));
      }
      debounceTimers.set(
        key,
        setTimeout(() => {
          debounceTimers.delete(key);
          if (client && client.ready) {
            client.didChange(doc);
          }
        }, 120)
      );
    }),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      if (doc.languageId === "jian" && client && client.ready) {
        client.didSave(doc);
      }
    }),
    vscode.workspace.onDidCloseTextDocument((doc) => {
      if (doc.languageId === "jian" && client && client.ready) {
        client.didClose(doc);
      }
    }),
    vscode.workspace.onDidChangeConfiguration(async (e) => {
      if (
        e.affectsConfiguration("jian.lang") ||
        e.affectsConfiguration("jian.localeFile") ||
        e.affectsConfiguration("jian.binaryPath")
      ) {
        await startOrRestartClient(context);
      }
    }),
    vscode.languages.registerHoverProvider("jian", {
      async provideHover(doc, pos) {
        if (!client || !client.ready) return null;
        try {
          const res = await client.sendRequest("textDocument/hover", {
            textDocument: { uri: doc.uri.toString() },
            position: { line: pos.line, character: pos.character },
          });
          if (!res || !res.contents) return null;
          const value =
            typeof res.contents === "string" ? res.contents : res.contents.value || "";
          return new vscode.Hover(new vscode.MarkdownString(value));
        } catch {
          return null;
        }
      },
    }),
    vscode.languages.registerDefinitionProvider("jian", {
      async provideDefinition(doc, pos) {
        if (!client || !client.ready) return null;
        try {
          const res = await client.sendRequest("textDocument/definition", {
            textDocument: { uri: doc.uri.toString() },
            position: { line: pos.line, character: pos.character },
          });
          if (!res || !res.uri || !res.range) return null;
          return new vscode.Location(vscode.Uri.parse(res.uri), toVscodeRange(res.range));
        } catch {
          return null;
        }
      },
    }),
    vscode.languages.registerDocumentSymbolProvider("jian", {
      async provideDocumentSymbols(doc) {
        if (!client || !client.ready) return [];
        try {
          const res = await client.sendRequest("textDocument/documentSymbol", {
            textDocument: { uri: doc.uri.toString() },
          });
          return toVscodeSymbols(res);
        } catch {
          return [];
        }
      },
    }),
    vscode.languages.registerCompletionItemProvider(
      "jian",
      {
        async provideCompletionItems(doc, pos) {
          if (!client || !client.ready) return [];
          try {
            const res = await client.sendRequest("textDocument/completion", {
              textDocument: { uri: doc.uri.toString() },
              position: { line: pos.line, character: pos.character },
            });
            return (res || []).map((item) => {
              const ci = new vscode.CompletionItem(
                item.label,
                mapCompletionKind(item.kind)
              );
              if (item.detail) ci.detail = item.detail;
              return ci;
            });
          } catch {
            return [];
          }
        },
      },
      "."
    ),
    vscode.commands.registerCommand("jian.restartServer", async () => {
      await startOrRestartClient(context);
      vscode.window.showInformationMessage("简律语言服务器 (jian lsp) 已重启。");
    }),
    vscode.commands.registerCommand("jian.runFile", async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor || editor.document.languageId !== "jian") {
        vscode.window.showWarningMessage("请先打开一个 .jian 源文件。");
        return;
      }
      if (editor.document.isDirty) {
        await editor.document.save();
      }
      const binary = resolveJianBinary(context);
      const cfg = vscode.workspace.getConfiguration("jian");
      const lang = cfg.get("lang") || "zh";
      const localeFile = (cfg.get("localeFile") || "").trim();
      const filePath = editor.document.uri.fsPath;
      runInIntegratedTerminal(binary, filePath, lang, localeFile);
    }),
    vscode.debug.registerDebugConfigurationProvider("jian", {
      provideDebugConfigurations() {
        return [
          {
            type: "jian",
            request: "launch",
            name: "Jian: 运行当前文件",
            program: "${file}",
            cwd: "${workspaceFolder}",
            console: "debugConsole",
          },
        ];
      },
      async resolveDebugConfiguration(folder, config) {
        // 未创建 launch.json 直接按 F5 时，自动以当前激活的 .jian 文件填充运行配置
        if (!config.type && !config.request && !config.name) {
          const editor = vscode.window.activeTextEditor;
          if (!editor || editor.document.languageId !== "jian") {
            vscode.window.showWarningMessage("请先打开一个 .jian 文件后再按 F5 运行。");
            return undefined;
          }
          config.type = "jian";
          config.name = "Jian: 运行当前文件";
          config.request = "launch";
          config.program = editor.document.uri.fsPath;
          config.cwd = folder ? folder.uri.fsPath : path.dirname(config.program);
          config.console = "debugConsole";
        }
        if (!config.program) {
          const editor = vscode.window.activeTextEditor;
          if (editor && editor.document.languageId === "jian") {
            config.program = editor.document.uri.fsPath;
          } else {
            vscode.window.showErrorMessage("launch.json 缺少 program 字段，请指定要运行的 .jian 文件。");
            return undefined;
          }
        }
        // 运行前自动保存对应未保存的 .jian 缓冲
        for (const doc of vscode.workspace.textDocuments) {
          if (doc.uri.fsPath === config.program && doc.isDirty) {
            await doc.save();
          }
        }
        return config;
      },
    }),
    vscode.debug.registerDebugAdapterDescriptorFactory("jian", {
      createDebugAdapterDescriptor() {
        return new vscode.DebugAdapterInlineImplementation(
          new JianRunDebugAdapter(context, outputChannel)
        );
      },
    })
  );
}

/**
 * 在 VS Code 集成终端中执行 `jian run`。
 * @param {string} binary
 * @param {string} filePath
 * @param {string} lang
 * @param {string} localeFile
 * @param {string} [cwd]
 */
function runInIntegratedTerminal(binary, filePath, lang, localeFile, cwd) {
  if (!runTerminal || runTerminal.exitStatus !== undefined) {
    runTerminal = vscode.window.createTerminal({ name: "Jian Run", cwd });
  }
  runTerminal.show(true);
  const quote = (s) => `"${s.replace(/"/g, '\\"')}"`;
  const extra = localeFile ? ` --locale-file ${quote(localeFile)}` : "";
  const cmd =
    process.platform === "win32"
      ? `& ${quote(binary)} run --lang ${lang}${extra} ${quote(filePath)}`
      : `${quote(binary)} run --lang ${lang}${extra} ${quote(filePath)}`;
  runTerminal.sendText(cmd, true);
}

/**
 * v0.2.0 轻量级内联运行适配器（支持 F5 与 launch.json 配置运行）。
 * 说明：源码级断点、单步与状态机/协程帧检查规划于路线图 Step 7 (v0.8.0) DAP 正式落地。
 */
class JianRunDebugAdapter {
  /**
   * @param {vscode.ExtensionContext} context
   * @param {vscode.OutputChannel} log
   */
  constructor(context, log) {
    this.context = context;
    this.log = log;
    this.emitter = new vscode.EventEmitter();
    this.onDidSendMessage = this.emitter.event;
    this.seq = 1;
    this.child = null;
    this.sawBreakpoints = false;
  }

  sendResponse(req, body) {
    this.emitter.fire({
      seq: this.seq++,
      type: "response",
      request_seq: req.seq,
      success: true,
      command: req.command,
      body: body || {},
    });
  }

  sendEvent(event, body) {
    this.emitter.fire({
      seq: this.seq++,
      type: "event",
      event,
      body: body || {},
    });
  }

  output(text, category = "console") {
    this.sendEvent("output", { category, output: text });
  }

  handleMessage(msg) {
    if (msg.type !== "request") {
      return;
    }
    switch (msg.command) {
      case "initialize": {
        this.sendResponse(msg, {
          supportsConfigurationDoneRequest: true,
          supportsTerminateRequest: true,
        });
        this.sendEvent("initialized");
        break;
      }
      case "setBreakpoints": {
        const bps = (msg.arguments && msg.arguments.breakpoints) || [];
        if (bps.length > 0) {
          this.sawBreakpoints = true;
        }
        this.sendResponse(msg, {
          breakpoints: bps.map((bp) => ({
            verified: false,
            line: bp.line,
            message: "v0.2.0 当前为运行模式，真实断点调试规划于路线图 Step 7 (v0.8.0)",
          })),
        });
        break;
      }
      case "configurationDone": {
        this.sendResponse(msg);
        break;
      }
      case "threads": {
        this.sendResponse(msg, {
          threads: [{ id: 1, name: "jian-main" }],
        });
        break;
      }
      case "launch": {
        this.sendResponse(msg);
        this.startRun(msg.arguments || {});
        break;
      }
      case "terminate":
      case "disconnect": {
        this.killChild();
        this.sendResponse(msg);
        this.sendEvent("terminated");
        break;
      }
      default: {
        this.sendResponse(msg, {});
        break;
      }
    }
  }

  /** @param {any} args */
  startRun(args) {
    const binary = resolveJianBinary(this.context);
    const cfg = vscode.workspace.getConfiguration("jian");
    const lang = args.lang || cfg.get("lang") || "zh";
    const localeFile = (args.localeFile ?? cfg.get("localeFile") ?? "").trim();
    const program = args.program;
    const cwd = args.cwd || path.dirname(program);
    const consoleMode = args.console || "debugConsole";

    if (this.sawBreakpoints) {
      this.output(
        "[Jian] 提示：当前 v0.2.0 F5 为运行模式，真实断点单步调试规划于 Step 7 (v0.8.0) DAP。\n",
        "console"
      );
    }

    if (consoleMode === "integratedTerminal") {
      runInIntegratedTerminal(binary, program, lang, localeFile, cwd);
      this.sendEvent("exited", { exitCode: 0 });
      this.sendEvent("terminated");
      return;
    }

    const runArgs = ["run", "--lang", lang];
    if (localeFile) {
      runArgs.push("--locale-file", localeFile);
    }
    runArgs.push(program);

    this.output(`[Jian] 运行: ${path.basename(program)}\n`, "console");
    this.child = cp.spawn(binary, runArgs, { cwd, stdio: ["ignore", "pipe", "pipe"] });

    this.child.stdout.on("data", (chunk) => {
      this.output(chunk.toString("utf8"), "stdout");
    });
    this.child.stderr.on("data", (chunk) => {
      this.output(chunk.toString("utf8"), "stderr");
    });
    this.child.on("error", (err) => {
      this.output(`[Jian] 启动失败 (${binary}): ${err.message}\n`, "stderr");
      this.sendEvent("exited", { exitCode: 1 });
      this.sendEvent("terminated");
    });
    this.child.on("close", (code) => {
      const exitCode = typeof code === "number" ? code : 1;
      this.output(`\n[Jian] 程序已退出，退出码: ${exitCode}\n`, "console");
      this.child = null;
      this.sendEvent("exited", { exitCode });
      this.sendEvent("terminated");
    });
  }

  killChild() {
    if (this.child) {
      try {
        this.child.kill();
      } catch {
        // 忽略已结束子进程
      }
      this.child = null;
    }
  }

  dispose() {
    this.killChild();
    this.emitter.dispose();
  }
}

async function deactivate() {
  if (client) {
    await client.stop();
    client = null;
  }
}

module.exports = { activate, deactivate };
