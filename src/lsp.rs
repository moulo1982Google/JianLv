//! 简律 (Jian) 零依赖内置语言服务器 (LSP over stdio JSON-RPC 2.0)。
//!
//! 职责：
//! - 通过标准输入/输出遵循 `Content-Length` 帧协议与编辑器（如 VS Code）通信；
//! - 复用 `crate::check_source` 与多语言诊断配置表，实时推送诊断（红/黄波浪线与修复建议）；
//! - 提供基础文档大纲 (`documentSymbol`)、悬停提示 (`hover`)、跳转定义 (`definition`) 与补全 (`completion`)。

use crate::ast::{
    Block, EffectDecl, ElseBranch, Expr, ExprKind, FnDecl, Item, Program, StateMachineDecl, Stmt,
    TypeRef,
};
use crate::diag::{Diagnostic, Severity, Span};
use crate::i18n::{Locale, MessageCatalog};
use crate::pkg::{self, ResolveOptions};
use crate::project_check::{self, ProjectCheckOutput};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// 启动标准 stdio LSP 主循环，返回建议进程退出码（0 正常，1 异常退出）。
pub fn run_stdio(catalog: &MessageCatalog, locale: Locale) -> io::Result<i32> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut server = LspServer::new(catalog, locale);
    server.serve(&mut reader, &mut writer)
}

/// 内存态 LSP 会话服务器（便于在单元测试中直接用内存流驱动验证）。
pub struct LspServer<'a> {
    catalog: &'a MessageCatalog,
    locale: Locale,
    docs: HashMap<String, String>,
    shutdown_requested: bool,
}

impl<'a> LspServer<'a> {
    pub fn new(catalog: &'a MessageCatalog, locale: Locale) -> Self {
        Self {
            catalog,
            locale,
            docs: HashMap::new(),
            shutdown_requested: false,
        }
    }

    /// 持续读取并处理 LSP JSON-RPC 消息直到收到 `exit` 或输入流结束。
    pub fn serve<R: BufRead, W: Write>(&mut self, reader: &mut R, writer: &mut W) -> io::Result<i32> {
        while let Some(payload) = read_lsp_message(reader)? {
            let Ok(msg) = parse_json(&payload) else {
                continue;
            };
            let Some(method) = msg.get_str("method") else {
                continue;
            };
            let id = msg.get("id");
            let params = msg.get("params");

            match method {
                "initialize" => {
                    if let Some(req_id) = id {
                        let result = format!(
                            concat!(
                                "{{\"capabilities\":{{",
                                "\"textDocumentSync\":1,",
                                "\"hoverProvider\":true,",
                                "\"definitionProvider\":true,",
                                "\"documentSymbolProvider\":true,",
                                "\"completionProvider\":{{\"triggerCharacters\":[\".\",\":\"]}}",
                                "}},\"serverInfo\":{{\"name\":\"jian-lsp\",\"version\":\"{}\"}}}}"
                            ),
                            env!("CARGO_PKG_VERSION")
                        );
                        write_response(writer, req_id, &result)?;
                    }
                }
                "initialized" => {}
                "shutdown" => {
                    self.shutdown_requested = true;
                    if let Some(req_id) = id {
                        write_response(writer, req_id, "null")?;
                    }
                }
                "exit" => {
                    return Ok(if self.shutdown_requested { 0 } else { 1 });
                }
                "textDocument/didOpen" => {
                    if let Some(td) = params.and_then(|p| p.get("textDocument")) {
                        if let (Some(uri), Some(text)) = (td.get_str("uri"), td.get_str("text")) {
                            let uri_owned = uri.to_string();
                            self.docs.insert(uri_owned.clone(), text.to_string());
                            self.publish_diagnostics(writer, &uri_owned)?;
                        }
                    }
                }
                "textDocument/didChange" => {
                    if let Some(p) = params {
                        let uri = p.get("textDocument").and_then(|t| t.get_str("uri"));
                        let text = p
                            .get("contentChanges")
                            .and_then(|c| c.as_array())
                            .and_then(|arr| arr.last())
                            .and_then(|item| item.get_str("text"));
                        if let (Some(uri), Some(text)) = (uri, text) {
                            let uri_owned = uri.to_string();
                            self.docs.insert(uri_owned.clone(), text.to_string());
                            self.publish_diagnostics(writer, &uri_owned)?;
                        }
                    }
                }
                "textDocument/didSave" => {
                    if let Some(p) = params {
                        let uri = p.get("textDocument").and_then(|t| t.get_str("uri"));
                        if let Some(uri) = uri {
                            let uri_owned = uri.to_string();
                            if let Some(text) = p.get_str("text") {
                                self.docs.insert(uri_owned.clone(), text.to_string());
                            }
                            self.publish_diagnostics(writer, &uri_owned)?;
                        }
                    }
                }
                "textDocument/didClose" => {
                    if let Some(uri) = params
                        .and_then(|p| p.get("textDocument"))
                        .and_then(|t| t.get_str("uri"))
                    {
                        self.docs.remove(uri);
                        let notif = format!(
                            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":{},\"diagnostics\":[]}}}}",
                            json_quote(uri)
                        );
                        write_lsp_message(writer, &notif)?;
                    }
                }
                "textDocument/documentSymbol" => {
                    if let Some(req_id) = id {
                        let uri = params
                            .and_then(|p| p.get("textDocument"))
                            .and_then(|t| t.get_str("uri"));
                        let result = uri
                            .and_then(|u| self.docs.get(u).map(|src| (u, src)))
                            .map(|(u, src)| self.build_document_symbols(u, src))
                            .unwrap_or_else(|| "[]".to_string());
                        write_response(writer, req_id, &result)?;
                    }
                }
                "textDocument/hover" => {
                    if let Some(req_id) = id {
                        let result = self
                            .handle_hover(params)
                            .unwrap_or_else(|| "null".to_string());
                        write_response(writer, req_id, &result)?;
                    }
                }
                "textDocument/definition" => {
                    if let Some(req_id) = id {
                        let result = self
                            .handle_definition(params)
                            .unwrap_or_else(|| "null".to_string());
                        write_response(writer, req_id, &result)?;
                    }
                }
                "textDocument/completion" => {
                    if let Some(req_id) = id {
                        let result = self.handle_completion(params);
                        write_response(writer, req_id, &result)?;
                    }
                }
                _ => {
                    // 忽略未知通知；若为带 id 的未知请求则返回 MethodNotFound。
                    if let Some(req_id) = id {
                        let err = format!(
                            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32601,\"message\":\"method not found\"}}}}",
                            req_id.to_json_raw()
                        );
                        write_lsp_message(writer, &err)?;
                    }
                }
            }
        }
        Ok(0)
    }

    /// 若文档位于含 `Jian.toml` 的工程内，结合内存缓冲覆盖磁盘源码执行离线工程级语义检查（禁止 LSP 敲键同步联网拉取 Git）。
    fn check_uri_in_project(&self, uri: &str) -> Option<(PathBuf, ProjectCheckOutput)> {
        let fs_path = uri_to_fs_path(uri)?;
        let manifest = pkg::find_nearest_manifest(&fs_path)?;
        let opts = ResolveOptions {
            offline: true,
            ..ResolveOptions::default()
        };
        let mut graph = pkg::resolve_package_graph(&manifest, &opts).ok()?;
        // 将当前打开但尚未存盘的缓冲区覆盖到包图对应模块
        for (doc_uri, doc_src) in &self.docs {
            if let Some(doc_path) = uri_to_fs_path(doc_uri) {
                let norm_doc = norm_path_cmp(&doc_path);
                for p in &mut graph.packages {
                    for m in &mut p.modules {
                        if norm_path_cmp(&m.abs_path) == norm_doc {
                            m.source = doc_src.clone();
                        }
                    }
                }
            }
        }
        let out = project_check::check_project_graph(graph, &opts);
        Some((fs_path, out))
    }

    fn publish_diagnostics<W: Write>(&self, writer: &mut W, uri: &str) -> io::Result<()> {
        let Some(src) = self.docs.get(uri) else {
            return Ok(());
        };
        if let Some((fs_path, proj_out)) = self.check_uri_in_project(uri) {
            let norm_cur = norm_path_cmp(&fs_path);
            let emit_for = |writer: &mut W, target_uri: &str, target_src: &str, target_norm: &str| -> io::Result<()> {
                let mut items = String::from("[");
                let mut first = true;
                for diag in &proj_out.diagnostics {
                    if norm_path_cmp(Path::new(&diag.file)) != target_norm {
                        continue;
                    }
                    if !first {
                        items.push(',');
                    }
                    first = false;
                    items.push_str(&format_lsp_diagnostic(diag, target_src, self.catalog));
                }
                items.push(']');
                let notif = format!(
                    "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":{},\"diagnostics\":{}}}}}",
                    json_quote(target_uri),
                    items
                );
                write_lsp_message(writer, &notif)
            };

            emit_for(writer, uri, src, &norm_cur)?;
            // 同步刷新同一工程下其他已打开文档的跨文件诊断
            let proj_paths: std::collections::HashSet<String> = proj_out
                .modules
                .iter()
                .map(|m| norm_path_cmp(&m.abs_path))
                .collect();
            let mut other_uris: Vec<&String> = self.docs.keys().filter(|u| u.as_str() != uri).collect();
            other_uris.sort();
            for other_uri in other_uris {
                if let (Some(other_src), Some(other_fs)) =
                    (self.docs.get(other_uri), uri_to_fs_path(other_uri))
                {
                    let other_norm = norm_path_cmp(&other_fs);
                    if proj_paths.contains(&other_norm) {
                        emit_for(writer, other_uri, other_src, &other_norm)?;
                    }
                }
            }
            return Ok(());
        }

        let display_file = uri_to_display_name(uri);
        let base_dir = uri_to_fs_path(uri).map(|p| {
            let par = p.parent().unwrap_or_else(|| Path::new("."));
            if par.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                par.to_path_buf()
            }
        });
        let diags =
            crate::check_source_with_base_dir(&display_file, src, base_dir.as_deref()).diagnostics;
        let mut items = String::from("[");
        for (idx, diag) in diags.iter().enumerate() {
            if idx > 0 {
                items.push(',');
            }
            items.push_str(&format_lsp_diagnostic(diag, src, self.catalog));
        }
        items.push(']');

        let notif = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":{},\"diagnostics\":{}}}}}",
            json_quote(uri),
            items
        );
        write_lsp_message(writer, &notif)
    }

    fn build_document_symbols(&self, uri: &str, src: &str) -> String {
        let display = uri_to_display_name(uri);
        let prog = crate::parse_source_lossy(&display, src);

        let mut buf = String::from("[");
        for (i, item) in prog.items.iter().enumerate() {
            if i > 0 {
                buf.push(',');
            }
            match item {
                Item::Fn(f) => {
                    let detail = format_fn_signature(f);
                    let range = span_to_lsp_range(f.span, src);
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":{},\"kind\":12,\"range\":{},\"selectionRange\":{}}}",
                        json_quote(&f.name),
                        json_quote(&detail),
                        range,
                        range
                    ));
                }
                Item::Effect(e) => {
                    let range = span_to_lsp_range(e.span, src);
                    let mut children = String::from("[");
                    for (mi, m) in e.methods.iter().enumerate() {
                        if mi > 0 {
                            children.push(',');
                        }
                        let mrange = span_to_lsp_range(m.span, src);
                        let mdetail = format!("-> {}", m.ret_ty);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":6,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&m.name),
                            json_quote(&mdetail),
                            mrange,
                            mrange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"effect\",\"kind\":11,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&e.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::StateMachine(sm) => {
                    let range = span_to_lsp_range(sm.span, src);
                    let mut children = String::from("[");
                    let mut first_child = true;
                    for st in &sm.states {
                        if !first_child {
                            children.push(',');
                        }
                        first_child = false;
                        let srange = span_to_lsp_range(st.span, src);
                        let tag = if st.is_initial {
                            "initial state"
                        } else if st.is_terminal {
                            "terminal state"
                        } else {
                            "state"
                        };
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":23,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&st.name),
                            json_quote(tag),
                            srange,
                            srange
                        ));
                    }
                    for ev in &sm.events {
                        if !first_child {
                            children.push(',');
                        }
                        first_child = false;
                        let erange = span_to_lsp_range(ev.span, src);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":\"event\",\"kind\":24,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&ev.name),
                            erange,
                            erange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"state machine\",\"kind\":10,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&sm.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::Struct(s) => {
                    let range = span_to_lsp_range(s.span, src);
                    let mut children = String::from("[");
                    for (fi, f) in s.fields.iter().enumerate() {
                        if fi > 0 {
                            children.push(',');
                        }
                        let frange = span_to_lsp_range(f.span, src);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":8,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&f.name),
                            json_quote(&f.ty.to_string()),
                            frange,
                            frange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"struct\",\"kind\":23,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&s.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::StateBlock(sb) => {
                    let range = span_to_lsp_range(sb.span, src);
                    let mut children = String::from("[");
                    for (fi, f) in sb.fields.iter().enumerate() {
                        if fi > 0 {
                            children.push(',');
                        }
                        let frange = span_to_lsp_range(f.span, src);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":8,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&f.name),
                            json_quote(&f.ty.to_string()),
                            frange,
                            frange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"state\",\"kind\":23,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&sb.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::Enum(e) => {
                    let range = span_to_lsp_range(e.span, src);
                    let mut children = String::from("[");
                    for (vi, v) in e.variants.iter().enumerate() {
                        if vi > 0 {
                            children.push(',');
                        }
                        let vrange = span_to_lsp_range(v.span, src);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":\"variant\",\"kind\":22,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&v.name),
                            vrange,
                            vrange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"enum\",\"kind\":10,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&e.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::Unit(u) => {
                    let range = span_to_lsp_range(u.span, src);
                    let detail = format!("Fixed<scale = {}>", u.scale);
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":{},\"kind\":25,\"range\":{},\"selectionRange\":{}}}",
                        json_quote(&u.name),
                        json_quote(&detail),
                        range,
                        range
                    ));
                }
                Item::Const(c) => {
                    let range = span_to_lsp_range(c.span, src);
                    let detail = format!("const: {}", c.ty);
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":{},\"kind\":14,\"range\":{},\"selectionRange\":{}}}",
                        json_quote(&c.name),
                        json_quote(&detail),
                        range,
                        range
                    ));
                }
                Item::Trait(t) => {
                    let range = span_to_lsp_range(t.span, src);
                    let mut children = String::from("[");
                    let mut first = true;
                    for a in &t.assoc_types {
                        if !first {
                            children.push(',');
                        }
                        first = false;
                        let arange = span_to_lsp_range(a.span, src);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":\"type\",\"kind\":26,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&a.name),
                            arange,
                            arange
                        ));
                    }
                    for m in &t.methods {
                        if !first {
                            children.push(',');
                        }
                        first = false;
                        let mrange = span_to_lsp_range(m.span, src);
                        let mdetail = format!("-> {}", m.ret_ty);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":6,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&m.name),
                            json_quote(&mdetail),
                            mrange,
                            mrange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"trait\",\"kind\":11,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&t.name),
                        range,
                        range,
                        children
                    ));
                }
                Item::Impl(im) => {
                    let range = span_to_lsp_range(im.span, src);
                    let mut children = String::from("[");
                    for (mi, m) in im.methods.iter().enumerate() {
                        if mi > 0 {
                            children.push(',');
                        }
                        let mrange = span_to_lsp_range(m.span, src);
                        let mdetail = format!("-> {}", m.ret_ty);
                        children.push_str(&format!(
                            "{{\"name\":{},\"detail\":{},\"kind\":6,\"range\":{},\"selectionRange\":{}}}",
                            json_quote(&m.name),
                            json_quote(&mdetail),
                            mrange,
                            mrange
                        ));
                    }
                    children.push(']');
                    buf.push_str(&format!(
                        "{{\"name\":{},\"detail\":\"impl\",\"kind\":5,\"range\":{},\"selectionRange\":{},\"children\":{}}}",
                        json_quote(&im.label),
                        range,
                        range,
                        children
                    ));
                }
            }
        }
        buf.push(']');
        buf
    }

    fn handle_hover(&self, params: Option<&JsonValue>) -> Option<String> {
        let (uri, line, character) = extract_doc_position(params)?;
        let src = self.docs.get(&uri)?;
        let (word, qualifier) = word_at_position(src, line, character)?;

        // 优先查询当前文档中声明的用户符号（容错恢复，含未完结语句场景）。
        let display = uri_to_display_name(&uri);
        let prog = crate::parse_source_lossy(&display, src);
        if let Some(md) = lookup_program_hover(&prog, qualifier.as_deref(), &word, self.locale) {
            return Some(format!(
                "{{\"contents\":{{\"kind\":\"markdown\",\"value\":{}}}}}",
                json_quote(&md)
            ));
        }

        // 回退至内置关键字、类型与 Console 效应说明。
        let builtin = lookup_builtin_hover(qualifier.as_deref(), &word, self.locale)?;
        Some(format!(
            "{{\"contents\":{{\"kind\":\"markdown\",\"value\":{}}}}}",
            json_quote(builtin)
        ))
    }

    fn handle_definition(&self, params: Option<&JsonValue>) -> Option<String> {
        let (uri, line, character) = extract_doc_position(params)?;
        let src = self.docs.get(&uri)?;
        let (word, qualifier) = word_at_position(src, line, character)?;
        let display = uri_to_display_name(&uri);
        let prog = crate::parse_source_lossy(&display, src);
        if let Some(target_span) = lookup_program_definition(&prog, qualifier.as_deref(), &word) {
            let range = span_to_lsp_range(target_span, src);
            return Some(format!(
                "{{\"uri\":{},\"range\":{}}}",
                json_quote(&uri),
                range
            ));
        }
        // 跨文件工程跳转定义（支持 `import pkg::a::Sym;` 及 `alias::Sym`）
        let (fs_path, proj_out) = self.check_uri_in_project(&uri)?;
        let norm_cur = norm_path_cmp(&fs_path);
        let cur_mod = proj_out
            .modules
            .iter()
            .find(|m| norm_path_cmp(&m.abs_path) == norm_cur)?;
        let target_key = if let Some(q) = qualifier.as_deref() {
            if let Some(im) = cur_mod.scope.imported_mods.get(q) {
                im.items
                    .get(&word)
                    .filter(|s| cur_mod.scope.can_access(s.pkg_id, s.mod_id, s.vis))
                    .map(|s| s.canonical_key.clone())
            } else {
                None
            }
        } else {
            cur_mod
                .scope
                .imported_syms
                .get(&word)
                .map(|s| s.canonical_key.clone())
        }?;
        let (target_path, target_span) = proj_out.symbol_defs.get(&target_key)?;
        let target_uri = path_to_file_uri(target_path);
        let target_src = self
            .docs
            .get(&target_uri)
            .cloned()
            .or_else(|| fs::read_to_string(target_path).ok())
            .unwrap_or_default();
        let range = span_to_lsp_range(*target_span, &target_src);
        Some(format!(
            "{{\"uri\":{},\"range\":{}}}",
            json_quote(&target_uri),
            range
        ))
    }

    fn handle_completion(&self, params: Option<&JsonValue>) -> String {
        let Some((uri, line, character)) = extract_doc_position(params) else {
            return "[]".to_string();
        };
        let Some(src) = self.docs.get(&uri) else {
            return "[]".to_string();
        };
        let display = uri_to_display_name(&uri);
        let prog = crate::parse_source_lossy(&display, src);

        // 检测光标前是否紧跟 `<Effect>.` 或 `<Type>::` / `<alias>::` 成员补全。
        if let Some((prefix_owner, is_colon_colon)) =
            qualifier_prefix_before_cursor(src, line, character)
        {
            if is_colon_colon {
                if let Some((fs_path, proj_out)) = self.check_uri_in_project(&uri) {
                    let norm_cur = norm_path_cmp(&fs_path);
                    if let Some(cur_mod) = proj_out
                        .modules
                        .iter()
                        .find(|m| norm_path_cmp(&m.abs_path) == norm_cur)
                    {
                        if let Some(im) = cur_mod.scope.imported_mods.get(&prefix_owner) {
                            let mut visible: Vec<(&String, &crate::checker_scope::ImportedSym)> = im
                                .items
                                .iter()
                                .filter(|(_, s)| {
                                    cur_mod.scope.can_access(s.pkg_id, s.mod_id, s.vis)
                                })
                                .collect();
                            visible.sort_by(|a, b| a.0.cmp(b.0));
                            let mut out = String::from("[");
                            for (idx, (name, sym)) in visible.iter().enumerate() {
                                if idx > 0 {
                                    out.push(',');
                                }
                                let detail = format!("{}::{name}", im.display_path);
                                let kind = match sym.kind {
                                    crate::checker_scope::SymKind::Fn => 3,
                                    crate::checker_scope::SymKind::Effect => 8,
                                    crate::checker_scope::SymKind::Enum => 13,
                                    crate::checker_scope::SymKind::Unit => 25,
                                    _ => 22,
                                };
                                out.push_str(&format!(
                                    "{{\"label\":{},\"kind\":{},\"detail\":{}}}",
                                    json_quote(name),
                                    kind,
                                    json_quote(&detail)
                                ));
                            }
                            out.push(']');
                            return out;
                        }
                    }
                }
            }
            return build_member_completions(
                &prefix_owner,
                is_colon_colon,
                &prog,
                src,
                line,
                self.locale,
            );
        }

        let mut items: Vec<(&str, u8, String)> = Vec::new();
        let keywords: &[(&str, &str, &str)] = &[
            ("pub", "公开导出可见性修饰符", "Public visibility modifier"),
            ("import", "显式导入模块或符号", "Explicitly import a module or symbol"),
            ("as", "导入重命名别名", "Import alias keyword"),
            ("module", "冷/热模块头声明词", "Cold/hot module header keyword"),
            ("hotfix", "声明热更策略模块（禁持冷态、禁高危效应）", "Declare a hotfix policy module"),
            ("reads", "声明函数所需只读冷状态视图权限列表", "Declare read-only cold state view permissions"),
            ("async", "声明异步无栈协程函数或异步效应方法", "Declare an async stackless coroutine function or effect method"),
            ("await", "直接挂起等待异步函数或异步效应调用", "Directly await an async function or async effect call"),
            ("with", "词法作用域效应处理器：`with Eff { ... } in { ... }`", "Lexically scoped effect handler: `with Eff { ... } in { ... }`"),
            ("fn", "声明函数（须显式带 uses [...]）", "Declare a function (requires explicit uses [...])"),
            ("struct", "声明纯值结构体", "Declare a value struct"),
            ("enum", "声明代数枚举类型", "Declare an algebraic enum"),
            ("unit", "声明定点量纲单位", "Declare a fixed-point unit"),
            ("match", "穷尽模式匹配表达式/语句", "Exhaustive pattern matching"),
            ("for", "有界终止循环", "Bounded terminating loop"),
            ("in", "循环范围或容器迭代器引导词", "Loop range or container iterator keyword"),
            ("mut", "声明局部可变绑定", "Mutable local binding"),
            ("break", "跳出当前有界循环", "Exit current bounded loop"),
            ("continue", "跳过本轮循环进入下一轮", "Skip to next loop iteration"),
            ("uses", "声明函数允许调用的副作用能力列表", "Declare required side-effect capabilities"),
            ("requires", "前置契约条件（须为纯 Bool 表达式）", "Precondition contract (pure Bool)"),
            ("ensures", "后置契约条件（可用 result 指代返回值）", "Postcondition contract (use `result`)"),
            ("effect", "声明外部副作用能力接口", "Declare an external effect capability"),
            ("state machine", "声明一等公民 Typestate 状态机", "Declare a first-class Typestate state machine"),
            ("initial state", "声明唯一初始状态", "Declare the unique initial state"),
            ("terminal state", "声明终态（自动拒绝一切事件）", "Declare a terminal state"),
            ("event", "声明状态机事件", "Declare a state machine event"),
            ("on", "声明状态转移规则", "Declare a state transition rule"),
            ("when", "状态转移守卫条件", "Guard predicate on a transition"),
            ("deny", "显式拒绝特定状态与事件组合", "Explicitly deny a (state, event) pair"),
            ("let", "声明显式类型局部变量", "Declare an explicitly typed local variable"),
            ("return", "显式返回函数值", "Return a value explicitly"),
        ];
        for (kw, zh_doc, en_doc) in keywords {
            let doc = if self.locale == Locale::Zh { *zh_doc } else { *en_doc };
            items.push((kw, 14, doc.to_string()));
        }

        let types: &[(&str, &str, &str)] = &[
            ("Unit", "单元类型（唯一值 `()`）", "Unit type (sole value `()`)"),
            ("Int", "64 位有符号整数（`I64` 别名）", "64-bit signed integer (`I64` alias)"),
            ("I8", "8 位有符号整数", "8-bit signed integer"),
            ("I16", "16 位有符号整数", "16-bit signed integer"),
            ("I32", "32 位有符号整数", "32-bit signed integer"),
            ("I64", "64 位有符号整数", "64-bit signed integer"),
            ("I128", "128 位有符号整数", "128-bit signed integer"),
            ("U8", "8 位无符号整数", "8-bit unsigned integer"),
            ("U16", "16 位无符号整数", "16-bit unsigned integer"),
            ("U32", "32 位无符号整数", "32-bit unsigned integer"),
            ("U64", "64 位无符号整数", "64-bit unsigned integer"),
            ("Bool", "布尔类型 (true / false)", "Boolean type"),
            ("Str", "字符串类型", "String type"),
            ("Price", "10^8 定点金融价格量纲（后缀 `_px`）", "10^8 fixed-point price unit (`_px`)"),
            ("Qty", "10^8 定点数量/手数量纲（后缀 `_qty`）", "10^8 fixed-point quantity unit (`_qty`)"),
            ("Notional", "10^8 定点名义金额量纲（后缀 `_nt`）", "10^8 fixed-point notional unit (`_nt`)"),
            ("Bps<0..=1000>", "基点精化区间类型", "Basis-points refined range type"),
            ("Option<T>", "可选值代数类型", "Optional value ADT"),
            ("Result<T, E>", "可失败结果代数类型", "Fallible result ADT"),
            ("Array<T, N>", "零堆分配栈上定长数组", "Zero-alloc fixed stack array"),
            ("Slice<T>", "非逃逸只读切片视图", "Non-escaping read-only slice view"),
            ("FixedStr<N>", "零堆分配定长 UTF-8 栈字符串", "Zero-alloc fixed UTF-8 stack string"),
            ("RingBuf<T, N>", "零堆分配定长环形缓冲", "Zero-alloc fixed ring buffer"),
            ("StateView<S>", "非逃逸只读冷状态视图", "Non-escaping read-only cold state view"),
            ("Console", "内置终端打印能力", "Built-in console output effect"),
        ];
        for (ty, zh_doc, en_doc) in types {
            let doc = if self.locale == Locale::Zh { *zh_doc } else { *en_doc };
            items.push((ty, 25, doc.to_string()));
        }

        let mut dynamic_items: Vec<(String, u8, String)> = Vec::new();
        let mut seen_labels: std::collections::HashSet<String> = std::collections::HashSet::new();
        for item in &prog.items {
            match item {
                Item::Fn(f) => {
                    if seen_labels.insert(f.name.clone()) {
                        dynamic_items.push((f.name.clone(), 3, format_fn_signature(f)));
                    }
                }
                Item::Effect(e) => {
                    if seen_labels.insert(e.name.clone()) {
                        dynamic_items.push((e.name.clone(), 8, "effect".to_string()));
                    }
                }
                Item::StateMachine(sm) => {
                    if seen_labels.insert(sm.name.clone()) {
                        dynamic_items.push((sm.name.clone(), 7, "state machine".to_string()));
                    }
                }
                Item::Struct(s) => {
                    if seen_labels.insert(s.name.clone()) {
                        dynamic_items.push((s.name.clone(), 22, "struct".to_string()));
                    }
                }
                Item::StateBlock(sb) => {
                    if seen_labels.insert(sb.name.clone()) {
                        dynamic_items.push((sb.name.clone(), 22, "state".to_string()));
                    }
                }
                Item::Enum(e) => {
                    if seen_labels.insert(e.name.clone()) {
                        dynamic_items.push((e.name.clone(), 13, "enum".to_string()));
                    }
                }
                Item::Unit(u) => {
                    if seen_labels.insert(u.name.clone()) {
                        dynamic_items.push((
                            u.name.clone(),
                            25,
                            format!("Fixed<scale = {}>", u.scale),
                        ));
                    }
                }
                Item::Const(c) => {
                    if seen_labels.insert(c.name.clone()) {
                        dynamic_items.push((c.name.clone(), 21, format!("const {}", c.ty)));
                    }
                }
                Item::Trait(t) => {
                    if seen_labels.insert(t.name.clone()) {
                        dynamic_items.push((t.name.clone(), 8, "trait".to_string()));
                    }
                }
                Item::Impl(_) => {}
            }
        }
        // 工程模式下将当前模块已导入的模块别名与可见符号一并纳入顶层补全
        if let Some((fs_path, proj_out)) = self.check_uri_in_project(&uri) {
            let norm_cur = norm_path_cmp(&fs_path);
            if let Some(cur_mod) = proj_out
                .modules
                .iter()
                .find(|m| norm_path_cmp(&m.abs_path) == norm_cur)
            {
                let mut mod_aliases: Vec<(&String, &crate::checker_scope::ImportedMod)> =
                    cur_mod.scope.imported_mods.iter().collect();
                mod_aliases.sort_by(|a, b| a.0.cmp(b.0));
                for (alias, im) in mod_aliases {
                    if seen_labels.insert(alias.clone()) {
                        dynamic_items.push((alias.clone(), 9, im.display_path.clone()));
                    }
                }
                let mut sym_names: Vec<(&String, &crate::checker_scope::ImportedSym)> =
                    cur_mod.scope.imported_syms.iter().collect();
                sym_names.sort_by(|a, b| a.0.cmp(b.0));
                for (sname, sym) in sym_names {
                    if seen_labels.insert(sname.clone()) {
                        let kind = match sym.kind {
                            crate::checker_scope::SymKind::Fn => 3,
                            crate::checker_scope::SymKind::Effect => 8,
                            crate::checker_scope::SymKind::Enum => 13,
                            crate::checker_scope::SymKind::Unit => 25,
                            crate::checker_scope::SymKind::StateMachine => 7,
                            _ => 22,
                        };
                        dynamic_items.push((sname.clone(), kind, sym.canonical_key.clone()));
                    }
                }
            }
        }

        let mut out = String::from("[");
        let mut first = true;
        for (label, kind, detail) in items {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&format!(
                "{{\"label\":{},\"kind\":{},\"detail\":{}}}",
                json_quote(label),
                kind,
                json_quote(&detail)
            ));
        }
        for (label, kind, detail) in dynamic_items {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&format!(
                "{{\"label\":{},\"kind\":{},\"detail\":{}}}",
                json_quote(&label),
                kind,
                json_quote(&detail)
            ));
        }
        out.push(']');
        out
    }
}

const STR_LITERAL_OWNER: &str = "\0str_lit";

fn build_member_completions(
    owner: &str,
    is_colon_colon: bool,
    prog: &Program,
    src: &str,
    line: usize,
    locale: Locale,
) -> String {
    let mut entries: Vec<(String, String)> = Vec::new();
    if is_colon_colon {
        for item in &prog.items {
            match item {
                Item::Enum(en) if en.name == owner => {
                    for v in &en.variants {
                        entries.push((v.name.clone(), format!("{}::{}", en.name, v.name)));
                    }
                }
                Item::StateMachine(sm) if sm.name == owner => {
                    for st in &sm.states {
                        if st.is_initial {
                            entries.push((
                                st.name.clone(),
                                format!("initial state {}::{}", sm.name, st.name),
                            ));
                        }
                    }
                    entries.push(("Event".to_string(), format!("{}::Event", sm.name)));
                    entries.push(("Error".to_string(), format!("{}::Error", sm.name)));
                }
                Item::Unit(u) if u.name == owner => {
                    entries.push((
                        "from_raw".to_string(),
                        format!("fn from_raw(raw: I64) -> {}", u.name),
                    ));
                    entries.push((
                        "from_int".to_string(),
                        format!("fn from_int(v: I64) -> Option<{}>", u.name),
                    ));
                }
                _ => {}
            }
        }
        match owner {
            "Price" | "Qty" | "Notional" => {
                entries.push(("from_raw".to_string(), format!("fn from_raw(raw: I64) -> {owner}")));
                entries.push((
                    "from_int".to_string(),
                    format!("fn from_int(v: I64) -> Option<{owner}>"),
                ));
            }
            "Option" => {
                entries.push(("Some".to_string(), "Option::Some(v)".to_string()));
                entries.push(("None".to_string(), "Option::None".to_string()));
            }
            "Result" => {
                entries.push(("Ok".to_string(), "Result::Ok(v)".to_string()));
                entries.push(("Err".to_string(), "Result::Err(e)".to_string()));
            }
            "FixedStr" => {
                entries.push(("empty".to_string(), "fn empty() -> FixedStr<N>".to_string()));
                entries.push((
                    "from_str".to_string(),
                    "fn from_str(s: Str) -> Option<FixedStr<N>>".to_string(),
                ));
                entries.push((
                    "from_ascii".to_string(),
                    "fn from_ascii(bytes: Slice<U8>) -> Option<FixedStr<N>>".to_string(),
                ));
            }
            "RingBuf" => {
                entries.push(("new".to_string(), "fn new() -> RingBuf<T, N>".to_string()));
            }
            "Int" | "I8" | "I16" | "I32" | "I64" | "I128" | "U8" | "U16" | "U32" | "U64" => {
                entries.push(("from".to_string(), format!("fn from(x) -> {owner}")));
                entries.push((
                    "try_from".to_string(),
                    format!("fn try_from(x) -> Option<{owner}>"),
                ));
            }
            _ => {}
        }
    } else if owner == "Console" {
        let println_doc = if locale == Locale::Zh {
            "fn println(msg: Str) -> Int（打印一行文本）"
        } else {
            "fn println(msg: Str) -> Int (print line)"
        };
        let print_doc = if locale == Locale::Zh {
            "fn print(msg: Str) -> Int（打印不换行文本）"
        } else {
            "fn print(msg: Str) -> Int (print without newline)"
        };
        entries.push(("println".to_string(), println_doc.to_string()));
        entries.push(("print".to_string(), print_doc.to_string()));
    } else if owner == "Fs" {
        for (m, sig) in [
            ("read_text", "fn read_text(path: Str) -> Result<Str, Str>"),
            ("write_text_atomic", "fn write_text_atomic(path: Str, contents: Str) -> Result<Unit, Str>"),
            ("exists", "fn exists(path: Str) -> Bool"),
            ("is_dir", "fn is_dir(path: Str) -> Bool"),
            ("mkdir_all", "fn mkdir_all(path: Str) -> Result<Unit, Str>"),
            ("rename", "fn rename(from: Str, to: Str) -> Result<Unit, Str>"),
            ("remove_file", "fn remove_file(path: Str) -> Result<Unit, Str>"),
            ("list_dir", "fn list_dir(path: Str) -> Result<Str, Str>"),
            ("file_size", "fn file_size(path: Str) -> Result<U64, Str>"),
            ("mtime_ms", "fn mtime_ms(path: Str) -> Result<I64, Str>"),
            ("sha256", "fn sha256(path: Str) -> Result<Str, Str>"),
            ("read_head_hex", "fn read_head_hex(path: Str, max_bytes: U64) -> Result<Str, Str>"),
            ("cwd", "fn cwd() -> Result<Str, Str>"),
            ("respond_http_file", "fn respond_http_file(req_id: U64, status: U16, content_type: Str, path: Str) -> Result<Unit, Str>"),
        ] {
            entries.push((m.to_string(), sig.to_string()));
        }
    } else if owner == "Http" {
        for (m, sig) in [
            ("bind", "fn bind(addr: Str) -> Result<U64, Str>"),
            ("local_port", "fn local_port(sid: U64) -> Result<U16, Str>"),
            ("next_req", "async fn next_req(sid: U64) -> Result<HttpReq, Str>"),
            ("respond", "fn respond(req_id: U64, status: U16, body: Str) -> Result<Unit, Str>"),
            ("respond_with_type", "fn respond_with_type(req_id: U64, status: U16, content_type: Str, body: Str) -> Result<Unit, Str>"),
            ("close", "fn close(sid: U64) -> Unit"),
        ] {
            entries.push((m.to_string(), sig.to_string()));
        }
    } else if owner == "Process" {
        entries.push(("spawn".to_string(), "fn spawn(cmd: Str, arg: Str) -> Result<I64, Str>".to_string()));
        entries.push(("spawn_detached".to_string(), "fn spawn_detached(cmd: Str, arg: Str) -> Result<I64, Str>".to_string()));
    } else if owner == STR_LITERAL_OWNER || is_str_receiver_ident(owner, prog, src, line) {
        for (m, sig) in [
            ("len", "fn len(self) -> U64"),
            ("is_empty", "fn is_empty(self) -> Bool"),
            ("starts_with", "fn starts_with(self, prefix: Str) -> Bool"),
            ("ends_with", "fn ends_with(self, suffix: Str) -> Bool"),
            ("contains", "fn contains(self, needle: Str) -> Bool"),
            ("strip_prefix", "fn strip_prefix(self, prefix: Str) -> Option<Str>"),
            ("strip_suffix", "fn strip_suffix(self, suffix: Str) -> Option<Str>"),
            ("trim", "fn trim(self) -> Str"),
            ("index_of", "fn index_of(self, needle: Str) -> Option<U64>"),
            ("byte_at", "fn byte_at(self, idx: U64) -> Option<U8>"),
            ("slice_bytes", "fn slice_bytes(self, start: U64, end: U64) -> Option<Str>"),
            ("replace", "fn replace(self, from: Str, to: Str) -> Str"),
        ] {
            entries.push((m.to_string(), sig.to_string()));
        }
    } else {
        for item in &prog.items {
            if let Item::Effect(eff) = item {
                if eff.name == owner {
                    for m in &eff.methods {
                        let params: Vec<String> = m
                            .params
                            .iter()
                            .map(|pr| format!("{}: {}", pr.name, pr.ty))
                            .collect();
                        entries.push((
                            m.name.clone(),
                            format!("fn {}({}) -> {}", m.name, params.join(", "), m.ret_ty),
                        ));
                    }
                }
            }
        }
    }

    let mut out = String::from("[");
    for (idx, (label, detail)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"label\":{},\"kind\":2,\"detail\":{}}}",
            json_quote(label),
            json_quote(detail)
        ));
    }
    out.push(']');
    out
}

/// 递归检测语句切片中是否将 `ident` 绑定为 `Str` 类型。
fn stmts_have_str_binding(stmts: &[Stmt], ident: &str) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name: Some(n), ty, .. } if n == ident && matches!(ty, TypeRef::Str) => {
                return true;
            }
            Stmt::If(if_node) => {
                if block_has_str_binding(&if_node.then_block, ident) {
                    return true;
                }
                let mut cur = if_node.else_branch.as_deref();
                while let Some(br) = cur {
                    match br {
                        ElseBranch::Block(b) => {
                            if block_has_str_binding(b, ident) {
                                return true;
                            }
                            break;
                        }
                        ElseBranch::ElseIf(ei) => {
                            if block_has_str_binding(&ei.then_block, ident) {
                                return true;
                            }
                            cur = ei.else_branch.as_deref();
                        }
                    }
                }
            }
            Stmt::Match { arms, .. } => {
                for arm in arms {
                    if expr_has_str_binding(&arm.body, ident) {
                        return true;
                    }
                }
            }
            Stmt::ForRange { body, .. } | Stmt::ForIter { body, .. }
                if block_has_str_binding(body, ident) =>
            {
                return true;
            }
            Stmt::Expr { value, .. } | Stmt::Return { value, .. }
                if expr_has_str_binding(value, ident) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// 递归检测代码块中是否将 `ident` 绑定为 `Str` 类型。
fn block_has_str_binding(block: &Block, ident: &str) -> bool {
    if stmts_have_str_binding(&block.stmts, ident) {
        return true;
    }
    if let Some(tail) = &block.tail {
        if expr_has_str_binding(tail, ident) {
            return true;
        }
    }
    false
}

fn expr_has_str_binding(expr: &Expr, ident: &str) -> bool {
    match &expr.kind {
        ExprKind::Block(b) => block_has_str_binding(b, ident),
        ExprKind::With(w) => block_has_str_binding(&w.body, ident),
        _ => false,
    }
}

/// 判断光标前点访问接收者标识符是否为 `Str` 类型（覆盖常量、函数形参、局部变量、`HttpReq`/结构体 `Str` 字段及未闭合行词法兜底）。
fn is_str_receiver_ident(owner: &str, prog: &Program, src: &str, cursor_line: usize) -> bool {
    if owner == "Str" || owner.is_empty() {
        return false;
    }
    // 1. AST 顶层常量、结构体/冷态 Str 字段及函数形参/局部 let 绑定
    for item in &prog.items {
        match item {
            Item::Const(c) if c.name == owner && matches!(c.ty, TypeRef::Str) => return true,
            Item::Struct(st) => {
                if st
                    .fields
                    .iter()
                    .any(|f| f.name == owner && matches!(f.ty, TypeRef::Str))
                {
                    return true;
                }
            }
            Item::StateBlock(sb) => {
                if sb
                    .fields
                    .iter()
                    .any(|f| f.name == owner && matches!(f.ty, TypeRef::Str))
                {
                    return true;
                }
            }
            Item::Fn(f) => {
                if f.params
                    .iter()
                    .any(|p| p.name == owner && matches!(p.ty, TypeRef::Str))
                {
                    return true;
                }
                if stmts_have_str_binding(&f.body, owner) {
                    return true;
                }
            }
            _ => {}
        }
    }
    // 2. 内置 `HttpReq` 的三个 `Str` 字段（如 `req.path.` / `req.method.` / `req.body.`）
    if matches!(owner, "path" | "method" | "body")
        && src
            .lines()
            .nth(cursor_line)
            .is_some_and(|l| l.contains(&format!(".{owner}.")))
    {
        return true;
    }
    // 3. 编辑中途语法未闭合时的轻量词法兜底（向上扫描当前行及之前声明中的 `<owner>: Str`）
    for raw_line in src.lines().take(cursor_line.saturating_add(1)) {
        let code = raw_line.split("//").next().unwrap_or("");
        let mut rest = code;
        while let Some(idx) = rest.find(owner) {
            let left_ok = idx == 0
                || !is_ident_char(rest[..idx].chars().next_back().unwrap_or(' '));
            let after = &rest[idx + owner.len()..];
            if left_ok {
                if let Some(after_colon) = after.trim_start().strip_prefix(':') {
                    let ty_tok: String = after_colon
                        .trim_start()
                        .chars()
                        .take_while(|&c| is_ident_char(c))
                        .collect();
                    if ty_tok == "Str" {
                        return true;
                    }
                }
            }
            rest = &rest[idx + owner.len()..];
        }
    }
    false
}

fn format_fn_signature(f: &FnDecl) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| format!("{}: {}", p.name, p.ty))
        .collect();
    let effs: Vec<String> = f.effects.iter().map(|(e, _)| e.join("::")).collect();
    let prefix = if f.is_async { "async fn" } else { "fn" };
    if f.reads.is_empty() {
        format!(
            "{prefix} {}({}) -> {} uses [{}]",
            f.name,
            params.join(", "),
            f.ret_ty,
            effs.join(", ")
        )
    } else {
        let reads: Vec<String> = f.reads.iter().map(|(r, _)| r.join("::")).collect();
        format!(
            "{prefix} {}({}) -> {} reads [{}] uses [{}]",
            f.name,
            params.join(", "),
            f.ret_ty,
            reads.join(", "),
            effs.join(", ")
        )
    }
}

fn format_effect_doc(e: &EffectDecl) -> String {
    let mut lines = vec![format!("```jian\neffect {} {{", e.name)];
    for m in &e.methods {
        let params: Vec<String> = m
            .params
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty))
            .collect();
        let mp = if m.is_async { "async fn" } else { "fn" };
        lines.push(format!("    {mp} {}({}) -> {};", m.name, params.join(", "), m.ret_ty));
    }
    lines.push("}\n```".to_string());
    lines.join("\n")
}

fn format_sm_doc(sm: &StateMachineDecl, locale: Locale) -> String {
    let states: Vec<&str> = sm.states.iter().map(|s| s.name.as_str()).collect();
    let events: Vec<&str> = sm.events.iter().map(|e| e.name.as_str()).collect();
    if locale == Locale::Zh {
        format!(
            "```jian\nstate machine {}\n```\n- 状态：{}\n- 事件：{}",
            sm.name,
            states.join(", "),
            events.join(", ")
        )
    } else {
        format!(
            "```jian\nstate machine {}\n```\n- States: {}\n- Events: {}",
            sm.name,
            states.join(", "),
            events.join(", ")
        )
    }
}

fn lookup_program_hover(
    prog: &Program,
    qualifier: Option<&str>,
    word: &str,
    locale: Locale,
) -> Option<String> {
    if let Some(q) = qualifier {
        for item in &prog.items {
            match item {
                Item::Effect(e) if e.name == q => {
                    if let Some(m) = e.methods.iter().find(|m| m.name == word) {
                        let params: Vec<String> = m
                            .params
                            .iter()
                            .map(|p| format!("{}: {}", p.name, p.ty))
                            .collect();
                        return Some(format!(
                            "```jian\n{}.{}({}) -> {}\n```",
                            e.name,
                            m.name,
                            params.join(", "),
                            m.ret_ty
                        ));
                    }
                }
                Item::Enum(en) if en.name == q => {
                    if let Some(v) = en.variants.iter().find(|v| v.name == word) {
                        return Some(format!("```jian\n{}::{}\n```", en.name, v.name));
                    }
                }
                Item::Unit(u) if u.name == q => {
                    if word == "from_raw" {
                        return Some(format!("```jian\n{}::from_raw(raw: I64) -> {}\n```", u.name, u.name));
                    }
                    if word == "from_int" {
                        return Some(format!("```jian\n{}::from_int(v: I64) -> Option<{}>\n```", u.name, u.name));
                    }
                }
                _ => {}
            }
        }
        // 带限定符但未命中用户顶层成员时直接返回 None，严禁跌落串扰无关全局函数或状态名。
        return None;
    }

    for item in &prog.items {
        match item {
            Item::Struct(s) if s.name == word => {
                let fields: Vec<String> = s
                    .fields
                    .iter()
                    .map(|f| format!("{}: {}", f.name, f.ty))
                    .collect();
                return Some(format!("```jian\nstruct {} {{ {} }}\n```", s.name, fields.join(", ")));
            }
            Item::StateBlock(sb) if sb.name == word => {
                let fields: Vec<String> = sb
                    .fields
                    .iter()
                    .map(|f| format!("{}: {}", f.name, f.ty))
                    .collect();
                return Some(format!("```jian\nstate {} {{ {} }}\n```", sb.name, fields.join(", ")));
            }
            Item::Enum(e) if e.name == word => {
                let vs: Vec<&str> = e.variants.iter().map(|v| v.name.as_str()).collect();
                return Some(format!("```jian\nenum {} {{ {} }}\n```", e.name, vs.join(", ")));
            }
            Item::Unit(u) if u.name == word => {
                return Some(format!("```jian\nunit {} = Fixed<scale = {}>;\n```", u.name, u.scale));
            }
            Item::Const(c) if c.name == word => {
                return Some(format!("```jian\nconst {}: {};\n```", c.name, c.ty));
            }
            Item::Trait(t) if t.name == word => {
                let ms: Vec<&str> = t.methods.iter().map(|m| m.name.as_str()).collect();
                return Some(format!("```jian\ntrait {} {{ {} }}\n```", t.name, ms.join(", ")));
            }
            Item::Fn(f) if f.name == word => {
                let mut md = format!("```jian\n{}\n```", format_fn_signature(f));
                if !f.requires.is_empty() || !f.ensures.is_empty() {
                    let note = if locale == Locale::Zh {
                        format!(
                            "\n\n契约：`requires` × {}，`ensures` × {}",
                            f.requires.len(),
                            f.ensures.len()
                        )
                    } else {
                        format!(
                            "\n\nContracts: `requires` × {}, `ensures` × {}",
                            f.requires.len(),
                            f.ensures.len()
                        )
                    };
                    md.push_str(&note);
                }
                return Some(md);
            }
            Item::Effect(e) if e.name == word => return Some(format_effect_doc(e)),
            Item::StateMachine(sm) => {
                if sm.name == word {
                    return Some(format_sm_doc(sm, locale));
                }
                if let Some(st) = sm.states.iter().find(|s| s.name == word) {
                    let kind = if st.is_initial {
                        "initial state"
                    } else if st.is_terminal {
                        "terminal state"
                    } else {
                        "state"
                    };
                    let fields: Vec<String> = st
                        .fields
                        .iter()
                        .map(|f| format!("{}: {}", f.name, f.ty))
                        .collect();
                    return Some(format!(
                        "```jian\n{} {} {{ {} }}\n```",
                        kind,
                        st.name,
                        fields.join(", ")
                    ));
                }
                if let Some(ev) = sm.events.iter().find(|e| e.name == word) {
                    let fields: Vec<String> = ev
                        .fields
                        .iter()
                        .map(|f| format!("{}: {}", f.name, f.ty))
                        .collect();
                    return Some(format!(
                        "```jian\nevent {} {{ {} }}\n```",
                        ev.name,
                        fields.join(", ")
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

fn lookup_program_definition(
    prog: &Program,
    qualifier: Option<&str>,
    word: &str,
) -> Option<Span> {
    if let Some(q) = qualifier {
        for item in &prog.items {
            match item {
                Item::Effect(e) if e.name == q => {
                    if let Some(m) = e.methods.iter().find(|m| m.name == word) {
                        return Some(m.span);
                    }
                }
                Item::Enum(en) if en.name == q => {
                    if let Some(v) = en.variants.iter().find(|v| v.name == word) {
                        return Some(v.span);
                    }
                }
                Item::Unit(u) if u.name == q => {
                    return Some(u.span);
                }
                _ => {}
            }
        }
        // 带限定符未命中用户顶层定义时直接返回 None，防止 `Price::from_raw` 误跳到无关同名函数。
        return None;
    }
    for item in &prog.items {
        match item {
            Item::Struct(s) if s.name == word => return Some(s.span),
            Item::StateBlock(sb) if sb.name == word => return Some(sb.span),
            Item::Enum(e) if e.name == word => return Some(e.span),
            Item::Unit(u) if u.name == word => return Some(u.span),
            Item::Const(c) if c.name == word => return Some(c.span),
            Item::Trait(t) if t.name == word => return Some(t.span),
            Item::Fn(f) if f.name == word => return Some(f.span),
            Item::Effect(e) if e.name == word => return Some(e.span),
            Item::StateMachine(sm) => {
                if sm.name == word {
                    return Some(sm.span);
                }
                if let Some(st) = sm.states.iter().find(|s| s.name == word) {
                    return Some(st.span);
                }
                if let Some(ev) = sm.events.iter().find(|e| e.name == word) {
                    return Some(ev.span);
                }
            }
            _ => {}
        }
    }
    None
}

fn lookup_builtin_hover(qualifier: Option<&str>, word: &str, locale: Locale) -> Option<&'static str> {
    if matches!(qualifier, Some("Price" | "Qty" | "Notional")) {
        return match (word, locale) {
            ("from_raw", Locale::Zh) => Some("```jian\nfrom_raw(raw: I64) -> Fixed<scale = 8>\n```\n按底层 10^8 缩放整数直接构造定点值。"),
            ("from_raw", Locale::En) => Some("```jian\nfrom_raw(raw: I64) -> Fixed<scale = 8>\n```\nConstruct a 10^8 fixed-point value from raw scaled i64."),
            ("from_int", Locale::Zh) => Some("```jian\nfrom_int(v: I64) -> Option<Fixed<scale = 8>>\n```\n将整数乘以 10^8 缩放构造定点值，溢出返回 Option::None。"),
            ("from_int", Locale::En) => Some("```jian\nfrom_int(v: I64) -> Option<Fixed<scale = 8>>\n```\nScale an integer by 10^8, returning Option::None on overflow."),
            _ => None,
        };
    }

    if qualifier == Some("Console") {
        return match (word, locale) {
            ("println", Locale::Zh) => Some("```jian\nConsole.println(msg: Str) -> Int\n```\n内置终端能力：打印一行文本，要求调用方声明 `uses [Console]`。"),
            ("println", Locale::En) => Some("```jian\nConsole.println(msg: Str) -> Int\n```\nBuilt-in console effect: prints a line. Requires `uses [Console]`."),
            ("print", Locale::Zh) => Some("```jian\nConsole.print(msg: Str) -> Int\n```\n内置终端能力：打印不换行文本，要求调用方声明 `uses [Console]`。"),
            ("print", Locale::En) => Some("```jian\nConsole.print(msg: Str) -> Int\n```\nBuilt-in console effect: prints text without newline. Requires `uses [Console]`."),
            _ => None,
        };
    }

    if qualifier == Some("Fs") {
        return match (word, locale) {
            ("read_text", Locale::Zh) => Some("```jian\nFs.read_text(path: Str) -> Result<Str, Str>\n```\n安全读取普通 UTF-8 文本文件（上限 8 MiB，拒绝符号链接与目录）。"),
            ("read_text", Locale::En) => Some("```jian\nFs.read_text(path: Str) -> Result<Str, Str>\n```\nRead a regular UTF-8 text file up to 8 MiB (rejects symlinks and directories)."),
            ("write_text_atomic", Locale::Zh) => Some("```jian\nFs.write_text_atomic(path: Str, contents: Str) -> Result<Unit, Str>\n```\n同目录临时文件 `sync_all` + 原子 `rename` 写盘（上限 8 MiB，拒绝覆盖软链或目录）。"),
            ("write_text_atomic", Locale::En) => Some("```jian\nFs.write_text_atomic(path: Str, contents: Str) -> Result<Unit, Str>\n```\nAtomically write UTF-8 text via sibling temp file + `sync_all` + `rename` (max 8 MiB)."),
            ("exists", Locale::Zh) => Some("```jian\nFs.exists(path: Str) -> Bool\n```\n检测非软链路径是否存在（任一祖先或末端为符号链接则返回 `false`）。"),
            ("exists", Locale::En) => Some("```jian\nFs.exists(path: Str) -> Bool\n```\nCheck whether a non-symlink path exists."),
            ("is_dir", Locale::Zh) => Some("```jian\nFs.is_dir(path: Str) -> Bool\n```\n检测路径是否为真实目录（符号链接目录返回 `false`）。"),
            ("is_dir", Locale::En) => Some("```jian\nFs.is_dir(path: Str) -> Bool\n```\nCheck whether path is a real directory (returns `false` for symlinks)."),
            ("mkdir_all", Locale::Zh) => Some("```jian\nFs.mkdir_all(path: Str) -> Result<Unit, Str>\n```\n递归创建目录（拒绝经符号链接父目录穿透）。"),
            ("mkdir_all", Locale::En) => Some("```jian\nFs.mkdir_all(path: Str) -> Result<Unit, Str>\n```\nRecursively create directories (rejects symlink ancestors)."),
            ("rename", Locale::Zh) => Some("```jian\nFs.rename(from: Str, to: Str) -> Result<Unit, Str>\n```\n重命名/移动文件（拒绝源或目标为符号链接或覆写目录）。"),
            ("rename", Locale::En) => Some("```jian\nFs.rename(from: Str, to: Str) -> Result<Unit, Str>\n```\nRename/move a file (rejects symlinks and overwriting directories)."),
            ("remove_file", Locale::Zh) => Some("```jian\nFs.remove_file(path: Str) -> Result<Unit, Str>\n```\n删除普通文件（拒绝目录与符号链接）。"),
            ("remove_file", Locale::En) => Some("```jian\nFs.remove_file(path: Str) -> Result<Unit, Str>\n```\nRemove a regular file (rejects directories and symlinks)."),
            ("list_dir", Locale::Zh) => Some("```jian\nFs.list_dir(path: Str) -> Result<Str, Str>\n```\n列出目录非软链条目名，排序后输出严格 RFC 8259 JSON 数组字符串（上限 65536 条 / 8 MiB）。"),
            ("list_dir", Locale::En) => Some("```jian\nFs.list_dir(path: Str) -> Result<Str, Str>\n```\nList sorted non-symlink directory entry names as a strict RFC 8259 JSON array string."),
            ("file_size", Locale::Zh) => Some("```jian\nFs.file_size(path: Str) -> Result<U64, Str>\n```\n返回普通文件字节大小（拒绝软链与目录）。"),
            ("file_size", Locale::En) => Some("```jian\nFs.file_size(path: Str) -> Result<U64, Str>\n```\nReturn regular file size in bytes (rejects symlinks and directories)."),
            ("mtime_ms", Locale::Zh) => Some("```jian\nFs.mtime_ms(path: Str) -> Result<I64, Str>\n```\n返回普通文件修改时间相对 Unix 纪元的毫秒时间戳。"),
            ("mtime_ms", Locale::En) => Some("```jian\nFs.mtime_ms(path: Str) -> Result<I64, Str>\n```\nReturn regular file modification time in milliseconds since Unix epoch."),
            ("sha256", Locale::Zh) => Some("```jian\nFs.sha256(path: Str) -> Result<Str, Str>\n```\n分块流式计算普通文件 64 字符小写 SHA-256 十六进制摘要（恒定 64 KiB 缓冲）。"),
            ("sha256", Locale::En) => Some("```jian\nFs.sha256(path: Str) -> Result<Str, Str>\n```\nCompute streaming 64-char lowercase SHA-256 hex digest of a regular file."),
            ("read_head_hex", Locale::Zh) => Some("```jian\nFs.read_head_hex(path: Str, max_bytes: U64) -> Result<Str, Str>\n```\n读取普通文件前 `min(max_bytes, 65536)` 字节并编码为小写十六进制字符串（供解析 PNG/JPEG 头等）。"),
            ("read_head_hex", Locale::En) => Some("```jian\nFs.read_head_hex(path: Str, max_bytes: U64) -> Result<Str, Str>\n```\nRead up to `min(max_bytes, 65536)` leading bytes as lowercase hex."),
            ("cwd", Locale::Zh) => Some("```jian\nFs.cwd() -> Result<Str, Str>\n```\n返回当前工作目录路径字符串。"),
            ("cwd", Locale::En) => Some("```jian\nFs.cwd() -> Result<Str, Str>\n```\nReturn current working directory path string."),
            ("respond_http_file", Locale::Zh) => Some("```jian\nFs.respond_http_file(req_id: U64, status: U16, content_type: Str, path: Str) -> Result<Unit, Str>\n```\n零整读流式回写磁盘普通文件至 HTTP 请求（上限 64 MiB，64 KiB 分块，前置校验失败绝不消费 `req_id`）。"),
            ("respond_http_file", Locale::En) => Some("```jian\nFs.respond_http_file(req_id: U64, status: U16, content_type: Str, path: Str) -> Result<Unit, Str>\n```\nStream a regular disk file directly to an in-flight HTTP request (up to 64 MiB; pre-check errors never consume `req_id`)."),
            _ => None,
        };
    }

    if qualifier == Some("Http") {
        return match (word, locale) {
            ("bind", Locale::Zh) => Some("```jian\nHttp.bind(addr: Str) -> Result<U64, Str>\n```\n绑定本地 TCP 地址启动内置 HTTP/1.1 监听服务，返回 `server_id`。"),
            ("bind", Locale::En) => Some("```jian\nHttp.bind(addr: Str) -> Result<U64, Str>\n```\nBind a local TCP address and return an HTTP/1.1 `server_id`."),
            ("local_port", Locale::Zh) => Some("```jian\nHttp.local_port(sid: U64) -> Result<U16, Str>\n```\n查询指定 HTTP 服务实际绑定的本地端口（配合 `:0` 动态端口）。"),
            ("local_port", Locale::En) => Some("```jian\nHttp.local_port(sid: U64) -> Result<U16, Str>\n```\nQuery the actual bound local TCP port for an HTTP server."),
            ("next_req", Locale::Zh) => Some("```jian\nawait Http.next_req(sid: U64) -> Result<HttpReq, Str>\n```\n异步挂起等待下一个完整 HTTP/1.1 请求（请求头 ≤ 16 KiB，请求体 ≤ 8 MiB）。"),
            ("next_req", Locale::En) => Some("```jian\nawait Http.next_req(sid: U64) -> Result<HttpReq, Str>\n```\nAsynchronously await the next HTTP/1.1 request (headers <= 16 KiB, body <= 8 MiB)."),
            ("respond", Locale::Zh) => Some("```jian\nHttp.respond(req_id: U64, status: U16, body: Str) -> Result<Unit, Str>\n```\n以 `text/plain; charset=utf-8` 回写 HTTP 响应并关闭连接。"),
            ("respond", Locale::En) => Some("```jian\nHttp.respond(req_id: U64, status: U16, body: Str) -> Result<Unit, Str>\n```\nSend a `text/plain; charset=utf-8` HTTP response and close the connection."),
            ("respond_with_type", Locale::Zh) => Some("```jian\nHttp.respond_with_type(req_id: U64, status: U16, content_type: Str, body: Str) -> Result<Unit, Str>\n```\n以自定义 `Content-Type` 回写 HTTP 响应（严格拒止空串、CRLF 与 NUL 注入，前置校验失败不消费 `req_id`）。"),
            ("respond_with_type", Locale::En) => Some("```jian\nHttp.respond_with_type(req_id: U64, status: U16, content_type: Str, body: Str) -> Result<Unit, Str>\n```\nSend an HTTP response with custom `Content-Type` (rejects empty/CRLF/NUL without consuming `req_id`)."),
            ("close", Locale::Zh) => Some("```jian\nHttp.close(sid: U64) -> Unit\n```\n关闭 HTTP 监听服务并清理所属未完成请求。"),
            ("close", Locale::En) => Some("```jian\nHttp.close(sid: U64) -> Unit\n```\nClose an HTTP server and drop its pending in-flight requests."),
            _ => None,
        };
    }

    if qualifier == Some("Process") {
        return match (word, locale) {
            ("spawn", Locale::Zh) => Some("```jian\nProcess.spawn(cmd: Str, arg: Str) -> Result<I64, Str>\n```\n同步拉起外部子进程并等待退出码（`hotfix module` 严禁调用）。"),
            ("spawn", Locale::En) => Some("```jian\nProcess.spawn(cmd: Str, arg: Str) -> Result<I64, Str>\n```\nSynchronously spawn a child process and return its exit code (forbidden in `hotfix module`)."),
            ("spawn_detached", Locale::Zh) => Some("```jian\nProcess.spawn_detached(cmd: Str, arg: Str) -> Result<I64, Str>\n```\n非阻塞拉起后台分离进程（标准输入输出接 null，宿主定期 `try_wait` 收割防僵尸，上限 256 个；`hotfix module` 严禁调用）。"),
            ("spawn_detached", Locale::En) => Some("```jian\nProcess.spawn_detached(cmd: Str, arg: Str) -> Result<I64, Str>\n```\nNon-blockingly spawn a detached background process with null stdio and bounded reaper table (max 256; forbidden in `hotfix module`)."),
            _ => None,
        };
    }

    match (word, locale) {
        ("uses", Locale::Zh) => Some("**`uses [...]`** — 强制显式能力声明。纯函数须写 `uses []`；调用外部能力（如 `Console`）必须在列表中显式申领。"),
        ("uses", Locale::En) => Some("**`uses [...]`** — Mandatory explicit capability clause. Pure functions declare `uses []`; effectful calls require declaring the effect."),
        ("Console", Locale::Zh) => Some("**`effect Console`** — 内置标准终端输出能力，提供 `Console.println(msg: Str)` 与 `Console.print(msg: Str)`。"),
        ("Console", Locale::En) => Some("**`effect Console`** — Built-in console I/O effect providing `Console.println(msg: Str)` and `Console.print(msg: Str)`."),
        ("Price", Locale::Zh) => Some("**`Price`** — 金融价格/名义金额量纲。禁止与 `Qty` 或 `Int` 直接加减混算。"),
        ("Price", Locale::En) => Some("**`Price`** — Financial price/notional unit. Cannot be directly added/subtracted with `Qty` or `Int`."),
        ("Qty", Locale::Zh) => Some("**`Qty`** — 数量/手数量纲。仅允许与 `Qty` 加减或与 `Int` 乘除。"),
        ("Qty", Locale::En) => Some("**`Qty`** — Quantity/lot unit. Supports `Qty ± Qty` and scaling by `Int`."),
        ("Bps", Locale::Zh) => Some("**`Bps<min..=max>`** — 基点精化区间类型（`10_000 bps = 100%`），编译期静态校验范围越界。"),
        ("Bps", Locale::En) => Some("**`Bps<min..=max>`** — Basis-points refined range type (`10_000 bps = 100%`), statically range-checked at compile time."),
        ("requires", Locale::Zh) => Some("**`requires <expr>`** — 函数前置契约，必须为无副作用的 `Bool` 表达式。"),
        ("requires", Locale::En) => Some("**`requires <expr>`** — Function precondition contract; must be a pure `Bool` expression."),
        ("ensures", Locale::Zh) => Some("**`ensures <expr>`** — 函数后置契约，必须为无副作用的 `Bool` 表达式，可用 `result` 引用返回值。"),
        ("ensures", Locale::En) => Some("**`ensures <expr>`** — Function postcondition contract; must be a pure `Bool` expression (`result` binds the return value)."),
        ("state", Locale::Zh) => Some("**`state` / `state machine`** — 简律一等公民 Typestate 状态机：每个状态拥有独立字段并强制穷尽处理所有事件。"),
        ("state", Locale::En) => Some("**`state` / `state machine`** — First-class Typestate machine with per-state field isolation and exhaustive event handling."),
        ("deny", Locale::Zh) => Some("**`deny State + Event;`** — 显式声明某非终态拒绝某事件，满足状态机事件穷尽性检查。"),
        ("deny", Locale::En) => Some("**`deny State + Event;`** — Explicitly rejects an event in a non-terminal state for exhaustiveness."),
        ("async", Locale::Zh) => Some("**`async fn`** — 简律单线程有界无栈协程函数，须在调用处以 `await` 直接等待，严禁持有冷态/状态机或跨 `await` 持有 `Slice`/`StateView`。"),
        ("async", Locale::En) => Some("**`async fn`** — Bounded single-threaded stackless coroutine function; must be directly awaited and cannot hold cold state, state machines, or views/slices across `await`."),
        ("await", Locale::Zh) => Some("**`await <callee>(...)`** — Direct-Await 协程挂起表达式，严禁 `await sleep(...)`（请使用 `std::host::Timer` 事件调度）。"),
        ("await", Locale::En) => Some("**`await <callee>(...)`** — Direct-Await suspension expression; `await sleep(...)` is statically forbidden (use `std::host::Timer`)."),
        ("with", Locale::Zh) => Some("**`with <Effect> { ... } in { ... }`** — 词法作用域效应处理器：传递拦截并消除目标效应依赖，仅允许捕获不可变标量原语或 `Str`。"),
        ("with", Locale::En) => Some("**`with <Effect> { ... } in { ... }`** — Lexically scoped effect handler that discharges the target effect and only captures immutable scalars or `Str`."),
        ("Http", Locale::Zh) => Some("**`std::host::Http`** — 内置纯标准库 HTTP/1.1 宿主效应（`bind` / `local_port` / `async next_req` / `respond` / `respond_with_type` / `close`），需经 `import std::host::{ Http, HttpReq };` 导入。"),
        ("Http", Locale::En) => Some("**`std::host::Http`** — Built-in stdlib HTTP/1.1 host effect (`bind` / `local_port` / `async next_req` / `respond` / `respond_with_type` / `close`); import via `import std::host::{ Http, HttpReq };`."),
        ("Fs", Locale::Zh) => Some("**`std::host::Fs`** — 内置冷层文件系统宿主效应（`read_text` / `write_text_atomic` / `exists` / `is_dir` / `mkdir_all` / `rename` / `remove_file` / `list_dir` / `file_size` / `mtime_ms` / `sha256` / `read_head_hex` / `cwd` / `respond_http_file`），`hotfix module` 严禁调用。"),
        ("Fs", Locale::En) => Some("**`std::host::Fs`** — Built-in cold-layer filesystem host effect (`read_text` / `write_text_atomic` / `exists` / `is_dir` / `mkdir_all` / `rename` / `remove_file` / `list_dir` / `file_size` / `mtime_ms` / `sha256` / `read_head_hex` / `cwd` / `respond_http_file`); forbidden in `hotfix module`."),
        ("Process", Locale::Zh) => Some("**`std::host::Process`** — 内置冷层子进程宿主效应（`spawn` / `spawn_detached`），`hotfix module` 严禁调用。"),
        ("Process", Locale::En) => Some("**`std::host::Process`** — Built-in cold-layer process host effect (`spawn` / `spawn_detached`); forbidden in `hotfix module`."),
        ("HttpReq", Locale::Zh) => Some("**`std::host::HttpReq`** — 内置 HTTP 请求结构体：`{ req_id: U64, method: Str, path: Str, body: Str }`。"),
        ("HttpReq", Locale::En) => Some("**`std::host::HttpReq`** — Built-in HTTP request struct: `{ req_id: U64, method: Str, path: Str, body: Str }`."),
        ("Timer", Locale::Zh) => Some("**`std::host::Timer`** — 内置单线程异步定时器队列效应（`schedule_ms` / `cancel` / `async next_expired`）。"),
        ("Timer", Locale::En) => Some("**`std::host::Timer`** — Built-in single-threaded async timer effect (`schedule_ms` / `cancel` / `async next_expired`)."),
        _ => None,
    }
}

fn format_lsp_diagnostic(diag: &Diagnostic, src: &str, catalog: &MessageCatalog) -> String {
    let range = span_to_lsp_range(diag.span, src);
    let severity = match diag.severity {
        Severity::Error => 1,
        Severity::Warning => 2,
    };
    let mut message = diag.render_message(catalog);
    if let (Some(exp), Some(fnd)) = (&diag.expected, &diag.found) {
        message.push_str(&catalog.render(
            "ui.expected_found",
            &[("expected", exp.as_str()), ("found", fnd.as_str())],
        ));
    }
    if let Some(hint) = diag.render_hint(catalog) {
        message.push('\n');
        message.push_str(&catalog.render("ui.fix_hint", &[("hint", hint.as_str())]));
    }
    format!(
        "{{\"range\":{},\"severity\":{},\"code\":{},\"source\":\"jian\",\"message\":{}}}",
        range,
        severity,
        json_quote(diag.code),
        json_quote(&message)
    )
}

/// 将编译器 1-based Unicode 字符列号转换为 LSP 0-based UTF-16 代码单元区间。
fn span_to_lsp_range(span: Span, src: &str) -> String {
    let line_idx = span.line.saturating_sub(1);
    let line_text = src.lines().nth(line_idx).unwrap_or("");
    let start_col_char = span.col.saturating_sub(1);
    let end_col_char = span.end_col.max(span.col + 1).saturating_sub(1);
    let start_u16 = char_col_to_utf16(line_text, start_col_char);
    let end_u16 = char_col_to_utf16(line_text, end_col_char).max(start_u16 + 1);
    format!(
        "{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}",
        line_idx, start_u16, line_idx, end_u16
    )
}

fn char_col_to_utf16(line: &str, char_col: usize) -> usize {
    let mut u16_pos = 0usize;
    for (idx, ch) in line.chars().enumerate() {
        if idx >= char_col {
            break;
        }
        u16_pos += ch.len_utf16();
    }
    u16_pos
}

fn utf16_col_to_byte(line: &str, utf16_col: usize) -> usize {
    let mut u16_acc = 0usize;
    for (byte_idx, ch) in line.char_indices() {
        if u16_acc >= utf16_col {
            return byte_idx;
        }
        u16_acc += ch.len_utf16();
    }
    line.len()
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

/// 提取光标所在标识符，以及若存在 `Base.member` 结构则返回前缀 `Base`。
fn word_at_position(src: &str, line: usize, utf16_col: usize) -> Option<(String, Option<String>)> {
    let line_text = src.lines().nth(line)?;
    let byte_pos = utf16_col_to_byte(line_text, utf16_col);
    let bytes = line_text.as_bytes();

    // 若光标正位于标识符末尾之后一格，回退一格尝试命中该标识符。
    let mut anchor = byte_pos;
    if anchor == bytes.len() || !is_ident_char(bytes[anchor] as char) {
        if anchor > 0 && is_ident_char(bytes[anchor - 1] as char) {
            anchor -= 1;
        } else {
            return None;
        }
    }

    let mut start = anchor;
    while start > 0 && is_ident_char(bytes[start - 1] as char) {
        start -= 1;
    }
    let mut end = anchor;
    while end < bytes.len() && is_ident_char(bytes[end] as char) {
        end += 1;
    }
    let word = line_text[start..end].to_string();
    if word.is_empty() {
        return None;
    }

    let qualifier = if start >= 2 && bytes[start - 1] == b'.' {
        let q_end = start - 1;
        let mut q_start = q_end;
        while q_start > 0 && is_ident_char(bytes[q_start - 1] as char) {
            q_start -= 1;
        }
        if q_start < q_end {
            Some(line_text[q_start..q_end].to_string())
        } else {
            None
        }
    } else if start >= 3 && bytes[start - 1] == b':' && bytes[start - 2] == b':' {
        // 支持 `SessionPhase::Closed`、`Price::from_raw` 与带泛型实参的 `FixedStr<8>::from_str`
        let mut q_end = start - 2;
        if q_end > 0 && bytes[q_end - 1] == b'>' {
            let mut depth = 0usize;
            while q_end > 0 {
                q_end -= 1;
                if bytes[q_end] == b'>' {
                    depth += 1;
                } else if bytes[q_end] == b'<' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
        }
        let mut q_start = q_end;
        while q_start > 0 && is_ident_char(bytes[q_start - 1] as char) {
            q_start -= 1;
        }
        if q_start < q_end {
            Some(line_text[q_start..q_end].to_string())
        } else {
            None
        }
    } else {
        None
    };

    Some((word, qualifier))
}

/// 判断光标前是否为 `<Owner>.<前缀>` 或 `<Owner><Args?>::<前缀>` 形式，若是则返回 `(<Owner>, is_colon_colon)`。
fn qualifier_prefix_before_cursor(
    src: &str,
    line: usize,
    utf16_col: usize,
) -> Option<(String, bool)> {
    let line_text = src.lines().nth(line)?;
    let byte_pos = utf16_col_to_byte(line_text, utf16_col);
    let prefix = &line_text[..byte_pos];
    let trimmed = prefix.trim_end_matches(|c: char| is_ident_char(c));
    let (before_sep, is_colon_colon) = if let Some(b) = trimmed.strip_suffix("::") {
        (b, true)
    } else {
        let b = trimmed.strip_suffix('.')?;
        (b, false)
    };
    let bytes = before_sep.as_bytes();
    let mut end = bytes.len();
    if !is_colon_colon && end > 0 && bytes[end - 1] == b'"' {
        let mut i = end - 1;
        while i > 0 {
            i -= 1;
            if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                return Some((STR_LITERAL_OWNER.to_string(), false));
            }
        }
        return None;
    }
    if is_colon_colon && end > 0 && bytes[end - 1] == b'>' {
        let mut depth = 0usize;
        while end > 0 {
            end -= 1;
            if bytes[end] == b'>' {
                depth += 1;
            } else if bytes[end] == b'<' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
    }
    let mut start = end;
    while start > 0 && is_ident_char(bytes[start - 1] as char) {
        start -= 1;
    }
    if start < end {
        Some((before_sep[start..end].to_string(), is_colon_colon))
    } else {
        None
    }
}

fn extract_doc_position(params: Option<&JsonValue>) -> Option<(String, usize, usize)> {
    let p = params?;
    let uri = p.get("textDocument")?.get_str("uri")?.to_string();
    let pos = p.get("position")?;
    let line = pos.get_usize("line")?;
    let character = pos.get_usize("character")?;
    Some((uri, line, character))
}

fn uri_to_fs_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let mut decoded = percent_decode(rest);
    // Windows URI 形如 `file:///d:/foo/bar.jian`，剥离前导 `/` 后保留驱动器盘符
    if cfg!(windows) {
        if let Some(stripped) = decoded.strip_prefix('/') {
            let bytes = stripped.as_bytes();
            if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                return Some(PathBuf::from(stripped));
            }
        }
    } else {
        // Unix 环境下折叠多余前导 `/`（如某些客户端误发 `file:////tmp/...`）
        while decoded.starts_with("//") {
            decoded.remove(0);
        }
    }
    Some(PathBuf::from(decoded))
}

fn path_to_file_uri(path: &Path) -> String {
    let norm = pkg::normalize_display_path(path);
    if norm.starts_with('/') {
        format!("file://{norm}")
    } else {
        format!("file:///{norm}")
    }
}

fn norm_path_cmp(path: &Path) -> String {
    let s = pkg::normalize_display_path(path);
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn uri_to_display_name(uri: &str) -> String {
    let stripped = uri
        .strip_prefix("file:///")
        .or_else(|| uri.strip_prefix("file://"))
        .unwrap_or(uri);
    let decoded = percent_decode(stripped);
    decoded
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(&decoded)
        .to_string()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ============================================================================
// LSP Content-Length 帧编解码
// ============================================================================

fn read_lsp_message<R: BufRead>(reader: &mut R) -> io::Result<Option<String>> {
    let mut content_length: Option<usize> = None;
    let mut header_line = String::new();

    loop {
        header_line.clear();
        let n = reader.read_line(&mut header_line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = header_line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if content_length.is_some() {
                break;
            }
            continue;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse::<usize>().ok();
            }
        }
    }

    let len = content_length.unwrap_or(0);
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    let body = String::from_utf8(buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(Some(body))
}

fn write_lsp_message<W: Write>(writer: &mut W, body: &str) -> io::Result<()> {
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    writer.flush()
}

fn write_response<W: Write>(writer: &mut W, id: &JsonValue, result_json: &str) -> io::Result<()> {
    let msg = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
        id.to_json_raw(),
        result_json
    );
    write_lsp_message(writer, &msg)
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ============================================================================
// 零依赖最小 JSON 解析器（完整支持 UTF-16 \uXXXX 转义与代理对）
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_usize(&self, key: &str) -> Option<usize> {
        match self.get(key)? {
            Self::Number(raw) => raw.parse::<usize>().ok(),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn to_json_raw(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Number(raw) => raw.clone(),
            Self::Str(s) => json_quote(s),
            Self::Array(items) => {
                let parts: Vec<String> = items.iter().map(Self::to_json_raw).collect();
                format!("[{}]", parts.join(","))
            }
            Self::Object(pairs) => {
                let parts: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| format!("{}:{}", json_quote(k), v.to_json_raw()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

fn parse_json(src: &str) -> Result<JsonValue, ()> {
    let mut parser = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos == parser.bytes.len() {
        Ok(val)
    } else {
        Err(())
    }
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, ()> {
        self.skip_ws();
        match self.peek().ok_or(())? {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => self.expect_bytes(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self.expect_bytes(b"false").map(|()| JsonValue::Bool(false)),
            b'n' => self.expect_bytes(b"null").map(|()| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(()),
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), ()> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ()> {
        self.pos += 1; // 跳过 '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(());
            }
            self.pos += 1;
            let val = self.parse_value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(pairs));
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, ()> {
        self.pos += 1; // 跳过 '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, ()> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            return Err(());
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
        Ok(JsonValue::Number(raw.to_string()))
    }

    fn parse_string(&mut self) -> Result<String, ()> {
        if self.peek() != Some(b'"') {
            return Err(());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or(())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex_u16()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // 处理 UTF-16 高低代理对
                                self.expect_bytes(b"\\u")?;
                                let low = self.parse_hex_u16()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(());
                                }
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                out.push(char::from_u32(combined).ok_or(())?);
                            } else {
                                out.push(char::from_u32(code as u32).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                _ => {
                    // 按 UTF-8 字符边界整体前进，避免拆碎中文等多字节字符
                    let rest = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| ())?;
                    let ch = rest.chars().next().ok_or(())?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(())
    }

    fn parse_hex_u16(&mut self) -> Result<u16, ()> {
        if self.pos + 4 > self.bytes.len() {
            return Err(());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|_| ())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(json: &str) -> String {
        format!("Content-Length: {}\r\n\r\n{}", json.len(), json)
    }

    #[test]
    fn lsp_lifecycle_diagnostics_hover_and_symbols_work() {
        let cat = MessageCatalog::builtin(Locale::Zh);
        let mut server = LspServer::new(&cat, Locale::Zh);

        let bad_doc = "fn main() -> Int uses [] {\n    Console.println(\"你好\");\n    return 0;\n}\n";
        let fixed_doc = "fn main() -> Int uses [Console] {\n    Console.println(\"你好\");\n    return 0;\n}\n";

        let mut input = String::new();
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        ));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","method":"initialized","params":{}}"#,
        ));
        input.push_str(&frame(&format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{{"textDocument":{{"uri":"file:///d:/hello.jian","languageId":"jian","version":1,"text":{}}}}}}}"#,
            json_quote(bad_doc)
        )));
        input.push_str(&frame(&format!(
            r#"{{"jsonrpc":"2.0","method":"textDocument/didChange","params":{{"textDocument":{{"uri":"file:///d:/hello.jian","version":2}},"contentChanges":[{{"text":{}}}]}}}}"#,
            json_quote(fixed_doc)
        )));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///d:/hello.jian"}}}"#,
        ));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///d:/hello.jian"},"position":{"line":1,"character":14}}}"#,
        ));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///d:/hello.jian"},"position":{"line":1,"character":12}}}"#,
        ));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","id":5,"method":"shutdown","params":null}"#,
        ));
        input.push_str(&frame(
            r#"{"jsonrpc":"2.0","method":"exit","params":null}"#,
        ));

        let mut cursor = io::Cursor::new(input.into_bytes());
        let mut out_bytes = Vec::new();
        let exit_code = server.serve(&mut cursor, &mut out_bytes).expect("serve ok");
        assert_eq!(exit_code, 0);

        let out = String::from_utf8(out_bytes).expect("valid utf8");
        assert!(out.contains("jian-lsp"), "missing serverInfo: {out}");
        assert!(
            out.contains("E_EFFECT_VIOLATION") && out.contains("副作用越权"),
            "expected zh E_EFFECT_VIOLATION diagnostic: {out}"
        );
        assert!(
            out.contains("\"diagnostics\":[]"),
            "expected cleared diagnostics after fix: {out}"
        );
        assert!(
            out.contains("\"name\":\"main\""),
            "expected main in documentSymbol: {out}"
        );
        assert!(
            out.contains("Console.println"),
            "expected Console.println hover/completion: {out}"
        );
    }
}
