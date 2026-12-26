//! 简律 (Jian) Step 2B 内置零文件虚拟标准库包 `std::host` 定义、导入解析与入口白名单校验。
//!
//! 设计红线（闭环 Major-01 / Major-04）：
//! 1. 必须经 `import std::host::{ ... };` / `import std::host::Sym;` / `import std::host [as alias];`
//!    显式导入方激活（`Console` 继续全局默认可见且亦允许经 `std::host::Console` 导入），
//!    与既有自定义 `effect Clock` 保持 100% 零命名冲突；
//! 2. 规范 `canonical_id` 固定为 `"Console"`、`"std::host::Clock"`、`"std::host::Log"`、
//!    `"std::host::Timer"`、`"std::host::Process"`、`"std::host::Http"`；
//! 3. `is_valid_std_host_effect_desc` 在字节码层精确校核规范 ID、异步标记、参数寄存器与 `sret` 布局，
//!    杜绝用户自定义同名效应或伪造 `.jbc` 冒充内置宿主效应。

use crate::ast::{ImportDecl, ImportKind, Visibility};
use crate::checker_scope::{ImportedMod, ImportedSym, ItemMeta, ModuleScope, SymKind};
use crate::diag::{Diagnostic, Span};
use crate::types::{IntWidth, StructDef, Ty, TypeInfo};
use jian_vm::jbc::{EffectDesc, RegTy};
use jian_vm::layout::{LayoutKind, TypeLayout};
use std::collections::HashMap;

pub const STD_HOST_PKG_ID: usize = usize::MAX;
pub const STD_HOST_MOD_ID: usize = usize::MAX;

pub const KEY_HTTP_REQ: &str = "std::host::HttpReq";
pub const KEY_CLOCK: &str = "std::host::Clock";
pub const KEY_LOG: &str = "std::host::Log";
pub const KEY_TIMER: &str = "std::host::Timer";
pub const KEY_PROCESS: &str = "std::host::Process";
pub const KEY_HTTP: &str = "std::host::Http";
pub const KEY_FS: &str = "std::host::Fs";
pub const KEY_CONSOLE: &str = "Console";

/// 判断导入声明是否指向内置虚拟包 `std::host`。
pub fn is_std_host_import(imp: &ImportDecl) -> bool {
    imp.path.len() >= 2 && imp.path[0] == "std" && imp.path[1] == "host"
}

/// 构造虚拟 `std::host` 模块暴露的全部 8 个顶层符号映射。
pub fn std_host_module_items() -> HashMap<String, ImportedSym> {
    let entries: [(&str, &str, SymKind); 8] = [
        ("Console", KEY_CONSOLE, SymKind::Effect),
        ("Clock", KEY_CLOCK, SymKind::Effect),
        ("Log", KEY_LOG, SymKind::Effect),
        ("Timer", KEY_TIMER, SymKind::Effect),
        ("Process", KEY_PROCESS, SymKind::Effect),
        ("Http", KEY_HTTP, SymKind::Effect),
        ("Fs", KEY_FS, SymKind::Effect),
        ("HttpReq", KEY_HTTP_REQ, SymKind::Struct),
    ];
    let mut out = HashMap::with_capacity(entries.len());
    for (name, key, kind) in entries {
        out.insert(
            name.to_string(),
            ImportedSym {
                canonical_key: key.to_string(),
                kind,
                def_name: name.to_string(),
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
            },
        );
    }
    out
}

/// 按需把某个 `std::host` 符号注入 `TypeInfo` 与 `ItemMeta` 表（不污染未导入 `std::host` 的常规模块）。
pub fn register_std_host_symbol(
    sym_name: &str,
    info: &mut TypeInfo,
    item_meta: &mut HashMap<String, ItemMeta>,
) {
    match sym_name {
        "Console" => {
            item_meta.entry(KEY_CONSOLE.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_CONSOLE.to_string(),
                def_name: "Console".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: Some(KEY_CONSOLE.to_string()),
            });
        }
        "Clock" => {
            let mut ms = HashMap::new();
            ms.insert("now_ms".to_string(), (vec![], Ty::i64()));
            ms.insert("monotonic_ns".to_string(), (vec![], Ty::u64()));
            info.effect_sigs.entry(KEY_CLOCK.to_string()).or_insert(ms);
            info.type_display
                .entry(KEY_CLOCK.to_string())
                .or_insert_with(|| KEY_CLOCK.to_string());
            item_meta.entry(KEY_CLOCK.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_CLOCK.to_string(),
                def_name: "Clock".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: Some(KEY_CLOCK.to_string()),
            });
        }
        "Log" => {
            let mut ms = HashMap::new();
            ms.insert("info".to_string(), (vec![Ty::Str], Ty::Unit));
            ms.insert("warn".to_string(), (vec![Ty::Str], Ty::Unit));
            ms.insert("error".to_string(), (vec![Ty::Str], Ty::Unit));
            info.effect_sigs.entry(KEY_LOG.to_string()).or_insert(ms);
            info.type_display
                .entry(KEY_LOG.to_string())
                .or_insert_with(|| KEY_LOG.to_string());
            item_meta.entry(KEY_LOG.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_LOG.to_string(),
                def_name: "Log".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: Some(KEY_LOG.to_string()),
            });
        }
        "Timer" => {
            let mut ms = HashMap::new();
            ms.insert(
                "schedule_ms".to_string(),
                (vec![Ty::u64(), Ty::u64()], Ty::u64()),
            );
            ms.insert("cancel".to_string(), (vec![Ty::u64()], Ty::Bool));
            ms.insert(
                "next_expired".to_string(),
                (vec![], Ty::Result(Box::new(Ty::u64()), Box::new(Ty::Str))),
            );
            info.effect_sigs.entry(KEY_TIMER.to_string()).or_insert(ms);
            info.effect_async_methods
                .insert((KEY_TIMER.to_string(), "next_expired".to_string()));
            info.type_display
                .entry(KEY_TIMER.to_string())
                .or_insert_with(|| KEY_TIMER.to_string());
            item_meta.entry(KEY_TIMER.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_TIMER.to_string(),
                def_name: "Timer".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: Some(KEY_TIMER.to_string()),
            });
        }
        "Process" => {
            let mut ms = HashMap::new();
            ms.insert(
                "spawn".to_string(),
                (
                    vec![Ty::Str, Ty::Str],
                    Ty::Result(Box::new(Ty::i64()), Box::new(Ty::Str)),
                ),
            );
            ms.insert(
                "spawn_detached".to_string(),
                (
                    vec![Ty::Str, Ty::Str],
                    Ty::Result(Box::new(Ty::i64()), Box::new(Ty::Str)),
                ),
            );
            info.effect_sigs
                .entry(KEY_PROCESS.to_string())
                .or_insert(ms);
            info.type_display
                .entry(KEY_PROCESS.to_string())
                .or_insert_with(|| KEY_PROCESS.to_string());
            item_meta
                .entry(KEY_PROCESS.to_string())
                .or_insert(ItemMeta {
                    canonical_key: KEY_PROCESS.to_string(),
                    def_name: "Process".to_string(),
                    kind: SymKind::Effect,
                    pkg_id: STD_HOST_PKG_ID,
                    mod_id: STD_HOST_MOD_ID,
                    vis: Visibility::Pub,
                    forbidden_in_hotfix: true,
                    canonical_effect_id: Some(KEY_PROCESS.to_string()),
                });
        }
        "HttpReq" => {
            info.structs
                .entry(KEY_HTTP_REQ.to_string())
                .or_insert_with(|| StructDef {
                    name: KEY_HTTP_REQ.to_string(),
                    fields: vec![
                        ("req_id".to_string(), Ty::u64()),
                        ("method".to_string(), Ty::Str),
                        ("path".to_string(), Ty::Str),
                        ("body".to_string(), Ty::Str),
                    ],
                    field_vis: vec![
                        Visibility::Pub,
                        Visibility::Pub,
                        Visibility::Pub,
                        Visibility::Pub,
                    ],
                });
            info.type_display
                .entry(KEY_HTTP_REQ.to_string())
                .or_insert_with(|| KEY_HTTP_REQ.to_string());
            item_meta
                .entry(KEY_HTTP_REQ.to_string())
                .or_insert(ItemMeta {
                    canonical_key: KEY_HTTP_REQ.to_string(),
                    def_name: "HttpReq".to_string(),
                    kind: SymKind::Struct,
                    pkg_id: STD_HOST_PKG_ID,
                    mod_id: STD_HOST_MOD_ID,
                    vis: Visibility::Pub,
                    forbidden_in_hotfix: false,
                    canonical_effect_id: None,
                });
        }
        "Http" => {
            // Http.next_req 返回 Result<HttpReq, Str>，先确保 HttpReq 结构体已注册
            register_std_host_symbol("HttpReq", info, item_meta);
            let u16_ty = Ty::Int {
                width: IntWidth::U16,
                range: None,
            };
            let mut ms = HashMap::new();
            ms.insert(
                "bind".to_string(),
                (
                    vec![Ty::Str],
                    Ty::Result(Box::new(Ty::u64()), Box::new(Ty::Str)),
                ),
            );
            ms.insert(
                "local_port".to_string(),
                (
                    vec![Ty::u64()],
                    Ty::Result(Box::new(u16_ty.clone()), Box::new(Ty::Str)),
                ),
            );
            ms.insert(
                "next_req".to_string(),
                (
                    vec![Ty::u64()],
                    Ty::Result(
                        Box::new(Ty::Struct(KEY_HTTP_REQ.to_string())),
                        Box::new(Ty::Str),
                    ),
                ),
            );
            ms.insert(
                "respond".to_string(),
                (
                    vec![Ty::u64(), u16_ty.clone(), Ty::Str],
                    Ty::Result(Box::new(Ty::Unit), Box::new(Ty::Str)),
                ),
            );
            ms.insert(
                "respond_with_type".to_string(),
                (
                    vec![Ty::u64(), u16_ty, Ty::Str, Ty::Str],
                    Ty::Result(Box::new(Ty::Unit), Box::new(Ty::Str)),
                ),
            );
            ms.insert("close".to_string(), (vec![Ty::u64()], Ty::Unit));
            info.effect_sigs.entry(KEY_HTTP.to_string()).or_insert(ms);
            info.effect_async_methods
                .insert((KEY_HTTP.to_string(), "next_req".to_string()));
            info.type_display
                .entry(KEY_HTTP.to_string())
                .or_insert_with(|| KEY_HTTP.to_string());
            item_meta.entry(KEY_HTTP.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_HTTP.to_string(),
                def_name: "Http".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: false,
                canonical_effect_id: Some(KEY_HTTP.to_string()),
            });
        }
        "Fs" => {
            let u16_ty = Ty::Int {
                width: IntWidth::U16,
                range: None,
            };
            let res_str = || Ty::Result(Box::new(Ty::Str), Box::new(Ty::Str));
            let res_unit = || Ty::Result(Box::new(Ty::Unit), Box::new(Ty::Str));
            let mut ms = HashMap::new();
            ms.insert("read_text".to_string(), (vec![Ty::Str], res_str()));
            ms.insert(
                "write_text_atomic".to_string(),
                (vec![Ty::Str, Ty::Str], res_unit()),
            );
            ms.insert("exists".to_string(), (vec![Ty::Str], Ty::Bool));
            ms.insert("is_dir".to_string(), (vec![Ty::Str], Ty::Bool));
            ms.insert("mkdir_all".to_string(), (vec![Ty::Str], res_unit()));
            ms.insert("rename".to_string(), (vec![Ty::Str, Ty::Str], res_unit()));
            ms.insert("remove_file".to_string(), (vec![Ty::Str], res_unit()));
            ms.insert("list_dir".to_string(), (vec![Ty::Str], res_str()));
            ms.insert(
                "file_size".to_string(),
                (
                    vec![Ty::Str],
                    Ty::Result(Box::new(Ty::u64()), Box::new(Ty::Str)),
                ),
            );
            ms.insert(
                "mtime_ms".to_string(),
                (
                    vec![Ty::Str],
                    Ty::Result(Box::new(Ty::i64()), Box::new(Ty::Str)),
                ),
            );
            ms.insert("sha256".to_string(), (vec![Ty::Str], res_str()));
            ms.insert(
                "read_head_hex".to_string(),
                (vec![Ty::Str, Ty::u64()], res_str()),
            );
            ms.insert("cwd".to_string(), (vec![], res_str()));
            ms.insert(
                "respond_http_file".to_string(),
                (vec![Ty::u64(), u16_ty, Ty::Str, Ty::Str], res_unit()),
            );
            info.effect_sigs.entry(KEY_FS.to_string()).or_insert(ms);
            info.type_display
                .entry(KEY_FS.to_string())
                .or_insert_with(|| KEY_FS.to_string());
            item_meta.entry(KEY_FS.to_string()).or_insert(ItemMeta {
                canonical_key: KEY_FS.to_string(),
                def_name: "Fs".to_string(),
                kind: SymKind::Effect,
                pkg_id: STD_HOST_PKG_ID,
                mod_id: STD_HOST_MOD_ID,
                vis: Visibility::Pub,
                forbidden_in_hotfix: true,
                canonical_effect_id: Some(KEY_FS.to_string()),
            });
        }
        _ => {}
    }
}

/// 将模块中一条 `import std::host...` 声明解析并绑定到 `scope`、`info` 与 `global_item_meta`。
pub fn apply_std_host_import(
    imp: &ImportDecl,
    scope: &mut ModuleScope,
    info: &mut TypeInfo,
    global_item_meta: Option<&mut HashMap<String, ItemMeta>>,
    file: &str,
    diags: &mut Vec<Diagnostic>,
) {
    let items_map = std_host_module_items();
    let register_both = |sym_name: &str,
                             scope: &mut ModuleScope,
                             info: &mut TypeInfo,
                             global_meta: &mut Option<&mut HashMap<String, ItemMeta>>| {
        register_std_host_symbol(sym_name, info, &mut scope.item_meta);
        if let Some(gm) = global_meta.as_deref_mut() {
            register_std_host_symbol(sym_name, info, gm);
        }
    };
    let mut global_meta = global_item_meta;

    let check_conflict = |scope: &ModuleScope, bind: &str, span: Span, diags: &mut Vec<Diagnostic>| -> bool {
        if scope.local_syms.contains_key(bind)
            || scope.imported_syms.contains_key(bind)
            || scope.imported_mods.contains_key(bind)
        {
            diags.push(
                Diagnostic::error_key(
                    "E_IMPORT_CONFLICT",
                    "E_IMPORT_CONFLICT.msg",
                    file,
                    span,
                )
                .with_arg("name", bind),
            );
            false
        } else {
            true
        }
    };

    match &imp.kind {
        ImportKind::Wildcard => {}
        ImportKind::Single { alias } => {
            let alias_str = alias.as_ref().map(|(s, _)| s.as_str());
            if imp.path.len() == 2 {
                // `import std::host;` 或 `import std::host as h;`
                let bind = alias_str.unwrap_or("host");
                if check_conflict(scope, bind, imp.span, diags) {
                    for sym_name in items_map.keys() {
                        register_both(sym_name, scope, info, &mut global_meta);
                    }
                    scope.imported_mods.insert(
                        bind.to_string(),
                        ImportedMod {
                            pkg_id: STD_HOST_PKG_ID,
                            mod_id: STD_HOST_MOD_ID,
                            display_path: "std::host".to_string(),
                            items: items_map,
                        },
                    );
                }
            } else if imp.path.len() == 3 {
                // `import std::host::Http;` 或 `import std::host::Http as H;`
                let sym_name = &imp.path[2];
                let Some(sym) = items_map.get(sym_name).cloned() else {
                    diags.push(
                        Diagnostic::error_key(
                            "E_IMPORT_UNKNOWN_SYMBOL",
                            "E_IMPORT_UNKNOWN_SYMBOL.msg",
                            file,
                            imp.span,
                        )
                        .with_arg("module", "std::host")
                        .with_arg("symbol", sym_name),
                    );
                    return;
                };
                let bind = alias_str.unwrap_or(sym_name.as_str());
                if check_conflict(scope, bind, imp.span, diags) {
                    register_both(sym_name, scope, info, &mut global_meta);
                    scope.imported_syms.insert(bind.to_string(), sym);
                }
            } else {
                diags.push(
                    Diagnostic::error_key(
                        "E_IMPORT_UNKNOWN_MODULE",
                        "E_IMPORT_UNKNOWN_MODULE.msg",
                        file,
                        imp.span,
                    )
                    .with_arg("path", imp.path.join("::")),
                );
            }
        }
        ImportKind::Group(items) => {
            if imp.path.len() != 2 {
                diags.push(
                    Diagnostic::error_key(
                        "E_IMPORT_UNKNOWN_MODULE",
                        "E_IMPORT_UNKNOWN_MODULE.msg",
                        file,
                        imp.span,
                    )
                    .with_arg("path", imp.path.join("::")),
                );
                return;
            }
            for it in items {
                if it.is_wildcard {
                    continue;
                }
                let Some(sym) = items_map.get(&it.name).cloned() else {
                    diags.push(
                        Diagnostic::error_key(
                            "E_IMPORT_UNKNOWN_SYMBOL",
                            "E_IMPORT_UNKNOWN_SYMBOL.msg",
                            file,
                            it.span,
                        )
                        .with_arg("module", "std::host")
                        .with_arg("symbol", &it.name),
                    );
                    continue;
                };
                let bind = it
                    .alias
                    .as_ref()
                    .map(|(s, _)| s.as_str())
                    .unwrap_or(it.name.as_str());
                if check_conflict(scope, bind, it.span, diags) {
                    register_both(&it.name, scope, info, &mut global_meta);
                    scope.imported_syms.insert(bind.to_string(), sym);
                }
            }
        }
    }
}

fn is_result_layout(
    layouts: &[TypeLayout],
    lid: u32,
    check_ok: impl Fn(&TypeLayout) -> bool,
) -> bool {
    let Some(lay) = layouts.get(lid as usize) else {
        return false;
    };
    let LayoutKind::Result {
        ok_layout,
        err_layout,
        ..
    } = lay.kind
    else {
        return false;
    };
    let Some(ok_lay) = layouts.get(ok_layout as usize) else {
        return false;
    };
    let Some(err_lay) = layouts.get(err_layout as usize) else {
        return false;
    };
    matches!(err_lay.kind, LayoutKind::Str) && check_ok(ok_lay)
}

fn is_http_req_layout(layouts: &[TypeLayout], lay: &TypeLayout) -> bool {
    let LayoutKind::Struct { fields } = &lay.kind else {
        return false;
    };
    if fields.len() != 4 {
        return false;
    }
    type LayoutPred = fn(&LayoutKind) -> bool;
    let expected: [(&str, LayoutPred); 4] = [
        ("req_id", |k| matches!(k, LayoutKind::Int(IntWidth::U64))),
        ("method", |k| matches!(k, LayoutKind::Str)),
        ("path", |k| matches!(k, LayoutKind::Str)),
        ("body", |k| matches!(k, LayoutKind::Str)),
    ];
    for (fd, (name, pred)) in fields.iter().zip(expected.iter()) {
        if fd.name != *name || fd.refinement.is_some() {
            return false;
        }
        let Some(fl) = layouts.get(fd.layout_id as usize) else {
            return false;
        };
        if !pred(&fl.kind) {
            return false;
        }
    }
    true
}

/// 字节码层精确白名单校核：仅放行内置 `Console` 与 `std::host::{Clock, Log, Timer, Process, Http, Fs}` 且方法签名与热更禁令 100% 匹配。
pub fn is_valid_std_host_effect_desc(eff: &EffectDesc, layouts: &[TypeLayout]) -> bool {
    match eff.canonical_id.as_str() {
        KEY_CONSOLE => eff.methods.iter().all(|m| {
            matches!(m.name.as_str(), "print" | "println")
                && !m.is_async
                && !m.has_sret
                && m.param_reg_tys == [RegTy::Str]
                && m.ret_reg_ty == RegTy::I64
        }),
        KEY_CLOCK => eff.methods.iter().all(|m| match m.name.as_str() {
            "now_ms" => {
                !m.is_async && !m.has_sret && m.param_reg_tys.is_empty() && m.ret_reg_ty == RegTy::I64
            }
            "monotonic_ns" => {
                !m.is_async && !m.has_sret && m.param_reg_tys.is_empty() && m.ret_reg_ty == RegTy::U64
            }
            _ => false,
        }),
        KEY_LOG => eff.methods.iter().all(|m| {
            matches!(m.name.as_str(), "info" | "warn" | "error")
                && !m.is_async
                && !m.has_sret
                && m.param_reg_tys == [RegTy::Str]
                && m.ret_reg_ty == RegTy::Void
        }),
        KEY_TIMER => eff.methods.iter().all(|m| match m.name.as_str() {
            "schedule_ms" => {
                !m.is_async
                    && !m.has_sret
                    && m.param_reg_tys == [RegTy::U64, RegTy::U64]
                    && m.ret_reg_ty == RegTy::U64
            }
            "cancel" => {
                !m.is_async
                    && !m.has_sret
                    && m.param_reg_tys == [RegTy::U64]
                    && m.ret_reg_ty == RegTy::Bool
            }
            "next_expired" => {
                m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id)]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Int(IntWidth::U64))
                    })
            }
            _ => false,
        }),
        KEY_PROCESS => {
            eff.is_forbidden_hotfix
                && eff.methods.iter().all(|m| match m.name.as_str() {
                    "spawn" | "spawn_detached" => {
                        !m.is_async
                            && m.has_sret
                            && m.ret_reg_ty == RegTy::Void
                            && m.param_reg_tys
                                == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str, RegTy::Str]
                            && is_result_layout(layouts, m.sret_layout_id, |ok| {
                                matches!(ok.kind, LayoutKind::Int(IntWidth::I64))
                            })
                    }
                    _ => false,
                })
        }
        KEY_HTTP => eff.methods.iter().all(|m| match m.name.as_str() {
            "bind" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Int(IntWidth::U64))
                    })
            }
            "local_port" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::U64]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Int(IntWidth::U16))
                    })
            }
            "next_req" => {
                m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::U64]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        is_http_req_layout(layouts, ok)
                    })
            }
            "respond" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys
                        == [
                            RegTy::MutPtr(m.sret_layout_id),
                            RegTy::U64,
                            RegTy::U16,
                            RegTy::Str,
                        ]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Unit)
                    })
            }
            "respond_with_type" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys
                        == [
                            RegTy::MutPtr(m.sret_layout_id),
                            RegTy::U64,
                            RegTy::U16,
                            RegTy::Str,
                            RegTy::Str,
                        ]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Unit)
                    })
            }
            "close" => {
                !m.is_async
                    && !m.has_sret
                    && m.param_reg_tys == [RegTy::U64]
                    && m.ret_reg_ty == RegTy::Void
            }
            _ => false,
        }),
        KEY_FS => {
            eff.is_forbidden_hotfix
                && eff.methods.iter().all(|m| match m.name.as_str() {
            "read_text" | "list_dir" | "sha256" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Str)
                    })
            }
            "write_text_atomic" | "rename" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys
                        == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str, RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Unit)
                    })
            }
            "exists" | "is_dir" => {
                !m.is_async
                    && !m.has_sret
                    && m.param_reg_tys == [RegTy::Str]
                    && m.ret_reg_ty == RegTy::Bool
            }
            "mkdir_all" | "remove_file" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Unit)
                    })
            }
            "file_size" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Int(IntWidth::U64))
                    })
            }
            "mtime_ms" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Int(IntWidth::I64))
                    })
            }
            "read_head_hex" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys
                        == [RegTy::MutPtr(m.sret_layout_id), RegTy::Str, RegTy::U64]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Str)
                    })
            }
            "cwd" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys == [RegTy::MutPtr(m.sret_layout_id)]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Str)
                    })
            }
            "respond_http_file" => {
                !m.is_async
                    && m.has_sret
                    && m.ret_reg_ty == RegTy::Void
                    && m.param_reg_tys
                        == [
                            RegTy::MutPtr(m.sret_layout_id),
                            RegTy::U64,
                            RegTy::U16,
                            RegTy::Str,
                            RegTy::Str,
                        ]
                    && is_result_layout(layouts, m.sret_layout_id, |ok| {
                        matches!(ok.kind, LayoutKind::Unit)
                    })
            }
            _ => false,
        })
        }
        _ => false,
    }
}
