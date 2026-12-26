//! 简律 (Jian) Step 4 内置零文件虚拟标准库包 `std::hot` 定义、导入解析与冷热防火墙辅助。
//!
//! 设计红线：
//! 1. 仅限 `ModuleKind::Hotfix`（`hotfix module;`）显式导入使用，非热更模块导入报 `E_STD_HOT_REQUIRES_HOTFIX`；
//! 2. 暴露 5 大托管堆类型：`StrBuf`、`List<T>`、`Map<K, V>`、`Set<T>`、`Json`；
//! 3. 禁止在 `List`/`Map`/`Set` 中装入 `StateBlock`/`StateMachine`/`StateView`/`Slice`/`Iter`（`E_STD_HOT_FORBIDDEN_ELEM`），
//!    且 `Map<K, V>` 键与 `Set<T>` 元素必须为可哈希/可判等值类型（`E_STD_HOT_UNHASHABLE_KEY`）。

use crate::ast::{ImportDecl, ImportKind, ModuleKind, Visibility};
use crate::checker_scope::{ImportedMod, ImportedSym, ItemMeta, ModuleScope, SymKind};
use crate::diag::{Diagnostic, Span};
use crate::types::{Ty, TypeInfo, TypeTables};
use std::collections::{BTreeSet, HashMap};

pub const STD_HOT_PKG_ID: usize = usize::MAX - 1;
pub const STD_HOT_MOD_ID: usize = usize::MAX - 1;

pub const KEY_STR_BUF: &str = "std::hot::StrBuf";
pub const KEY_LIST: &str = "std::hot::List";
pub const KEY_MAP: &str = "std::hot::Map";
pub const KEY_SET: &str = "std::hot::Set";
pub const KEY_JSON: &str = "std::hot::Json";

/// `std::hot` 五大内置托管类型标识。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotTypeKind {
    StrBuf,
    List,
    Map,
    Set,
    Json,
}

/// 由规范符号键识别 `std::hot` 类型种类。
pub fn hot_type_kind_from_key(key: &str) -> Option<HotTypeKind> {
    match key {
        KEY_STR_BUF => Some(HotTypeKind::StrBuf),
        KEY_LIST => Some(HotTypeKind::List),
        KEY_MAP => Some(HotTypeKind::Map),
        KEY_SET => Some(HotTypeKind::Set),
        KEY_JSON => Some(HotTypeKind::Json),
        _ => None,
    }
}

/// 判断导入声明是否指向内置虚拟包 `std::hot`。
pub fn is_std_hot_import(imp: &ImportDecl) -> bool {
    imp.path.len() >= 2 && imp.path[0] == "std" && imp.path[1] == "hot"
}

/// 构造虚拟 `std::hot` 模块暴露的全部 5 个顶层符号映射。
pub fn std_hot_module_items() -> HashMap<String, ImportedSym> {
    let entries: [(&str, &str); 5] = [
        ("StrBuf", KEY_STR_BUF),
        ("List", KEY_LIST),
        ("Map", KEY_MAP),
        ("Set", KEY_SET),
        ("Json", KEY_JSON),
    ];
    let mut out = HashMap::with_capacity(entries.len());
    for (name, key) in entries {
        out.insert(
            name.to_string(),
            ImportedSym {
                canonical_key: key.to_string(),
                kind: SymKind::Struct,
                def_name: name.to_string(),
                pkg_id: STD_HOT_PKG_ID,
                mod_id: STD_HOT_MOD_ID,
                vis: Visibility::Pub,
            },
        );
    }
    out
}

/// 按需把某个 `std::hot` 符号注入 `TypeInfo` 与 `ItemMeta` 表。
pub fn register_std_hot_symbol(
    sym_name: &str,
    info: &mut TypeInfo,
    item_meta: &mut HashMap<String, ItemMeta>,
) {
    let key = match sym_name {
        "StrBuf" => KEY_STR_BUF,
        "List" => KEY_LIST,
        "Map" => KEY_MAP,
        "Set" => KEY_SET,
        "Json" => KEY_JSON,
        _ => return,
    };
    info.type_display
        .entry(key.to_string())
        .or_insert_with(|| key.to_string());
    item_meta.entry(key.to_string()).or_insert(ItemMeta {
        canonical_key: key.to_string(),
        def_name: sym_name.to_string(),
        kind: SymKind::Struct,
        pkg_id: STD_HOT_PKG_ID,
        mod_id: STD_HOT_MOD_ID,
        vis: Visibility::Pub,
        forbidden_in_hotfix: false,
        canonical_effect_id: None,
    });
}

/// 将模块中一条 `import std::hot...` 声明解析并绑定到 `scope`、`info` 与 `global_item_meta`。
pub fn apply_std_hot_import(
    imp: &ImportDecl,
    scope: &mut ModuleScope,
    info: &mut TypeInfo,
    global_item_meta: Option<&mut HashMap<String, ItemMeta>>,
    file: &str,
    diags: &mut Vec<Diagnostic>,
) {
    if scope.module_kind != ModuleKind::Hotfix {
        diags.push(
            Diagnostic::error_key(
                "E_STD_HOT_REQUIRES_HOTFIX",
                "E_STD_HOT_REQUIRES_HOTFIX.msg",
                file,
                imp.span,
            )
            .with_arg("path", imp.path.join("::")),
        );
        return;
    }

    let items_map = std_hot_module_items();
    let register_both = |sym_name: &str,
                         scope: &mut ModuleScope,
                         info: &mut TypeInfo,
                         global_meta: &mut Option<&mut HashMap<String, ItemMeta>>| {
        register_std_hot_symbol(sym_name, info, &mut scope.item_meta);
        if let Some(gm) = global_meta.as_deref_mut() {
            register_std_hot_symbol(sym_name, info, gm);
        }
    };
    let mut global_meta = global_item_meta;

    let check_conflict =
        |scope: &ModuleScope, bind: &str, span: Span, diags: &mut Vec<Diagnostic>| -> bool {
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
                // `import std::hot;` 或 `import std::hot as h;`
                let bind = alias_str.unwrap_or("hot");
                if check_conflict(scope, bind, imp.span, diags) {
                    for sym_name in items_map.keys() {
                        register_both(sym_name, scope, info, &mut global_meta);
                    }
                    scope.imported_mods.insert(
                        bind.to_string(),
                        ImportedMod {
                            pkg_id: STD_HOT_PKG_ID,
                            mod_id: STD_HOT_MOD_ID,
                            display_path: "std::hot".to_string(),
                            items: items_map,
                        },
                    );
                }
            } else if imp.path.len() == 3 {
                // `import std::hot::List;` 或 `import std::hot::List as L;`
                let sym_name = &imp.path[2];
                let Some(sym) = items_map.get(sym_name).cloned() else {
                    diags.push(
                        Diagnostic::error_key(
                            "E_IMPORT_UNKNOWN_SYMBOL",
                            "E_IMPORT_UNKNOWN_SYMBOL.msg",
                            file,
                            imp.span,
                        )
                        .with_arg("module", "std::hot")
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
                        .with_arg("module", "std::hot")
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

/// 检查类型是否直接或间接包含 `Iter`（严禁将惰性迭代器装入 `List`/`Map`/`Set`）。
fn contains_iter_ty(ty: &Ty) -> bool {
    match ty {
        Ty::Iter(_) => true,
        Ty::Option(i)
        | Ty::Array(i, _)
        | Ty::Slice(i)
        | Ty::RingBuf(i, _)
        | Ty::HotList(i)
        | Ty::HotSet(i) => contains_iter_ty(i),
        Ty::Result(ok, err) | Ty::HotMap(ok, err) => contains_iter_ty(ok) || contains_iter_ty(err),
        _ => false,
    }
}

/// 检查类型是否禁止作为 `std::hot` 容器（`List<T>` / `Map<K, V>` / `Set<T>`）的元素或键/值类型。
pub fn is_forbidden_hot_elem_ty(ty: &Ty, tables: TypeTables<'_>) -> bool {
    ty.contains_state_or_sm(tables)
        || ty.contains_state_view(tables)
        || ty.contains_slice(tables)
        || contains_iter_ty(ty)
}

/// 检查类型是否允许作为 `Map<K, V>` 的键 `K` 或 `Set<T>` 的元素 `T`（可哈希且可判等）。
///
/// 仅放行：`Bool`、精确整数、`Fixed`、`Bps`、`Str`、`FixedStr<N>`，
/// 以及不含任何 `HotHandle` / 禁用冷态或视图字段的 `@derive(Eq)` 值结构体或枚举。
pub fn is_valid_hot_key_ty(
    ty: &Ty,
    tables: TypeTables<'_>,
    derived_traits: &HashMap<String, BTreeSet<String>>,
) -> bool {
    if ty.contains_hot_handle(tables) || is_forbidden_hot_elem_ty(ty, tables) {
        return false;
    }
    match ty.strip_refinement() {
        Ty::Bool
        | Ty::Int { .. }
        | Ty::Fixed { .. }
        | Ty::Bps { .. }
        | Ty::Str
        | Ty::FixedStr(_) => true,
        Ty::Struct(k) | Ty::Enum(k) => derived_traits
            .get(&k)
            .is_some_and(|s| s.contains("Eq")),
        _ => false,
    }
}
