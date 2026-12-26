//! 简律 (Jian) Step 1B 多文件 / 多包工程语义编排器。
//!
//! 负责串联：
//! 1. 全包图 `.jian` 词法与全局唯一 `Expr.id` 语法解析；
//! 2. 包层级 `layer` 隐式继承（无模块头文件继承 `state`/`hotfix`/`normal`）与 `E_PKG_LAYER_MISMATCH` 校验；
//! 3. 冷态包跨主版本独占校验（含 `layer = "mixed"` 中包含 `state module;` / `state <Name>` 的隐藏冷态包）；
//! 4. 同级符号名撞子目录模块路径冲突校验（`E_MOD_PATH_CONFLICT`）；
//! 5. 跨模块与跨包 `import` 解析、防幽灵依赖、可见性校验、同包模块环检（`E_MOD_CYCLE`）与单位后缀显式激活；
//! 6. 全局冷热传递依赖闭包校验（`E_STATE_DEPENDS_ON_HOTFIX`，封死 `state -> normal -> hotfix` 跳板）；
//! 7. 跨包零碰撞规范键、版本号展示名与 Rust 命名空间分离标识符分配；
//! 8. 4 阶段锁步类型/契约/冷热/Move 检查；
//! 9. 6 类公开签名可见性泄露审计（`E_VISIBILITY_LEAK`）；
//! 10. 自底向上规范效应汇总、`allow_effects` 防冒名执法（`E_PKG_UNDECLARED_EFFECT`）与 `--frozen` 锁文件效应核验。

use crate::ast::*;
use crate::checker::{is_reserved_type_name, new_builtin_type_info, Checker};
use crate::checker_scope::{
    is_builtin_or_reserved_system_effect, is_forbidden_hotfix_effect_name, ImportedMod,
    ImportedSym, ItemMeta, ModuleScope, SymKind,
};
use crate::checker_trait::register_builtin_trait_meta;
use crate::diag::{Diagnostic, Severity, Span};
use crate::lexer;
use crate::manifest::PkgLayer;
use crate::parser;
use crate::pkg::{verify_lock_effects, ResolveOptions, ResolvedGraph};
use crate::types::{EnumVariantDefKind, Ty, TypeInfo};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;

/// 工程编排器产出的单个已解析模块元数据。
#[derive(Clone, Debug)]
pub struct ParsedModule {
    pub pkg_id: usize,
    pub mod_id: usize,
    pub mod_idx_in_pkg: usize,
    pub mod_path: Vec<String>,
    pub display_path: String,
    pub abs_path: PathBuf,
    pub is_lib_root: bool,
    pub is_entry_main: bool,
    pub effective_kind: ModuleKind,
    pub key_prefix: String,
    pub program: Program,
    pub scope: ModuleScope,
}

/// 完整工程语义检查产物（供 `codegen`、CLI 与 LSP 复用）。
#[derive(Clone, Debug)]
pub struct ProjectCheckOutput {
    pub graph: ResolvedGraph,
    pub modules: Vec<ParsedModule>,
    pub info: TypeInfo,
    pub diagnostics: Vec<Diagnostic>,
    /// 每个包自底向上汇总的规范效应标识清单（已排序去重，用于 `Jian.lock` 与 `jian audit`）。
    pub pkg_required_effects: HashMap<usize, Vec<String>>,
    /// 全局顶层符号定义位置映射：`canonical_key -> (abs_path, span)`（供 LSP 跨文件跳转）。
    pub symbol_defs: HashMap<String, (PathBuf, Span)>,
}

impl ProjectCheckOutput {
    pub fn has_errors(&self) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
    }
}

/// 对已解析包图执行完整多文件 / 多包静态语义检查。
pub fn check_project_graph(graph: ResolvedGraph, opts: &ResolveOptions) -> ProjectCheckOutput {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut parsed_modules: Vec<ParsedModule> = Vec::new();
    let mut next_expr_id = 1usize;

    // 1. 解析全部包的全部 `.jian` 模块，并推导有效冷热层级与 `E_PKG_LAYER_MISMATCH`
    let mut pkg_mod_ids: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut pkg_mod_lookup: HashMap<(usize, Vec<String>), usize> = HashMap::new();

    for pkg in &graph.packages {
        for (mod_idx, mf) in pkg.modules.iter().enumerate() {
            let mod_id = parsed_modules.len();
            let (tokens, lex_errs) = lexer::tokenize_lossy(&mf.display_path, &mf.source);
            diags.extend(lex_errs);
            let (program, parse_errs) =
                parser::parse_lossy_with_id_base(&mf.display_path, &tokens, &mut next_expr_id);
            diags.extend(parse_errs);

            // 计算有效模块层级并核对包级 `layer` 约束
            let effective_kind = if program.module_header_span.is_some() {
                match (pkg.layer, program.module_kind) {
                    (PkgLayer::State, ModuleKind::Hotfix) => {
                        diags.push(
                            Diagnostic::error_key(
                                "E_PKG_LAYER_MISMATCH",
                                "E_PKG_LAYER_MISMATCH.msg",
                                &mf.display_path,
                                program.module_header_span.unwrap_or(Span::new(1, 1, 1)),
                            )
                            .with_arg("header", "hotfix module")
                            .with_arg("layer", "state"),
                        );
                        ModuleKind::Hotfix
                    }
                    (PkgLayer::Hotfix, ModuleKind::State) => {
                        diags.push(
                            Diagnostic::error_key(
                                "E_PKG_LAYER_MISMATCH",
                                "E_PKG_LAYER_MISMATCH.msg",
                                &mf.display_path,
                                program.module_header_span.unwrap_or(Span::new(1, 1, 1)),
                            )
                            .with_arg("header", "state module")
                            .with_arg("layer", "hotfix"),
                        );
                        ModuleKind::State
                    }
                    (_, k) => k,
                }
            } else {
                // 无显式模块头时自动继承包级 `layer` 默认语义（闭环 M-01）
                match pkg.layer {
                    PkgLayer::State => ModuleKind::State,
                    PkgLayer::Hotfix => ModuleKind::Hotfix,
                    PkgLayer::Mixed => ModuleKind::Normal,
                }
            };

            let key_prefix = format!("p{}_m{}::", pkg.id, mod_id);
            pkg_mod_ids.entry(pkg.id).or_default().push(mod_id);
            pkg_mod_lookup.insert((pkg.id, mf.mod_path.clone()), mod_id);

            parsed_modules.push(ParsedModule {
                pkg_id: pkg.id,
                mod_id,
                mod_idx_in_pkg: mod_idx,
                mod_path: mf.mod_path.clone(),
                display_path: mf.display_path.clone(),
                abs_path: mf.abs_path.clone(),
                is_lib_root: mf.is_lib_root,
                is_entry_main: mf.is_entry_main,
                effective_kind,
                key_prefix,
                program,
                scope: ModuleScope::default(),
            });
        }
    }

    // 2. 跨兼容桶隐藏冷状态包独占检查（含 `layer = "mixed"` 内部声明 `state module;` 或 `state <Name>`，闭环 R2-M01）
    for multi_name in &graph.has_multi_bucket_names {
        let pkg_ids: Vec<usize> = graph
            .packages
            .iter()
            .filter(|p| &p.name == multi_name)
            .map(|p| p.id)
            .collect();
        let has_cold_content = pkg_ids.iter().any(|&pid| {
            graph.packages[pid].layer == PkgLayer::State
                || pkg_mod_ids.get(&pid).into_iter().flatten().any(|&mid| {
                    let pm = &parsed_modules[mid];
                    pm.effective_kind == ModuleKind::State
                        || pm
                            .program
                            .items
                            .iter()
                            .any(|it| matches!(it, Item::StateBlock(_)))
                })
        });
        if has_cold_content {
            let vers = pkg_ids
                .iter()
                .map(|&pid| graph.packages[pid].version.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            diags.push(
                Diagnostic::error_key(
                    "E_PKG_DUPLICATE_STATE_MAJOR",
                    "E_PKG_DUPLICATE_STATE_MAJOR.msg",
                    &graph.root_manifest_display,
                    Span::new(1, 1, 1),
                )
                .with_arg("pkg", multi_name)
                .with_arg("versions", &vers)
                .with_hint_key("E_PKG_DUPLICATE_STATE_MAJOR.hint"),
            );
        }
    }

    // 3. 同级符号名撞子目录模块路径冲突校验（如 `src/a.jian` 声明 `b` 且 `src/a/b.jian` 存在 -> `E_MOD_PATH_CONFLICT`）
    for pkg in &graph.packages {
        let Some(mids) = pkg_mod_ids.get(&pkg.id) else {
            continue;
        };
        for &mid in mids {
            let base_path = parsed_modules[mid].mod_path.clone();
            let mut child_segs: HashSet<String> = HashSet::new();
            for &other_mid in mids {
                if other_mid == mid {
                    continue;
                }
                let op = &parsed_modules[other_mid].mod_path;
                if op.len() > base_path.len() && op[..base_path.len()] == base_path[..] {
                    child_segs.insert(op[base_path.len()].clone());
                }
            }
            if child_segs.is_empty() {
                continue;
            }
            let pm = &parsed_modules[mid];
            for item in &pm.program.items {
                let (iname, ispan) = item_name_and_span(item);
                if child_segs.contains(iname) {
                    let mut conflict_path = base_path.clone();
                    conflict_path.push(iname.to_string());
                    diags.push(
                        Diagnostic::error_key(
                            "E_MOD_PATH_CONFLICT",
                            "E_MOD_PATH_CONFLICT.msg",
                            &pm.display_path,
                            ispan,
                        )
                        .with_arg("path", conflict_path.join("::")),
                    );
                }
            }
        }
    }

    // 4. 构建全仓顶层符号表、规范键、Rust 零碰撞命名空间标识符与版本化展示名
    let mut info = new_builtin_type_info();
    let mut all_item_meta: HashMap<String, ItemMeta> = HashMap::new();
    let mut symbol_defs: HashMap<String, (PathBuf, Span)> = HashMap::new();
    let mut mod_raw_items: Vec<HashMap<String, ImportedSym>> =
        vec![HashMap::new(); parsed_modules.len()];
    let mut unit_suffix_by_key: HashMap<String, String> = HashMap::new();

    all_item_meta.insert(
        "Console".to_string(),
        ItemMeta {
            canonical_key: "Console".to_string(),
            def_name: "Console".to_string(),
            kind: SymKind::Effect,
            pkg_id: 0,
            mod_id: 0,
            vis: Visibility::Pub,
            forbidden_in_hotfix: false,
            canonical_effect_id: Some("Console".to_string()),
        },
    );
    info.type_display
        .insert("Console".to_string(), "Console".to_string());
    register_builtin_trait_meta(&mut all_item_meta);

    for pm in &parsed_modules {
        let pkg = &graph.packages[pm.pkg_id];
        let is_multi = graph.has_multi_bucket_names.contains(&pkg.name);

        for item in &pm.program.items {
            if matches!(item, Item::Impl(_)) {
                continue;
            }
            let (iname, ispan) = item_name_and_span(item);
            let ivis = item_vis(item);
            let ikind = item_sym_kind(item);
            let canonical_key = format!("{}{iname}", pm.key_prefix);

            // 若同模块出现重名项，保留首次注册供导入解析，Checker 会继续报 `E_DUP_*`
            if mod_raw_items[pm.mod_id].contains_key(iname) {
                continue;
            }

            symbol_defs.insert(canonical_key.clone(), (pm.abs_path.clone(), ispan));

            let disp = if is_multi {
                format!("{}@{}::{iname}", pkg.name, pkg.version)
            } else {
                iname.to_string()
            };
            info.type_display.insert(canonical_key.clone(), disp);

            let canonical_effect_id = match item {
                Item::Unit(u) => {
                    info.type_rust_names.insert(
                        canonical_key.clone(),
                        format!("__j_p{}_m{}_t__{iname}", pm.pkg_id, pm.mod_id),
                    );
                    if let Some((ref tag, _)) = u.suffix {
                        unit_suffix_by_key.insert(canonical_key.clone(), tag.clone());
                    }
                    None
                }
                Item::Struct(_) | Item::StateBlock(_) | Item::Enum(_) => {
                    info.type_rust_names.insert(
                        canonical_key.clone(),
                        format!("__j_p{}_m{}_t__{iname}", pm.pkg_id, pm.mod_id),
                    );
                    None
                }
                Item::StateMachine(_) => {
                    info.sm_rust_names.insert(
                        canonical_key.clone(),
                        (
                            format!("__j_p{}_m{}_sm_s__{iname}", pm.pkg_id, pm.mod_id),
                            format!("__j_p{}_m{}_sm_e__{iname}", pm.pkg_id, pm.mod_id),
                            format!("__j_p{}_m{}_sm_err__{iname}", pm.pkg_id, pm.mod_id),
                        ),
                    );
                    None
                }
                Item::Fn(_) => {
                    info.fn_rust_names.insert(
                        canonical_key.clone(),
                        format!("__j_p{}_m{}_f__{iname}", pm.pkg_id, pm.mod_id),
                    );
                    None
                }
                Item::Const(_) | Item::Trait(_) | Item::Impl(_) => None,
                Item::Effect(_) => {
                    info.effect_rust_names.insert(
                        canonical_key.clone(),
                        format!("__j_p{}_m{}_e__{iname}", pm.pkg_id, pm.mod_id),
                    );
                    info.effect_param_names.insert(
                        canonical_key.clone(),
                        format!("__jian_eff_p{}_m{}__{iname}", pm.pkg_id, pm.mod_id),
                    );
                    let eff_id = if is_builtin_or_reserved_system_effect(iname) {
                        iname.to_string()
                    } else if is_multi {
                        format!("{}@{}::{iname}", pkg.name, pkg.bucket)
                    } else {
                        format!("{}::{iname}", pkg.name)
                    };
                    Some(eff_id)
                }
            };

            let forbidden_in_hotfix =
                ikind == SymKind::Effect && is_forbidden_hotfix_effect_name(iname);
            let meta = ItemMeta {
                canonical_key: canonical_key.clone(),
                def_name: iname.to_string(),
                kind: ikind,
                pkg_id: pm.pkg_id,
                mod_id: pm.mod_id,
                vis: ivis,
                forbidden_in_hotfix,
                canonical_effect_id,
            };
            all_item_meta.insert(canonical_key.clone(), meta);

            mod_raw_items[pm.mod_id].insert(
                iname.to_string(),
                ImportedSym {
                    canonical_key,
                    kind: ikind,
                    def_name: iname.to_string(),
                    pkg_id: pm.pkg_id,
                    mod_id: pm.mod_id,
                    vis: ivis,
                },
            );
        }
    }

    // 5. 解析每个模块的 `import` 声明，构建全局模块依赖图与同包模块环检
    let mut mod_edges: Vec<Vec<(usize, Span)>> = vec![Vec::new(); parsed_modules.len()];
    let mut intra_pkg_edges: HashMap<usize, Vec<(usize, usize, Span)>> = HashMap::new();

    for mod_id in 0..parsed_modules.len() {
        let cur_pkg_id = parsed_modules[mod_id].pkg_id;
        let cur_display = parsed_modules[mod_id].display_path.clone();
        let cur_kind = parsed_modules[mod_id].effective_kind;
        let cur_prefix = parsed_modules[mod_id].key_prefix.clone();
        let imports = parsed_modules[mod_id].program.imports.clone();
        let local_syms = mod_raw_items[mod_id].clone();

        let mut scope = ModuleScope {
            is_multi_module: true,
            pkg_id: cur_pkg_id,
            mod_id,
            module_kind: cur_kind,
            key_prefix: cur_prefix,
            imported_syms: HashMap::new(),
            imported_mods: HashMap::new(),
            local_syms,
            active_unit_suffixes: HashMap::from([
                ("px".to_string(), "Price".to_string()),
                ("qty".to_string(), "Qty".to_string()),
                ("nt".to_string(), "Notional".to_string()),
            ]),
            item_meta: all_item_meta.clone(),
        };

        let cur_pkg = &graph.packages[cur_pkg_id];
        for imp in &imports {
            if imp.path.is_empty() {
                continue;
            }
            if crate::std_host::is_std_host_import(imp) {
                crate::std_host::apply_std_host_import(
                    imp,
                    &mut scope,
                    &mut info,
                    Some(&mut all_item_meta),
                    &cur_display,
                    &mut diags,
                );
                continue;
            }
            if crate::std_hot::is_std_hot_import(imp) {
                crate::std_hot::apply_std_hot_import(
                    imp,
                    &mut scope,
                    &mut info,
                    Some(&mut all_item_meta),
                    &cur_display,
                    &mut diags,
                );
                continue;
            }
            let first = &imp.path[0];
            let target_pkg_id = if first == "pkg" {
                cur_pkg_id
            } else if let Some(dep) = cur_pkg.deps.iter().find(|d| &d.alias == first) {
                dep.target_pkg_id
            } else {
                diags.push(
                    Diagnostic::error_key(
                        "E_IMPORT_UNDECLARED_DEP",
                        "E_IMPORT_UNDECLARED_DEP.msg",
                        &cur_display,
                        imp.span,
                    )
                    .with_arg("pkg", first),
                );
                continue;
            };

            let rest = &imp.path[1..];
            // 严禁冗余书写 `pkg::lib::...` / `pkg::main::...` / `<dep>::lib::...` / `<dep>::main::...`
            if rest
                .first()
                .is_some_and(|s| s == "lib" || s == "main")
            {
                diags.push(
                    Diagnostic::error_key(
                        "E_IMPORT_UNKNOWN_MODULE",
                        "E_IMPORT_UNKNOWN_MODULE.msg",
                        &cur_display,
                        imp.span,
                    )
                    .with_arg("path", imp.path.join("::")),
                );
                continue;
            }

            match &imp.kind {
                ImportKind::Wildcard => {
                    // 语法阶段已报 `E_IMPORT_WILDCARD_FORBIDDEN`，此处跳过避免噪声叠加
                }
                ImportKind::Single { alias } => {
                    let alias_str = alias.as_ref().map(|(s, _)| s.as_str());
                    // 优先按完整模块路径解析（含空 `rest` 指向目标包 `src/lib.jian`）
                    let full_mod_key = (target_pkg_id, rest.to_vec());
                    if let Some(&target_mod_id) = pkg_mod_lookup.get(&full_mod_key) {
                        let bind_name = alias_str
                            .unwrap_or_else(|| imp.path.last().map_or("", String::as_str));
                        if check_import_bind_conflict(
                            &scope,
                            bind_name,
                            &cur_display,
                            imp.span,
                            &mut diags,
                        ) {
                            scope.imported_mods.insert(
                                bind_name.to_string(),
                                ImportedMod {
                                    pkg_id: target_pkg_id,
                                    mod_id: target_mod_id,
                                    display_path: imp.path.join("::"),
                                    items: mod_raw_items[target_mod_id].clone(),
                                },
                            );
                        }
                        mod_edges[mod_id].push((target_mod_id, imp.span));
                        if target_pkg_id == cur_pkg_id {
                            intra_pkg_edges.entry(cur_pkg_id).or_default().push((
                                mod_id,
                                target_mod_id,
                                imp.span,
                            ));
                        }
                    } else if !rest.is_empty() {
                        // 退化为单符号导入：`path = [pkg/dep, mod..., Sym]`
                        let parent_mod_segs = rest[..rest.len() - 1].to_vec();
                        let sym_name = rest.last().unwrap();
                        if let Some(&target_mod_id) =
                            pkg_mod_lookup.get(&(target_pkg_id, parent_mod_segs.clone()))
                        {
                            mod_edges[mod_id].push((target_mod_id, imp.span));
                            if target_pkg_id == cur_pkg_id {
                                intra_pkg_edges.entry(cur_pkg_id).or_default().push((
                                    mod_id,
                                    target_mod_id,
                                    imp.span,
                                ));
                            }
                            let target_mod_disp = if parent_mod_segs.is_empty() {
                                first.clone()
                            } else {
                                format!("{first}::{}", parent_mod_segs.join("::"))
                            };
                            import_single_symbol(
                                &mut scope,
                                &mod_raw_items[target_mod_id],
                                &target_mod_disp,
                                sym_name,
                                alias_str,
                                &imp.path.join("::"),
                                &cur_display,
                                imp.span,
                                &unit_suffix_by_key,
                                &mut diags,
                            );
                        } else {
                            diags.push(
                                Diagnostic::error_key(
                                    "E_IMPORT_UNKNOWN_MODULE",
                                    "E_IMPORT_UNKNOWN_MODULE.msg",
                                    &cur_display,
                                    imp.span,
                                )
                                .with_arg("path", imp.path.join("::")),
                            );
                        }
                    } else {
                        diags.push(
                            Diagnostic::error_key(
                                "E_IMPORT_UNKNOWN_MODULE",
                                "E_IMPORT_UNKNOWN_MODULE.msg",
                                &cur_display,
                                imp.span,
                            )
                            .with_arg("path", imp.path.join("::")),
                        );
                    }
                }
                ImportKind::Group(items) => {
                    let mod_key = (target_pkg_id, rest.to_vec());
                    let Some(&target_mod_id) = pkg_mod_lookup.get(&mod_key) else {
                        diags.push(
                            Diagnostic::error_key(
                                "E_IMPORT_UNKNOWN_MODULE",
                                "E_IMPORT_UNKNOWN_MODULE.msg",
                                &cur_display,
                                imp.span,
                            )
                            .with_arg("path", imp.path.join("::")),
                        );
                        continue;
                    };
                    mod_edges[mod_id].push((target_mod_id, imp.span));
                    if target_pkg_id == cur_pkg_id {
                        intra_pkg_edges.entry(cur_pkg_id).or_default().push((
                            mod_id,
                            target_mod_id,
                            imp.span,
                        ));
                    }
                    let target_mod_disp = imp.path.join("::");
                    for item in items {
                        if item.is_wildcard {
                            continue;
                        }
                        let full_sym = format!("{target_mod_disp}::{}", item.name);
                        import_single_symbol(
                            &mut scope,
                            &mod_raw_items[target_mod_id],
                            &target_mod_disp,
                            &item.name,
                            item.alias.as_ref().map(|(s, _)| s.as_str()),
                            &full_sym,
                            &cur_display,
                            item.span,
                            &unit_suffix_by_key,
                            &mut diags,
                        );
                    }
                }
            }
        }

        parsed_modules[mod_id].scope = scope;
    }

    // 5b. 同包模块循环导入检测（`E_MOD_CYCLE`）并构建确定性模块检查拓扑序
    let mut ordered_mod_ids: Vec<usize> = Vec::with_capacity(parsed_modules.len());
    for pkg in &graph.packages {
        let Some(mids) = pkg_mod_ids.get(&pkg.id) else {
            continue;
        };
        let edges = intra_pkg_edges
            .get(&pkg.id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sorted = topo_sort_pkg_modules(mids, edges, &parsed_modules, &mut diags);
        ordered_mod_ids.extend(sorted);
    }

    // 5c. 全局冷热传递依赖防火墙（`E_STATE_DEPENDS_ON_HOTFIX`）：
    //     1) `state` 包直接/传递依赖 `hotfix` 包；
    //     2) 任何 `state module` 经任意条 `import` 边（含 `state -> normal -> hotfix`）可达 `hotfix module`。
    check_state_to_hotfix_isolation(&graph, &parsed_modules, &mod_edges, &mut diags);

    // 6. 锁步运行 `Checker`（跨模块前向可见、零顺序依赖，含 trait/impl/单态化与统一拓扑 const DAG）
    let mut checker = Checker::new("", info, ModuleScope::default());
    // 6a. 收集所有模块类型名、特征名与顶层 const/const fn 名（并回写每模块本地 unit 后缀至 `parsed_modules[mid].scope`）
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.collect_module_type_names(&pm.program);
        parsed_modules[mid].scope.active_unit_suffixes =
            checker.scope.active_unit_suffixes.clone();
    }
    // 6b-0. 统一拓扑 DAG 解析类型容量/派生、`const fn` 体校验与 `jian-vm` Tier-0 常量沙盒求值
    {
        let dag_mods: Vec<crate::const_eval::DagModInput<'_>> = ordered_mod_ids
            .iter()
            .map(|&mid| {
                let pm = &parsed_modules[mid];
                crate::const_eval::DagModInput {
                    mod_id: pm.mod_id,
                    file: pm.display_path.clone(),
                    scope: pm.scope.clone(),
                    base_dir: Some(graph.packages[pm.pkg_id].root_dir.clone()),
                    program: &pm.program,
                }
            })
            .collect();
        checker.run_unified_const_dag(&dag_mods);
    }
    // 6b-1. 收集所有模块特征签名（跨模块 `impl` 与泛型函数约束依赖）
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.collect_module_trait_sigs(&pm.program);
    }
    // 6b-2. 收集所有模块字段、变体、状态机、效应与函数（含泛型函数）签名
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.collect_module_sigs(pm.mod_id, &pm.program);
    }
    // 6b-2b. 校验并注册所有模块 `@derive(...)` 白名单派生契约（先于用户 `impl` 以捕获重复实现）
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.collect_module_derives(pm.mod_id, &pm.program);
    }
    // 6b-3. 收集并校验所有模块 `impl`（孤儿规则、Coherence、上限子集律）
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.collect_module_impls(pm.mod_id, &pm.program);
    }
    // 6c. 全局签名就绪后执行递归环、非逃逸视图禁止入字段、冷态零堆穿透、复合线性禁入容器、256KB 栈上限检验
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.validate_module_types_post_sigs(&pm.program);
    }
    // 6d. 检查全部模块的函数体、impl 方法体与状态机规则
    for &mid in &ordered_mod_ids {
        let pm = &parsed_modules[mid];
        let pkg_root = graph.packages[pm.pkg_id].root_dir.clone();
        checker.switch_module_with_base(&pm.display_path, pm.scope.clone(), Some(pkg_root));
        checker.check_module_bodies(&pm.program);
    }
    // 6e. 排空编译期泛型单态化工作表
    let mod_table: Vec<(usize, String, ModuleScope, &Program)> = parsed_modules
        .iter()
        .map(|pm| (pm.mod_id, pm.display_path.clone(), pm.scope.clone(), &pm.program))
        .collect();
    checker.run_monomorphization(&mod_table, &mut next_expr_id);

    diags.extend(checker.diags);
    let info = checker.info;

    // 7. 6 类公开签名可见性泄露审计（`E_VISIBILITY_LEAK`）
    audit_visibility_leaks(&parsed_modules, &info, &all_item_meta, &mut diags);

    // 8. 自底向上规范效应汇总、`allow_effects` 越权拦截（`E_PKG_UNDECLARED_EFFECT`）与 `--frozen` 锁效应核验
    let pkg_required_effects = aggregate_and_verify_pkg_effects(
        &graph,
        &parsed_modules,
        &info,
        &all_item_meta,
        &mut diags,
    );

    let has_errs = diags.iter().any(|d| d.severity == Severity::Error);
    if opts.frozen && !has_errs {
        if let Err(lock_errs) = verify_lock_effects(&graph, &pkg_required_effects) {
            diags.extend(lock_errs);
        }
    }

    ProjectCheckOutput {
        graph,
        modules: parsed_modules,
        info,
        diagnostics: diags,
        pkg_required_effects,
        symbol_defs,
    }
}

fn item_name_and_span(item: &Item) -> (&str, Span) {
    match item {
        Item::Unit(u) => (&u.name, u.span),
        Item::Struct(s) => (&s.name, s.span),
        Item::StateBlock(sb) => (&sb.name, sb.span),
        Item::Enum(e) => (&e.name, e.span),
        Item::StateMachine(sm) => (&sm.name, sm.span),
        Item::Effect(e) => (&e.name, e.span),
        Item::Fn(f) => (&f.name, f.span),
        Item::Const(c) => (&c.name, c.span),
        Item::Trait(t) => (&t.name, t.span),
        Item::Impl(im) => (&im.label, im.span),
    }
}

fn item_vis(item: &Item) -> Visibility {
    match item {
        Item::Unit(u) => u.vis,
        Item::Struct(s) => s.vis,
        Item::StateBlock(sb) => sb.vis,
        Item::Enum(e) => e.vis,
        Item::StateMachine(sm) => sm.vis,
        Item::Effect(e) => e.vis,
        Item::Fn(f) => f.vis,
        Item::Const(c) => c.vis,
        Item::Trait(t) => t.vis,
        Item::Impl(_) => Visibility::Private,
    }
}

fn item_sym_kind(item: &Item) -> SymKind {
    match item {
        Item::Unit(_) => SymKind::Unit,
        Item::Struct(_) => SymKind::Struct,
        Item::StateBlock(_) => SymKind::StateBlock,
        Item::Enum(_) => SymKind::Enum,
        Item::StateMachine(_) => SymKind::StateMachine,
        Item::Effect(_) => SymKind::Effect,
        Item::Fn(_) => SymKind::Fn,
        Item::Const(_) => SymKind::Const,
        Item::Trait(_) => SymKind::Trait,
        Item::Impl(_) => SymKind::Trait,
    }
}

fn check_import_bind_conflict(
    scope: &ModuleScope,
    bind_name: &str,
    file: &str,
    span: Span,
    diags: &mut Vec<Diagnostic>,
) -> bool {
    if is_reserved_type_name(bind_name)
        || bind_name == "Console"
        || scope.local_syms.contains_key(bind_name)
        || scope.imported_syms.contains_key(bind_name)
        || scope.imported_mods.contains_key(bind_name)
    {
        diags.push(
            Diagnostic::error_key(
                "E_IMPORT_NAME_CONFLICT",
                "E_IMPORT_NAME_CONFLICT.msg",
                file,
                span,
            )
            .with_arg("name", bind_name),
        );
        false
    } else {
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn import_single_symbol(
    scope: &mut ModuleScope,
    target_items: &HashMap<String, ImportedSym>,
    target_mod_disp: &str,
    sym_name: &str,
    alias: Option<&str>,
    full_sym_disp: &str,
    cur_display: &str,
    span: Span,
    unit_suffix_by_key: &HashMap<String, String>,
    diags: &mut Vec<Diagnostic>,
) {
    let Some(sym) = target_items.get(sym_name) else {
        diags.push(
            Diagnostic::error_key(
                "E_IMPORT_UNKNOWN_SYMBOL",
                "E_IMPORT_UNKNOWN_SYMBOL.msg",
                cur_display,
                span,
            )
            .with_arg("module", target_mod_disp)
            .with_arg("symbol", sym_name),
        );
        return;
    };
    if !scope.can_access(sym.pkg_id, sym.mod_id, sym.vis) {
        diags.push(
            Diagnostic::error_key("E_VISIBILITY_ITEM", "E_VISIBILITY_ITEM.msg", cur_display, span)
                .with_arg("symbol", full_sym_disp),
        );
        return;
    }
    let bind_name = alias.unwrap_or(sym_name);
    if !check_import_bind_conflict(scope, bind_name, cur_display, span, diags) {
        return;
    }
    // 若显式导入自定义 `unit`，按规约激活其字面量后缀并防双后缀冲突
    if sym.kind == SymKind::Unit {
        if let Some(suf) = unit_suffix_by_key.get(&sym.canonical_key) {
            if let Some(existing) = scope.active_unit_suffixes.get(suf) {
                if existing != &sym.canonical_key {
                    diags.push(
                        Diagnostic::error_key(
                            "E_DUP_UNIT_SUFFIX",
                            "E_DUP_UNIT_SUFFIX.msg",
                            cur_display,
                            span,
                        )
                        .with_arg("suffix", suf)
                        .with_symbol(suf),
                    );
                }
            } else {
                scope
                    .active_unit_suffixes
                    .insert(suf.clone(), sym.canonical_key.clone());
            }
        }
    }
    scope.imported_syms.insert(bind_name.to_string(), sym.clone());
}

fn topo_sort_pkg_modules(
    mids: &[usize],
    edges: &[(usize, usize, Span)],
    parsed_modules: &[ParsedModule],
    diags: &mut Vec<Diagnostic>,
) -> Vec<usize> {
    let mut adj: BTreeMap<usize, Vec<(usize, Span)>> = BTreeMap::new();
    for &m in mids {
        adj.insert(m, Vec::new());
    }
    for &(from, to, sp) in edges {
        if from == to {
            let label = mod_label(&parsed_modules[from]);
            diags.push(
                Diagnostic::error_key(
                    "E_MOD_CYCLE",
                    "E_MOD_CYCLE.msg",
                    &parsed_modules[from].display_path,
                    sp,
                )
                .with_arg("cycle", format!("{label} -> {label}")),
            );
            continue;
        }
        adj.entry(from).or_default().push((to, sp));
    }

    let mut state: HashMap<usize, u8> = HashMap::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut order: Vec<usize> = Vec::new();
    let mut reported_cycle = false;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        u: usize,
        adj: &BTreeMap<usize, Vec<(usize, Span)>>,
        parsed_modules: &[ParsedModule],
        state: &mut HashMap<usize, u8>,
        stack: &mut Vec<usize>,
        order: &mut Vec<usize>,
        reported_cycle: &mut bool,
        diags: &mut Vec<Diagnostic>,
    ) {
        state.insert(u, 1);
        stack.push(u);
        if let Some(nbrs) = adj.get(&u) {
            for &(v, sp) in nbrs {
                match state.get(&v).copied().unwrap_or(0) {
                    0 => dfs(
                        v,
                        adj,
                        parsed_modules,
                        state,
                        stack,
                        order,
                        reported_cycle,
                        diags,
                    ),
                    1 if !*reported_cycle => {
                        *reported_cycle = true;
                        let pos = stack.iter().position(|&x| x == v).unwrap_or(0);
                        let mut parts: Vec<String> = stack[pos..]
                            .iter()
                            .map(|&m| mod_label(&parsed_modules[m]))
                            .collect();
                        parts.push(mod_label(&parsed_modules[v]));
                        diags.push(
                            Diagnostic::error_key(
                                "E_MOD_CYCLE",
                                "E_MOD_CYCLE.msg",
                                &parsed_modules[u].display_path,
                                sp,
                            )
                            .with_arg("cycle", parts.join(" -> ")),
                        );
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(u, 2);
        order.push(u);
    }

    for &m in mids {
        if state.get(&m).copied().unwrap_or(0) == 0 {
            dfs(
                m,
                &adj,
                parsed_modules,
                &mut state,
                &mut stack,
                &mut order,
                &mut reported_cycle,
                diags,
            );
        }
    }
    order
}

fn mod_label(pm: &ParsedModule) -> String {
    if pm.mod_path.is_empty() {
        "lib".to_string()
    } else {
        pm.mod_path.join("::")
    }
}

fn check_state_to_hotfix_isolation(
    graph: &ResolvedGraph,
    parsed_modules: &[ParsedModule],
    mod_edges: &[Vec<(usize, Span)>],
    diags: &mut Vec<Diagnostic>,
) {
    // 1. 包级依赖图：任意 `layer = "state"` 包不得直接或传递依赖 `layer = "hotfix"` 包或内含 `hotfix module` 的包
    let pkg_has_hotfix_mod: HashSet<usize> = parsed_modules
        .iter()
        .filter(|pm| pm.effective_kind == ModuleKind::Hotfix)
        .map(|pm| pm.pkg_id)
        .collect();
    for pkg in &graph.packages {
        if pkg.layer != PkgLayer::State {
            continue;
        }
        let mut visited = HashSet::new();
        let mut q = VecDeque::new();
        for d in &pkg.deps {
            if visited.insert(d.target_pkg_id) {
                q.push_back((d.target_pkg_id, d.dep_span));
            }
        }
        while let Some((cur, root_span)) = q.pop_front() {
            let target = &graph.packages[cur];
            if target.layer == PkgLayer::Hotfix || pkg_has_hotfix_mod.contains(&cur) {
                diags.push(
                    Diagnostic::error_key(
                        "E_STATE_DEPENDS_ON_HOTFIX",
                        "E_STATE_DEPENDS_ON_HOTFIX.msg",
                        &pkg.manifest_display,
                        root_span,
                    )
                    .with_arg("state_owner", &pkg.name)
                    .with_arg("hotfix_target", &target.name),
                );
                break;
            }
            for nd in &target.deps {
                if visited.insert(nd.target_pkg_id) {
                    q.push_back((nd.target_pkg_id, root_span));
                }
            }
        }
    }

    // 2. 模块级传递闭包：任意 `state module` 经由 `normal` 跳板间接到达 `hotfix module` 必须阻断
    for pm in parsed_modules {
        if pm.effective_kind != ModuleKind::State {
            continue;
        }
        let mut visited = HashSet::new();
        let mut q = VecDeque::new();
        visited.insert(pm.mod_id);
        for &(nxt, sp) in &mod_edges[pm.mod_id] {
            if visited.insert(nxt) {
                q.push_back((nxt, sp));
            }
        }
        while let Some((cur_mid, first_imp_span)) = q.pop_front() {
            let target = &parsed_modules[cur_mid];
            if target.effective_kind == ModuleKind::Hotfix {
                diags.push(
                    Diagnostic::error_key(
                        "E_STATE_DEPENDS_ON_HOTFIX",
                        "E_STATE_DEPENDS_ON_HOTFIX.msg",
                        &pm.display_path,
                        first_imp_span,
                    )
                    .with_arg("state_owner", &pm.display_path)
                    .with_arg("hotfix_target", &target.display_path),
                );
                break;
            }
            for &(nxt, _) in &mod_edges[cur_mid] {
                if visited.insert(nxt) {
                    q.push_back((nxt, first_imp_span));
                }
            }
        }
    }
}

fn vis_rank(v: Visibility) -> u8 {
    match v {
        Visibility::Private => 0,
        Visibility::PubPkg => 1,
        Visibility::Pub => 2,
    }
}

fn min_vis(a: Visibility, b: Visibility) -> Visibility {
    if vis_rank(a) <= vis_rank(b) {
        a
    } else {
        b
    }
}

fn collect_ty_ref_keys(ty: &Ty, out: &mut Vec<String>) {
    match ty {
        Ty::Struct(k)
        | Ty::StateBlock(k)
        | Ty::StateView(k)
        | Ty::Enum(k)
        | Ty::StateMachine(k)
        | Ty::StateMachineEvent(k)
        | Ty::StateMachineError(k) => out.push(k.clone()),
        Ty::Fixed { name, .. } => {
            if !matches!(name.as_str(), "Price" | "Qty" | "Notional") {
                out.push(name.clone());
            }
        }
        Ty::Option(i)
        | Ty::Array(i, _)
        | Ty::Slice(i)
        | Ty::RingBuf(i, _)
        | Ty::HotList(i)
        | Ty::HotSet(i) => {
            collect_ty_ref_keys(i, out);
        }
        Ty::Result(ok, err) | Ty::HotMap(ok, err) => {
            collect_ty_ref_keys(ok, out);
            collect_ty_ref_keys(err, out);
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn check_leaks_against(
    owner_name: &str,
    owner_limit: Visibility,
    ref_keys: &[String],
    file: &str,
    span: Span,
    info: &TypeInfo,
    all_item_meta: &HashMap<String, ItemMeta>,
    diags: &mut Vec<Diagnostic>,
) {
    if vis_rank(owner_limit) == 0 {
        return;
    }
    let mut seen = HashSet::new();
    for rk in ref_keys {
        if !seen.insert(rk.as_str()) {
            continue;
        }
        if let Some(meta) = all_item_meta.get(rk) {
            if vis_rank(meta.vis) < vis_rank(owner_limit) {
                let leaked_disp = info
                    .type_display
                    .get(rk)
                    .cloned()
                    .unwrap_or_else(|| meta.def_name.clone());
                diags.push(
                    Diagnostic::error_key(
                        "E_VISIBILITY_LEAK",
                        "E_VISIBILITY_LEAK.msg",
                        file,
                        span,
                    )
                    .with_arg("owner", owner_name)
                    .with_arg("leaked", leaked_disp),
                );
            }
        }
    }
}

/// 6 类公开签名可见性泄露审计（`Struct` / `StateBlock` / `Enum` / `StateMachine` / `Unit` / `Effect`）。
fn audit_visibility_leaks(
    parsed_modules: &[ParsedModule],
    info: &TypeInfo,
    all_item_meta: &HashMap<String, ItemMeta>,
    diags: &mut Vec<Diagnostic>,
) {
    for pm in parsed_modules {
        for item in &pm.program.items {
            match item {
                Item::Fn(f) if vis_rank(f.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, f.name);
                    let mut refs = Vec::new();
                    if let Some((ptys, rty, effs)) = info.fn_sigs.get(&key) {
                        for pt in ptys {
                            collect_ty_ref_keys(pt, &mut refs);
                        }
                        collect_ty_ref_keys(rty, &mut refs);
                        for ek in effs {
                            refs.push(ek.clone());
                        }
                    }
                    if let Some(gdef) = info.generic_fns.get(&key) {
                        for tp in &gdef.type_params {
                            refs.push(tp.bound_trait.clone());
                            if let Some((_, ref aty)) = tp.assoc_eq {
                                collect_ty_ref_keys(aty, &mut refs);
                            }
                        }
                    }
                    if let Some(reads) = info.fn_reads.get(&key) {
                        for sk in reads {
                            refs.push(sk.clone());
                        }
                    }
                    check_leaks_against(
                        &f.name,
                        f.vis,
                        &refs,
                        &pm.display_path,
                        f.span,
                        info,
                        all_item_meta,
                        diags,
                    );
                }
                Item::Const(c) if vis_rank(c.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, c.name);
                    if let Some(cd) = info.const_defs.get(&key) {
                        let mut refs = Vec::new();
                        collect_ty_ref_keys(&cd.ty, &mut refs);
                        check_leaks_against(
                            &c.name,
                            c.vis,
                            &refs,
                            &pm.display_path,
                            c.span,
                            info,
                            all_item_meta,
                            diags,
                        );
                    }
                }
                Item::Trait(t) if vis_rank(t.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, t.name);
                    if let Some(td) = info.traits.get(&key) {
                        let mut refs = Vec::new();
                        for m in td.methods.values() {
                            for pt in &m.params {
                                collect_ty_ref_keys(pt, &mut refs);
                            }
                            collect_ty_ref_keys(&m.ret_ty, &mut refs);
                            for r in &m.reads {
                                refs.push(r.clone());
                            }
                            for ek in &m.effects {
                                refs.push(ek.clone());
                            }
                        }
                        check_leaks_against(
                            &t.name,
                            t.vis,
                            &refs,
                            &pm.display_path,
                            t.span,
                            info,
                            all_item_meta,
                            diags,
                        );
                    }
                }
                Item::Impl(im) => {
                    // `impl` 的关联类型绑定须满足 `vis(AssocTy) >= min_vis(Trait, TargetType)`（闭环 Major-02 / T1-11）
                    let mut target_keys = Vec::new();
                    if let Some((_, im_def)) = info
                        .impls
                        .iter()
                        .find(|(_, d)| d.ast_loc == Some((pm.mod_id, pm.program.items.iter().position(|it| std::ptr::eq(it, item)).unwrap_or(usize::MAX))))
                    {
                        let trait_vis = all_item_meta
                            .get(&im_def.trait_key)
                            .map_or(Visibility::Pub, |m| m.vis);
                        collect_ty_ref_keys(&im_def.target_ty, &mut target_keys);
                        let target_vis = target_keys
                            .iter()
                            .filter_map(|k| all_item_meta.get(k).map(|m| m.vis))
                            .fold(Visibility::Pub, min_vis);
                        let limit = min_vis(trait_vis, target_vis);
                        if vis_rank(limit) > 0 {
                            let mut assoc_refs = Vec::new();
                            for aty in im_def.assoc_types.values() {
                                collect_ty_ref_keys(aty, &mut assoc_refs);
                            }
                            check_leaks_against(
                                &im.label,
                                limit,
                                &assoc_refs,
                                &pm.display_path,
                                im.span,
                                info,
                                all_item_meta,
                                diags,
                            );
                        }
                    }
                }
                Item::Struct(s) if vis_rank(s.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, s.name);
                    if let Some(sd) = info.structs.get(&key) {
                        for (idx, (fname, fty)) in sd.fields.iter().enumerate() {
                            let fvis = sd.field_vis.get(idx).copied().unwrap_or(Visibility::Private);
                            let limit = min_vis(s.vis, fvis);
                            if vis_rank(limit) == 0 {
                                continue;
                            }
                            let mut refs = Vec::new();
                            collect_ty_ref_keys(fty, &mut refs);
                            let fspan = s.fields.get(idx).map_or(s.span, |fd| fd.span);
                            check_leaks_against(
                                &format!("{}.{fname}", s.name),
                                limit,
                                &refs,
                                &pm.display_path,
                                fspan,
                                info,
                                all_item_meta,
                                diags,
                            );
                        }
                    }
                }
                Item::StateBlock(sb) if vis_rank(sb.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, sb.name);
                    if let Some(def) = info.state_blocks.get(&key) {
                        for (idx, (fname, fty)) in def.fields.iter().enumerate() {
                            let fvis =
                                def.field_vis.get(idx).copied().unwrap_or(Visibility::Private);
                            let limit = min_vis(sb.vis, fvis);
                            if vis_rank(limit) == 0 {
                                continue;
                            }
                            let mut refs = Vec::new();
                            collect_ty_ref_keys(fty, &mut refs);
                            let fspan = sb.fields.get(idx).map_or(sb.span, |fd| fd.span);
                            check_leaks_against(
                                &format!("{}.{fname}", sb.name),
                                limit,
                                &refs,
                                &pm.display_path,
                                fspan,
                                info,
                                all_item_meta,
                                diags,
                            );
                        }
                    }
                }
                Item::Enum(e) if vis_rank(e.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, e.name);
                    if let Some(ed) = info.enums.get(&key) {
                        let mut refs = Vec::new();
                        for v in &ed.variants {
                            match &v.kind {
                                EnumVariantDefKind::Unit => {}
                                EnumVariantDefKind::Tuple(ts) => {
                                    for t in ts {
                                        collect_ty_ref_keys(t, &mut refs);
                                    }
                                }
                                EnumVariantDefKind::Struct(fs) => {
                                    for (_, t) in fs {
                                        collect_ty_ref_keys(t, &mut refs);
                                    }
                                }
                            }
                        }
                        check_leaks_against(
                            &e.name,
                            e.vis,
                            &refs,
                            &pm.display_path,
                            e.span,
                            info,
                            all_item_meta,
                            diags,
                        );
                    }
                }
                Item::StateMachine(sm) if vis_rank(sm.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, sm.name);
                    if let Some(def) = info.state_machines.get(&key) {
                        let mut refs = Vec::new();
                        for (_, fs, _) in &def.states {
                            for (_, t) in fs {
                                collect_ty_ref_keys(t, &mut refs);
                            }
                        }
                        for (_, fs) in &def.events {
                            for (_, t) in fs {
                                collect_ty_ref_keys(t, &mut refs);
                            }
                        }
                        check_leaks_against(
                            &sm.name,
                            sm.vis,
                            &refs,
                            &pm.display_path,
                            sm.span,
                            info,
                            all_item_meta,
                            diags,
                        );
                    }
                }
                Item::Effect(e) if vis_rank(e.vis) > 0 => {
                    let key = format!("{}{}", pm.key_prefix, e.name);
                    if let Some(methods) = info.effect_sigs.get(&key) {
                        let mut refs = Vec::new();
                        for (ptys, rty) in methods.values() {
                            for pt in ptys {
                                collect_ty_ref_keys(pt, &mut refs);
                            }
                            collect_ty_ref_keys(rty, &mut refs);
                        }
                        check_leaks_against(
                            &e.name,
                            e.vis,
                            &refs,
                            &pm.display_path,
                            e.span,
                            info,
                            all_item_meta,
                            diags,
                        );
                    }
                }
                _ => {}
            }
        }
    }
}

/// 自底向上汇总各包静态所需效应（含依赖传递），并对每条依赖边执行限定身份 `allow_effects` 校验。
fn aggregate_and_verify_pkg_effects(
    graph: &ResolvedGraph,
    parsed_modules: &[ParsedModule],
    info: &TypeInfo,
    all_item_meta: &HashMap<String, ItemMeta>,
    diags: &mut Vec<Diagnostic>,
) -> HashMap<usize, Vec<String>> {
    // 1. 按包收集自身所有函数签名及 `impl` 方法 `uses [...]` 中声明的规范效应 ID（闭环 Major-02 / T1-11）
    let mut direct_effs: HashMap<usize, BTreeSet<String>> = HashMap::new();
    for pm in parsed_modules {
        let entry = direct_effs.entry(pm.pkg_id).or_default();
        for item in &pm.program.items {
            if let Item::Fn(f) = item {
                let fn_key = format!("{}{}", pm.key_prefix, f.name);
                if let Some((_, _, effs)) = info.fn_sigs.get(&fn_key) {
                    for ek in effs {
                        if let Some(id) = all_item_meta
                            .get(ek)
                            .and_then(|m| m.canonical_effect_id.as_ref())
                        {
                            entry.insert(id.clone());
                        }
                    }
                }
            }
        }
    }
    for im_def in info.impls.values() {
        let entry = direct_effs.entry(im_def.pkg_id).or_default();
        for m in im_def.methods.values() {
            for ek in &m.effects {
                if let Some(id) = all_item_meta
                    .get(ek)
                    .and_then(|meta| meta.canonical_effect_id.as_ref())
                {
                    entry.insert(id.clone());
                }
            }
        }
    }

    // 2. 沿包拓扑序（依赖在前、消费方在后）自底向上汇聚传递效应
    let mut pkg_required: HashMap<usize, Vec<String>> = HashMap::new();
    for pkg in &graph.packages {
        let mut acc = direct_effs.remove(&pkg.id).unwrap_or_default();
        for dep in &pkg.deps {
            if let Some(child_effs) = pkg_required.get(&dep.target_pkg_id) {
                for ce in child_effs {
                    acc.insert(ce.clone());
                }
            }
        }
        pkg_required.insert(pkg.id, acc.into_iter().collect());
    }

    // 3. 核验每条包依赖边的 `allow_effects` 放权白名单（默认空集，禁止冒名）
    for pkg in &graph.packages {
        for dep in &pkg.deps {
            let allowed: HashSet<&str> = dep
                .allow_effects
                .iter()
                .map(|(s, _)| s.as_str())
                .collect();
            if let Some(req_list) = pkg_required.get(&dep.target_pkg_id) {
                for eff_id in req_list {
                    if !allowed.contains(eff_id.as_str()) {
                        diags.push(
                            Diagnostic::error_key(
                                "E_PKG_UNDECLARED_EFFECT",
                                "E_PKG_UNDECLARED_EFFECT.msg",
                                &pkg.manifest_display,
                                dep.dep_span,
                            )
                            .with_arg("dep", &dep.alias)
                            .with_arg("effect", eff_id)
                            .with_hint_key("E_PKG_UNDECLARED_EFFECT.hint"),
                        );
                    }
                }
            }
        }
    }

    pkg_required
}
