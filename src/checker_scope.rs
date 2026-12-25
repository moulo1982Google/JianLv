//! 简律 (Jian) Step 1B 模块作用域、符号可见性元数据、非逃逸视图种类与 Move 状态定义。

use crate::ast::{ModuleKind, Visibility};
use crate::diag::Span;
use std::collections::HashMap;

/// 保留高危系统效应名集合（无论在何处声明，`hotfix module` 均严禁直接/别名/传递调用）。
pub const FORBIDDEN_HOTFIX_EFFECTS: &[&str] =
    &["Fs", "Process", "Net", "RawSocket", "UnsafeHost"];

pub fn is_forbidden_hotfix_effect_name(name: &str) -> bool {
    FORBIDDEN_HOTFIX_EFFECTS.contains(&name)
}

pub fn is_builtin_or_reserved_system_effect(name: &str) -> bool {
    name == "Console" || is_forbidden_hotfix_effect_name(name)
}

/// 顶层声明类别（用于模块导入分派与 `E_VISIBILITY_LEAK` 完整审计）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymKind {
    Struct,
    StateBlock,
    Enum,
    Unit,
    StateMachine,
    Effect,
    Fn,
}

/// 全局顶层项归属与可见性元数据。
#[derive(Clone, Debug)]
pub struct ItemMeta {
    pub canonical_key: String,
    pub def_name: String,
    pub kind: SymKind,
    pub pkg_id: usize,
    pub mod_id: usize,
    pub vis: Visibility,
    /// 对 `Effect` 项有效：是否命中高危保留系统效应黑名单。
    pub forbidden_in_hotfix: bool,
    /// 对 `Effect` 项有效：在 `Jian.lock` / `allow_effects` 中的规范效应标识（如 `"Console"`、`"broker_api::BrokerIo"`）。
    pub canonical_effect_id: Option<String>,
}

/// 通过 `import ...::Sym [as Alias];` 导入的单个符号绑定。
#[derive(Clone, Debug)]
pub struct ImportedSym {
    pub canonical_key: String,
    pub kind: SymKind,
    pub def_name: String,
    pub pkg_id: usize,
    pub mod_id: usize,
    pub vis: Visibility,
}

/// 通过 `import pkg::a::b [as alias];` 导入的模块命名空间。
#[derive(Clone, Debug)]
pub struct ImportedMod {
    pub pkg_id: usize,
    pub mod_id: usize,
    pub display_path: String,
    /// 目标模块所有顶层声明表：`raw_name -> ImportedSym`（含私有项以便在访问点报精确 `E_VISIBILITY_ITEM`）。
    pub items: HashMap<String, ImportedSym>,
}

/// 单个模块检查期间的解析作用域（单文件模式下 `is_multi_module == false`，零前缀兼容）。
#[derive(Clone, Debug, Default)]
pub struct ModuleScope {
    pub is_multi_module: bool,
    pub pkg_id: usize,
    pub mod_id: usize,
    pub module_kind: ModuleKind,
    /// 规范键前缀：单文件模式为 `""`，多文件模式为 `"p<pkg>_m<mod>::"`。
    pub key_prefix: String,
    pub imported_syms: HashMap<String, ImportedSym>,
    pub imported_mods: HashMap<String, ImportedMod>,
    /// 本模块本地顶层声明名 -> 规范键（供单模块解析与重名校验）。
    pub local_syms: HashMap<String, ImportedSym>,
    /// 本模块有效激活的自定义定点后缀映射：`suffix -> canonical_unit_key`。
    pub active_unit_suffixes: HashMap<String, String>,
    /// 跨模块全局项元数据表：`canonical_key -> ItemMeta`。
    pub item_meta: HashMap<String, ItemMeta>,
}

impl ModuleScope {
    pub fn canonicalize_local(&self, name: &str) -> String {
        if self.key_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}{name}", self.key_prefix)
        }
    }

    /// 校验从当前模块 `(self.pkg_id, self.mod_id)` 访问目标 `(target_pkg, target_mod, target_vis)` 是否合法。
    pub fn can_access(&self, target_pkg: usize, target_mod: usize, target_vis: Visibility) -> bool {
        if !self.is_multi_module {
            return true;
        }
        match target_vis {
            Visibility::Pub => true,
            Visibility::PubPkg => self.pkg_id == target_pkg,
            Visibility::Private => self.pkg_id == target_pkg && self.mod_id == target_mod,
        }
    }
}

/// 非逃逸视图分类（统一 `Slice<T>` 与 `StateView<S>` 借用引擎并区分诊断优先级）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    Slice,
    StateView,
}

/// 控制流敏感 Move 所有权状态。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveState {
    Live,
    Moved(Span),
    MaybeMoved(Span),
}

impl MoveState {
    pub fn moved_span(self) -> Option<Span> {
        match self {
            Self::Live => None,
            Self::Moved(s) | Self::MaybeMoved(s) => Some(s),
        }
    }

    pub fn merge(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Live, Self::Live) => Self::Live,
            (Self::Moved(s1), Self::Moved(_)) => Self::Moved(s1),
            (Self::Live, Self::Moved(s))
            | (Self::Live, Self::MaybeMoved(s))
            | (Self::Moved(s), Self::Live)
            | (Self::MaybeMoved(s), Self::Live)
            | (Self::MaybeMoved(s), _)
            | (_, Self::MaybeMoved(s)) => Self::MaybeMoved(s),
        }
    }
}

/// 合并两条非发散控制流路径的 Move 状态表。
pub fn merge_move_maps(
    a: &HashMap<usize, MoveState>,
    b: &HashMap<usize, MoveState>,
) -> HashMap<usize, MoveState> {
    let mut out = HashMap::new();
    for (&k, &va) in a {
        let vb = b.get(&k).copied().unwrap_or(MoveState::Live);
        out.insert(k, MoveState::merge(va, vb));
    }
    for (&k, &vb) in b {
        out.entry(k)
            .or_insert_with(|| MoveState::merge(MoveState::Live, vb));
    }
    out
}
