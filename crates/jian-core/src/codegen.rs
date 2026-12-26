//! 简律 (Jian) Step 1B 安全 Rust 代码生成器（`#![forbid(unsafe_code)]`）。
//!
//! 直接消费 `checker` / `project_check` 产出的 `TypeInfo`（单一真源），具备以下硬保证：
//! 1. 零 `unsafe`、零第三方 crate、零 `Vec` 堆容器（`JianRingBuf` 基于 `[Option<T>; N]` + `std::array::from_fn`）；
//! 2. 多包 / 多模块零碰撞命名空间分离标识符（`__j_p<p>_m<m>_{t,f,e,sm_s,sm_e,sm_err}__<Name>`）；
//! 3. 三档所有权精准降级：`ValueCopy && !is_rust_copy()` 自动 `.clone()`，`MoveCloneable`/`MoveLinear` 严禁隐式 `.clone()`，`MoveLinear` 不派生 `Clone`，`let _: MoveTy` 发射 `std::mem::drop::<T>`；
//! 4. Edition 2015/2021 无关的只读 Move `match` 降级（`match &place { &(Pat { ref x, .. }) => { let x = ...; ... } }`）；
//! 5. `StateBlock` / `StateView<S>`（`&S`）与一等 `state machine`（`{Name}State`/`Event`/`Error`，错误字段为 `String`）。

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::project_check::ParsedModule;
use crate::types::{
    fold_signed_u128, parse_fixed_scaled_i64, EnumVariantDefKind, FoldedConst, IntWidth,
    OwnershipKind, ResolvedMethodTarget, ResolvedPathTarget, Ty, TypeInfo, UnitDef,
};
use std::collections::HashMap;

/// 校验单文件程序是否包含旧 Rust 转译后端不支持的 Step 2B 特性（`async`/`await`/`with`/非 `Console` 的 `std::host`）。
pub fn check_rust_backend_supported(
    file: &str,
    prog: &Program,
    info: &TypeInfo,
) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    check_prog_rust_backend(file, prog, info, &mut diags);
    diags
}

/// 校验多文件工程是否包含旧 Rust 转译后端不支持的 Step 2B 特性。
pub fn check_project_rust_backend_supported(
    modules: &[ParsedModule],
    info: &TypeInfo,
) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for pm in modules {
        check_prog_rust_backend(&pm.display_path, &pm.program, info, &mut diags);
    }
    diags
}

fn check_prog_rust_backend(
    file: &str,
    prog: &Program,
    info: &TypeInfo,
    diags: &mut Vec<Diagnostic>,
) {
    for imp in &prog.imports {
        if crate::std_hot::is_std_hot_import(imp) {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    imp.span,
                )
                .with_arg("feature", "std::hot"),
            );
        }
        let is_std_host = imp.path.len() >= 2
            && imp.path[0] == "std"
            && imp.path[1] == "host"
            && match &imp.kind {
                ImportKind::Group(items) => items.iter().any(|it| it.name != "Console"),
                ImportKind::Single { .. } => {
                    !(imp.path.len() == 3 && imp.path[2] == "Console")
                }
                ImportKind::Wildcard => true,
            };
        if is_std_host {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    imp.span,
                )
                .with_arg("feature", "std::host"),
            );
        }
    }
    for item in &prog.items {
        match item {
            Item::Trait(t) => {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        t.span,
                    )
                    .with_arg("feature", "trait"),
                );
            }
            Item::Impl(im) => {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        im.span,
                    )
                    .with_arg("feature", "impl"),
                );
            }
            Item::Const(c) => {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        c.span,
                    )
                    .with_arg("feature", "const"),
                );
            }
            Item::Struct(s) => {
                if !s.derives.is_empty() {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            s.derives[0].span,
                        )
                        .with_arg("feature", "@derive"),
                    );
                }
                for f in &s.fields {
                    scan_typeref_rust_backend(file, &f.ty, f.span, diags);
                }
            }
            Item::StateBlock(sb) => {
                if !sb.derives.is_empty() {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            sb.derives[0].span,
                        )
                        .with_arg("feature", "@derive"),
                    );
                }
                for f in &sb.fields {
                    scan_typeref_rust_backend(file, &f.ty, f.span, diags);
                }
            }
            Item::Enum(e) => {
                if !e.derives.is_empty() {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            e.derives[0].span,
                        )
                        .with_arg("feature", "@derive"),
                    );
                }
                for v in &e.variants {
                    match &v.kind {
                        EnumVariantKind::Unit => {}
                        EnumVariantKind::Tuple(ts) => {
                            for tr in ts {
                                scan_typeref_rust_backend(file, tr, v.span, diags);
                            }
                        }
                        EnumVariantKind::Struct(fs) => {
                            for f in fs {
                                scan_typeref_rust_backend(file, &f.ty, f.span, diags);
                            }
                        }
                    }
                }
            }
            Item::StateMachine(sm) => {
                if !sm.derives.is_empty() {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            sm.derives[0].span,
                        )
                        .with_arg("feature", "@derive"),
                    );
                }
                for s in &sm.states {
                    for f in &s.fields {
                        scan_typeref_rust_backend(file, &f.ty, f.span, diags);
                    }
                }
                for e in &sm.events {
                    for f in &e.fields {
                        scan_typeref_rust_backend(file, &f.ty, f.span, diags);
                    }
                }
            }
            Item::Effect(e) => {
                for m in &e.methods {
                    if m.is_async {
                        diags.push(
                            Diagnostic::error_key(
                                "E_RUST_BACKEND_UNSUPPORTED",
                                "E_RUST_BACKEND_UNSUPPORTED.msg",
                                file,
                                m.span,
                            )
                            .with_arg("feature", "async effect method"),
                        );
                    }
                    for p in &m.params {
                        scan_typeref_rust_backend(file, &p.ty, p.span, diags);
                    }
                    scan_typeref_rust_backend(file, &m.ret_ty, m.span, diags);
                }
            }
            Item::Fn(f) => {
                if f.is_const {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            f.span,
                        )
                        .with_arg("feature", "const fn"),
                    );
                }
                if !f.type_params.is_empty() {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            f.span,
                        )
                        .with_arg("feature", "generic fn"),
                    );
                }
                if f.is_async {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            f.span,
                        )
                        .with_arg("feature", "async fn"),
                    );
                }
                for p in &f.params {
                    scan_typeref_rust_backend(file, &p.ty, p.span, diags);
                }
                scan_typeref_rust_backend(file, &f.ret_ty, f.span, diags);
                for req in &f.requires {
                    scan_expr_rust_backend(file, req, info, diags);
                }
                for ens in &f.ensures {
                    scan_expr_rust_backend(file, ens, info, diags);
                }
                scan_stmts_rust_backend(file, &f.body, info, diags);
            }
            Item::Unit(_) => {}
        }
    }
}

fn scan_typeref_rust_backend(
    file: &str,
    tr: &TypeRef,
    fallback_span: crate::diag::Span,
    diags: &mut Vec<Diagnostic>,
) {
    match tr {
        TypeRef::Array(elem, cap) | TypeRef::RingBuf(elem, cap) => {
            if let ConstCap::Path(_, sp) = cap {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        *sp,
                    )
                    .with_arg("feature", "const capacity"),
                );
            }
            scan_typeref_rust_backend(file, elem, fallback_span, diags);
        }
        TypeRef::FixedStr(ConstCap::Path(_, sp)) => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    *sp,
                )
                .with_arg("feature", "const capacity"),
            );
        }
        TypeRef::Option(i) | TypeRef::Slice(i) | TypeRef::StateView(i, _) => {
            scan_typeref_rust_backend(file, i, fallback_span, diags);
        }
        TypeRef::Result(a, b) => {
            scan_typeref_rust_backend(file, a, fallback_span, diags);
            scan_typeref_rust_backend(file, b, fallback_span, diags);
        }
        TypeRef::Named {
            type_args, range, ..
        }
        | TypeRef::Qualified {
            type_args, range, ..
        } => {
            for ta in type_args {
                scan_typeref_rust_backend(file, ta, fallback_span, diags);
            }
            if let Some(boxed) = range {
                let (lo, hi) = boxed.as_ref();
                if matches!(lo.kind, ScalarBoundKind::ConstPath(_))
                    || matches!(hi.kind, ScalarBoundKind::ConstPath(_))
                {
                    diags.push(
                        Diagnostic::error_key(
                            "E_RUST_BACKEND_UNSUPPORTED",
                            "E_RUST_BACKEND_UNSUPPORTED.msg",
                            file,
                            fallback_span,
                        )
                        .with_arg("feature", "const refinement bound"),
                    );
                }
            }
        }
        _ => {}
    }
}

fn scan_stmts_rust_backend(
    file: &str,
    stmts: &[Stmt],
    info: &TypeInfo,
    diags: &mut Vec<Diagnostic>,
) {
    for s in stmts {
        match s {
            Stmt::Let {
                ty, value, span, ..
            } => {
                scan_typeref_rust_backend(file, ty, *span, diags);
                scan_expr_rust_backend(file, value, info, diags);
            }
            Stmt::Return { value, .. } | Stmt::Expr { value, .. } => {
                scan_expr_rust_backend(file, value, info, diags);
            }
            Stmt::Assign { target, value, .. } => {
                scan_expr_rust_backend(file, target, info, diags);
                scan_expr_rust_backend(file, value, info, diags);
            }
            Stmt::If(node) => scan_if_rust_backend(file, node, info, diags),
            Stmt::Match {
                scrutinee, arms, ..
            } => {
                scan_expr_rust_backend(file, scrutinee, info, diags);
                for a in arms {
                    scan_expr_rust_backend(file, &a.body, info, diags);
                }
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                scan_expr_rust_backend(file, start, info, diags);
                scan_expr_rust_backend(file, end, info, diags);
                scan_stmts_rust_backend(file, &body.stmts, info, diags);
            }
            Stmt::ForIter { iter, body, .. } => {
                scan_expr_rust_backend(file, iter, info, diags);
                scan_stmts_rust_backend(file, &body.stmts, info, diags);
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
        }
    }
}

fn scan_if_rust_backend(
    file: &str,
    node: &IfNode,
    info: &TypeInfo,
    diags: &mut Vec<Diagnostic>,
) {
    scan_expr_rust_backend(file, &node.cond, info, diags);
    scan_stmts_rust_backend(file, &node.then_block.stmts, info, diags);
    if let Some(ref t) = node.then_block.tail {
        scan_expr_rust_backend(file, t, info, diags);
    }
    if let Some(eb) = node.else_branch.as_deref() {
        match eb {
            ElseBranch::Block(b) => {
                scan_stmts_rust_backend(file, &b.stmts, info, diags);
                if let Some(ref t) = b.tail {
                    scan_expr_rust_backend(file, t, info, diags);
                }
            }
            ElseBranch::ElseIf(inner) => scan_if_rust_backend(file, inner, info, diags),
        }
    }
}

fn scan_expr_rust_backend(
    file: &str,
    expr: &Expr,
    info: &TypeInfo,
    diags: &mut Vec<Diagnostic>,
) {
    let mut reported_step3b = false;
    if let Some(rm) = info.resolved_methods.get(&expr.id) {
        let feat = match rm {
            ResolvedMethodTarget::IterOp { .. } => "iterator",
            ResolvedMethodTarget::BuiltinDeriveOp { .. } => "builtin derive method",
            ResolvedMethodTarget::ImplMethod { .. }
            | ResolvedMethodTarget::GenericTraitMethod { .. } => "trait method",
        };
        diags.push(
            Diagnostic::error_key(
                "E_RUST_BACKEND_UNSUPPORTED",
                "E_RUST_BACKEND_UNSUPPORTED.msg",
                file,
                expr.span,
            )
            .with_arg("feature", feat),
        );
        reported_step3b = true;
    } else if let Some(rp) = info.resolved_paths.get(&expr.id) {
        let feat_opt = match rp {
            ResolvedPathTarget::TypeBytesLen(_) => Some("BYTES_LEN"),
            ResolvedPathTarget::MonoFnCall(_) => Some("generic call"),
            ResolvedPathTarget::ConstRef(_) => Some("const"),
            ResolvedPathTarget::StdHotCtor(..) => Some("std::hot"),
            _ => None,
        };
        if let Some(feat) = feat_opt {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", feat),
            );
            reported_step3b = true;
        }
    }

    match &expr.kind {
        ExprKind::Await { call } => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "await"),
            );
            scan_expr_rust_backend(file, call, info, diags);
        }
        ExprKind::With(w) => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "with"),
            );
            for m in &w.methods {
                scan_stmts_rust_backend(file, &m.body, info, diags);
            }
            scan_stmts_rust_backend(file, &w.body.stmts, info, diags);
            if let Some(ref t) = w.body.tail {
                scan_expr_rust_backend(file, t, info, diags);
            }
        }
        ExprKind::FieldAccess { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Try { expr: base } => scan_expr_rust_backend(file, base, info, diags),
        ExprKind::MethodCall { receiver, args, .. } => {
            if info
                .resolved_effect_calls
                .get(&expr.id)
                .is_some_and(|k| k.starts_with("std::host::") && k != "std::host::Console")
            {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        expr.span,
                    )
                    .with_arg("feature", "std::host"),
                );
            }
            scan_expr_rust_backend(file, receiver, info, diags);
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::Index { base, index } => {
            scan_expr_rust_backend(file, base, info, diags);
            scan_expr_rust_backend(file, index, info, diags);
        }
        ExprKind::FnCall {
            type_args, args, ..
        } => {
            if !reported_step3b && !type_args.is_empty() {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        expr.span,
                    )
                    .with_arg("feature", "generic call"),
                );
            }
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::PathCall {
            turbofish, args, ..
        } => {
            if !reported_step3b && !turbofish.is_empty() {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        expr.span,
                    )
                    .with_arg("feature", "generic call"),
                );
            }
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::Range { start, end, .. } => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "range iterator"),
            );
            scan_expr_rust_backend(file, start, info, diags);
            scan_expr_rust_backend(file, end, info, diags);
        }
        ExprKind::EmbedBytes { args } => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "embed_bytes"),
            );
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::EmbedStr { args } => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "embed_str"),
            );
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::Format { args } => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "format"),
            );
            for a in args {
                scan_expr_rust_backend(file, a, info, diags);
            }
        }
        ExprKind::SelfVal => {
            diags.push(
                Diagnostic::error_key(
                    "E_RUST_BACKEND_UNSUPPORTED",
                    "E_RUST_BACKEND_UNSUPPORTED.msg",
                    file,
                    expr.span,
                )
                .with_arg("feature", "self"),
            );
        }
        ExprKind::PathStruct { fields, .. } | ExprKind::StructLit { fields, .. } => {
            for (_, e, _) in fields {
                scan_expr_rust_backend(file, e, info, diags);
            }
        }
        ExprKind::ArrayLit { elems } => {
            for e in elems {
                scan_expr_rust_backend(file, e, info, diags);
            }
        }
        ExprKind::ArrayRepeat { init, count } => {
            if let ConstCap::Path(_, sp) = count {
                diags.push(
                    Diagnostic::error_key(
                        "E_RUST_BACKEND_UNSUPPORTED",
                        "E_RUST_BACKEND_UNSUPPORTED.msg",
                        file,
                        *sp,
                    )
                    .with_arg("feature", "const capacity"),
                );
            }
            scan_expr_rust_backend(file, init, info, diags);
        }
        ExprKind::Binary { left, right, .. } => {
            scan_expr_rust_backend(file, left, info, diags);
            scan_expr_rust_backend(file, right, info, diags);
        }
        ExprKind::If(node) => scan_if_rust_backend(file, node, info, diags),
        ExprKind::Match { scrutinee, arms } => {
            scan_expr_rust_backend(file, scrutinee, info, diags);
            for a in arms {
                scan_expr_rust_backend(file, &a.body, info, diags);
            }
        }
        ExprKind::Block(b) => {
            scan_stmts_rust_backend(file, &b.stmts, info, diags);
            if let Some(ref t) = b.tail {
                scan_expr_rust_backend(file, t, info, diags);
            }
        }
        ExprKind::UnitLit
        | ExprKind::IntLit { .. }
        | ExprKind::DecLit { .. }
        | ExprKind::BoolLit(_)
        | ExprKind::StrLit(_)
        | ExprKind::Ident(_)
        | ExprKind::StateField { .. }
        | ExprKind::EventField { .. }
        | ExprKind::PathValue { .. } => {}
    }
}

/// 单文件模式代码生成（保持 100% 兼容，无前缀裸名）。
pub fn generate_rust(prog: &Program, info: &TypeInfo) -> String {
    let mut g = Codegen {
        out: String::new(),
        info,
        key_prefix: String::new(),
        entry_main_key: Some("main".to_string()),
    };
    g.emit_prelude();
    g.emit_program_items(prog);
    g.out
}

/// 多文件 / 多包工程代码生成（全局零碰撞命名，`entry_main_key` 指定唯一 `jian_main` 入口）。
pub fn generate_project_rust(
    modules: &[ParsedModule],
    info: &TypeInfo,
    entry_main_key: Option<&str>,
) -> String {
    let mut g = Codegen {
        out: String::new(),
        info,
        key_prefix: String::new(),
        entry_main_key: entry_main_key.map(ToString::to_string),
    };
    g.emit_prelude();
    for pm in modules {
        g.key_prefix = pm.key_prefix.clone();
        g.emit_program_items(&pm.program);
    }
    g.out
}

struct Codegen<'a> {
    out: String,
    info: &'a TypeInfo,
    key_prefix: String,
    entry_main_key: Option<String>,
}

/// 安全转义可能撞上 Rust 关键字、预置运行时符号或编译器内部前缀的用户标识符。
pub fn rust_ident(name: &str) -> String {
    if matches!(
        name,
        "self"
            | "Self"
            | "super"
            | "crate"
            | "String"
            | "Console"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "JianFixedStr"
            | "JianRingBuf"
            | "__JianStdConsole"
    ) || name.starts_with("__jian_")
        || name.starts_with("__Jian")
        || name.starts_with("__j_")
    {
        return format!("__jian_id_{name}");
    }
    if matches!(
        name,
        "as" | "async"
            | "await"
            | "box"
            | "const"
            | "dyn"
            | "extern"
            | "final"
            | "impl"
            | "loop"
            | "macro"
            | "mod"
            | "move"
            | "override"
            | "priv"
            | "pub"
            | "ref"
            | "static"
            | "trait"
            | "try"
            | "type"
            | "typeof"
            | "unsafe"
            | "unsized"
            | "use"
            | "virtual"
            | "where"
            | "while"
            | "yield"
            | "abstract"
            | "become"
            | "do"
            | "gen"
    ) {
        return format!("r#{name}");
    }
    name.to_string()
}

impl<'a> Codegen<'a> {
    fn canonical_local(&self, name: &str) -> String {
        if self.key_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}{name}", self.key_prefix)
        }
    }

    fn rust_type_key(&self, key: &str) -> String {
        self.info
            .type_rust_names
            .get(key)
            .cloned()
            .unwrap_or_else(|| rust_ident(key))
    }

    fn rust_sm_names(&self, key: &str) -> (String, String, String) {
        self.info
            .sm_rust_names
            .get(key)
            .cloned()
            .unwrap_or_else(|| {
                let base = rust_ident(key);
                (
                    format!("{base}State"),
                    format!("{base}Event"),
                    format!("{base}Error"),
                )
            })
    }

    fn rust_fn_name(&self, key: &str) -> String {
        if self.entry_main_key.as_deref() == Some(key) {
            return "jian_main".to_string();
        }
        self.info
            .fn_rust_names
            .get(key)
            .cloned()
            .unwrap_or_else(|| rust_ident(key))
    }

    fn rust_effect_trait(&self, key: &str) -> String {
        if key == "Console" {
            return "Console".to_string();
        }
        self.info
            .effect_rust_names
            .get(key)
            .cloned()
            .unwrap_or_else(|| rust_ident(key))
    }

    fn rust_effect_param(&self, key: &str) -> String {
        if key == "Console" {
            return "__eff_Console".to_string();
        }
        self.info
            .effect_param_names
            .get(key)
            .cloned()
            .unwrap_or_else(|| format!("__eff_{key}"))
    }

    /// 仅当类型为“简律 `ValueCopy` 但 Rust 非 `Copy`”时自动插 `.clone()`；
    /// `MoveCloneable` 与 `MoveLinear` 严禁自动克隆。
    fn needs_auto_clone(&self, ty: &Ty) -> bool {
        ty.ownership_kind(self.info.tables()) == OwnershipKind::ValueCopy && !ty.is_rust_copy()
    }

    fn emit_prelude(&mut self) {
        self.out.push_str(&format!(
            "// Auto-generated by Jian (简律) compiler v{} — DO NOT EDIT MANUALLY.\n",
            env!("CARGO_PKG_VERSION")
        ));
        self.out.push_str(
            r#"#![forbid(unsafe_code)]
#![allow(
    unused_variables,
    unused_assignments,
    unused_comparisons,
    dead_code,
    unused_parens,
    unused_mut,
    unreachable_code,
    unreachable_patterns,
    non_shorthand_field_patterns,
    non_snake_case,
    non_camel_case_types,
    clippy::all
)]

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Bps(pub i64);

impl Bps {
    #[inline]
    pub const fn new_checked(raw: i64, min: i64, max: i64) -> Option<Self> {
        if raw >= min && raw <= max {
            Some(Self(raw))
        } else {
            None
        }
    }
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }
    #[inline]
    pub const fn checked_neg_trap(self) -> Self {
        Self(self.0.checked_neg().expect("Jian Bps negation overflow"))
    }
}

impl std::ops::Neg for Bps {
    type Output = Bps;
    fn neg(self) -> Bps {
        self.checked_neg_trap()
    }
}

/// 零堆分配定长 UTF-8 栈字符串（未使用尾字节恒为 0，确保派生 PartialEq/Eq 规范一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JianFixedStr<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> JianFixedStr<N> {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    pub fn from_str(s: std::string::String) -> Option<Self> {
        let bytes = s.as_bytes();
        if bytes.len() > N {
            return None;
        }
        let mut buf = [0u8; N];
        let mut i = 0usize;
        while i < bytes.len() {
            buf[i] = bytes[i];
            i += 1;
        }
        Some(Self {
            buf,
            len: bytes.len(),
        })
    }

    pub fn from_ascii(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > N {
            return None;
        }
        let mut buf = [0u8; N];
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] > 0x7F {
                return None;
            }
            buf[i] = bytes[i];
            i += 1;
        }
        Some(Self {
            buf,
            len: bytes.len(),
        })
    }

    #[inline]
    pub const fn len(&self) -> u64 {
        self.len as u64
    }

    #[inline]
    pub const fn cap(&self) -> u64 {
        N as u64
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_at(&self, i: u64) -> Option<u8> {
        match <usize as std::convert::TryFrom<u64>>::try_from(i) {
            Ok(idx) if idx < self.len => Some(self.buf[idx]),
            _ => None,
        }
    }

    pub fn to_ascii_uppercase(&self) -> Self {
        let mut out = *self;
        let mut i = 0usize;
        while i < out.len {
            out.buf[i] = out.buf[i].to_ascii_uppercase();
            i += 1;
        }
        out
    }

    pub fn eq_str(&self, s: std::string::String) -> bool {
        &self.buf[..self.len] == s.as_bytes()
    }
}

/// 零堆分配、零 unsafe 定长环形缓冲（不要求元素实现 Copy 或 Default）。
#[derive(Clone, Debug)]
pub struct JianRingBuf<T: Clone, const N: usize> {
    buf: [Option<T>; N],
    head: usize,
    len: usize,
}

impl<T: Clone, const N: usize> JianRingBuf<T, N> {
    pub fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| None),
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.len as u64
    }

    #[inline]
    pub fn cap(&self) -> u64 {
        N as u64
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == N
    }

    pub fn get(&self, i: u64) -> Option<T> {
        match <usize as std::convert::TryFrom<u64>>::try_from(i) {
            Ok(idx) if idx < self.len => self.buf[(self.head + idx) % N].clone(),
            _ => None,
        }
    }

    pub fn last(&self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            self.buf[(self.head + self.len - 1) % N].clone()
        }
    }

    pub fn push_overwrite(&mut self, val: T) -> Option<T> {
        if self.len == N {
            let evicted = self.buf[self.head].replace(val);
            self.head = (self.head + 1) % N;
            evicted
        } else {
            let slot = (self.head + self.len) % N;
            self.buf[slot] = Some(val);
            self.len += 1;
            None
        }
    }

    pub fn try_push(&mut self, val: T) -> bool {
        if self.len == N {
            false
        } else {
            let slot = (self.head + self.len) % N;
            self.buf[slot] = Some(val);
            self.len += 1;
            true
        }
    }

    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            None
        } else {
            let item = self.buf[self.head].take();
            self.head = (self.head + 1) % N;
            self.len -= 1;
            item
        }
    }

    pub fn clear(&mut self) {
        let mut i = 0usize;
        while i < N {
            self.buf[i] = None;
            i += 1;
        }
        self.head = 0;
        self.len = 0;
    }

    pub fn iter_fifo(&self) -> impl Iterator<Item = T> + '_ {
        (0..self.len).map(move |i| self.buf[(self.head + i) % N].clone().unwrap())
    }
}

impl<T: Clone + PartialEq, const N: usize> PartialEq for JianRingBuf<T, N> {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        let mut i = 0usize;
        while i < self.len {
            if self.buf[(self.head + i) % N] != other.buf[(other.head + i) % N] {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl<T: Clone + Eq, const N: usize> Eq for JianRingBuf<T, N> {}

pub trait Console {
    fn println(&self, msg: std::string::String) -> i64;
    fn print(&self, msg: std::string::String) -> i64;
}

"#,
        );

        let mut unit_names: Vec<&String> = self.info.units.keys().collect();
        unit_names.sort();
        for uname in unit_names {
            let u = &self.info.units[uname];
            self.emit_fixed_unit_type(u);
        }

        self.out.push_str(
            r#"trait __JianArrayExt<T> {
    fn __jian_set(&mut self, idx: u64, val: T) -> bool;
}

impl<T, const N: usize> __JianArrayExt<T> for [T; N] {
    #[inline]
    fn __jian_set(&mut self, idx: u64, val: T) -> bool {
        match <usize as std::convert::TryFrom<u64>>::try_from(idx) {
            Ok(i) if i < N => {
                self[i] = val;
                true
            }
            _ => false,
        }
    }
}

// Price * Qty -> Notional 金融缩放乘法
impl Price {
    #[inline]
    pub const fn mul_qty(self, q: Qty) -> Notional {
        let prod = (self.0 as i128) * (q.0 as i128);
        let scaled = prod / 100_000_000_i128;
        if scaled < (i64::MIN as i128) || scaled > (i64::MAX as i128) {
            panic!("Jian Price * Qty notional overflow");
        }
        Notional(scaled as i64)
    }
}

"#,
        );
    }

    fn emit_fixed_unit_type(&mut self, u: &UnitDef) {
        let rname = self.rust_type_key(&u.name);
        let scale_factor = UnitDef::scale_factor(u.scale) as i64;
        self.out.push_str(&format!(
            r#"#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct {rname}(pub i64);

impl {rname} {{
    pub const SCALE: i64 = {scale_factor}_i64;
    #[inline]
    pub const fn new(raw: i64) -> Self {{
        Self(raw)
    }}
    #[inline]
    pub const fn from_raw(raw: i64) -> Self {{
        Self(raw)
    }}
    #[inline]
    pub const fn from_int(v: i64) -> Option<Self> {{
        match v.checked_mul(Self::SCALE) {{
            Some(r) => Some(Self(r)),
            None => None,
        }}
    }}
    #[inline]
    pub const fn raw(self) -> i64 {{
        self.0
    }}
    #[inline]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {{
        match self.0.checked_add(rhs.0) {{
            Some(v) => Some(Self(v)),
            None => None,
        }}
    }}
    #[inline]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {{
        match self.0.checked_sub(rhs.0) {{
            Some(v) => Some(Self(v)),
            None => None,
        }}
    }}
    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {{
        Self(self.0.saturating_add(rhs.0))
    }}
    #[inline]
    pub const fn saturating_sub(self, rhs: Self) -> Self {{
        Self(self.0.saturating_sub(rhs.0))
    }}
    #[inline]
    pub const fn abs(self) -> Option<Self> {{
        match self.0.checked_abs() {{
            Some(v) => Some(Self(v)),
            None => None,
        }}
    }}
    #[inline]
    pub const fn saturating_abs(self) -> Self {{
        Self(self.0.saturating_abs())
    }}
    #[inline]
    pub const fn checked_add_trap(self, rhs: Self) -> Self {{
        Self(self.0.checked_add(rhs.0).expect("Jian fixed-point add overflow"))
    }}
    #[inline]
    pub const fn checked_sub_trap(self, rhs: Self) -> Self {{
        Self(self.0.checked_sub(rhs.0).expect("Jian fixed-point sub overflow"))
    }}
    #[inline]
    pub const fn checked_neg_trap(self) -> Self {{
        Self(self.0.checked_neg().expect("Jian fixed-point neg overflow"))
    }}
    #[inline]
    pub const fn checked_mul_int_trap(self, k: i64) -> Self {{
        Self(self.0.checked_mul(k).expect("Jian fixed-point mul overflow"))
    }}
    #[inline]
    pub const fn checked_div_int_trap(self, k: i64) -> Self {{
        Self(self.0.checked_div(k).expect("Jian fixed-point div error"))
    }}
    #[inline]
    pub const fn checked_div_unit_trap(self, rhs: Self) -> i64 {{
        self.0.checked_div(rhs.0).expect("Jian fixed-point unit div error")
    }}
    #[inline]
    pub const fn checked_rem_unit_trap(self, rhs: Self) -> Self {{
        Self(self.0.checked_rem(rhs.0).expect("Jian fixed-point rem error"))
    }}
    #[inline]
    pub const fn checked_mul_bps_trap(self, b: Bps) -> Self {{
        let scaled = ((self.0 as i128) * (b.0 as i128)) / 10_000_i128;
        if scaled < (i64::MIN as i128) || scaled > (i64::MAX as i128) {{
            panic!("Jian fixed-point * Bps overflow");
        }}
        Self(scaled as i64)
    }}
}}

impl std::ops::Add for {rname} {{
    type Output = Self;
    fn add(self, rhs: Self) -> Self {{
        self.checked_add_trap(rhs)
    }}
}}
impl std::ops::Sub for {rname} {{
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {{
        self.checked_sub_trap(rhs)
    }}
}}
impl std::ops::Neg for {rname} {{
    type Output = Self;
    fn neg(self) -> Self {{
        self.checked_neg_trap()
    }}
}}

"#
        ));
    }

    fn emit_program_items(&mut self, prog: &Program) {
        for item in &prog.items {
            match item {
                Item::Struct(s) => self.emit_struct(s),
                Item::StateBlock(sb) => self.emit_state_block(sb),
                Item::Enum(e) => self.emit_enum(e),
                Item::Effect(e) => self.emit_effect(e),
                Item::Fn(f) => self.emit_fn(f),
                Item::StateMachine(sm) => self.emit_state_machine(sm),
                Item::Unit(_) | Item::Const(_) | Item::Trait(_) | Item::Impl(_) => {}
            }
        }
    }

    fn rust_type(&self, ty: &Ty) -> String {
        match ty {
            Ty::Unit => "()".to_string(),
            Ty::Bool => "bool".to_string(),
            Ty::Str => "std::string::String".to_string(),
            Ty::Int { width, .. } => width.rust_name().to_string(),
            Ty::Fixed { name, .. } => self.rust_type_key(name),
            Ty::Bps { .. } => "Bps".to_string(),
            Ty::Struct(k) | Ty::StateBlock(k) | Ty::Enum(k) => self.rust_type_key(k),
            Ty::StateView(k) => format!("&{}", self.rust_type_key(k)),
            Ty::StateMachine(k) => self.rust_sm_names(k).0,
            Ty::StateMachineEvent(k) => self.rust_sm_names(k).1,
            Ty::StateMachineError(k) => self.rust_sm_names(k).2,
            Ty::Option(inner) => format!("Option<{}>", self.rust_type(inner)),
            Ty::Result(ok, err) => format!("Result<{}, {}>", self.rust_type(ok), self.rust_type(err)),
            Ty::Array(elem, cap) => format!("[{}; {cap}]", self.rust_type(elem)),
            Ty::Slice(elem) => format!("&[{}]", self.rust_type(elem)),
            Ty::FixedStr(cap) => format!("JianFixedStr<{cap}>"),
            Ty::RingBuf(elem, cap) => format!("JianRingBuf<{}, {cap}>", self.rust_type(elem)),
            Ty::Never
            | Ty::TypeParam { .. }
            | Ty::AssocProj { .. }
            | Ty::Iter(_)
            | Ty::HotStrBuf
            | Ty::HotList(_)
            | Ty::HotMap(_, _)
            | Ty::HotSet(_)
            | Ty::HotJson => "()".to_string(),
        }
    }

    fn emit_struct(&mut self, s: &StructDecl) {
        let key = self.canonical_local(&s.name);
        let rname = self.rust_type_key(&key);
        let is_linear = Ty::Struct(key.clone())
            .ownership_kind(self.info.tables())
            .is_linear();
        if is_linear {
            self.out.push_str("#[derive(Debug, PartialEq, Eq)]\n");
        } else {
            self.out
                .push_str("#[derive(Clone, Debug, PartialEq, Eq)]\n");
        }
        self.out.push_str(&format!("pub struct {rname} {{\n"));
        if let Some(sd) = self.info.structs.get(&key) {
            for (fname, fty) in &sd.fields {
                self.out.push_str(&format!(
                    "    pub {}: {},\n",
                    rust_ident(fname),
                    self.rust_type(fty)
                ));
            }
        }
        self.out.push_str("}\n\n");
    }

    fn emit_state_block(&mut self, sb: &StateBlockDecl) {
        let key = self.canonical_local(&sb.name);
        let rname = self.rust_type_key(&key);
        let is_linear = Ty::StateBlock(key.clone())
            .ownership_kind(self.info.tables())
            .is_linear();
        if is_linear {
            self.out.push_str("#[derive(Debug, PartialEq, Eq)]\n");
        } else {
            self.out
                .push_str("#[derive(Clone, Debug, PartialEq, Eq)]\n");
        }
        self.out.push_str(&format!("pub struct {rname} {{\n"));
        if let Some(def) = self.info.state_blocks.get(&key) {
            for (fname, fty) in &def.fields {
                self.out.push_str(&format!(
                    "    pub {}: {},\n",
                    rust_ident(fname),
                    self.rust_type(fty)
                ));
            }
        }
        self.out.push_str("}\n\n");
    }

    fn emit_enum(&mut self, e: &EnumDecl) {
        let key = self.canonical_local(&e.name);
        let rname = self.rust_type_key(&key);
        let is_linear = Ty::Enum(key.clone())
            .ownership_kind(self.info.tables())
            .is_linear();
        if is_linear {
            self.out.push_str("#[derive(Debug, PartialEq, Eq)]\n");
        } else {
            self.out
                .push_str("#[derive(Clone, Debug, PartialEq, Eq)]\n");
        }
        self.out.push_str(&format!("pub enum {rname} {{\n"));
        if let Some(ed) = self.info.enums.get(&key) {
            for v in &ed.variants {
                match &v.kind {
                    EnumVariantDefKind::Unit => {
                        self.out.push_str(&format!("    {},\n", rust_ident(&v.name)));
                    }
                    EnumVariantDefKind::Tuple(tys) => {
                        let ts: Vec<String> = tys.iter().map(|t| self.rust_type(t)).collect();
                        self.out.push_str(&format!(
                            "    {}({}),\n",
                            rust_ident(&v.name),
                            ts.join(", ")
                        ));
                    }
                    EnumVariantDefKind::Struct(fields) => {
                        self.out
                            .push_str(&format!("    {} {{\n", rust_ident(&v.name)));
                        for (fname, fty) in fields {
                            self.out.push_str(&format!(
                                "        {}: {},\n",
                                rust_ident(fname),
                                self.rust_type(fty)
                            ));
                        }
                        self.out.push_str("    },\n");
                    }
                }
            }
        }
        self.out.push_str("}\n\n");
    }

    fn emit_effect(&mut self, e: &EffectDecl) {
        let key = self.canonical_local(&e.name);
        let rname = self.rust_effect_trait(&key);
        let sigs = self.info.effect_sigs.get(&key);
        self.out.push_str(&format!("pub trait {rname} {{\n"));
        for m in &e.methods {
            let (ptys, rty) = sigs
                .and_then(|map| map.get(&m.name))
                .cloned()
                .unwrap_or_else(|| (vec![], Ty::Unit));
            let params: Vec<String> = m
                .params
                .iter()
                .zip(ptys.iter())
                .map(|(p, pt)| format!("{}: {}", rust_ident(&p.name), self.rust_type(pt)))
                .collect();
            let plist = if params.is_empty() {
                "&self".to_string()
            } else {
                format!("&self, {}", params.join(", "))
            };
            self.out.push_str(&format!(
                "    fn {}({plist}) -> {};\n",
                rust_ident(&m.name),
                self.rust_type(&rty)
            ));
        }
        self.out.push_str("}\n\n");
    }

    fn emit_fn(&mut self, f: &FnDecl) {
        let fn_key = self.canonical_local(&f.name);
        let (param_tys, ret_ty, effs) = self
            .info
            .fn_sigs
            .get(&fn_key)
            .cloned()
            .unwrap_or_else(|| (vec![], Ty::Unit, vec![]));

        let mut params = Vec::new();
        for eff_key in &effs {
            params.push(format!(
                "{}: &dyn {}",
                self.rust_effect_param(eff_key),
                self.rust_effect_trait(eff_key)
            ));
        }
        for (p, pty) in f.params.iter().zip(param_tys.iter()) {
            params.push(format!("{}: {}", rust_ident(&p.name), self.rust_type(pty)));
        }
        let rust_fn_name = self.rust_fn_name(&fn_key);
        let ret_rust = self.rust_type(&ret_ty);
        self.out.push_str(&format!(
            "pub fn {rust_fn_name}({}) -> {ret_rust} {{\n",
            params.join(", "),
        ));

        // 精化参数运行时断言守卫
        for (p, pty) in f.params.iter().zip(param_tys.iter()) {
            let pname = rust_ident(&p.name);
            match pty {
                Ty::Bps { min, max } => {
                    self.out.push_str(&format!(
                        "    assert!({pname}.raw() >= {min}_i64 && {pname}.raw() <= {max}_i64, \"Jian refinement violated on {}.{}\");\n",
                        f.name, p.name
                    ));
                }
                Ty::Int {
                    width,
                    range: Some((min, max)),
                } => {
                    let lo = Self::format_int_const(*width, *min);
                    let hi = Self::format_int_const(*width, *max);
                    self.out.push_str(&format!(
                        "    assert!({pname} >= {lo} && {pname} <= {hi}, \"Jian refinement violated on {}.{}\");\n",
                        f.name, p.name
                    ));
                }
                Ty::Fixed {
                    range: Some((min, max)),
                    ..
                } => {
                    let lo = Self::format_int_const(IntWidth::I64, *min);
                    let hi = Self::format_int_const(IntWidth::I64, *max);
                    self.out.push_str(&format!(
                        "    assert!({pname}.raw() >= {lo} && {pname}.raw() <= {hi}, \"Jian refinement violated on {}.{}\");\n",
                        f.name, p.name
                    ));
                }
                _ => {}
            }
        }

        for (i, req) in f.requires.iter().enumerate() {
            let expr_code = self.emit_expr(req);
            self.out.push_str(&format!(
                "    assert!({expr_code}, \"Jian requires[{i}] violated in {}\");\n",
                f.name
            ));
        }

        if f.ensures.is_empty() {
            for stmt in &f.body {
                self.emit_stmt(stmt, 1);
            }
        } else {
            // 使用带显式返回类型的闭包包裹函数体，确保 `?` 早返回仍经由 `ensures` 断言检验。
            self.out
                .push_str(&format!("    let result: {ret_rust} = (|| -> {ret_rust} {{\n"));
            for stmt in &f.body {
                self.emit_stmt(stmt, 2);
            }
            self.out.push_str("    })();\n");
            for (i, ens) in f.ensures.iter().enumerate() {
                let expr_code = self.emit_expr(ens);
                self.out.push_str(&format!(
                    "    assert!({expr_code}, \"Jian ensures[{i}] violated in {}\");\n",
                    f.name
                ));
            }
            self.out.push_str("    result\n");
        }

        self.out.push_str("}\n\n");
    }

    fn emit_stmt(&mut self, stmt: &Stmt, indent: usize) {
        let pad = "    ".repeat(indent);
        match stmt {
            Stmt::Let {
                name,
                mutable,
                value,
                ..
            } => {
                let code = self.emit_expr(value);
                let val_ty = self.info.expr_tys.get(&value.id).cloned();
                if name.is_none() && self.info.move_drop_exprs.contains(&value.id) {
                    if let Some(ref vt) = val_ty {
                        if *vt != Ty::Never {
                            self.out.push_str(&format!(
                                "{pad}std::mem::drop::<{}>({code});\n",
                                self.rust_type(vt)
                            ));
                            return;
                        }
                    }
                    self.out.push_str(&format!("{pad}std::mem::drop({code});\n"));
                    return;
                }
                let mut_kw = if *mutable && name.is_some() { "mut " } else { "" };
                let bind = name
                    .as_deref()
                    .map(rust_ident)
                    .unwrap_or_else(|| "_".to_string());
                match val_ty {
                    Some(ref vt) if *vt != Ty::Never => {
                        self.out.push_str(&format!(
                            "{pad}let {mut_kw}{bind}: {} = {code};\n",
                            self.rust_type(vt)
                        ));
                    }
                    _ => {
                        self.out.push_str(&format!("{pad}let {mut_kw}{bind} = {code};\n"));
                    }
                }
            }
            Stmt::Assign { target, value, .. } => {
                let lhs = self.emit_place_no_outer_parens(target);
                let rhs = self.emit_expr(value);
                self.out.push_str(&format!("{pad}{lhs} = {rhs};\n"));
            }
            Stmt::If(node) => {
                let code = self.emit_if_node(node, indent, false);
                self.out.push_str(&format!("{pad}{code}\n"));
            }
            Stmt::Match {
                id,
                scrutinee,
                arms,
                ..
            } => {
                let code = self.emit_match(*id, scrutinee, arms, indent);
                self.out.push_str(&format!("{pad}let _ = {code};\n"));
            }
            Stmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                let s_code = self.emit_expr(start);
                let e_code = self.emit_expr(end);
                let op = if *inclusive { "..=" } else { ".." };
                let bind = var
                    .as_deref()
                    .map(rust_ident)
                    .unwrap_or_else(|| "_".to_string());
                self.out
                    .push_str(&format!("{pad}for {bind} in ({s_code}){op}({e_code}) {{\n"));
                for s in &body.stmts {
                    self.emit_stmt(s, indent + 1);
                }
                self.out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::ForIter {
                var, iter, body, ..
            } => {
                let ity = self.info.expr_tys.get(&iter.id).cloned().unwrap_or(Ty::Unit);
                let bind = var
                    .as_deref()
                    .map(rust_ident)
                    .unwrap_or_else(|| "_".to_string());
                let iter_place = self.emit_place_no_outer_parens(iter);
                match ity {
                    Ty::RingBuf(_, _) => {
                        if var.is_none() {
                            self.out.push_str(&format!(
                                "{pad}for _ in 0..((&{iter_place}).len()) {{\n"
                            ));
                        } else {
                            self.out.push_str(&format!(
                                "{pad}for {bind} in (&{iter_place}).iter_fifo() {{\n"
                            ));
                        }
                    }
                    Ty::Slice(elem) => {
                        if var.is_none() {
                            self.out
                                .push_str(&format!("{pad}for _ in ({iter_place}).iter() {{\n"));
                        } else if elem.is_rust_copy() {
                            self.out.push_str(&format!(
                                "{pad}for __jian_el in ({iter_place}).iter() {{\n{pad}    let {bind} = *__jian_el;\n"
                            ));
                        } else {
                            self.out.push_str(&format!(
                                "{pad}for __jian_el in ({iter_place}).iter() {{\n{pad}    let {bind} = __jian_el.clone();\n"
                            ));
                        }
                    }
                    Ty::Array(elem, _) => {
                        if var.is_none() {
                            self.out
                                .push_str(&format!("{pad}for _ in (&{iter_place}).iter() {{\n"));
                        } else if elem.is_rust_copy() {
                            self.out.push_str(&format!(
                                "{pad}for &__jian_el in (&{iter_place}).iter() {{\n{pad}    let {bind} = __jian_el;\n"
                            ));
                        } else {
                            self.out.push_str(&format!(
                                "{pad}for __jian_el in (&{iter_place}).iter() {{\n{pad}    let {bind} = __jian_el.clone();\n"
                            ));
                        }
                    }
                    _ => {
                        self.out
                            .push_str(&format!("{pad}for {bind} in ({iter_place}) {{\n"));
                    }
                }
                for s in &body.stmts {
                    self.emit_stmt(s, indent + 1);
                }
                self.out.push_str(&format!("{pad}}}\n"));
            }
            Stmt::Break { .. } => {
                self.out.push_str(&format!("{pad}break;\n"));
            }
            Stmt::Continue { .. } => {
                self.out.push_str(&format!("{pad}continue;\n"));
            }
            Stmt::Return { value, .. } => {
                let code = self.emit_expr(value);
                self.out.push_str(&format!("{pad}return {code};\n"));
            }
            Stmt::Expr { value, .. } => {
                let code = self.emit_expr(value);
                let is_never = self.info.expr_tys.get(&value.id) == Some(&Ty::Never);
                if is_never {
                    self.out.push_str(&format!("{pad}{code};\n"));
                } else {
                    self.out.push_str(&format!("{pad}let _ = {code};\n"));
                }
            }
        }
    }

    /// 发射无外层括号的 Rust 位置表达式（`&place` 原地借用，严禁写 `&(place)` 触发 Move 到临时变量）。
    fn emit_place_no_outer_parens(&self, expr: &Expr) -> String {
        match &expr.kind {
            ExprKind::Ident(n) => rust_ident(n),
            ExprKind::StateField { field } => format!("__s_{field}"),
            ExprKind::EventField { field } => format!("__e_{field}"),
            ExprKind::FieldAccess { base, field } => {
                format!(
                    "{}.{}",
                    self.emit_place_no_outer_parens(base),
                    rust_ident(field)
                )
            }
            ExprKind::Index { base, index } => {
                format!(
                    "{}[<usize as std::convert::TryFrom<u64>>::try_from({}).expect(\"Jian index out of range\")]",
                    self.emit_place_no_outer_parens(base),
                    self.emit_expr(index)
                )
            }
            _ => format!("({})", self.emit_expr(expr)),
        }
    }

    fn emit_block_expr(&self, blk: &Block, indent: usize) -> String {
        let mut sub = Codegen {
            out: String::new(),
            info: self.info,
            key_prefix: self.key_prefix.clone(),
            entry_main_key: self.entry_main_key.clone(),
        };
        let pad = "    ".repeat(indent);
        let inner_pad = "    ".repeat(indent + 1);
        sub.out.push_str("{\n");
        for s in &blk.stmts {
            sub.emit_stmt(s, indent + 1);
        }
        if let Some(ref tail) = blk.tail {
            let tcode = sub.emit_expr(tail);
            sub.out.push_str(&format!("{inner_pad}{tcode}\n"));
        }
        sub.out.push_str(&format!("{pad}}}"));
        sub.out
    }

    fn emit_if_node(&self, node: &IfNode, indent: usize, _as_expr: bool) -> String {
        let cond = self.emit_expr(&node.cond);
        let then_s = self.emit_block_expr(&node.then_block, indent);
        match node.else_branch.as_deref() {
            None => format!("if {cond} {then_s}"),
            Some(ElseBranch::Block(b)) => {
                let else_s = self.emit_block_expr(b, indent);
                format!("if {cond} {then_s} else {else_s}")
            }
            Some(ElseBranch::ElseIf(inner)) => {
                let else_s = self.emit_if_node(inner, indent, _as_expr);
                format!("if {cond} {then_s} else {else_s}")
            }
        }
    }

    fn format_int_const(width: IntWidth, val: i128) -> String {
        let (min_v, _) = width.bounds_i128();
        if width.is_signed() && val == min_v {
            format!("{}::MIN", width.rust_name())
        } else {
            format!("({val}_{})", width.rust_name())
        }
    }

    fn format_pat_int_const(width: IntWidth, val: i128) -> String {
        let (min_v, _) = width.bounds_i128();
        if width.is_signed() && val == min_v {
            format!("{}::MIN", width.rust_name())
        } else {
            format!("{val}_{}", width.rust_name())
        }
    }

    fn emit_folded_const(&self, fc: &FoldedConst) -> String {
        match fc {
            FoldedConst::Int(w, v) => Self::format_int_const(*w, *v),
            FoldedConst::Fixed(uname, raw) => {
                let rname = self.rust_type_key(uname);
                if *raw == i64::MIN {
                    format!("{rname}(i64::MIN)")
                } else {
                    format!("{rname}({raw}_i64)")
                }
            }
            FoldedConst::Bps(raw) => {
                if *raw == i64::MIN {
                    "Bps(i64::MIN)".to_string()
                } else {
                    format!("Bps({raw}_i64)")
                }
            }
        }
    }

    fn emit_match(
        &self,
        match_id: usize,
        scrutinee: &Expr,
        arms: &[MatchArm],
        indent: usize,
    ) -> String {
        let scrut_ty = self
            .info
            .expr_tys
            .get(&scrutinee.id)
            .cloned()
            .unwrap_or(Ty::Unit);
        let scrut_base = scrut_ty.strip_refinement();
        let is_readonly = self.info.readonly_matches.contains(&match_id);
        let pad = "    ".repeat(indent);
        let arm_pad = "    ".repeat(indent + 1);
        let mut out = if is_readonly {
            format!("match &{} {{\n", self.emit_place_no_outer_parens(scrutinee))
        } else {
            format!("match ({}) {{\n", self.emit_expr(scrutinee))
        };

        for (arm_idx, arm) in arms.iter().enumerate() {
            let pats: Vec<String> = arm
                .patterns
                .iter()
                .map(|p| {
                    if is_readonly {
                        if matches!(p.kind, PatternKind::Wildcard) {
                            "_".to_string()
                        } else {
                            format!("&({})", self.emit_pattern(p, &scrut_base, true))
                        }
                    } else {
                        self.emit_pattern(p, &scrut_base, false)
                    }
                })
                .collect();

            let raw_body = match &arm.body.kind {
                ExprKind::Block(b) => self.emit_block_expr(b, indent + 1),
                _ => self.emit_expr(&arm.body),
            };
            let body_code = if is_readonly {
                if let Some(rebinds) = self
                    .info
                    .readonly_match_arm_rebinds
                    .get(&(match_id, arm_idx))
                {
                    let mut prefix = String::from("{\n");
                    let inner_pad = "    ".repeat(indent + 2);
                    for (vname, vty) in rebinds {
                        let rn = rust_ident(vname);
                        if vty.is_rust_copy() {
                            prefix.push_str(&format!("{inner_pad}let {rn} = *{rn};\n"));
                        } else {
                            prefix.push_str(&format!("{inner_pad}let {rn} = {rn}.clone();\n"));
                        }
                    }
                    prefix.push_str(&format!("{inner_pad}{raw_body}\n{arm_pad}}}"));
                    prefix
                } else {
                    raw_body
                }
            } else {
                raw_body
            };

            out.push_str(&format!("{arm_pad}{} => {body_code},\n", pats.join(" | ")));
        }

        if self.info.refined_match_needs_fallback.contains(&match_id) {
            out.push_str(&format!(
                "{arm_pad}_ => unreachable!(\"Jian refined range invariant\"),\n"
            ));
        }
        out.push_str(&format!("{pad}}}"));
        out
    }

    fn emit_pattern_scalar(&self, sb: &ScalarBound, base_ty: &Ty) -> String {
        match base_ty {
            Ty::Int { width, .. } => {
                if let ScalarBoundKind::Int { raw, .. } = sb.kind {
                    let v = fold_signed_u128(sb.neg, raw).unwrap_or(0);
                    Self::format_pat_int_const(*width, v)
                } else {
                    "0".to_string()
                }
            }
            Ty::Bps { .. } => {
                if let ScalarBoundKind::Int { raw, .. } = sb.kind {
                    let v = fold_signed_u128(sb.neg, raw).unwrap_or(0);
                    Self::format_pat_int_const(IntWidth::I64, v)
                } else {
                    "0_i64".to_string()
                }
            }
            Ty::Fixed { name, .. } => {
                let scale = self.info.units.get(name).map_or(8, |u| u.scale);
                let raw_i64 = match &sb.kind {
                    ScalarBoundKind::Int { raw, suffix } => {
                        if suffix.is_none() && *raw == 0 {
                            0
                        } else {
                            let s = raw.to_string();
                            parse_fixed_scaled_i64(sb.neg, &s, "", scale).unwrap_or(0)
                        }
                    }
                    ScalarBoundKind::Dec {
                        int_part,
                        frac_part,
                        ..
                    } => parse_fixed_scaled_i64(sb.neg, int_part, frac_part, scale).unwrap_or(0),
                    ScalarBoundKind::ConstPath(_) => 0,
                };
                Self::format_pat_int_const(IntWidth::I64, raw_i64 as i128)
            }
            _ => "_".to_string(),
        }
    }

    fn emit_pattern(&self, pat: &Pattern, base_ty: &Ty, by_ref: bool) -> String {
        match &pat.kind {
            PatternKind::Wildcard => "_".to_string(),
            PatternKind::Bool(b) => b.to_string(),
            PatternKind::Binding(n) => {
                if by_ref {
                    format!("ref {}", rust_ident(n))
                } else {
                    rust_ident(n)
                }
            }
            PatternKind::Scalar(sb) => {
                let raw_pat = self.emit_pattern_scalar(sb, base_ty);
                match base_ty {
                    Ty::Fixed { name, .. } => format!("{}({raw_pat})", self.rust_type_key(name)),
                    Ty::Bps { .. } => format!("Bps({raw_pat})"),
                    _ => raw_pat,
                }
            }
            PatternKind::ScalarRange { start, end } => {
                let lo = self.emit_pattern_scalar(start, base_ty);
                let hi = self.emit_pattern_scalar(end, base_ty);
                match base_ty {
                    Ty::Fixed { name, .. } => {
                        format!("{}({lo}..={hi})", self.rust_type_key(name))
                    }
                    Ty::Bps { .. } => format!("Bps({lo}..={hi})"),
                    _ => format!("{lo}..={hi}"),
                }
            }
            PatternKind::VariantUnit { path } => {
                if path.len() == 2 && path[0] == "Option" && path[1] == "None" {
                    return "Option::None".to_string();
                }
                let variant = path.last().map_or("", String::as_str);
                match base_ty {
                    Ty::Enum(ekey) => {
                        format!("{}::{}", self.rust_type_key(ekey), rust_ident(variant))
                    }
                    _ => format!("{}::{}", rust_ident(&path[0]), rust_ident(variant)),
                }
            }
            PatternKind::VariantTuple { path, pats } => {
                let variant = path.last().map_or("", String::as_str);
                let (prefix, sub_tys): (String, Vec<Ty>) = match base_ty {
                    Ty::Option(inner) => (
                        format!("Option::{variant}"),
                        vec![inner.strip_refinement()],
                    ),
                    Ty::Result(ok, _) if variant == "Ok" => {
                        ("Result::Ok".to_string(), vec![ok.strip_refinement()])
                    }
                    Ty::Result(_, err) if variant == "Err" => {
                        ("Result::Err".to_string(), vec![err.strip_refinement()])
                    }
                    Ty::Enum(en) => {
                        let ts = self
                            .info
                            .enums
                            .get(en)
                            .and_then(|ed| ed.variants.iter().find(|v| v.name == variant))
                            .and_then(|v| match &v.kind {
                                EnumVariantDefKind::Tuple(ts) => {
                                    Some(ts.iter().map(Ty::strip_refinement).collect())
                                }
                                _ => None,
                            })
                            .unwrap_or_default();
                        (
                            format!("{}::{}", self.rust_type_key(en), rust_ident(variant)),
                            ts,
                        )
                    }
                    _ => (
                        format!("{}::{}", rust_ident(&path[0]), rust_ident(variant)),
                        vec![],
                    ),
                };
                let ps: Vec<String> = pats
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let st = sub_tys.get(i).cloned().unwrap_or(Ty::Unit);
                        self.emit_pattern(p, &st, by_ref)
                    })
                    .collect();
                format!("{prefix}({})", ps.join(", "))
            }
            PatternKind::VariantStruct {
                path,
                fields,
                has_rest,
            } => {
                let tail = path.last().map_or("", String::as_str);
                let (ctor_prefix, field_map): (String, HashMap<String, Ty>) = match base_ty {
                    Ty::Struct(sname) => (
                        self.rust_type_key(sname),
                        self.info
                            .structs
                            .get(sname)
                            .map(|sd| {
                                sd.fields
                                    .iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default(),
                    ),
                    Ty::StateBlock(sname) => (
                        self.rust_type_key(sname),
                        self.info
                            .state_blocks
                            .get(sname)
                            .map(|sb| {
                                sb.fields
                                    .iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default(),
                    ),
                    Ty::Enum(ename) => {
                        let fm = self
                            .info
                            .enums
                            .get(ename)
                            .and_then(|ed| ed.variants.iter().find(|v| v.name == tail))
                            .and_then(|v| match &v.kind {
                                EnumVariantDefKind::Struct(fs) => Some(
                                    fs.iter()
                                        .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                        .collect(),
                                ),
                                _ => None,
                            })
                            .unwrap_or_default();
                        (
                            format!("{}::{}", self.rust_type_key(ename), rust_ident(tail)),
                            fm,
                        )
                    }
                    Ty::StateMachine(sm_key) => {
                        let fm = self
                            .info
                            .state_machines
                            .get(sm_key)
                            .and_then(|sm| sm.states.iter().find(|(n, _, _)| n == tail))
                            .map(|(_, fs, _)| {
                                fs.iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        (
                            format!("{}::{}", self.rust_sm_names(sm_key).0, rust_ident(tail)),
                            fm,
                        )
                    }
                    Ty::StateMachineEvent(sm_key) => {
                        let fm = self
                            .info
                            .state_machines
                            .get(sm_key)
                            .and_then(|sm| sm.events.iter().find(|(n, _)| n == tail))
                            .map(|(_, fs)| {
                                fs.iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        (
                            format!("{}::{}", self.rust_sm_names(sm_key).1, rust_ident(tail)),
                            fm,
                        )
                    }
                    Ty::StateMachineError(sm_key) => {
                        let mut fm = HashMap::new();
                        fm.insert("state".to_string(), Ty::Str);
                        if tail != "TerminalState" {
                            fm.insert("event".to_string(), Ty::Str);
                        }
                        (
                            format!("{}::{}", self.rust_sm_names(sm_key).2, rust_ident(tail)),
                            fm,
                        )
                    }
                    _ => (
                        format!("{}::{}", rust_ident(&path[0]), rust_ident(tail)),
                        HashMap::new(),
                    ),
                };
                let mut fs: Vec<String> = fields
                    .iter()
                    .map(|(fnm, fp, _)| {
                        let fty = field_map.get(fnm).cloned().unwrap_or(Ty::Unit);
                        format!(
                            "{}: {}",
                            rust_ident(fnm),
                            self.emit_pattern(fp, &fty, by_ref)
                        )
                    })
                    .collect();
                if *has_rest {
                    fs.push("..".to_string());
                }
                format!("{ctor_prefix} {{ {} }}", fs.join(", "))
            }
            PatternKind::Struct {
                struct_name,
                fields,
                has_rest,
            } => {
                let (rname, field_map): (String, HashMap<String, Ty>) = match base_ty {
                    Ty::Struct(sname) => (
                        self.rust_type_key(sname),
                        self.info
                            .structs
                            .get(sname)
                            .map(|sd| {
                                sd.fields
                                    .iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default(),
                    ),
                    Ty::StateBlock(sname) => (
                        self.rust_type_key(sname),
                        self.info
                            .state_blocks
                            .get(sname)
                            .map(|sb| {
                                sb.fields
                                    .iter()
                                    .map(|(n, t)| (n.clone(), t.strip_refinement()))
                                    .collect()
                            })
                            .unwrap_or_default(),
                    ),
                    _ => (rust_ident(struct_name), HashMap::new()),
                };
                let mut fs: Vec<String> = fields
                    .iter()
                    .map(|(fnm, fp, _)| {
                        let fty = field_map.get(fnm).cloned().unwrap_or(Ty::Unit);
                        format!(
                            "{}: {}",
                            rust_ident(fnm),
                            self.emit_pattern(fp, &fty, by_ref)
                        )
                    })
                    .collect();
                if *has_rest {
                    fs.push("..".to_string());
                }
                format!("{rname} {{ {} }}", fs.join(", "))
            }
        }
    }

    fn emit_fn_call_by_key(&self, fn_key: &str, args: &[Expr]) -> String {
        let mut call_args = Vec::new();
        if let Some((_, _, effs)) = self.info.fn_sigs.get(fn_key) {
            for eff_key in effs {
                call_args.push(self.rust_effect_param(eff_key));
            }
        }
        for a in args {
            call_args.push(self.emit_expr(a));
        }
        format!("{}({})", self.rust_fn_name(fn_key), call_args.join(", "))
    }

    fn emit_expr(&self, expr: &Expr) -> String {
        if let Some(fc) = self.info.folded_consts.get(&expr.id) {
            return self.emit_folded_const(fc);
        }

        let expr_ty = self.info.expr_tys.get(&expr.id).cloned().unwrap_or(Ty::Unit);
        match &expr.kind {
            ExprKind::UnitLit => "()".to_string(),
            ExprKind::IntLit { raw, .. } => format!("({raw}_i64)"),
            ExprKind::DecLit { .. } => "Price(0_i64)".to_string(),
            ExprKind::BoolLit(b) => b.to_string(),
            ExprKind::StrLit(s) => format!("{s:?}.to_string()"),
            ExprKind::Ident(n) => {
                let rn = rust_ident(n);
                if self.needs_auto_clone(&expr_ty) {
                    format!("{rn}.clone()")
                } else {
                    rn
                }
            }
            ExprKind::StateField { field } => {
                let var = format!("__s_{field}");
                if self.needs_auto_clone(&expr_ty) {
                    format!("{var}.clone()")
                } else {
                    var
                }
            }
            ExprKind::EventField { field } => {
                let var = format!("__e_{field}");
                if self.needs_auto_clone(&expr_ty) {
                    format!("{var}.clone()")
                } else {
                    var
                }
            }
            ExprKind::FieldAccess { base, field } => {
                let b = self.emit_place_no_outer_parens(base);
                let f = rust_ident(field);
                if self.needs_auto_clone(&expr_ty) {
                    format!("({b}.{f}).clone()")
                } else {
                    format!("{b}.{f}")
                }
            }
            ExprKind::Index { base, index } => {
                let b = self.emit_place_no_outer_parens(base);
                let idx = self.emit_expr(index);
                let idx_usize = format!(
                    "<usize as std::convert::TryFrom<u64>>::try_from({idx}).expect(\"Jian index out of range\")"
                );
                if self.needs_auto_clone(&expr_ty) {
                    format!("({b}[{idx_usize}]).clone()")
                } else {
                    format!("{b}[{idx_usize}]")
                }
            }
            ExprKind::Try { expr: inner } => {
                format!("({})?", self.emit_expr(inner))
            }
            ExprKind::FnCall { callee, args, .. } => {
                let fn_key = match self.info.resolved_paths.get(&expr.id) {
                    Some(ResolvedPathTarget::FnCall(k)) => k.as_str(),
                    _ => callee.as_str(),
                };
                self.emit_fn_call_by_key(fn_key, args)
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                // 1. Effect.method(...) / alias::Effect.method(...) 调用
                if self.info.effect_calls.contains(&expr.id) {
                    let eff_key = self
                        .info
                        .resolved_effect_calls
                        .get(&expr.id)
                        .map(String::as_str)
                        .or(match &receiver.kind {
                            ExprKind::Ident(n) => Some(n.as_str()),
                            _ => None,
                        })
                        .unwrap_or("Console");
                    let a_codes: Vec<String> = args.iter().map(|a| self.emit_expr(a)).collect();
                    return format!(
                        "{}.{}({})",
                        self.rust_effect_param(eff_key),
                        rust_ident(method),
                        a_codes.join(", ")
                    );
                }

                // 2. 普通值方法调用
                let rty = self
                    .info
                    .expr_tys
                    .get(&receiver.id)
                    .cloned()
                    .unwrap_or(Ty::Unit)
                    .strip_refinement();

                // 显式 `.clone()`（原地借用接收者后调用 `.clone()`）
                if method == "clone" {
                    return format!("(&{}).clone()", self.emit_place_no_outer_parens(receiver));
                }

                // `StateBlock::as_view()`（原地借用返回 `&S`）
                if method == "as_view" && matches!(rty, Ty::StateBlock(_)) {
                    return format!("&{}", self.emit_place_no_outer_parens(receiver));
                }

                // `StateMachine::is_terminal()`（原地只读借用）
                if method == "is_terminal" && matches!(rty, Ty::StateMachine(_)) {
                    return format!(
                        "(&{}).is_terminal()",
                        self.emit_place_no_outer_parens(receiver)
                    );
                }

                let is_mut = matches!(
                    method.as_str(),
                    "set" | "push_overwrite" | "try_push" | "pop_front" | "clear"
                );
                let is_borrow = is_mut
                    || matches!(
                        (&rty, method.as_str()),
                        (Ty::Array(_, _), "len" | "get" | "as_slice" | "slice")
                            | (Ty::Slice(_), "len" | "is_empty" | "get" | "slice")
                            | (
                                Ty::FixedStr(_),
                                "len"
                                    | "cap"
                                    | "is_empty"
                                    | "byte_at"
                                    | "to_ascii_uppercase"
                                    | "eq_str"
                            )
                            | (
                                Ty::Str,
                                "len"
                                    | "is_empty"
                                    | "starts_with"
                                    | "ends_with"
                                    | "contains"
                                    | "strip_prefix"
                                    | "strip_suffix"
                                    | "trim"
                                    | "index_of"
                                    | "byte_at"
                                    | "slice_bytes"
                                    | "replace"
                            )
                            | (
                                Ty::RingBuf(_, _),
                                "len" | "cap" | "is_empty" | "is_full" | "get" | "last"
                            )
                            | (Ty::Option(_), "is_some" | "is_none")
                            | (Ty::Result(_, _), "is_ok" | "is_err")
                    );
                let recv_place = self.emit_place_no_outer_parens(receiver);
                let a: Vec<String> = args.iter().map(|x| self.emit_expr(x)).collect();

                if is_borrow {
                    match (&rty, method.as_str()) {
                        (Ty::Array(_, _), "len") => format!("((&{recv_place}).len() as u64)"),
                        (Ty::Array(_, _), "get") => format!(
                            "<usize as std::convert::TryFrom<u64>>::try_from({}).ok().and_then(|__i| (&{recv_place}).get(__i).cloned())",
                            a[0]
                        ),
                        (Ty::Array(_, _), "set") => {
                            format!("{recv_place}.__jian_set({}, {})", a[0], a[1])
                        }
                        (Ty::Array(_, _), "as_slice") => format!("(&{recv_place}).as_slice()"),
                        (Ty::Array(_, _), "slice") => format!(
                            "{{ let __jian_s = ({}); let __jian_e = ({}); match (<usize as std::convert::TryFrom<u64>>::try_from(__jian_s), <usize as std::convert::TryFrom<u64>>::try_from(__jian_e)) {{ (Ok(__s), Ok(__e)) => (&{recv_place}).get(__s..__e), _ => None }} }}",
                            a[0], a[1]
                        ),
                        (Ty::Slice(_), "len") => format!("(({recv_place}).len() as u64)"),
                        (Ty::Slice(_), "is_empty") => format!("({recv_place}).is_empty()"),
                        (Ty::Slice(_), "get") => format!(
                            "<usize as std::convert::TryFrom<u64>>::try_from({}).ok().and_then(|__i| ({recv_place}).get(__i).cloned())",
                            a[0]
                        ),
                        (Ty::Slice(_), "slice") => format!(
                            "{{ let __jian_s = ({}); let __jian_e = ({}); match (<usize as std::convert::TryFrom<u64>>::try_from(__jian_s), <usize as std::convert::TryFrom<u64>>::try_from(__jian_e)) {{ (Ok(__s), Ok(__e)) => ({recv_place}).get(__s..__e), _ => None }} }}",
                            a[0], a[1]
                        ),
                        (Ty::FixedStr(_), m) => format!("(&{recv_place}).{m}({})", a.join(", ")),
                        (Ty::Str, "len") => format!("((&{recv_place}).len() as u64)"),
                        (Ty::Str, "is_empty") => format!("(&{recv_place}).is_empty()"),
                        (Ty::Str, "starts_with") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); __jian_recv.as_str().starts_with(({}).as_str()) }}",
                            a[0]
                        ),
                        (Ty::Str, "ends_with") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); __jian_recv.as_str().ends_with(({}).as_str()) }}",
                            a[0]
                        ),
                        (Ty::Str, "contains") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); __jian_recv.as_str().contains(({}).as_str()) }}",
                            a[0]
                        ),
                        (Ty::Str, "strip_prefix") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); __jian_recv.as_str().strip_prefix(({}).as_str()).map(str::to_string) }}",
                            a[0]
                        ),
                        (Ty::Str, "strip_suffix") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); __jian_recv.as_str().strip_suffix(({}).as_str()).map(str::to_string) }}",
                            a[0]
                        ),
                        (Ty::Str, "trim") => format!("(&{recv_place}).trim().to_string()"),
                        (Ty::Str, "index_of") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); let __jian_n = ({}); if __jian_n.is_empty() {{ Some(0u64) }} else {{ __jian_recv.as_str().find(__jian_n.as_str()).map(|__i| __i as u64) }} }}",
                            a[0]
                        ),
                        (Ty::Str, "byte_at") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); <usize as std::convert::TryFrom<u64>>::try_from({}).ok().and_then(|__i| __jian_recv.as_bytes().get(__i).copied()) }}",
                            a[0]
                        ),
                        (Ty::Str, "slice_bytes") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); let __jian_s: &str = __jian_recv.as_str(); match (<usize as std::convert::TryFrom<u64>>::try_from({}), <usize as std::convert::TryFrom<u64>>::try_from({})) {{ (Ok(__st), Ok(__en)) if __st <= __en && __en <= __jian_s.len() && __jian_s.is_char_boundary(__st) && __jian_s.is_char_boundary(__en) => Some(__jian_s[__st..__en].to_string()), _ => None }} }}",
                            a[0], a[1]
                        ),
                        (Ty::Str, "replace") => format!(
                            "{{ let __jian_recv = (&{recv_place}).clone(); let __jian_s: &str = __jian_recv.as_str(); let __jian_f = ({}); let __jian_t = ({}); if __jian_f.is_empty() {{ __jian_s.to_string() }} else {{ let __max: usize = 8 * 1024 * 1024; let mut __out = std::string::String::new(); let mut __cur: usize = 0; while let Some(__rel) = __jian_s[__cur..].find(__jian_f.as_str()) {{ let __pos = __cur + __rel; let __seg = &__jian_s[__cur..__pos]; assert!(__out.len().checked_add(__seg.len()).and_then(|__v| __v.checked_add(__jian_t.len())).is_some_and(|__n| __n <= __max), \"string replace output exceeds single-string limit\"); __out.push_str(__seg); __out.push_str(__jian_t.as_str()); __cur = __pos + __jian_f.len(); }} let __tail = &__jian_s[__cur..]; assert!(__out.len().checked_add(__tail.len()).is_some_and(|__n| __n <= __max), \"string replace output exceeds single-string limit\"); __out.push_str(__tail); __out }} }}",
                            a[0], a[1]
                        ),
                        (Ty::RingBuf(_, _), m) if is_mut => {
                            format!("{recv_place}.{m}({})", a.join(", "))
                        }
                        (Ty::RingBuf(_, _), m) => {
                            format!("(&{recv_place}).{m}({})", a.join(", "))
                        }
                        _ => format!("(&{recv_place}).{}({})", rust_ident(method), a.join(", ")),
                    }
                } else {
                    let recv_code = self.emit_expr(receiver);
                    match (&rty, method.as_str()) {
                        (Ty::StateMachine(_), "step") => {
                            format!("({recv_code}).step({})", a[0])
                        }
                        (Ty::Int { .. }, "abs") => format!("({recv_code}).checked_abs()"),
                        (Ty::Int { .. }, "rem_euclid") => format!(
                            "({recv_code}).checked_rem_euclid({}).expect(\"Jian integer rem_euclid error\")",
                            a[0]
                        ),
                        (Ty::Int { .. }, m) => format!("({recv_code}).{m}({})", a.join(", ")),
                        (Ty::Fixed { .. }, m) => format!("({recv_code}).{m}({})", a.join(", ")),
                        (Ty::Option(_), m) => format!("({recv_code}).{m}({})", a.join(", ")),
                        (Ty::Result(_, _), m) => format!("({recv_code}).{m}({})", a.join(", ")),
                        _ => format!("({recv_code}).{}({})", rust_ident(method), a.join(", ")),
                    }
                }
            }
            ExprKind::PathValue { path, .. } => {
                if path.len() == 2 && path[0] == "Option" && path[1] == "None" {
                    if let Ty::Option(inner) = expr_ty {
                        return format!("Option::<{}>::None", self.rust_type(&inner));
                    }
                    return "Option::None".to_string();
                }
                if let Some(ResolvedPathTarget::EnumVariant(ekey, var)) =
                    self.info.resolved_paths.get(&expr.id)
                {
                    return format!("{}::{}", self.rust_type_key(ekey), rust_ident(var));
                }
                let member = path.last().map_or("", String::as_str);
                format!("{}::{}", rust_ident(&path[0]), rust_ident(member))
            }
            ExprKind::PathCall { path, args, .. } => {
                if let Some(target) = self.info.resolved_paths.get(&expr.id) {
                    match target {
                        ResolvedPathTarget::FnCall(fn_key) => {
                            return self.emit_fn_call_by_key(fn_key, args);
                        }
                        ResolvedPathTarget::BuiltinAssoc(ukey, mem) => {
                            let a: Vec<String> = args.iter().map(|x| self.emit_expr(x)).collect();
                            return format!("{}::{mem}({})", self.rust_type_key(ukey), a.join(", "));
                        }
                        ResolvedPathTarget::EnumVariant(ekey, var) => {
                            let a: Vec<String> = args.iter().map(|x| self.emit_expr(x)).collect();
                            return format!(
                                "{}::{}({})",
                                self.rust_type_key(ekey),
                                rust_ident(var),
                                a.join(", ")
                            );
                        }
                        _ => {}
                    }
                }
                let a: Vec<String> = args.iter().map(|x| self.emit_expr(x)).collect();
                let head = path.first().map_or("", String::as_str);
                let member = path.last().map_or("", String::as_str);
                if head == "Option" && member == "Some" {
                    if let Ty::Option(inner) = &expr_ty {
                        return format!(
                            "Option::<{}>::Some({})",
                            self.rust_type(inner),
                            a.join(", ")
                        );
                    }
                    return format!("Option::Some({})", a.join(", "));
                }
                if head == "Result" && (member == "Ok" || member == "Err") {
                    if let Ty::Result(ok, err) = &expr_ty {
                        return format!(
                            "Result::<{}, {}>::{member}({})",
                            self.rust_type(ok),
                            self.rust_type(err),
                            a.join(", ")
                        );
                    }
                    return format!("Result::{member}({})", a.join(", "));
                }
                if let Some(w) = IntWidth::from_type_name(head) {
                    if member == "from" {
                        return format!("{}::from({})", w.rust_name(), a[0]);
                    }
                    if member == "try_from" {
                        return format!(
                            "<{} as std::convert::TryFrom<_>>::try_from({}).ok()",
                            w.rust_name(),
                            a[0]
                        );
                    }
                }
                if head == "FixedStr" {
                    let cap = match &expr_ty {
                        Ty::FixedStr(n) => *n,
                        Ty::Option(inner) => match inner.as_ref() {
                            Ty::FixedStr(n) => *n,
                            _ => 1,
                        },
                        _ => 1,
                    };
                    return format!("JianFixedStr::<{cap}>::{member}({})", a.join(", "));
                }
                if head == "RingBuf" && member == "new" {
                    if let Ty::RingBuf(elem, cap) = &expr_ty {
                        return format!("JianRingBuf::<{}, {cap}>::new()", self.rust_type(elem));
                    }
                }
                format!(
                    "{}::{}({})",
                    rust_ident(head),
                    rust_ident(member),
                    a.join(", ")
                )
            }
            ExprKind::PathStruct { path, fields, .. } => {
                let fs: Vec<String> = fields
                    .iter()
                    .map(|(n, e, _)| format!("{}: {}", rust_ident(n), self.emit_expr(e)))
                    .collect();
                if let Some(target) = self.info.resolved_paths.get(&expr.id) {
                    let ctor = match target {
                        ResolvedPathTarget::StructCtor(k)
                        | ResolvedPathTarget::StateBlockCtor(k) => self.rust_type_key(k),
                        ResolvedPathTarget::EnumVariant(k, v) => {
                            format!("{}::{}", self.rust_type_key(k), rust_ident(v))
                        }
                        ResolvedPathTarget::StateMachineInit(k, st) => {
                            format!("{}::{}", self.rust_sm_names(k).0, rust_ident(st))
                        }
                        ResolvedPathTarget::StateMachineEventCtor(k, ev) => {
                            format!("{}::{}", self.rust_sm_names(k).1, rust_ident(ev))
                        }
                        ResolvedPathTarget::StateMachineErrorCtor(k, err) => {
                            format!("{}::{}", self.rust_sm_names(k).2, rust_ident(err))
                        }
                        _ => path.join("::"),
                    };
                    return format!("{ctor} {{ {} }}", fs.join(", "));
                }
                let member = path.last().map_or("", String::as_str);
                format!(
                    "{}::{} {{ {} }}",
                    rust_ident(&path[0]),
                    rust_ident(member),
                    fs.join(", ")
                )
            }
            ExprKind::StructLit { name, fields } => {
                let fs: Vec<String> = fields
                    .iter()
                    .map(|(n, e, _)| format!("{}: {}", rust_ident(n), self.emit_expr(e)))
                    .collect();
                let rname = match self.info.resolved_paths.get(&expr.id) {
                    Some(
                        ResolvedPathTarget::StructCtor(k) | ResolvedPathTarget::StateBlockCtor(k),
                    ) => self.rust_type_key(k),
                    _ => rust_ident(name),
                };
                format!("{rname} {{ {} }}", fs.join(", "))
            }
            ExprKind::ArrayLit { elems } => {
                let es: Vec<String> = elems.iter().map(|e| self.emit_expr(e)).collect();
                format!("[{}]", es.join(", "))
            }
            ExprKind::ArrayRepeat { init, count } => {
                let init_code = self.emit_expr(init);
                let n = match count {
                    ConstCap::Lit(n, _) => *n,
                    ConstCap::Path(..) => 1,
                };
                if n == 1 {
                    format!("[{init_code}]")
                } else {
                    format!(
                        "{{ let __jian_init = {init_code}; std::array::from_fn::<_, {n}, _>(|_| __jian_init.clone()) }}"
                    )
                }
            }
            ExprKind::Unary { op, expr: inner } => {
                let code = self.emit_expr(inner);
                let ity = self
                    .info
                    .expr_tys
                    .get(&inner.id)
                    .cloned()
                    .unwrap_or(Ty::Unit);
                match op {
                    UnaryOp::Not => format!("(!({code}))"),
                    UnaryOp::Neg => match ity {
                        Ty::Int { .. } => {
                            format!("({code}).checked_neg().expect(\"Jian integer negation overflow\")")
                        }
                        Ty::Fixed { .. } | Ty::Bps { .. } => {
                            format!("({code}).checked_neg_trap()")
                        }
                        _ => format!("(-({code}))"),
                    },
                }
            }
            ExprKind::Binary { op, left, right } => {
                // Move 类型 `==`/`!=` 原地借用比较，绝不消费两侧操作数
                if matches!(op, BinaryOp::Eq | BinaryOp::Ne)
                    && self.info.move_eq_exprs.contains(&expr.id)
                {
                    let lp = self.emit_place_no_outer_parens(left);
                    let rp = self.emit_place_no_outer_parens(right);
                    return format!("(&{lp} {} &{rp})", op.as_str());
                }

                let l = self.emit_expr(left);
                let r = self.emit_expr(right);
                let lt = self
                    .info
                    .expr_tys
                    .get(&left.id)
                    .cloned()
                    .unwrap_or(Ty::Unit)
                    .strip_refinement();
                let rt = self
                    .info
                    .expr_tys
                    .get(&right.id)
                    .cloned()
                    .unwrap_or(Ty::Unit)
                    .strip_refinement();
                match op {
                    BinaryOp::Add => match (&lt, &rt) {
                        (Ty::Int { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_add({r}).expect(\"Jian integer add overflow\")")
                        }
                        (Ty::Fixed { .. }, Ty::Fixed { .. }) => {
                            format!("({l}).checked_add_trap({r})")
                        }
                        _ => format!("(({l}) + ({r}))"),
                    },
                    BinaryOp::Sub => match (&lt, &rt) {
                        (Ty::Int { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_sub({r}).expect(\"Jian integer sub overflow\")")
                        }
                        (Ty::Fixed { .. }, Ty::Fixed { .. }) => {
                            format!("({l}).checked_sub_trap({r})")
                        }
                        _ => format!("(({l}) - ({r}))"),
                    },
                    BinaryOp::Mul => match (&lt, &rt) {
                        (Ty::Int { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_mul({r}).expect(\"Jian integer mul overflow\")")
                        }
                        (Ty::Fixed { name: a, .. }, Ty::Fixed { name: b, .. })
                            if a == "Price" && b == "Qty" =>
                        {
                            format!("({l}).mul_qty({r})")
                        }
                        (Ty::Fixed { name: a, .. }, Ty::Fixed { name: b, .. })
                            if a == "Qty" && b == "Price" =>
                        {
                            format!("({r}).mul_qty({l})")
                        }
                        (Ty::Fixed { .. }, Ty::Bps { .. }) => {
                            format!("({l}).checked_mul_bps_trap({r})")
                        }
                        (Ty::Bps { .. }, Ty::Fixed { .. }) => {
                            format!("({r}).checked_mul_bps_trap({l})")
                        }
                        (Ty::Fixed { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_mul_int_trap({r})")
                        }
                        (Ty::Int { .. }, Ty::Fixed { .. }) => {
                            format!("({r}).checked_mul_int_trap({l})")
                        }
                        _ => format!("(({l}) * ({r}))"),
                    },
                    BinaryOp::Div => match (&lt, &rt) {
                        (Ty::Int { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_div({r}).expect(\"Jian integer div error\")")
                        }
                        (Ty::Fixed { .. }, Ty::Fixed { .. }) => {
                            format!("({l}).checked_div_unit_trap({r})")
                        }
                        (Ty::Fixed { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_div_int_trap({r})")
                        }
                        _ => format!("(({l}) / ({r}))"),
                    },
                    BinaryOp::Rem => match (&lt, &rt) {
                        (Ty::Int { .. }, Ty::Int { .. }) => {
                            format!("({l}).checked_rem({r}).expect(\"Jian integer rem error\")")
                        }
                        (Ty::Fixed { .. }, Ty::Fixed { .. }) => {
                            format!("({l}).checked_rem_unit_trap({r})")
                        }
                        _ => format!("(({l}) % ({r}))"),
                    },
                    _ => format!("(({l}) {} ({r}))", op.as_str()),
                }
            }
            ExprKind::If(node) => self.emit_if_node(node, 1, true),
            ExprKind::Match { scrutinee, arms } => self.emit_match(expr.id, scrutinee, arms, 1),
            ExprKind::Block(blk) => self.emit_block_expr(blk, 1),
            ExprKind::Await { .. }
            | ExprKind::With(_)
            | ExprKind::SelfVal
            | ExprKind::Range { .. }
            | ExprKind::EmbedBytes { .. }
            | ExprKind::EmbedStr { .. }
            | ExprKind::Format { .. } => {
                "unreachable!(\"Step 2B/3B feature is unsupported in Rust backend\")".to_string()
            }
        }
    }

    fn emit_state_machine(&mut self, sm: &StateMachineDecl) {
        let sm_key = self.canonical_local(&sm.name);
        let (state_enum, event_enum, err_enum) = self.rust_sm_names(&sm_key);
        let sm_def = self.info.state_machines.get(&sm_key);

        // 状态枚举：线性类型，严格不派生 `Clone`（杜绝复制状态机实例绕过 Typestate）
        self.out.push_str("#[derive(Debug, PartialEq, Eq)]\n");
        self.out.push_str(&format!("pub enum {state_enum} {{\n"));
        if let Some(def) = sm_def {
            for (sname, fields, _) in &def.states {
                self.out
                    .push_str(&format!("    {} {{\n", rust_ident(sname)));
                for (fname, fty) in fields {
                    self.out.push_str(&format!(
                        "        {}: {},\n",
                        rust_ident(fname),
                        self.rust_type(fty)
                    ));
                }
                self.out.push_str("    },\n");
            }
        }
        self.out.push_str("}\n\n");

        // 事件枚举（除非事件内嵌了线性状态机，否则派生 Clone）
        let ev_linear = Ty::StateMachineEvent(sm_key.clone())
            .ownership_kind(self.info.tables())
            .is_linear();
        if ev_linear {
            self.out.push_str("#[derive(Debug, PartialEq, Eq)]\n");
        } else {
            self.out
                .push_str("#[derive(Clone, Debug, PartialEq, Eq)]\n");
        }
        self.out.push_str(&format!("pub enum {event_enum} {{\n"));
        if let Some(def) = sm_def {
            for (evname, fields) in &def.events {
                self.out
                    .push_str(&format!("    {} {{\n", rust_ident(evname)));
                for (fname, fty) in fields {
                    self.out.push_str(&format!(
                        "        {}: {},\n",
                        rust_ident(fname),
                        self.rust_type(fty)
                    ));
                }
                self.out.push_str("    },\n");
            }
        }
        self.out.push_str("}\n\n");

        // 转移错误枚举（字段统一为 `std::string::String`，与 Jian `Str` 类型一等对齐）
        self.out.push_str(&format!(
            "#[derive(Clone, Debug, PartialEq, Eq)]\npub enum {err_enum} {{\n    Denied {{ state: std::string::String, event: std::string::String }},\n    TerminalState {{ state: std::string::String }},\n    NoMatchingGuard {{ state: std::string::String, event: std::string::String }},\n}}\n\n"
        ));

        self.out.push_str(&format!("impl {state_enum} {{\n"));
        self.out
            .push_str("    pub fn is_terminal(&self) -> bool {\n        matches!(self");
        let terminals: Vec<String> = sm
            .states
            .iter()
            .filter(|s| s.is_terminal)
            .map(|s| format!("Self::{} {{ .. }}", rust_ident(&s.name)))
            .collect();
        if terminals.is_empty() {
            self.out.push_str(", _ if false)\n    }\n\n");
        } else {
            self.out
                .push_str(&format!(", {})\n    }}\n\n", terminals.join(" | ")));
        }

        self.out.push_str(&format!(
            "    pub fn step(self, event: {event_enum}) -> Result<Self, {err_enum}> {{\n        match (self, event) {{\n"
        ));

        for s in &sm.states {
            let sname = rust_ident(&s.name);
            if s.is_terminal {
                self.out.push_str(&format!(
                    "            (Self::{sname} {{ .. }}, _) => Err({err_enum}::TerminalState {{ state: \"{}\".to_string() }}),\n",
                    s.name
                ));
                continue;
            }
            let s_pat = if s.fields.is_empty() {
                format!("Self::{sname} {{}}")
            } else {
                let binds: Vec<String> = s
                    .fields
                    .iter()
                    .map(|f| format!("{}: __s_{}", rust_ident(&f.name), f.name))
                    .collect();
                format!("Self::{sname} {{ {} }}", binds.join(", "))
            };

            for ev in &sm.events {
                let evname = rust_ident(&ev.name);
                let ev_pat = if ev.fields.is_empty() {
                    format!("{event_enum}::{evname} {{}}")
                } else {
                    let binds: Vec<String> = ev
                        .fields
                        .iter()
                        .map(|f| format!("{}: __e_{}", rust_ident(&f.name), f.name))
                        .collect();
                    format!("{event_enum}::{evname} {{ {} }}", binds.join(", "))
                };

                let matching: Vec<&TransitionRule> = sm
                    .rules
                    .iter()
                    .filter(|r| match r {
                        TransitionRule::On {
                            from_state, event, ..
                        }
                        | TransitionRule::Deny {
                            from_state, event, ..
                        } => from_state == &s.name && event == &ev.name,
                    })
                    .collect();

                if matching
                    .iter()
                    .any(|r| matches!(r, TransitionRule::Deny { .. }))
                {
                    self.out.push_str(&format!(
                        "            ({s_pat}, {ev_pat}) => Err({err_enum}::Denied {{ state: \"{}\".to_string(), event: \"{}\".to_string() }}),\n",
                        s.name, ev.name
                    ));
                    continue;
                }

                self.out
                    .push_str(&format!("            ({s_pat}, {ev_pat}) => {{\n"));
                let mut has_unguarded = false;
                for r in &matching {
                    if let TransitionRule::On {
                        guard,
                        to_state,
                        field_inits,
                        ..
                    } = r
                    {
                        let inits: Vec<String> = field_inits
                            .iter()
                            .map(|(fname, fexpr, _)| {
                                format!("{}: {}", rust_ident(fname), self.emit_expr(fexpr))
                            })
                            .collect();
                        let ctor = format!(
                            "Self::{} {{ {} }}",
                            rust_ident(to_state),
                            inits.join(", ")
                        );
                        if let Some(g) = guard {
                            let gcode = self.emit_expr(g);
                            self.out.push_str(&format!(
                                "                if {gcode} {{ return Ok({ctor}); }}\n"
                            ));
                        } else {
                            has_unguarded = true;
                            self.out.push_str(&format!("                Ok({ctor})\n"));
                        }
                    }
                }
                if !has_unguarded {
                    self.out.push_str(&format!(
                        "                Err({err_enum}::NoMatchingGuard {{ state: \"{}\".to_string(), event: \"{}\".to_string() }})\n",
                        s.name, ev.name
                    ));
                }
                self.out.push_str("            }\n");
            }
        }

        self.out.push_str("        }\n    }\n}\n\n");
    }
}
