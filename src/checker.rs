use crate::ast::*;
use crate::diag::{Diagnostic, Span};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Debug)]
struct EffectSig {
    methods: HashMap<String, (Vec<TypeRef>, TypeRef)>,
}

#[derive(Clone, Debug)]
struct FnSig {
    params: Vec<TypeRef>,
    ret_ty: TypeRef,
    effects: HashSet<String>,
}

pub fn check_program(file: &str, prog: &Program) -> Vec<Diagnostic> {
    let mut effects = HashMap::new();
    let mut console_methods = HashMap::new();
    console_methods.insert("println".to_string(), (vec![TypeRef::Str], TypeRef::Int));
    console_methods.insert("print".to_string(), (vec![TypeRef::Str], TypeRef::Int));
    effects.insert(
        "Console".to_string(),
        EffectSig {
            methods: console_methods,
        },
    );
    let mut c = Checker {
        file: file.to_string(),
        effects,
        fns: HashMap::new(),
        diags: Vec::new(),
    };
    c.collect_sigs(prog);
    c.check_items(prog);
    c.diags
}

struct Checker {
    file: String,
    effects: HashMap<String, EffectSig>,
    fns: HashMap<String, FnSig>,
    diags: Vec<Diagnostic>,
}

impl Checker {
    fn validate_type(&mut self, ty: &TypeRef, span: Span) {
        if let TypeRef::Bps { min, max } = *ty {
            if min > max {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_INVALID_RANGE",
                        "E_INVALID_RANGE.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("min", min.to_string())
                    .with_arg("max", max.to_string())
                    .with_hint_key("E_INVALID_RANGE.hint"),
                );
            }
        }
    }

    fn collect_sigs(&mut self, prog: &Program) {
        let mut sm_names = HashSet::new();
        for item in &prog.items {
            match item {
                Item::Effect(e) => {
                    if self.effects.contains_key(&e.name) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_DUP_EFFECT",
                                "E_DUP_EFFECT.msg",
                                &self.file,
                                e.span,
                            )
                            .with_arg("name", &e.name)
                            .with_symbol(&e.name),
                        );
                        continue;
                    }
                    let mut methods = HashMap::new();
                    for m in &e.methods {
                        for p in &m.params {
                            self.validate_type(&p.ty, p.span);
                        }
                        self.validate_type(&m.ret_ty, m.span);
                        if methods.contains_key(&m.name) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DUP_EFFECT_METHOD",
                                    "E_DUP_EFFECT_METHOD.msg",
                                    &self.file,
                                    m.span,
                                )
                                .with_arg("effect", &e.name)
                                .with_arg("method", &m.name),
                            );
                        } else {
                            methods.insert(
                                m.name.clone(),
                                (
                                    m.params.iter().map(|p| p.ty.clone()).collect(),
                                    m.ret_ty.clone(),
                                ),
                            );
                        }
                    }
                    self.effects.insert(e.name.clone(), EffectSig { methods });
                }
                Item::Fn(f) => {
                    if self.fns.contains_key(&f.name) {
                        self.diags.push(
                            Diagnostic::error_key("E_DUP_FN", "E_DUP_FN.msg", &self.file, f.span)
                                .with_arg("name", &f.name)
                                .with_symbol(&f.name),
                        );
                        continue;
                    }
                    for p in &f.params {
                        self.validate_type(&p.ty, p.span);
                    }
                    self.validate_type(&f.ret_ty, f.span);
                    let mut eff_set = HashSet::new();
                    for (ename, _) in &f.effects {
                        eff_set.insert(ename.clone());
                    }
                    self.fns.insert(
                        f.name.clone(),
                        FnSig {
                            params: f.params.iter().map(|p| p.ty.clone()).collect(),
                            ret_ty: f.ret_ty.clone(),
                            effects: eff_set,
                        },
                    );
                }
                Item::StateMachine(sm) => {
                    if !sm_names.insert(sm.name.clone()) {
                        self.diags.push(
                            Diagnostic::error_key("E_DUP_SM", "E_DUP_SM.msg", &self.file, sm.span)
                                .with_arg("name", &sm.name)
                                .with_symbol(&sm.name),
                        );
                    }
                }
            }
        }
    }

    fn check_items(&mut self, prog: &Program) {
        for item in &prog.items {
            match item {
                Item::Effect(_) => {}
                Item::Fn(f) => self.check_fn(f),
                Item::StateMachine(sm) => self.check_state_machine(sm),
            }
        }
    }

    fn check_fn(&mut self, f: &FnDecl) {
        let mut allowed_effects = HashSet::new();
        for (ename, esp) in &f.effects {
            if !self.effects.contains_key(ename) {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_UNKNOWN_EFFECT",
                        "E_UNKNOWN_EFFECT.uses.msg",
                        &self.file,
                        *esp,
                    )
                    .with_arg("fn_name", &f.name)
                    .with_arg("effect", ename)
                    .with_symbol(ename)
                    .with_hint_key("E_UNKNOWN_EFFECT.uses.hint"),
                );
            } else if !allowed_effects.insert(ename.clone()) {
                // 拦截同一函数签名 uses [...] 中重复声明相同副作用，避免生成重名形参。
                self.diags.push(
                    Diagnostic::error_key(
                        "E_DUP_USES_EFFECT",
                        "E_DUP_USES_EFFECT.msg",
                        &self.file,
                        *esp,
                    )
                    .with_arg("fn_name", &f.name)
                    .with_arg("effect", ename)
                    .with_symbol(ename)
                    .with_hint_key("E_DUP_USES_EFFECT.hint"),
                );
            }
        }

        let mut env: HashMap<String, TypeRef> = HashMap::new();
        for p in &f.params {
            if env.insert(p.name.clone(), p.ty.clone()).is_some() {
                self.diags.push(
                    Diagnostic::error_key("E_DUP_PARAM", "E_DUP_PARAM.msg", &self.file, p.span)
                        .with_arg("fn_name", &f.name)
                        .with_arg("param", &p.name),
                );
            }
        }

        // Contracts: requires (pure)
        let pure_effects = HashSet::new();
        for req in &f.requires {
            if let Some(ty) = self.check_expr(req, &env, &pure_effects, None, None, &f.name) {
                if ty != TypeRef::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.requires.msg",
                            &self.file,
                            req.span,
                        )
                        .with_expected_found("Bool", ty.to_string()),
                    );
                } else if matches!(req.kind, ExprKind::BoolLit(false)) {
                    self.diags.push(Diagnostic::error_key(
                        "E_CONTRACT_UNSAT",
                        "E_CONTRACT_UNSAT.requires.msg",
                        &self.file,
                        req.span,
                    ));
                }
            }
        }

        // Contracts: ensures (pure, with `result` bound to ret_ty)
        let mut ensures_env = env.clone();
        ensures_env.insert("result".to_string(), f.ret_ty.clone());
        for ens in &f.ensures {
            if let Some(ty) =
                self.check_expr(ens, &ensures_env, &pure_effects, None, None, &f.name)
            {
                if ty != TypeRef::Bool {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_CONTRACT_TYPE",
                            "E_CONTRACT_TYPE.ensures.msg",
                            &self.file,
                            ens.span,
                        )
                        .with_expected_found("Bool", ty.to_string()),
                    );
                } else if matches!(ens.kind, ExprKind::BoolLit(false)) {
                    self.diags.push(Diagnostic::error_key(
                        "E_CONTRACT_UNSAT",
                        "E_CONTRACT_UNSAT.ensures.msg",
                        &self.file,
                        ens.span,
                    ));
                }
            }
        }

        let returns = self.check_stmts(&f.body, &mut env, &allowed_effects, &f.ret_ty, &f.name);
        if !returns {
            self.diags.push(
                Diagnostic::error_key(
                    "E_MISSING_RETURN",
                    "E_MISSING_RETURN.msg",
                    &self.file,
                    f.span,
                )
                .with_arg("fn_name", &f.name)
                .with_arg("ret_ty", f.ret_ty.to_string())
                .with_symbol(&f.name)
                .with_hint_key("E_MISSING_RETURN.hint"),
            );
        }
    }

    fn check_stmts(
        &mut self,
        stmts: &[Stmt],
        env: &mut HashMap<String, TypeRef>,
        allowed_effects: &HashSet<String>,
        ret_ty: &TypeRef,
        fn_name: &str,
    ) -> bool {
        let mut guaranteed_return = false;
        for stmt in stmts {
            match stmt {
                Stmt::Let {
                    name,
                    ty,
                    value,
                    span,
                } => {
                    self.validate_type(ty, *span);
                    if let Some(vty) =
                        self.check_expr(value, env, allowed_effects, None, None, fn_name)
                    {
                        self.check_assignable(ty, &vty, value, *span, fn_name);
                    }
                    env.insert(name.clone(), ty.clone());
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    if let Some(cty) =
                        self.check_expr(cond, env, allowed_effects, None, None, fn_name)
                    {
                        if cty != TypeRef::Bool {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.if_cond.msg",
                                    &self.file,
                                    cond.span,
                                )
                                .with_expected_found("Bool", cty.to_string()),
                            );
                        }
                    }
                    let mut then_env = env.clone();
                    let then_ret =
                        self.check_stmts(then_body, &mut then_env, allowed_effects, ret_ty, fn_name);
                    let else_ret = if else_body.is_empty() {
                        false
                    } else {
                        let mut else_env = env.clone();
                        self.check_stmts(else_body, &mut else_env, allowed_effects, ret_ty, fn_name)
                    };
                    if then_ret && else_ret {
                        guaranteed_return = true;
                    }
                }
                Stmt::Return { value, span } => {
                    if let Some(vty) =
                        self.check_expr(value, env, allowed_effects, None, None, fn_name)
                    {
                        self.check_assignable(ret_ty, &vty, value, *span, fn_name);
                    }
                    guaranteed_return = true;
                }
                Stmt::Expr { value, .. } => {
                    let _ = self.check_expr(value, env, allowed_effects, None, None, fn_name);
                }
            }
        }
        guaranteed_return
    }

    fn const_int(expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLit(v) => Some(*v),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => Self::const_int(inner).and_then(i64::checked_neg),
            _ => None,
        }
    }

    fn check_assignable(
        &mut self,
        expected: &TypeRef,
        found: &TypeRef,
        expr: &Expr,
        span: Span,
        context: &str,
    ) {
        if expected == found {
            return;
        }
        match (expected, found) {
            (TypeRef::Bps { min, max }, TypeRef::Int) => {
                if let Some(v) = Self::const_int(expr) {
                    if v < *min || v > *max {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_RANGE_VIOLATION",
                                "E_RANGE_VIOLATION.lit.msg",
                                &self.file,
                                expr.span,
                            )
                            .with_arg("val", v.to_string())
                            .with_arg("min", min.to_string())
                            .with_arg("max", max.to_string())
                            .with_symbol(context)
                            .with_expected_found(format!("Bps<{min}..={max}>"), v.to_string())
                            .with_hint_key("E_RANGE_VIOLATION.lit.hint"),
                        );
                    }
                    return;
                }
            }
            (TypeRef::Bps { min, max }, TypeRef::Bps { min: fmin, max: fmax }) => {
                if fmin >= min && fmax <= max {
                    return;
                }
                self.diags.push(
                    Diagnostic::error_key(
                        "E_RANGE_VIOLATION",
                        "E_RANGE_VIOLATION.subrange.msg",
                        &self.file,
                        span,
                    )
                    .with_arg("fmin", fmin.to_string())
                    .with_arg("fmax", fmax.to_string())
                    .with_arg("min", min.to_string())
                    .with_arg("max", max.to_string())
                    .with_arg("wmin", (*min).min(*fmin).to_string())
                    .with_arg("wmax", (*max).max(*fmax).to_string())
                    .with_symbol(context)
                    .with_expected_found(format!("Bps<{min}..={max}>"), format!("Bps<{fmin}..={fmax}>"))
                    .with_hint_key("E_RANGE_VIOLATION.subrange.hint"),
                );
                return;
            }
            (TypeRef::Price, TypeRef::Int) | (TypeRef::Qty, TypeRef::Int)
                if Self::const_int(expr).is_some() =>
            {
                return;
            }
            _ => {}
        }

        self.diags.push(
            Diagnostic::error_key(
                "E_TYPE_MISMATCH",
                "E_TYPE_MISMATCH.assign.msg",
                &self.file,
                span,
            )
            .with_arg("context", context)
            .with_arg("expected", expected.to_string())
            .with_arg("found", found.to_string())
            .with_symbol(context)
            .with_expected_found(expected.to_string(), found.to_string()),
        );
    }

    fn check_expr(
        &mut self,
        expr: &Expr,
        env: &HashMap<String, TypeRef>,
        allowed_effects: &HashSet<String>,
        state_fields: Option<(&str, &HashMap<String, TypeRef>)>,
        event_fields: Option<(&str, &HashMap<String, TypeRef>)>,
        context: &str,
    ) -> Option<TypeRef> {
        match &expr.kind {
            ExprKind::IntLit(_) => Some(TypeRef::Int),
            ExprKind::BoolLit(_) => Some(TypeRef::Bool),
            ExprKind::StrLit(_) => Some(TypeRef::Str),
            ExprKind::Ident(name) => match env.get(name) {
                Some(ty) => Some(ty.clone()),
                None => {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_IDENT",
                            "E_UNKNOWN_IDENT.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", name)
                        .with_symbol(name),
                    );
                    None
                }
            },
            ExprKind::FieldAccess { base, field } => {
                if base == "state" {
                    let Some((state_name, fields)) = state_fields else {
                        self.diags.push(Diagnostic::error_key(
                            "E_SM_SCOPE",
                            "E_SM_SCOPE.state.msg",
                            &self.file,
                            expr.span,
                        ));
                        return None;
                    };
                    match fields.get(field) {
                        Some(ty) => Some(ty.clone()),
                        None => {
                            let valid: Vec<&str> = fields.keys().map(String::as_str).collect();
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_UNKNOWN_FIELD",
                                    "E_SM_UNKNOWN_FIELD.state.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("state", state_name)
                                .with_arg("field", field)
                                .with_symbol(format!("{state_name}.{field}"))
                                .with_expected_found(format!("{valid:?}"), field.clone())
                                .with_hint_key("E_SM_UNKNOWN_FIELD.state.hint"),
                            );
                            None
                        }
                    }
                } else if base == "event" {
                    let Some((event_name, fields)) = event_fields else {
                        self.diags.push(Diagnostic::error_key(
                            "E_SM_SCOPE",
                            "E_SM_SCOPE.event.msg",
                            &self.file,
                            expr.span,
                        ));
                        return None;
                    };
                    match fields.get(field) {
                        Some(ty) => Some(ty.clone()),
                        None => {
                            let valid: Vec<&str> = fields.keys().map(String::as_str).collect();
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_UNKNOWN_FIELD",
                                    "E_SM_UNKNOWN_FIELD.event.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("event", event_name)
                                .with_arg("field", field)
                                .with_symbol(format!("{event_name}.{field}"))
                                .with_expected_found(format!("{valid:?}"), field.clone()),
                            );
                            None
                        }
                    }
                } else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_FIELD_BASE",
                            "E_UNKNOWN_FIELD_BASE.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("base", base)
                        .with_arg("field", field),
                    );
                    None
                }
            }
            ExprKind::FnCall { callee, args } => {
                let Some(sig) = self.fns.get(callee).cloned() else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_FN",
                            "E_UNKNOWN_FN.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("name", callee)
                        .with_symbol(callee),
                    );
                    return None;
                };
                // Transitive effect check
                let mut missing: Vec<String> = sig
                    .effects
                    .iter()
                    .filter(|e| !allowed_effects.contains(*e))
                    .cloned()
                    .collect();
                missing.sort();
                for eff in missing {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_EFFECT_VIOLATION",
                            "E_EFFECT_VIOLATION.transitive.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("context", context)
                        .with_arg("callee", callee)
                        .with_arg("effect", &eff)
                        .with_symbol(callee)
                        .with_expected_found(format!("uses [..., {eff}]"), eff.clone())
                        .with_hint_key("E_EFFECT_VIOLATION.transitive.hint"),
                    );
                }

                if args.len() != sig.params.len() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ARG_COUNT",
                            "E_ARG_COUNT.fn.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("callee", callee)
                        .with_arg("expected", sig.params.len().to_string())
                        .with_arg("found", args.len().to_string())
                        .with_symbol(callee),
                    );
                }
                for (arg, pty) in args.iter().zip(sig.params.iter()) {
                    if let Some(aty) = self.check_expr(
                        arg,
                        env,
                        allowed_effects,
                        state_fields,
                        event_fields,
                        context,
                    ) {
                        self.check_assignable(pty, &aty, arg, arg.span, callee);
                    }
                }
                Some(sig.ret_ty)
            }
            ExprKind::EffectCall {
                effect,
                method,
                args,
            } => {
                let Some(esig) = self.effects.get(effect).cloned() else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_EFFECT",
                            "E_UNKNOWN_EFFECT.call.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("effect", effect)
                        .with_symbol(effect),
                    );
                    return None;
                };
                if !allowed_effects.contains(effect) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_EFFECT_VIOLATION",
                            "E_EFFECT_VIOLATION.direct.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("context", context)
                        .with_arg("effect", effect)
                        .with_arg("method", method)
                        .with_symbol(format!("{effect}.{method}"))
                        .with_expected_found(format!("uses [..., {effect}]"), effect.clone())
                        .with_hint_key("E_EFFECT_VIOLATION.direct.hint"),
                    );
                }
                let Some((params, ret_ty)) = esig.methods.get(method).cloned() else {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_UNKNOWN_EFFECT_METHOD",
                            "E_UNKNOWN_EFFECT_METHOD.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("effect", effect)
                        .with_arg("method", method)
                        .with_symbol(format!("{effect}.{method}")),
                    );
                    return None;
                };
                if args.len() != params.len() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_ARG_COUNT",
                            "E_ARG_COUNT.effect.msg",
                            &self.file,
                            expr.span,
                        )
                        .with_arg("effect", effect)
                        .with_arg("method", method)
                        .with_arg("expected", params.len().to_string())
                        .with_arg("found", args.len().to_string())
                        .with_symbol(format!("{effect}.{method}")),
                    );
                }
                for (arg, pty) in args.iter().zip(params.iter()) {
                    if let Some(aty) = self.check_expr(
                        arg,
                        env,
                        allowed_effects,
                        state_fields,
                        event_fields,
                        context,
                    ) {
                        self.check_assignable(pty, &aty, arg, arg.span, method);
                    }
                }
                Some(ret_ty)
            }
            ExprKind::Unary { op, expr: inner } => {
                let ity = self.check_expr(
                    inner,
                    env,
                    allowed_effects,
                    state_fields,
                    event_fields,
                    context,
                )?;
                match op {
                    UnaryOp::Neg => match ity {
                        TypeRef::Int | TypeRef::Price | TypeRef::Qty => Some(ity),
                        _ => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.neg.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", ity.to_string())
                                .with_expected_found("Int | Price | Qty", ity.to_string()),
                            );
                            None
                        }
                    },
                    UnaryOp::Not => {
                        if ity == TypeRef::Bool {
                            Some(TypeRef::Bool)
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.not.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("ty", ity.to_string())
                                .with_expected_found("Bool", ity.to_string()),
                            );
                            None
                        }
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lty = self.check_expr(
                    left,
                    env,
                    allowed_effects,
                    state_fields,
                    event_fields,
                    context,
                )?;
                let rty = self.check_expr(
                    right,
                    env,
                    allowed_effects,
                    state_fields,
                    event_fields,
                    context,
                )?;
                match op {
                    BinaryOp::Add | BinaryOp::Sub => match (&lty, &rty) {
                        (TypeRef::Int, TypeRef::Int) => Some(TypeRef::Int),
                        (TypeRef::Price, TypeRef::Price) => Some(TypeRef::Price),
                        (TypeRef::Qty, TypeRef::Qty) => Some(TypeRef::Qty),
                        _ => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.add_sub.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("op", op.as_str())
                                .with_arg("lty", lty.to_string())
                                .with_arg("rty", rty.to_string())
                                .with_expected_found(lty.to_string(), rty.to_string())
                                .with_hint_key("E_TYPE_MISMATCH.add_sub.hint"),
                            );
                            None
                        }
                    },
                    BinaryOp::Mul => match (&lty, &rty) {
                        (TypeRef::Int, TypeRef::Int) => Some(TypeRef::Int),
                        (TypeRef::Price, TypeRef::Qty) | (TypeRef::Qty, TypeRef::Price) => {
                            Some(TypeRef::Price)
                        }
                        (TypeRef::Price, TypeRef::Bps { .. })
                        | (TypeRef::Bps { .. }, TypeRef::Price) => Some(TypeRef::Price),
                        (TypeRef::Price, TypeRef::Int) | (TypeRef::Int, TypeRef::Price) => {
                            Some(TypeRef::Price)
                        }
                        (TypeRef::Qty, TypeRef::Int) | (TypeRef::Int, TypeRef::Qty) => {
                            Some(TypeRef::Qty)
                        }
                        _ => {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.mul.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("lty", lty.to_string())
                                .with_arg("rty", rty.to_string()),
                            );
                            None
                        }
                    },
                    BinaryOp::Div => {
                        if Self::const_int(right) == Some(0) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_DIV_BY_ZERO",
                                    "E_DIV_BY_ZERO.msg",
                                    &self.file,
                                    right.span,
                                )
                                .with_hint_key("E_DIV_BY_ZERO.hint"),
                            );
                            return None;
                        }
                        match (&lty, &rty) {
                            (TypeRef::Int, TypeRef::Int) => Some(TypeRef::Int),
                            (TypeRef::Price, TypeRef::Int) => Some(TypeRef::Price),
                            (TypeRef::Qty, TypeRef::Int) => Some(TypeRef::Qty),
                            _ => {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_MISMATCH",
                                        "E_TYPE_MISMATCH.div.msg",
                                        &self.file,
                                        expr.span,
                                    )
                                    .with_arg("lty", lty.to_string())
                                    .with_arg("rty", rty.to_string()),
                                );
                                None
                            }
                        }
                    }
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge => {
                        let zero_cmp_ok = (matches!(lty, TypeRef::Price | TypeRef::Qty | TypeRef::Bps { .. })
                            && Self::const_int(right) == Some(0))
                            || (matches!(rty, TypeRef::Price | TypeRef::Qty | TypeRef::Bps { .. })
                                && Self::const_int(left) == Some(0));
                        let both_bps = matches!(lty, TypeRef::Bps { .. })
                            && matches!(rty, TypeRef::Bps { .. });
                        if lty == rty || zero_cmp_ok || both_bps {
                            Some(TypeRef::Bool)
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.cmp.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("lty", lty.to_string())
                                .with_arg("rty", rty.to_string())
                                .with_expected_found(lty.to_string(), rty.to_string()),
                            );
                            None
                        }
                    }
                    BinaryOp::And | BinaryOp::Or => {
                        if lty == TypeRef::Bool && rty == TypeRef::Bool {
                            Some(TypeRef::Bool)
                        } else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_TYPE_MISMATCH",
                                    "E_TYPE_MISMATCH.logic.msg",
                                    &self.file,
                                    expr.span,
                                )
                                .with_arg("op", op.as_str())
                                .with_arg("lty", lty.to_string())
                                .with_arg("rty", rty.to_string())
                                .with_expected_found("Bool", format!("{lty}, {rty}")),
                            );
                            None
                        }
                    }
                }
            }
        }
    }

    fn check_state_machine(&mut self, sm: &StateMachineDecl) {
        let mut states: HashMap<String, (&StateDecl, HashMap<String, TypeRef>)> = HashMap::new();
        let mut initial_states = Vec::new();
        for s in &sm.states {
            if s.is_initial {
                initial_states.push(s.name.clone());
            }
            if s.is_initial && s.is_terminal {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_INVALID_STATE_FLAGS",
                        "E_SM_INVALID_STATE_FLAGS.msg",
                        &self.file,
                        s.span,
                    )
                    .with_arg("state", &s.name),
                );
            }
            let mut flds = HashMap::new();
            for f in &s.fields {
                self.validate_type(&f.ty, f.span);
                if flds.insert(f.name.clone(), f.ty.clone()).is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_SM_DUP_FIELD",
                            "E_SM_DUP_FIELD.state.msg",
                            &self.file,
                            f.span,
                        )
                        .with_arg("state", &s.name)
                        .with_arg("field", &f.name),
                    );
                }
            }
            if states.insert(s.name.clone(), (s, flds)).is_some() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_DUP_STATE",
                        "E_SM_DUP_STATE.msg",
                        &self.file,
                        s.span,
                    )
                    .with_arg("sm", &sm.name)
                    .with_arg("state", &s.name),
                );
            }
        }
        if initial_states.len() != 1 {
            self.diags.push(
                Diagnostic::error_key(
                    "E_SM_INITIAL_STATE",
                    "E_SM_INITIAL_STATE.msg",
                    &self.file,
                    sm.span,
                )
                .with_arg("sm", &sm.name)
                .with_arg("count", initial_states.len().to_string())
                .with_symbol(&sm.name)
                .with_hint_key("E_SM_INITIAL_STATE.hint"),
            );
        }

        let mut events: HashMap<String, HashMap<String, TypeRef>> = HashMap::new();
        for ev in &sm.events {
            let mut flds = HashMap::new();
            for f in &ev.fields {
                self.validate_type(&f.ty, f.span);
                if flds.insert(f.name.clone(), f.ty.clone()).is_some() {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_SM_DUP_FIELD",
                            "E_SM_DUP_FIELD.event.msg",
                            &self.file,
                            f.span,
                        )
                        .with_arg("event", &ev.name)
                        .with_arg("field", &f.name),
                    );
                }
            }
            if events.insert(ev.name.clone(), flds).is_some() {
                self.diags.push(
                    Diagnostic::error_key(
                        "E_SM_DUP_EVENT",
                        "E_SM_DUP_EVENT.msg",
                        &self.file,
                        ev.span,
                    )
                    .with_arg("sm", &sm.name)
                    .with_arg("event", &ev.name),
                );
            }
        }

        let pure_effects = HashSet::new();
        let empty_env = HashMap::new();
        let mut handled: HashMap<(String, String), (bool, usize, bool)> = HashMap::new(); // (has_deny, guarded_count, has_unguarded)
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();

        for rule in &sm.rules {
            match rule {
                TransitionRule::On {
                    from_state,
                    event,
                    guard,
                    to_state,
                    field_inits,
                    span,
                } => {
                    let Some((from_decl, from_fields)) = states.get(from_state) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.from.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("state", from_state)
                            .with_symbol(from_state),
                        );
                        continue;
                    };
                    if from_decl.is_terminal {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_TERMINAL_TRANSITION",
                                "E_SM_TERMINAL_TRANSITION.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("state", from_state)
                            .with_symbol(from_state),
                        );
                    }
                    let Some(ev_fields) = events.get(event) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_EVENT",
                                "E_SM_UNKNOWN_EVENT.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("event", event)
                            .with_symbol(event),
                        );
                        continue;
                    };
                    let Some((_, to_fields)) = states.get(to_state) else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.to.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("state", to_state)
                            .with_symbol(to_state),
                        );
                        continue;
                    };

                    let key = (from_state.clone(), event.clone());
                    let entry = handled.entry(key).or_insert((false, 0, false));
                    // 同一 (状态, 事件) 禁止与 deny 冲突、禁止重复无守卫转移，也禁止混写无守卫与带 when 守卫转移。
                    let conflicts = entry.0
                        || (guard.is_none() && (entry.2 || entry.1 > 0))
                        || (guard.is_some() && entry.2);
                    if conflicts {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUPLICATE_TRANSITION",
                                "E_SM_DUPLICATE_TRANSITION.on.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("sm", &sm.name)
                            .with_arg("from", from_state)
                            .with_arg("event", event),
                        );
                    }
                    if guard.is_some() {
                        entry.1 += 1;
                    } else {
                        entry.2 = true;
                    }
                    adj.entry(from_state.clone())
                        .or_default()
                        .push(to_state.clone());

                    let ctx = format!("{}.{from_state}+{event}", sm.name);
                    if let Some(g) = guard {
                        if let Some(gty) = self.check_expr(
                            g,
                            &empty_env,
                            &pure_effects,
                            Some((from_state, from_fields)),
                            Some((event, ev_fields)),
                            &ctx,
                        ) {
                            if gty != TypeRef::Bool {
                                self.diags.push(
                                    Diagnostic::error_key(
                                        "E_TYPE_MISMATCH",
                                        "E_TYPE_MISMATCH.guard.msg",
                                        &self.file,
                                        g.span,
                                    )
                                    .with_expected_found("Bool", gty.to_string()),
                                );
                            }
                        }
                    }

                    let mut initialized = HashSet::new();
                    for (fname, fexpr, fspan) in field_inits {
                        if !initialized.insert(fname.clone()) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_DUP_FIELD",
                                    "E_SM_DUP_FIELD.init.msg",
                                    &self.file,
                                    *fspan,
                                )
                                .with_arg("state", to_state)
                                .with_arg("field", fname),
                            );
                            continue;
                        }
                        let Some(expected_ty) = to_fields.get(fname) else {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_EXTRA_FIELD",
                                    "E_SM_EXTRA_FIELD.msg",
                                    &self.file,
                                    *fspan,
                                )
                                .with_arg("state", to_state)
                                .with_arg("field", fname)
                                .with_symbol(format!("{to_state}.{fname}")),
                            );
                            continue;
                        };
                        if let Some(vty) = self.check_expr(
                            fexpr,
                            &empty_env,
                            &pure_effects,
                            Some((from_state, from_fields)),
                            Some((event, ev_fields)),
                            &ctx,
                        ) {
                            self.check_assignable(expected_ty, &vty, fexpr, *fspan, &ctx);
                        }
                    }
                    for req_field in to_fields.keys() {
                        if !initialized.contains(req_field) {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_MISSING_FIELD",
                                    "E_SM_MISSING_FIELD.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("from", from_state)
                                .with_arg("event", event)
                                .with_arg("to", to_state)
                                .with_arg("field", req_field)
                                .with_symbol(format!("{to_state}.{req_field}"))
                                .with_hint_key("E_SM_MISSING_FIELD.hint"),
                            );
                        }
                    }
                }
                TransitionRule::Deny {
                    from_state,
                    event,
                    span,
                } => {
                    if let Some((from_decl, _)) = states.get(from_state) {
                        if from_decl.is_terminal {
                            self.diags.push(
                                Diagnostic::error_key(
                                    "E_SM_TERMINAL_TRANSITION",
                                    "E_SM_TERMINAL_TRANSITION.deny.msg",
                                    &self.file,
                                    *span,
                                )
                                .with_arg("state", from_state),
                            );
                        }
                    } else {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_STATE",
                                "E_SM_UNKNOWN_STATE.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("state", from_state),
                        );
                        continue;
                    }
                    if !events.contains_key(event) {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_UNKNOWN_EVENT",
                                "E_SM_UNKNOWN_EVENT.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("event", event),
                        );
                        continue;
                    }
                    let key = (from_state.clone(), event.clone());
                    let entry = handled.entry(key).or_insert((false, 0, false));
                    if entry.0 || entry.1 > 0 || entry.2 {
                        self.diags.push(
                            Diagnostic::error_key(
                                "E_SM_DUPLICATE_TRANSITION",
                                "E_SM_DUPLICATE_TRANSITION.deny.msg",
                                &self.file,
                                *span,
                            )
                            .with_arg("from", from_state)
                            .with_arg("event", event),
                        );
                    }
                    entry.0 = true;
                }
            }
        }

        // Exhaustiveness check for all non-terminal states x all events
        for s in &sm.states {
            if s.is_terminal {
                continue;
            }
            for ev in &sm.events {
                if !handled.contains_key(&(s.name.clone(), ev.name.clone())) {
                    self.diags.push(
                        Diagnostic::error_key(
                            "E_SM_NON_EXHAUSTIVE",
                            "E_SM_NON_EXHAUSTIVE.msg",
                            &self.file,
                            s.span,
                        )
                        .with_arg("sm", &sm.name)
                        .with_arg("state", &s.name)
                        .with_arg("event", &ev.name)
                        .with_symbol(format!("{}.{}+{}", sm.name, s.name, ev.name))
                        .with_hint_key("E_SM_NON_EXHAUSTIVE.hint"),
                    );
                }
            }
        }

        // Reachability warning from initial state
        if initial_states.len() == 1 {
            let mut visited = HashSet::new();
            let mut q = VecDeque::new();
            visited.insert(initial_states[0].clone());
            q.push_back(initial_states[0].clone());
            while let Some(cur) = q.pop_front() {
                if let Some(nexts) = adj.get(&cur) {
                    for nxt in nexts {
                        if visited.insert(nxt.clone()) {
                            q.push_back(nxt.clone());
                        }
                    }
                }
            }
            for s in &sm.states {
                if !visited.contains(&s.name) {
                    self.diags.push(
                        Diagnostic::warning_key(
                            "W_SM_UNREACHABLE_STATE",
                            "W_SM_UNREACHABLE_STATE.msg",
                            &self.file,
                            s.span,
                        )
                        .with_arg("sm", &sm.name)
                        .with_arg("state", &s.name)
                        .with_arg("initial", &initial_states[0])
                        .with_symbol(&s.name),
                    );
                }
            }
        }
    }
}
