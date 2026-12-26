//! 简律 (Jian) 编译器布局构建器（`LayoutBuilder`）与公开接口摘要（`export_abi_hash`）。

use crate::ast::{Item, ModuleKind, Program, ReceiverKind, Visibility};
use crate::layout::{
    align_up_u32, compute_cold_schema_hash, compute_cold_table_hash, compute_fields_layout,
    format_canonical_type_name, hash_layout_structural, hash_refinement, hash_str,
    recompute_layout_metrics, BuiltMetadata, ColdSchemaEntry, ColdSchemaRole, LayoutId, LayoutKind,
    TypeLayout, VariantDesc,
};
use crate::pkg::ResolvedGraph;
use crate::project_check::ParsedModule;
use crate::sha256::{sha256_bytes, Sha256};
use crate::types::{sum_tag_bytes, EnumVariantDefKind, SmStateEntry, Ty, TypeInfo};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// 公开接口摘要用的函数导出签名描述。
#[derive(Clone, Debug)]
pub struct ExportedFnAbi {
    pub canonical_name: String,
    pub is_async: bool,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 公开接口摘要用的效应方法签名描述。
#[derive(Clone, Debug)]
pub struct ExportedEffectMethodAbi {
    pub name: String,
    pub is_async: bool,
    pub params: Vec<Ty>,
    pub ret: Ty,
}

/// 公开接口摘要用的公开效应描述。
#[derive(Clone, Debug)]
pub struct ExportedEffectAbi {
    pub canonical_name: String,
    pub methods: Vec<ExportedEffectMethodAbi>,
}

/// 公开接口摘要用的特征方法签名描述（V3）。
#[derive(Clone, Debug)]
pub struct ExportedTraitMethodAbi {
    pub name: String,
    pub receiver: ReceiverKind,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub reads: Vec<String>,
    pub effects: Vec<String>,
}

/// 公开接口摘要用的公开特征描述（V3）。
#[derive(Clone, Debug)]
pub struct ExportedTraitAbi {
    pub canonical_name: String,
    pub assoc_types: Vec<String>,
    pub methods: Vec<ExportedTraitMethodAbi>,
}

/// 公开接口摘要用的公开顶层常量描述（V3）。
#[derive(Clone, Debug)]
pub struct ExportedConstAbi {
    pub canonical_name: String,
    pub ty: Ty,
    pub value_bytes: Option<Vec<u8>>,
}

/// 公开接口摘要用的公开关联 `impl` 描述（V3）。
#[derive(Clone, Debug)]
pub struct ExportedImplAbi {
    pub trait_canonical_name: String,
    pub target_ty: Ty,
    pub is_derived: bool,
    pub assoc_types: Vec<(String, Ty)>,
    pub methods: Vec<ExportedTraitMethodAbi>,
}

/// Step 3B V3 公开接口扩展切片（`pub trait`、`pub const` 与关联公开 `impl`）。
#[derive(Clone, Debug, Default)]
pub struct ExportedAbiV3Extra {
    pub pub_traits: Vec<ExportedTraitAbi>,
    pub pub_consts: Vec<ExportedConstAbi>,
    pub pub_impls: Vec<ExportedImplAbi>,
}

fn receiver_kind_tag(r: ReceiverKind) -> u8 {
    match r {
        ReceiverKind::None => 0,
        ReceiverKind::RefSelf => 1,
        ReceiverKind::MutSelf => 2,
    }
}

fn hash_trait_method_abi(h: &mut Sha256, m: &ExportedTraitMethodAbi) {
    hash_str(h, &m.name);
    h.update(&[receiver_kind_tag(m.receiver)]);
    h.update(&(m.params.len() as u32).to_le_bytes());
    for p in &m.params {
        hash_ty_signature(h, p);
    }
    hash_ty_signature(h, &m.ret);
    h.update(&(m.reads.len() as u32).to_le_bytes());
    for r in &m.reads {
        hash_str(h, r);
    }
    h.update(&(m.effects.len() as u32).to_le_bytes());
    for e in &m.effects {
        hash_str(h, e);
    }
}

/// 依据规范排序的公开函数、公开效应、公开类型布局与 V3 扩展（`pub trait`/`pub const`/公开关联 `impl`）计算 `export_abi_hash`。
pub fn compute_export_abi_hash(
    pub_fns: &[ExportedFnAbi],
    pub_effects: &[ExportedEffectAbi],
    pub_type_layouts: &[(String, LayoutId)],
    layouts: &[TypeLayout],
    extra: &ExportedAbiV3Extra,
) -> Result<[u8; 32], String> {
    let mut h = Sha256::new();
    h.update(b"JIAN_EXPORT_ABI_V3\0");

    let mut fns_sorted: Vec<&ExportedFnAbi> = pub_fns.iter().collect();
    fns_sorted.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    h.update(&(fns_sorted.len() as u32).to_le_bytes());
    for f in fns_sorted {
        hash_str(&mut h, &f.canonical_name);
        h.update(&[u8::from(f.is_async)]);
        h.update(&(f.params.len() as u32).to_le_bytes());
        for p in &f.params {
            hash_ty_signature(&mut h, p);
        }
        hash_ty_signature(&mut h, &f.ret);
        h.update(&(f.reads.len() as u32).to_le_bytes());
        for r in &f.reads {
            hash_str(&mut h, r);
        }
        h.update(&(f.effects.len() as u32).to_le_bytes());
        for e in &f.effects {
            hash_str(&mut h, e);
        }
    }

    let mut effs_sorted: Vec<&ExportedEffectAbi> = pub_effects.iter().collect();
    effs_sorted.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    h.update(&(effs_sorted.len() as u32).to_le_bytes());
    for e in effs_sorted {
        hash_str(&mut h, &e.canonical_name);
        let mut ms: Vec<&ExportedEffectMethodAbi> = e.methods.iter().collect();
        ms.sort_by(|a, b| a.name.cmp(&b.name));
        h.update(&(ms.len() as u32).to_le_bytes());
        for m in ms {
            hash_str(&mut h, &m.name);
            h.update(&[u8::from(m.is_async)]);
            h.update(&(m.params.len() as u32).to_le_bytes());
            for p in &m.params {
                hash_ty_signature(&mut h, p);
            }
            hash_ty_signature(&mut h, &m.ret);
        }
    }

    let mut tys_sorted: Vec<(&str, LayoutId)> = pub_type_layouts
        .iter()
        .map(|(n, lid)| (n.as_str(), *lid))
        .collect();
    tys_sorted.sort_by(|a, b| a.0.cmp(b.0));
    h.update(&(tys_sorted.len() as u32).to_le_bytes());
    let mut visiting = HashSet::new();
    for (name, lid) in tys_sorted {
        hash_str(&mut h, name);
        hash_layout_structural(&mut h, layouts, lid, &mut visiting)?;
    }

    // V3 扩展 1：排序后的 `pub trait`
    let mut traits_sorted: Vec<&ExportedTraitAbi> = extra.pub_traits.iter().collect();
    traits_sorted.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    h.update(&(traits_sorted.len() as u32).to_le_bytes());
    for t in traits_sorted {
        hash_str(&mut h, &t.canonical_name);
        let mut assocs: Vec<&str> = t.assoc_types.iter().map(String::as_str).collect();
        assocs.sort();
        h.update(&(assocs.len() as u32).to_le_bytes());
        for a in assocs {
            hash_str(&mut h, a);
        }
        let mut ms: Vec<&ExportedTraitMethodAbi> = t.methods.iter().collect();
        ms.sort_by(|a, b| a.name.cmp(&b.name));
        h.update(&(ms.len() as u32).to_le_bytes());
        for m in ms {
            hash_trait_method_abi(&mut h, m);
        }
    }

    // V3 扩展 2：排序后的 `pub const`
    let mut consts_sorted: Vec<&ExportedConstAbi> = extra.pub_consts.iter().collect();
    consts_sorted.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
    h.update(&(consts_sorted.len() as u32).to_le_bytes());
    for c in consts_sorted {
        hash_str(&mut h, &c.canonical_name);
        hash_ty_signature(&mut h, &c.ty);
        match &c.value_bytes {
            Some(bytes) => {
                h.update(&[1u8]);
                h.update(&(bytes.len() as u32).to_le_bytes());
                h.update(bytes);
            }
            None => h.update(&[0u8]),
        }
    }

    // V3 扩展 3：排序后的公开关联 `impl`
    let mut impls_sorted: Vec<(String, String, &ExportedImplAbi)> = extra
        .pub_impls
        .iter()
        .map(|im| {
            (
                im.trait_canonical_name.clone(),
                im.target_ty.target_type_key(),
                im,
            )
        })
        .collect();
    impls_sorted.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    h.update(&(impls_sorted.len() as u32).to_le_bytes());
    for (_, _, im) in impls_sorted {
        hash_str(&mut h, &im.trait_canonical_name);
        hash_ty_signature(&mut h, &im.target_ty);
        h.update(&[u8::from(im.is_derived)]);
        let mut assocs: Vec<(&str, &Ty)> = im
            .assoc_types
            .iter()
            .map(|(k, t)| (k.as_str(), t))
            .collect();
        assocs.sort_by(|a, b| a.0.cmp(b.0));
        h.update(&(assocs.len() as u32).to_le_bytes());
        for (an, aty) in assocs {
            hash_str(&mut h, an);
            hash_ty_signature(&mut h, aty);
        }
        let mut ms: Vec<&ExportedTraitMethodAbi> = im.methods.iter().collect();
        ms.sort_by(|a, b| a.name.cmp(&b.name));
        h.update(&(ms.len() as u32).to_le_bytes());
        for m in ms {
            hash_trait_method_abi(&mut h, m);
        }
    }

    Ok(h.finalize())
}

fn hash_ty_signature(h: &mut Sha256, ty: &Ty) {
    match ty {
        Ty::Unit => h.update(&[0u8]),
        Ty::Bool => h.update(&[1u8]),
        Ty::Str => h.update(&[2u8]),
        Ty::Int { width, range } => {
            h.update(&[3u8]);
            hash_str(h, width.jian_name());
            hash_refinement(h, *range);
        }
        Ty::Fixed { name, scale, range } => {
            h.update(&[4u8, *scale]);
            hash_str(h, name);
            hash_refinement(h, *range);
        }
        Ty::Bps { min, max } => {
            h.update(&[5u8]);
            h.update(&min.to_le_bytes());
            h.update(&max.to_le_bytes());
        }
        Ty::Struct(k) => {
            h.update(&[6u8]);
            hash_str(h, k);
        }
        Ty::Enum(k) => {
            h.update(&[7u8]);
            hash_str(h, k);
        }
        Ty::StateBlock(k) => {
            h.update(&[8u8]);
            hash_str(h, k);
        }
        Ty::StateView(k) => {
            h.update(&[9u8]);
            hash_str(h, k);
        }
        Ty::StateMachine(k) => {
            h.update(&[10u8]);
            hash_str(h, k);
        }
        Ty::StateMachineEvent(k) => {
            h.update(&[11u8]);
            hash_str(h, k);
        }
        Ty::StateMachineError(k) => {
            h.update(&[12u8]);
            hash_str(h, k);
        }
        Ty::Option(inner) => {
            h.update(&[13u8]);
            hash_ty_signature(h, inner);
        }
        Ty::Result(ok, err) => {
            h.update(&[14u8]);
            hash_ty_signature(h, ok);
            hash_ty_signature(h, err);
        }
        Ty::Array(elem, cap) => {
            h.update(&[15u8]);
            h.update(&(*cap as u64).to_le_bytes());
            hash_ty_signature(h, elem);
        }
        Ty::Slice(elem) => {
            h.update(&[16u8]);
            hash_ty_signature(h, elem);
        }
        Ty::FixedStr(cap) => {
            h.update(&[17u8]);
            h.update(&(*cap as u64).to_le_bytes());
        }
        Ty::RingBuf(elem, cap) => {
            h.update(&[18u8]);
            h.update(&(*cap as u64).to_le_bytes());
            hash_ty_signature(h, elem);
        }
        Ty::TypeParam { name, .. } => {
            h.update(&[20u8]);
            hash_str(h, name);
        }
        Ty::AssocProj { param, assoc, .. } => {
            h.update(&[21u8]);
            hash_str(h, param);
            hash_str(h, assoc);
        }
        Ty::Iter(p) => {
            h.update(&[22u8]);
            hash_str(h, &p.canon_key());
        }
        Ty::HotStrBuf => h.update(&[23u8]),
        Ty::HotList(elem) => {
            h.update(&[24u8]);
            hash_ty_signature(h, elem);
        }
        Ty::HotMap(k, v) => {
            h.update(&[25u8]);
            hash_ty_signature(h, k);
            hash_ty_signature(h, v);
        }
        Ty::HotSet(elem) => {
            h.update(&[26u8]);
            hash_ty_signature(h, elem);
        }
        Ty::HotJson => h.update(&[27u8]),
        Ty::Never => h.update(&[19u8]),
    }
}

/// 将字段 `Ty` 的精化区间提取为 `FieldDesc.refinement`。
pub fn extract_field_refinement(ty: &Ty) -> Option<(i128, i128)> {
    match ty {
        Ty::Int { range, .. } | Ty::Fixed { range, .. } => *range,
        Ty::Bps { min, max } => Some((*min as i128, *max as i128)),
        _ => None,
    }
}

/// 确定性 `LayoutTable` 构建器（用于单文件或多包工程，严格按键排序去重）。
pub struct LayoutBuilder<'a> {
    info: &'a TypeInfo,
    /// 将 `TypeInfo` 内部键（单文件裸名或 `p{pid}_m{mid}::Name`）映射为顺序无关的规范身份名。
    canonical_names: HashMap<String, String>,
    /// 模块规范排序键（`(pkg_name, bucket, mod_path)`），杜绝遍历顺序依赖内部编号或文件系统路径。
    mod_sort_keys: HashMap<usize, (String, String, Vec<String>)>,
    pub layouts: Vec<TypeLayout>,
    cache: HashMap<String, LayoutId>,
}

impl<'a> LayoutBuilder<'a> {
    /// 单文件模式构建器（规范名即源码类型名）。
    pub fn for_single_file(info: &'a TypeInfo) -> Self {
        Self {
            info,
            canonical_names: HashMap::new(),
            mod_sort_keys: HashMap::new(),
            layouts: Vec::new(),
            cache: HashMap::new(),
        }
    }

    /// 多包工程模式构建器（构建与 `pkg_id`/`mod_id` 编号无关的规范名映射）。
    pub fn for_project(graph: &ResolvedGraph, modules: &[ParsedModule], info: &'a TypeInfo) -> Self {
        let mut canonical_names = HashMap::new();
        let mut mod_sort_keys = HashMap::new();
        for pm in modules {
            let pkg = &graph.packages[pm.pkg_id];
            let bucket_str = pkg.bucket.to_string();
            mod_sort_keys.insert(
                pm.mod_id,
                (pkg.name.clone(), bucket_str.clone(), pm.mod_path.clone()),
            );
            for item in &pm.program.items {
                let iname = item.name();
                let internal_key = format!("{}{iname}", pm.key_prefix);
                let canon =
                    format_canonical_type_name(&pkg.name, &bucket_str, &pm.mod_path, iname);
                canonical_names.insert(internal_key, canon);
            }
        }
        Self {
            info,
            canonical_names,
            mod_sort_keys,
            layouts: Vec::new(),
            cache: HashMap::new(),
        }
    }

    /// 获取内部键对应的顺序无关规范名。
    pub fn canonical_name_for(&self, internal_key: &str) -> String {
        self.canonical_names
            .get(internal_key)
            .cloned()
            .unwrap_or_else(|| internal_key.to_string())
    }

    /// 按去精化后的规范键驻留任意可落内存的 `Ty`（非 `Slice`/`StateView`），保证拓扑依赖先入表。
    pub fn intern_ty(&mut self, ty: &Ty) -> Result<LayoutId, String> {
        let base = ty.strip_refinement();
        let cache_key = self.ty_cache_key(&base);
        if let Some(&lid) = self.cache.get(&cache_key) {
            return Ok(lid);
        }

        let (canonical_name, kind) = match &base {
            Ty::Unit | Ty::Never => ("Unit".to_string(), LayoutKind::Unit),
            Ty::Bool => ("Bool".to_string(), LayoutKind::Bool),
            Ty::Str => ("Str".to_string(), LayoutKind::Str),
            Ty::Int { width, .. } => (width.jian_name().to_string(), LayoutKind::Int(*width)),
            Ty::Fixed { name, scale, .. } => {
                let cname = self.canonical_name_for(name);
                (
                    cname.clone(),
                    LayoutKind::Fixed {
                        unit_name: cname,
                        scale: *scale,
                    },
                )
            }
            Ty::Bps { .. } => ("Bps".to_string(), LayoutKind::Bps),
            Ty::FixedStr(cap) => (
                format!("FixedStr<{cap}>"),
                LayoutKind::FixedStr { cap: *cap as u32 },
            ),
            Ty::Array(elem, cap) => {
                let elem_lid = self.intern_ty(elem)?;
                let el = &self.layouts[elem_lid as usize];
                let stride = align_up_u32(el.size, el.align.max(1))
                    .ok_or_else(|| "Array stride overflow".to_string())?;
                let cname = format!("Array<{}, {cap}>", el.canonical_name);
                (
                    cname,
                    LayoutKind::Array {
                        elem_layout: elem_lid,
                        cap: *cap as u32,
                        stride,
                    },
                )
            }
            Ty::RingBuf(elem, cap) => {
                let elem_lid = self.intern_ty(elem)?;
                let el = &self.layouts[elem_lid as usize];
                let stride = align_up_u32(el.size, el.align.max(1))
                    .ok_or_else(|| "RingBuf stride overflow".to_string())?;
                let slots_off = align_up_u32(16, el.align.max(1))
                    .ok_or_else(|| "RingBuf slots_off overflow".to_string())?;
                let cname = format!("RingBuf<{}, {cap}>", el.canonical_name);
                (
                    cname,
                    LayoutKind::RingBuf {
                        elem_layout: elem_lid,
                        cap: *cap as u32,
                        stride,
                        slots_off,
                    },
                )
            }
            Ty::Option(inner) => {
                let some_lid = self.intern_ty(inner)?;
                let sl = &self.layouts[some_lid as usize];
                let payload_off = align_up_u32(1, sl.align.max(1))
                    .ok_or_else(|| "Option payload_off overflow".to_string())?;
                let cname = format!("Option<{}>", sl.canonical_name);
                (
                    cname,
                    LayoutKind::Option {
                        payload_off,
                        some_layout: some_lid,
                    },
                )
            }
            Ty::Result(ok, err) => {
                let ok_lid = self.intern_ty(ok)?;
                let err_lid = self.intern_ty(err)?;
                let oal = self.layouts[ok_lid as usize].align.max(1);
                let eal = self.layouts[err_lid as usize].align.max(1);
                let align = oal.max(eal);
                let payload_off =
                    align_up_u32(1, align).ok_or_else(|| "Result payload_off overflow".to_string())?;
                let cname = format!(
                    "Result<{}, {}>",
                    self.layouts[ok_lid as usize].canonical_name,
                    self.layouts[err_lid as usize].canonical_name
                );
                (
                    cname,
                    LayoutKind::Result {
                        payload_off,
                        ok_layout: ok_lid,
                        err_layout: err_lid,
                    },
                )
            }
            Ty::Struct(key) => {
                let sd = self
                    .info
                    .structs
                    .get(key)
                    .ok_or_else(|| format!("unknown Struct '{key}'"))?;
                let mut raw_fields = Vec::with_capacity(sd.fields.len());
                for (fname, fty) in &sd.fields {
                    let flid = self.intern_ty(fty)?;
                    raw_fields.push((fname.clone(), flid, extract_field_refinement(fty)));
                }
                let (fields, _, _, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                (self.canonical_name_for(key), LayoutKind::Struct { fields })
            }
            Ty::StateBlock(key) => {
                let sb = self
                    .info
                    .state_blocks
                    .get(key)
                    .ok_or_else(|| format!("unknown StateBlock '{key}'"))?;
                let mut raw_fields = Vec::with_capacity(sb.fields.len());
                for (fname, fty) in &sb.fields {
                    let flid = self.intern_ty(fty)?;
                    raw_fields.push((fname.clone(), flid, extract_field_refinement(fty)));
                }
                let (fields, _, _, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::StateBlock { fields },
                )
            }
            Ty::Enum(key) => {
                let ed = self
                    .info
                    .enums
                    .get(key)
                    .ok_or_else(|| format!("unknown Enum '{key}'"))?;
                let mut variants = Vec::with_capacity(ed.variants.len());
                let mut max_align: u32 = (sum_tag_bytes(ed.variants.len()) as u32).max(1);
                for v in &ed.variants {
                    let mut raw_fields = Vec::new();
                    match &v.kind {
                        EnumVariantDefKind::Unit => {}
                        EnumVariantDefKind::Tuple(ts) => {
                            for (idx, t) in ts.iter().enumerate() {
                                let flid = self.intern_ty(t)?;
                                raw_fields.push((
                                    idx.to_string(),
                                    flid,
                                    extract_field_refinement(t),
                                ));
                            }
                        }
                        EnumVariantDefKind::Struct(fs) => {
                            for (fnm, t) in fs {
                                let flid = self.intern_ty(t)?;
                                raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                            }
                        }
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: v.name.clone(),
                        is_initial: false,
                        is_terminal: false,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "Enum payload_off overflow".to_string())?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::Enum {
                        tag_bytes,
                        payload_off,
                        variants,
                    },
                )
            }
            Ty::StateMachine(key) => {
                let sm = self
                    .info
                    .state_machines
                    .get(key)
                    .ok_or_else(|| format!("unknown StateMachine '{key}'"))?;
                // 硬规则（R2-m01）：唯一初态固定排于 variants[0]，其余状态按声明序紧随
                let mut ordered_states: Vec<&SmStateEntry> = Vec::with_capacity(sm.states.len());
                if let Some(init_st) = sm.states.iter().find(|(n, _, _)| n == &sm.initial_state) {
                    ordered_states.push(init_st);
                }
                for st in &sm.states {
                    if st.0 != sm.initial_state {
                        ordered_states.push(st);
                    }
                }
                let mut variants = Vec::with_capacity(ordered_states.len());
                let mut max_align: u32 = (sum_tag_bytes(ordered_states.len()) as u32).max(1);
                for (sname, fs, is_term) in ordered_states {
                    let mut raw_fields = Vec::with_capacity(fs.len());
                    for (fnm, t) in fs {
                        let flid = self.intern_ty(t)?;
                        raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: sname.clone(),
                        is_initial: sname == &sm.initial_state,
                        is_terminal: *is_term,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "StateMachine payload_off overflow".to_string())?;
                (
                    self.canonical_name_for(key),
                    LayoutKind::StateMachine {
                        tag_bytes,
                        payload_off,
                        variants,
                        step_fn_id: u32::MAX, // 由 MIR 阶段回填合成的 `__sm_step` 函数 ID
                    },
                )
            }
            Ty::StateMachineEvent(key) => {
                let sm = self
                    .info
                    .state_machines
                    .get(key)
                    .ok_or_else(|| format!("unknown StateMachine '{key}'"))?;
                let mut variants = Vec::with_capacity(sm.events.len());
                let mut max_align: u32 = (sum_tag_bytes(sm.events.len()) as u32).max(1);
                for (ename, fs) in &sm.events {
                    let mut raw_fields = Vec::with_capacity(fs.len());
                    for (fnm, t) in fs {
                        let flid = self.intern_ty(t)?;
                        raw_fields.push((fnm.clone(), flid, extract_field_refinement(t)));
                    }
                    let (fields, _, valign, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                    max_align = max_align.max(valign);
                    variants.push(VariantDesc {
                        name: ename.clone(),
                        is_initial: false,
                        is_terminal: false,
                        fields,
                    });
                }
                let tag_bytes = sum_tag_bytes(variants.len()) as u8;
                let payload_off = align_up_u32(tag_bytes as u32, max_align)
                    .ok_or_else(|| "StateMachineEvent payload_off overflow".to_string())?;
                (
                    format!("{}::Event", self.canonical_name_for(key)),
                    LayoutKind::StateMachineEvent {
                        tag_bytes,
                        payload_off,
                        variants,
                    },
                )
            }
            Ty::StateMachineError(key) => {
                let str_lid = self.intern_ty(&Ty::Str)?;
                (
                    format!("{}::Error", self.canonical_name_for(key)),
                    LayoutKind::StateMachineError {
                        str_layout: str_lid,
                    },
                )
            }
            Ty::Iter(p) => {
                if p.is_borrowed() {
                    return Err(format!(
                        "borrowed iterator view '{}' cannot be placed in LayoutTable",
                        p.canon_key()
                    ));
                }
                if let crate::types::IterPipeKind::UserOwned { ty, .. } = p.as_ref() {
                    return self.intern_ty(ty);
                }
                let fields_ty = p
                    .owned_struct_fields()
                    .ok_or_else(|| format!("invalid owned iterator '{}'", p.canon_key()))?;
                let mut raw_fields = Vec::with_capacity(fields_ty.len());
                for (fname, fty) in &fields_ty {
                    let flid = self.intern_ty(fty)?;
                    raw_fields.push((fname.clone(), flid, extract_field_refinement(fty)));
                }
                let (fields, _, _, _) = compute_fields_layout(&raw_fields, &self.layouts)?;
                (p.canon_key(), LayoutKind::Struct { fields })
            }
            Ty::HotStrBuf => ("std::hot::StrBuf".to_string(), LayoutKind::HotStrBuf),
            Ty::HotList(elem) => {
                let elid = self.intern_ty(elem)?;
                (
                    format!(
                        "std::hot::List<{}>",
                        self.layouts[elid as usize].canonical_name
                    ),
                    LayoutKind::HotList { elem_layout: elid },
                )
            }
            Ty::HotMap(k, v) => {
                let klid = self.intern_ty(k)?;
                let vlid = self.intern_ty(v)?;
                (
                    format!(
                        "std::hot::Map<{}, {}>",
                        self.layouts[klid as usize].canonical_name,
                        self.layouts[vlid as usize].canonical_name
                    ),
                    LayoutKind::HotMap {
                        key_layout: klid,
                        val_layout: vlid,
                    },
                )
            }
            Ty::HotSet(elem) => {
                let elid = self.intern_ty(elem)?;
                (
                    format!(
                        "std::hot::Set<{}>",
                        self.layouts[elid as usize].canonical_name
                    ),
                    LayoutKind::HotSet { elem_layout: elid },
                )
            }
            Ty::HotJson => ("std::hot::Json".to_string(), LayoutKind::HotJson),
            Ty::TypeParam { name, .. } => {
                return Err(format!(
                    "unmonomorphized type parameter '{name}' cannot be placed in LayoutTable"
                ));
            }
            Ty::AssocProj { param, assoc, .. } => {
                return Err(format!(
                    "unmonomorphized associated projection '{param}::{assoc}' cannot be placed in LayoutTable"
                ));
            }
            Ty::Slice(_) | Ty::StateView(_) => {
                return Err(format!("view type '{base}' cannot be placed in LayoutTable"));
            }
        };

        let (size, align, flags) = recompute_layout_metrics(&kind, &self.layouts)?;
        let lid = self.layouts.len() as LayoutId;
        self.layouts.push(TypeLayout {
            canonical_name,
            kind,
            size,
            align,
            flags,
        });
        self.cache.insert(cache_key, lid);
        Ok(lid)
    }

    /// 预注册单文件程序中的所有冷态块并构建 `ColdSchemaTable` 与 `export_abi_hash`。
    pub fn build_single_file_metadata(&mut self, prog: &Program) -> Result<BuiltMetadata, String> {
        // 先确定性排序所有用户声明的类型与冷态块
        let mut defined_states = BTreeSet::new();
        let mut required_states = BTreeSet::new();
        let mut pub_fns = Vec::new();
        let mut pub_effects = Vec::new();
        let mut pub_types = Vec::new();
        let mut extra = ExportedAbiV3Extra::default();

        for item in &prog.items {
            match item {
                Item::StateBlock(sb) => {
                    defined_states.insert(sb.name.clone());
                    let lid = self.intern_ty(&Ty::StateBlock(sb.name.clone()))?;
                    if sb.vis == Visibility::Pub {
                        pub_types.push((sb.name.clone(), lid));
                    }
                }
                Item::Struct(s) => {
                    let lid = self.intern_ty(&Ty::Struct(s.name.clone()))?;
                    if s.vis == Visibility::Pub {
                        pub_types.push((s.name.clone(), lid));
                    }
                }
                Item::Enum(e) => {
                    let lid = self.intern_ty(&Ty::Enum(e.name.clone()))?;
                    if e.vis == Visibility::Pub {
                        pub_types.push((e.name.clone(), lid));
                    }
                }
                Item::StateMachine(sm) => {
                    let lid = self.intern_ty(&Ty::StateMachine(sm.name.clone()))?;
                    let _ = self.intern_ty(&Ty::StateMachineEvent(sm.name.clone()))?;
                    let _ = self.intern_ty(&Ty::StateMachineError(sm.name.clone()))?;
                    if sm.vis == Visibility::Pub {
                        pub_types.push((sm.name.clone(), lid));
                    }
                }
                Item::Unit(u) => {
                    let scale = self.info.units.get(&u.name).map_or(8, |ud| ud.scale);
                    let lid = self.intern_ty(&Ty::Fixed {
                        name: u.name.clone(),
                        scale,
                        range: None,
                    })?;
                    if u.vis == Visibility::Pub {
                        pub_types.push((u.name.clone(), lid));
                    }
                }
                Item::Fn(f) => {
                    if let Some((params, ret, effs)) = self.info.fn_sigs.get(&f.name) {
                        let reads = self.info.fn_reads.get(&f.name).cloned().unwrap_or_default();
                        if prog.module_kind == ModuleKind::Hotfix {
                            for r in &reads {
                                required_states.insert(r.clone());
                            }
                        }
                        if f.vis == Visibility::Pub {
                            pub_fns.push(ExportedFnAbi {
                                canonical_name: f.name.clone(),
                                is_async: f.is_async,
                                params: params.clone(),
                                ret: ret.clone(),
                                reads,
                                effects: effs.clone(),
                            });
                        }
                    }
                }
                Item::Effect(e) => {
                    if e.vis == Visibility::Pub {
                        if let Some(methods) = self.info.effect_sigs.get(&e.name) {
                            let mut ms = Vec::with_capacity(methods.len());
                            for (mname, (ptys, rty)) in methods {
                                ms.push(ExportedEffectMethodAbi {
                                    name: mname.clone(),
                                    is_async: self
                                        .info
                                        .effect_async_methods
                                        .contains(&(e.name.clone(), mname.clone())),
                                    params: ptys.clone(),
                                    ret: rty.clone(),
                                });
                            }
                            pub_effects.push(ExportedEffectAbi {
                                canonical_name: e.name.clone(),
                                methods: ms,
                            });
                        }
                    }
                }
                Item::Trait(t) => {
                    if t.vis == Visibility::Pub {
                        if let Some(td) = self.info.traits.get(&t.name) {
                            let ms = td
                                .methods
                                .values()
                                .map(|m| ExportedTraitMethodAbi {
                                    name: m.name.clone(),
                                    receiver: m.receiver,
                                    params: m.params.clone(),
                                    ret: m.ret_ty.clone(),
                                    reads: m.reads.clone(),
                                    effects: m.effects.clone(),
                                })
                                .collect();
                            extra.pub_traits.push(ExportedTraitAbi {
                                canonical_name: t.name.clone(),
                                assoc_types: td.assoc_types.clone(),
                                methods: ms,
                            });
                        }
                    }
                }
                Item::Const(c) => {
                    if c.vis == Visibility::Pub {
                        let (cty, vbytes) = self
                            .info
                            .const_defs
                            .get(&c.name)
                            .map(|cd| {
                                let vb = cd.evaluated.as_ref().map(|v| {
                                    let mut b = Vec::new();
                                    crate::types::encode_host_val_canonical(v, &mut b);
                                    b
                                });
                                (cd.ty.clone(), vb)
                            })
                            .unwrap_or((Ty::Unit, None));
                        extra.pub_consts.push(ExportedConstAbi {
                            canonical_name: c.name.clone(),
                            ty: cty,
                            value_bytes: vbytes,
                        });
                    }
                }
                Item::Impl(_) => {}
            }
        }

        // 收集关联公开类型或公开/内置特征的 `impl`（覆盖 `@derive` 与手写 `impl`）
        let pub_type_names: HashSet<&str> = pub_types.iter().map(|(n, _)| n.as_str()).collect();
        let pub_trait_names: HashSet<&str> = extra
            .pub_traits
            .iter()
            .map(|t| t.canonical_name.as_str())
            .collect();
        for im in self.info.impls.values() {
            let trait_pub = self
                .info
                .traits
                .get(&im.trait_key)
                .is_some_and(|td| td.is_builtin || pub_trait_names.contains(im.trait_key.as_str()));
            let target_pub = match &im.target_ty {
                Ty::Struct(k) | Ty::StateBlock(k) | Ty::Enum(k) | Ty::StateMachine(k) => {
                    pub_type_names.contains(k.as_str())
                }
                _ => true,
            };
            if trait_pub || target_pub {
                extra.pub_impls.push(ExportedImplAbi {
                    trait_canonical_name: im.trait_key.clone(),
                    target_ty: im.target_ty.clone(),
                    is_derived: im.is_derived,
                    assoc_types: im
                        .assoc_types
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect(),
                    methods: im
                        .methods
                        .values()
                        .map(|m| ExportedTraitMethodAbi {
                            name: m.name.clone(),
                            receiver: m.receiver,
                            params: m.params.clone(),
                            ret: m.ret_ty.clone(),
                            reads: m.reads.clone(),
                            effects: m.effects.clone(),
                        })
                        .collect(),
                });
            }
        }

        let cold_entries = self.build_cold_entries(
            &defined_states,
            &required_states,
            ColdSchemaRole::DefinedColdState,
        )?;
        let cold_hash = compute_cold_table_hash(&cold_entries);
        let export_hash = compute_export_abi_hash(
            &pub_fns,
            &pub_effects,
            &pub_types,
            &self.layouts,
            &extra,
        )?;
        Ok((cold_entries, cold_hash, export_hash))
    }

    /// 预注册多包工程全部声明并构建确定性 `ColdSchemaTable` 与 `export_abi_hash`。
    ///
    /// 若 `hotfix_only_pkg_id` 为 `Some(pid)`，则仅以 `pid` 为热更包视角生成 `RequiredByHotfix` 冷态引用表。
    pub fn build_project_metadata(
        &mut self,
        modules: &[ParsedModule],
        hotfix_only_pkg_id: Option<usize>,
    ) -> Result<BuiltMetadata, String> {
        let mut defined_states = BTreeSet::new();
        let mut required_states = BTreeSet::new();
        let mut pub_fns = Vec::new();
        let mut pub_effects = Vec::new();
        let mut pub_types = Vec::new();
        let mut extra = ExportedAbiV3Extra::default();
        let mut scoped_mod_ids = HashSet::new();
        let mut pub_type_keys = HashSet::new();
        let mut pub_trait_keys = HashSet::new();

        // 按规范 `(pkg_name, bucket, mod_path)` 排序遍历模块保证与加载顺序及路径无关
        let mut mod_order: Vec<&ParsedModule> = modules.iter().collect();
        mod_order.sort_by(|a, b| {
            let ka = self.mod_sort_keys.get(&a.mod_id);
            let kb = self.mod_sort_keys.get(&b.mod_id);
            ka.cmp(&kb)
        });

        for pm in mod_order {
            let in_hotfix_pack_scope = hotfix_only_pkg_id.is_none_or(|pid| pm.pkg_id == pid);
            if in_hotfix_pack_scope {
                scoped_mod_ids.insert(pm.mod_id);
            }
            for item in &pm.program.items {
                let key = format!("{}{}", pm.key_prefix, item.name());
                let cname = self.canonical_name_for(&key);
                match item {
                    Item::StateBlock(sb) => {
                        if hotfix_only_pkg_id.is_none() || pm.pkg_id == hotfix_only_pkg_id.unwrap()
                        {
                            defined_states.insert(key.clone());
                            let lid = self.intern_ty(&Ty::StateBlock(key.clone()))?;
                            if sb.vis == Visibility::Pub && in_hotfix_pack_scope {
                                pub_types.push((cname, lid));
                                pub_type_keys.insert(key);
                            }
                        }
                    }
                    Item::Struct(s) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::Struct(key.clone()))?;
                        if s.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                            pub_type_keys.insert(key);
                        }
                    }
                    Item::Enum(e) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::Enum(key.clone()))?;
                        if e.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                            pub_type_keys.insert(key);
                        }
                    }
                    Item::StateMachine(sm) if in_hotfix_pack_scope => {
                        let lid = self.intern_ty(&Ty::StateMachine(key.clone()))?;
                        let _ = self.intern_ty(&Ty::StateMachineEvent(key.clone()))?;
                        let _ = self.intern_ty(&Ty::StateMachineError(key.clone()))?;
                        if sm.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                            pub_type_keys.insert(key);
                        }
                    }
                    Item::Unit(u) if in_hotfix_pack_scope => {
                        let scale = self.info.units.get(&key).map_or(8, |ud| ud.scale);
                        let lid = self.intern_ty(&Ty::Fixed {
                            name: key.clone(),
                            scale,
                            range: None,
                        })?;
                        if u.vis == Visibility::Pub {
                            pub_types.push((cname, lid));
                        }
                    }
                    Item::Fn(f) if in_hotfix_pack_scope => {
                        if let Some((params, ret, effs)) = self.info.fn_sigs.get(&key) {
                            let reads = self.info.fn_reads.get(&key).cloned().unwrap_or_default();
                            if pm.effective_kind == ModuleKind::Hotfix {
                                for r in &reads {
                                    required_states.insert(r.clone());
                                }
                            }
                            if f.vis == Visibility::Pub {
                                let canon_reads = reads
                                    .iter()
                                    .map(|r| self.canonical_name_for(r))
                                    .collect();
                                let canon_effs = effs
                                    .iter()
                                    .map(|e| self.canonical_name_for(e))
                                    .collect();
                                let canon_params =
                                    params.iter().map(|t| self.canonicalize_ty(t)).collect();
                                let canon_ret = self.canonicalize_ty(ret);
                                pub_fns.push(ExportedFnAbi {
                                    canonical_name: cname,
                                    is_async: f.is_async,
                                    params: canon_params,
                                    ret: canon_ret,
                                    reads: canon_reads,
                                    effects: canon_effs,
                                });
                            }
                        }
                    }
                    Item::Effect(e) if in_hotfix_pack_scope && e.vis == Visibility::Pub => {
                        if let Some(methods) = self.info.effect_sigs.get(&key) {
                            let mut ms = Vec::with_capacity(methods.len());
                            for (mname, (ptys, rty)) in methods {
                                ms.push(ExportedEffectMethodAbi {
                                    name: mname.clone(),
                                    is_async: self
                                        .info
                                        .effect_async_methods
                                        .contains(&(key.clone(), mname.clone())),
                                    params: ptys
                                        .iter()
                                        .map(|t| self.canonicalize_ty(t))
                                        .collect(),
                                    ret: self.canonicalize_ty(rty),
                                });
                            }
                            pub_effects.push(ExportedEffectAbi {
                                canonical_name: cname,
                                methods: ms,
                            });
                        }
                    }
                    Item::Trait(t) if in_hotfix_pack_scope && t.vis == Visibility::Pub => {
                        if let Some(td) = self.info.traits.get(&key) {
                            pub_trait_keys.insert(key.clone());
                            let ms = td
                                .methods
                                .values()
                                .map(|m| ExportedTraitMethodAbi {
                                    name: m.name.clone(),
                                    receiver: m.receiver,
                                    params: m.params.iter().map(|t| self.canonicalize_ty(t)).collect(),
                                    ret: self.canonicalize_ty(&m.ret_ty),
                                    reads: m.reads.iter().map(|r| self.canonical_name_for(r)).collect(),
                                    effects: m
                                        .effects
                                        .iter()
                                        .map(|e| self.canonical_name_for(e))
                                        .collect(),
                                })
                                .collect();
                            extra.pub_traits.push(ExportedTraitAbi {
                                canonical_name: cname,
                                assoc_types: td.assoc_types.clone(),
                                methods: ms,
                            });
                        }
                    }
                    Item::Const(c) if in_hotfix_pack_scope && c.vis == Visibility::Pub => {
                        let (cty, vbytes) = self
                            .info
                            .const_defs
                            .get(&key)
                            .map(|cd| {
                                let vb = cd.evaluated.as_ref().map(|v| {
                                    let mut b = Vec::new();
                                    crate::types::encode_host_val_canonical(v, &mut b);
                                    b
                                });
                                (self.canonicalize_ty(&cd.ty), vb)
                            })
                            .unwrap_or((Ty::Unit, None));
                        extra.pub_consts.push(ExportedConstAbi {
                            canonical_name: cname,
                            ty: cty,
                            value_bytes: vbytes,
                        });
                    }
                    _ => {}
                }
            }
        }

        for im in self.info.impls.values() {
            if !scoped_mod_ids.contains(&im.mod_id) {
                continue;
            }
            let trait_pub = self
                .info
                .traits
                .get(&im.trait_key)
                .is_some_and(|td| td.is_builtin || pub_trait_keys.contains(&im.trait_key));
            let target_pub = match &im.target_ty {
                Ty::Struct(k) | Ty::StateBlock(k) | Ty::Enum(k) | Ty::StateMachine(k) => {
                    pub_type_keys.contains(k)
                }
                _ => true,
            };
            if trait_pub || target_pub {
                extra.pub_impls.push(ExportedImplAbi {
                    trait_canonical_name: self.canonical_name_for(&im.trait_key),
                    target_ty: self.canonicalize_ty(&im.target_ty),
                    is_derived: im.is_derived,
                    assoc_types: im
                        .assoc_types
                        .iter()
                        .map(|(k, v)| (k.clone(), self.canonicalize_ty(v)))
                        .collect(),
                    methods: im
                        .methods
                        .values()
                        .map(|m| ExportedTraitMethodAbi {
                            name: m.name.clone(),
                            receiver: m.receiver,
                            params: m.params.iter().map(|t| self.canonicalize_ty(t)).collect(),
                            ret: self.canonicalize_ty(&m.ret_ty),
                            reads: m.reads.iter().map(|r| self.canonical_name_for(r)).collect(),
                            effects: m
                                .effects
                                .iter()
                                .map(|e| self.canonical_name_for(e))
                                .collect(),
                        })
                        .collect(),
                });
            }
        }

        if let Some(pid) = hotfix_only_pkg_id {
            // 跨包调用图静态 BFS 传递收集热更包实际牵引到的全部冷态块（含跨包 Normal/MonoFn/ImplMethod 助函数 `reads`）
            let closure = crate::mir::compute_hotfix_reachable_closure(modules, self.info, pid);
            if !closure.errors.is_empty() {
                return Err(closure.errors.join("; "));
            }
            for rk in closure.required_states {
                required_states.insert(rk);
            }
        }

        let fallback_role = if hotfix_only_pkg_id.is_some() {
            ColdSchemaRole::RequiredByHotfix
        } else {
            ColdSchemaRole::DefinedColdState
        };
        let cold_entries =
            self.build_cold_entries(&defined_states, &required_states, fallback_role)?;
        let cold_hash = compute_cold_table_hash(&cold_entries);
        let export_hash = compute_export_abi_hash(
            &pub_fns,
            &pub_effects,
            &pub_types,
            &self.layouts,
            &extra,
        )?;
        Ok((cold_entries, cold_hash, export_hash))
    }

    fn build_cold_entries(
        &mut self,
        defined_states: &BTreeSet<String>,
        required_states: &BTreeSet<String>,
        fallback_role: ColdSchemaRole,
    ) -> Result<Vec<ColdSchemaEntry>, String> {
        let mut by_key: BTreeMap<(String, ColdSchemaRole), ColdSchemaEntry> = BTreeMap::new();
        for skey in defined_states {
            let lid = self.intern_ty(&Ty::StateBlock(skey.clone()))?;
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), ColdSchemaRole::DefinedColdState),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: ColdSchemaRole::DefinedColdState,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        for skey in required_states {
            let lid = self.intern_ty(&Ty::StateBlock(skey.clone()))?;
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), ColdSchemaRole::RequiredByHotfix),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: ColdSchemaRole::RequiredByHotfix,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        // 补齐任何因嵌套而被驻留但尚未直接列入的 StateBlock 布局，确保满足 P2 全覆盖不变量
        let mut extra_state_lids = Vec::new();
        for (idx, l) in self.layouts.iter().enumerate() {
            if matches!(l.kind, LayoutKind::StateBlock { .. }) {
                let has_any = by_key.keys().any(|(cn, _)| cn == &l.canonical_name);
                if !has_any {
                    extra_state_lids.push(idx as LayoutId);
                }
            }
        }
        for lid in extra_state_lids {
            let hash = compute_cold_schema_hash(&self.layouts, lid)?;
            let l = &self.layouts[lid as usize];
            by_key.insert(
                (l.canonical_name.clone(), fallback_role),
                ColdSchemaEntry {
                    canonical_name: l.canonical_name.clone(),
                    role: fallback_role,
                    layout_id: lid,
                    size: l.size,
                    align: l.align,
                    schema_hash: hash,
                },
            );
        }
        Ok(by_key.into_values().collect())
    }

    fn canonicalize_ty(&self, ty: &Ty) -> Ty {
        match ty {
            Ty::Fixed { name, scale, range } => Ty::Fixed {
                name: self.canonical_name_for(name),
                scale: *scale,
                range: *range,
            },
            Ty::Struct(k) => Ty::Struct(self.canonical_name_for(k)),
            Ty::Enum(k) => Ty::Enum(self.canonical_name_for(k)),
            Ty::StateBlock(k) => Ty::StateBlock(self.canonical_name_for(k)),
            Ty::StateView(k) => Ty::StateView(self.canonical_name_for(k)),
            Ty::StateMachine(k) => Ty::StateMachine(self.canonical_name_for(k)),
            Ty::StateMachineEvent(k) => Ty::StateMachineEvent(self.canonical_name_for(k)),
            Ty::StateMachineError(k) => Ty::StateMachineError(self.canonical_name_for(k)),
            Ty::Option(i) => Ty::Option(Box::new(self.canonicalize_ty(i))),
            Ty::Result(o, e) => {
                Ty::Result(Box::new(self.canonicalize_ty(o)), Box::new(self.canonicalize_ty(e)))
            }
            Ty::Array(e, n) => Ty::Array(Box::new(self.canonicalize_ty(e)), *n),
            Ty::Slice(e) => Ty::Slice(Box::new(self.canonicalize_ty(e))),
            Ty::RingBuf(e, n) => Ty::RingBuf(Box::new(self.canonicalize_ty(e)), *n),
            Ty::HotList(e) => Ty::HotList(Box::new(self.canonicalize_ty(e))),
            Ty::HotMap(k, v) => Ty::HotMap(
                Box::new(self.canonicalize_ty(k)),
                Box::new(self.canonicalize_ty(v)),
            ),
            Ty::HotSet(e) => Ty::HotSet(Box::new(self.canonicalize_ty(e))),
            other => other.clone(),
        }
    }

    fn ty_cache_key(&self, ty: &Ty) -> String {
        match ty {
            Ty::Unit | Ty::Never => "Unit".to_string(),
            Ty::Bool => "Bool".to_string(),
            Ty::Str => "Str".to_string(),
            Ty::Int { width, .. } => format!("Int:{}", width.jian_name()),
            Ty::Fixed { name, scale, .. } => {
                format!("Fixed:{}:{scale}", self.canonical_name_for(name))
            }
            Ty::Bps { .. } => "Bps".to_string(),
            Ty::Struct(k) => format!("S:{k}"),
            Ty::Enum(k) => format!("E:{k}"),
            Ty::StateBlock(k) => format!("SB:{k}"),
            Ty::StateMachine(k) => format!("SM:{k}"),
            Ty::StateMachineEvent(k) => format!("SME:{k}"),
            Ty::StateMachineError(k) => format!("SMERR:{k}"),
            Ty::Option(i) => format!("Opt<{}>", self.ty_cache_key(i)),
            Ty::Result(o, e) => format!("Res<{},{}>", self.ty_cache_key(o), self.ty_cache_key(e)),
            Ty::Array(e, n) => format!("Arr<{};{n}>", self.ty_cache_key(e)),
            Ty::FixedStr(n) => format!("FStr<{n}>"),
            Ty::RingBuf(e, n) => format!("RB<{};{n}>", self.ty_cache_key(e)),
            Ty::Slice(e) => format!("Sl<{}>", self.ty_cache_key(e)),
            Ty::StateView(k) => format!("SV:{k}"),
            Ty::Iter(p) => format!("Iter:{}", p.canon_key()),
            Ty::HotStrBuf => "HotStrBuf".to_string(),
            Ty::HotList(e) => format!("HotList<{}>", self.ty_cache_key(e)),
            Ty::HotMap(k, v) => {
                format!("HotMap<{},{}>", self.ty_cache_key(k), self.ty_cache_key(v))
            }
            Ty::HotSet(e) => format!("HotSet<{}>", self.ty_cache_key(e)),
            Ty::HotJson => "HotJson".to_string(),
            Ty::TypeParam { name, .. } => format!("TP:{name}"),
            Ty::AssocProj { param, assoc, .. } => format!("AP:{param}::{assoc}"),
        }
    }

    /// 供 `T1` 测试验证任意字节序列哈希与内部 `sha256_bytes` 一致性。
    pub fn digest_bytes(data: &[u8]) -> [u8; 32] {
        sha256_bytes(data)
    }
}
