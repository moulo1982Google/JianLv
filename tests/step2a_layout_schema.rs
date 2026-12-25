//! Step 2A T1 测试套件：扁平 `repr(C)` 布局、冷态 `Schema Hash` 与 `export_abi_hash`（T1-01 ~ T1-10；T1-11/12 随 `.jbc` 编解码器落地补齐）。

use jian::layout::{
    compute_cold_schema_hash, format_canonical_type_name, layout_flags, verify_cold_schema_entries,
    ColdSchemaRole, LayoutBuilder,
};
use jian::pkg::ResolveOptions;
use jian::types::{IntWidth, Ty};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(1);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jian_s2a_t1_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    fs::write(p, content).expect("write");
}

fn check_single(src: &str) -> (jian::ast::Program, jian::types::TypeInfo) {
    let (out, info) = jian::check_source_with_info("t1.jian", src);
    assert!(!out.has_errors(), "unexpected errors: {:?}", out.diagnostics);
    (out.program.unwrap(), info.unwrap())
}

#[test]
fn t1_01_scalar_sizes_and_alignments() {
    let (_prog, info) = check_single("fn main() -> Int uses [] { return 0; }");
    let mut b = LayoutBuilder::for_single_file(&info);
    let cases = [
        (Ty::Unit, 0u32, 1u32),
        (Ty::Bool, 1, 1),
        (Ty::Int { width: IntWidth::I8, range: None }, 1, 1),
        (Ty::Int { width: IntWidth::U8, range: None }, 1, 1),
        (Ty::Int { width: IntWidth::I16, range: None }, 2, 2),
        (Ty::Int { width: IntWidth::U16, range: None }, 2, 2),
        (Ty::Int { width: IntWidth::I32, range: None }, 4, 4),
        (Ty::Int { width: IntWidth::U32, range: None }, 4, 4),
        (Ty::Int { width: IntWidth::I64, range: None }, 8, 8),
        (Ty::Int { width: IntWidth::U64, range: None }, 8, 8),
        (Ty::Int { width: IntWidth::I128, range: None }, 16, 16),
        (Ty::fixed_price(), 8, 8),
        (Ty::Bps { min: 0, max: 1000 }, 8, 8),
        (Ty::Str, 8, 8),
    ];
    for (ty, exp_sz, exp_al) in cases {
        let lid = b.intern_ty(&ty).unwrap();
        let l = &b.layouts[lid as usize];
        assert_eq!((l.size, l.align), (exp_sz, exp_al), "mismatch for {ty}");
    }
}

#[test]
fn t1_02_struct_and_state_block_repr_c_alignment() {
    let src = r#"
struct Mixed {
    a: U8,
    b: I64,
    c: U16,
    d: I128,
    e: Bool,
}
state ColdMixed {
    pub a: U8,
    pub b: I64,
    pub c: U16,
    pub d: I128,
    pub e: Bool,
}
"#;
    let (_prog, info) = check_single(src);
    let mut b = LayoutBuilder::for_single_file(&info);
    for ty in [
        Ty::Struct("Mixed".to_string()),
        Ty::StateBlock("ColdMixed".to_string()),
    ] {
        let lid = b.intern_ty(&ty).unwrap();
        let l = &b.layouts[lid as usize];
        // a@0(1) -> pad 7 -> b@8(8) -> c@16(2) -> pad 14 -> d@32(16) -> e@48(1) -> tail pad 15 -> size=64, align=16
        assert_eq!((l.size, l.align), (64, 16));
        let fields = l.product_fields().unwrap();
        let offs: Vec<u32> = fields.iter().map(|f| f.offset).collect();
        assert_eq!(offs, vec![0, 8, 16, 32, 48]);
        assert!(!l.is_pod_bitwise_eq(), "struct with padding must NOT be POD_BITWISE_EQ");
    }
}

#[test]
fn t1_03_fixed_str_and_ringbuf_layouts() {
    let src = r#"
struct Pair {
    x: I64,
    y: I64,
}
"#;
    let (_prog, info) = check_single(src);
    let mut b = LayoutBuilder::for_single_file(&info);
    for (cap, exp_sz) in [(1usize, 16u32), (7, 16), (8, 16), (16, 24), (65, 80)] {
        let lid = b.intern_ty(&Ty::FixedStr(cap)).unwrap();
        let l = &b.layouts[lid as usize];
        assert_eq!((l.size, l.align), (exp_sz, 8));
        assert!(l.is_pod_bitwise_eq());
    }

    // RingBuf<I8, 5>: head@0(8), len@8(8), slots@16(5*1=5) -> align 8 -> 24
    let rb_i8 = b
        .intern_ty(&Ty::RingBuf(
            Box::new(Ty::Int {
                width: IntWidth::I8,
                range: None,
            }),
            5,
        ))
        .unwrap();
    assert_eq!((b.layouts[rb_i8 as usize].size, b.layouts[rb_i8 as usize].align), (24, 8));
    assert!(!b.layouts[rb_i8 as usize].is_pod_bitwise_eq());
    assert_ne!(
        b.layouts[rb_i8 as usize].flags & layout_flags::CONTAINS_RINGBUF,
        0
    );

    // RingBuf<I128, 2>: head@0(8), len@8(8), slots@16(2*16=32) -> align 16 -> 48
    let rb_i128 = b
        .intern_ty(&Ty::RingBuf(
            Box::new(Ty::Int {
                width: IntWidth::I128,
                range: None,
            }),
            2,
        ))
        .unwrap();
    assert_eq!(
        (
            b.layouts[rb_i128 as usize].size,
            b.layouts[rb_i128 as usize].align
        ),
        (48, 16)
    );
}

#[test]
fn t1_04_sum_types_tag_alignment_and_static_size_invariant() {
    // 构造 1 变体枚举、260 变体枚举（2 字节 tag）以及终态写在初态之前的状态机
    let mut big_enum = String::from("enum Big {\n");
    for i in 0..260 {
        big_enum.push_str(&format!("    V{i},\n"));
    }
    big_enum.push_str("}\n");
    let src = format!(
        r#"
enum Single {{
    Only(I64),
}}
{big_enum}
state machine Flow {{
    terminal state Done {{
        code: I64,
    }}
    initial state Start {{
        qty: Qty,
    }}
    event Go {{
        n: I64,
    }}
    on Start + Go -> Done {{
        code: event.n,
    }}
}}
"#
    );
    let (_prog, info) = check_single(&src);
    let mut b = LayoutBuilder::for_single_file(&info);
    let tables = info.tables();

    let single_ty = Ty::Enum("Single".to_string());
    let single_lid = b.intern_ty(&single_ty).unwrap();
    let single_l = &b.layouts[single_lid as usize];
    assert_eq!(single_l.sum_tag_bytes(), Some(1));
    assert_eq!((single_l.size, single_l.align), (16, 8));
    assert!(single_l.size as usize <= single_ty.static_size_bytes(tables));

    let big_ty = Ty::Enum("Big".to_string());
    let big_lid = b.intern_ty(&big_ty).unwrap();
    let big_l = &b.layouts[big_lid as usize];
    assert_eq!(big_l.sum_tag_bytes(), Some(2));
    assert_eq!((big_l.size, big_l.align), (2, 2));
    assert!(big_l.size as usize <= big_ty.static_size_bytes(tables));

    // StateMachine 唯一初态 Start 必须排在 variants[0]（闭环 R2-m01）
    let sm_ty = Ty::StateMachine("Flow".to_string());
    let sm_lid = b.intern_ty(&sm_ty).unwrap();
    let sm_l = &b.layouts[sm_lid as usize];
    assert_eq!(sm_l.sm_state_var_idx("Start"), Some(0));
    assert_eq!(sm_l.sm_state_var_idx("Done"), Some(1));
    assert!(sm_l.size as usize <= sm_ty.static_size_bytes(tables));
    assert!(sm_l.contains_state_or_sm());

    // Option<I64>, Result<I32, I64>, StateMachineError
    let opt_lid = b.intern_ty(&Ty::Option(Box::new(Ty::i64()))).unwrap();
    assert_eq!((b.layouts[opt_lid as usize].size, b.layouts[opt_lid as usize].align), (16, 8));
    let res_lid = b
        .intern_ty(&Ty::Result(
            Box::new(Ty::Int {
                width: IntWidth::I32,
                range: None,
            }),
            Box::new(Ty::i64()),
        ))
        .unwrap();
    assert_eq!((b.layouts[res_lid as usize].size, b.layouts[res_lid as usize].align), (16, 8));
    let err_lid = b.intern_ty(&Ty::StateMachineError("Flow".to_string())).unwrap();
    assert_eq!((b.layouts[err_lid as usize].size, b.layouts[err_lid as usize].align), (24, 8));
}

#[test]
fn t1_05_pod_bitwise_eq_precision() {
    let src = r#"
struct Tight {
    a: I64,
    b: Price,
}
struct Padded {
    a: U8,
    b: I64,
}
struct WithStr {
    s: Str,
}
enum Kind {
    A,
    B(I64),
}
"#;
    let (_prog, info) = check_single(src);
    let mut b = LayoutBuilder::for_single_file(&info);
    let tight = b.intern_ty(&Ty::Struct("Tight".to_string())).unwrap();
    let padded = b.intern_ty(&Ty::Struct("Padded".to_string())).unwrap();
    let with_str = b.intern_ty(&Ty::Struct("WithStr".to_string())).unwrap();
    let kind = b.intern_ty(&Ty::Enum("Kind".to_string())).unwrap();
    let arr_tight = b
        .intern_ty(&Ty::Array(Box::new(Ty::Struct("Tight".to_string())), 4))
        .unwrap();
    let arr_padded = b
        .intern_ty(&Ty::Array(Box::new(Ty::Struct("Padded".to_string())), 4))
        .unwrap();

    assert!(b.layouts[tight as usize].is_pod_bitwise_eq());
    assert!(b.layouts[arr_tight as usize].is_pod_bitwise_eq());
    assert!(!b.layouts[padded as usize].is_pod_bitwise_eq());
    assert!(!b.layouts[arr_padded as usize].is_pod_bitwise_eq());
    assert!(!b.layouts[with_str as usize].is_pod_bitwise_eq());
    assert!(!b.layouts[kind as usize].is_pod_bitwise_eq());
}

#[test]
fn t1_06_cold_schema_hash_stability_and_lib_root_canonical_name() {
    assert_eq!(
        format_canonical_type_name("core_state", "1", &[], "DeskState"),
        "core_state@1::DeskState"
    );
    assert_eq!(
        format_canonical_type_name(
            "core_state",
            "1",
            &["book".to_string(), "l2".to_string()],
            "DeskState"
        ),
        "core_state@1::book::l2::DeskState"
    );

    let src_v1 = r#"
state Book {
    pub px: Price,
    pub qty: Qty,
}
fn helper() -> I64 uses [] { return 1; }
"#;
    let src_v2 = r#"
// 新增无关注释与无关结构体及修改函数实现
struct Unrelated { x: I32 }
fn extra(a: I64) -> I64 uses [] { return a + 99; }
state Book {
    pub px: Price,
    pub qty: Qty,
}
fn helper() -> I64 uses [] { return 42; }
"#;
    let (p1, i1) = check_single(src_v1);
    let mut b1 = LayoutBuilder::for_single_file(&i1);
    let (c1, h1, _) = b1.build_single_file_metadata(&p1).unwrap();

    let (p2, i2) = check_single(src_v2);
    let mut b2 = LayoutBuilder::for_single_file(&i2);
    let (c2, h2, _) = b2.build_single_file_metadata(&p2).unwrap();

    assert_eq!(c1.len(), 1);
    assert_eq!(c2.len(), 1);
    assert_eq!(c1[0].schema_hash, c2[0].schema_hash);
    assert_eq!(h1, h2);
}

#[test]
fn t1_07_cold_schema_hash_sensitivity_all_8_mutations() {
    let base_src = r#"
unit Custom = Fixed<scale = 4> suffix cs;
state machine Sm {
    initial state Open { v: I64 }
    terminal state Closed {}
    event Close { reason: I32 }
    on Open + Close -> Closed {}
}
state Vault {
    pub a: I32<0..=100>,
    pub b: I64,
    pub u: Custom,
    pub arr: Array<I64, 4>,
    pub sm: Sm,
    pub last_ev: Sm::Event,
}
"#;
    let compute_vault_hash = |src: &str| -> [u8; 32] {
        let (_p, info) = check_single(src);
        let mut b = LayoutBuilder::for_single_file(&info);
        let lid = b.intern_ty(&Ty::StateBlock("Vault".to_string())).unwrap();
        compute_cold_schema_hash(&b.layouts, lid).unwrap()
    };

    let base_hash = compute_vault_hash(base_src);
    let mutations = [
        // 1. 改字段名
        base_src.replace("pub b: I64,", "pub b2: I64,"),
        // 2. 改字段顺序
        base_src.replace("pub a: I32<0..=100>,\n    pub b: I64,", "pub b: I64,\n    pub a: I32<0..=100>,"),
        // 3. 改整数位宽
        base_src.replace("pub b: I64,", "pub b: U64,"),
        // 4. 改 Fixed scale
        base_src.replace("scale = 4", "scale = 6"),
        // 5. 改 Array 容量
        base_src.replace("Array<I64, 4>", "Array<I64, 8>"),
        // 6. 改精化区间
        base_src.replace("I32<0..=100>", "I32<0..=200>"),
        // 7. 改嵌套 StateMachine 字段
        base_src.replace("initial state Open { v: I64 }", "initial state Open { v: U64 }"),
        // 8. 改嵌套 StateMachineEvent 字段
        base_src.replace("event Close { reason: I32 }", "event Close { reason: I64 }"),
    ];

    for (idx, mutated) in mutations.iter().enumerate() {
        let mh = compute_vault_hash(mutated);
        assert_ne!(mh, base_hash, "mutation #{} must change schema_hash", idx + 1);
    }
}

#[test]
fn t1_08_and_t1_09_hotfix_required_schema_compatibility_and_mismatch_reject() {
    let dir = fresh_dir("hotfix_compat");
    write_file(
        &dir,
        "Jian.toml",
        "[workspace]\nmembers = [\"core_state\", \"strategy_hotfix\"]\n",
    );
    write_file(
        &dir,
        "core_state/Jian.toml",
        "[package]\nname = \"core_state\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    );
    write_file(
        &dir,
        "core_state/src/lib.jian",
        "state module;\npub state Book { pub limit: Price, pub active: Bool }\n",
    );
    write_file(
        &dir,
        "strategy_hotfix/Jian.toml",
        "[package]\nname = \"strategy_hotfix\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n[dependencies]\ncore_state = { path = \"../core_state\", version = \"^1.0.0\" }\n",
    );
    write_file(
        &dir,
        "strategy_hotfix/src/lib.jian",
        "hotfix module;\nimport core_state::Book;\npub fn check_ok(v: StateView<Book>) -> Bool reads [Book] uses [] { return v.active; }\n",
    );

    let out = jian::check_project(&dir, &ResolveOptions::default()).unwrap();
    assert!(!out.has_errors(), "{:?}", out.diagnostics);
    let hotfix_pkg_id = out
        .graph
        .packages
        .iter()
        .find(|p| p.name == "strategy_hotfix")
        .unwrap()
        .id;

    let mut base_b = LayoutBuilder::for_project(&out.graph, &out.modules, &out.info);
    let (base_entries, _, _) = base_b.build_project_metadata(&out.modules, None).unwrap();

    let mut hf_b = LayoutBuilder::for_project(&out.graph, &out.modules, &out.info);
    let (hf_entries, _, _) = hf_b
        .build_project_metadata(&out.modules, Some(hotfix_pkg_id))
        .unwrap();
    assert!(hf_entries
        .iter()
        .all(|e| e.role == ColdSchemaRole::RequiredByHotfix));
    assert!(hf_entries
        .iter()
        .any(|e| e.canonical_name == "core_state@1::Book"));
    assert!(verify_cold_schema_entries(&base_entries, &hf_entries).is_ok());

    // 模拟冷态修改结构（新增字段）后加载旧热更包 -> 必须硬拒绝
    write_file(
        &dir,
        "core_state/src/lib.jian",
        "state module;\npub state Book { pub limit: Price, pub active: Bool, pub tag: I64 }\n",
    );
    let out2 = jian::check_project(&dir, &ResolveOptions::default()).unwrap();
    assert!(!out2.has_errors());
    let mut base_b2 = LayoutBuilder::for_project(&out2.graph, &out2.modules, &out2.info);
    let (base_entries2, _, _) = base_b2.build_project_metadata(&out2.modules, None).unwrap();
    let err = verify_cold_schema_entries(&base_entries2, &hf_entries).unwrap_err();
    assert_eq!(err.state_name, "core_state@1::Book");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t1_10_export_abi_hash_sensitivity() {
    let v1 = r#"
pub fn calc(x: I64) -> I64 uses [] { return x + 1; }
fn priv_helper() -> I64 uses [] { return 1; }
"#;
    let v1_body_change = r#"
pub fn calc(x: I64) -> I64 uses [] { return x * 2 + 10; }
fn priv_helper() -> I64 uses [] { return 999; }
"#;
    let v2_sig_change = r#"
pub fn calc(x: U64) -> U64 uses [] { return x + 1; }
fn priv_helper() -> I64 uses [] { return 1; }
"#;
    let hash_of = |src: &str| {
        let (p, i) = check_single(src);
        let mut b = LayoutBuilder::for_single_file(&i);
        b.build_single_file_metadata(&p).unwrap().2
    };
    assert_eq!(hash_of(v1), hash_of(v1_body_change));
    assert_ne!(hash_of(v1), hash_of(v2_sig_change));
}

#[test]
fn t1_11_and_t1_12_jbc_roundtrip_and_cross_call_determinism() {
    use jian::jbc::{decode_jbc, encode_jbc};
    use jian::sha256::sha256_bytes;

    // 1. 单文件编译 -> 编解码往返无损 & 连续两次 SHA-256 100% 相同
    let src = r#"
state Vault { balance: Price, count: U64 }
enum Side { Buy, Sell }
struct Entry { side: Side, px: Price, tag: FixedStr<8> }
pub fn inspect(v: StateView<Vault>) -> I64 reads [Vault] uses [] {
    return v.balance.raw() + I64::try_from(v.count).unwrap_or(0);
}
fn main() -> I64 reads [Vault] uses [] {
    let v: Vault = Vault { balance: 10.0_px, count: 5_u64 };
    return inspect(v.as_view());
}
"#;
    let (b1, _) = jian::compile_to_jbc("det.jian", src).unwrap();
    let (b2, _) = jian::compile_to_jbc("det.jian", src).unwrap();
    assert_eq!(sha256_bytes(&b1), sha256_bytes(&b2));
    let m1 = decode_jbc("det.jbc", &b1).unwrap();
    let b3 = encode_jbc(&m1).unwrap();
    assert_eq!(b1, b3);

    // 2. 多包工程连续编译确定性（与加载顺序无关）
    let dir = fresh_dir("t1_12_det");
    write_file(
        &dir,
        "Jian.toml",
        "[workspace]\nmembers = [\"s_pkg\", \"a_pkg\"]\n",
    );
    write_file(
        &dir,
        "s_pkg/Jian.toml",
        "[package]\nname = \"s_pkg\"\nversion = \"0.1.0\"\nkind = \"lib\"\nlayer = \"state\"\n",
    );
    write_file(
        &dir,
        "s_pkg/src/lib.jian",
        "state module;\npub state S { pub x: I64 }\n",
    );
    write_file(
        &dir,
        "a_pkg/Jian.toml",
        "[package]\nname = \"a_pkg\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\ns_pkg = { path = \"../s_pkg\" }\n",
    );
    write_file(
        &dir,
        "a_pkg/src/main.jian",
        "import s_pkg::S;\nfn main() -> I64 uses [] { let s: S = S { x: 42 }; return s.x; }\n",
    );
    let (pb1, _) = jian::compile_project_to_jbc(&dir, &ResolveOptions::default()).unwrap();
    let (pb2, _) = jian::compile_project_to_jbc(&dir, &ResolveOptions::default()).unwrap();
    assert_eq!(pb1, pb2);
    let pm = decode_jbc("proj.jbc", &pb1).unwrap();
    assert_eq!(encode_jbc(&pm).unwrap(), pb1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t1_08_and_t1_09_vm_cold_schema_gate_and_hotfix_pack_flag() {
    use jian::ast::ModuleKind;
    use jian::jbc::{
        enc_ptr_off, enc_ri, enc_rrr, fn_flags, jbc_flags, JbcFunc, JbcModule, Opcode, RegTy,
        JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
    };
    use jian::jbc_verify::verify_module;
    use jian::layout::{compute_cold_table_hash, ColdSchemaEntry, FieldDesc, LayoutKind, TypeLayout};
    use jian::vm::verify_cold_schema_compatibility;

    let i64_layout = TypeLayout {
        canonical_name: "I64".to_string(),
        kind: LayoutKind::Int(IntWidth::I64),
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let book_layout = TypeLayout {
        canonical_name: "core_state@1::Book".to_string(),
        kind: LayoutKind::StateBlock {
            fields: vec![FieldDesc {
                name: "x".to_string(),
                offset: 0,
                layout_id: 0,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ | layout_flags::CONTAINS_STATE_OR_SM,
    };
    let layouts = vec![i64_layout, book_layout];
    let book_hash = compute_cold_schema_hash(&layouts, 1).unwrap();

    let host_schemas = vec![ColdSchemaEntry {
        canonical_name: "core_state@1::Book".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 1,
        size: 8,
        align: 8,
        schema_hash: book_hash,
    }];
    let hotfix_schemas = vec![ColdSchemaEntry {
        canonical_name: "core_state@1::Book".to_string(),
        role: ColdSchemaRole::RequiredByHotfix,
        layout_id: 1,
        size: 8,
        align: 8,
        schema_hash: book_hash,
    }];
    let hotfix_mod = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HOTFIX_PACK,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&hotfix_schemas),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts: layouts.clone(),
        cold_schemas: hotfix_schemas,
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "read_book".to_string(),
            file: "hf.jian".to_string(),
            module_kind: ModuleKind::Hotfix,
            fn_flags: fn_flags::IS_HOTFIX,
            param_reg_slots: 1,
            has_sret: false,
            ret_reg_ty: RegTy::I64,
            sret_layout_id: 0,
            frame_mem_bytes: 0,
            frame_slots: Vec::new(),
            reg_types: vec![RegTy::StateView(1), RegTy::I64],
            required_effects: Vec::new(),
            reads_states: vec![1],
            code: vec![
                enc_ptr_off(Opcode::LoadI64Off, 1, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 1, 0),
            ],
            line_table: Vec::new(),
        }],
    };

    // 1. 合法热更包通过 verify_module 与 vm::verify_cold_schema_compatibility
    let verified_hf = verify_module("hf_ok.jbc", hotfix_mod.clone()).unwrap();
    assert!(verify_cold_schema_compatibility(&host_schemas, &verified_hf).is_ok());

    // 2. 宿主冷态 schema_hash 变更后必须返回 E_VM_COLD_SCHEMA_MISMATCH
    let mut changed_host = host_schemas.clone();
    changed_host[0].schema_hash[0] ^= 0x5A;
    let diags = verify_cold_schema_compatibility(&changed_host, &verified_hf).unwrap_err();
    assert!(
        diags.iter().any(|d| d.code == "E_VM_COLD_SCHEMA_MISMATCH"),
        "expected E_VM_COLD_SCHEMA_MISMATCH, got: {diags:?}"
    );

    // 3. HOTFIX_PACK 夹带非热更函数必须在 Verifier 阶段报 E_JBC_HOTFIX_VIOLATION
    let mut bad_hf = hotfix_mod;
    bad_hf.functions.push(JbcFunc {
        name: "smuggled_normal".to_string(),
        file: "n.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::I64],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    let err = verify_module("hf_smuggled.jbc", bad_hf).unwrap_err();
    assert!(
        err.iter().any(|d| d.code == "E_JBC_HOTFIX_VIOLATION"),
        "expected E_JBC_HOTFIX_VIOLATION, got: {err:?}"
    );
}
