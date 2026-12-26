//! Step 2A T2 测试套件：强制字节码校验器 6 阶段 Fail-Closed 安全攻防矩阵（T2-01 ~ T2-27 + 500 轮字节突变模糊回归）。

use jian::ast::ModuleKind;
use jian::jbc::{
    disasm_module, enc_br, enc_call, enc_ptr_off, enc_ptr_var, enc_ri, enc_rrr, encode_jbc,
    fn_flags, int_width_to_code, jbc_flags, ArithOp, EffectCallSite, EffectDesc, EffectMethodDesc,
    FrameSlotDesc, JbcFunc, JbcModule, Opcode, RegTy, TrapKind, JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
    JBC_HEADER_LEN,
};
use jian::jbc_verify::{verify_jbc_bytes, verify_module};
use jian::layout::{
    compute_cold_schema_hash, compute_cold_table_hash, layout_flags, ColdSchemaEntry,
    ColdSchemaRole, FieldDesc, LayoutKind, TypeLayout, VariantDesc,
};
use jian::sha256::sha256_bytes;
use jian::types::IntWidth;

/// 构造最小合法可执行 `JbcModule`（`fn main() -> I64 { return 0; }`），供各攻防用例精确突变。
fn minimal_valid_module() -> JbcModule {
    let i64_layout = TypeLayout {
        canonical_name: "I64".to_string(),
        kind: LayoutKind::Int(IntWidth::I64),
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    };
    let str_layout = TypeLayout {
        canonical_name: "Str".to_string(),
        kind: LayoutKind::Str,
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    };
    let cold_hash = compute_cold_table_hash(&[]);
    JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HAS_MAIN,
        entry_fn_id: 0,
        cold_schema_hash: cold_hash,
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new(), "ok".to_string()],
        const64: vec![42],
        const128: vec![123_456_789],
        jump_tables: vec![vec![0]],
        layouts: vec![i64_layout, str_layout],
        cold_schemas: Vec::new(),
        effects: vec![EffectDesc {
            canonical_id: "Console".to_string(),
            is_forbidden_hotfix: false,
            methods: vec![EffectMethodDesc {
                name: "println".to_string(),
                is_async: false,
                has_sret: false,
                sret_layout_id: 0,
                param_reg_tys: vec![RegTy::Str],
                ret_reg_ty: RegTy::I64,
            }],
        }],
        effect_call_sites: vec![EffectCallSite {
            eff_id: 0,
            method_idx: 0,
        }],
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "main".to_string(),
            file: "test.jian".to_string(),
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
                enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            line_table: vec![(0, 1)],
        }],
    }
}

fn assert_err_code(res: Result<jian::jbc_verify::VerifiedModule, Vec<jian::diag::Diagnostic>>, code: &str) {
    let errs = res.expect_err(&format!("expected verifier error {code}, but got Ok"));
    assert!(
        errs.iter().any(|d| d.code == code),
        "expected {code}, got: {:?}",
        errs.iter().map(|d| &d.code).collect::<Vec<_>>()
    );
}

fn resign_payload_sha(bytes: &mut [u8]) {
    let payload_len = (bytes.len() - JBC_HEADER_LEN) as u64;
    bytes[80..88].copy_from_slice(&payload_len.to_le_bytes());
    let sha = sha256_bytes(&bytes[JBC_HEADER_LEN..]);
    bytes[88..120].copy_from_slice(&sha);
}

#[test]
fn t2_01_bad_magic_and_short_header() {
    let mut bytes = encode_jbc(&minimal_valid_module()).unwrap();
    assert!(verify_jbc_bytes("ok.jbc", &bytes).is_ok());

    bytes[0..4].copy_from_slice(b"ELF\0");
    assert_err_code(verify_jbc_bytes("bad_magic.jbc", &bytes), "E_JBC_BAD_MAGIC");

    assert_err_code(verify_jbc_bytes("tiny.jbc", b"JB"), "E_JBC_TRUNCATED");
    assert_err_code(
        verify_jbc_bytes("short_hdr.jbc", b"JBC\0\x00\x00"),
        "E_JBC_TRUNCATED",
    );
}

#[test]
fn t2_02_unsupported_version_and_reserved_flags() {
    let mut m = minimal_valid_module();
    m.format_major = 1;
    m.format_minor = 0;
    let bytes = encode_jbc(&m).unwrap();
    assert_err_code(
        verify_jbc_bytes("bad_ver.jbc", &bytes),
        "E_JBC_UNSUPPORTED_VERSION",
    );

    let mut m2 = minimal_valid_module();
    m2.flags |= 1 << 20;
    let bytes2 = encode_jbc(&m2).unwrap();
    assert_err_code(verify_jbc_bytes("bad_flags.jbc", &bytes2), "E_JBC_TRUNCATED");
}

#[test]
fn t2_03_truncated_payload_and_trailing_garbage() {
    let bytes = encode_jbc(&minimal_valid_module()).unwrap();
    assert_err_code(
        verify_jbc_bytes("trunc.jbc", &bytes[..bytes.len() - 5]),
        "E_JBC_TRUNCATED",
    );

    let mut with_garbage = bytes.clone();
    with_garbage.push(0x99);
    assert_err_code(
        verify_jbc_bytes("trail.jbc", &with_garbage),
        "E_JBC_TRUNCATED",
    );
}

#[test]
fn t2_04_checksum_bitflip_rejected() {
    let mut bytes = encode_jbc(&minimal_valid_module()).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    assert_err_code(verify_jbc_bytes("flip.jbc", &bytes), "E_JBC_BAD_CHECKSUM");
}

#[test]
fn t2_05_resource_quota_anti_oom_bomb() {
    // 手工构造 payload 中 StringPool 声称 200 MiB 段长度（并重算头部 SHA-256 过校验和）
    let mut bytes = encode_jbc(&minimal_valid_module()).unwrap();
    let bomb_len: u32 = 200 * 1024 * 1024;
    bytes[JBC_HEADER_LEN + 1..JBC_HEADER_LEN + 5].copy_from_slice(&bomb_len.to_le_bytes());
    resign_payload_sha(&mut bytes);
    let errs = verify_jbc_bytes("bomb.jbc", &bytes).unwrap_err();
    assert!(
        errs.iter()
            .any(|d| d.code == "E_JBC_TRUNCATED" || d.code == "E_JBC_LIMIT_EXCEEDED"),
        "unexpected errs: {errs:?}"
    );

    // 内存构造超限 frame_mem_bytes 触发 E_JBC_LIMIT_EXCEEDED
    let mut m = minimal_valid_module();
    m.functions[0].frame_mem_bytes = 10 * 1024 * 1024;
    assert_err_code(verify_module("mem_bomb.jbc", m), "E_JBC_LIMIT_EXCEEDED");
}

#[test]
fn t2_06_invalid_utf8_and_non_empty_pool0() {
    let mut m = minimal_valid_module();
    m.string_pool[0] = "not_empty".to_string();
    assert_err_code(verify_module("pool0.jbc", m), "E_JBC_INVALID_UTF8");

    // 破坏字节流中 "ok" 为非法 UTF-8 [0xFF, 0xFE] 并重算 SHA-256
    let mut bytes = encode_jbc(&minimal_valid_module()).unwrap();
    let pos = bytes.windows(2).position(|w| w == b"ok").unwrap();
    bytes[pos] = 0xFF;
    bytes[pos + 1] = 0xFE;
    resign_payload_sha(&mut bytes);
    assert_err_code(verify_jbc_bytes("bad_utf8.jbc", &bytes), "E_JBC_INVALID_UTF8");
}

#[test]
fn t2_07_recursive_layout_cycle_rejected() {
    let mut m = minimal_valid_module();
    // L2 -> L3 -> L2
    m.layouts.push(TypeLayout {
        canonical_name: "A".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "b".to_string(),
                offset: 0,
                layout_id: 3,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: 0,
    });
    m.layouts.push(TypeLayout {
        canonical_name: "B".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "a".to_string(),
                offset: 0,
                layout_id: 2,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: 0,
    });
    assert_err_code(verify_module("cycle.jbc", m), "E_JBC_RECURSIVE_LAYOUT");
}

#[test]
fn t2_08_invalid_layout_metrics_and_forged_flags() {
    let mut m = minimal_valid_module();
    // 伪造 Str 的 POD_BITWISE_EQ 标志
    m.layouts[1].flags |= layout_flags::POD_BITWISE_EQ;
    assert_err_code(verify_module("forged_pod.jbc", m), "E_JBC_INVALID_LAYOUT");

    // 伪造字段未对齐偏移
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "BadStruct".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "x".to_string(),
                offset: 3,
                layout_id: 0,
                refinement: None,
            }],
        },
        size: 16,
        align: 8,
        flags: 0,
    });
    assert_err_code(verify_module("bad_off.jbc", m2), "E_JBC_INVALID_LAYOUT");
}

#[test]
fn t2_09_cold_state_str_and_tampered_schema_hash() {
    // 1. 冷态块偷塞 Str
    let mut m = minimal_valid_module();
    m.layouts.push(TypeLayout {
        canonical_name: "BadCold".to_string(),
        kind: LayoutKind::StateBlock {
            fields: vec![FieldDesc {
                name: "s".to_string(),
                offset: 0,
                layout_id: 1, // Str
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR | layout_flags::CONTAINS_STATE_OR_SM,
    });
    let h = compute_cold_schema_hash(&m.layouts, 2).unwrap();
    m.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "BadCold".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    m.cold_schema_hash = compute_cold_table_hash(&m.cold_schemas);
    assert_err_code(verify_module("cold_str.jbc", m), "E_JBC_COLD_SCHEMA_INVALID");

    // 2. 合法冷态但篡改 schema_hash
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "GoodCold".to_string(),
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
    });
    let mut bad_h = compute_cold_schema_hash(&m2.layouts, 2).unwrap();
    bad_h[0] ^= 0xFF;
    m2.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "GoodCold".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: bad_h,
    });
    m2.cold_schema_hash = compute_cold_table_hash(&m2.cold_schemas);
    assert_err_code(verify_module("bad_hash.jbc", m2), "E_JBC_COLD_SCHEMA_INVALID");
}

#[test]
fn t2_10_invalid_entry_fn_signature() {
    let mut m = minimal_valid_module();
    m.entry_fn_id = 99;
    assert_err_code(verify_module("bad_entry.jbc", m), "E_JBC_INVALID_FN");

    let mut m2 = minimal_valid_module();
    m2.functions[0].ret_reg_ty = RegTy::Bool;
    m2.functions[0].reg_types = vec![RegTy::Bool];
    m2.functions[0].code = vec![
        enc_ri(Opcode::ConstBool, 0, 0, 1),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("bad_main_ret.jbc", m2), "E_JBC_INVALID_FN");
}

#[test]
fn t2_11_hotfix_direct_forbidden_effect_and_cold_slot() {
    // 1. Hotfix 声明高危效应 Fs
    let mut m = minimal_valid_module();
    m.effects.push(EffectDesc {
        canonical_id: "Fs".to_string(),
        is_forbidden_hotfix: true,
        methods: Vec::new(),
    });
    m.functions.push(JbcFunc {
        name: "hf_bad".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::I64],
        required_effects: vec![1],
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(verify_module("hf_fs.jbc", m), "E_JBC_HOTFIX_VIOLATION");

    // 2. Hotfix 在 frame_slots 直接声明冷态槽
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "Desk".to_string(),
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
    });
    let h = compute_cold_schema_hash(&m2.layouts, 2).unwrap();
    m2.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "Desk".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    m2.cold_schema_hash = compute_cold_table_hash(&m2.cold_schemas);
    m2.functions.push(JbcFunc {
        name: "hf_slot".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 8,
        frame_slots: vec![FrameSlotDesc {
            offset: 0,
            layout_id: 2,
        }],
        reg_types: vec![RegTy::I64, RegTy::MutPtr(2)],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(verify_module("hf_slot.jbc", m2), "E_JBC_HOTFIX_VIOLATION");
}

#[test]
fn t2_12_invalid_opcode_trap_kind_and_narrow_immediates() {
    // 未知 opcode 0xFF
    let mut m = minimal_valid_module();
    m.functions[0].code[0] = 0xFFu64 << 56;
    assert_err_code(verify_module("bad_op.jbc", m), "E_JBC_INVALID_OPCODE");

    // 非法 TrapKind
    let mut m2 = minimal_valid_module();
    m2.functions[0].code = vec![enc_ri(Opcode::Trap, 0, 0, 999)];
    assert_err_code(verify_module("bad_trap.jbc", m2), "E_JBC_INVALID_OPCODE");

    // ConstBool imm=2
    let mut m3 = minimal_valid_module();
    m3.functions[0].reg_types = vec![RegTy::I64, RegTy::Bool];
    m3.functions[0].code = vec![
        enc_ri(Opcode::ConstBool, 0, 1, 2),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("bad_bool.jbc", m3), "E_JBC_INVALID_OPCODE");

    // ConstI32Sign(I8, 1000) 超值域
    let mut m4 = minimal_valid_module();
    m4.functions[0].reg_types = vec![RegTy::I64, RegTy::I8];
    m4.functions[0].code = vec![
        enc_ri(Opcode::ConstI32Sign, 0, 1, 1000),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("bad_i8_imm.jbc", m4), "E_JBC_INVALID_OPCODE");

    // ConstU32Zero(U8, 300) 超值域
    let mut m5 = minimal_valid_module();
    m5.functions[0].reg_types = vec![RegTy::I64, RegTy::U8];
    m5.functions[0].code = vec![
        enc_ri(Opcode::ConstU32Zero, 0, 1, 300),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("bad_u8_imm.jbc", m5), "E_JBC_INVALID_OPCODE");
}

#[test]
fn t2_13_reg_oob_and_pair_oob() {
    let mut m = minimal_valid_module();
    m.functions[0].code[0] = enc_ri(Opcode::ConstI32Sign, 0, 99, 0);
    assert_err_code(verify_module("reg_oob.jbc", m), "E_JBC_REG_OOB");

    // I128 尾寄存器越界
    let mut m2 = minimal_valid_module();
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::I128Lo];
    m2.functions[0].code = vec![
        enc_ri(Opcode::ConstI128, 0, 1, 0),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("i128_oob.jbc", m2), "E_JBC_REG_OOB");

    // SliceSub 尾范围对越界
    let mut m3 = minimal_valid_module();
    m3.functions[0].reg_types = vec![RegTy::I64, RegTy::Slice(0), RegTy::OptSlice(0), RegTy::U64];
    m3.functions[0].code = vec![
        enc_rrr(Opcode::SliceSub, 0, 2, 1, 3),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("slice_pair_oob.jbc", m3), "E_JBC_REG_OOB");
}

#[test]
fn t2_14_type_mismatch_and_const64_on_u8() {
    let mut m = minimal_valid_module();
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::Str];
    m.functions[0].code = vec![
        enc_ri(Opcode::ConstStr, 0, 1, 0),
        enc_rrr(Opcode::AddI64, 0, 0, 1, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("add_str.jbc", m), "E_JBC_TYPE_MISMATCH");

    let mut m2 = minimal_valid_module();
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::U8];
    m2.functions[0].code = vec![
        enc_ri(Opcode::Const64, 0, 1, 0),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("c64_u8.jbc", m2), "E_JBC_TYPE_MISMATCH");
}

#[test]
fn t2_15_write_through_readonly_and_state_view() {
    let mut m = minimal_valid_module();
    m.layouts.push(TypeLayout {
        canonical_name: "Desk".to_string(),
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
    });
    let h = compute_cold_schema_hash(&m.layouts, 2).unwrap();
    m.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "Desk".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    m.cold_schema_hash = compute_cold_table_hash(&m.cold_schemas);
    m.functions.push(JbcFunc {
        name: "bad_write".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::StateView(2), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: vec![2],
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 1, 7),
            enc_ptr_off(Opcode::StoreI64Off, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(
        verify_module("write_view.jbc", m),
        "E_JBC_WRITE_THROUGH_READONLY",
    );
}

#[test]
fn t2_16_overlapping_frame_slots_and_pool_index_oob() {
    // 1. 重叠 frame_slots 企图同偏移叠槽别名伪造
    let mut m = minimal_valid_module();
    m.functions[0].frame_mem_bytes = 16;
    m.functions[0].frame_slots = vec![
        FrameSlotDesc {
            offset: 0,
            layout_id: 0, // I64 @ 0..8
        },
        FrameSlotDesc {
            offset: 0,    // 非法重叠！
            layout_id: 1, // Str @ 0..8
        },
    ];
    assert_err_code(verify_module("overlap_slots.jbc", m), "E_JBC_OFFSET_OOB");

    // 2. ConstStr 越界索引
    let mut m2 = minimal_valid_module();
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::Str];
    m2.functions[0].code = vec![
        enc_ri(Opcode::ConstStr, 0, 1, 999),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("str_oob.jbc", m2), "E_JBC_OFFSET_OOB");

    // 3. u32 回绕偏移 0xFFFF_FFF0 + 8
    let mut m3 = minimal_valid_module();
    m3.functions[0].frame_mem_bytes = 64;
    m3.functions[0].frame_slots = vec![FrameSlotDesc {
        offset: 0xFFFF_FFF8,
        layout_id: 0,
    }];
    assert_err_code(verify_module("wrap_slot.jbc", m3), "E_JBC_OFFSET_OOB");
}

#[test]
fn t2_17_bad_jump_and_jump_table_oob() {
    let mut m = minimal_valid_module();
    m.functions[0].code = vec![enc_ri(Opcode::Jmp, 0, 0, 100)];
    assert_err_code(verify_module("bad_jmp.jbc", m), "E_JBC_BAD_JUMP");

    let mut m2 = minimal_valid_module();
    m2.jump_tables = vec![vec![99]];
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::U64];
    m2.functions[0].code = vec![
        enc_ri(Opcode::ConstU32Zero, 0, 1, 0),
        enc_ri(Opcode::JumpTable, 0, 1, 0),
    ];
    assert_err_code(verify_module("bad_jt.jbc", m2), "E_JBC_BAD_JUMP");
}

#[test]
fn t2_18_empty_or_missing_terminator() {
    let mut m = minimal_valid_module();
    m.functions[0].code.clear();
    assert_err_code(verify_module("empty_fn.jbc", m), "E_JBC_MISSING_TERMINATOR");

    let mut m2 = minimal_valid_module();
    m2.functions[0].code = vec![enc_ri(Opcode::ConstI32Sign, 0, 0, 1)];
    assert_err_code(verify_module("no_term.jbc", m2), "E_JBC_MISSING_TERMINATOR");
}

#[test]
fn t2_19_uninit_handle_cfg_and_loop_top_all_ones() {
    // 1. 入口未初始化直接读 Str
    let mut m = minimal_valid_module();
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::Str, RegTy::Bool];
    m.functions[0].code = vec![
        enc_rrr(Opcode::StrEq, 0, 2, 1, 1),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("uninit_str.jbc", m), "E_JBC_UNINIT_HANDLE");

    // 2. 仅单分支初始化 Str 后合流点读取 -> 必拒
    let mut m2 = minimal_valid_module();
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::Bool, RegTy::Str];
    m2.functions[0].code = vec![
        enc_ri(Opcode::ConstBool, 0, 1, 0),       // 0
        enc_br(Opcode::BrIfFalse, 1, 1, 0),       // 1 -> 3
        enc_ri(Opcode::ConstStr, 0, 2, 0),        // 2
        enc_rrr(Opcode::StrEq, 0, 1, 2, 2),       // 3: r2 未在 false 路径初始化!
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),    // 4
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),         // 5
    ];
    assert_err_code(verify_module("branch_uninit.jbc", m2), "E_JBC_UNINIT_HANDLE");

    // 3. 合法循环头读取入口外已初始化的 Str（验证 Top=ALL_ONES 不会误报！）
    let mut m3 = minimal_valid_module();
    m3.functions[0].reg_types = vec![RegTy::I64, RegTy::I64, RegTy::Str, RegTy::Bool];
    m3.functions[0].code = vec![
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),     // 0: i = 0
        enc_ri(Opcode::ConstI32Sign, 0, 1, 5),     // 1: end = 5
        enc_ri(Opcode::ConstStr, 0, 2, 1),         // 2: s = "ok"
        enc_rrr(Opcode::StrEq, 0, 3, 2, 2),        // 3: loop body reads s
        enc_br(Opcode::LoopIncLtI64, -2, 0, 1),    // 4 -> 3
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),          // 5
    ];
    assert!(verify_module("loop_init_ok.jbc", m3).is_ok());
}

#[test]
fn t2_20_call_window_and_void_dst_mismatch() {
    let mut m = minimal_valid_module();
    m.functions.push(JbcFunc {
        name: "noop".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::Void,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: Vec::new(),
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![enc_ri(Opcode::RetVoid, 0, 0, 0)],
        line_table: Vec::new(),
    });
    // Void 返回调用 dst != 0 必须拒
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::I64];
    m.functions[0].code = vec![
        enc_call(Opcode::Call, 1, 0, 1),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("bad_void_dst.jbc", m), "E_JBC_CALL_MISMATCH");
}

#[test]
fn t2_21_undeclared_effect_call_and_transitive_effect_leak() {
    let mut m = minimal_valid_module();
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::Str];
    m.functions[0].code = vec![
        enc_ri(Opcode::ConstStr, 0, 1, 1),
        enc_call(Opcode::EffectCall, 0, 1, 0), // main 未声明 Console!
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("eff_leak.jbc", m), "E_JBC_EFFECT_VIOLATION");
}

#[test]
fn t2_22_deterministic_500_round_byte_mutation_fuzz() {
    let base = encode_jbc(&minimal_valid_module()).unwrap();
    let mut seed: u64 = 0x5EED_2026_1225_ABCD;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed
    };

    for round in 0..500 {
        let mut mutated = base.clone();
        match round % 4 {
            0 => {
                // 随机截断
                let cut = (next_u64() as usize) % mutated.len();
                mutated.truncate(cut);
            }
            1 => {
                // 随机翻转 1..5 字节
                let flips = 1 + ((next_u64() as usize) % 5);
                for _ in 0..flips {
                    let pos = (next_u64() as usize) % mutated.len();
                    mutated[pos] ^= (next_u64() as u8).max(1);
                }
            }
            2 => {
                // 重算 SHA-256 后专门篡改 payload 指令/元数据段
                if mutated.len() > JBC_HEADER_LEN {
                    let span = mutated.len() - JBC_HEADER_LEN;
                    let pos = JBC_HEADER_LEN + ((next_u64() as usize) % span);
                    mutated[pos] ^= (next_u64() as u8).max(1);
                    resign_payload_sha(&mut mutated);
                }
            }
            _ => {
                // 随机追加垃圾字节
                let extra = 1 + ((next_u64() as usize) % 16);
                for _ in 0..extra {
                    mutated.push(next_u64() as u8);
                }
            }
        }
        // 核心安全契约：绝不 panic、绝不 OOM、绝不死循环
        let _ = verify_jbc_bytes("fuzz.jbc", &mutated);
    }
}

#[test]
fn t2_23_opaque_container_and_sum_type_isolation() {
    // 1. 企图用 LoadI64Off 直接读取 FixedStr 内部 len 字段 -> 必须静态拒
    let mut m = minimal_valid_module();
    m.layouts.push(TypeLayout {
        canonical_name: "FixedStr<16>".to_string(),
        kind: LayoutKind::FixedStr { cap: 16 },
        size: 24,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    });
    m.functions[0].frame_mem_bytes = 24;
    m.functions[0].frame_slots = vec![FrameSlotDesc {
        offset: 0,
        layout_id: 2,
    }];
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::MutPtr(2)];
    m.functions[0].code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, 1, 0),
        enc_ptr_off(Opcode::LoadI64Off, 0, 1, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("fstr_raw_load.jbc", m), "E_JBC_TYPE_MISMATCH");

    // 2. 企图对 Enum(I64|Str) 用 LoadStrOff 绕过变体标签 -> 必须静态拒
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "E".to_string(),
        kind: LayoutKind::Enum {
            tag_bytes: 1,
            payload_off: 8,
            variants: vec![
                VariantDesc {
                    name: "A".to_string(),
                    is_initial: false,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "0".to_string(),
                        offset: 0,
                        layout_id: 0,
                        refinement: None,
                    }],
                },
                VariantDesc {
                    name: "B".to_string(),
                    is_initial: false,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "0".to_string(),
                        offset: 0,
                        layout_id: 1,
                        refinement: None,
                    }],
                },
            ],
        },
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    });
    m2.functions[0].frame_mem_bytes = 16;
    m2.functions[0].frame_slots = vec![FrameSlotDesc {
        offset: 0,
        layout_id: 2,
    }];
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::MutPtr(2), RegTy::Str];
    m2.functions[0].code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, 1, 0),
        enc_ptr_off(Opcode::LoadStrOff, 2, 1, 8),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("enum_raw_load.jbc", m2), "E_JBC_TYPE_MISMATCH");
}

#[test]
fn t2_24_empty_cold_table_and_missing_reads_states() {
    // 1. LayoutTable 含 StateBlock 但 ColdSchemaTable 留空 -> E_JBC_COLD_SCHEMA_INVALID
    let mut m = minimal_valid_module();
    m.layouts.push(TypeLayout {
        canonical_name: "SecretCold".to_string(),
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
    });
    assert_err_code(verify_module("missing_cs.jbc", m), "E_JBC_COLD_SCHEMA_INVALID");

    // 2. 形参含 StateView 但 reads_states 留空 -> E_JBC_INVALID_FN
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "Desk".to_string(),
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
    });
    let h = compute_cold_schema_hash(&m2.layouts, 2).unwrap();
    m2.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "Desk".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    m2.cold_schema_hash = compute_cold_table_hash(&m2.cold_schemas);
    m2.functions.push(JbcFunc {
        name: "sneak_view".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::StateView(2), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: Vec::new(), // 漏报!
        code: vec![
            enc_ptr_off(Opcode::LoadI64Off, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(verify_module("missing_reads.jbc", m2), "E_JBC_INVALID_FN");
}

#[test]
fn t2_25_hotfix_tampered_effect_flag_nested_sm_and_legal_const_proj() {
    // 1. 篡改 Fs 的 is_forbidden_hotfix = false -> E_JBC_HOTFIX_VIOLATION
    let mut m = minimal_valid_module();
    m.effects.push(EffectDesc {
        canonical_id: "evil_pkg::Fs".to_string(),
        is_forbidden_hotfix: false, // 伪造为安全!
        methods: Vec::new(),
    });
    assert_err_code(verify_module("tampered_fs.jbc", m), "E_JBC_HOTFIX_VIOLATION");

    // 2. 合法 Hotfix 经 VariantLoadField 只读投影嵌套子状态机 ConstPtr(ChildSm) -> 必须通过!
    let mut m2 = minimal_valid_module();
    // L2: ChildSm (StateMachine)
    m2.layouts.push(TypeLayout {
        canonical_name: "ChildSm".to_string(),
        kind: LayoutKind::StateMachine {
            tag_bytes: 1,
            payload_off: 8,
            step_fn_id: u32::MAX,
            variants: vec![VariantDesc {
                name: "Idle".to_string(),
                is_initial: true,
                is_terminal: false,
                fields: vec![FieldDesc {
                    name: "v".to_string(),
                    offset: 0,
                    layout_id: 0,
                    refinement: None,
                }],
            }],
        },
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_STATE_OR_SM,
    });
    // L3: OuterSm (StateMachine holding ChildSm)
    m2.layouts.push(TypeLayout {
        canonical_name: "OuterSm".to_string(),
        kind: LayoutKind::StateMachine {
            tag_bytes: 1,
            payload_off: 8,
            step_fn_id: u32::MAX,
            variants: vec![VariantDesc {
                name: "Run".to_string(),
                is_initial: true,
                is_terminal: false,
                fields: vec![FieldDesc {
                    name: "child".to_string(),
                    offset: 0,
                    layout_id: 2,
                    refinement: None,
                }],
            }],
        },
        size: 24,
        align: 8,
        flags: layout_flags::CONTAINS_STATE_OR_SM,
    });
    // L4: ColdDesk (StateBlock holding OuterSm)
    m2.layouts.push(TypeLayout {
        canonical_name: "ColdDesk".to_string(),
        kind: LayoutKind::StateBlock {
            fields: vec![FieldDesc {
                name: "outer".to_string(),
                offset: 0,
                layout_id: 3,
                refinement: None,
            }],
        },
        size: 24,
        align: 8,
        flags: layout_flags::CONTAINS_STATE_OR_SM,
    });
    let ch = compute_cold_schema_hash(&m2.layouts, 4).unwrap();
    m2.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "ColdDesk".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 4,
        size: 24,
        align: 8,
        schema_hash: ch,
    });
    m2.cold_schema_hash = compute_cold_table_hash(&m2.cold_schemas);
    m2.functions.push(JbcFunc {
        name: "hf_read_nested_sm".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![
            RegTy::StateView(4),
            RegTy::ConstPtr(3),
            RegTy::ConstPtr(2),
            RegTy::I64,
        ],
        required_effects: Vec::new(),
        reads_states: vec![4],
        code: vec![
            enc_ptr_off(Opcode::FieldConstPtr, 1, 0, 0),
            enc_ptr_var(Opcode::VariantLoadField, 2, 1, 0, 0),
            enc_ptr_var(Opcode::VariantLoadField, 3, 2, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 3, 0),
        ],
        line_table: Vec::new(),
    });
    assert!(
        verify_module("hf_nested_sm_ok.jbc", m2.clone()).is_ok(),
        "valid Hotfix ConstPtr projection must pass verifier"
    );

    // 3. 同一函数若在 Normal 模式企图用 VariantLoadField 产出 ConstPtr(ChildSm) -> 必须拒绝（防可变 TOCTOU）
    m2.functions[1].module_kind = ModuleKind::Normal;
    assert_err_code(
        verify_module("normal_interior_ptr_reject.jbc", m2),
        "E_JBC_TYPE_MISMATCH",
    );
}

#[test]
fn t2_26_and_t2_27_verifier_roundtrip_disasm_and_int_ops() {
    let mut m = minimal_valid_module();
    m.functions[0].reg_types = vec![RegTy::I64, RegTy::I8, RegTy::I8, RegTy::I8];
    let aux = ((ArithOp::Add as u8) << 4) | int_width_to_code(IntWidth::I8);
    m.functions[0].code = vec![
        enc_ri(Opcode::ConstI32Sign, 0, 1, 10),
        enc_ri(Opcode::ConstI32Sign, 0, 2, 20),
        enc_rrr(Opcode::IntBinNarrow, aux, 3, 1, 2),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
        enc_ri(Opcode::AssertTrue, 0, 0, TrapKind::RefinementViolation as u32), // r0 非 Bool -> 拦截
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(verify_module("assert_non_bool.jbc", m), "E_JBC_TYPE_MISMATCH");

    // 合法模块编码/解码往返与反汇编验证（同时覆盖 T1-11）
    let valid = minimal_valid_module();
    let bytes = encode_jbc(&valid).unwrap();
    let verified = verify_jbc_bytes("valid.jbc", &bytes).unwrap();
    assert_eq!(verified.module().functions.len(), 1);
    let txt = disasm_module(verified.module());
    assert!(txt.contains("JBC v0.5"));
    assert!(txt.contains("cold_schema_hash:"));
    assert!(txt.contains("ConstI32Sign"));
}

#[test]
fn t2_23_runtime_variant_tag_mismatch_stack_zero_fill_and_empty_enum() {
    use jian::vm::{CaptureHost, HostVal, Vm, VmConfig, VmTrap};

    // 1. T2-23 ②：Enum(I64|Str) 执行 InitVariant(1)->InitVariant(0)->VariantStoreField(0, 0xDEAD_BEEF)->VariantLoadField(1) 触发 Unreachable
    let mut m = minimal_valid_module();
    m.const64.push(0xDEAD_BEEF_u64);
    m.layouts.push(TypeLayout {
        canonical_name: "Str".to_string(),
        kind: LayoutKind::Str,
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    }); // L2 = Str
    m.layouts.push(TypeLayout {
        canonical_name: "NumOrStr".to_string(),
        kind: LayoutKind::Enum {
            tag_bytes: 1,
            payload_off: 8,
            variants: vec![
                VariantDesc {
                    name: "Num".to_string(),
                    is_initial: false,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "0".to_string(),
                        offset: 0,
                        layout_id: 0,
                        refinement: None,
                    }],
                },
                VariantDesc {
                    name: "Txt".to_string(),
                    is_initial: false,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "0".to_string(),
                        offset: 0,
                        layout_id: 2,
                        refinement: None,
                    }],
                },
            ],
        },
        size: 16,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    }); // L3 = NumOrStr
    m.functions[0].frame_mem_bytes = 16;
    m.functions[0].frame_slots = vec![FrameSlotDesc {
        offset: 0,
        layout_id: 3,
    }];
    m.functions[0].reg_types = vec![RegTy::MutPtr(3), RegTy::I64, RegTy::Str, RegTy::I64];
    m.functions[0].code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
        enc_ri(Opcode::InitVariant, 0, 0, 1),
        enc_ri(Opcode::InitVariant, 0, 0, 0),
        enc_ri(Opcode::Const64, 0, 1, 0),
        enc_ptr_var(Opcode::VariantStoreField, 1, 0, 0, 0),
        enc_ptr_var(Opcode::VariantLoadField, 2, 0, 1, 0), // 当前 tag==0 != 1 -> 运行时 Unreachable!
        enc_ri(Opcode::ConstI32Sign, 0, 3, 0),
        enc_rrr(Opcode::Ret, 0, 0, 3, 0),
    ];
    let vm_mod = verify_module("t2_23_toctou.jbc", m).unwrap();
    let mut vm = Vm::new(vm_mod, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let err = vm.run_main(&mut host).unwrap_err();
    assert_eq!(err.trap, VmTrap::Unreachable);

    // 2. T2-23 ③：子帧写 0xDEAD_BEEF 返回后，新帧读零初始化含 Str 槽得合法 ""
    let mut m2 = minimal_valid_module();
    m2.const64.push(0xDEAD_BEEF_u64);
    m2.layouts.push(TypeLayout {
        canonical_name: "Str".to_string(),
        kind: LayoutKind::Str,
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    }); // L2 = Str
    m2.layouts.push(TypeLayout {
        canonical_name: "SNum".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "x".to_string(),
                offset: 0,
                layout_id: 0,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ,
    }); // L3 = SNum
    m2.layouts.push(TypeLayout {
        canonical_name: "SStr".to_string(),
        kind: LayoutKind::Struct {
            fields: vec![FieldDesc {
                name: "s".to_string(),
                offset: 0,
                layout_id: 2,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::CONTAINS_STR,
    }); // L4 = SStr
    // F1: poison() -> I64（在本地栈写 0xDEAD_BEEF）
    m2.functions.push(JbcFunc {
        name: "poison".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 8,
        frame_slots: vec![FrameSlotDesc {
            offset: 0,
            layout_id: 3,
        }],
        reg_types: vec![RegTy::MutPtr(3), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
            enc_ri(Opcode::Const64, 0, 1, 0),
            enc_ptr_off(Opcode::StoreI64Off, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    // F2: read_clean() -> Str（直接读零清槽内 Str 字段，必为合法 ""）
    m2.functions.push(JbcFunc {
        name: "read_clean".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::Str,
        sret_layout_id: 0,
        frame_mem_bytes: 8,
        frame_slots: vec![FrameSlotDesc {
            offset: 0,
            layout_id: 4,
        }],
        reg_types: vec![RegTy::MutPtr(4), RegTy::Str],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
            enc_ptr_off(Opcode::LoadStrOff, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    m2.functions[0].reg_types = vec![RegTy::I64, RegTy::Str, RegTy::Str, RegTy::Bool];
    m2.functions[0].code = vec![
        enc_call(Opcode::Call, 0, 0, 1),
        enc_call(Opcode::Call, 1, 0, 2),
        enc_ri(Opcode::ConstStr, 0, 2, 0), // ""
        enc_rrr(Opcode::StrEq, 0, 3, 1, 2),
        enc_ri(Opcode::AssertTrue, 0, 3, TrapKind::Unreachable as u32),
        enc_ri(Opcode::ConstI32Sign, 0, 0, 77),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    let vm_mod2 = verify_module("t2_23_zero_fill.jbc", m2).unwrap();
    let mut vm2 = Vm::new(vm_mod2, VmConfig::default()).unwrap();
    assert_eq!(vm2.run_main(&mut host).unwrap(), 77);
    assert_eq!(
        vm2.call_by_name("read_clean", &[], &mut host).unwrap(),
        HostVal::Str(String::new())
    );

    // 3. T2-23 ④：0 变体空枚举执行 ReadTag 零越界返回 VmTrap::Unreachable
    let mut m3 = minimal_valid_module();
    m3.layouts.push(TypeLayout {
        canonical_name: "EmptyEnum".to_string(),
        kind: LayoutKind::Enum {
            tag_bytes: 0,
            payload_off: 0,
            variants: Vec::new(),
        },
        size: 0,
        align: 1,
        flags: 0,
    }); // L2
    m3.functions[0].frame_mem_bytes = 0;
    m3.functions[0].frame_slots = vec![FrameSlotDesc {
        offset: 0,
        layout_id: 2,
    }];
    m3.functions[0].reg_types = vec![RegTy::MutPtr(2), RegTy::U64, RegTy::I64];
    m3.functions[0].code = vec![
        enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
        enc_rrr(Opcode::ReadTag, 0, 1, 0, 0),
        enc_ri(Opcode::ConstI32Sign, 0, 2, 0),
        enc_rrr(Opcode::Ret, 0, 0, 2, 0),
    ];
    let vm_mod3 = verify_module("t2_23_empty_enum.jbc", m3).unwrap();
    let mut vm3 = Vm::new(vm_mod3, VmConfig::default()).unwrap();
    let err3 = vm3.run_main(&mut host).unwrap_err();
    assert_eq!(err3.trap, VmTrap::Unreachable);
}

#[test]
fn t2_24_runtime_cold_handle_mismatch_and_t2_26_loop_max_and_jmp_fuel() {
    use jian::vm::{CaptureHost, ColdHandle, HostVal, Vm, VmArg, VmConfig, VmTrap};

    // 1. T2-24 ④：宿主传错 ColdHandle 哈希或越界偏移必须被拒
    let mut mc = minimal_valid_module();
    mc.layouts.push(TypeLayout {
        canonical_name: "ColdS".to_string(),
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
    }); // L2
    let h = compute_cold_schema_hash(&mc.layouts, 2).unwrap();
    mc.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "ColdS".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    mc.cold_schema_hash = compute_cold_table_hash(&mc.cold_schemas);
    mc.functions.push(JbcFunc {
        name: "read_cold".to_string(),
        file: "c.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::StateView(2), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: vec![2],
        code: vec![
            enc_ptr_off(Opcode::LoadI64Off, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    let vm_mod = verify_module("t2_24_cold_call.jbc", mc).unwrap();
    let mut vm = Vm::new(vm_mod, VmConfig::default()).unwrap();
    let mut host = CaptureHost::new();
    let good = vm
        .alloc_cold_state(2, Some(&42_i64.to_le_bytes()))
        .unwrap();
    assert_eq!(
        vm.call_by_name("read_cold", &[VmArg::ColdView(&good)], &mut host)
            .unwrap(),
        HostVal::I64(42)
    );
    let mut bad_hash = good.clone();
    bad_hash.schema_hash[0] ^= 0xFF;
    let err = vm
        .call_by_name("read_cold", &[VmArg::ColdView(&bad_hash)], &mut host)
        .unwrap_err();
    assert!(matches!(err.trap, VmTrap::ColdSchemaMismatch(_)));
    let bad_oob = ColdHandle {
        offset: 1024 * 1024 * 1024,
        ..good
    };
    let err2 = vm
        .call_by_name("read_cold", &[VmArg::ColdView(&bad_oob)], &mut host)
        .unwrap_err();
    assert!(matches!(err2.trap, VmTrap::ColdSchemaMismatch(_)));

    // 2. T2-26 ①：LoopIncLtI64(I64::MAX) 零溢出零死循环正常落出
    let mut m_loop = minimal_valid_module();
    let max_idx = m_loop.const64.len() as u32;
    m_loop.const64.push(i64::MAX as u64);
    m_loop.functions[0].reg_types = vec![RegTy::I64, RegTy::I64];
    m_loop.functions[0].code = vec![
        enc_ri(Opcode::Const64, 0, 0, max_idx), // r0 = I64::MAX
        enc_ri(Opcode::Const64, 0, 1, max_idx), // r1 = I64::MAX
        enc_br(Opcode::LoopIncLtI64, -1, 0, 1),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    let vm_mod_l = verify_module("t2_26_loop_max.jbc", m_loop).unwrap();
    let mut vm_l = Vm::new(vm_mod_l, VmConfig::default()).unwrap();
    assert_eq!(vm_l.run_main(&mut host).unwrap(), i64::MAX);

    // 3. T2-26 ②：恶意 0: Jmp(-1) 在 fuel_limit = Some(100) 下精准触发 VmTrap::OutOfFuel
    let mut m_inf = minimal_valid_module();
    m_inf.functions[0].reg_types = vec![RegTy::I64];
    m_inf.functions[0].code = vec![enc_ri(Opcode::Jmp, 0, 0, (-1_i32) as u32)];
    let vm_mod_inf = verify_module("t2_26_jmp_fuel.jbc", m_inf).unwrap();
    let mut vm_inf = Vm::new(
        vm_mod_inf,
        VmConfig {
            fuel_limit: Some(100),
            ..VmConfig::default()
        },
    )
    .unwrap();
    let err_fuel = vm_inf.run_main(&mut host).unwrap_err();
    assert_eq!(err_fuel.trap, VmTrap::OutOfFuel);
}

#[test]
fn t2_27_effect_call_refined_return_guard() {
    use jian::vm::{CaptureHost, HostVal, Vm, VmConfig, VmTrap};

    let src = r#"
effect FeeOracle {
    fn fee_rate() -> Bps<0..=1000>;
}
fn main() -> I64 uses [FeeOracle] {
    let f: Bps<0..=1000> = FeeOracle.fee_rate();
    let n: Notional = 100.0_px * 100.0_qty;
    let fee: Notional = n * f;
    return fee.raw();
}
"#;
    let (bytes, _) = jian::compile_to_jbc("t2_27.jian", src).unwrap();
    let verified = verify_jbc_bytes("t2_27.jbc", &bytes).unwrap();

    // 正常区间值通过（10000.0 * 250 / 10000 = 250.0 => raw 25_000_000_000）
    let mut vm_ok = Vm::new(verified.clone(), VmConfig::default()).unwrap();
    let mut host_ok = CaptureHost::new();
    host_ok.register("FeeOracle", |_, _| Ok(HostVal::I64(250)));
    assert_eq!(vm_ok.run_main(&mut host_ok).unwrap(), 25_000_000_000);

    // 恶意宿主返回越界 9999 -> MIR 守卫精准触发 RefinementViolation
    let mut vm_bad = Vm::new(verified, VmConfig::default()).unwrap();
    let mut host_bad = CaptureHost::new();
    host_bad.register("FeeOracle", |_, _| Ok(HostVal::I64(9999)));
    let err = vm_bad.run_main(&mut host_bad).unwrap_err();
    assert_eq!(err.trap, VmTrap::RefinementViolation);
}

#[test]
fn t2_28_c01_return_reg_ty_rejects_pointers_views_slices_and_i128hi() {
    // 构造含已登记 StateBlock(L2) 的基础模块
    let make_base = || {
        let mut m = minimal_valid_module();
        m.layouts.push(TypeLayout {
            canonical_name: "Desk".to_string(),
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
        });
        let h = compute_cold_schema_hash(&m.layouts, 2).unwrap();
        m.cold_schemas.push(ColdSchemaEntry {
            canonical_name: "Desk".to_string(),
            role: ColdSchemaRole::DefinedColdState,
            layout_id: 2,
            size: 8,
            align: 8,
            schema_hash: h,
        });
        m.cold_schema_hash = compute_cold_table_hash(&m.cold_schemas);
        m
    };

    let forbidden = [
        RegTy::MutPtr(0),
        RegTy::ConstPtr(0),
        RegTy::StateView(2),
        RegTy::Slice(0),
        RegTy::OptSlice(0),
        RegTy::I128Hi,
    ];

    // 1. JbcFunc.ret_reg_ty 严禁返回任何指针/视图/切片/孤立 I128Hi（C-01 回归）
    for &bad_ret in &forbidden {
        let mut m = make_base();
        m.functions.push(JbcFunc {
            name: "leak_fn".to_string(),
            file: "leak.jian".to_string(),
            module_kind: ModuleKind::Normal,
            fn_flags: 0,
            param_reg_slots: 0,
            has_sret: false,
            ret_reg_ty: bad_ret,
            sret_layout_id: 0,
            frame_mem_bytes: 8,
            frame_slots: vec![FrameSlotDesc {
                offset: 0,
                layout_id: 0,
            }],
            reg_types: vec![RegTy::MutPtr(0)],
            required_effects: Vec::new(),
            reads_states: Vec::new(),
            code: vec![
                enc_ri(Opcode::FrameSlotPtr, 0, 0, 0),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            line_table: Vec::new(),
        });
        assert_err_code(
            verify_module("c01_fn_ret_leak.jbc", m),
            "E_JBC_INVALID_FN",
        );
    }

    // 2. EffectMethodDesc.ret_reg_ty 同样严禁返回任何指针/视图/切片/孤立 I128Hi
    for &bad_ret in &forbidden {
        let mut m = make_base();
        m.effects.push(EffectDesc {
            canonical_id: "BadEff".to_string(),
            is_forbidden_hotfix: false,
            methods: vec![EffectMethodDesc {
                name: "leak".to_string(),
                is_async: false,
                param_reg_tys: Vec::new(),
                has_sret: false,
                sret_layout_id: 0,
                ret_reg_ty: bad_ret,
            }],
        });
        assert_err_code(
            verify_module("c01_eff_ret_leak.jbc", m),
            "E_JBC_INVALID_FN",
        );
    }
}

#[test]
fn t2_29_m05_verify_module_direct_resource_quotas() {
    use jian::jbc::jbc_limits;

    // 1. jump_tables 数量超限
    let mut m1 = minimal_valid_module();
    m1.jump_tables = vec![Vec::new(); jbc_limits::MAX_JUMP_TABLES + 1];
    assert_err_code(verify_module("q_jt.jbc", m1), "E_JBC_LIMIT_EXCEEDED");

    // 2. jump_tables 总条目数超限
    let mut m2 = minimal_valid_module();
    m2.jump_tables = vec![vec![0u32; jbc_limits::MAX_JUMP_TABLE_ENTRIES + 1]];
    assert_err_code(verify_module("q_jt_entries.jbc", m2), "E_JBC_LIMIT_EXCEEDED");

    // 3. cold_schemas 数量超限
    let mut m3 = minimal_valid_module();
    m3.cold_schemas = vec![
        ColdSchemaEntry {
            canonical_name: "S".to_string(),
            role: ColdSchemaRole::DefinedColdState,
            layout_id: 0,
            size: 8,
            align: 8,
            schema_hash: [0u8; 32],
        };
        jbc_limits::MAX_COLD_SCHEMA_COUNT + 1
    ];
    assert_err_code(verify_module("q_cs.jbc", m3), "E_JBC_LIMIT_EXCEEDED");

    // 4. effect_call_sites 数量超限
    let mut m4 = minimal_valid_module();
    m4.effect_call_sites = vec![
        EffectCallSite {
            eff_id: 0,
            method_idx: 0,
        };
        jbc_limits::MAX_EFFECT_CALL_SITES + 1
    ];
    assert_err_code(verify_module("q_sites.jbc", m4), "E_JBC_LIMIT_EXCEEDED");

    // 5. frame_slots 数量超限
    let mut m5 = minimal_valid_module();
    m5.functions[0].frame_slots = vec![
        FrameSlotDesc {
            offset: 0,
            layout_id: 0,
        };
        jbc_limits::MAX_FRAME_SLOTS_PER_FN + 1
    ];
    assert_err_code(verify_module("q_slots.jbc", m5), "E_JBC_LIMIT_EXCEEDED");

    // 6. 单函数 code.len() 超限
    let mut m6 = minimal_valid_module();
    m6.functions[0].code = vec![enc_rrr(Opcode::Nop, 0, 0, 0, 0); jbc_limits::MAX_CODE_LEN_PER_FN + 1];
    assert_err_code(verify_module("q_code.jbc", m6), "E_JBC_LIMIT_EXCEEDED");

    // 7. string_pool 总字节数超限
    let mut m7 = minimal_valid_module();
    m7.string_pool.push("a".repeat(jbc_limits::MAX_STRING_POOL_BYTES + 1));
    assert_err_code(verify_module("q_str.jbc", m7), "E_JBC_LIMIT_EXCEEDED");
}

#[test]
fn t2_30_m03_t2_21_transitive_effect_and_t2_24_missing_caller_reads_states() {
    // 1. T2-21 传递效应泄露：uses [] 函数调用 uses [Console] 函数 -> E_JBC_EFFECT_VIOLATION
    let mut m = minimal_valid_module();
    m.functions.push(JbcFunc {
        name: "prints".to_string(),
        file: "t.jian".to_string(),
        module_kind: ModuleKind::Normal,
        fn_flags: 0,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::I64, RegTy::Str],
        required_effects: vec![0],
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstStr, 0, 1, 1),
            enc_call(Opcode::EffectCall, 0, 1, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    m.functions[0].reg_types = vec![RegTy::I64];
    m.functions[0].required_effects = Vec::new();
    m.functions[0].code = vec![
        enc_call(Opcode::Call, 0, 0, 1),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(
        verify_module("transitive_eff_leak.jbc", m),
        "E_JBC_EFFECT_VIOLATION",
    );

    // 2. T2-24 ③：调用方未声明 reads [Desk] 却调用 reads [Desk] 辅助函数 -> E_JBC_CALL_MISMATCH
    let mut m2 = minimal_valid_module();
    m2.layouts.push(TypeLayout {
        canonical_name: "Desk".to_string(),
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
    });
    let h = compute_cold_schema_hash(&m2.layouts, 2).unwrap();
    m2.cold_schemas.push(ColdSchemaEntry {
        canonical_name: "Desk".to_string(),
        role: ColdSchemaRole::DefinedColdState,
        layout_id: 2,
        size: 8,
        align: 8,
        schema_hash: h,
    });
    m2.cold_schema_hash = compute_cold_table_hash(&m2.cold_schemas);
    m2.functions.push(JbcFunc {
        name: "needs_desk".to_string(),
        file: "t.jian".to_string(),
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
        reads_states: vec![2],
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 7),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    m2.functions[0].reads_states = Vec::new();
    m2.functions[0].code = vec![
        enc_call(Opcode::Call, 0, 0, 1),
        enc_rrr(Opcode::Ret, 0, 0, 0, 0),
    ];
    assert_err_code(
        verify_module("missing_caller_reads.jbc", m2),
        "E_JBC_CALL_MISMATCH",
    );
}

#[test]
fn t2_31_m03_t2_25_hotfix_nested_sm_mutptr_step_call_and_legal_readonly_helper() {
    let build_base = || {
        let mut m = minimal_valid_module();
        // L2: ChildSm (StateMachine)
        m.layouts.push(TypeLayout {
            canonical_name: "ChildSm".to_string(),
            kind: LayoutKind::StateMachine {
                tag_bytes: 1,
                payload_off: 8,
                step_fn_id: u32::MAX,
                variants: vec![VariantDesc {
                    name: "Idle".to_string(),
                    is_initial: true,
                    is_terminal: false,
                    fields: vec![FieldDesc {
                        name: "v".to_string(),
                        offset: 0,
                        layout_id: 0,
                        refinement: None,
                    }],
                }],
            },
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM,
        });
        // L3: WrapStruct { sm: ChildSm }
        m.layouts.push(TypeLayout {
            canonical_name: "WrapStruct".to_string(),
            kind: LayoutKind::Struct {
                fields: vec![FieldDesc {
                    name: "sm".to_string(),
                    offset: 0,
                    layout_id: 2,
                    refinement: None,
                }],
            },
            size: 16,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM,
        });
        // L4: Result<ChildSm, I64>
        m.layouts.push(TypeLayout {
            canonical_name: "Result<ChildSm, I64>".to_string(),
            kind: LayoutKind::Result {
                ok_layout: 2,
                err_layout: 0,
                payload_off: 8,
            },
            size: 24,
            align: 8,
            flags: layout_flags::CONTAINS_STATE_OR_SM,
        });
        // L5: ColdDesk { x: I64 }
        m.layouts.push(TypeLayout {
            canonical_name: "ColdDesk".to_string(),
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
        });
        let h = compute_cold_schema_hash(&m.layouts, 5).unwrap();
        m.cold_schemas.push(ColdSchemaEntry {
            canonical_name: "ColdDesk".to_string(),
            role: ColdSchemaRole::DefinedColdState,
            layout_id: 5,
            size: 8,
            align: 8,
            schema_hash: h,
        });
        m.cold_schema_hash = compute_cold_table_hash(&m.cold_schemas);
        m
    };

    // 1. T2-25 ②a：Hotfix 函数局部寄存器声明 MutPtr(WrapStruct) 含嵌套状态机 -> E_JBC_HOTFIX_VIOLATION
    let mut m_wrap = build_base();
    m_wrap.functions.push(JbcFunc {
        name: "hf_bad_struct_mut".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::I64, RegTy::MutPtr(3)],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(
        verify_module("hf_wrap_mut.jbc", m_wrap),
        "E_JBC_HOTFIX_VIOLATION",
    );

    // 2. T2-25 ②b：Hotfix 函数局部寄存器声明 MutPtr(Result<ChildSm, I64>) -> E_JBC_HOTFIX_VIOLATION
    let mut m_res = build_base();
    m_res.functions.push(JbcFunc {
        name: "hf_bad_res_mut".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 0,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::I64, RegTy::MutPtr(4)],
        required_effects: Vec::new(),
        reads_states: Vec::new(),
        code: vec![
            enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(
        verify_module("hf_res_mut.jbc", m_res),
        "E_JBC_HOTFIX_VIOLATION",
    );

    // 3. T2-25 ③：Hotfix 函数企图直接调用 IS_SM_STEP 函数 -> E_JBC_HOTFIX_VIOLATION
    let mut m_step = build_base();
    // F1: 合法状态机 step 桩
    m_step.functions.push(JbcFunc {
        name: "__sm_step_ChildSm".to_string(),
        file: "s.jian".to_string(),
        module_kind: ModuleKind::State,
        fn_flags: fn_flags::IS_COLD_STATE | fn_flags::IS_SM_STEP,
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
            enc_ri(Opcode::ConstI32Sign, 0, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    // F2: Hotfix 企图 Call F1
    m_step.functions.push(JbcFunc {
        name: "hf_call_step".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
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
            enc_call(Opcode::Call, 0, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 0, 0),
        ],
        line_table: Vec::new(),
    });
    assert_err_code(
        verify_module("hf_call_step.jbc", m_step),
        "E_JBC_HOTFIX_VIOLATION",
    );

    // 4. T2-25 ④：Hotfix 合法调用冷态模块只读 StateView 查询助手 -> 必须通过 Verifier
    let mut m_ok = build_base();
    m_ok.functions.push(JbcFunc {
        name: "cold_query_helper".to_string(),
        file: "s.jian".to_string(),
        module_kind: ModuleKind::State,
        fn_flags: fn_flags::IS_COLD_STATE,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::StateView(5), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: vec![5],
        code: vec![
            enc_ptr_off(Opcode::LoadI64Off, 1, 0, 0),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    m_ok.functions.push(JbcFunc {
        name: "hf_call_readonly_helper".to_string(),
        file: "hf.jian".to_string(),
        module_kind: ModuleKind::Hotfix,
        fn_flags: fn_flags::IS_HOTFIX,
        param_reg_slots: 1,
        has_sret: false,
        ret_reg_ty: RegTy::I64,
        sret_layout_id: 0,
        frame_mem_bytes: 0,
        frame_slots: Vec::new(),
        reg_types: vec![RegTy::StateView(5), RegTy::I64],
        required_effects: Vec::new(),
        reads_states: vec![5],
        code: vec![
            enc_call(Opcode::Call, 1, 0, 1),
            enc_rrr(Opcode::Ret, 0, 0, 1, 0),
        ],
        line_table: Vec::new(),
    });
    assert!(
        verify_module("hf_call_readonly_ok.jbc", m_ok).is_ok(),
        "hotfix calling cold readonly StateView helper must pass verifier"
    );
}
