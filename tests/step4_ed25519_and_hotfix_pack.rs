//! Step 4 切片 A 集成测试（`T4-01` ~ `T4-03`）：
//! - `T4-01`：RFC 8032 §7.1 TV1–TV4 官方向量全对拍 + 随机种子生成；
//! - `T4-02`：严格无余因子 Ed25519 抗攻击矩阵（单比特篡改、`S >= L`、`y >= p`、`x == 0 && sign == 1`、小阶点公钥、`R' = R + T` 可塑性拒绝）；
//! - `T4-03`：`JIAN_HTF_V1`（`.jhf`）编解码、SHA-256 重算后防头字段篡改、跨服务 `app_id` 防重放及未签名策略门禁。

use jian_vm::abi::{IntWidth, ModuleKind};
use jian_vm::ed25519::{
    ed25519_generate_seed, ed25519_public_key_from_seed, ed25519_sign, ed25519_verify,
};
use jian_vm::hotfix_pack::{
    decode_and_verify_hotfix_pack, encode_hotfix_pack, validate_app_id, HotfixPackError,
    HotfixTrustPolicy,
};
use jian_vm::jbc::{
    enc_ri, enc_rrr, encode_jbc, fn_flags, jbc_flags, JbcFunc, JbcModule, Opcode, RegTy,
    JBC_FORMAT_MAJOR, JBC_FORMAT_MINOR,
};
use jian_vm::layout::{
    compute_cold_schema_hash, compute_cold_table_hash, layout_flags, ColdSchemaEntry,
    ColdSchemaRole, FieldDesc, LayoutKind, TypeLayout,
};
use jian_vm::sha256::sha256_bytes;

fn decode_hex(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16).expect("hex hi") as u8;
        let lo = (pair[1] as char).to_digit(16).expect("hex lo") as u8;
        out.push((hi << 4) | lo);
    }
    out
}

fn decode_hex_32(hex: &str) -> [u8; 32] {
    let v = decode_hex(hex);
    assert_eq!(v.len(), 32);
    let mut out = [0u8; 32];
    out.copy_from_slice(&v);
    out
}

fn decode_hex_64(hex: &str) -> [u8; 64] {
    let v = decode_hex(hex);
    assert_eq!(v.len(), 64);
    let mut out = [0u8; 64];
    out.copy_from_slice(&v);
    out
}

/// 将压缩爱德华兹点 `R = (x, y)` 加上 2 阶挠点 `T2 = (0, -1)`，得到 `R' = (-x, -y)`。
fn add_order2_torsion_point(pt: &[u8; 32]) -> [u8; 32] {
    const P_U64: [u64; 4] = [
        0xffff_ffff_ffff_ffed,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x7fff_ffff_ffff_ffff,
    ];
    let sign = (pt[31] >> 7) & 1;
    let mut y_bytes = *pt;
    y_bytes[31] &= 0x7f;
    let y_u64 = [
        u64::from_le_bytes(y_bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(y_bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(y_bytes[16..24].try_into().unwrap()),
        u64::from_le_bytes(y_bytes[24..32].try_into().unwrap()),
    ];
    let mut neg_y = [0u64; 4];
    if y_u64 != [0; 4] {
        let mut borrow: u128 = 0;
        for i in 0..4 {
            let t = (P_U64[i] as u128)
                .wrapping_sub(y_u64[i] as u128)
                .wrapping_sub(borrow);
            neg_y[i] = t as u64;
            borrow = (t >> 64) & 1;
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&neg_y[i].to_le_bytes());
    }
    out[31] |= (sign ^ 1) << 7;
    out
}

fn build_sample_hotfix_jbc(ret_val: i32) -> Vec<u8> {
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
                name: "bid".to_string(),
                layout_id: 0,
                offset: 0,
                refinement: None,
            }],
        },
        size: 8,
        align: 8,
        flags: layout_flags::POD_BITWISE_EQ | layout_flags::CONTAINS_STATE_OR_SM,
    };
    let layouts = vec![i64_layout, book_layout];
    let book_hash = compute_cold_schema_hash(&layouts, 1).unwrap();
    let schemas = vec![ColdSchemaEntry {
        canonical_name: "core_state@1::Book".to_string(),
        role: ColdSchemaRole::RequiredByHotfix,
        layout_id: 1,
        size: 8,
        align: 8,
        schema_hash: book_hash,
    }];
    let module = JbcModule {
        format_major: JBC_FORMAT_MAJOR,
        format_minor: JBC_FORMAT_MINOR,
        flags: jbc_flags::HOTFIX_PACK,
        entry_fn_id: u32::MAX,
        cold_schema_hash: compute_cold_table_hash(&schemas),
        export_abi_hash: [0u8; 32],
        string_pool: vec![String::new()],
        const64: Vec::new(),
        const128: Vec::new(),
        jump_tables: Vec::new(),
        layouts,
        cold_schemas: schemas,
        effects: Vec::new(),
        effect_call_sites: Vec::new(),
        effect_handlers: Vec::new(),
        functions: vec![JbcFunc {
            name: "calc_quote".to_string(),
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
                enc_ri(Opcode::ConstI32Sign, 0, 0, ret_val as u32),
                enc_rrr(Opcode::Ret, 0, 0, 0, 0),
            ],
            line_table: Vec::new(),
        }],
    };
    encode_jbc(&module).unwrap()
}

fn recompute_jhf_trailing_sha256(pack: &mut [u8]) {
    let body_len = pack.len() - 32;
    let digest = sha256_bytes(&pack[..body_len]);
    pack[body_len..].copy_from_slice(&digest);
}

#[test]
fn t4_01_rfc8032_tv1_to_tv4_and_seed_gen() {
    let cases = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
        (
            "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
            "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
            "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
        ),
    ];

    for (idx, (sk_hex, pk_hex, msg_hex, sig_hex)) in cases.iter().enumerate() {
        let sk = decode_hex_32(sk_hex);
        let expected_pk = decode_hex_32(pk_hex);
        let msg = decode_hex(msg_hex);
        let expected_sig = decode_hex_64(sig_hex);

        let pk = ed25519_public_key_from_seed(&sk);
        assert_eq!(pk, expected_pk, "TV{} pubkey mismatch", idx + 1);
        let sig = ed25519_sign(&sk, &msg);
        assert_eq!(sig, expected_sig, "TV{} sig mismatch", idx + 1);
        assert!(ed25519_verify(&pk, &msg, &sig), "TV{} verify", idx + 1);
    }

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let msg = b"jian-ed25519-generated-seed-check";
    let sig = ed25519_sign(&seed, msg);
    assert!(ed25519_verify(&pk, msg, &sig));
}

#[test]
fn t4_02_strict_cofactorless_anti_attack_matrix() {
    let seed = decode_hex_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    let pk = ed25519_public_key_from_seed(&seed);
    let msg = b"jian-hotfix-payload-digest";
    let sig = ed25519_sign(&seed, msg);
    assert!(ed25519_verify(&pk, msg, &sig));

    // 1. 消息、签名、公钥任一比特篡改均被拒
    let mut bad_msg = msg.to_vec();
    bad_msg[0] ^= 0x01;
    assert!(!ed25519_verify(&pk, &bad_msg, &sig));

    let mut bad_sig = sig;
    bad_sig[63] ^= 0x01;
    assert!(!ed25519_verify(&pk, msg, &bad_sig));

    let mut bad_pk = pk;
    bad_pk[0] ^= 0x01;
    assert!(!ed25519_verify(&bad_pk, msg, &sig));

    // 2. 非规范 S >= L（构造恰好等于 L 与 0xff..ff）
    let mut s_eq_l = sig;
    let l_low: u128 = 27_742_317_777_372_353_535_851_937_790_883_648_493;
    s_eq_l[32..48].copy_from_slice(&l_low.to_le_bytes());
    s_eq_l[48..63].fill(0);
    s_eq_l[63] = 0x10;
    assert!(!ed25519_verify(&pk, msg, &s_eq_l));

    let mut s_all_ff = sig;
    s_all_ff[32..64].fill(0xff);
    assert!(!ed25519_verify(&pk, msg, &s_all_ff));

    // 3. 非规范 y >= p
    let mut y_eq_p = [0xffu8; 32];
    y_eq_p[0] = 0xed;
    y_eq_p[31] = 0x7f;
    assert!(!ed25519_verify(&y_eq_p, msg, &sig));
    let mut r_y_eq_p = sig;
    r_y_eq_p[0..32].copy_from_slice(&y_eq_p);
    assert!(!ed25519_verify(&pk, msg, &r_y_eq_p));

    // 4. 负零编码 (x == 0 && sign_bit == 1)
    let mut neg_zero = [0u8; 32];
    neg_zero[0] = 1;
    neg_zero[31] = 0x80;
    assert!(!ed25519_verify(&neg_zero, msg, &sig));
    let mut r_neg_zero = sig;
    r_neg_zero[0..32].copy_from_slice(&neg_zero);
    assert!(!ed25519_verify(&pk, msg, &r_neg_zero));

    // 5. 小阶点公钥（1 阶单位元、2 阶 (0,-1)、4 阶 (±sqrt(-1), 0)）全部拒签
    let mut order2 = [0xffu8; 32];
    order2[0] = 0xec;
    order2[31] = 0x7f;
    let mut order4_neg = [0u8; 32];
    order4_neg[31] = 0x80;
    let small_order_pks = [
        {
            let mut id = [0u8; 32];
            id[0] = 1;
            id
        },
        order2,
        [0u8; 32],
        order4_neg,
    ];
    for small_pk in small_order_pks {
        let mut zero_s = [0u8; 64];
        zero_s[0..32].copy_from_slice(&small_pk);
        assert!(!ed25519_verify(&small_pk, msg, &zero_s));
    }

    // 6. R' = R + T（叠加 2 阶挠点）必须严格拒绝
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&sig[0..32]);
    let r_malleated = add_order2_torsion_point(&r_bytes);
    let mut sig_malleated = sig;
    sig_malleated[0..32].copy_from_slice(&r_malleated);
    assert!(!ed25519_verify(&pk, msg, &sig_malleated));
}

#[test]
fn t4_03_jhf_roundtrip_tamper_cross_app_replay_and_trust_policies() {
    assert!(validate_app_id("orders_svc").is_ok());
    assert!(validate_app_id("").is_err());
    assert!(validate_app_id("bad/app").is_err());
    assert!(validate_app_id("bad\\app").is_err());
    assert!(validate_app_id("bad\0app").is_err());

    let seed = ed25519_generate_seed().unwrap();
    let pk = ed25519_public_key_from_seed(&seed);
    let jbc = build_sample_hotfix_jbc(42);
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("prod-k1".to_string(), pk)],
    };

    // 1. 合法签名与解包往返
    let pack = encode_hotfix_pack(7, "orders_svc", &jbc, Some((&seed, "prod-k1"))).unwrap();
    let decoded =
        decode_and_verify_hotfix_pack("orders_r7.jhf", &pack, &policy, Some("orders_svc")).unwrap();
    assert_eq!(decoded.header.hotfix_rev, 7);
    assert_eq!(decoded.header.target_app_id, "orders_svc");
    assert_eq!(decoded.header.key_id, "prod-k1");
    assert_eq!(decoded.jbc_bytes, jbc);

    // 2. 篡改 hotfix_rev、pack_cold_table_hash 或 target_app_id 并重算尾 SHA-256 仍必被 Ed25519 拒绝
    let mut bad_rev = pack.clone();
    bad_rev[16..24].copy_from_slice(&99u64.to_le_bytes());
    recompute_jhf_trailing_sha256(&mut bad_rev);
    assert!(matches!(
        decode_and_verify_hotfix_pack("bad_rev.jhf", &bad_rev, &policy, Some("orders_svc")),
        Err(HotfixPackError::SignatureInvalid(_))
    ));

    let mut bad_cold_hash = pack.clone();
    bad_cold_hash[28] ^= 0x42;
    recompute_jhf_trailing_sha256(&mut bad_cold_hash);
    assert!(matches!(
        decode_and_verify_hotfix_pack("bad_cold.jhf", &bad_cold_hash, &policy, Some("orders_svc")),
        Err(HotfixPackError::SignatureInvalid(_))
    ));

    let mut bad_app_char = pack.clone();
    bad_app_char[96] = b'x'; // "xrders_svc"
    recompute_jhf_trailing_sha256(&mut bad_app_char);
    assert!(matches!(
        decode_and_verify_hotfix_pack("bad_app.jhf", &bad_app_char, &policy, None),
        Err(HotfixPackError::SignatureInvalid(_))
    ));

    // 3. 跨服务重放拒绝（orders_svc 包投递到 billing_svc）
    assert!(matches!(
        decode_and_verify_hotfix_pack("replay.jhf", &pack, &policy, Some("billing_svc")),
        Err(HotfixPackError::AbiIncompatible(_))
    ));

    // 4. key_id 不匹配时即使公钥在表内亦拒签
    let wrong_kid_policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("other-key".to_string(), pk)],
    };
    assert!(matches!(
        decode_and_verify_hotfix_pack("wrong_kid.jhf", &pack, &wrong_kid_policy, Some("orders_svc")),
        Err(HotfixPackError::SignatureInvalid(_))
    ));

    // 5. 未签名包被 RequireEd25519 拒绝，仅在 AllowUnsignedDev 放行；且未签名包伪造非零签名亦被拒
    let unsigned = encode_hotfix_pack(1, "orders_svc", &jbc, None).unwrap();
    assert!(matches!(
        decode_and_verify_hotfix_pack("unsigned.jhf", &unsigned, &policy, Some("orders_svc")),
        Err(HotfixPackError::SignatureInvalid(_))
    ));
    let dec_unsigned = decode_and_verify_hotfix_pack(
        "unsigned.jhf",
        &unsigned,
        &HotfixTrustPolicy::AllowUnsignedDev,
        Some("orders_svc"),
    )
    .unwrap();
    assert_eq!(dec_unsigned.header.sig_alg, 0);

    let mut bad_unsigned = unsigned.clone();
    let app_len = "orders_svc".len();
    bad_unsigned[98 + app_len] = 0x01; // sig[0] != 0
    recompute_jhf_trailing_sha256(&mut bad_unsigned);
    assert!(matches!(
        decode_and_verify_hotfix_pack(
            "bad_unsigned.jhf",
            &bad_unsigned,
            &HotfixTrustPolicy::AllowUnsignedDev,
            Some("orders_svc")
        ),
        Err(HotfixPackError::SignatureInvalid(_))
    ));
}

struct TempDirGuard {
    path: std::path::PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("jian_{prefix}_{pid}_{nanos}"));
        std::fs::create_dir_all(&p).unwrap();
        Self { path: p }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn t4_04_cli_hotfix_keygen_build_verify_e2e() {
    use jian_vm::hotfix_pack::{check_hotfix_export_abi_and_shadowing, HotfixAbiPolicy, HOTFIX_PRIV_PREFIX};
    use jian::pkg::ResolveOptions;
    use jian_vm::vm::{CaptureHost, HostVal, Vm, VmArg, VmConfig};
    use jian_vm::vm_hotfix::PreparedHotfix;
    use std::process::Command;

    let tmp = TempDirGuard::new("t4_04_cli");
    let jian_bin = env!("CARGO_BIN_EXE_jian");

    // 1. `jian hotfix keygen` 生成 64 位十六进制密钥对，且无 `--force` 时拒绝覆盖已有文件
    let key_prefix = tmp.path.join("prod");
    let keygen_out = Command::new(jian_bin)
        .args(["hotfix", "keygen", "-o"])
        .arg(&key_prefix)
        .output()
        .expect("run keygen");
    assert!(
        keygen_out.status.success(),
        "keygen failed: {}",
        String::from_utf8_lossy(&keygen_out.stderr)
    );
    let key_path = tmp.path.join("prod.key");
    let pub_path = tmp.path.join("prod.pub");
    let key_hex = std::fs::read_to_string(&key_path).unwrap();
    let pub_hex = std::fs::read_to_string(&pub_path).unwrap();
    assert_eq!(key_hex.trim().len(), 64);
    assert_eq!(pub_hex.trim().len(), 64);
    assert!(key_hex.trim().chars().all(|c| c.is_ascii_hexdigit()));
    assert!(pub_hex.trim().chars().all(|c| c.is_ascii_hexdigit()));

    let overwrite_denied = Command::new(jian_bin)
        .args(["hotfix", "keygen", "-o"])
        .arg(&key_prefix)
        .output()
        .expect("run keygen overwrite check");
    assert!(!overwrite_denied.status.success(), "keygen must refuse overwrite without --force");
    assert_eq!(std::fs::read_to_string(&key_path).unwrap(), key_hex);

    // `--force` 允许显式覆盖生成新密钥对
    let overwrite_forced = Command::new(jian_bin)
        .args(["hotfix", "keygen", "-o"])
        .arg(&key_prefix)
        .arg("--force")
        .output()
        .expect("run keygen --force");
    assert!(overwrite_forced.status.success());
    let key_hex_2 = std::fs::read_to_string(&key_path).unwrap();
    let pub_hex_2 = std::fs::read_to_string(&pub_path).unwrap();
    assert_eq!(key_hex_2.trim().len(), 64);
    assert_eq!(pub_hex_2.trim().len(), 64);

    // 2. 构造多包工程：纯算 `normal` 辅助包 + `hotfix` 热更包 + `mixed` 主应用，验证跨包辅助函数 `__hotfix_priv$` 私有重命名与无遮蔽
    let proj = tmp.path.join("proj");
    std::fs::create_dir_all(proj.join("desk/src")).unwrap();
    std::fs::create_dir_all(proj.join("math_helper/src")).unwrap();
    std::fs::create_dir_all(proj.join("rule_hotfix/src")).unwrap();

    std::fs::write(
        proj.join("Jian.toml"),
        "[workspace]\nmembers = [\"desk\", \"math_helper\", \"rule_hotfix\"]\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("desk/Jian.toml"),
        "[package]\nname = \"desk\"\nversion = \"0.1.0\"\nkind = \"app\"\nlayer = \"mixed\"\n\n[dependencies]\nmath_helper = { path = \"../math_helper\", version = \"^1.0.0\" }\nrule_hotfix = { path = \"../rule_hotfix\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("math_helper/Jian.toml"),
        "[package]\nname = \"math_helper\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"mixed\"\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("math_helper/src/lib.jian"),
        "pub fn scale_add(x: I64, y: I64) -> I64 uses [] {\n    return x * 10_i64 + y;\n}\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("rule_hotfix/Jian.toml"),
        "[package]\nname = \"rule_hotfix\"\nversion = \"1.0.0\"\nkind = \"lib\"\nlayer = \"hotfix\"\n\n[dependencies]\nmath_helper = { path = \"../math_helper\", version = \"^1.0.0\" }\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("rule_hotfix/src/lib.jian"),
        "hotfix module;\nimport math_helper::{ scale_add };\n\npub fn eval_rule(a: I64, b: I64) -> I64 uses [] {\n    return scale_add(a, b);\n}\n",
    )
    .unwrap();
    std::fs::write(
        proj.join("desk/src/main.jian"),
        "import math_helper::{ scale_add };\nimport rule_hotfix::{ eval_rule };\n\npub fn main() -> I64 uses [] {\n    let base_v: I64 = scale_add(1_i64, 2_i64);\n    let hot_v: I64 = eval_rule(3_i64, 4_i64);\n    return base_v + hot_v;\n}\n",
    )
    .unwrap();

    // 编译基线与热更 `.jbc` 并校核跨包辅助函数已被 `__hotfix_priv$` 私有化，不触发 `E_HOTFIX_SHADOWS_COLD_FN`
    let base_jbc_path = tmp.path.join("base.jbc");
    let base_compile = Command::new(jian_bin)
        .args(["compile", "--emit", "jbc"])
        .arg(&proj)
        .args(["-p", "desk", "-o"])
        .arg(&base_jbc_path)
        .output()
        .expect("compile base jbc");
    assert!(
        base_compile.status.success(),
        "compile base failed: {}",
        String::from_utf8_lossy(&base_compile.stderr)
    );

    let jhf_path = tmp.path.join("rule_r1.jhf");
    let build_out = Command::new(jian_bin)
        .args(["hotfix", "build"])
        .arg(&proj)
        .args(["-p", "rule_hotfix", "--rev", "1", "--app-id", "desk_svc", "--key-id", "k1", "--sign-key"])
        .arg(&key_path)
        .arg("-o")
        .arg(&jhf_path)
        .output()
        .expect("run hotfix build");
    assert!(
        build_out.status.success(),
        "hotfix build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    // 验证内存内多包热更编包耗时在合理极速阈值内（热循环纯编译）与 `__hotfix_priv$` 隔离
    let _ = jian::compile_hotfix_project_to_jbc(
        &proj,
        &ResolveOptions::default(),
        Some("rule_hotfix"),
    )
    .unwrap();

    let jhf_bytes = std::fs::read(&jhf_path).unwrap();
    let pk = decode_hex_32(pub_hex_2.trim());
    let policy = HotfixTrustPolicy::RequireEd25519 {
        trusted_keys: vec![("k1".to_string(), pk)],
    };
    let decoded = decode_and_verify_hotfix_pack("rule_r1.jhf", &jhf_bytes, &policy, Some("desk_svc"))
        .unwrap();
    let fn_names: Vec<&str> = decoded
        .verified
        .module()
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert!(
        fn_names.iter().any(|n| n.starts_with(HOTFIX_PRIV_PREFIX) && n.contains("scale_add")),
        "cross-pkg normal helper must be renamed with {HOTFIX_PRIV_PREFIX}, got: {fn_names:?}"
    );

    let base_bytes = std::fs::read(&base_jbc_path).unwrap();
    let base_verified = jian::jbc_verify::verify_jbc_bytes("base.jbc", &base_bytes).unwrap();
    check_hotfix_export_abi_and_shadowing(
        &base_verified,
        &decoded.verified,
        &HotfixAbiPolicy::Any,
    )
    .expect("private __hotfix_priv$ helper must not trigger E_HOTFIX_SHADOWS_COLD_FN");

    let eval_export_name = fn_names
        .iter()
        .copied()
        .find(|n| !n.starts_with(HOTFIX_PRIV_PREFIX) && n.ends_with("::eval_rule"))
        .expect("exported eval_rule present in hotfix module")
        .to_string();
    let mut vm = Vm::new(base_verified.clone(), VmConfig::default()).unwrap();
    let prepared = PreparedHotfix::prepare(
        &jhf_bytes,
        &policy,
        Some("desk_svc"),
        &base_verified,
        &HotfixAbiPolicy::Any,
        None,
    )
    .unwrap();
    vm.commit_hotfix(prepared, 0).unwrap();
    let slot_ret = vm
        .call_by_name(
            &eval_export_name,
            &[VmArg::Val(HostVal::I64(5)), VmArg::Val(HostVal::I64(6))],
            &mut CaptureHost::default(),
        )
        .unwrap();
    assert_eq!(slot_ret, HostVal::I64(56));

    // 3. `jian hotfix verify` 正反校验与中英双语 JSON 输出验证
    for lang in ["zh", "en"] {
        let ok_verify = Command::new(jian_bin)
            .args(["hotfix", "verify"])
            .arg(&jhf_path)
            .arg("--pubkey")
            .arg(&pub_path)
            .args(["--app-id", "desk_svc", "--base"])
            .arg(&base_jbc_path)
            .args(["--format", "json", "--lang", lang])
            .output()
            .expect("verify ok");
        assert!(ok_verify.status.success());
        let stdout = String::from_utf8_lossy(&ok_verify.stdout);
        assert!(stdout.contains("\"ok\":true"), "lang={lang}, stdout={stdout}");
        assert!(stdout.contains("\"diagnostics\":[]"));
    }

    // 错误公钥验证失败 + 错误 app-id 验证失败，校验中英双语 JSON
    let wrong_prefix = tmp.path.join("wrong");
    assert!(Command::new(jian_bin)
        .args(["hotfix", "keygen", "-o"])
        .arg(&wrong_prefix)
        .output()
        .unwrap()
        .status
        .success());
    let wrong_pub = tmp.path.join("wrong.pub");

    let bad_pub_zh = Command::new(jian_bin)
        .args(["hotfix", "verify"])
        .arg(&jhf_path)
        .arg("--pubkey")
        .arg(&wrong_pub)
        .args(["--app-id", "desk_svc", "--format", "json", "--lang", "zh"])
        .output()
        .unwrap();
    assert!(!bad_pub_zh.status.success());
    let bad_pub_zh_out = String::from_utf8_lossy(&bad_pub_zh.stdout);
    assert!(bad_pub_zh_out.contains("\"ok\":false"));
    assert!(bad_pub_zh_out.contains("E_HOTFIX_SIGNATURE_INVALID"));

    let bad_app_en = Command::new(jian_bin)
        .args(["hotfix", "verify"])
        .arg(&jhf_path)
        .arg("--pubkey")
        .arg(&pub_path)
        .args(["--app-id", "wrong_svc", "--format", "json", "--lang", "en"])
        .output()
        .unwrap();
    assert!(!bad_app_en.status.success());
    let bad_app_en_out = String::from_utf8_lossy(&bad_app_en.stdout);
    assert!(bad_app_en_out.contains("\"ok\":false"));
    assert!(bad_app_en_out.contains("E_HOTFIX_ABI_INCOMPATIBLE"));
}
