//! v0.4.0 核心覆盖率加固套件（`jian-jit` 专卷）：
//! 覆盖跨平台 ELF / COFF 目标文件纯安全审计与篡改拒绝、重定位算术与溢出边界、
//! `JIAN_AOT_V1` 编解码与指纹绑定、`AotEngine`、`BgCompileHandle`、`JitSmokeEngine`
//! 以及 Tier-1 运行时桥接辅助（`rt_helpers` / `vm_jit_bridge`）全指令实测。

use jian_core::compile_to_jbc;
use jian_jit::abi_ctx::{
    is_jit_eligible, jit_code_to_vm_trap, trap_kind_to_jit_code, vm_trap_to_jit_code,
    TRAP_COLD_SCHEMA_MISMATCH, TRAP_CORO_POOL_EXHAUSTED, TRAP_DIV_BY_ZERO,
    TRAP_ENSURES_VIOLATION, TRAP_FIXED_OVERFLOW, TRAP_HOST_ERROR, TRAP_INDEX_OUT_OF_BOUNDS,
    TRAP_INT_OVERFLOW, TRAP_OUT_OF_FUEL, TRAP_REFINEMENT_VIOLATION, TRAP_REQUIRES_VIOLATION,
    TRAP_STACK_OVERFLOW, TRAP_UNREACHABLE,
};
use jian_jit::aot::{build_aot_isa_for_triple, AotCompiler, AotEngine};
use jian_jit::aot_format::{
    decode_aot_artifact, encode_aot_artifact, AotArtifact, AotTargetArch, AotTargetOs,
    CompiledFnRecord, JIAN_AOT_ABI_VERSION, JIAN_AOT_MAGIC,
};
use jian_jit::aot_obj::{
    apply_relocations_to_buffer, validate_aot_object_bytes, ValidatedReloc, ValidatedRelocKind,
};
use jian_jit::bg_compile::BgCompileHandle;
use jian_jit::{
    is_smoke_jit_eligible, CraneliftJitEngine, JitCompileError, JitSmokeEngine,
};
use jian_vm::jbc::{decode_jbc, encode_jbc, TrapKind};
use jian_vm::jbc_verify::{verify_jbc_bytes, VerifiedModule};
use jian_vm::jit_hook::{ExecutionTier, FnCompileState, NativePcSpan, Tier1Engine};
use jian_vm::sha256::sha256_bytes;
use jian_vm::vm::{
    marshal_cold_host_val_for_layouts, AsyncEffectOutcome, AsyncHost, CaptureHost, CoroStep,
    HostHandler, HostVal, Vm, VmArg, VmConfig, VmTrap,
};

fn compile_verified(src: &str) -> (Vec<u8>, VerifiedModule) {
    let (jbc_bytes, _) = compile_to_jbc("jit_hardening.jian", src).unwrap_or_else(|ds| {
        panic!(
            "compile_to_jbc failed: {:?}",
            ds.iter().map(|d| &d.code).collect::<Vec<_>>()
        )
    });
    let verified = verify_jbc_bytes("jit_hardening.jian", &jbc_bytes).expect("verify jbc");
    (jbc_bytes, verified)
}

fn resign_aot(raw: &mut [u8]) {
    let body_len = raw.len() - 32;
    let d = sha256_bytes(&raw[..body_len]);
    raw[body_len..].copy_from_slice(&d);
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

/// 辅助异步宿主：支持按次数返回 Pending 后再由外部 resume。
struct StepAsyncHost {
    pending_budget: usize,
    next_token: u64,
    sync_calls: usize,
}

impl StepAsyncHost {
    fn new(pending_budget: usize) -> Self {
        Self {
            pending_budget,
            next_token: 100,
            sync_calls: 0,
        }
    }
}

impl HostHandler for StepAsyncHost {
    fn call_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<HostVal, String> {
        self.sync_calls += 1;
        match (effect_id, method) {
            ("Console", "print" | "println") => Ok(HostVal::I64(0)),
            ("HostIO", "echo") => match args.first() {
                Some(HostVal::I64(v)) => Ok(HostVal::I64(v + 7)),
                _ => Err("bad arg".to_string()),
            },
            ("HostIO", "fail_now") => Err("intentional host failure".to_string()),
            _ => Err(format!("unexpected sync effect {effect_id}.{method}")),
        }
    }
}

impl AsyncHost for StepAsyncHost {
    fn call_async_effect(
        &mut self,
        effect_id: &str,
        method: &str,
        args: &[HostVal],
    ) -> Result<AsyncEffectOutcome, String> {
        if effect_id == "AsyncIO" && method == "fetch" {
            if self.pending_budget > 0 {
                self.pending_budget -= 1;
                let tok = self.next_token;
                self.next_token += 1;
                return Ok(AsyncEffectOutcome::Pending(tok));
            }
            let x = match args.first() {
                Some(HostVal::I64(v)) => *v,
                _ => 0,
            };
            return Ok(AsyncEffectOutcome::Ready(HostVal::I64(x * 3)));
        }
        Err(format!("unexpected async effect {effect_id}.{method}"))
    }
}

/// 1. 跨目标 ELF & COFF 真实目标文件审计、篡改矩阵与全部重定位变体算术核实测。
#[test]
fn jit_aot_01_cross_target_elf_and_coff_validation_and_mutation_matrix() {
    let src = r#"
effect AsyncIO {
    async fn fetch(x: I64) -> I64;
}

fn helper(a: I64, b: I64) -> I64 uses [] {
    let mut acc: I64 = a;
    for i in 0..b {
        acc = acc + i;
    }
    return acc;
}

pub fn entry_sync(n: I64) -> I64 uses [] {
    let x: I64 = helper(10, n);
    let y: I64 = helper(x, 4);
    return y;
}

pub async fn entry_async(x: I64) -> I64 uses [AsyncIO] {
    let a: I64 = await AsyncIO.fetch(x);
    let b: I64 = helper(a, 5);
    return b;
}

pub fn main() -> I64 uses [] {
    return entry_sync(5);
}
"#;
    let (jbc_bytes, verified) = compile_verified(src);
    let jbc_sha = sha256_bytes(&jbc_bytes);

    // 1.1 不支持的架构三元组必报错（使用合法三元组避免 Cranelift parser panic）
    assert!(build_aot_isa_for_triple("wasm32-unknown-unknown").is_err());

    // 1.2 双平台目标同时编译（无论当前运行在 Linux 还是 Windows，均同时实测 ELF 与 COFF 路径）
    let elf_isa = build_aot_isa_for_triple("x86_64-unknown-linux-gnu").expect("elf isa");
    let elf_art = AotCompiler::compile_module_for_target(
        &verified,
        jbc_sha,
        elf_isa,
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
    )
    .expect("compile elf aot");
    let elf_plan = validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &elf_art.compiled_fns,
    )
    .expect("validate real elf");
    assert!(!elf_plan.image_bytes.is_empty());
    assert_eq!(elf_plan.functions.len(), elf_art.compiled_fns.len());

    let coff_isa = build_aot_isa_for_triple("x86_64-pc-windows-msvc").expect("coff isa");
    let coff_art = AotCompiler::compile_module_for_target(
        &verified,
        jbc_sha,
        coff_isa,
        AotTargetArch::X86_64,
        AotTargetOs::Windows,
    )
    .expect("compile coff aot");
    let coff_plan = validate_aot_object_bytes(
        &coff_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Windows,
        &coff_art.compiled_fns,
    )
    .expect("validate real coff");
    assert!(!coff_plan.image_bytes.is_empty());
    assert_eq!(coff_plan.functions.len(), coff_art.compiled_fns.len());

    // 1.3 基础拒绝矩阵：过短、不支持架构/OS、格式不匹配、非法字节、缺失符号、code_len 越界、区间重叠
    assert!(validate_aot_object_bytes(
        &[0u8; 16],
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &elf_art.compiled_fns
    )
    .is_err());
    assert!(validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::Aarch64,
        AotTargetOs::Linux,
        &elf_art.compiled_fns
    )
    .is_err());
    assert!(validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Macos,
        &elf_art.compiled_fns
    )
    .is_err());
    assert!(validate_aot_object_bytes(
        &[0xCCu8; 128],
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &elf_art.compiled_fns
    )
    .is_err());
    // ELF 传给 Windows / COFF 传给 Linux 必拒绝格式不匹配
    assert!(validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Windows,
        &elf_art.compiled_fns
    )
    .is_err());
    assert!(validate_aot_object_bytes(
        &coff_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &coff_art.compiled_fns
    )
    .is_err());

    // 缺失符号
    let mut missing_sym = elf_art.compiled_fns.clone();
    missing_sym[0].sym_name = "no_such_symbol".to_string();
    assert!(validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &missing_sym
    )
    .is_err());

    // code_len 超过节区长度
    let mut bad_len = elf_art.compiled_fns.clone();
    bad_len[0].code_len = u32::MAX - 1;
    assert!(validate_aot_object_bytes(
        &elf_art.obj_bytes,
        AotTargetArch::X86_64,
        AotTargetOs::Linux,
        &bad_len
    )
    .is_err());

    // 区间重叠（将两个记录映射到同一符号名且 code_len > 0）
    if elf_art.compiled_fns.len() >= 2 {
        let mut overlap = elf_art.compiled_fns.clone();
        overlap[1].sym_name = overlap[0].sym_name.clone();
        overlap[1].code_len = overlap[0].code_len;
        assert!(validate_aot_object_bytes(
            &elf_art.obj_bytes,
            AotTargetArch::X86_64,
            AotTargetOs::Linux,
            &overlap
        )
        .is_err());
    }

    // 1.4 篡改真实 ELF64 字节：触发架构拒绝、sh_addr != 0、SHF_WRITE 可写节、未定义外部符号、越界符号、非法重定位类型
    {
        // 非 x86_64 架构（e_machine = 183 = AArch64）
        let mut bad_arch = elf_art.obj_bytes.clone();
        bad_arch[18..20].copy_from_slice(&183u16.to_le_bytes());
        assert!(validate_aot_object_bytes(
            &bad_arch,
            AotTargetArch::X86_64,
            AotTargetOs::Linux,
            &elf_art.compiled_fns
        )
        .is_err());

        let shoff = read_u64_le(&elf_art.obj_bytes, 40) as usize;
        let shentsize = read_u16_le(&elf_art.obj_bytes, 58) as usize;
        let shnum = read_u16_le(&elf_art.obj_bytes, 60) as usize;

        // 定位 .text（SHT_PROGBITS=1 且含 SHF_EXECINSTR=4）、SHT_SYMTAB=2 与 SHT_RELA=4
        let mut text_sh_idx = None;
        let mut symtab_sh_idx = None;
        let mut rela_sh_idx = None;
        for idx in 0..shnum {
            let off = shoff + idx * shentsize;
            let sh_type = read_u32_le(&elf_art.obj_bytes, off + 4);
            let sh_flags = read_u64_le(&elf_art.obj_bytes, off + 8);
            if sh_type == 1 && (sh_flags & 0x4) != 0 && text_sh_idx.is_none() {
                text_sh_idx = Some(idx);
            } else if sh_type == 2 && symtab_sh_idx.is_none() {
                symtab_sh_idx = Some(idx);
            } else if sh_type == 4 && rela_sh_idx.is_none() {
                rela_sh_idx = Some(idx);
            }
        }

        if let Some(ti) = text_sh_idx {
            let off = shoff + ti * shentsize;
            // 给 .text 加上 SHF_WRITE -> 拒绝可写节
            let mut writable = elf_art.obj_bytes.clone();
            let f = read_u64_le(&writable, off + 8) | 0x1;
            writable[off + 8..off + 16].copy_from_slice(&f.to_le_bytes());
            assert!(validate_aot_object_bytes(
                &writable,
                AotTargetArch::X86_64,
                AotTargetOs::Linux,
                &elf_art.compiled_fns
            )
            .is_err());

            // 给 .text 设置非零 sh_addr -> 拒绝非零基址
            let mut nonzero_addr = elf_art.obj_bytes.clone();
            nonzero_addr[off + 16..off + 24].copy_from_slice(&0x1000u64.to_le_bytes());
            assert!(validate_aot_object_bytes(
                &nonzero_addr,
                AotTargetArch::X86_64,
                AotTargetOs::Linux,
                &elf_art.compiled_fns
            )
            .is_err());

            // 伪造非幂对齐 sh_addralign = 24
            let mut bad_align = elf_art.obj_bytes.clone();
            bad_align[off + 48..off + 56].copy_from_slice(&24u64.to_le_bytes());
            assert!(validate_aot_object_bytes(
                &bad_align,
                AotTargetArch::X86_64,
                AotTargetOs::Linux,
                &elf_art.compiled_fns
            )
            .is_err());
        }

        if let Some(si) = symtab_sh_idx {
            let soff = shoff + si * shentsize;
            let sym_file_off = read_u64_le(&elf_art.obj_bytes, soff + 24) as usize;
            let sym_size = read_u64_le(&elf_art.obj_bytes, soff + 32) as usize;
            let sym_entsize = read_u64_le(&elf_art.obj_bytes, soff + 56) as usize;
            if sym_entsize == 24 && sym_size >= 48 {
                // 找一个已定义的非空代码符号
                let count = sym_size / 24;
                let mut found_named = Vec::new();
                for k in 1..count {
                    let e = sym_file_off + k * 24;
                    let st_name = read_u32_le(&elf_art.obj_bytes, e);
                    let st_shndx = read_u16_le(&elf_art.obj_bytes, e + 6);
                    if st_name != 0 && st_shndx != 0 && st_shndx < 0xFF00 {
                        found_named.push(e);
                    }
                }
                if let Some(&e0) = found_named.first() {
                    // 改为 SHN_UNDEF (0) -> 拒绝外部未定义符号
                    let mut undef = elf_art.obj_bytes.clone();
                    undef[e0 + 6..e0 + 8].copy_from_slice(&0u16.to_le_bytes());
                    assert!(validate_aot_object_bytes(
                        &undef,
                        AotTargetArch::X86_64,
                        AotTargetOs::Linux,
                        &elf_art.compiled_fns
                    )
                    .is_err());

                    // 改为越界 st_value -> 拒绝符号偏移越界
                    let mut oob_sym = elf_art.obj_bytes.clone();
                    oob_sym[e0 + 8..e0 + 16].copy_from_slice(&0x00FF_FFFFu64.to_le_bytes());
                    assert!(validate_aot_object_bytes(
                        &oob_sym,
                        AotTargetArch::X86_64,
                        AotTargetOs::Linux,
                        &elf_art.compiled_fns
                    )
                    .is_err());
                }
                if found_named.len() >= 2 {
                    // 两个代码符号改为相同 st_name -> 拒绝重复符号
                    let mut dup_sym = elf_art.obj_bytes.clone();
                    let name0 = read_u32_le(&dup_sym, found_named[0]);
                    dup_sym[found_named[1]..found_named[1] + 4]
                        .copy_from_slice(&name0.to_le_bytes());
                    assert!(validate_aot_object_bytes(
                        &dup_sym,
                        AotTargetArch::X86_64,
                        AotTargetOs::Linux,
                        &elf_art.compiled_fns
                    )
                    .is_err());
                }
            }
        }

        if let Some(ri) = rela_sh_idx {
            let roff = shoff + ri * shentsize;
            let rela_file_off = read_u64_le(&elf_art.obj_bytes, roff + 24) as usize;
            let rela_size = read_u64_le(&elf_art.obj_bytes, roff + 32) as usize;
            if rela_size >= 24 {
                // 篡改重定位类型为 R_X86_64_GOTPCREL (9) -> 拒绝非法 ELF 重定位
                let mut bad_reloc = elf_art.obj_bytes.clone();
                let r_info = read_u64_le(&bad_reloc, rela_file_off + 8);
                let new_info = (r_info & 0xFFFF_FFFF_0000_0000) | 9u64;
                bad_reloc[rela_file_off + 8..rela_file_off + 16]
                    .copy_from_slice(&new_info.to_le_bytes());
                assert!(validate_aot_object_bytes(
                    &bad_reloc,
                    AotTargetArch::X86_64,
                    AotTargetOs::Linux,
                    &elf_art.compiled_fns
                )
                .is_err());

                // 合法 ELF 白名单重定位（PC64=24, 32=10, 32S=11, 64=1）路径扫描
                for r_type in [1u64, 2, 4, 10, 11, 24] {
                    let mut variant = elf_art.obj_bytes.clone();
                    let info = (read_u64_le(&variant, rela_file_off + 8) & 0xFFFF_FFFF_0000_0000)
                        | r_type;
                    variant[rela_file_off + 8..rela_file_off + 16]
                        .copy_from_slice(&info.to_le_bytes());
                    // 零 addend 以保证部分变体可通过或仅在节尾宽8越界时报错，无论如何都走入对应分支
                    variant[rela_file_off + 16..rela_file_off + 24]
                        .copy_from_slice(&0i64.to_le_bytes());
                    let _ = validate_aot_object_bytes(
                        &variant,
                        AotTargetArch::X86_64,
                        AotTargetOs::Linux,
                        &elf_art.compiled_fns,
                    );
                }
            }
        }
    }

    // 1.5 篡改真实 COFF x86_64 字节：触发可写节拒绝、非法 COFF 重定位（ADDR32NB=0x0003）及 REL32_1..5 分支
    {
        let nsec = read_u16_le(&coff_art.obj_bytes, 2) as usize;
        let opt_hdr = read_u16_le(&coff_art.obj_bytes, 16) as usize;
        let sec_base = 20 + opt_hdr;
        let mut mutated_writable = false;
        let mut mutated_reloc = false;
        for s in 0..nsec {
            let sh = sec_base + s * 40;
            let chars = read_u32_le(&coff_art.obj_bytes, sh + 36);
            let nrel = read_u16_le(&coff_art.obj_bytes, sh + 32) as usize;
            let rel_ptr = read_u32_le(&coff_art.obj_bytes, sh + 24) as usize;
            // 代码节 IMAGE_SCN_CNT_CODE (0x20)
            if (chars & 0x20) != 0 && !mutated_writable {
                mutated_writable = true;
                let mut w_coff = coff_art.obj_bytes.clone();
                let new_chars = chars | 0x8000_0000;
                w_coff[sh + 36..sh + 40].copy_from_slice(&new_chars.to_le_bytes());
                assert!(validate_aot_object_bytes(
                    &w_coff,
                    AotTargetArch::X86_64,
                    AotTargetOs::Windows,
                    &coff_art.compiled_fns
                )
                .is_err());
            }
            if nrel > 0 && !mutated_reloc && rel_ptr + 10 <= coff_art.obj_bytes.len() {
                mutated_reloc = true;
                // IMAGE_REL_AMD64_ADDR32NB (0x0003) 严禁放行
                let mut bad_coff_rel = coff_art.obj_bytes.clone();
                bad_coff_rel[rel_ptr + 8..rel_ptr + 10].copy_from_slice(&0x0003u16.to_le_bytes());
                assert!(validate_aot_object_bytes(
                    &bad_coff_rel,
                    AotTargetArch::X86_64,
                    AotTargetOs::Windows,
                    &coff_art.compiled_fns
                )
                .is_err());

                // 遍历 COFF 白名单重定位类型（ADDR64=1, REL32..=REL32_5=4..=9）
                for coff_typ in [0x0001u16, 0x0004, 0x0005, 0x0006, 0x0007, 0x0008, 0x0009] {
                    let mut v_coff = coff_art.obj_bytes.clone();
                    v_coff[rel_ptr + 8..rel_ptr + 10].copy_from_slice(&coff_typ.to_le_bytes());
                    let _ = validate_aot_object_bytes(
                        &v_coff,
                        AotTargetArch::X86_64,
                        AotTargetOs::Windows,
                        &coff_art.compiled_fns,
                    );
                }
            }
        }
        assert!(mutated_writable, "expected at least one COFF .text section");
    }

    // 1.6 `apply_relocations_to_buffer` 全 5 种 `ValidatedRelocKind` 正常与越界/溢出全矩阵
    {
        let mut buf = vec![0u8; 64];
        // Abs64 隐式加数 +4
        buf[0..8].copy_from_slice(&4i64.to_le_bytes());
        let relocs = vec![
            ValidatedReloc {
                patch_offset: 0,
                target_offset: 32,
                kind: ValidatedRelocKind::Abs64 {
                    addend: 0,
                    implicit: true,
                },
            },
            ValidatedReloc {
                patch_offset: 8,
                target_offset: 40,
                kind: ValidatedRelocKind::PcRel32 {
                    addend: -4,
                    adjust: 0,
                    implicit: false,
                },
            },
            ValidatedReloc {
                patch_offset: 16,
                target_offset: 48,
                kind: ValidatedRelocKind::PcRel64 { addend: 2 },
            },
            ValidatedReloc {
                patch_offset: 24,
                target_offset: 12,
                kind: ValidatedRelocKind::Abs32Unsigned { addend: 4 },
            },
            ValidatedReloc {
                patch_offset: 28,
                target_offset: 16,
                kind: ValidatedRelocKind::Abs32Signed { addend: 0 },
            },
        ];
        apply_relocations_to_buffer(&mut buf, 0x0010_0000, &relocs).expect("all 5 relocs ok");
        assert_eq!(read_u64_le(&buf, 0), 0x0010_0024);
        assert_eq!(i32::from_le_bytes(buf[8..12].try_into().unwrap()), 28);
        assert_eq!(i64::from_le_bytes(buf[16..24].try_into().unwrap()), 34);
        assert_eq!(read_u32_le(&buf, 24), 0x0010_0010);
        assert_eq!(i32::from_le_bytes(buf[28..32].try_into().unwrap()), 0x0010_0010);

        // Abs32Unsigned 溢出
        let bad_u32 = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 0,
            kind: ValidatedRelocKind::Abs32Unsigned { addend: 0 },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x0002_0000_0000, &bad_u32).is_err());

        // Abs64 有效目标超出镜像边界
        let bad_eff_abs64 = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 60,
            kind: ValidatedRelocKind::Abs64 {
                addend: 100,
                implicit: false,
            },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x1000, &bad_eff_abs64).is_err());

        // COFF PcRel32 有效目标负越界
        buf[0..4].copy_from_slice(&(-100i32).to_le_bytes());
        let bad_eff_coff = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 10,
            kind: ValidatedRelocKind::PcRel32 {
                addend: 0,
                adjust: 4,
                implicit: true,
            },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x1000, &bad_eff_coff).is_err());

        // ELF PcRel32 有效目标超界
        let bad_eff_elf = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 64,
            kind: ValidatedRelocKind::PcRel32 {
                addend: 20,
                adjust: 0,
                implicit: false,
            },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x1000, &bad_eff_elf).is_err());

        // PcRel64 有效目标越界
        let bad_eff_pc64 = vec![ValidatedReloc {
            patch_offset: 0,
            target_offset: 0,
            kind: ValidatedRelocKind::PcRel64 { addend: -5 },
        }];
        assert!(apply_relocations_to_buffer(&mut buf, 0x1000, &bad_eff_pc64).is_err());
    }
}

/// 2. `aot_format` 异常矩阵、`AotEngine` 同步+异步加载/反查/错配拒绝、`BgCompileHandle`、`JitSmokeEngine` 与 `abi_ctx` 映射。
#[test]
fn jit_aot_02_aot_format_engine_bg_compile_and_smoke_facade() {
    // 2.1 `AotTargetArch` / `AotTargetOs` / `JitCompileError` Display / `abi_ctx` 映射全覆盖
    assert_eq!(AotTargetArch::from_u16(1), Some(AotTargetArch::X86_64));
    assert_eq!(AotTargetArch::from_u16(2), Some(AotTargetArch::Aarch64));
    assert_eq!(AotTargetArch::from_u16(99), None);
    assert_eq!(AotTargetOs::from_u16(1), Some(AotTargetOs::Windows));
    assert_eq!(AotTargetOs::from_u16(2), Some(AotTargetOs::Linux));
    assert_eq!(AotTargetOs::from_u16(3), Some(AotTargetOs::Macos));
    assert_eq!(AotTargetOs::from_u16(99), None);

    assert!(format!("{}", JitCompileError::Ineligible("a".into())).contains("ineligible"));
    assert!(format!("{}", JitCompileError::Backend("b".into())).contains("Cranelift"));
    assert!(format!("{}", JitCompileError::AotInvalid("c".into())).contains("invalid AOT"));

    for raw in 0..=12u32 {
        let _ = trap_kind_to_jit_code(raw);
    }
    assert_eq!(
        trap_kind_to_jit_code(TrapKind::RefinementViolation as u32),
        TRAP_REFINEMENT_VIOLATION
    );
    assert_eq!(
        vm_trap_to_jit_code(&VmTrap::InvalidCoroHandle),
        TRAP_CORO_POOL_EXHAUSTED
    );
    for code in [
        TRAP_INT_OVERFLOW,
        TRAP_FIXED_OVERFLOW,
        TRAP_DIV_BY_ZERO,
        TRAP_INDEX_OUT_OF_BOUNDS,
        TRAP_OUT_OF_FUEL,
        TRAP_REQUIRES_VIOLATION,
        TRAP_ENSURES_VIOLATION,
        TRAP_REFINEMENT_VIOLATION,
        TRAP_UNREACHABLE,
        TRAP_STACK_OVERFLOW,
        TRAP_HOST_ERROR,
        TRAP_COLD_SCHEMA_MISMATCH,
        TRAP_CORO_POOL_EXHAUSTED,
        9999,
    ] {
        let _ = jit_code_to_vm_trap(code);
    }

    // 2.2 `aot_format` 编码/解码异常全矩阵
    let base_art = AotArtifact {
        abi_version: JIAN_AOT_ABI_VERSION,
        target_arch: AotTargetArch::X86_64,
        target_os: AotTargetOs::Linux,
        jbc_sha256: [0x11; 32],
        cold_schema_hash: [0x22; 32],
        export_abi_hash: [0x33; 32],
        fn_count: 2,
        compiled_fns: vec![CompiledFnRecord {
            fn_id: 0,
            is_coro: false,
            sym_name: "f0".to_string(),
            code_len: 32,
            spans: vec![NativePcSpan {
                native_start: 0,
                native_end: 16,
                jbc_pc: 0,
                source_line: 1,
            }],
        }],
        obj_bytes: vec![0x90; 128],
    };

    // 编码拒绝矩阵
    let mut bad_abi = base_art.clone();
    bad_abi.abi_version = 999;
    assert!(encode_aot_artifact(&bad_abi).is_err());

    let mut bad_obj = base_art.clone();
    bad_obj.obj_bytes = vec![0x90; 8];
    assert!(encode_aot_artifact(&bad_obj).is_err());

    let mut bad_empty_sym = base_art.clone();
    bad_empty_sym.compiled_fns[0].sym_name.clear();
    assert!(encode_aot_artifact(&bad_empty_sym).is_err());

    let mut bad_zero_len = base_art.clone();
    bad_zero_len.compiled_fns[0].code_len = 0;
    assert!(encode_aot_artifact(&bad_zero_len).is_err());

    let mut too_many_fns = base_art.clone();
    too_many_fns.fn_count = 0;
    assert!(encode_aot_artifact(&too_many_fns).is_err());

    // 解码拒绝矩阵（先构造合法编码再定点篡改并重算 SHA-256）
    assert!(decode_aot_artifact(&[0u8; 32]).is_err());
    let valid_enc = encode_aot_artifact(&base_art).expect("encode valid");
    assert_eq!(decode_aot_artifact(&valid_enc).expect("decode valid"), base_art);

    // 错魔数
    let mut m_magic = valid_enc.clone();
    m_magic[0] = b'X';
    resign_aot(&mut m_magic);
    assert!(decode_aot_artifact(&m_magic).is_err());

    // 未知 arch / os
    let mut m_arch = valid_enc.clone();
    m_arch[16..18].copy_from_slice(&77u16.to_le_bytes());
    resign_aot(&mut m_arch);
    assert!(decode_aot_artifact(&m_arch).is_err());

    let mut m_os = valid_enc.clone();
    m_os[18..20].copy_from_slice(&77u16.to_le_bytes());
    resign_aot(&mut m_os);
    assert!(decode_aot_artifact(&m_os).is_err());

    // compiled_fn_count > fn_count
    let mut m_cnt = valid_enc.clone();
    m_cnt[120..124].copy_from_slice(&5u32.to_le_bytes());
    resign_aot(&mut m_cnt);
    assert!(decode_aot_artifact(&m_cnt).is_err());

    // compiled_fn_count 超出剩余字节
    let mut m_oom = valid_enc.clone();
    m_oom[116..120].copy_from_slice(&10000u32.to_le_bytes());
    m_oom[120..124].copy_from_slice(&9999u32.to_le_bytes());
    resign_aot(&mut m_oom);
    assert!(decode_aot_artifact(&m_oom).is_err());

    // 非法 is_coro = 2
    let mut m_coro = valid_enc.clone();
    m_coro[128] = 2;
    resign_aot(&mut m_coro);
    assert!(decode_aot_artifact(&m_coro).is_err());

    // 空 sym_len = 0
    let mut m_sym0 = valid_enc.clone();
    m_sym0[129..131].copy_from_slice(&0u16.to_le_bytes());
    resign_aot(&mut m_sym0);
    assert!(decode_aot_artifact(&m_sym0).is_err());

    // 非法 UTF-8 符号名
    let mut m_utf8 = valid_enc.clone();
    m_utf8[131] = 0xFF;
    m_utf8[132] = 0xFE;
    resign_aot(&mut m_utf8);
    assert!(decode_aot_artifact(&m_utf8).is_err());

    // 截断 spans（改大 span_count）
    let mut m_spans = valid_enc.clone();
    m_spans[137..141].copy_from_slice(&9999u32.to_le_bytes());
    resign_aot(&mut m_spans);
    assert!(decode_aot_artifact(&m_spans).is_err());

    // 手工构造 obj_len < 64
    let mut small_obj_buf = Vec::new();
    small_obj_buf.extend_from_slice(&JIAN_AOT_MAGIC);
    small_obj_buf.extend_from_slice(&JIAN_AOT_ABI_VERSION.to_le_bytes());
    small_obj_buf.extend_from_slice(&(AotTargetArch::X86_64 as u16).to_le_bytes());
    small_obj_buf.extend_from_slice(&(AotTargetOs::Linux as u16).to_le_bytes());
    small_obj_buf.extend_from_slice(&[0u8; 96]);
    small_obj_buf.extend_from_slice(&0u32.to_le_bytes());
    small_obj_buf.extend_from_slice(&0u32.to_le_bytes());
    small_obj_buf.extend_from_slice(&8u64.to_le_bytes());
    small_obj_buf.extend_from_slice(&[0u8; 8]);
    let sd = sha256_bytes(&small_obj_buf);
    small_obj_buf.extend_from_slice(&sd);
    assert!(decode_aot_artifact(&small_obj_buf).is_err());

    // 2.3 真实 `AotCompiler` + `AotEngine` 同步与异步执行、地址反查与绑定错配拒绝
    let src = r#"
state ColdCfg {
    pub factor: I64,
    pub bonus: U64,
    pub active: Bool,
}

effect AsyncIO {
    async fn fetch(x: I64) -> I64;
}

pub fn calc_smoke(v: StateView<ColdCfg>, x: I64, b: Bool) -> I64 reads [ColdCfg] uses [] {
    if b {
        return v.factor * x + 1;
    } else {
        return x / v.factor;
    }
}

pub fn calc_u64(a: U64) -> U64 uses [] {
    return a + 5_u64;
}

pub fn calc_bool(a: I64) -> Bool uses [] {
    return a > 0;
}

pub fn calc_void(a: I64) -> Unit uses [] {
    let _x: I64 = a + 1;
    return ();
}

pub fn spin_loop(n: I64) -> I64 uses [] {
    let mut s: I64 = 0;
    for i in 0..n {
        s = s + i;
    }
    return s;
}

pub async fn coro_add(x: I64) -> I64 uses [AsyncIO] {
    let a: I64 = await AsyncIO.fetch(x);
    let b: I64 = await AsyncIO.fetch(a + 1);
    return b;
}

pub fn main() -> I64 uses [] {
    return spin_loop(10);
}
"#;
    let (jbc_bytes, verified) = compile_verified(src);
    let (_, other_verified) = compile_verified("pub fn main() -> I64 uses [] { return 7; }");

    let raw_obj = AotCompiler::compile_module_to_object(&verified).expect("compile obj");
    assert!(raw_obj.len() >= 64);
    let jaot = AotCompiler::compile_module_to_jaot(&verified, &jbc_bytes).expect("compile jaot");

    // 错配检测：改 OS、改 jbc_sha256、改 cold_schema_hash、改 export_abi_hash、改 fn_count、改 is_coro
    {
        let mut art = decode_aot_artifact(&jaot).unwrap();
        art.target_os = if art.target_os == AotTargetOs::Linux {
            AotTargetOs::Windows
        } else {
            AotTargetOs::Linux
        };
        let bad = encode_aot_artifact(&art).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad).is_err());

        let mut art2 = decode_aot_artifact(&jaot).unwrap();
        art2.jbc_sha256[0] ^= 1;
        let bad2 = encode_aot_artifact(&art2).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad2).is_err());

        let mut art3 = decode_aot_artifact(&jaot).unwrap();
        art3.cold_schema_hash[0] ^= 1;
        let bad3 = encode_aot_artifact(&art3).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad3).is_err());

        let mut art4 = decode_aot_artifact(&jaot).unwrap();
        art4.export_abi_hash[0] ^= 1;
        let bad4 = encode_aot_artifact(&art4).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad4).is_err());

        let mut art5 = decode_aot_artifact(&jaot).unwrap();
        art5.fn_count += 1;
        let bad5 = encode_aot_artifact(&art5).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad5).is_err());

        let mut art6 = decode_aot_artifact(&jaot).unwrap();
        art6.compiled_fns[0].is_coro = !art6.compiled_fns[0].is_coro;
        let bad6 = encode_aot_artifact(&art6).unwrap();
        assert!(AotEngine::load_verified(&verified, &jbc_bytes, &bad6).is_err());
    }

    // 正常加载 AotEngine 并测试全部 Tier1Engine 方法（同步、协程分段、SourceMap、地址反查、错模块拒绝）
    let aot_engine = AotEngine::load_verified(&verified, &jbc_bytes, &jaot).expect("load aot");
    assert!(aot_engine.ensure_compiled(&verified, 0).expect("ensure"));
    assert!(aot_engine.ensure_compiled(&other_verified, 0).is_err());
    assert!(aot_engine.compile_all(&verified).expect("compile_all") >= 5);
    assert!(aot_engine.compile_all(&other_verified).is_err());
    assert_eq!(aot_engine.fn_state(9999), FnCompileState::Ineligible);
    assert!(aot_engine.source_map(0).is_some());
    let addr0 = aot_engine.fn_code_addr(0).expect("addr0");
    assert!(aot_engine.lookup_native_addr(addr0).is_some());
    assert!(aot_engine.lookup_native_addr(0x10).is_none());

    // 在错模块 Vm 上直接调用 execute_sync / resume_coro_segment -> 报错
    {
        let mut other_vm = Vm::new(other_verified.clone(), VmConfig::default()).unwrap();
        let mut host = CaptureHost::new();
        assert!(aot_engine
            .execute_sync(other_vm.core_mut(), 0, &[], &mut host)
            .is_err());
        assert!(aot_engine
            .resume_coro_segment(other_vm.core_mut(), 0, 0, 0, 0, 0, &mut host)
            .is_err());
    }

    // 在正确模块 Vm 上运行 AOT 同步 + AOT 协程
    {
        let mut vm = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let spin_id = verified
            .module()
            .functions
            .iter()
            .position(|f| f.name == "spin_loop")
            .unwrap();
        // 调用未编译 fn_id (9999)
        let mut cap = CaptureHost::new();
        assert!(aot_engine
            .execute_sync(vm.core_mut(), 9999, &[], &mut cap)
            .is_err());
        assert!(aot_engine
            .resume_coro_segment(vm.core_mut(), 9999, 0, 0, 0, 0, &mut cap)
            .is_err());

        vm.attach_tier1(Box::new(aot_engine), ExecutionTier::JitEager);
        assert_eq!(
            vm.call(spin_id as u32, &[VmArg::Val(HostVal::I64(10))], &mut cap)
                .unwrap(),
            HostVal::I64(45)
        );
        let mut ahost = StepAsyncHost::new(1);
        let step1 = vm
            .spawn_coro_by_name("coro_add", &[VmArg::Val(HostVal::I64(4))], &mut ahost)
            .expect("spawn coro on aot");
        let CoroStep::Pending { coro, .. } = step1 else {
            panic!("expected pending");
        };
        let step2 = vm
            .resume_coro(coro, Ok(HostVal::I64(12)), &mut ahost)
            .expect("resume coro on aot");
        assert_eq!(step2, CoroStep::Ready(HostVal::I64(39)));
        let st = vm.tier1_stats().expect("stats");
        assert!(st.aot_loaded);
        assert!(st.tier1_entries >= 2);
        assert_eq!(st.compile_time_us, 0);
        assert!(vm.tier1_source_map(0).is_some());
        let _ = vm.detach_tier1();
    }

    // 2.4 `BgCompileHandle`：轮询 `try_take`、`join` 与未 `join` 直接 `Drop`
    {
        let mut bg1 = BgCompileHandle::spawn(verified.clone());
        let eng = loop {
            if let Some(res) = bg1.try_take() {
                break res.expect("bg try_take ok");
            }
            std::thread::yield_now();
        };
        assert!(bg1.try_take().is_none());
        assert!(eng.stats().compiled_functions >= 5);

        let bg2 = BgCompileHandle::spawn(verified.clone());
        let eng2 = bg2.join().expect("bg join ok");
        assert!(eng2.stats().compiled_functions >= 5);

        let bg3 = BgCompileHandle::spawn(verified.clone());
        drop(bg3);
    }

    // 2.5 `JitSmokeEngine` 全 API 与错误边界（涵盖 `marshal_cold_host_val_for_layouts` 与冷态不匹配）
    {
        assert!(!is_jit_eligible(verified.module(), 9999));
        assert!(!is_smoke_jit_eligible(verified.module(), 9999));
        let coro_id = verified
            .module()
            .functions
            .iter()
            .position(|f| f.name == "coro_add")
            .unwrap();
        assert!(!is_smoke_jit_eligible(verified.module(), coro_id));

        let smoke = JitSmokeEngine::compile_module(&verified).expect("smoke compile");
        assert!(smoke.compiled_count() >= 4);
        let calc_id = smoke.compiled_fn_id_by_name("calc_smoke").expect("calc_smoke");
        assert!(smoke.has_compiled_fn(calc_id));
        assert!(!smoke.has_compiled_fn(coro_id));

        // 通过 `VmArg::Val(HostVal::Record)` 触发 `marshal_cold_host_val_for_layouts`
        let rec = HostVal::Record(vec![
            HostVal::I64(3),
            HostVal::U64(9),
            HostVal::Bool(true),
        ]);
        let r1 = smoke
            .execute_by_name(
                "calc_smoke",
                &[
                    VmArg::Val(rec.clone()),
                    VmArg::Val(HostVal::I64(7)),
                    VmArg::Val(HostVal::Bool(true)),
                ],
                &[],
                None,
            )
            .expect("smoke Val record ok");
        assert_eq!(r1, HostVal::I64(22));

        // 通过 `VmArg::ColdView` 正常与错配测试
        let mut vm_cold = Vm::new(verified.clone(), VmConfig::default()).unwrap();
        let cold_lid = verified.module().cold_schemas[0].layout_id;
        let cold_init =
            marshal_cold_host_val_for_layouts(&verified.module().layouts, cold_lid, &rec)
                .expect("marshal cold");
        let ch = vm_cold
            .alloc_cold_state(cold_lid, Some(&cold_init))
            .expect("alloc cold");
        let r2 = smoke
            .execute(
                calc_id,
                &[
                    VmArg::ColdView(&ch),
                    VmArg::Val(HostVal::I64(7)),
                    VmArg::Val(HostVal::Bool(true)),
                ],
                vm_cold.cold_mem_slice(),
                None,
            )
            .expect("smoke ColdView ok");
        assert_eq!(r2, HostVal::I64(22));

        let mut bad_ch = ch.clone();
        bad_ch.schema_hash[0] ^= 0xFF;
        let err_schema = smoke
            .execute(
                calc_id,
                &[
                    VmArg::ColdView(&bad_ch),
                    VmArg::Val(HostVal::I64(7)),
                    VmArg::Val(HostVal::Bool(true)),
                ],
                vm_cold.cold_mem_slice(),
                None,
            )
            .unwrap_err();
        assert!(matches!(err_schema.trap, VmTrap::ColdSchemaMismatch(_)));

        // U64 / Bool / Void 返回值、除零陷阱、燃料耗尽陷阱
        assert_eq!(
            smoke
                .execute_by_name("calc_u64", &[VmArg::Val(HostVal::U64(10))], &[], None)
                .unwrap(),
            HostVal::U64(15)
        );
        assert_eq!(
            smoke
                .execute_by_name("calc_bool", &[VmArg::Val(HostVal::I64(5))], &[], None)
                .unwrap(),
            HostVal::Bool(true)
        );
        assert_eq!(
            smoke
                .execute_by_name("calc_void", &[VmArg::Val(HostVal::I64(5))], &[], None)
                .unwrap(),
            HostVal::Unit
        );

        let zero_rec = HostVal::Record(vec![
            HostVal::I64(0),
            HostVal::U64(0),
            HostVal::Bool(false),
        ]);
        let div0 = smoke
            .execute_by_name(
                "calc_smoke",
                &[
                    VmArg::Val(zero_rec),
                    VmArg::Val(HostVal::I64(10)),
                    VmArg::Val(HostVal::Bool(false)),
                ],
                &[],
                None,
            )
            .unwrap_err();
        assert_eq!(div0.trap, VmTrap::DivByZero);

        let oof = smoke
            .execute_by_name("spin_loop", &[VmArg::Val(HostVal::I64(1000))], &[], Some(5))
            .unwrap_err();
        assert_eq!(oof.trap, VmTrap::OutOfFuel);
        assert_eq!(oof.fuel_limit, Some(5));

        // 未知函数、参数个数/类型错误、`execute_raw`
        assert!(smoke.execute_by_name("no_such", &[], &[], None).is_err());
        assert!(smoke.execute(9999, &[], &[], None).is_err());
        assert!(smoke.execute(calc_id, &[], &[], None).is_err());
        assert!(smoke
            .execute_by_name("calc_u64", &[VmArg::Val(HostVal::Bool(true))], &[], None)
            .is_err());
        let u64_id = smoke.compiled_fn_id_by_name("calc_u64").unwrap();
        assert_eq!(smoke.execute_raw(u64_id, &[20], &[], &[], None).unwrap(), 25);
        assert!(smoke.execute_raw(9999, &[], &[], &[], None).is_err());
        assert!(smoke.execute_raw(u64_id, &[], &[], &[], None).is_err());
    }
}

/// 3. Tier-1 Cranelift JIT 全量 `rt_helpers` 与 `vm_jit_bridge` 回调实测（窄整数/I128/Fixed/容器/derive/with/嵌套回溯）。
#[test]
fn jit_aot_03_tier1_rt_helpers_full_opcode_exercise() {
    let src = r#"
@derive(Eq, Clone, Debug, Bytes, Json)
struct Packet {
    pub tag: U8,
    pub val: I32,
    pub big: I128,
    pub px: Price,
    pub name: FixedStr<16>,
}

struct BigBuf {
    pub a: Array<I64, 12>,
}

effect HostIO {
    fn echo(x: I64) -> I64;
    fn fail_now() -> I64;
}

pub fn test_narrow_and_fixed(a: I8, b: I8, u: U16, v: U16) -> I64 uses [] {
    let s1: I8 = a + b;
    let s2: I8 = -s1;
    let s3: I8 = s2.saturating_abs();
    let s4: I8 = s3.saturating_add(120_i8);
    let s5: I8 = s4.saturating_sub(10_i8);
    let s6: I8 = s5.saturating_mul(2_i8);
    let s7: I8 = s6.min(50_i8).max(-50_i8);
    let s8: I8 = s7.rem_euclid(7_i8);
    let c1: Option<I8> = a.checked_add(b);
    let c2: Option<I8> = a.abs();
    let ok_c1: I64 = match c1 {
        Option::Some(x) => I64::from(x),
        Option::None => 0,
    };
    let ok_c2: I64 = match c2 {
        Option::Some(x) => I64::from(x),
        Option::None => 0,
    };

    let u1: U16 = u.saturating_add(v).saturating_sub(1_u16).saturating_mul(2_u16);
    let u2: U16 = u1.min(100_u16).max(5_u16);
    let narrow_ok: Option<U8> = U8::try_from(u2);
    let narrow_none: Option<U8> = U8::try_from(999_u16);
    let n1: I64 = match narrow_ok {
        Option::Some(x) => I64::from(x),
        Option::None => -1,
    };
    let n2: I64 = match narrow_none {
        Option::Some(x) => I64::from(x),
        Option::None => 1,
    };

    let fx_ok: Option<Price> = Price::from_int(12);
    let fx_ovf: Option<Price> = Price::from_int(900000000000);
    let p1: Price = match fx_ok {
        Option::Some(p) => p,
        Option::None => 0.0_px,
    };
    let p_none: I64 = match fx_ovf {
        Option::Some(_) => 0,
        Option::None => 1,
    };
    let nt: Notional = p1 * 3.0_qty;
    let slip: Bps<0..=1000> = 500;
    let bps_res: Price = p1 * slip;
    let nt_ok: I64 = if nt > 0.0_nt && bps_res > 0.0_px { 1 } else { 0 };
    return I64::from(s8) + ok_c1 + ok_c2 + n1 + n2 + p_none + nt_ok;
}

pub fn test_i128_all(a: I128, b: I128) -> I64 uses [] {
    let x1: I128 = a + b;
    let x2: I128 = x1 - b;
    let x3: I128 = x2 * 2_i128;
    let x4: I128 = x3 / 2_i128;
    let x5: I128 = x4 % 7_i128;
    let x6: I128 = -x5;
    let m1: I128 = x6.saturating_abs().saturating_add(b).saturating_sub(1_i128).saturating_mul(2_i128);
    let m2: I128 = m1.min(1000_i128).max(-1000_i128).rem_euclid(11_i128);
    let cmp_score: I64 = if a == a && a != b && b < a && b <= a && a > b && a >= b { 10 } else { 0 };
    let ca: Option<I128> = a.checked_add(b);
    let cs: Option<I128> = a.checked_sub(b);
    let cm: Option<I128> = a.checked_mul(2_i128);
    let cd: Option<I128> = a.checked_div(b);
    let cab: Option<I128> = (-a).abs();
    let mut sum: I64 = cmp_score;
    match ca { Option::Some(_) => { sum = sum + 1; }, Option::None => {} }
    match cs { Option::Some(_) => { sum = sum + 1; }, Option::None => {} }
    match cm { Option::Some(_) => { sum = sum + 1; }, Option::None => {} }
    match cd { Option::Some(_) => { sum = sum + 1; }, Option::None => {} }
    match cab { Option::Some(_) => { sum = sum + 1; }, Option::None => {} }
    let n_ok: Option<I64> = I64::try_from(m2);
    let m_i64: I64 = match n_ok { Option::Some(v) => v, Option::None => 0 };
    return sum + m_i64;
}

pub fn test_containers_derive_and_eq() -> I64 uses [] {
    let mut score: I64 = 0;
    // 大于 64 字节聚合清零与复制
    let big1: BigBuf = BigBuf { a: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] };
    let big2: BigBuf = big1;
    if big2.a[11] == 12 {
        score = score + 1;
    }

    // SliceEq / OptSliceEq / StrEq
    let arr1: Array<I64, 3> = [1, 2, 3];
    let arr2: Array<I64, 3> = [1, 2, 3];
    let s1: Slice<I64> = arr1.as_slice();
    let s2: Slice<I64> = arr2.as_slice();
    if s1 == s2 && "abc" == "abc" && "abc" != "def" {
        score = score + 1;
    }
    let os1: Option<Slice<I64>> = arr1.slice(0_u64, 2_u64);
    let os2: Option<Slice<I64>> = arr2.slice(0_u64, 2_u64);
    let os_none: Option<Slice<I64>> = arr1.slice(5_u64, 9_u64);
    if os1 == os2 && os1 != os_none && os_none == Option::None {
        score = score + 1;
    }

    // FixedStr 全套操作
    let fs_opt: Option<FixedStr<16>> = FixedStr::from_str("hi");
    let fs_ok: FixedStr<16> = match fs_opt {
        Option::Some(v) => v,
        Option::None => FixedStr::empty(),
    };
    let fs_none: Option<FixedStr<4>> = FixedStr::from_str("too_long_string");
    let fs_up: FixedStr<16> = fs_ok.to_ascii_uppercase();
    if fs_none == Option::None
        && fs_ok.len() == 2_u64
        && fs_ok.cap() == 16_u64
        && !fs_ok.is_empty()
        && fs_ok.byte_at(0_u64) == Option::Some(104_u8)
        && fs_ok.eq_str("hi")
        && fs_up.eq_str("HI")
    {
        score = score + 2;
    }

    // RingBuf 全套操作（含绕圈与 clear）
    let mut rb: RingBuf<I64, 3> = RingBuf::new();
    let p1: Bool = rb.try_push(10);
    let p2: Bool = rb.try_push(20);
    let p3: Bool = rb.try_push(30);
    let p4: Bool = rb.try_push(40);
    if p1 && p2 && p3 && !p4 && rb.is_full() && rb.len() == 3_u64 && rb.cap() == 3_u64 {
        score = score + 1;
    }
    let evicted: Option<I64> = rb.push_overwrite(40);
    let popped: Option<I64> = rb.pop_front();
    let last_el: Option<I64> = rb.last();
    if evicted == Option::Some(10)
        && popped == Option::Some(20)
        && rb.get(0_u64) == Option::Some(30)
        && last_el == Option::Some(40)
    {
        score = score + 1;
    }
    rb.clear();
    if rb.is_empty() {
        score = score + 1;
    }

    // @derive(Eq, Clone, Debug, Bytes, Json) + format + StrConcat
    let pkt: Packet = Packet {
        tag: 7_u8,
        val: -42_i32,
        big: 123456_i128,
        px: 12.5_px,
        name: fs_up,
    };
    let pkt2: Packet = pkt.clone();
    if pkt == pkt2 {
        score = score + 1;
    }
    let dbg_s: Str = format("pkt={}!", pkt);
    if dbg_s != "" {
        score = score + 1;
    }
    let raw_bytes: Array<U8, Packet::BYTES_LEN> = pkt.to_bytes();
    let dec_b: Result<Packet, Str> = Packet::from_bytes(raw_bytes.as_slice());
    match dec_b {
        Result::Ok(p) => {
            if p == pkt {
                score = score + 1;
            }
        }
        Result::Err(_) => {}
    }
    // 坏 Bytes 解码返回 Result::Err
    let bad_arr: Array<U8, 2> = [0_u8, 1_u8];
    let bad_b: Result<Packet, Str> = Packet::from_bytes(bad_arr.as_slice());
    match bad_b {
        Result::Ok(_) => {}
        Result::Err(_) => {
            score = score + 1;
        }
    }

    let j: Str = pkt.to_json();
    let dec_j: Result<Packet, Str> = Packet::from_json(j);
    match dec_j {
        Result::Ok(p) => {
            if p == pkt {
                score = score + 1;
            }
        }
        Result::Err(_) => {}
    }
    let bad_j: Result<Packet, Str> = Packet::from_json("{bad_json");
    match bad_j {
        Result::Ok(_) => {}
        Result::Err(_) => {
            score = score + 1;
        }
    }
    return score;
}

fn inner_effect_call(v: I64) -> I64 uses [HostIO] {
    return HostIO.echo(v);
}

pub fn test_with_and_host_effects(base: I64) -> I64 uses [HostIO] {
    let ext: I64 = HostIO.echo(base);
    let intercepted: I64 = with HostIO {
        fn echo(x: I64) -> I64 {
            return x + base + 100;
        }
        fn fail_now() -> I64 {
            return -1;
        }
    } in {
        let a: I64 = inner_effect_call(5);
        let b: I64 = HostIO.fail_now();
        a + b
    };
    return ext + intercepted;
}

fn trap_leaf(d: I64) -> I64 uses [] {
    return 100 / d;
}

pub fn test_nested_trap_bt(d: I64) -> I64 uses [HostIO] {
    let r: I64 = with HostIO {
        fn echo(x: I64) -> I64 {
            return trap_leaf(x);
        }
        fn fail_now() -> I64 {
            return 0;
        }
    } in {
        HostIO.echo(d)
    };
    return r;
}

pub fn test_host_err() -> I64 uses [HostIO] {
    return HostIO.fail_now();
}

pub fn main() -> I64 uses [] {
    return test_containers_derive_and_eq();
}
"#;
    let (_, verified) = compile_verified(src);
    let engine = CraneliftJitEngine::compile_all_eager(&verified).expect("compile all eager");
    let mut vm = Vm::new(verified.clone(), VmConfig::default()).expect("vm new");
    vm.attach_tier1(Box::new(engine), ExecutionTier::JitEager);

    let mut host = StepAsyncHost::new(0);
    let r_narrow = vm
        .call_by_name(
            "test_narrow_and_fixed",
            &[
                VmArg::Val(HostVal::I8(10)),
                VmArg::Val(HostVal::I8(5)),
                VmArg::Val(HostVal::U16(12)),
                VmArg::Val(HostVal::U16(8)),
            ],
            &mut host,
        )
        .expect("narrow & fixed ok");
    assert!(matches!(r_narrow, HostVal::I64(_)));

    let r_i128 = vm
        .call_by_name(
            "test_i128_all",
            &[
                VmArg::Val(HostVal::I128(50)),
                VmArg::Val(HostVal::I128(7)),
            ],
            &mut host,
        )
        .expect("i128 ok");
    assert!(matches!(r_i128, HostVal::I64(v) if v >= 15));

    let r_cont = vm
        .call_by_name("test_containers_derive_and_eq", &[], &mut host)
        .expect("containers & derive ok");
    assert_eq!(r_cont, HostVal::I64(14));

    let r_eff = vm
        .call_by_name(
            "test_with_and_host_effects",
            &[VmArg::Val(HostVal::I64(10))],
            &mut host,
        )
        .expect("with & host effects ok");
    // ext = 10 + 7 = 17; intercepted = (5 + 10 + 100) + (-1) = 114; total = 131
    assert_eq!(r_eff, HostVal::I64(131));

    // 触发嵌套 Tier-1 陷阱并校验多帧回溯与 handler 栈自动恢复
    let trap_err = vm
        .call_by_name(
            "test_nested_trap_bt",
            &[VmArg::Val(HostVal::I64(0))],
            &mut host,
        )
        .unwrap_err();
    assert_eq!(trap_err.trap, VmTrap::DivByZero);
    assert!(trap_err.backtrace.len() >= 2);
    assert_eq!(vm.active_handler_node_count(), 0);

    // 外部宿主失败传播为 VmTrap::HostError
    let host_err = vm
        .call_by_name("test_host_err", &[], &mut host)
        .unwrap_err();
    assert!(matches!(host_err.trap, VmTrap::HostError(ref s) if s.contains("intentional")));

    // 附加验证：Tiered 懒升级模式 + CallFallback 路径
    let mut vm_tiered = Vm::new(
        verified.clone(),
        VmConfig {
            exec_tier: ExecutionTier::Tiered { hot_threshold: 1 },
            ..VmConfig::default()
        },
    )
    .unwrap();
    let lazy_eng = CraneliftJitEngine::new_lazy(&verified).expect("lazy engine");
    vm_tiered.attach_tier1(Box::new(lazy_eng), ExecutionTier::Tiered { hot_threshold: 1 });
    for _ in 0..3 {
        let res = vm_tiered
            .call_by_name("test_containers_derive_and_eq", &[], &mut host)
            .expect("tiered ok");
        assert_eq!(res, HostVal::I64(14));
    }
    let st = vm_tiered.tier1_stats().expect("tiered stats");
    assert!(st.lazy_compilations >= 1);

    // 确认 decode_jbc / encode_jbc 往返无损（附加健康校验）
    let jbc_raw = encode_jbc(verified.module()).expect("re-encode");
    let dec = decode_jbc("jit_hardening.jbc", &jbc_raw).expect("re-decode");
    assert_eq!(dec.functions.len(), verified.module().functions.len());
}
